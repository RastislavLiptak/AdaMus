"""Adds a song to the library from a recording, as the app follows it: one at a time, in a
thread of its own, while the app asks how it goes (the step it is at, how much of it is done and
how long the rest will take) until its draft is ready, or why there is none; stopped when the
operator cancels it, at once, the adding then ending where it can and keeping nothing of it.

How much is done and how long the rest takes is told by the separation, which takes nearly all
of it: once its first window is separated, each takes about as long as those before took, and
what follows (the stems stored, the song analysed) takes AFTER_SEPARATING of the time it took.
Until then, nothing tells how long it will take, and it is not said. The window under way is
counted down for as long as one took, no longer: one that takes longer holds what is shown, which
never goes back.
"""

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from adamus.errors import AdamusError
from adamus.song_library import READING, SEPARATING, Song, Told

# What follows the separation takes this much of the time the separation took: a song of 3.5
# minutes was separated in 198 s, then its stems stored and the song analysed in 11 s (2026-12-02).
AFTER_SEPARATING = 0.055
# The most that is shown done before the song is: a step that takes longer than it was expected
# to stays short of the end.
UNFINISHED = 0.99
BUSY = "A song is being added already."
NOT_ADDED = "The song could not be added"

log = logging.getLogger(__name__)


class CancelledError(Exception):
    """The operator cancelled the adding: it stops where it is."""


@dataclass(frozen=True)
class Adding:
    """How adding a song goes: the step it is at; how much of it is done and the seconds the rest
    will take, once they can be told; once it has ended, its draft, or why there is none (a
    cancelled one has neither)."""

    step: str
    done: float | None
    seconds_left: float | None
    ended: bool
    draft: Song | None
    problem: str | None


@dataclass(frozen=True)
class Separation:
    """How far the separation is: when it began, when it last told, how many windows were done
    then, of how many."""

    began: float
    last: float
    done: int
    windows: int


class Drafts(Protocol):
    """Where the drafts of songs are made and put aside (song_library.Library)."""

    def draft(self, path: Path, told: Told) -> Song: ...

    def discard(self, draft_id: str) -> None: ...


class SongAdder:
    """Adds one song at a time; told by the library how it goes (song_library.Told)."""

    def __init__(self, library: Drafts, clock: Callable[[], float] = time.monotonic) -> None:
        self._library = library
        self._clock = clock
        self._lock = threading.Lock()  # of what it tells; held only for a moment
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()  # of the song being added: each has its own
        self._step = READING
        self._separation: Separation | None = None
        self._ended = False
        self._draft: Song | None = None
        self._problem: str | None = None

    def start(self, path: Path) -> Adding:
        """Begin adding the song in the recording at ``path``; refused while another is added."""
        with self._lock:
            if self._thread is not None and not self._ended:
                raise AdamusError(BUSY)
            self._cancel = threading.Event()
            self._step, self._separation = READING, None
            self._ended, self._draft, self._problem = False, None, None
            self._thread = threading.Thread(
                target=self._add, args=(Path(path), self._cancel), daemon=True
            )
            self._thread.start()
            return self._now()

    def adding(self) -> Adding | None:
        """How the song last begun goes, or went; None before any was."""
        with self._lock:
            return None if self._thread is None else self._now()

    def cancel(self) -> None:
        """Stop the song being added: it ends where it can, nothing of it kept, as ``adding``
        then tells. One that has ended already keeps its draft, which the app may have taken."""
        self._cancel.set()

    def wait(self, seconds: float) -> None:
        """Wait at most ``seconds`` for the song being added to have ended."""
        thread = self._thread
        if thread is not None:
            thread.join(seconds)

    # What the library tells (song_library.Told)

    def step(self, step: str) -> None:
        self._go_on()
        with self._lock:
            self._step = step

    def separating(self, done: int, windows: int) -> None:
        self._go_on()
        now = self._clock()
        with self._lock:
            self._step = SEPARATING
            began = now if self._separation is None else self._separation.began
            self._separation = Separation(began=began, last=now, done=done, windows=windows)

    def _go_on(self) -> None:
        if self._cancel.is_set():
            raise CancelledError

    # Told under the lock

    def _now(self) -> Adding:
        if self._ended:
            return Adding(step=self._step, done=1.0, seconds_left=None, ended=True,
                          draft=self._draft, problem=self._problem)  # fmt: skip
        separation = self._separation
        if separation is None or separation.done == 0:
            return Adding(step=self._step, done=None, seconds_left=None, ended=False, draft=None,
                          problem=None)  # fmt: skip
        whole, left = self._estimate(separation)
        done = (whole - left) / whole if whole > 0 else UNFINISHED  # what took no time is done
        return Adding(step=self._step, done=min(done, UNFINISHED), seconds_left=left,
                      ended=False, draft=None, problem=None)  # fmt: skip

    def _estimate(self, separation: Separation) -> tuple[float, float]:
        """How long the separation and what follows it take, in seconds, as the windows separated
        so far took, and how many of them are left. The window under way is counted down for as
        long as one took; once all are, what follows, down to nothing."""
        each = (separation.last - separation.began) / separation.done
        whole = each * separation.windows * (1 + AFTER_SEPARATING)
        behind = each * separation.done
        under_way = math.inf if separation.done == separation.windows else each
        left = whole - behind - min(self._clock() - separation.last, under_way)
        return whole, max(left, 0.0)

    def _add(self, path: Path, cancel: threading.Event) -> None:
        draft, problem = None, None
        try:
            draft = self._library.draft(path, self)
        except CancelledError:
            problem = None  # nothing of it is kept, and nothing went wrong
        except AdamusError as refused:
            problem = str(refused)
        except Exception as failure:  # noqa: BLE001 - whatever else stops it is said, and logged
            log.exception("a song could not be added")
            problem = f"{NOT_ADDED}: {failure}"
        if draft is not None and cancel.is_set():  # cancelled as it ended: nothing is kept
            self._library.discard(draft.id)
            draft = None
        with self._lock:
            self._ended, self._draft, self._problem = True, draft, problem
