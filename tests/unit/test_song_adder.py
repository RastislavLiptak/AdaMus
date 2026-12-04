"""song_adder: a song added in a thread of its own, as the app follows it: the step it is at, how
much is done and how long the rest takes, its draft or why there is none; cancelled."""

import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from adamus.errors import AdamusError
from adamus.server.song_adder import AFTER_SEPARATING, BUSY, UNFINISHED, Adding, SongAdder
from adamus.song_library import ANALYSING, READING, SEPARATING, STORING, Song, Told
from tests.support.waiting import wait_until

DRAFT = Song(id="d1", title="Song", artist=None, duration_s=1.0, loudness=[], stems={}, cover=None)
WINDOWS = 10
RECORDING = Path("song.m4a")
LOOK_S = 0.001  # how often a separation held looks whether it is cancelled
PATIENCE_S = 10  # the longest a test waits for the adding, which answers at once


class Clock:
    """The time as the test sets it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Scripted:
    """A library whose adding does, step by step, what the test tells it, and gives DRAFT once
    told to end; the drafts it discarded."""

    def __init__(self) -> None:
        self._steps: queue.Queue[Callable[[Told], None] | None] = queue.Queue()
        self.discarded: list[str] = []

    def draft(self, path: Path, told: Told) -> Song:
        while (step := self._steps.get()) is not None:
            step(told)
        return DRAFT

    def discard(self, draft_id: str) -> None:
        self.discarded.append(draft_id)

    def does(self, step: Callable[[Told], None]) -> None:
        """Let the adding do ``step``, and wait until it has (or what it raised has ended it)."""
        done = threading.Event()

        def doing(told: Told) -> None:
            try:
                step(told)
            finally:
                done.set()

        self._steps.put(doing)
        assert done.wait(PATIENCE_S), "the adding did not take the step"

    def ends(self, adder: SongAdder) -> None:
        """Let the adding end, and wait until it has."""
        self.lets_it_end()
        ended(adder)

    def lets_it_end(self) -> None:
        self._steps.put(None)


def how(adder: SongAdder) -> Adding:
    """How the song being added goes, as one is."""
    told = adder.adding()
    assert told is not None
    return told


def ended(adder: SongAdder) -> None:
    wait_until(lambda: how(adder).ended, "the adding did not end", PATIENCE_S)


@pytest.fixture
def adder():
    clock, library = Clock(), Scripted()
    yield SongAdder(library, clock), library, clock
    library.lets_it_end()  # a song still being added ends with the test


def test_before_a_song_is_begun_there_is_nothing_to_tell_or_cancel(adder):
    songs, _, _ = adder
    assert songs.adding() is None
    songs.cancel()
    songs.wait(0)


def test_how_long_it_takes_is_told_once_a_window_is_separated(adder):
    songs, library, clock = adder
    begun = songs.start(RECORDING)
    assert (begun.step, begun.done, begun.seconds_left, begun.ended) == (READING, None, None, False)
    clock.now = 10.0
    library.does(lambda told: told.separating(0, WINDOWS))
    unknown = how(songs)
    assert (unknown.step, unknown.done, unknown.seconds_left) == (SEPARATING, None, None)
    clock.now = 15.0  # a window of 5 s
    library.does(lambda told: told.separating(1, WINDOWS))
    told = how(songs)
    left = 5.0 * (WINDOWS - 1) + AFTER_SEPARATING * 5.0 * WINDOWS
    assert told.seconds_left == pytest.approx(left)
    assert told.done == pytest.approx(5.0 / (5.0 + left))  # of the separation, and what follows
    clock.now = 17.0  # counted down as the next window is separated
    assert how(songs).seconds_left == pytest.approx(left - 2.0)


def test_how_far_it_is_is_told_however_quick_the_windows_are(adder):
    """In no time at all, nearly done; in a twentieth of a second each, as far as it is."""
    songs, library, clock = adder
    songs.start(RECORDING)
    library.does(lambda told: told.separating(0, WINDOWS))
    library.does(lambda told: told.separating(1, WINDOWS))
    assert (how(songs).done, how(songs).seconds_left) == (UNFINISHED, 0.0)
    clock.now = 0.1
    library.does(lambda told: told.separating(2, WINDOWS))
    assert how(songs).done == pytest.approx(2 / (WINDOWS * (1 + AFTER_SEPARATING)))


def test_a_window_that_takes_longer_holds_what_is_shown_which_never_goes_back(adder):
    songs, library, clock = adder
    songs.start(RECORDING)
    library.does(lambda told: told.separating(0, WINDOWS))
    clock.now = 1.0  # a quick first window
    library.does(lambda told: told.separating(1, WINDOWS))
    clock.now = 2.0  # the second, as long, under way
    held = how(songs)
    clock.now = 20.0  # it takes longer: counted down no further
    assert how(songs) == held
    library.does(lambda told: told.separating(2, WINDOWS))  # the rest expected to take longer
    later = how(songs)
    assert later.seconds_left is not None and held.seconds_left is not None
    assert later.done == pytest.approx(held.done) and later.seconds_left > held.seconds_left


def test_after_the_separation_what_is_left_is_its_share_of_it(adder):
    songs, library, clock = adder
    songs.start(RECORDING)
    library.does(lambda told: told.separating(0, WINDOWS))
    clock.now = 100.0
    library.does(lambda told: told.separating(WINDOWS, WINDOWS))
    library.does(lambda told: told.step(STORING))
    stored = how(songs)
    assert stored.seconds_left == pytest.approx(AFTER_SEPARATING * 100.0)
    assert stored.done is not None and stored.done > 0.9  # the separation takes nearly all of it
    library.does(lambda told: told.step(ANALYSING))
    clock.now = 100.0 + 2 * AFTER_SEPARATING * 100.0  # it takes longer than it was expected to
    late = how(songs)
    assert (late.step, late.seconds_left, late.done) == (ANALYSING, 0.0, UNFINISHED)


def test_once_it_has_ended_its_draft_is_given_and_another_song_can_be_added(adder):
    songs, library, _ = adder
    songs.start(RECORDING)
    with pytest.raises(AdamusError, match=BUSY):
        songs.start(RECORDING)
    library.ends(songs)
    done = how(songs)
    assert (done.draft, done.problem, done.done) == (DRAFT, None, 1.0)
    songs.cancel()  # once it has ended, its draft is the app's
    assert library.discarded == [] and how(songs).draft == DRAFT
    assert songs.start(RECORDING).ended is False


def test_what_cannot_be_added_says_why(adder):
    songs, library, _ = adder
    songs.start(RECORDING)

    def refused(told: Told) -> None:
        raise AdamusError("song.m4a is not a song")

    library.does(refused)
    ended(songs)
    assert (how(songs).draft, how(songs).problem) == (None, "song.m4a is not a song")


def test_a_failure_nobody_foresaw_is_said_too(adder):
    songs, library, _ = adder
    songs.start(RECORDING)

    def broken(told: Told) -> None:
        raise ValueError("a bug")

    library.does(broken)
    ended(songs)
    assert how(songs).problem == "The song could not be added: a bug"  # as the operator reads it


def test_a_cancel_is_answered_at_once_and_the_adding_stops_where_it_is(adder):
    songs, library, _ = adder
    songs.start(RECORDING)
    library.does(lambda told: told.separating(0, WINDOWS))

    def held(told: Told) -> None:
        for _ in range(round(PATIENCE_S / LOOK_S)):  # until the cancel stops it, where it is
            told.separating(1, WINDOWS)  # told how far it is
            time.sleep(LOOK_S)

    stopping = threading.Thread(target=library.does, args=(held,))
    stopping.start()
    songs.cancel()
    stopping.join(PATIENCE_S)
    assert not stopping.is_alive(), "the cancel was not answered"
    ended(songs)
    assert (how(songs).draft, how(songs).problem) == (None, None) and library.discarded == []


def test_a_draft_made_as_the_cancel_came_is_discarded(adder):
    songs, library, _ = adder
    songs.start(RECORDING)
    library.does(lambda told: songs.cancel())  # told nothing since: the draft is made
    library.ends(songs)
    assert library.discarded == [DRAFT.id] and how(songs).draft is None


def test_a_song_being_added_does_not_keep_the_program_from_ending(adder):
    songs, _, _ = adder
    before = set(threading.enumerate())
    songs.start(RECORDING)
    adding = set(threading.enumerate()) - before
    assert adding and all(thread.daemon for thread in adding)


def test_waiting_ends_once_the_song_has(adder):
    songs, library, _ = adder
    songs.start(RECORDING)
    library.lets_it_end()
    songs.wait(PATIENCE_S)
    assert how(songs).ended
