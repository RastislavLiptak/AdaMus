"""A song in stems with a known beat and known phrases, for the tests of the library, the mixer
and the player.

The song is silent for its first and last SILENCE_S. Between, its drums click on every beat at
TEMPO_BPM, with a low thump on the first beat of each bar as a kick drum gives it; its bass and
its other part hold a low and a middle tone, in two sections of SECTION_BARS bars as A B A B,
each on tones of its own (A_HZ, B_HZ), so that the song can jump from one A or B into the
other; its vocals sing a high tone in phrases of PHRASE_S, each followed by a pause of PAUSE_S.
Its mixture is the four added up.

The recordings in SONGS_DIR hold this song, made once from ``stems_audio`` (AAC, as a song is
downloaded) by afconvert, the tags and the picture of TAGGED written with mutagen, which is no
dependency of the project. TAGGED is called TITLE, by ARTIST, and carries a PNG picture;
UNTAGGED carries no tags at all. VIDEO is a video of it, a picture of 16 x 16 pixels and the
sound of UNTAGGED encoded again, written once with AVFoundation. The separation of the tests
(separated) gives the stems of this song, as the model would give those of a real one.
"""

import time
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
import yaml

from adamus import song_library
from adamus.song_models import stem_separator

RATE = 44100  # Hz: not the player's rate, so that a song is converted as a real one is
TEMPO_BPM = 120.0
BEAT_S = 60.0 / TEMPO_BPM
BEATS_PER_BAR = 4
SECTION_BARS = 4
SECTIONS = 4  # A B A B
SILENCE_S = 1.0  # at either end
SECONDS = 2 * SILENCE_S + SECTIONS * SECTION_BARS * BEATS_PER_BAR * BEAT_S
PHRASE_S, PAUSE_S = 2.0, 1.0  # of the vocals
CLICK_HZ, THUMP_HZ = 2000.0, 60.0
CLICK_S, THUMP_S = 0.03, 0.12
A_HZ = {"bass": 55.0, "other": 330.0}  # of each held part in the sections A
B_HZ = {"bass": 65.4, "other": 392.0}  # and in the sections B: a third higher
VOICE_HZ = 440.0
DRUMS, BASS, OTHER, VOICE = 0.4, 0.2, 0.1, 0.2  # levels: added up they stay below full scale
# how high each stem sounds (song_analysis.register_of), in its sections A: the drums click
REGISTER = {"drums": CLICK_HZ, "bass": A_HZ["bass"], "other": A_HZ["other"], "vocals": VOICE_HZ}
FADE = 4.0  # a drum sound dies away this many times faster than it lasts
EDGE_S = 0.01  # a held tone begins and ends over this long, without a click


def _stem_separator_config() -> Path:
    """The configuration of the stem separator, as its package carries it: found without importing
    the package, which brings torch, so that what imports the stand-in song does not wait for it."""
    package = find_spec("bs_roformer")
    assert package is not None and package.origin is not None, "the separation is installed"
    return Path(package.origin).parent / "configs" / stem_separator.STEM_SEPARATOR_CONFIG


# the stems it gives
SEPARATED = tuple(yaml.safe_load(_stem_separator_config().read_text())["training"]["instruments"])
STEMS = ("drums", "bass", "other", "vocals")  # of the song: four of them
WINDOWS = 4  # the stand-in separation tells of so many windows, as the model's are told of
SONGS_DIR = Path(__file__).parent / "songs"
TAGGED = SONGS_DIR / "tagged.m4a"
UNTAGGED = SONGS_DIR / "untagged.m4a"
VIDEO = SONGS_DIR / "video.mp4"
TITLE, ARTIST = "Synthetic Song", "AdaMus Tests"


def sounding_s() -> tuple[float, float]:
    return SILENCE_S, SECONDS - SILENCE_S


def beat_times() -> np.ndarray:
    start, end = sounding_s()
    return np.arange(start, end - BEAT_S / 2, BEAT_S)


def phrases() -> list[tuple[float, float]]:
    """Where the vocals sing, each phrase from its start to its end (s)."""
    start, end = sounding_s()
    starts = np.arange(start, end - PHRASE_S + PAUSE_S / 2, PHRASE_S + PAUSE_S)
    return [(float(a), float(a) + PHRASE_S) for a in starts]


def pauses() -> list[tuple[float, float]]:
    """Where the vocals are silent: before the first phrase, between two, after the last."""
    sung = phrases()
    edges = [0.0, *[edge for phrase in sung for edge in phrase], SECONDS]
    return list(zip(edges[::2], edges[1::2], strict=True))


def held(seconds: float, start: float, end: float, hz: float, level: float) -> np.ndarray:
    """A tone of ``hz`` from ``start`` to ``end`` in a song of ``seconds``."""
    out = np.zeros(round(seconds * RATE))
    a, b = round(start * RATE), round(end * RATE)
    t = np.arange(b - a) / RATE
    edge = np.clip(np.minimum(t, t[-1] - t) / EDGE_S, 0, 1)
    out[a:b] = level * np.sin(2 * np.pi * hz * t) * edge
    return out


def drums(seconds: float) -> np.ndarray:
    out = np.zeros(round(seconds * RATE))
    for index, start in enumerate(beat_times()):
        sounds = [(CLICK_HZ, CLICK_S)] + (
            [(THUMP_HZ, THUMP_S)] if index % BEATS_PER_BAR == 0 else []
        )
        for hz, length in sounds:
            t = np.arange(round(length * RATE)) / RATE
            at = round(start * RATE)
            out[at : at + len(t)] += DRUMS * np.sin(2 * np.pi * hz * t) * np.exp(-t / length * FADE)
    return out


def sections() -> list[tuple[float, float, dict[str, float]]]:
    """Each section of the song: where it begins and ends, and the tones of its held parts."""
    start, _ = sounding_s()
    length = SECTION_BARS * BEATS_PER_BAR * BEAT_S
    return [(start + i * length, start + (i + 1) * length, (A_HZ, B_HZ)[i % 2])
            for i in range(SECTIONS)]  # fmt: skip


def held_parts(seconds: float, part: str, level: float) -> np.ndarray:
    """The held part ``part``, section by section on its tone."""
    return np.sum([held(seconds, a, b, hz[part], level) for a, b, hz in sections()], axis=0)


def stems_audio(seconds: float = SECONDS) -> dict[str, np.ndarray]:
    """The mono tracks of the song by name: "mixture" and each of STEMS."""
    tracks = {
        "drums": drums(seconds),
        "bass": held_parts(seconds, "bass", BASS),
        "other": held_parts(seconds, "other", OTHER),
        "vocals": np.sum([held(seconds, a, b, VOICE_HZ, VOICE) for a, b in phrases()], axis=0),
    }
    assert tuple(tracks) == STEMS
    return {"mixture": np.sum(list(tracks.values()), axis=0), **tracks}


Separation = Callable[[np.ndarray, stem_separator.Told], dict[str, np.ndarray]]  # as stems_of


def separated(song: np.ndarray, told: stem_separator.Told) -> dict[str, np.ndarray]:
    """The stems of the song, stereo, as long as ``song`` [frames x 2], a recording of it: what
    the separation (stem_separator.stems_of) would give of it, which the tests do not wait for;
    ``told`` of each of its WINDOWS as the separation tells of the model's."""
    for done in range(WINDOWS + 1):
        told.separating(done, WINDOWS)
    frames = len(song)
    made = stems_audio(max(SECONDS, frames / RATE))
    return {name: np.repeat(made[name][:frames, None], 2, axis=1).astype(np.float32)
            for name in STEMS}  # fmt: skip


def held_after_first_window(held: Callable[[], bool], look_s: float) -> Separation:
    """``separated``, held after its first window while ``held`` says so, told again every
    ``look_s`` meanwhile, as a slow separation tells: a cancel stops it there."""

    class Holding:
        def __init__(self, told: stem_separator.Told) -> None:
            self._told = told

        def separating(self, done: int, windows: int) -> None:
            self._told.separating(done, windows)
            while True:  # until it is let go on, or a cancel stops it (what told raises)
                if done != 1 or not held():
                    return
                time.sleep(look_s)
                self._told.separating(done, windows)

    return lambda song, told: separated(song, Holding(told))


def separating(
    patch: pytest.MonkeyPatch, separating_as: Separation = separated
) -> list[np.ndarray]:
    """The separation of the library as a stand-in, ``separating_as``; every song it is given."""
    given: list[np.ndarray] = []

    def stems_of(song: np.ndarray, told: stem_separator.Told) -> dict[str, np.ndarray]:
        given.append(song)
        return separating_as(song, told)

    patch.setattr(song_library, "stems_of", stems_of)
    return given


class Told:
    """What the library tells as it adds a song (song_library.Told), kept: each step as it
    begins, and how many windows of the separation are done, of how many."""

    def __init__(self) -> None:
        self.steps: list[str] = []
        self.windows: list[tuple[int, int]] = []

    def step(self, step: str) -> None:
        self.steps.append(step)

    def separating(self, done: int, windows: int) -> None:
        self.windows.append((done, windows))
