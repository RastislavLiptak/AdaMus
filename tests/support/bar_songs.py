"""Songs told bar by bar, for the tests of the riffs, the conductor and the mixer: how each bar
sounds, which chord it plays and how loud it is, as the analysis (song_analysis.beat_features)
would tell it, without any audio.

In a song told by a word, each letter is a bar: bars of one letter sound the same and play the
same chord, bars of two letters sound as unlike as any two of different letters, each a band of
its own LOUD_DB over QUIET_DB, and play different chords (one pitch class each)."""

from dataclasses import replace
from string import ascii_uppercase

import numpy as np

from adamus.riffs import BAR_BEATS
from adamus.song_analysis import Analysis, power_of

BEAT_S = 0.5
LOUD_DB, QUIET_DB = -20.0, -40.0  # the band a letter sounds in, and the others
PITCH_CLASSES = 12
BED = "bass"  # the one stem of a song told by a word
SECOND = "piano"  # a second stem of the bed, where one is added
LOW_HZ = 100.0  # as high as it sounds: the bed
# Two riffs of eight bars, each of two that come round (A B, C D), between an intro and an outro
# of two bars each.
TWO_RIFFS = "IJ" + "AB" * 4 + "CD" * 4 + "EF"


def features(
    count: int, sounds: list[list[float]], chords: list[int], names: tuple[str, ...]
) -> tuple[list[int], dict[str, list[list[float]]], list[list[float]]]:
    """The downbeats, the sound of each of ``names`` (all alike) and the harmony of a song of
    ``count`` beats in bars of BAR_BEATS, each bar sounding as ``sounds`` says (dB in each band)
    and playing the pitch class ``chords`` says."""
    bar = np.arange(count) // BAR_BEATS
    spectrum = np.array(sounds, dtype=float)[bar].T  # [bands x beats]
    harmony = (np.arange(PITCH_CLASSES)[:, None] == np.array(chords)[bar]).astype(float)
    sound = {name: spectrum.tolist() for name in names}
    return list(range(0, count, BAR_BEATS)), sound, harmony.tolist()


def told(word: str, chords: str | None = None, levels: list[float] | None = None) -> Analysis:
    """The song of BED alone that ``word`` tells bar by bar (see above), its chords as ``chords``
    tells them where they differ, each bar ``levels`` dB loud (0 dB if not told)."""
    count = len(word) * BAR_BEATS
    beats = (np.arange(count + 1) * BEAT_S).tolist()
    sounds = [[LOUD_DB if band == letter else QUIET_DB for band in ascii_uppercase]
              for letter in word]  # fmt: skip
    pitch = [ascii_uppercase.index(letter) % PITCH_CLASSES for letter in chords or word]
    downbeats, sound, harmony = features(count, sounds, pitch, (BED,))
    level = np.repeat(levels or [0.0] * len(word), BAR_BEATS)
    return Analysis(
        beats=beats, downbeats=downbeats, pauses=[], gaps=[], unheard={BED: []},
        register={BED: LOW_HZ}, power={BED: power_of(level).tolist()}, sound=sound,
        harmony=harmony,
    )  # fmt: skip


def with_second(song: Analysis, levels: list[float]) -> Analysis:
    """``song`` with SECOND in its bed too, sounding as BED does, each bar ``levels`` dB loud."""
    level = np.repeat(levels, BAR_BEATS)
    return replace(
        song, unheard={**song.unheard, SECOND: []}, register={**song.register, SECOND: LOW_HZ},
        power={**song.power, SECOND: power_of(level).tolist()},
        sound={**song.sound, SECOND: song.sound[BED]},
    )  # fmt: skip
