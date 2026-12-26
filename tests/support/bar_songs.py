"""Songs told bar by bar, for the tests of the form, the map, the holds and the conductor: how
each bar sounds, which chord it plays and how loud it is, as the analysis
(song_analysis.slice_features) would tell it, without any audio; and how they are placed in the
music, all as on the grid.

In a song told by a word, each letter is a bar: bars of one letter sound the same and play the
same chord, bars of two letters sound as unlike as any two of different letters, each a band of
its own LOUD_DB over QUIET_DB, and play different chords (one pitch class each). Its vocals are
told by a word too, a space a bar they are silent in.

Any song can also be mapped to play straight on (played_straight), for the tests of what plays it
rather than of where it goes."""

from string import ascii_uppercase

import numpy as np

from adamus.riff_holds import RiffHolds
from adamus.song_analysis import MELS, PITCH_CLASSES, SLICES, Analysis, power_of
from adamus.song_form import BAR_BEATS, NO_BAR, SongForm, regular_places
from adamus.song_map import RUNWAY_MOST, SongMap, planned
from adamus.song_timing import UNKNOWN, Timing
from adamus.stems import VOICE

BEAT_S = 0.5
LOUD_DB, QUIET_DB, SILENT_DB = -20.0, -40.0, -80.0
BED = "bass"  # the one stem of a song told by a word
LOW_HZ, HIGH_HZ = 100.0, 2000.0  # as high as it sounds: the bed, and the vocals
# Two riffs of eight bars, each of two that come round (A B, C D), between an intro and an outro
# of two bars each.
TWO_RIFFS = "IJ" + "AB" * 4 + "CD" * 4 + "EF"
# One riff of two bars twelve times between them: it goes back at its seam from bar 23 to bar 7.
ONE_RIFF = "IJ" + "AB" * 12 + "EF"
# Three sections of a riff of two bars each, the first beginning at bar 2.
THREE_SECTIONS = "IJ" + "AB" * 6 + "CD" * 6 + "GH" * 6 + "EF"


def told(
    word: str, chords: str | None = None, levels: list[float] | None = None,
    sung: str | None = None,
) -> Analysis:  # fmt: skip
    """The song of BED alone that ``word`` tells bar by bar (see above), its chords as ``chords``
    tells them where they differ, each bar ``levels`` dB loud (0 dB if not told), its vocals as
    ``sung`` tells them, if it is told."""
    count = len(word) * BAR_BEATS
    beats = (np.arange(count + 1) * BEAT_S).tolist()
    level = np.repeat(levels or [0.0] * len(word), BAR_BEATS * SLICES)
    pitch = np.array([ascii_uppercase.index(letter) % PITCH_CLASSES for letter in chords or word])
    chroma = (np.arange(PITCH_CLASSES)[:, None] == np.repeat(pitch, BAR_BEATS * SLICES)).astype(
        float
    )
    timbre, loud = {BED: spectrum(word)}, {BED: level.tolist()}
    names = [BED] if sung is None else [BED, VOICE]
    if sung is not None:
        timbre[VOICE] = spectrum(sung)
        loud[VOICE] = np.repeat([SILENT_DB if letter == " " else 0.0 for letter in sung],
                                BAR_BEATS * SLICES).tolist()  # fmt: skip
    register = {BED: LOW_HZ, VOICE: HIGH_HZ}
    return Analysis(
        beats=beats, downbeats=list(range(0, count, BAR_BEATS)), pauses=[], gaps=[],
        line_ends=[],
        unheard={name: [] for name in names}, register={name: register[name] for name in names},
        power={BED: power_of(level[::SLICES]).tolist(),
               **({VOICE: [1.0] * count} if sung is not None else {})},
        timbre=timbre, level=loud, chroma=chroma.tolist(),
    )  # fmt: skip


def spectrum(word: str) -> list[list[float]]:
    """The log-mel of a stem playing ``word``, slice by slice [MELS x slices]: each letter LOUD_DB
    in a band of its own over QUIET_DB, a space SILENT_DB in every band."""
    bars = []
    for letter in word:
        if letter == " ":
            bars.append(np.full(MELS, SILENT_DB))
        else:
            bars.append(
                np.where(np.arange(MELS) == ascii_uppercase.index(letter), LOUD_DB, QUIET_DB)
            )
    return np.repeat(np.array(bars).T, BAR_BEATS * SLICES, axis=1).tolist()


def on_the_grid(bars: int) -> Timing:
    """Timing of ``bars`` bars all placed in the music against each other, as the grid has them."""
    return Timing(np.zeros(bars), np.zeros(bars, dtype=int), np.zeros(0), 1000.0)


def not_placed(bars: int) -> Timing:
    """Timing of ``bars`` bars none of which is placed in the music."""
    return Timing(np.full(bars, np.nan), np.full(bars, UNKNOWN), np.zeros(0), 1000.0)


def mapped(
    song: Analysis, bed_heard: list[bool] | None = None, timing: Timing | None = None
) -> SongMap:
    """The map of ``song``, its bed heard at rest in the bars ``bed_heard`` (all if not told),
    placed in the music as ``timing`` says (all on the grid if not told)."""
    form = SongForm(song)
    bars = len(form.bars)
    heard = np.ones(bars, dtype=bool) if bed_heard is None else np.array(bed_heard)
    return planned(form, song, heard, on_the_grid(bars) if timing is None else timing)


def played_straight(song: Analysis, start: int = 0) -> SongMap:
    """The map of ``song`` that plays it straight on, at rest as in focus, from the bar ``start``
    to its end and on from that bar again, its vocals cut there: no jump, no hole, no riff held,
    the bed heard at rest in every bar, none placed in the music against another; of a song told
    by its beats alone, as the tests of the mixer tell it."""
    beats = len(song.beats) - 1
    bars = np.flatnonzero(regular_places(beats, song.downbeats, BAR_BEATS) == 0)  # as the form has
    bar_s = np.diff(np.append(np.array(song.beats)[bars], song.beats[-1]))
    count = len(bars)
    every, none = np.ones(count, dtype=bool), np.zeros((count, count), dtype=bool)
    holds = RiffHolds(
        np.zeros(count, int), np.zeros(count, int), np.full(count, NO_BAR), np.zeros(count, int),
        np.array([count]), np.array([bar_s.sum()]), bar_s,
    )  # fmt: skip
    after = np.append(np.arange(1, count), start)
    return SongMap(
        bars=bars, count=beats, focus_jumps=none, rest_jumps=none,
        skips=np.full(count, NO_BAR), bed_heard=every, safe=every,
        runway=np.full(count, RUNWAY_MOST), seam=(count, start), after=after,
        sings_through=False, start=start, holds=holds, timing=not_placed(count),
    )  # fmt: skip
