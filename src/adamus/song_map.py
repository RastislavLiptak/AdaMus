"""What the music may do in a song: where it may jump, at rest and in focus, where its bed is heard
at rest and where rest can always go on from, the seam that keeps the song from ending, where it
skips a hole at rest and where it begins. The conductor (realtime.conductor) goes by it beat by
beat; the riffs rest holds are found by riff_holds.

A jump is made only on a downbeat, from a bar ``a`` to a bar ``b`` played where ``a`` would come,
and only inside a repetition: the PHRASE_BARS before ``a`` sound like those before ``b``, and those
from ``a`` like those from ``b``, the RECENT_BARS nearest the cut on either side each alike too, as
ALIKE allows at most (song_form). Cut points lie inside a repetition, on a diagonal of the
recurrence matrix of the beats (Plachouras and Miron, ICASSP 2023; RISE, Wang, Donahue and Jain,
ISMIR 2025); every jump heard in the tests of 2026-12-21 cost 1.05 or more, none up to 0.88 the
rule allowed was heard, and one judged by the bars before it alone was (page 5). In focus it is
judged by the whole band, at rest by the bed at its gains there (song_analysis.rest_of). Jumps are
made within the section they leave only: across sections the story breaks (RISE 2025; Beat It's
verse jumping late into the song, pages 5 and 6). None lands before the intro has ended, which
would start the song again, nor less than LEAST_JUMP bars away, which is not worth it; none leaves
a bar the song does not play (past its seam).

The bed is heard at rest in a bar where its melody at rest (realtime.rest_melody),
in its second loudest beat, so that a riff with a rest in it is not thin, is SILENT_DB under its
median bar at most (heard as silence 14-19 dB under, as a faint melody 6 dB under, pages 8 and 10),
or where it stops: it plays a beat as loud and is silent in every beat it is quieter in, MOSTLY
unheard or STOPPED_DB under its median bar, the song's own stop-time, not a faint stretch (Black or
White's hits and silences, played on at rest, were picked over looping the bars before them and over
the band carrying them, page 15, 2026-12-21; at 2:27 a trace of the bass is left between them, and
rest played on there was picked over going back for ever, 2026-12-24); and it falls silent in no
break longer than BREAK_S, which is the song's own and is played through (the vocals sing into such
a break, realtime.song_mixer).

The song never ends: at a seam it goes back, from the latest bar where the band still plays (no
more than FADING_DB under its median bar over the phrase before) by a quarter of the song at least
(LEAST_LOOP bars), where the band repeats itself across it (anywhere, not within a section, and
SEAM_ALIKE at most) and the vocals, if the song has any, either repeat too, so that they sing on
across it, or come back VOCAL_HOLE_S at most later or earlier than the song brings them back (a cut
between sentences, never within one); of those the latest, then the longest, but where one
goes from the start of a phrase to the start of another less than PHRASE_BARS before the latest,
that one. The phrases follow the sections as the bars follow the downbeats (song_form). Left in the
middle of a phrase, the song was heard to cut a riff in half (2026-12-23). Of the seams heard blind
(2026-12-24) this takes the one picked, or one as good, in each of the 8 songs of the library.
Vocals too sparse to tell their bars apart are taken as repeating nowhere. Where there is no such
seam, the song goes back from its last bar, which it does not play, to the end of its intro.
Past its seam nothing is played, so no jump lands there.

Rest skips a hole forward, as a film runs on while one is out: from the bar where the bed changes
into it (a sentence ends) to the bar where it is heard again (a sentence begins), each sought
within a bar of the hole's edges where it changes most, only where the two are placed in the music
against each other (song_timing; the grid alone was 55 ms off and heard, page 9 w4), and never past
the seam (looping back before it had focus hear again what it heard, or come back into the hole,
page 9 w1, w8).

A bar is safe where the bed is heard in it and rest can go on from it for ever, by the next bar or
an allowed jump to a safe bar: there rest can wait. The runway of a bar is how many bars the bed
is heard in from it on (RUNWAY_MOST at most).
"""

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from adamus.riff_holds import RiffHolds, riff_holds
from adamus.song_analysis import DECIBELS, Analysis, rest_of, rest_silences
from adamus.song_form import (
    ALIKE,
    BAR_BEATS,
    NO_BAR,
    PHRASE_BARS,
    UNLIKE,
    SongForm,
    mean_of,
    phrases_apart,
    regular_places,
    section_of,
)  # fmt: skip
from adamus.song_timing import Timing, timing_of
from adamus.stems import VOICE

RECENT_BARS = 2
LEAST_JUMP = 2
BREAK_S = 2.0
SILENT_DB = 12.0
# The stops of Black or White at 2:27 lie 36 dB under and more; a beat 31 dB under is still played,
# faintly (#thatPOWER at 2:58).
STOPPED_DB = 32.0
FADING_DB = 10.0
LEAST_LOOP = 16  # bars
LOOP_SHARE = 4  # the seam goes back by this share of the song at least
# How unlike the band may be across a seam, a little more than across the jumps within a section:
# at 0.77 the start of a phrase was picked blind over the middle of one at 0.71 (2026-12-24).
SEAM_ALIKE = 0.78
# Seams whose vocals came back up to 1.3 s late were heard as good, 1.6 and 1.8 s late as broken
# (2026-12-24).
VOCAL_HOLE_S = 1.4
HEARD_BEFORE_S = 0.05  # a line ends where the vocals are heard this long before their pause
SECOND_LOUDEST = -2
RUNWAY_MOST = 64
MOSTLY = 0.5  # a beat is silent where the bed is unheard in this share of it at least
UNIT_S = 1e-9  # added to the length of a beat, which may be none
GAIN_DB = 2 * DECIBELS  # decibels of a gain (of an amplitude) are this many times its logarithm


@dataclass(frozen=True)
class SongMap:
    """What the music may do in a song (see above), its bars counted from 0."""

    bars: np.ndarray  # the beat each bar begins on
    count: int  # whole beats
    focus_jumps: np.ndarray  # [bars x bars]: in focus the band may play bar b where bar a comes
    rest_jumps: np.ndarray  # the same for the bed at rest
    skips: np.ndarray  # of each bar, the bar rest skips a hole to where it comes to it, or NO_BAR
    bed_heard: np.ndarray  # of each bar, whether the bed is heard in it at rest
    safe: np.ndarray  # of each bar, whether rest can go on from it for ever
    runway: np.ndarray  # of each bar, how many bars the bed is heard in from it on
    seam: tuple[int, int]  # the bar the song goes back at (past its last: at its end), and to
    after: np.ndarray  # of each bar, the bar the song plays after it
    sings_through: bool  # whether the vocals repeat across the seam too
    start: int  # the bar the music begins on
    holds: RiffHolds
    timing: Timing

    def bar_at(self, beat: int) -> int | None:
        """The bar ``beat`` begins, if it is a downbeat."""
        bar = int(np.searchsorted(self.bars, beat))
        return bar if bar < len(self.bars) and self.bars[bar] == beat else None

    def next_bar(self, beat: int) -> int:
        """The bar whose downbeat the song comes to first after ``beat``."""
        bar = int(np.searchsorted(self.bars, beat, side="right"))
        return self.seam[1] if bar >= self.seam[0] else bar

    def ways_out(self, bar: int, jumps: np.ndarray) -> np.ndarray:
        """Of each bar, whether rest may leave ``bar`` for it by ``jumps`` [bars x bars] or by
        skipping its hole."""
        out = jumps[bar].copy()
        if self.skips[bar] != NO_BAR:
            out[self.skips[bar]] = True
        return out

    def seam_beats(self) -> tuple[int, int]:
        """The beat the song goes back at, which it does not play, and the beat it goes back
        to: the end of the song where the seam lies past its last bar."""
        end, back = self.seam
        return (int(self.bars[end]) if end < len(self.bars) else self.count), int(self.bars[back])

    def beat_after(self, beat: int) -> int:
        """The beat the song plays after ``beat``, going back at its seam and at its end."""
        end, back = self.seam_beats()
        return back if beat + 1 in (end, self.count) else beat + 1

    def sings_across(self, beat: int, to: int) -> bool:
        """Whether the vocals sing on where the song goes from ``beat`` to the beat ``to``: across
        its seam where they repeat there, never across a jump."""
        return self.sings_through and (beat + 1, to) == self.seam_beats()


def map_of(analysis: Analysis, band: np.ndarray, rate: int, melody: np.ndarray) -> SongMap:
    """The SongMap of the song ``analysis`` tells, its band ``band`` (mono at ``rate``) and its
    bed's melody at rest ``melody`` in each beat (dB)."""
    form = SongForm(analysis)
    return planned(
        form, analysis, heard_at_rest(form, analysis, melody), timing_of(form, band, rate)
    )


def planned(form: SongForm, analysis: Analysis, bed_heard: np.ndarray, timing: Timing) -> SongMap:
    """The SongMap of the song of ``form`` and ``analysis``, its bed heard at rest in the bars
    ``bed_heard``, placed in the music as ``timing`` says."""
    count = len(form.bars)
    bed = {name: GAIN_DB * np.log10(gain) for name, gain in rest_of(analysis).items()
           if name != VOICE and gain > 0}  # fmt: skip
    band_unlike, bed_unlike = form.distance(), form.distance(bed)
    band_cost = jump_cost(band_unlike)
    starts = form.section_starts()
    start = next((bar for bar in [0, *starts] if bed_heard[bar]), 0)
    intro_end = next((bar for bar in starts if bar >= start + PHRASE_BARS), start)
    apart = np.abs(np.subtract.outer(np.arange(count), np.arange(count))) >= LEAST_JUMP
    landing = apart & (np.arange(count) >= intro_end)[None, :]
    seams = landing & (band_cost <= SEAM_ALIKE)
    seam, sings_through = seam_of(form, analysis, seams, starts, intro_end)
    section = section_of(count, starts)
    played = np.arange(count) < seam[0]
    within = (section[:, None] == section[None, :]) & played[:, None] & played[None, :]
    focus_jumps = landing & (band_cost <= ALIKE) & within
    rest_jumps = landing & (jump_cost(bed_unlike) <= ALIKE) & within
    skips = hole_skips(bed_heard, seam, intro_end, bed_unlike, band_unlike, timing)
    leaves = rest_jumps.copy()
    leaves[skips != NO_BAR, skips[skips != NO_BAR]] = True
    after = np.array([seam[1] if bar + 1 in (seam[0], count) else bar + 1 for bar in range(count)])
    safe = safe_bars(bed_heard, after, leaves)
    runway = runways(bed_heard, after)
    holds = riff_holds(form, bed_unlike, rest_jumps, focus_jumps, safe, timing)
    return SongMap(
        bars=form.bars, count=form.count, focus_jumps=focus_jumps, rest_jumps=rest_jumps,
        skips=skips, bed_heard=bed_heard, safe=safe, runway=runway, seam=seam, after=after,
        sings_through=sings_through, start=start, holds=holds, timing=timing,
    )  # fmt: skip


def jump_cost(unlike: np.ndarray) -> np.ndarray:
    """[bars x bars] how unlike a jump from bar a to bar b sounds (see above), from how unlike
    any two bars are; infinite where a phrase is missing on either side."""
    count = len(unlike)
    inner, before, after = phrases_apart(unlike)
    sides = [mean_of(before), *before[:RECENT_BARS], mean_of(after), *after[:RECENT_BARS]]
    cost = np.full((count, count), np.inf)
    cost[np.ix_(inner, inner)] = np.max(np.array(sides), axis=0)
    return cost


def heard_at_rest(form: SongForm, analysis: Analysis, melody: np.ndarray) -> np.ndarray:
    """Of each bar of ``form``, whether its bed is heard at rest (see above), its melody at rest
    ``melody`` in each beat (dB)."""
    whole = form.bars + BAR_BEATS <= len(melody)
    level = np.array([np.sort(melody[bar : bar + BAR_BEATS])[SECOND_LOUDEST] if ok else -np.inf
                      for bar, ok in zip(form.bars, whole, strict=True)])  # fmt: skip
    silences = rest_silences(analysis)
    holes = [(a, b) for a, b in silences if b - a > BREAK_S]
    open_ = np.array([not any(a < end and begin < b for a, b in holes)
                      for begin, end in itertools.pairwise(form.edges)])  # fmt: skip
    usual = np.median(level[whole]) if whole.any() else 0.0
    loud = melody >= usual - SILENT_DB
    unheard = silent_shares(form.times[: len(melody) + 1], silences) >= MOSTLY
    kept = loud | unheard | (melody <= usual - STOPPED_DB)
    stops = np.array([ok and loud[bar : bar + BAR_BEATS].any() and kept[bar : bar + BAR_BEATS].all()
                      for bar, ok in zip(form.bars, whole, strict=True)])  # fmt: skip
    return whole & open_ & ((level >= usual - SILENT_DB) | stops)


def silent_shares(times: np.ndarray, silences: list[list[float]]) -> np.ndarray:
    """Of each beat from each of ``times`` (s) to the next, the share of it ``silences`` cover."""
    begins, ends = times[:-1], times[1:]
    covered = np.zeros(len(begins))
    for a, b in silences:
        covered += np.clip(np.minimum(ends, b) - np.maximum(begins, a), 0.0, None)
    return covered / np.maximum(ends - begins, UNIT_S)


def seam_of(
    form: SongForm, analysis: Analysis, seams: np.ndarray, starts: list[int], intro_end: int
) -> tuple[tuple[int, int], bool]:
    """The seam the song goes back at (see above), one of ``seams`` [bars x bars], its sections
    beginning at ``starts``, and whether its vocals sing on across it; where there is none, from
    its last bar to the end of its intro."""
    count, whole = len(form.bars), form.whole
    level = np.array([form.band_level[bar : bar + BAR_BEATS].mean() if ok else -np.inf
                      for bar, ok in zip(form.bars, whole, strict=True)])  # fmt: skip
    playing = whole & (level >= np.median(level[whole]) - FADING_DB) if whole.any() else whole
    played = np.flatnonzero(playing[: count - 1])
    last = played[-1] + 1 if len(played) else count - 1
    least = max(LEAST_LOOP, (last - intro_end) // LOOP_SHARE)
    repeated, edges = vocals_repeat(form, analysis), form.edges
    back_late = singer_back_late(analysis)
    found = []
    for a in range(last, PHRASE_BARS - 1, -1):
        if not playing[a - PHRASE_BARS : a].all():
            continue
        for b in np.flatnonzero(seams[a]):
            if b > a - least:
                continue
            late = back_late(float(edges[a]), float(edges[b]))
            if repeated[a, b] or abs(late) <= VOCAL_HOLE_S:
                found.append((int(a), int(b)))  # the latest first, of each the longest first
    if not found:
        return (count - 1, intro_end), False
    latest, begins = found[0], regular_places(count, starts, PHRASE_BARS) == 0
    at_phrases = ((a, b) for a, b in found
                  if latest[0] - a < PHRASE_BARS and begins[a] and begins[b])  # fmt: skip
    seam = next(at_phrases, latest)
    return seam, bool(repeated[seam])


def vocals_repeat(form: SongForm, analysis: Analysis) -> np.ndarray:
    """[bars x bars] whether the vocals sing on across a cut from bar a to bar b (see above):
    anywhere in a song without them."""
    count = len(form.bars)
    if VOICE not in analysis.timbre:
        return np.ones((count, count), dtype=bool)
    vocals = form.vocals_distance()
    if vocals is None:  # too sparse to tell their bars apart
        return np.zeros((count, count), dtype=bool)
    return jump_cost(vocals) <= ALIKE


def singer_back_late(analysis: Analysis) -> Callable[[float, float], float]:
    """How much later than in the song the singer comes back across a cut from ``cut_s`` to
    ``land_s``: they end their line before it, where the mixer takes them out, and come in at the
    next line after it, where in the song they would have sung again at the next line after that
    end. Lines begin and end only where the vocals are heard: in a long stretch without singing
    the pauses part around the bleed of the other instruments in the stem (IYWB's seam counted
    1.5 s where 5.1 s were heard, page 8)."""
    unheard = analysis.unheard.get(VOICE, [])

    def heard(t: float) -> bool:
        return not any(a <= t < b for a, b in unheard)

    begins = [end for _, end in analysis.pauses if heard(end)]
    ends = [begin for begin, _ in analysis.pauses if heard(begin - HEARD_BEFORE_S)]

    def late(cut_s: float, land_s: float) -> float:
        before = [t for t in ends if t <= cut_s]
        after = [t for t in begins if t >= land_s]
        if not before or not after:
            return np.inf
        end = max(before)
        own = min([t for t in begins if t >= end], default=np.inf) - end
        return cut_s - end + (min(after) - land_s) - own

    return late


def hole_skips(
    bed_heard: np.ndarray, seam: tuple[int, int], intro_end: int, bed_unlike: np.ndarray,
    band_unlike: np.ndarray, timing: Timing,
) -> np.ndarray:  # fmt: skip
    """Of each bar, the bar rest skips a hole to where it comes to it, or NO_BAR (see above)."""
    skips = np.full(len(bed_heard), NO_BAR)
    bed, band = np.nan_to_num(bed_unlike, nan=UNLIKE), np.nan_to_num(band_unlike, nan=UNLIKE)
    for hole in range(max(intro_end, 1), seam[0]):
        if bed_heard[hole] or not bed_heard[hole - 1]:
            continue
        back = next((bar for bar in range(hole, seam[0]) if bed_heard[bar]), None)
        if back is None:  # the song runs on by the hole only: Winner skipped a whole section
            continue
        ends = [bar for bar in range(max(intro_end + 1, hole - 1), hole + 1) if bed_heard[bar - 1]]
        begins = [bar for bar in range(back, min(seam[0], back + 2)) if bed_heard[bar]]
        if not ends:
            continue
        a = max(ends, key=lambda bar: bed[bar - 1, bar])
        b = max(begins, key=lambda bar: band[bar - 1, bar])
        if timing.placed_together(a, b):
            skips[a] = b
    return skips


def safe_bars(bed_heard: np.ndarray, after: np.ndarray, leaves: np.ndarray) -> np.ndarray:
    """The bars rest can go on from for ever (see above): played after ``after`` each, leaving
    each bar a by the jumps ``leaves`` [bars x bars] allows."""
    safe = bed_heard.copy()
    for _ in range(len(bed_heard)):  # each round but the last finds a bar is not
        lost = [bar for bar in np.flatnonzero(safe)
                if not (safe[after[bar]] or (safe & leaves[after[bar]]).any())]  # fmt: skip
        if not lost:
            break
        safe[lost] = False
    return safe


def runways(bed_heard: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Of each bar, how many bars the bed is heard in from it on, RUNWAY_MOST at most."""
    found = np.zeros(len(bed_heard), dtype=int)
    for bar in range(len(bed_heard)):
        on = bar
        for heard in range(RUNWAY_MOST + 1):
            found[bar] = heard
            if heard == RUNWAY_MOST or not bed_heard[on]:
                break
            on = after[on]
    return found
