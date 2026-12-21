"""The riffs rest holds: rest slows the story of the song down. It finishes what is under way and
then holds a block of a riff first heard at rest, playing it and going back to its start, as long
as the song itself lets that riff go on; then it plays on from where the block ends, and holds next
only a riff that is another. Focus goes on from wherever rest is, and never hears again what it
heard (the owner, 2026-12-21).

A block is a phrase of BLOCKS bars, the longest first (DJ practice: loops of 4 or 8 bars; RISE,
Wang, Donahue and Jain, ISMIR 2025: steps of whole measures; longer loops hide their repetition,
Worrall 2025), that the song plays at least twice in a row, so that it is a whole riff: a block of
6 bars of a riff of 4 never repeats. Rest holds it as many times in a row as the song ever plays
it, and within the run of that riff no longer than the song plays the run: no fixed number of
repetitions exists in music practice (a vamp is repeated until it is ready, in the theatre), and
liking rises with what is heard in the background (Szpunar, Schellenberg and Pliner 2004).
#thatPOWER held 43 s of its run of 52 s was heard as right, IYWB 73 s of 54 s and Beat It 62 s of
21 s as too long (pages 12 to 14, 2026-12-21).

The block from bar ``b`` plays again from bar ``x`` where each of its bars is as alike as the song
varies a riff it repeats (the OWN_VARIATION percentile of how unlike a bar is the bar a phrase
before it where the bars around it repeat, ALIKE at most), with the same chords: a mean over the
block hid a bar 2.2 apart (IYWB 19), and a block repeating a fill every pass betrayed the loop
(Beat It 34, page 12). It is counted in the bed rest plays: in the whole band #thatPOWER's riff
would be held twice, where four times was heard as right. A bar goes on the run of a riff where
it is as alike as ALIKE one of the RUN_PERIODS bars before it; the same riff, a variation of it,
is where a block is ALIKE on average, CHORDS_ALIKE of its bars with the same chords (a turnaround
bar may differ).

Rest holds a block only where the music may go back from its end to its start (song_map: at rest
and in focus, which may come on the beat it goes back on), both placed in the music against each
other (song_timing; the grid alone was 55 ms off and heard), its bars safe and within one run.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from adamus.song_form import ALIKE, NO_BAR, PHRASE_BARS, SongForm
from adamus.song_timing import Timing

BLOCKS = (8, PHRASE_BARS)  # bars, the longest first
OWN_VARIATION = 90  # percentile
AROUND = (-2, -1, 1, 2)  # bars around one whose repetition tells how the song varies a riff
AROUND_ALIKE = ALIKE * 2 / 3  # how alike they are at most on average
CHORDS_ALIKE = 0.75
RUN_PERIODS = (1, 2, 4)
LEAST_TIMES = 2
UNIT_S = 1e-6  # seconds added bar by bar differ by their rounding
NO_RUN = -1


class Block(NamedTuple):
    """A block rest holds: the bar it goes back at, the bar it goes back to, and how many more
    times it may."""

    end: int
    start: int
    left: int


@dataclass(frozen=True)
class Holding:
    """What rest has played, as far as its holds go: the bar it has played on from whole, without
    a jump, since it began, the bar the next block begins at or after, the block it holds, and the
    run it is in (NO_RUN before any) and how long it has played it."""

    played_from: int
    next_from: int
    block: Block | None = None
    run: int = NO_RUN
    spent_s: float = 0.0

    def jumped(self, bar: int) -> "Holding":
        """As rest plays on from ``bar`` it jumped to: what it played before is behind, and it
        still holds next only a riff after the one it held."""
        return replace(self, played_from=bar, block=None)

    def wrapped(self, bar: int) -> "Holding":
        """As the song goes back at its seam to ``bar``: what rest played before is behind, and
        its bars, which it counted on, begin again."""
        return replace(self, played_from=bar, next_from=bar, block=None)


@dataclass(frozen=True)
class RiffHolds:
    """Of each bar of a song, the block rest may hold from it (its bars, 0 where none), how many
    times in a row the song plays that block, and the first bar on, block by block, that is not
    the same riff (NO_BAR where none); the run of each bar, and of each run the bar after its last
    and how long it lasts; how long each bar lasts (s)."""

    blocks: np.ndarray
    plays: np.ndarray
    beyond: np.ndarray
    run: np.ndarray
    run_end: np.ndarray
    run_s: np.ndarray
    bar_s: np.ndarray

    def at(self, holding: Holding, bar: int) -> tuple[Holding, int | None]:
        """What rest holds at the downbeat of ``bar``, and the bar it goes back to there, if it
        does: a block begins where rest has played whole from its first bar on, after the
        block held before."""
        block = holding.block
        if block is not None:
            if bar != block.end:
                return holding, None
            if block.left > 0 and self._room(holding, block.start, block.end):
                return replace(holding, block=block._replace(left=block.left - 1)), block.start
            holding = replace(holding, block=None, next_from=int(self.beyond[block.start]))
        whole = bar >= max(holding.played_from, holding.next_from)
        if whole and self.blocks[bar]:
            block = Block(bar + int(self.blocks[bar]), bar, int(self.plays[bar]) - 1)
            return replace(holding, block=block), None
        return holding, None

    def played(self, holding: Holding, bar: int) -> Holding:
        """``holding`` after rest has played ``bar``."""
        if self.run[bar] != holding.run:
            holding = replace(holding, run=int(self.run[bar]), spent_s=0.0)
        return replace(holding, spent_s=holding.spent_s + float(self.bar_s[bar]))

    def _room(self, holding: Holding, start: int, end: int) -> bool:
        """Whether one more pass of the block from ``start`` to ``end`` leaves rest in its run no
        longer than the song plays it."""
        run = self.run[start]
        if run != holding.run:
            return False
        block_s = float(self.bar_s[start:end].sum())
        after_s = float(self.bar_s[end : self.run_end[run]].sum())
        return bool(holding.spent_s + block_s + after_s <= self.run_s[run] + UNIT_S)


def riff_holds(
    form: SongForm, bed_unlike: np.ndarray, rest_jumps: np.ndarray, focus_jumps: np.ndarray,
    safe: np.ndarray, timing: Timing,
) -> RiffHolds:  # fmt: skip
    """The RiffHolds of the song of ``form``, its bars as unlike at rest as ``bed_unlike`` says,
    rest and focus allowed to go back where ``rest_jumps`` and ``focus_jumps`` say (from bars the
    song plays only), rest going on for ever from the bars ``safe``, placed in the music as
    ``timing`` says."""
    count = len(form.bars)
    chords = form.same_chords()
    alike_bars = bed_unlike <= bar_tolerance(bed_unlike)
    repeats = alike_bars & chords
    run = runs(bed_unlike)
    ends = np.array([np.flatnonzero(run == each)[-1] + 1 for each in range(run[-1] + 1)])
    run_s = np.array([form.bar_s[run == each].sum() for each in range(run[-1] + 1)])
    blocks, plays, beyond = np.zeros(count, int), np.zeros(count, int), np.full(count, NO_BAR)
    for b in range(count):
        for length in BLOCKS:
            a = b + length
            if a >= count or not rest_jumps[a, b] or not focus_jumps[a, b]:
                continue
            played = played_in_a_row(repeats, b, length)
            within = run[b] == run[a - 1] and safe[b:a].all()
            if timing.placed_together(a, b) and within and played >= LEAST_TIMES:
                blocks[b], plays[b] = length, played
                beyond[b] = next_riff(bed_unlike, chords, b, length)
                break
    return RiffHolds(blocks, plays, beyond, run, ends, run_s, form.bar_s)


def bar_tolerance(unlike: np.ndarray) -> float:
    """How unlike a bar of a riff the song repeats may be its repetition (see above)."""
    count = len(unlike)
    found = []
    for bar in range(2 * PHRASE_BARS, count - max(AROUND)):
        around = [unlike[bar + k, bar - PHRASE_BARS + k] for k in AROUND]
        around = [value for value in around if not np.isnan(value)]
        own = unlike[bar, bar - PHRASE_BARS]
        if around and np.mean(around) <= AROUND_ALIKE and not np.isnan(own):
            found.append(own)
    return min(ALIKE, float(np.percentile(found, OWN_VARIATION))) if found else ALIKE


def played_in_a_row(repeats: np.ndarray, b: int, length: int) -> int:
    """How many times in a row the song plays the block of ``length`` bars from bar ``b``
    anywhere, each bar a repetition of its own as ``repeats`` [bars x bars] says."""
    count = len(repeats)
    again = [x + length <= count and all(repeats[x + k, b + k] for k in range(length))
             for x in range(count)]  # fmt: skip
    longest, chain = 0, np.zeros(count + length, dtype=int)
    for x in range(count - 1, -1, -1):
        chain[x] = chain[x + length] + 1 if again[x] else 0
        longest = max(longest, int(chain[x]))
    return longest


def next_riff(unlike: np.ndarray, chords: np.ndarray, b: int, length: int) -> int:
    """The first bar after the block of ``length`` bars from bar ``b``, block by block, that does
    not begin the same riff (see above)."""
    later = range(b + length, len(unlike) - length + 1, length)  # the whole blocks after it
    for on in later:
        pairs = [(on + k, b + k) for k in range(length)]
        apart = [unlike[pair] for pair in pairs]
        if np.isnan(apart).any() or np.mean(apart) > ALIKE:
            return on
        if np.mean([chords[pair] for pair in pairs]) < CHORDS_ALIKE:
            return on
    return b + length * (len(later) + 1)


def runs(unlike: np.ndarray) -> np.ndarray:
    """The run of a riff each bar is in (see above), counted from 0."""
    found = np.zeros(len(unlike), dtype=int)
    for bar in range(1, len(unlike)):
        goes_on = any(bar - p >= 0 and unlike[bar, bar - p] <= ALIKE for p in RUN_PERIODS)
        found[bar] = found[bar - 1] + (0 if goes_on else 1)
    return found
