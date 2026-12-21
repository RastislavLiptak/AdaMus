"""Where the downbeats of a song lie against the music, so that the music lands a jump where it
plays as the beat it leaves: the grid of beats Beat This! finds is placed to a frame of 20 ms and
lies off the music here and there, and a beat moved by 3-4 % of its length is heard (Halpern and
Darwin 1982), 14-20 ms of a beat of 0.46 s. Landed on the grid alone, a jump was heard as a
stumble 55-80 ms off (S&S 94 -> 90, heard twice, 2026-12-21).

The song tells it by its repetitions: every bar is compared with the PEERS bars most like it, of
the band over the bars before or after it (song_form, LIKE at most), by the attacks of the band
over the CONTEXT_S before or after their downbeats, shifted LOOK_S at most: their correlation
(Pearson) as high as SURE at least measures how far one lies from the other. Those measured are
solved (least squares) for one offset of each bar against the grid; bars tied by no measure share
no group, and where their offsets are not known against each other a landing is not placed by
them. Leaving out one of 32 jumps judged by ear and placing it by the others put it 1 ms from
where it was heard right (median; 10 ms at most). In a song that keeps its tempo, where the next
bar follows from the two before within STEADY_S nine times in ten, neighbouring bars tie their
groups by the tempo, and a bar up to FILL_BARS from four known ones of a group is placed on a line
through them, where the grid's bars between differ from their median by REGULAR at most (a bar the
tracker missed or added throws a line off by a beat, 0.9 s).

A landing where the offsets are not known is placed so by the CONTEXT_S before the cut and before
the landing, where their attacks correlate as well as SURE_FIT; else on the grid: a landing moved
where the attacks did not surely match was heard as a stumble (2026-12-21).

The attacks of the band (all its stems but the vocals) are the rise of the level of its high half
(a first difference tilts it there) over RISE_FRAMES frames of FRAME_S, never a fall, smoothed by
a Gaussian of SMOOTH_FRAMES.
"""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from adamus.song_analysis import DECIBELS
from adamus.song_form import UNIT, SongForm, mean_of, phrases_apart

FRAME_S = 0.001
RISE_FRAMES = 3
SMOOTH_FRAMES = 4.0  # the deviation of the Gaussian
SMOOTH_REACH = 3  # deviations it reaches each way
FLOOR = 1e-10  # the power of a silent frame, which has no level in decibels
CONTEXT_S = 2.0
LOOK_S = 0.06
PEERS = 4
LIKE = 0.6
SURE = 0.5
SURE_FIT = 0.3
LEAST_APART = 2  # bars: a bar is no repetition of the one next to it
PULL = 0.05  # how weakly a bar no measure tells of is held at the grid
STEADY_S = 0.010
STEADY_SHARE = 90  # percent
STEADY_LEAST = 10  # measures it takes to tell a song keeps its tempo
FILL_BARS = 4
LINE_BARS = 4  # known bars a line is drawn through
REGULAR = 0.03
UNKNOWN = -1  # the group of a bar whose offset is not known


@dataclass(frozen=True)
class Timing:
    """Of each bar of a song where its downbeat lies against the grid (s), NaN where it is not
    known, and the group of bars known against each other (UNKNOWN where none); the attacks of
    its band, ``per_s`` frames a second."""

    offsets: np.ndarray
    groups: np.ndarray
    attacks: np.ndarray
    per_s: float

    def placed_together(self, a: int, b: int) -> bool:
        """Whether the bars ``a`` and ``b`` are placed in the music against each other."""
        return bool(self.groups[a] != UNKNOWN and self.groups[a] == self.groups[b])

    def shift(
        self, cut_s: float, cut_bar: int | None, land_s: float, land_bar: int | None
    ) -> float:
        """How far from the grid a jump at ``cut_s`` of the song (the downbeat of ``cut_bar``,
        if it is one) to ``land_s`` (of ``land_bar``) lands, so that it plays on as the music it
        leaves (see above)."""
        if cut_bar is not None and land_bar is not None and self.placed_together(cut_bar, land_bar):
            return float(self.offsets[land_bar] - self.offsets[cut_bar])
        frames, fit = lag(self.attacks, self.per_s, cut_s, land_s, -1)
        return frames / self.per_s if fit >= SURE_FIT else 0.0


def lag(
    attacks: np.ndarray, per_s: float, at_s: float, other_s: float, side: int
) -> tuple[int, float]:
    """The frames ``other_s`` is shifted by where the ``attacks`` (``per_s`` frames a second) over
    the CONTEXT_S before (``side`` -1) or after (1) it best match those around ``at_s``, and how
    well (Pearson); no shift and no fit where the music does not reach so far."""
    length, look = round(CONTEXT_S * per_s), round(LOOK_S * per_s)
    at, other = int(at_s * per_s), int(other_s * per_s)
    first = at - length if side < 0 else at
    begins = other - look - (length if side < 0 else 0)
    if min(first, begins) < 0 or max(first, begins + 2 * look) + length > len(attacks):
        return 0, -1.0
    here = attacks[first : first + length]
    here = here - here.mean()
    there = sliding_window_view(attacks, length)[begins : begins + 2 * look + 1]
    there = there - there.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(here) * np.linalg.norm(there, axis=1) + UNIT
    fits = there @ here / norms
    best = int(np.argmax(fits))
    return best - look, float(fits[best])


def attacks_of(mono: np.ndarray, rate: int) -> tuple[np.ndarray, float]:
    """The attacks of ``mono`` at ``rate`` (see above), and how many frames of them a second."""
    hop = round(FRAME_S * rate)
    tilted = np.diff(mono, prepend=mono[:1])
    power = np.add.reduceat(tilted**2, np.arange(0, len(tilted) - hop + 1, hop))
    level = DECIBELS * np.log10(power + FLOOR)
    rise = np.maximum(level[RISE_FRAMES:] - level[:-RISE_FRAMES], 0)
    rising = np.concatenate([np.zeros(RISE_FRAMES), rise])
    smooth = gaussian_filter1d(rising, SMOOTH_FRAMES, mode="constant", truncate=SMOOTH_REACH)
    return smooth, rate / hop


def timing_of(form: SongForm, band: np.ndarray, rate: int) -> Timing:
    """The Timing of the song of ``form``, its band ``band`` (mono at ``rate``)."""
    attacks, per_s = attacks_of(band, rate)
    measures = measured(form, attacks, per_s)
    groups = grouped(len(form.bars), measures)
    offsets = solved(len(form.bars), measures) / per_s
    offsets[groups == UNKNOWN] = np.nan
    grid = form.times[form.bars]
    if steady(grid + offsets, groups):
        tie_by_tempo(grid, offsets, groups)
        fill_by_tempo(grid, offsets, groups)
    return Timing(offsets, groups, attacks, per_s)


def measured(form: SongForm, attacks: np.ndarray, per_s: float) -> list[tuple[int, int, int]]:
    """Of the bars alike, each of a bar and one after it, how many frames the second lies later
    against the grid than the first, by the ``attacks`` of the band (``per_s`` frames a second)."""
    inner, before, after = phrases_apart(form.distance())
    grid = form.times[form.bars]
    found = []
    for side, phrase in ((-1, before), (1, after)):
        cost = mean_of(phrase)
        for row, x in enumerate(inner):
            near = [(cost[row, col], y) for col, y in enumerate(inner) if abs(x - y) >= LEAST_APART]
            for alike, y in sorted(near)[:PEERS]:
                if alike > LIKE or y < x:
                    continue
                frames, fit = lag(attacks, per_s, float(grid[x]), float(grid[y]), side)
                if fit >= SURE:
                    found.append((int(x), int(y), frames))
    return found


def solved(count: int, measures: list[tuple[int, int, int]]) -> np.ndarray:
    """The offset of each of ``count`` bars (frames) that fits ``measures`` best, those no
    measure tells of held weakly at the grid."""
    rows = np.zeros((len(measures) + count, count))
    lags = np.zeros(len(measures) + count)
    for row, (x, y, lag) in enumerate(measures):
        rows[row, y], rows[row, x], lags[row] = 1, -1, lag
    rows[len(measures) :] = PULL * np.eye(count)
    return np.linalg.lstsq(rows, lags, rcond=None)[0]


def grouped(count: int, measures: list[tuple[int, int, int]]) -> np.ndarray:
    """The group of each of ``count`` bars: those ``measures`` tie together share one, those
    none tells of are UNKNOWN."""
    ties = np.array([(x, y) for x, y, _ in measures], dtype=int).reshape(-1, 2)
    graph = coo_array((np.ones(len(ties)), (ties[:, 0], ties[:, 1])), shape=(count, count))
    _, groups = connected_components(graph, directed=False)
    seen = np.zeros(count, dtype=bool)
    seen[ties.ravel()] = True
    return np.where(seen, groups, UNKNOWN)


def steady(downbeats: np.ndarray, groups: np.ndarray) -> bool:
    """Whether the song keeps its tempo: each known downbeat ``downbeats`` (s) follows from the
    two before within STEADY_S nine times in ten, of STEADY_LEAST measures at least."""
    errors = [abs(downbeats[x] - 2 * downbeats[x - 1] + downbeats[x - 2])
              for x in range(2, len(groups))
              if groups[x] != UNKNOWN and groups[x] == groups[x - 1] == groups[x - 2]]  # fmt: skip
    return len(errors) > STEADY_LEAST and bool(np.percentile(errors, STEADY_SHARE) <= STEADY_S)


def tie_by_tempo(grid: np.ndarray, offsets: np.ndarray, groups: np.ndarray) -> None:
    """Join each group to the one before it where a bar of it follows two of that one: placed
    where the tempo of those two puts it."""
    for _ in range(len(groups)):  # each round but the last joins two groups at least
        joined = False
        for x in range(2, len(groups)):
            here, before = groups[x], groups[x - 1]
            if UNKNOWN in (here, before) or here == before or groups[x - 2] != before:
                continue
            wanted = 2 * (grid[x - 1] + offsets[x - 1]) - (grid[x - 2] + offsets[x - 2])
            offsets[groups == here] += wanted - (grid[x] + offsets[x])
            groups[groups == here] = before
            joined = True
        if not joined:
            break


def fill_by_tempo(grid: np.ndarray, offsets: np.ndarray, groups: np.ndarray) -> None:
    """Place each bar not known up to FILL_BARS from LINE_BARS known ones of a group on a line
    through them, where the bars of the grid between are regular."""
    lengths = np.diff(grid)
    for x in range(len(groups)):
        if groups[x] != UNKNOWN:
            continue
        for side in (-1, 1):
            reach = range(x + side, x + side * (FILL_BARS + LINE_BARS), side)
            near = [y for y in reach if 0 <= y < len(groups) and groups[y] != UNKNOWN]
            base = [y for y in near if groups[y] == groups[near[0]]][:LINE_BARS] if near else []
            if len(base) < LINE_BARS or abs(base[0] - x) > FILL_BARS:
                continue
            between = lengths[min(*base, x) : max(*base, x)]
            if np.any(abs(between / np.median(between) - 1) > REGULAR):
                continue
            line = np.polyfit(base, grid[base] + offsets[base], 1)
            offsets[x] = np.polyval(line, x) - grid[x]
            groups[x] = groups[base[0]]
            break
