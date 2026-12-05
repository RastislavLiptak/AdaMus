"""The riffs of a song as its rest plays them: its bars, the runs of bars in which the rest
sounds as one riff, how often each riff comes round, where the music begins, and how far apart,
how loud and how harmonious any two bars are, which tells where the music can go back without the
seam being heard. The rest here is the bed (song_analysis.bed_in): drums joining a quiet bed at
rest follow its riff, and Winner's rest held so was heard as well as held on a riff of both
(2026-12-05).

The bars are a regular grid of BAR_BEATS beats, its phase following the downbeats Beat This!
finds but moving only where more than GRID_CHANGE of them agree, so that a downbeat found a beat
off now and then does not break a bar (a Viterbi path over the beat's place in its bar). The
beats before the first downbeat are a bar too, shorter, likened to no other: its beats are the
last of a bar, theirs the first, and a loop landing on it would break the meter.

The distance of two bars is how unlike the log-mel spectra of the stems of the rest are, beat by
beat (song_analysis), against how unlike two bars of the song picked at random usually are (the
median of PAIRS of them); a stem is as quiet as RANGE_DB under its loudest at most, so that
silence does not count for more than a faint sound. A bar is the riff still when its distance from
one of the PERIODS bars before it is SAME_RIFF at most and each stem is as loud within LEVEL_DB; a
stem UNHEARD_DB under its loudest bar, or MASKED_DB under the loudest stem of its bar, is not heard
there. A run is a riff that can be rested on where a stem of the rest is heard (song_analysis) and
the rest, all its stems, is no more than THIN_DB under its median bar: under it, as where most of
the bed falls silent, rest would not sound as rest. A rest that sounds exactly alike in most bars,
as one silent most of the song, has no riff to rest on.

A riff is a phrase of a few bars that comes round again: in pop and rock its harmony, a chord loop
or a hook, comes back every 1, 2, 4 or 8 bars (Stephenson, What to Listen For in Rock; Open Music
Theory, Hypermeter). Its period is the number of bars after which its chords come back: of PERIODS
with at least half a period of bars to compare, the one after which most of its bars have the
chords of the bar that many before, if REPEATS of them do (a riff often ends on a turnaround
leading on: #thatPOWER, If You Want Blood, Shot In The Dark), the fewer bars of two as good (Beat
It's riff X Y X Y W Y X Y: 8 bars, not 4). Two bars have the same chords where the chroma of the
rest, beat by beat, is as alike as SAME_CHORD (cosine distance): half that of two triads sharing
two notes. The owner heard #thatPOWER's riff X Y Z Y looped by its last two bars, B B B where
A B A B belongs (2026-12-04): the likeness of the spectra did not show it, as both halves are
played by the same instruments; their chords differ."""

from itertools import pairwise

import numpy as np

from adamus.errors import AdamusError
from adamus.song_analysis import UNHEARD_DB, Analysis, bed_in, decibels, power_of

BAR_BEATS = 4
GRID_CHANGE = 3.0  # downbeats found elsewhere it takes to move the phase of the grid
PERIODS = (1, 2, 4, 8)  # bars after which a riff may come round
SAME_RIFF = 0.6
LEVEL_DB = 6.0
MASKED_DB = 20.0
THIN_DB = 6.0
RANGE_DB = 60.0
PAIRS = 3000  # pairs of bars, drawn the same for a song every time (SEED)
SEED = 0
TAIL_BEATS = 2  # the end of a bar, which rings into the next
REPEATS = 0.75
SAME_CHORD = 1 / 6
UNIT = 1e-9  # added to the length of a chroma, which may be none, before it is made one
LONG_RUN = 4  # bars of a riff the music begins in, and rest goes on or over a thin part into
# Riffs this near are as loud: the one the music begins in as the song's riffs usually are, the
# one rest goes on or over a thin part into as the one it leaves (realtime.conductor).
CHANGE_DB = 4.0
UNPLAYABLE = "its rest has no riff of four bars to rest on"


def regular_places(count: int, downbeats: list[int]) -> np.ndarray:
    """The place of each of ``count`` beats in its bar of BAR_BEATS (0 on its downbeat), the
    phase following ``downbeats`` (beats) but changing only where more than GRID_CHANGE of them
    agree."""
    places = np.arange(BAR_BEATS)
    hit = np.zeros(count, dtype=bool)
    hit[[beat for beat in downbeats if beat < count]] = True
    score = np.where(places == 0, float(hit[0]), 0.0)  # the best path ending at each place
    back = np.zeros((count, BAR_BEATS), dtype=int)
    for beat in range(1, count):
        on, moved = np.roll(score, 1), score.max() - GRID_CHANGE
        back[beat] = np.where(on >= moved, (places - 1) % BAR_BEATS, int(score.argmax()))
        score = np.maximum(on, moved) + (places == 0) * hit[beat]
    found = np.zeros(count, dtype=int)
    found[-1] = int(score.argmax())
    for beat in range(count - 1, 0, -1):
        found[beat - 1] = back[beat, found[beat]]
    return found


def bars_heard(edges: np.ndarray, unheard: list[list[list[float]]]) -> np.ndarray:
    """Of each bar from each of ``edges`` (s) to the next, whether a stem is heard in it: not all
    of it within one of the stretches where the stem is ``unheard``, of each stem."""
    begins, ends = edges[:-1], edges[1:]
    heard = np.zeros(len(begins), dtype=bool)
    for stretches in unheard:
        quiet = np.zeros(len(begins), dtype=bool)
        for start, end in stretches:
            quiet |= (start <= begins) & (ends <= end)
        heard |= ~quiet
    return heard


class Riffs:
    """The bars and riffs of the song ``analysis`` tells, as its bed (song_analysis.bed_in)
    plays it."""

    def __init__(self, analysis: Analysis) -> None:
        rest = bed_in(analysis)
        count = len(analysis.beats) - 1
        self.beats = np.array(analysis.beats)  # s, each beat from one to the next
        self.place = regular_places(count, analysis.downbeats)  # of each beat in its bar
        starts = np.flatnonzero(self.place == 0)
        # the song's first whole bar: the next where the beats before its first downbeat are one
        self.first_whole = 0 if len(starts) > 0 and starts[0] == 0 else 1
        if self.first_whole:
            starts = np.concatenate([[0], starts])
        self.bar_start = starts  # the first beat of each bar
        self.bar_of = np.searchsorted(starts, np.arange(count), side="right") - 1  # of each beat
        edges = [*starts.tolist(), count]
        power = [analysis.power[name] for name in rest]
        level = decibels(np.array([[np.mean(stem[a:b]) for a, b in pairwise(edges)]
                                   for stem in power]))  # fmt: skip
        level = np.maximum(level, level.max(axis=1, keepdims=True) - UNHEARD_DB)
        self.level = np.maximum(level, level.max(axis=0, keepdims=True) - MASKED_DB)
        sound = np.array([analysis.sound[name] for name in rest])  # [stems x mels x beats]
        self.sound = np.maximum(sound, sound.max(axis=(1, 2), keepdims=True) - RANGE_DB)
        chroma = np.array(analysis.harmony).reshape(-1, count)
        self.harmony = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + UNIT)
        pairs = np.random.default_rng(SEED).integers(0, len(starts), (PAIRS, 2))
        self.typical = float(np.median([self._bars_apart(x, y) for x, y in pairs]))
        if self.typical == 0:
            raise AdamusError(UNPLAYABLE)
        loud = decibels(np.sum(power_of(self.level), axis=0))  # of the whole rest in each bar
        heard = bars_heard(self.beats[edges], [analysis.unheard[name] for name in rest])
        usable = heard & (loud >= np.median(loud) - THIN_DB)  # of each bar: to rest on
        self.runs = self._runs()  # each riff, [first bar, end bar)
        self.run_of = np.repeat(np.arange(len(self.runs)), [b - a for a, b in self.runs])
        self.periods = [self._period(a, b) for a, b in self.runs]  # of each run, in bars
        self.restable = [bool(usable[a:b].all()) for a, b in self.runs]  # of each run
        self.run_loud = [float(np.median(loud[a:b])) for a, b in self.runs]  # dB of each run
        self.start = self._start()  # the beat the music begins at

    def _start(self) -> int:
        """The first beat of the first riff of LONG_RUN bars that can be rested on and is as loud
        as such riffs usually are, within CHANGE_DB: If You Want Blood began in its quiet guitar
        intro, 4.5 dB under, and the band came in only late in the first focus (heard 2026-12-04).
        Refused where the rest has none."""
        longs = [k for k, (a, b) in enumerate(self.runs) if self.restable[k] and b - a >= LONG_RUN]
        if not longs:
            raise AdamusError(UNPLAYABLE)
        lengths = [self.runs[k][1] - self.runs[k][0] for k in longs]
        usual = float(np.median(np.repeat([self.run_loud[k] for k in longs], lengths)))
        first = self.runs[next(k for k in longs if self.run_loud[k] >= usual - CHANGE_DB)][0]
        return int(self.bar_start[first])

    def distance(self, x: int, y: int) -> float:
        """How unlike bar ``x`` and bar ``y`` sound, beat by beat, against how unlike two bars
        of the song usually are."""
        return self._bars_apart(x, y) / self.typical

    def tail_distance(self, x: int, y: int) -> float:
        """As ``distance``, over the last TAIL_BEATS beats of each bar."""
        n = min(TAIL_BEATS, self._length(x), self._length(y))
        return self._apart(self._end(x) - n, self._end(y) - n, n) / self.typical

    def same_chord(self, x: int, y: int) -> bool:
        """Whether bar ``x`` and bar ``y`` sound the same chords, beat by beat."""
        a, b = self.bar_start[x], self.bar_start[y]
        n = min(self._length(x), self._length(y))
        products = np.sum(self.harmony[:, a : a + n] * self.harmony[:, b : b + n], axis=0)
        return float(np.mean(1 - products)) <= SAME_CHORD

    def _bars_apart(self, x: int, y: int) -> float:
        n = min(self._length(x), self._length(y))
        return self._apart(int(self.bar_start[x]), int(self.bar_start[y]), n)

    def _apart(self, a: int, b: int, n: int) -> float:
        """How unlike the ``n`` beats from beat ``a`` and those from beat ``b`` sound."""
        apart = np.linalg.norm(self.sound[:, :, a : a + n] - self.sound[:, :, b : b + n], axis=1)
        return float(np.mean(apart.mean(axis=1)))

    def _end(self, bar: int) -> int:
        return int(self.bar_start[bar + 1]) if bar + 1 < len(self.bar_start) else len(self.place)

    def _length(self, bar: int) -> int:
        return self._end(bar) - int(self.bar_start[bar])

    def _runs(self) -> list[tuple[int, int]]:
        """The runs of bars in which each bar is the riff still: SAME_RIFF at most from one of the
        PERIODS bars before it, and each stem as loud within LEVEL_DB; the beats before the first
        downbeat are a run of their own, likened to no bar, as they are not its first beats."""

        def goes_on(k: int) -> bool:
            return any(
                self.distance(k, k - p) <= SAME_RIFF
                and np.abs(self.level[:, k] - self.level[:, k - p]).max() <= LEVEL_DB
                for p in PERIODS
                if k - p >= self.first_whole
            )

        bars = len(self.bar_start)
        starts = [0, *(k for k in range(1, bars) if not goes_on(k))]
        return list(zip(starts, [*starts[1:], bars], strict=True))

    def _period(self, a: int, b: int) -> int | None:
        """The period of the riff of bars [a, b), in bars (see above); None if it has none."""
        best, share = None, REPEATS
        for p in PERIODS:
            pairs = range(a + p, b)
            if len(pairs) == 0 or len(pairs) * 2 < p:
                continue
            got = float(np.mean([self.same_chord(x, x - p) for x in pairs]))
            if got > share or (best is None and got >= share):
                best, share = p, got
        return best
