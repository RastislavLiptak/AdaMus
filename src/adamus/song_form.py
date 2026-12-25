"""The form of a song as its analysis tells it (song_analysis): its bars, how alike any two of its
bars sound, of all its instruments, of some of them at given gains (its bed at rest) or of its
vocals, whether two bars play the same chords, and where its sections begin.

The bars are a regular grid of BAR_BEATS beats, its phase following the downbeats Beat This!
finds but moving only where more than GRID_CHANGE of them agree, so that a downbeat found a beat
off now and then does not break a bar (a Viterbi path over the beat's place in its bar). The
beats before the first downbeat are no bar: a jump landing there would break the meter.

Two beats are compared stem by stem, slice by slice (song_analysis.SLICES): the mean difference of
their log-mel spectra, each stem compared down to RANGE_DB under its loudest so that silence does
not count for more than a faint sound, against how unlike two beats of the song taken at random
usually are (the median), so that 0 is the same and about 1 as unlike as any two. A stem counts
as much as it is heard in either beat: fully within MASK_DB[0] of the loudest stem there, not at
all MASK_DB[1] under it, between on a straight line. The chords count as one more stem
(CHROMA_WEIGHT): the cosine distance of the chroma of the beats, against its median too. Two bars
are as unlike as their beats one by one, on average. A stem whose beats are mostly the same, as
one silent most of the song, tells no beats apart and is left out. Two bars play the same chords
where the chroma of their beats is as alike as SAME_CHORD (cosine distance) on average: half that
of two triads sharing two notes. #thatPOWER's riff X Y Z Y is played by the same instruments all
along; only its chords tell its halves apart (heard 2026-12-04).

A phrase lasts PHRASE_BARS bars at least: two stretches are compared phrase by phrase, and are one
repeated where they are as unlike as ALIKE at most. A bar not whole, which no beat compares, is
taken as UNLIKE any other.

A section begins where the song stops repeating what came just before and starts repeating
something else: a peak of the novelty of its bars (Foote 2000: a checkerboard kernel of
NOVELTY_BARS on either side along the diagonal of how alike the bars are), as high as
LEAST_NOVELTY at least and more than APART_BARS from a higher one. In the library sections lie on
the 8-bar grid of the songs (36 of 60 strong boundaries at bar 0 or 4 of 8, chance 25 %,
2026-12-20).
"""

import numpy as np
from scipy.spatial.distance import cdist

from adamus.song_analysis import SLICES, Analysis, decibels, power_of
from adamus.stems import VOICE

BAR_BEATS = 4
GRID_CHANGE = 3.0  # starts found elsewhere it takes to move the phase of the grid
RANGE_DB = 50.0
LOUDEST = 99  # percentile of a stem's spectrum taken for its loudest: no lone peak sets it
MASK_DB = (20.0, 40.0)
CHROMA_WEIGHT = 1.0
SAME_CHORD = 1 / 6
UNIT = 1e-9  # added to a length that may be none (of a chroma, of a window of attacks)
UNLIKE = 3.0  # how unlike a bar not whole is taken to be: more than any two whole bars
SIMILAR_UP_TO = 1.5  # distance under which two bars are more or less alike, where novelty is found
NOVELTY_BARS = 4
PHRASE_BARS = 4  # bars a phrase lasts at least: what is compared around a jump
# How unlike two stretches are at most to be one repeated: every jump heard in the tests of
# 2026-12-21 was 1.05 or more apart, none up to 0.88 allowed by the rule (song_map) was heard.
ALIKE = 0.75
LEAST_NOVELTY = 0.08
APART_BARS = 2
NO_BAR = -1


def regular_places(count: int, starts: list[int], length: int) -> np.ndarray:
    """The place of each of ``count`` beats in its bar, or bars in their phrase, of ``length`` (0 on
    its first), the phase following the ``starts`` found but changing only where more than
    GRID_CHANGE of them agree."""
    places = np.arange(length)
    hit = np.zeros(count, dtype=bool)
    hit[[start for start in starts if start < count]] = True
    score = np.where(places == 0, float(hit[0]), 0.0)  # the best path ending at each place
    back = np.zeros((count, length), dtype=int)
    for place in range(1, count):
        on, moved = np.roll(score, 1), score.max() - GRID_CHANGE
        back[place] = np.where(on >= moved, (places - 1) % length, int(score.argmax()))
        score = np.maximum(on, moved) + (places == 0) * hit[place]
    found = np.zeros(count, dtype=int)
    found[-1] = int(score.argmax())
    for place in range(count - 1, 0, -1):
        found[place - 1] = back[place, found[place]]
    return found


class SongForm:
    """The bars of the song ``analysis`` tells and how alike they are (see above)."""

    def __init__(self, analysis: Analysis) -> None:
        count = len(analysis.beats) - 1  # whole beats
        self.count = count
        self.times = np.array(analysis.beats)  # s, of each beat and of the end of the last
        self.bars = np.flatnonzero(regular_places(count, analysis.downbeats, BAR_BEATS) == 0)
        self.whole = self.bars + BAR_BEATS <= count  # of each bar, whether it has all its beats
        self.edges = np.append(self.times[self.bars], self.times[count])  # s: bars, then the end
        self.bar_s = np.diff(self.edges)
        self.band = [name for name in analysis.timbre if name != VOICE]
        self._timbre = {name: beat_rows(np.array(analysis.timbre[name]), count)
                        for name in analysis.timbre}  # fmt: skip
        self.level = {name: beat_level(np.array(analysis.level[name]), count)
                      for name in analysis.level}  # fmt: skip
        chroma = np.array(analysis.chroma)[:, : count * SLICES]
        chroma = chroma.reshape(len(chroma), count, SLICES).mean(axis=2).T
        self._chroma = chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + UNIT)
        self.band_level = decibels(sum((power_of(self.level[name]) for name in self.band),
                                       np.zeros(count)))  # fmt: skip
        self._band_distance: np.ndarray | None = None

    def distance(self, gains_db: dict[str, float] | None = None) -> np.ndarray:
        """How unlike any two bars sound [bars x bars], of the band, or of the stems
        ``gains_db`` names, each at that gain (dB); NaN for a bar not whole."""
        if gains_db is None:
            if self._band_distance is None:
                self._band_distance = self.bars_apart(self._beat_distance(None))
            return self._band_distance
        return self.bars_apart(self._beat_distance(gains_db))

    def vocals_distance(self) -> np.ndarray | None:
        """How unlike any two bars of the vocals are, as ``distance``; None in a song without
        them. Two silent bars are alike."""
        if VOICE not in self._timbre:
            return None
        unlike = self._stem_distance(VOICE)
        return None if unlike is None else self.bars_apart(unlike)

    def same_chords(self) -> np.ndarray:
        """Whether any two bars play the same chords [bars x bars]: no bar not whole does."""
        return self.bars_apart(1 - self._chroma @ self._chroma.T) <= SAME_CHORD

    def section_starts(self) -> list[int]:
        """The bars sections begin at, but the first, in order."""
        return novelty_peaks(novelty(self.distance()))

    def bars_apart(self, beats_apart: np.ndarray) -> np.ndarray:
        """[bars x bars] of how unlike their beats are one by one, on average, from
        ``beats_apart`` [beats x beats]; NaN for a bar not whole."""
        first = self.bars[self.whole]
        total = sum(beats_apart[np.ix_(first + k, first + k)] for k in range(BAR_BEATS))
        found = np.full((len(self.bars), len(self.bars)), np.nan)
        found[np.ix_(self.whole, self.whole)] = total / BAR_BEATS
        return found

    def _beat_distance(self, gains_db: dict[str, float] | None) -> np.ndarray:
        """[beats x beats] of the band, or of the stems ``gains_db`` names at those gains."""
        names = self.band if gains_db is None else [n for n in self.band if n in gains_db]
        level = {name: self.level[name] + (0.0 if gains_db is None else gains_db[name])
                 for name in names}  # fmt: skip
        total = np.zeros((self.count, self.count))
        weights = np.zeros((self.count, self.count))
        for name in names:
            unlike = self._stem_distance(name)
            if unlike is None:
                continue
            under = np.max(list(level.values()), axis=0) - level[name]
            heard = np.clip((MASK_DB[1] - under) / (MASK_DB[1] - MASK_DB[0]), 0.0, 1.0)
            weight = np.maximum(heard[:, None], heard[None, :])
            total += weight * unlike
            weights += weight
        chords = normalised(1 - self._chroma @ self._chroma.T)
        if chords is not None:
            total += CHROMA_WEIGHT * chords
            weights += CHROMA_WEIGHT
        if not weights.any():  # nothing tells any two beats apart: none is like another
            return np.ones((self.count, self.count))
        return total / weights

    def _stem_distance(self, name: str) -> np.ndarray | None:
        """[beats x beats] of the stem ``name``, against the median; None where its beats are
        mostly the same."""
        rows = self._timbre[name]
        rows = np.maximum(rows, np.percentile(rows, LOUDEST) - RANGE_DB)
        return normalised(cdist(rows, rows, "cityblock") / rows.shape[1])


def beat_rows(timbre: np.ndarray, count: int) -> np.ndarray:
    """A stem's log-mel [bands x slices] as one row for each of ``count`` beats, its slices one
    after another, band by band."""
    bands = len(timbre)
    return (
        timbre[:, : count * SLICES]
        .reshape(bands, count, SLICES)
        .transpose(1, 0, 2)
        .reshape(count, bands * SLICES)
    )


def beat_level(level: np.ndarray, count: int) -> np.ndarray:
    """A stem's level (dB) in each of ``count`` beats, of its slices'."""
    return decibels(power_of(level[: count * SLICES].reshape(count, SLICES)).mean(axis=1))


def normalised(unlike: np.ndarray) -> np.ndarray | None:
    """``unlike`` [beats x beats] against its median over every two beats; None where that is 0."""
    median = float(np.median(unlike[np.triu_indices(len(unlike), 1)]))
    return unlike / median if median > 0 else None


def novelty(distance: np.ndarray) -> np.ndarray:
    """How much the song changes at each bar (Foote's novelty, see above), from ``distance``."""
    count, half = len(distance), NOVELTY_BARS
    alike = 1 - np.clip(np.nan_to_num(distance, nan=UNLIKE), 0, SIMILAR_UP_TO) / SIMILAR_UP_TO
    kernel = np.ones((2 * half, 2 * half))
    kernel[:half, half:] = kernel[half:, :half] = -1
    found = np.zeros(count)
    for bar in range(half, count - half + 1):
        around = alike[bar - half : bar + half, bar - half : bar + half]
        found[bar] = np.sum(kernel * around) / (2 * half) ** 2
    return found


def novelty_peaks(changes: np.ndarray) -> list[int]:
    """The bars where ``changes`` peaks (see above), in order."""
    peaks = [bar for bar in range(1, len(changes) - 1)
             if changes[bar] >= max(LEAST_NOVELTY, changes[bar - 1], changes[bar + 1])]  # fmt: skip
    kept: list[int] = []
    for bar in sorted(peaks, key=lambda bar: -changes[bar]):
        if all(abs(bar - other) > APART_BARS for other in kept):
            kept.append(bar)
    return sorted(kept)


def phrases_apart(
    unlike: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """The bars a whole phrase lies before and from, and of any two of them [inner x inner], how
    unlike the bars are one by one from ``unlike`` [bars x bars] (UNLIKE where one is not whole):
    the k-th before them, nearest first, and the k-th from them, theirs first."""
    count = len(unlike)
    alike = np.nan_to_num(unlike, nan=UNLIKE)
    inner = np.arange(PHRASE_BARS, count - PHRASE_BARS)
    before = [alike[np.ix_(inner - k, inner - k)] for k in range(1, PHRASE_BARS + 1)]
    after = [alike[np.ix_(inner + k, inner + k)] for k in range(PHRASE_BARS)]
    return inner, before, after


def mean_of(phrase: list[np.ndarray]) -> np.ndarray:
    """How unlike, bar by bar on average, a phrase from ``phrases_apart`` is."""
    return sum(phrase, np.zeros_like(phrase[0])) / len(phrase)


def section_of(bars: int, starts: list[int]) -> np.ndarray:
    """The section each of ``bars`` bars lies in, sections beginning at bar 0 and at ``starts``."""
    return np.searchsorted(np.array([0, *starts]), np.arange(bars), side="right") - 1
