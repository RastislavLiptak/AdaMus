"""Where the lines of the lyrics end, heard in the vocals of a song without knowing its words, so
in any language.

A pause between phrases (song_analysis) tells the end of a line only where the singer stops for long
enough. On 36 songs in four languages whose lyrics are timed (Jam-ALT and JamendoLyrics) the pauses
find 8 to 16 % of the ends with less than 0.3 s to the next line; the lines here find half of them,
and 93 % of the others, and 18 % of what they find is no end (2026-12-25).

A model (song_models.line_detector) tells how likely a line begins at each moment. How sure it is
depends on the song, so its peaks are weighed against its surest AROUND_S around: one no more than
UNSURE under those (in log-odds) is where a line begins. The one before it ends where the voice
first comes near its deepest dip around the peak.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.special import logit

SMOOTH_STEPS = 2.0  # of what the model answers, before the peaks are looked for
LEAST_LIKELY = 0.03  # a lower peak is none
PEAKS_APART_S, LINES_APART_S = 0.35, 0.5
AROUND_S, SUREST = 30.0, 0.9  # the surest around a peak: this quantile of the peaks there
UNSURE = 0.9
CERTAIN = 1e-4  # no likelihood is nearer to 0 or 1: its log-odds would have no end
DIP_BEFORE_S, DIP_AFTER_S = 0.2, 0.05  # around a peak the dip is looked for in
LOUD_BEFORE_S, LOUD_AFTER_S = 0.6, 0.4  # and the loudest it lies under
DIP_DB, NEAR_DB = 18.0, 1.0  # a dip counts as no deeper than this, and is near within this


def line_ends_of(vocals: np.ndarray, level_db: np.ndarray, level_s: float) -> list[list[float]]:
    """Where each line of ``vocals`` (mono at line_detector.RATE) ends and the next begins,
    [end_s, next_s] in order; ``level_db`` is how loud they are in each ``level_s``. Imported here,
    as the model brings torch."""
    from adamus.song_models.line_detector import STEP_S, line_starts

    if not np.any(vocals):
        return []
    likely = gaussian_filter1d(line_starts(vocals), SMOOTH_STEPS)
    peaks, _ = find_peaks(likely, height=LEAST_LIKELY, distance=round(PEAKS_APART_S / STEP_S))
    times = peaks * STEP_S
    unsure = under_surest(times, likely[peaks])
    found: list[float] = []
    for peak in np.argsort(unsure, kind="stable"):  # the surest first
        apart = all(abs(times[peak] - time) >= LINES_APART_S for time in found)
        if unsure[peak] <= UNSURE and apart:
            found.append(float(times[peak]))
    lines = [between_lines(level_db, level_s, time) for time in sorted(found)]
    return [[end, following] for end, following in lines if end > 0]  # none ends at the first


def under_surest(times: np.ndarray, likely: np.ndarray) -> np.ndarray:
    """How far each peak, as ``likely`` at ``times`` (s), is under the surest around it, in
    log-odds."""
    odds = logit(np.clip(likely, CERTAIN, 1 - CERTAIN))
    surest = [np.quantile(odds[np.abs(times - time) < AROUND_S], SUREST) for time in times]
    return np.array(surest) - odds


def between_lines(level_db: np.ndarray, level_s: float, time: float) -> list[float]:
    """Where the line that is over around ``time`` (s) ends and the next begins, by how loud the
    voice is."""

    def around(before_s: float, after_s: float) -> slice:
        begin = max(0, round((time - before_s) / level_s))
        return slice(begin, round((time + after_s) / level_s) + 1)

    floor = level_db[around(LOUD_BEFORE_S, LOUD_AFTER_S)].max() - DIP_DB
    near = around(DIP_BEFORE_S, DIP_AFTER_S)
    dips = np.maximum(level_db[near], floor)
    dip = near.start + int(np.flatnonzero(dips == dips.min())[-1])  # the last of the deepest
    singing = np.flatnonzero(level_db[:dip] > dips.min() + NEAR_DB)
    end = singing[-1] + 1 if len(singing) else 0
    return [round(float(end * level_s), 2), round((dip + 1) * level_s, 2)]
