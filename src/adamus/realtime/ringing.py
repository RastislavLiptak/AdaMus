"""How long a stem rings on by itself: where the music steps back to rest, what sounds dies away in
its own time, and nothing new begins. A chord faded within the beat it was struck in was heard as
cut off (2026-12-23); where the music would fall silent just after the switch, ringing on was picked
blind every time (2026-12-24).

A stem rings where its level falls by FALL_DB at least by the end of the beat from its peak in the
first ATTACK slices: a chord struck, a hit. One held as loud does not ring, and has no end of its
own to wait for. It rings until something is struck anew: until its level leaps by ONSET_DB within
ONSET slices, to no more than FAINT_DB under that peak. A gentle swell is no onset, as it is still
the same sound (Beat It at 2:28, picked); a clap let in was heard as a fault (Black or White at
2:27).
"""

import numpy as np
from scipy.ndimage import uniform_filter1d

from adamus.song_analysis import decibels
from adamus.song_library import FULL_SCALE

MOST_S = 2.0  # ringing for so long was heard as no worse than for 0.9 s
SLICES_S = 100  # the level is told in as many slices a second
SMOOTHED = 5  # slices its power is averaged over: a low note's own waves are no onsets
ATTACK, ONSET = 12, 10  # slices
# The piano that rings on alone at 0:40 of Beat It, picked twice, falls by just under 3 dB.
FALL_DB, ONSET_DB, FAINT_DB = 2.5, 6.0, 24.0
SILENT_DB = -45.0  # a peak under this, against full scale, is no sound to ring on


def rings_on(sound: np.ndarray, rate: int, beat_s: float) -> float:
    """How long (s) a stem rings on from the beginning of ``sound``, 16-bit at ``rate``
    [frames x CHANNELS], MOST_S at most; 0 where it does not die away by the end of the beat, which
    lasts ``beat_s``, or is silent."""
    size = rate // SLICES_S
    count = min(len(sound) // size, round(MOST_S * SLICES_S))
    if count <= ATTACK:  # the song ends
        return 0.0
    power = np.mean((sound[: count * size] / FULL_SCALE).reshape(count, -1) ** 2, axis=1)
    level = decibels(uniform_filter1d(power, SMOOTHED, mode="nearest"))
    struck = int(np.argmax(level[:ATTACK]))
    by = min(max(round(beat_s * SLICES_S), struck + ATTACK), count - 1)
    if level[struck] < SILENT_DB or level[struck] - level[by] < FALL_DB:
        return 0.0
    for now in range(struck + ATTACK, count):
        leap = level[now] - level[now - ONSET : now].min()
        if leap >= ONSET_DB and level[now] >= level[struck] - FAINT_DB:
            return (now - ONSET) / SLICES_S
    return count / SLICES_S
