"""The leveler of the music at rest: each stem drawn towards its own running level, by downward and
upward compression alike. Its attacks are taken down and what lies between its notes is lifted, so
that it no longer pulses with the beat; it plays a few decibels quieter for it, which the makeup
gives back over the song. What moves with the beat, the flux and the variability of the low
frequencies above all, is what makes music groove and the listener move to it (Burger et al.,
Frontiers in Psychology 2013; Stupacher, Hove and Janata, Music Perception 2016), and the level is
what draws attention to a sound the most (Huang and Elhilali, JASA 2017).

Each stem has a leveler of its own: on the whole mix, a hit of one instrument would duck the others.
The gain is AMOUNT of what would hold the stem wholly at its power averaged over AVERAGE_S, within
MOST_CUT_DB and MOST_BOOST_DB, and it lifts no silence. It is worked out LOOKAHEAD_S ahead of the
sound, so that it is down before an attack arrives.
"""

import numba
import numpy as np

from adamus.realtime.filters import amplitude
from adamus.song_analysis import POWER_FLOOR
from adamus.song_library import CHANNELS

AMOUNT = 0.7  # 0 leaves the stem as it is, 1 holds it wholly at its running level
AVERAGE_S = 0.4  # of the running level
ATTACK_S, RELEASE_S = 0.001, 0.010  # of the level now, as it rises and as it falls
DOWN_S, UP_S = 0.001, 0.005  # of the gain, as it falls and as it rises
LOOKAHEAD_S = 0.006
MOST_CUT_DB, MOST_BOOST_DB = 18.0, 9.0
LEAST, GREATEST = amplitude(-MOST_CUT_DB), amplitude(MOST_BOOST_DB)  # the gain
SILENCE = 1e-7  # the power (-70 dB under full scale) under which a stem is not lifted


class Leveler:
    """The levelers of ``stems`` stems at ``rate``, whose sound comes in pieces [stems x frames x
    CHANNELS] and is heard ``latency`` frames after it came."""

    def __init__(self, rate: int, stems: int) -> None:
        self.latency = round(LOOKAHEAD_S * rate)
        self._smoothing = np.exp(
            -1 / (np.array([ATTACK_S, RELEASE_S, AVERAGE_S, DOWN_S, UP_S]) * rate)
        )
        # of each stem: its level now, its running level, its gain
        self._state = np.tile([POWER_FLOOR, POWER_FLOOR, 1.0], (stems, 1))
        self._waiting = np.zeros((stems, self.latency, CHANNELS))

    def __call__(self, sound: np.ndarray) -> np.ndarray:
        gain = leveler_gain(np.mean(sound**2, axis=2), self._smoothing, self._state)
        come = np.concatenate([self._waiting, sound], axis=1)
        self._waiting = come[:, sound.shape[1] :]
        return come[:, : sound.shape[1]] * gain[:, :, None]


@numba.njit(nogil=True)
def leveler_gain(power: np.ndarray, smoothing: np.ndarray, state: np.ndarray) -> np.ndarray:
    """The gain of each stem at each frame of its ``power`` [stems x frames], going on from its
    ``state``, which it moves on. Compiled, as each frame goes by the one before it."""
    attack, release, average, down, up = smoothing
    gains = np.empty(power.shape)
    for stem in range(power.shape[0]):
        now, running, gain = state[stem]
        for frame in range(power.shape[1]):
            heard = power[stem, frame] + POWER_FLOOR
            keep = attack if heard > now else release
            now = keep * now + (1 - keep) * heard
            running = average * running + (1 - average) * heard
            most = GREATEST if running >= SILENCE else 1.0
            wanted = min(max((running / now) ** (AMOUNT / 2), LEAST), most)
            keep = down if wanted < gain else up
            gain = keep * gain + (1 - keep) * wanted
            gains[stem, frame] = gain
        state[stem] = now, running, gain
    return gains
