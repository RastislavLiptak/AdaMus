"""The presence cut of the music at rest. Film mixers put music under dialogue by cutting its
presence band, 1 to 4 kHz, where speech is understood and a sound feels in front (iZotope, Mixing
Audio for Video, part 4): the music gives up its energy, not its loudness, and steps back.

A peaking filter (Bristow-Johnson's biquad), PRESENCE_CUT_DB deep at PRESENCE_HZ, PRESENCE_Q wide
(1.1 to 4.2 kHz between its half depths), as chosen in blind listening together with the
occlusion (2026-12-06, three songs of three, over this cut alone, a wider one, and either with the
occlusion partial).
"""

import numpy as np

from adamus.realtime.filters import Filter

PRESENCE_CUT_DB, PRESENCE_HZ, PRESENCE_Q = 8.0, 2200.0, 0.7
LEVEL = 10 ** (-PRESENCE_CUT_DB / 40)  # the square root of its gain at its centre (the biquad A)


def presence_cut(rate: int) -> Filter:
    """The presence cut at ``rate``."""
    w = 2 * np.pi * PRESENCE_HZ / rate
    a, cos = np.sin(w) / (2 * PRESENCE_Q), np.cos(w)
    return (
        np.array([1 + a * LEVEL, -2 * cos, 1 - a * LEVEL]),
        np.array([1 + a / LEVEL, -2 * cos, 1 - a / LEVEL]),
    )
