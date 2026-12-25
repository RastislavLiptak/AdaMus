"""The presence cut of the music at rest. Film mixers put music under dialogue by cutting its
presence band, 1 to 4 kHz, where speech is understood and a sound feels in front (iZotope, Mixing
Audio for Video, part 4): the music gives up its energy there and steps back.

A peaking filter (Bristow-Johnson's biquad), PRESENCE_CUT_DB deep at PRESENCE_HZ, PRESENCE_Q wide
(1.1 to 4.2 kHz between its half depths). 12 dB deep, rest was heard as too muffled; 4 dB deep, as
no different (blind, on all 8 songs of the library, 2026-12-24).
"""

import numpy as np

from adamus.realtime.filters import Filter, amplitude

PRESENCE_CUT_DB, PRESENCE_HZ, PRESENCE_Q = 8.0, 2200.0, 0.7


def presence_cut(rate: int) -> Filter:
    """The presence cut at ``rate``."""
    w = 2 * np.pi * PRESENCE_HZ / rate
    a, cos = np.sin(w) / (2 * PRESENCE_Q), np.cos(w)
    level = np.sqrt(amplitude(-PRESENCE_CUT_DB))  # of its gain at its centre (the biquad's A)
    return (
        np.array([1 + a * level, -2 * cos, 1 - a * level]),
        np.array([1 + a / level, -2 * cos, 1 - a / level]),
    )
