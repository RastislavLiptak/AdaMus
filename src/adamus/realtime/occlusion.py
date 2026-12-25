"""Occlusion of the music at rest: heard as from an adjacent room, through a partition that
transmits its low frequencies and attenuates its high ones. The artefacts of the source separation
in the stems of the bed, which plays alone at rest, are masked so.

A partition attenuates a sound more the higher its frequency: by the mass law 6 dB more per
octave, as a first-order low pass does. Its corner, PARTITION_HZ, is that of the low pass closest
to the transmission of the Wood material of Steam Audio (Valve's acoustics engine for
games: 0.07 under 800 Hz, 0.014 from 800 Hz to 8 kHz, 0.005 above, so the mid band 14 dB and the
high band 23 dB under the low one; fitted within 3.5 dB RMS over the bands). A second partition
behind it, at 500 Hz, with a deeper presence cut (presence), was heard as boomy, as with a stuffed
nose; a corner at 1500 Hz let through too much of the high frequencies of the electric guitars
(blind, on all 8 songs of the library, 2026-12-24).
"""

import numpy as np
from scipy.signal import bilinear

from adamus.realtime.filters import Filter

PARTITION_HZ = 689.0


def partition(rate: int) -> Filter:
    """What the partition transmits, at ``rate``: a first-order low pass at PARTITION_HZ."""
    b, a = bilinear([1.0], [1 / (2 * np.pi * PARTITION_HZ), 1.0], rate)
    return np.asarray(b), np.asarray(a)
