"""Occlusion of the music at rest: heard as from an adjacent room, through a partition that
transmits its low frequencies and attenuates its high ones. The artefacts of the source
separation in the stems of the bed, which plays alone at rest, are masked so.

A partition attenuates a sound more the higher its frequency: by the mass law 6 dB more per
octave, as a first-order low pass does. Its corner is TRANSMISSION_HZ, the first-order low pass
closest to the transmission of the Wood material of Steam Audio (Valve's acoustics engine for
games: 0.07 under 800 Hz, 0.014 from 800 Hz to 8 kHz, 0.005 above, so the mid band 14 dB and the
high band 23 dB under the low one; fitted within 3.5 dB RMS over the bands). Measured on the 25
songs of MoisesDB, the bed the separation gives against their own stems (2026-12-02): occluded,
the bed keeps all but 1.1 dB of its loudness (median) while the separation error loses 3.4 dB,
so the error lies 2.2 dB further under the bed (0.2 to 6.5 dB; in every song).
"""

import numpy as np
from scipy.signal import bilinear

from adamus.realtime.filters import Filter

TRANSMISSION_HZ = 689.0


def transmission(rate: int) -> Filter:
    """What the partition transmits, at ``rate``: a first-order low pass at TRANSMISSION_HZ."""
    b, a = bilinear([1.0], [1 / (2 * np.pi * TRANSMISSION_HZ), 1.0], rate)
    return np.asarray(b), np.asarray(a)
