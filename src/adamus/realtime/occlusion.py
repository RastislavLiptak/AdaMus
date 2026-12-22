"""Occlusion of the music at rest: heard as from an adjacent room, through a wall that transmits its
low frequencies and attenuates its high ones. The artefacts of the source separation in the stems
of the bed, which plays alone at rest, are masked so.

A partition attenuates a sound more the higher its frequency: by the mass law 6 dB more per
octave, as a first-order low pass does. The wall is a double one, two partitions one behind the
other, 12 dB per octave over both corners, PARTITIONS_HZ. The first is the first-order low pass
closest to the transmission of the Wood material of Steam Audio (Valve's acoustics engine for
games: 0.07 under 800 Hz, 0.014 from 800 Hz to 8 kHz, 0.005 above, so the mid band 14 dB and the
high band 23 dB under the low one; fitted within 3.5 dB RMS over the bands); one alone left the bed
too present (2026-12-22). Lower corners would step it back no further, only pile its energy up in
the low middle, where a mix sounds boxy.
"""

import numpy as np
from scipy.signal import bilinear

from adamus.realtime.filters import Filter

PARTITIONS_HZ = (689.0, 500.0)


def partition(rate: int, corner_hz: float) -> Filter:
    """What one partition transmits, at ``rate``: a first-order low pass at ``corner_hz``."""
    b, a = bilinear([1.0], [1 / (2 * np.pi * corner_hz), 1.0], rate)
    return np.asarray(b), np.asarray(a)


def transmission(rate: int) -> list[Filter]:
    """What the double wall transmits, at ``rate``."""
    return [partition(rate, corner_hz) for corner_hz in PARTITIONS_HZ]
