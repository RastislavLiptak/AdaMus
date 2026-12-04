"""Occlusion of the music at rest: heard as from an adjacent room, through a partition that
transmits its low frequencies and attenuates its high ones, and unoccluded in focus. Rest and
focus then differ in timbre too, not only in which stems play, and the artefacts of the source
separation in the stems of the bed, which plays alone at rest, are masked.

A partition attenuates a sound more the higher its frequency: by the mass law 6 dB more per
octave, as a first-order low pass does. Its corner is TRANSMISSION_HZ, the first-order low pass
closest to the transmission of the Wood material of Steam Audio (Valve's acoustics engine for
games: 0.07 under 800 Hz, 0.014 from 800 Hz to 8 kHz, 0.005 above, so the mid band 14 dB and the
high band 23 dB under the low one; fitted within 3.5 dB RMS over the bands). Measured on the 25
songs of MoisesDB, the bed the separation gives against their own stems (2026-12-02): occluded,
the bed keeps all but 1.1 dB of its loudness (median) while the separation error loses 3.4 dB,
so the error lies 2.2 dB further under the bed (0.2 to 6.5 dB; in every song).

The music is heard on the direct path as much as ``direct`` says, from 0, fully occluded, to 1,
unoccluded, and transmitted through the partition for the rest, as Steam Audio mixes a partly
occluded source: the low frequencies are the same all along, the high ones scaled by ``direct``.
Occlusion changes the timbre of the music, not its loudness as ITU-R BS.1770 weighs it: the bed
at rest is raised by a makeup gain (makeup_gain), and partly occluded it is as loud too (with a
first-order low pass the power of the two paths mixed so goes with the square of ``direct``).
The filter runs through every block whether occluded or not, so that the music is the same
however it is cut into blocks and however often the occlusion turns.
"""

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import bilinear, lfilter

from adamus import constants as c
from adamus.song_analysis import k_filters
from adamus.song_library import CHANNELS, FULL_SCALE

TRANSMISSION_HZ = 689.0
PIECE = 2**18  # frames of a song measured at once, so that a whole song is never in memory twice

Filter = tuple[ArrayLike, ArrayLike]  # its numerator and denominator


class Occlusion:
    """Occludes the music at ``rate`` [frames x CHANNELS], its bed at rest raised by
    ``makeup`` (makeup_gain)."""

    def __init__(self, rate: int, makeup: float) -> None:
        self._makeup = makeup
        self._transmission = FilterChain([transmission(rate)])

    def apply(self, sound: np.ndarray, direct: np.ndarray) -> np.ndarray:
        """``sound`` with each of its frames heard on the direct path as much as ``direct``
        says, transmitted for the rest."""
        transmitted = self._transmission(sound)
        share = direct[:, None]
        gain = 1 / np.sqrt(share**2 + (1 - share**2) / self._makeup**2)
        return gain * (transmitted + share * (sound - transmitted))


class FilterChain:
    """``filters`` one after another through a sound in pieces [frames x CHANNELS], each piece
    going on from the state the one before left them in."""

    def __init__(self, filters: list[Filter]) -> None:
        self._filters = filters
        self._states = [np.zeros((max(np.size(b), np.size(a)) - 1, CHANNELS)) for b, a in filters]

    def __call__(self, sound: np.ndarray) -> np.ndarray:
        for index, (b, a) in enumerate(self._filters):
            sound, self._states[index] = lfilter(b, a, sound, axis=0, zi=self._states[index])
        return sound


def direct_in(state: str) -> float:
    """How much of the music is heard on the direct path in ``state``: all of it in focus,
    none at rest."""
    return 1.0 if state == c.FOCUS else 0.0


def transmission(rate: int) -> Filter:
    """What the partition transmits, at ``rate``: a first-order low pass at TRANSMISSION_HZ."""
    b, a = bilinear([1.0], [1 / (2 * np.pi * TRANSMISSION_HZ), 1.0], rate)
    return np.asarray(b), np.asarray(a)


def makeup_gain(stems: dict[str, np.ndarray], rest: dict[str, float], rate: int) -> float:
    """The gain that keeps the bed of a song, fully occluded, as loud as unoccluded (BS.1770:
    the power of each channel K-weighted, added, over the whole song without gating),
    the stems of the song 16-bit at ``rate`` (song_library.stems_in) and ``rest`` the gains of
    those of its bed at rest; never so much that it peaks over the whole song, nor under 1."""
    occluded = FilterChain([transmission(rate)])
    weighted, weighted_occluded = FilterChain([*k_filters(rate)]), FilterChain([*k_filters(rate)])
    power = power_occluded = peak = peak_occluded = 0.0
    for begin in range(0, len(next(iter(stems.values()))), PIECE):
        pieces = {name: stem[begin : begin + PIECE] / FULL_SCALE for name, stem in stems.items()}
        bed = np.asarray(sum(pieces[name] * gain for name, gain in rest.items()))
        filtered = occluded(bed)
        power += float(np.sum(weighted(bed) ** 2))
        power_occluded += float(np.sum(weighted_occluded(filtered) ** 2))
        peak = max(peak, float(np.abs(sum(pieces.values())).max()))
        peak_occluded = max(peak_occluded, float(np.abs(filtered).max()))
    if peak_occluded == 0:  # a bed that never sounds
        return 1.0
    return max(1.0, min(float(np.sqrt(power / power_occluded)), peak / peak_occluded))
