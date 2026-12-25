"""The makeup gains of the music at rest: what its effects took of its loudness is given back, and
it steps back from there by as much in every song, its bass further.

First the bed through its effects is raised to be as loud as without them, as ITU-R BS.1770 weighs
loudness (the power of each channel K-weighted, added, over the whole song without gating); its
bass, under BASS_HZ, is never raised over the bass of the whole song, nor its peak over the song's.

Then all of it goes STEP_BACK_DB down, and its bass BASS_STEP_BACK_DB further. Rest is so 8 to 12 LU
quieter than focus in the songs of the library, 4 to 7 of them as fewer stems play, and its bass 5.5
to 11 dB under that of the song. The step back of it all startled as focus came back over a beat
(2026-12-22); the owner asked for it again once focus came in over two (2026-12-25).
"""

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
from numpy.polynomial.polynomial import polyval

from adamus.realtime.filters import Filter, FilterChain, amplitude
from adamus.song_analysis import k_filters
from adamus.song_library import FULL_SCALE

BASS_HZ = 150.0  # the bass of the bed, its kick in it (the octaves of 63 and 125 Hz), lies under
SPLIT_ORDER = 4  # of the Linkwitz-Riley low pass that tells what lies under a frequency
STEP_BACK_DB = 2.0
BASS_STEP_BACK_DB = 4.0  # further than the rest of the bed
PIECE = 2**18  # frames of a song worked on at once: whole, its stems as floats fill the memory


class MakeupGains(NamedTuple):
    """How much the bed of a song is raised at rest: over its bass, and its bass."""

    makeup: float
    bass: float

    def bass_shelf(self, rate: int) -> Filter:
        """At ``rate``: what scales the bass against the rest of the bed."""
        return low_shelf(rate, BASS_HZ, self.bass / self.makeup)


NO_MAKEUP = MakeupGains(1.0, 1.0)


def makeup_gains(
    stems: dict[str, np.ndarray], rest: dict[str, float], through: np.ndarray, rate: int
) -> MakeupGains:
    """The makeup gains of the song in ``stems`` (16-bit at ``rate``, song_library.stems_in) whose
    bed at rest, the stems at their gains ``rest``, sounds as ``through`` through the effects at
    rest [frames x CHANNELS]; none for a bed that never sounds."""
    if not np.any(through):
        return NO_MAKEUP
    whole = dict.fromkeys(stems, 1.0)
    song, bed, raised = map(
        power_spectrum, (played(stems, whole), played(stems, rest), pieces_of(through))
    )
    heard, bass = response(rate, *k_filters(rate)), under(BASS_HZ, rate)
    makeup = np.sqrt(np.sum(bed * heard) / np.sum(raised * heard))
    headroom = np.sqrt(np.sum(song * bass) / np.sum(raised * bass))  # up to the bass of the song
    matched = MakeupGains(makeup, min(makeup, headroom))
    shelf = FilterChain([matched.bass_shelf(rate)])
    peak = makeup * peak_of(shelf(piece) for piece in pieces_of(through))
    down = min(1.0, peak_of(played(stems, whole)) / peak)
    return MakeupGains(
        float(matched.makeup * down * amplitude(-STEP_BACK_DB)),
        float(matched.bass * down * amplitude(-STEP_BACK_DB - BASS_STEP_BACK_DB)),
    )


def low_shelf(rate: int, hz: float, gain: float) -> Filter:
    """At ``rate``: what lies under ``hz`` scaled by ``gain``, what lies over it kept, half-way in
    decibels at ``hz``: Bristow-Johnson's shelf of slope 1 (the steepest with no overshoot); none
    at a ``gain`` of 1."""
    level = np.sqrt(gain)
    w = 2 * np.pi * hz / rate
    root, cos = np.sqrt(level) * np.sin(w) * np.sqrt(2), np.cos(w)
    up, down = (level + 1) - (level - 1) * cos, (level + 1) + (level - 1) * cos
    return (
        level * np.array([up + root, 2 * ((level - 1) - (level + 1) * cos), up - root]),
        np.array([down + root, -2 * ((level - 1) + (level + 1) * cos), down - root]),
    )


def frequencies(rate: int) -> np.ndarray:
    """Those of a power_spectrum at ``rate``."""
    return np.fft.rfftfreq(PIECE, 1 / rate)


def response(rate: int, *filters: Filter) -> np.ndarray:
    """What ``filters`` one after another scale the power of each frequency by."""
    delay = np.exp(-2j * np.pi * frequencies(rate) / rate)  # of a frame
    responses = [polyval(delay, np.asarray(b)) / polyval(delay, np.asarray(a)) for b, a in filters]
    return np.abs(np.prod(responses, axis=0)) ** 2


def under(hz: float, rate: int) -> np.ndarray:
    """How much of the power of each frequency lies under ``hz``: a Linkwitz-Riley low pass of
    SPLIT_ORDER, a quarter at ``hz`` itself."""
    return 1 / (1 + (frequencies(rate) / hz) ** SPLIT_ORDER) ** 2


def power_spectrum(pieces: Iterator[np.ndarray]) -> np.ndarray:
    """The power of each frequency of a sound in ``pieces`` [PIECE x CHANNELS at most], of its
    channels together."""
    spectra = (np.fft.rfft(piece, PIECE, axis=0) for piece in pieces)
    return np.asarray(sum(np.sum(np.abs(spectrum) ** 2, axis=1) for spectrum in spectra))


def peak_of(pieces: Iterator[np.ndarray]) -> float:
    return max(float(np.abs(piece).max()) for piece in pieces)


def pieces_of(sound: np.ndarray) -> Iterator[np.ndarray]:
    return (sound[begin : begin + PIECE] for begin in range(0, len(sound), PIECE))


def played(stems: dict[str, np.ndarray], gains: dict[str, float]) -> Iterator[np.ndarray]:
    """The ``stems`` named in ``gains`` together, each at its gain, piece by piece."""
    for begin in range(0, len(next(iter(stems.values()))), PIECE):
        yield np.asarray(
            sum(stems[name][begin : begin + PIECE] * (gain / FULL_SCALE)
                for name, gain in gains.items())
        )  # fmt: skip
