"""The makeup gains of the music at rest: what its effects took of its loudness is given back, and
its bass steps back from there by as much in every song.

First the bed through its effects is raised to be as loud as without them, as ITU-R BS.1770 weighs
loudness (the power of each channel K-weighted, added, over the whole song without gating). Its high
frequencies gone, raising it alone would make it boom, so its low end, under LOW_END_HZ, is held to
the share of the loudness it has in REFERENCE, the lighter effects at rest whose balance was picked
in blind listening (2026-12-06, three songs of three); its bass, under BASS_HZ, is never raised over
the bass of the whole song, nor its peak over the song's.

Then its bass goes BASS_STEP_BACK_DB down. Rest is so 6 to 10 LU quieter than focus in the songs of
the library, 7 in most, 4 to 7 of them as fewer stems play, and its bass 3.5 to 8 dB under that of
the song. All of it 2 dB further down, the music coming back in focus startled (2026-12-22).
"""

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
from numpy.polynomial.polynomial import polyval

from adamus.realtime.filters import Filter, FilterChain, amplitude
from adamus.realtime.occlusion import PARTITIONS_HZ, partition
from adamus.realtime.presence import presence_cut
from adamus.song_analysis import k_filters
from adamus.song_library import FULL_SCALE

LOW_END_HZ = 400.0  # the low end of the bed, as its share of the loudness is measured
HOLD_HZ = 300.0  # where the shelf that holds it is half-way
HOLDS_DB = range(-30, 1)  # how far it may be held; between them it is interpolated
BASS_HZ = 150.0  # the bass of the bed, its kick in it (the octaves of 63 and 125 Hz), lies under
SPLIT_ORDER = 4  # of the Linkwitz-Riley low pass that tells what lies under a frequency
BASS_STEP_BACK_DB = 4.0
REFERENCE = (8.0, 0.7)  # the depth (dB) and the Q of its presence cut; it had one partition
PIECE = 2**18  # frames of a song worked on at once: whole, its stems as floats fill the memory


class MakeupGains(NamedTuple):
    """How much the bed of a song is raised at rest: over its low end, its low end and its bass."""

    makeup: float
    low_end: float
    bass: float

    def shelves(self, rate: int) -> list[Filter]:
        """At ``rate``: what scales the low end and the bass against the rest of the bed."""
        return [
            low_shelf(rate, HOLD_HZ, self.low_end / self.makeup),
            low_shelf(rate, BASS_HZ, self.bass / self.low_end),
        ]


NO_MAKEUP = MakeupGains(1.0, 1.0, 1.0)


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
    hold = low_end_hold(bed, raised, rate)
    raised = raised * response(rate, low_shelf(rate, HOLD_HZ, hold))
    heard, bass = response(rate, *k_filters(rate)), under(BASS_HZ, rate)
    makeup = np.sqrt(np.sum(bed * heard) / np.sum(raised * heard))
    headroom = np.sqrt(np.sum(song * bass) / np.sum(raised * bass))  # up to the bass of the song
    matched = MakeupGains(makeup, makeup * hold, min(makeup, headroom) * hold)
    shelves = FilterChain(matched.shelves(rate))
    peak = makeup * peak_of(shelves(piece) for piece in pieces_of(through))
    down = min(1.0, peak_of(played(stems, whole)) / peak)
    return MakeupGains(
        float(matched.makeup * down),
        float(matched.low_end * down),
        float(matched.bass * down * amplitude(-BASS_STEP_BACK_DB)),
    )


def low_end_hold(bed: np.ndarray, through: np.ndarray, rate: int) -> float:
    """What the low end of the bed ``through`` its effects is scaled by to have at most the share
    of the loudness it has in REFERENCE, ``bed`` being that bed without effects (power_spectrum of
    each)."""
    heard, low_end = response(rate, *k_filters(rate)), under(LOW_END_HZ, rate)

    def share(power: np.ndarray) -> float:
        return float(np.sum(power * heard * low_end) / np.sum(power * heard))

    shares = [
        share(through * response(rate, low_shelf(rate, HOLD_HZ, amplitude(hold_db))))
        for hold_db in HOLDS_DB
    ]  # rising with the hold
    most = share(bed * response(rate, *reference(rate)))
    return amplitude(float(np.interp(most, shares, HOLDS_DB)))


def reference(rate: int) -> list[Filter]:
    """REFERENCE at ``rate``: a shallower presence cut, and the first partition alone."""
    return [presence_cut(rate, *REFERENCE), partition(rate, PARTITIONS_HZ[0])]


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
