"""The makeup gain of the music at rest: raised after its effects so that rest lies as far under
focus in every song, UNDER_FOCUS_DB, as ITU-R BS.1770 weighs loudness (the power of each channel
K-weighted, added, over the whole song without gating), but never peaks over the song.

Rest is then heard about 35 % as loud as focus (in sones, ISO 532-1), from 32 to 39 % in the songs
of the library. Raised to be as loud as without its effects and stepped back from there by as much
in every song, it lay between 28 and 46 %. At 26 to 33 % it was heard as too quiet, at 50 % as too
loud, and at 40 % as a little too loud (blind, 2026-12-25).
"""

from collections.abc import Iterator

import numpy as np
from numpy.polynomial.polynomial import polyval

from adamus.realtime.filters import Filter, amplitude
from adamus.song_analysis import k_filters
from adamus.song_library import FULL_SCALE

UNDER_FOCUS_DB = 13.0
NO_MAKEUP = 1.0
PIECE = 2**18  # frames of a song worked on at once: whole, its stems as floats fill the memory


def makeup_gain(stems: dict[str, np.ndarray], through: np.ndarray, rate: int) -> float:
    """The makeup gain of the song in ``stems`` (16-bit at ``rate``, song_library.stems_in) whose
    bed at rest sounds as ``through`` through the effects at rest [frames x CHANNELS]; none for a
    bed that never sounds."""
    if not np.any(through):
        return NO_MAKEUP
    whole = dict.fromkeys(stems, 1.0)
    heard = response(*k_filters(rate))
    song, bed = (
        np.sum(power_spectrum(pieces) * heard)
        for pieces in (played(stems, whole), pieces_of(through))
    )
    under_focus = np.sqrt(song / bed) * amplitude(-UNDER_FOCUS_DB)
    return float(min(under_focus, peak_of(played(stems, whole)) / peak_of(pieces_of(through))))


def response(*filters: Filter) -> np.ndarray:
    """What ``filters`` one after another scale each frequency of a power_spectrum by."""
    delay = np.exp(-2j * np.pi * np.fft.rfftfreq(PIECE))  # of a frame
    responses = [polyval(delay, np.asarray(b)) / polyval(delay, np.asarray(a)) for b, a in filters]
    return np.abs(np.prod(responses, axis=0)) ** 2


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
