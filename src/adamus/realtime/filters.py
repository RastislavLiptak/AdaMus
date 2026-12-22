"""Filters that the music goes through block by block, each block going on from where the one
before left them, so that it is the same however it is cut into blocks."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter

from adamus.song_analysis import power_of
from adamus.song_library import CHANNELS

Filter = tuple[ArrayLike, ArrayLike]  # its numerator and denominator


def amplitude(gain_db: float) -> float:
    """What a gain of ``gain_db`` scales a sound by."""
    return float(np.sqrt(power_of(np.asarray(gain_db))))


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
