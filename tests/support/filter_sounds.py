"""Sounds that the effects on the music are measured with [frames x CHANNELS] at RATE, and how
they are measured."""

import numpy as np

from adamus.song_analysis import DECIBELS, k_weighted
from adamus.song_library import CHANNELS, FULL_SCALE

RATE = 48000
SECONDS = 4.0
NOISE_PEAK = 0.3


def tone(hz: float, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(round(seconds * RATE)) / RATE
    return np.repeat(np.sin(2 * np.pi * hz * t)[:, None], CHANNELS, axis=1)


def noise(seed: int = 0, seconds: float = SECONDS) -> np.ndarray:
    """Noise whose spectrum falls as music's does, 3 dB an octave (pink)."""
    frames = round(seconds * RATE)
    spectrum = np.random.default_rng(seed).normal(size=(frames // 2 + 1, CHANNELS)) + 0j
    spectrum[1:] /= np.sqrt(np.fft.rfftfreq(frames, 1 / RATE)[1:, None])
    spectrum[0] = 0
    sound = np.fft.irfft(spectrum, n=frames, axis=0)
    return NOISE_PEAK * sound / np.abs(sound).max()


def level_db(sound: np.ndarray) -> float:
    """Of the second half of ``sound``, after a filter has settled."""
    return float(DECIBELS * np.log10(np.mean(sound[len(sound) // 2 :] ** 2)))


def loudness_db(sound: np.ndarray) -> float:
    """As BS.1770 weighs it: the K-weighted power of each channel, added."""
    channels = [np.mean(k_weighted(channel, RATE) ** 2) for channel in sound.T]
    return float(DECIBELS * np.log10(np.sum(channels)))


def as_stem(sound: np.ndarray) -> np.ndarray:
    return np.round(sound * FULL_SCALE).astype(np.int16)
