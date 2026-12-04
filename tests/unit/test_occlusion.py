"""occlusion: the music heard through a partition, its high frequencies attenuated by the mass
law and its loudness kept, and the makeup gain that keeps the bed of a song as loud."""

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from adamus.realtime.occlusion import (
    TRANSMISSION_HZ,
    Occlusion,
    makeup_gain,
)
from adamus.song_analysis import k_weighted
from adamus.song_library import CHANNELS, FULL_SCALE

RATE = 48000
SECONDS = 4.0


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
    return 0.3 * sound / np.abs(sound).max()


def heard(sound: np.ndarray, direct: float, makeup: float = 1.0) -> np.ndarray:
    return Occlusion(RATE, makeup).apply(sound, np.full(len(sound), direct))


def level_db(sound: np.ndarray) -> float:
    """Of the second half of ``sound``, after the filter has settled."""
    return float(10 * np.log10(np.mean(sound[len(sound) // 2 :] ** 2)))


def loudness_db(sound: np.ndarray) -> float:
    """As BS.1770 weighs it: the K-weighted power of each channel, added."""
    channels = [np.mean(k_weighted(channel, RATE) ** 2) for channel in sound.T]
    return float(10 * np.log10(np.sum(channels)))


def as_stem(sound: np.ndarray) -> np.ndarray:
    return np.round(sound * FULL_SCALE).astype(np.int16)


def test_unoccluded_the_music_is_as_it_was():
    sound = noise()
    assert np.abs(heard(sound, 1.0) - sound).max() < 1e-12


def test_occluded_the_high_frequencies_fall_6_db_an_octave_over_the_corner_and_the_low_pass():
    """The mass law: a first-order low pass, 3 dB down at its corner, the middle of the music
    attenuated as through the Wood of Steam Audio (11.6 dB at 2.5 kHz)."""

    def under_db(hz: float) -> float:
        return level_db(tone(hz)) - level_db(heard(tone(hz), 0.0))

    for hz, expected in ((60.0, 0.0), (TRANSMISSION_HZ, 3.0), (2500.0, 11.6)):
        assert under_db(hz) == pytest.approx(expected, abs=0.15)
    assert under_db(5000.0) - under_db(2500.0) == pytest.approx(6.0, abs=0.5)


def test_the_corner_is_the_first_order_low_pass_closest_to_the_wood_of_steam_audio():
    """Wood transmits 0.07 under 800 Hz, 0.014 up to 8 kHz and 0.005 above: the corner is, to
    the hertz, the one whose low pass lies closest to it in decibels over the audible range,
    every octave weighed alike."""
    hz = np.geomspace(20.0, 20000.0, 10000)
    wood = 20 * np.log10(np.select([hz < 800, hz < 8000], [0.07, 0.014], 0.005) / 0.07)

    def misfit(corner: float) -> float:
        return float(np.mean((-10 * np.log10(1 + (hz / corner) ** 2) - wood) ** 2))

    best = minimize_scalar(
        misfit, bounds=(100.0, 5000.0), method="bounded", options={"xatol": 0.01}
    )
    assert round(best.x) == TRANSMISSION_HZ


def test_partly_occluded_the_bed_is_as_loud_as_fully_and_un_occluded():
    sound = noise()
    makeup = 10 ** ((loudness_db(sound) - loudness_db(heard(sound, 0.0))) / 20)
    for direct in (0.0, 0.1, 0.3, 0.5, 0.8, 1.0):
        assert loudness_db(heard(sound, direct, makeup)) == pytest.approx(
            loudness_db(sound), abs=0.05
        )


def test_the_music_is_the_same_whatever_blocks_it_is_occluded_in():
    sound = noise(seconds=1.0)
    direct = np.clip(np.linspace(-0.5, 1.5, len(sound)), 0.0, 1.0)  # turning as it plays
    whole = Occlusion(RATE, 1.5).apply(sound, direct)
    occlusion, pieces, done = Occlusion(RATE, 1.5), [], 0
    for size in np.random.default_rng(1).integers(1, 3000, size=len(sound)):
        if done == len(sound):
            break
        pieces.append(occlusion.apply(sound[done : done + size], direct[done : done + size]))
        done += len(pieces[-1])
    assert np.abs(np.concatenate(pieces) - whole).max() < 1e-12


def test_the_makeup_gain_keeps_the_bed_occluded_as_loud_as_unoccluded():
    """Two stems in the bed at half gain, a third out of it; the song much louder than its
    bed, so the gain is not held under its peak."""
    bed, other, out = noise(1), noise(2), noise(3)
    stems = {"bass": as_stem(bed), "piano": as_stem(other), "drums": as_stem(3 * out)}
    makeup = makeup_gain(stems, {"bass": 0.5, "piano": 0.5}, RATE)
    played = 0.5 * (stems["bass"] + stems["piano"].astype(float)) / FULL_SCALE
    assert makeup > 1.0
    assert loudness_db(heard(played, 0.0, makeup)) == pytest.approx(loudness_db(played), abs=0.05)


def test_the_makeup_gain_never_raises_the_bed_over_the_peak_of_the_whole_song():
    """The bed is all of the song, played at 0.8 at rest: raised to its loudness, it
    would peak over the whole song."""
    stems = {"bass": as_stem(noise(1))}
    makeup = makeup_gain(stems, {"bass": 0.8}, RATE)
    sound = stems["bass"] / FULL_SCALE
    bed = 0.8 * sound
    assert np.abs(heard(bed, 0.0, makeup)).max() == pytest.approx(np.abs(sound).max(), rel=1e-6)
    assert loudness_db(heard(bed, 0.0, makeup)) < loudness_db(bed)


def test_the_makeup_gain_keeps_the_stereo_of_the_bed_as_loud_as_its_middle():
    """BS.1770 adds the power of the channels: what differs between them counts as much."""
    left, right = noise(6)[:, 0], noise(7)[:, 1]
    stems = {"bass": as_stem(np.stack([left, right], axis=1)), "drums": as_stem(noise(8))}
    makeup = makeup_gain(stems, {"bass": 1.0}, RATE)
    bed = stems["bass"] / FULL_SCALE
    assert loudness_db(heard(bed, 0.0, makeup)) == pytest.approx(loudness_db(bed), abs=0.05)


def test_the_makeup_gain_never_lowers_the_bed_where_the_whole_song_peaks_under_it():
    """The drums cancel most of the bass: the song peaks far under its bed."""
    bass = noise(9)
    stems = {"bass": as_stem(bass), "drums": as_stem(-0.9 * bass)}
    assert makeup_gain(stems, {"bass": 1.0}, RATE) == 1.0


def test_the_makeup_gain_never_lowers_the_bed_and_is_none_for_a_silent_one():
    frames = round(SECONDS * RATE)
    silent = {"bass": np.zeros((frames, CHANNELS), dtype=np.int16), "drums": as_stem(noise(4))}
    assert makeup_gain(silent, {"bass": 1.0}, RATE) == 1.0
    low = {"bass": as_stem(tone(50.0, SECONDS) * 0.1), "drums": as_stem(0.05 * noise(5))}
    assert makeup_gain(low, {"bass": 1.0}, RATE) == pytest.approx(1.0, abs=0.01)


def test_the_makeup_gain_hears_the_bed_from_its_very_first_frame():
    """A click that opens the song, and nothing after it."""
    click = np.zeros((round(SECONDS * RATE), CHANNELS), dtype=np.int16)
    click[0] = FULL_SCALE // 2
    assert makeup_gain({"bass": click}, {"bass": 1.0}, RATE) > 1.0
