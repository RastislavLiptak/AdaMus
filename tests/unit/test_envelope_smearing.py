"""envelope_smearing: the quick swings of each band of a stem taken out, its long-term spectrum,
its low frequencies and its stereo kept."""

import numpy as np
import pytest

from adamus.realtime.envelope_smearing import LOW_HZ, EnvelopeSmearing
from tests.support.filter_sounds import RATE, in_blocks, level_db, noise, tone


def smeared(sound: np.ndarray, rate: int = RATE) -> np.ndarray:
    """``sound`` [frames x CHANNELS] through the smearing, as it lies in ``sound``."""
    effect = EnvelopeSmearing(rate, 1)
    padded = np.concatenate([sound, np.zeros((effect.latency, 2))])
    return effect(padded[None])[0, effect.latency :]


def swinging(hz: float, swing_hz: float, seconds: float = 2.0) -> np.ndarray:
    """A tone of ``hz`` whose power swings ``swing_hz`` times a second, by 90 % either way."""
    t = np.arange(round(seconds * RATE)) / RATE
    return 0.3 * tone(hz, seconds) * np.sqrt(1 + 0.9 * np.sin(2 * np.pi * swing_hz * t))[:, None]


def swing(sound: np.ndarray, swing_hz: float) -> float:
    """How far the power of the second half of ``sound`` swings ``swing_hz`` times a second, as a
    share of it."""
    power = np.mean(sound[len(sound) // 2 :] ** 2, axis=1)
    t = np.arange(len(power)) / RATE
    return float(2 * np.abs(np.mean(power * np.exp(-2j * np.pi * swing_hz * t))) / np.mean(power))


def test_the_quick_swings_of_a_band_are_taken_out_and_the_slow_ones_left():
    def left(swing_hz: float) -> float:
        sound = swinging(1000.0, swing_hz)
        return swing(smeared(sound), swing_hz) / swing(sound, swing_hz)

    assert left(1.0) > 0.9
    assert left(4.0) == pytest.approx(0.67, abs=0.02)
    assert left(8.0) == pytest.approx(0.67, abs=0.02)


def test_the_low_frequencies_are_left_as_they_are():
    sound = swinging(LOW_HZ / 4, 8.0)
    heard = smeared(sound)
    assert np.abs(heard - sound)[2048:-2048].max() < 1e-3


def test_a_steady_sound_and_the_long_term_spectrum_of_music_are_kept():
    for hz in (60.0, 440.0, 5000.0, 15000.0):
        sound = 0.3 * tone(hz, 2.0)
        assert level_db(smeared(sound)) == pytest.approx(level_db(sound), abs=0.05)
    sound = noise(seconds=2.0)
    assert level_db(smeared(sound)) == pytest.approx(level_db(sound), abs=1.0)


def test_each_band_is_smeared_by_itself():
    """A band that swings leaves one that is steady, octaves away, alone."""
    steady = 0.1 * tone(6000.0, 2.0)
    heard = smeared(swinging(700.0, 8.0) + steady)
    alone = smeared(swinging(700.0, 8.0))
    assert np.abs((heard - alone) - steady)[RATE // 2 : -2048].max() < 0.01


def test_a_band_that_does_not_play_is_not_lifted():
    """Hiss far under the stem in bursts, 20 dB quieter between them: there it stays as quiet,
    where a band that plays is lifted."""
    t = np.arange(2 * RATE) / RATE
    bursts = tone(9000.0, 2.0) * np.where(t % 0.1 < 0.05, 1.0, 0.1)[:, None]
    loud = 0.3 * tone(400.0, 2.0)
    between = slice(round(1.075 * RATE), round(1.09 * RATE))

    def lift_db(level: float) -> float:
        left = smeared(loud + level * bursts) - smeared(loud)
        power = np.mean(left[between] ** 2) / np.mean((level * bursts[between]) ** 2)
        return float(10 * np.log10(power))

    assert lift_db(3e-5) == pytest.approx(0.0, abs=0.5)
    assert lift_db(0.03) > 5.0


def test_an_attack_out_of_silence_is_cut_by_as_much_as_the_averages_part():
    """The average over 80 ms lags the one over 10 ms: 4.8 dB at the most. Silence stays so."""
    sound = np.zeros((RATE, 2))
    assert not np.any(smeared(sound))
    sound[RATE // 2 :] = 0.3 * tone(1000.0, 0.5)
    power, heard = (
        np.mean(each[RATE // 2 : RATE // 2 + RATE // 10].reshape(10, -1) ** 2, axis=1)
        for each in (sound, smeared(sound))
    )  # of each 10 ms
    cuts = 10 * np.log10(power / heard)
    assert max(cuts) == pytest.approx(4.6, abs=0.3)


def test_the_channels_of_a_stem_move_alike_and_the_stems_apart():
    steady, hits = 0.2 * tone(500.0), swinging(900.0, 8.0, 1.0) * [1.0, 0.25]
    both = EnvelopeSmearing(RATE, 2)(np.stack([steady, hits]))
    assert np.allclose(both[0], EnvelopeSmearing(RATE, 1)(steady[None])[0], atol=1e-12)
    assert np.allclose(both[1][:, 1], 0.25 * both[1][:, 0], atol=1e-12)


def test_it_is_the_same_whatever_blocks_it_is_heard_in():
    sound = np.stack([noise(1, 1.0), swinging(900.0, 8.0, 1.0)])
    whole = EnvelopeSmearing(RATE, 2)(sound)
    assert np.abs(in_blocks(EnvelopeSmearing(RATE, 2), sound) - whole).max() < 1e-12


def test_its_window_lasts_as_long_whatever_the_rate():
    assert [EnvelopeSmearing(rate, 1).latency for rate in (44100, 48000, 96000)] == [
        1024,
        1024,
        2048,
    ]
