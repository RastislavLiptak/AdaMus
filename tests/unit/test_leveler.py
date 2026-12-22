"""leveler: a stem drawn towards its own running level, its attacks down and what lies between its
notes up, no silence lifted; each stem and all of its channels by one gain of its own."""

import numpy as np
import pytest

from adamus.realtime import leveler
from adamus.realtime.leveler import (
    AMOUNT,
    LOOKAHEAD_S,
    MOST_BOOST_DB,
    MOST_CUT_DB,
    Leveler,
    leveler_gain,
)
from tests.support.filter_sounds import RATE, in_blocks, noise, tone

LATENCY = round(LOOKAHEAD_S * RATE)


@pytest.fixture(autouse=True)
def not_compiled(monkeypatch):
    """The gain worked out by Python itself, so that what runs its lines is known (coverage, and
    the mutation tests by it); that it is the same compiled has a test of its own."""
    monkeypatch.setattr(leveler, "leveler_gain", leveler_gain.py_func)


def leveled(sound: np.ndarray) -> np.ndarray:
    """``sound`` [frames x CHANNELS] through a leveler, as it lies in ``sound``."""
    padded = np.concatenate([sound, np.zeros((LATENCY, 2))])
    return Leveler(RATE, 1)(padded[None])[0, LATENCY:]


def level_between_db(sound: np.ndarray, begin_s: float, end_s: float) -> float:
    part = sound[round(begin_s * RATE) : round(end_s * RATE)]
    return float(10 * np.log10(np.mean(part**2)))


def held(level: float, seconds: float) -> np.ndarray:
    """A sound as loud at every frame, whose level is so known exactly."""
    return np.full((round(seconds * RATE), 2), level)


def pulsing(low: float, high: float, seconds: float = 1.6, period_s: float = 0.2) -> np.ndarray:
    """At ``low`` and at ``high`` by turns, half of ``period_s`` each."""
    t = np.arange(round(seconds * RATE)) / RATE
    return held(1.0, seconds) * np.where(t % period_s < period_s / 2, low, high)[:, None]


def test_a_steady_stem_plays_as_it_is():
    sound = held(0.3, 3.0)
    assert np.abs((leveled(sound) - sound)[2 * RATE : -LATENCY]).max() < 0.003


def test_a_pulsing_stem_keeps_what_the_amount_leaves_of_its_swings():
    """Loud and quiet by turns, 10 dB apart: 30 % of it is left."""
    sound = pulsing(0.1, 0.1 * 10**0.5)
    heard = leveled(sound)
    swing = level_between_db(heard, 1.33, 1.39) - level_between_db(heard, 1.43, 1.49)
    assert swing == pytest.approx((1 - AMOUNT) * 10.0, abs=0.7)
    middle = 10 * np.log10((0.1**2 + 0.1) / 2)  # of the power of the two
    assert level_between_db(heard, 1.2, 1.6) == pytest.approx(middle, abs=1.5)


def test_the_gain_is_down_before_an_attack_arrives():
    """An attack 20 dB over what it comes after: it is heard from its first cycle about as loud
    as it goes on, not let through at the gain of what came before it."""
    sound = 0.03 * tone(1000.0)
    sound[round(0.8 * RATE) :] *= 10
    heard = leveled(sound)
    first = np.abs(heard[round(0.8 * RATE) : round(0.803 * RATE)]).max()
    after = np.abs(heard[round(0.81 * RATE) : round(0.82 * RATE)]).max()
    assert first < 1.3 * after


def settled_db(level: float, running: float) -> float:
    """The gain a stem as loud as ``level`` settles at against a running level that stays
    ``running`` (the average of a power never moved)."""
    smoothing = np.array([0.9, 0.9, 1.0, 0.9, 0.9])
    state = np.array([[running**2, running**2, 1.0]])
    gains = leveler_gain.py_func(np.full((1, 1000), level**2), smoothing, state)
    return float(20 * np.log10(gains[0, -1]))


def test_the_gain_is_the_amount_of_what_would_hold_the_stem_at_its_level_within_its_most():
    assert settled_db(0.2, 0.1) == pytest.approx(-AMOUNT * 6.02, abs=0.01)
    assert settled_db(0.1, 0.2) == pytest.approx(AMOUNT * 6.02, abs=0.01)
    assert settled_db(0.9, 0.001) == pytest.approx(-MOST_CUT_DB, abs=0.01)
    assert settled_db(0.001, 0.9) == pytest.approx(MOST_BOOST_DB, abs=0.01)


def test_no_silence_is_lifted():
    """What is left of a stem 70 dB under full scale, as its hiss, is not raised."""
    assert settled_db(1e-5, 3e-4) == pytest.approx(0.0, abs=1e-6)
    assert settled_db(1e-5, 3.2e-4) == pytest.approx(MOST_BOOST_DB, abs=0.01)
    assert settled_db(1e-3, 3e-4) < -5.0  # but taken down as any


def test_the_channels_of_a_stem_move_alike_and_the_stems_apart():
    steady = 0.2 * tone(500.0)
    hits = pulsing(0.05, 0.8, 1.0) * [1.0, 0.25]
    both = Leveler(RATE, 2)(np.stack([steady, hits]))
    assert np.array_equal(both[0], Leveler(RATE, 1)(steady[None])[0])
    assert np.allclose(both[1][:, 1], 0.25 * both[1][:, 0], atol=1e-12)


def test_compiled_it_is_the_same_whatever_blocks_it_is_heard_in(monkeypatch):
    sound = np.stack([noise(1, 1.0), pulsing(0.05, 0.8, 1.0)])
    expected = Leveler(RATE, 2)(sound)
    monkeypatch.setattr(leveler, "leveler_gain", leveler_gain)
    assert np.abs(Leveler(RATE, 2)(sound) - expected).max() < 1e-9
    compiled = len(leveler_gain.signatures)
    assert np.abs(in_blocks(Leveler(RATE, 2), sound) - expected).max() < 1e-9
    assert len(leveler_gain.signatures) == compiled  # never again while the music plays
