"""occlusion: the music heard through a double wall, its high frequencies attenuated by the mass
law of each of its two partitions."""

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from adamus.realtime.filters import Filter, FilterChain
from adamus.realtime.occlusion import PARTITIONS_HZ, partition, transmission
from tests.support.filter_sounds import RATE, level_db, tone


def under_db(filters: list[Filter], hz: float) -> float:
    return level_db(tone(hz)) - level_db(FilterChain(filters)(tone(hz)))


def test_behind_a_partition_the_high_frequencies_fall_6_db_an_octave_over_its_corner():
    """The mass law: a first-order low pass, 3 dB down at its corner, the middle of the music
    attenuated as through the Wood of Steam Audio (11.6 dB at 2.5 kHz)."""
    wood = [partition(RATE, PARTITIONS_HZ[0])]
    for hz, expected in ((60.0, 0.0), (PARTITIONS_HZ[0], 3.0), (2500.0, 11.6)):
        assert under_db(wood, hz) == pytest.approx(expected, abs=0.15)
    assert under_db(wood, 5000.0) - under_db(wood, 2500.0) == pytest.approx(6.0, abs=0.5)


def test_behind_the_double_wall_they_fall_as_much_as_behind_the_two_one_after_the_other():
    for hz, expected in ((60.0, 0.1), (500.0, 4.8), (2500.0, 25.8)):
        assert under_db(transmission(RATE), hz) == pytest.approx(expected, abs=0.15)


def test_the_first_corner_is_the_first_order_low_pass_closest_to_the_wood_of_steam_audio():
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
    assert round(best.x) == PARTITIONS_HZ[0]
