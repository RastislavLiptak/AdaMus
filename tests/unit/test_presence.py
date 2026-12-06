"""presence: the presence band of the music cut, its bass and its air kept."""

import pytest

from adamus.realtime.filters import FilterChain
from adamus.realtime.presence import PRESENCE_CUT_DB, PRESENCE_HZ, presence_cut
from tests.support.filter_sounds import RATE, level_db, tone


def cut_db(hz: float) -> float:
    return level_db(tone(hz)) - level_db(FilterChain([presence_cut(RATE)])(tone(hz)))


def test_the_presence_band_is_cut_most_at_its_centre_and_half_as_much_at_1_and_4_khz():
    assert cut_db(PRESENCE_HZ) == pytest.approx(PRESENCE_CUT_DB, abs=0.05)
    for hz in (1140.0, 4200.0):
        assert cut_db(hz) == pytest.approx(PRESENCE_CUT_DB / 2, abs=0.1)


def test_the_bass_and_the_air_are_kept():
    for hz in (60.0, 150.0, 16000.0):
        assert cut_db(hz) == pytest.approx(0.0, abs=0.15)
