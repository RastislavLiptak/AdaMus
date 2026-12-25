"""low_cut: the low frequencies of the music at rest attenuated, its high ones kept."""

import pytest

from adamus.realtime.filters import FilterChain
from adamus.realtime.low_cut import LOW_CUT_HZ, low_cut
from tests.support.filter_sounds import RATE, level_db, tone


def cut_db(hz: float) -> float:
    return level_db(tone(hz)) - level_db(FilterChain([low_cut(RATE)])(tone(hz)))


def test_the_low_frequencies_fall_6_db_an_octave_under_its_corner():
    """A first-order high pass, 3 dB down at its corner."""
    assert cut_db(LOW_CUT_HZ) == pytest.approx(3.0, abs=0.1)
    assert cut_db(150.0) == pytest.approx(13.6, abs=0.2)
    assert cut_db(75.0) - cut_db(150.0) == pytest.approx(6.0, abs=0.3)


def test_the_high_frequencies_are_kept():
    assert cut_db(6000.0) == pytest.approx(0.0, abs=0.1)
