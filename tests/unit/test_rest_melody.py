"""rest_melody: how loud the melody of the bed is at rest beat by beat."""

import numpy as np
import pytest

from adamus.realtime.filters import FilterChain
from adamus.realtime.occlusion import partition
from adamus.realtime.presence import presence_cut
from adamus.realtime.rest_melody import melody_at_rest
from adamus.song_analysis import decibels
from adamus.song_library import FULL_SCALE
from tests.support.filter_sounds import RATE, as_stem, noise, tone


def test_the_melody_at_rest_is_the_middle_of_the_bed_as_heard_there_beat_by_beat():
    """A tone of 1 kHz in the bed at half its gain, silent in the second of two beats; under it
    the bass of the bed, at 60 Hz, and the drums, out of the bed, loud all along: neither counts
    for much."""
    beats = [0.0, 1.0, 2.0]
    middle = tone(1000.0, 2.0)
    middle[RATE:] = 0.0
    stems = {"piano": as_stem(0.3 * middle), "bass": as_stem(0.3 * tone(60.0, 2.0)),
             "drums": as_stem(noise(seconds=2.0))}  # fmt: skip
    found = melody_at_rest(stems, {"piano": 0.5, "bass": 0.5}, RATE, beats)
    balance = FilterChain([presence_cut(RATE), partition(RATE)])
    heard = balance(0.5 * stems["piano"] / FULL_SCALE).mean(axis=1)
    assert found[0] == pytest.approx(float(decibels(np.mean(heard[:RATE] ** 2))), abs=0.5)
    assert found[1] < found[0] - 20
