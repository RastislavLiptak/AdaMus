"""makeup: the bed at rest raised to lie as far under the whole song in every song, its peak never
over that of the song."""

import numpy as np
import pytest

from adamus.realtime.filters import FilterChain
from adamus.realtime.makeup import (
    NO_MAKEUP,
    PIECE,
    UNDER_FOCUS_DB,
    makeup_gain,
    power_spectrum,
    response,
)
from adamus.realtime.occlusion import partition
from adamus.song_library import CHANNELS, FULL_SCALE
from tests.support.filter_sounds import RATE, SECONDS, as_stem, loudness_db, noise


def song_of(stems: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(sum(stem / FULL_SCALE for stem in stems.values()))


def darker(sound: np.ndarray) -> np.ndarray:
    """``sound`` without its high frequencies, as effects at rest leave it."""
    return FilterChain([partition(RATE)])(sound)


def test_what_a_filter_does_to_a_spectrum_is_what_it_does_to_the_sound():
    sound = noise(seconds=1.0)
    filtered = np.sum(power_spectrum(iter([darker(sound)])))
    found = np.sum(power_spectrum(iter([sound])) * response(partition(RATE)))
    assert found == pytest.approx(filtered, rel=1e-3)


@pytest.mark.parametrize("left", [0.05, 0.5])
def test_rest_lies_as_far_under_focus_however_little_its_effects_leave(left):
    stems = {"bass": as_stem(noise(1)), "piano": as_stem(noise(2)), "drums": as_stem(3 * noise(3))}
    through = left * darker(noise(1))
    raised = makeup_gain(stems, through, RATE) * through
    assert loudness_db(raised) == pytest.approx(
        loudness_db(song_of(stems)) - UNDER_FOCUS_DB, abs=0.05
    )


def test_its_loudness_counts_both_its_channels():
    """BS.1770 adds the power of the channels: what differs between them counts as much."""
    stems = {"bass": as_stem(noise(1)), "drums": as_stem(3 * noise(8))}
    through = np.stack([noise(6)[:, 0], np.zeros(len(noise(6)))], axis=1)
    raised = makeup_gain(stems, through, RATE) * through
    assert loudness_db(raised) == pytest.approx(
        loudness_db(song_of(stems)) - UNDER_FOCUS_DB, abs=0.05
    )


def test_rest_never_peaks_over_the_song():
    """A click in the bed that its effects made taller: its peak holds all of the bed down."""
    stems = {"bass": as_stem(noise(1)), "drums": as_stem(noise(2))}
    song, through = song_of(stems), 0.01 * darker(noise(1))
    through[RATE] = 1.0
    raised = makeup_gain(stems, through, RATE) * through
    assert np.abs(raised).max() == pytest.approx(np.abs(song).max(), rel=1e-6)
    assert loudness_db(raised) < loudness_db(song) - UNDER_FOCUS_DB - 1.0


def test_a_bed_that_never_sounds_has_no_makeup():
    silent = np.zeros((round(SECONDS * RATE), CHANNELS))
    assert makeup_gain({"drums": as_stem(noise(4))}, silent, RATE) == NO_MAKEUP


def test_a_song_longer_than_a_piece_is_measured_whole():
    """It sounds in its second piece only, and so does its bed."""
    late = np.concatenate([np.zeros((PIECE, CHANNELS)), noise(1)])
    stems = {"bass": as_stem(late), "drums": as_stem(3 * late)}
    raised = makeup_gain(stems, 0.5 * late, RATE) * 0.5 * late
    assert loudness_db(raised) == pytest.approx(
        loudness_db(song_of(stems)) - UNDER_FOCUS_DB, abs=0.05
    )
