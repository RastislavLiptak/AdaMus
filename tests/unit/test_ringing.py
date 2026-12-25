"""ringing: how long a stem rings on by itself before anything new is struck in it."""

import numpy as np
import pytest

from adamus.realtime.ringing import FAINT_DB, FALL_DB, MOST_S, ONSET_DB, SILENT_DB, rings_on
from adamus.song_library import FULL_SCALE

RATE = 1000
BEAT_S = 0.5
SECONDS = np.arange(round(MOST_S * RATE)) / RATE


def stem(level_db: np.ndarray) -> np.ndarray:
    """A steady sound as loud as ``level_db`` at each frame, against full scale."""
    sound = 10 ** (level_db / 20) * FULL_SCALE
    return np.repeat(np.round(sound)[:, None], 2, axis=1).astype(np.int16)


def rings(level_db: np.ndarray) -> float:
    return rings_on(stem(level_db), RATE, BEAT_S)


def dying(db_a_second: float, from_db: float = -6.0) -> np.ndarray:
    return from_db - db_a_second * SECONDS


def struck(at_s: float, leap_db: float) -> np.ndarray:
    """A sound dying away, louder by ``leap_db`` from ``at_s`` on."""
    return dying(10.0) + leap_db * (at_s <= SECONDS)


def test_what_dies_away_rings_on_as_long_as_it_is_heard_out():
    assert rings(dying(10.0)) == MOST_S


def test_what_is_held_as_loud_or_silent_does_not_ring():
    just = FALL_DB / BEAT_S
    assert rings(dying(0.8 * just)) == 0.0 < rings(dying(1.2 * just))
    assert (
        rings(dying(10.0, from_db=SILENT_DB - 1)) == 0.0 < rings(dying(10.0, from_db=SILENT_DB + 1))
    )


def test_it_rings_until_something_is_struck_in_it_anew():
    assert rings(struck(1.2, ONSET_DB + 3)) == pytest.approx(1.1, abs=0.03)
    assert rings(struck(1.2, ONSET_DB - 1)) == MOST_S  # no leap of a new sound


def test_a_sound_that_swells_gently_is_no_new_one():
    swelling = dying(10.0)
    late = SECONDS >= 1.0
    swelling[late] += 20.0 * (SECONDS[late] - 1.0)  # by 10 dB in all, 1 dB in 0.1 s
    assert rings(swelling) == MOST_S


def test_what_stirs_far_under_what_was_struck_is_no_new_sound():
    fallen = np.where(SECONDS < 0.4, -6.0, -6.0 - FAINT_DB - 14.0)
    assert rings(fallen + 10.0 * (SECONDS >= 1.2)) == MOST_S
    assert rings(fallen + 20.0 * (SECONDS >= 1.2)) == pytest.approx(1.1, abs=0.03)


def test_the_waves_of_a_low_note_are_no_new_sounds():
    low = stem(dying(10.0)) * np.sin(2 * np.pi * 20.0 * SECONDS)[:, None]
    assert rings_on(low.astype(np.int16), RATE, BEAT_S) == MOST_S


def test_the_last_moments_of_a_song_do_not_ring():
    assert rings_on(stem(dying(10.0))[: RATE // 10], RATE, BEAT_S) == 0.0


def test_the_ringing_is_set_as_chosen_by_listening():
    """(2026-12-24)"""
    assert (MOST_S, FALL_DB, ONSET_DB, FAINT_DB, SILENT_DB) == (2.0, 2.5, 6.0, 24.0, -45.0)
