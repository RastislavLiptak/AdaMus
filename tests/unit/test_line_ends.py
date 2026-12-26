"""line_ends: where the lines of the lyrics end."""

import numpy as np
import pytest

from adamus import line_ends
from adamus.line_ends import (
    AROUND_S,
    DIP_AFTER_S,
    DIP_BEFORE_S,
    DIP_DB,
    LEAST_LIKELY,
    LINES_APART_S,
    LOUD_AFTER_S,
    LOUD_BEFORE_S,
    NEAR_DB,
    PEAKS_APART_S,
    SMOOTH_STEPS,
    SUREST,
    UNSURE,
    between_lines,
    line_ends_of,
    under_surest,
)
from adamus.song_analysis import ANALYSIS_RATE, LEVEL_S
from adamus.song_models import line_detector

SUNG_DB, QUIET_DB = -20.0, -60.0
STEP_S = 0.05  # of what the stand-in model answers


def level_with(*dips, seconds=20.0):
    """How loud vocals are in each LEVEL_S (dB): SUNG_DB, but in each of ``dips`` (start, end,
    level)."""
    level = np.full(round(seconds / LEVEL_S), SUNG_DB)
    for start, end, level_db in dips:
        level[round(start / LEVEL_S) : round(end / LEVEL_S)] = level_db
    return level


def odds_of(under):
    """The likelihood ``under`` (log-odds) that of one half."""
    return 1 / (1 + np.exp(under))


@pytest.fixture
def heard(monkeypatch):
    """Has the model hear a line begin at each given time, as likely as given."""

    def hearing(starts):
        likely = np.zeros(400)
        for time, how in starts.items():
            likely[round(time / STEP_S)] = how
        monkeypatch.setattr(line_detector, "line_starts", lambda vocals: likely)
        monkeypatch.setattr(line_detector, "STEP_S", STEP_S)
        monkeypatch.setattr(line_ends, "SMOOTH_STEPS", 1e-6)  # heard as told

    return hearing


def test_a_line_ends_where_the_voice_falls_before_the_next_begins(heard):
    """The next begins at 5 s; the voice falls to a quarter of a second before it, and is quiet up
    to 10 ms before."""
    heard({5.0: 0.5})
    assert line_ends_of(np.ones(1), level_with((4.74, 5.0, QUIET_DB)), LEVEL_S) == [[4.74, 5.0]]


def test_a_line_is_heard_only_where_the_model_is_nearly_as_sure_as_at_its_surest(heard):
    """Of four, one just UNSURE under the surest is a line, one just further under it is not; nor
    is one nearly as sure that lies closer than LINES_APART_S to a surer one, after it or before."""
    after, before = 14.0 + LINES_APART_S - STEP_S, 17.0 - LINES_APART_S + STEP_S
    heard({5.0: 0.5, 8.0: odds_of(UNSURE - 0.01), 11.0: odds_of(UNSURE + 0.01), 14.0: 0.5,
           after: 0.49, before: 0.49, 17.0: 0.5})  # fmt: skip
    times = (5.0, 8.0, 11.0, 14.0, after, before, 17.0)
    dips = [(time - 0.1, time, QUIET_DB) for time in times]
    found = line_ends_of(np.ones(1), level_with(*dips), LEVEL_S)
    assert [following for _, following in found] == [5.0, 8.0, 14.0, 17.0]


def test_the_first_line_of_a_song_ends_none(heard):
    heard({5.0: 0.5, 9.0: 0.5})
    level = level_with((0.0, 5.0, QUIET_DB), (8.9, 9.0, QUIET_DB))
    assert line_ends_of(np.ones(1), level, LEVEL_S) == [[8.9, 9.0]]


def test_silent_vocals_have_no_lines():
    assert line_ends_of(np.zeros(10 * line_detector.RATE), level_with(seconds=10), LEVEL_S) == []


def test_how_sure_a_start_is_counts_against_those_around_it_alone():
    """The surest of the song lies further than AROUND_S from the second, which is the surest
    around itself."""
    times, likely = np.array([10.0, 10.0 + AROUND_S + 1]), np.array([0.9, 0.2])
    assert under_surest(times, likely) == pytest.approx([0.0, 0.0])
    near = under_surest(np.array([10.0, 11.0]), likely)
    assert near[0] < 0 < near[1]  # the surest is a quantile, a little under the most certain
    assert near[1] - near[0] == pytest.approx(np.log(9) - np.log(0.25))
    assert np.all(np.isfinite(under_surest(times, np.array([0.0, 1.0]))))


@pytest.mark.parametrize(
    ("dips", "line"),
    [
        ([(4.90, 4.96, -30.0)], [4.90, 4.96]),  # a breath of 60 ms
        ([(4.90, 4.96, -30.0), (4.80, 4.90, -29.5)], [4.80, 4.96]),  # already nearly as quiet
        ([(4.90, 4.96, -30.0), (4.80, 4.90, -28.0)], [4.90, 4.96]),
        ([(4.60, 5.04, QUIET_DB)], [4.60, 5.04]),  # up to the last quiet moment
        ([(4.60, 4.90, QUIET_DB), (4.90, 5.0, -39.0)], [4.60, 5.0]),  # 18 dB under is quiet
    ],
)
def test_a_line_ends_where_the_voice_first_comes_near_its_deepest_dip(dips, line):
    assert between_lines(level_with(*dips), LEVEL_S, 5.0) == pytest.approx(line)


def test_a_line_that_ends_as_the_song_begins_is_found():
    """Nearer to its start than the voice is looked at before a line."""
    dip = (0.2, 0.3, QUIET_DB)
    assert between_lines(level_with(dip), LEVEL_S, 0.3) == pytest.approx([0.2, 0.3])


def test_what_the_model_answers_is_smoothed_over_its_neighbours(monkeypatch):
    """A step sure alone counts for as much as the Gaussian of SMOOTH_STEPS leaves of it."""
    time = 300 * line_detector.STEP_S
    level = level_with((time - 0.1, time, QUIET_DB))
    left = 1 / np.sum(np.exp(-(np.arange(-8, 9) ** 2) / (2 * SMOOTH_STEPS**2)))
    for how, lines in ((1.01, 1), (0.99, 0)):
        likely = np.zeros(400)
        likely[300] = how * LEAST_LIKELY / left
        monkeypatch.setattr(line_detector, "line_starts", lambda vocals, likely=likely: likely)
        assert len(line_ends_of(np.ones(1), level, LEVEL_S)) == lines


def test_the_lines_are_heard_at_the_rate_the_song_is_analysed_at():
    assert line_detector.RATE == ANALYSIS_RATE


def test_the_lines_are_told_as_measured():
    """On 36 songs whose lyrics are timed, and at the places judged by ear (2026-12-25)."""
    assert (UNSURE, SUREST, LEAST_LIKELY, SMOOTH_STEPS) == (0.9, 0.9, 0.03, 2.0)
    assert (PEAKS_APART_S, LINES_APART_S, AROUND_S) == (0.35, 0.5, 30.0)
    assert (DIP_BEFORE_S, DIP_AFTER_S, LOUD_BEFORE_S, LOUD_AFTER_S) == (0.2, 0.05, 0.6, 0.4)
    assert (DIP_DB, NEAR_DB) == (18.0, 1.0)
