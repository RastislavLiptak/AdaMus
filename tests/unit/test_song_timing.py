"""song_timing: where the downbeats of a song lie against the music, told by its repetitions, and
how far from the grid a jump lands.

The band of these tests strikes short bursts of noise: each letter of a song told bar by bar
(bar_songs) a rhythm of its own, so that bars of one letter sound alike, and the music is placed
against the grid as the test shifts it."""

from dataclasses import replace
from string import ascii_uppercase

import numpy as np
import pytest

from adamus.song_form import BAR_BEATS, SongForm
from adamus.song_timing import (
    FILL_BARS,
    LINE_BARS,
    STEADY_LEAST,
    STEADY_S,
    SURE_FIT,
    UNKNOWN,
    Timing,
    attacks_of,
    fill_by_tempo,
    grouped,
    lag,
    solved,
    steady,
    tie_by_tempo,
    timing_of,
)
from tests.support.bar_songs import BEAT_S, told

RATE = 8000  # Hz: a frame of attacks is a whole number of samples, 8
BURST_S = 0.004
SIXTEENTHS = 4  # of a beat
# an intro, a riff of four bars four times, an outro: every bar of the riff has three like it
WORD = "IJ" + "ABCD" * 4 + "EF"
OFF_BAR, EARLY_S = 10, 0.03


def band(word: str, late_s: float = 0.0, late_from: int = 0) -> np.ndarray:
    """The band playing ``word``: in each bar a burst on every beat and on the sixteenths its
    letter tells, from the bar ``late_from`` on ``late_s`` later."""
    noise = np.random.default_rng(0).standard_normal(round(BURST_S * RATE))
    bar_s = BAR_BEATS * BEAT_S
    mono = np.zeros(round((len(word) * bar_s + 1.0) * RATE))
    for bar, letter in enumerate(word):
        code = ascii_uppercase.index(letter) + 1
        steps = [step for step in range(BAR_BEATS * SIXTEENTHS)
                 if step % SIXTEENTHS == 0 or code >> (step % 7) & 1]  # fmt: skip
        for step in steps:
            at = bar * bar_s + step * BEAT_S / SIXTEENTHS + (late_s if bar >= late_from else 0.0)
            start = round(at * RATE)
            mono[start : start + len(noise)] += noise
    return mono


def test_the_attacks_rise_where_a_burst_begins_and_nowhere_else():
    mono = np.zeros(RATE)
    mono[RATE // 2 : RATE // 2 + 40] = 1.0
    attacks, per_s = attacks_of(mono, RATE)
    assert per_s == pytest.approx(1000.0)
    assert abs(np.argmax(attacks) / per_s - 0.5) < 0.005
    assert attacks[: int(0.45 * per_s)].max() == 0.0 and attacks[int(0.56 * per_s) :].max() == 0.0


def test_two_stretches_of_the_same_music_match_shifted_by_how_far_they_lie_apart():
    attacks, per_s = attacks_of(band("ABAB"), RATE)
    bar_s = BAR_BEATS * BEAT_S
    frames, fit = lag(attacks, per_s, bar_s, 3 * bar_s - 0.02, 1)
    assert frames == round(0.02 * per_s) and fit > 0.9
    assert lag(attacks, per_s, 0.5, 3 * bar_s, -1) == (0, -1.0)  # nothing CONTEXT_S before it


def test_a_jump_between_bars_known_against_each_other_lands_by_their_offsets():
    timing = Timing(np.array([0.0, 0.01, 0.04]), np.array([0, 0, UNKNOWN]), np.zeros(0), 1000.0)
    assert timing.shift(0.0, 0, 9.0, 1) == pytest.approx(0.01)
    assert timing.placed_together(0, 1) and not timing.placed_together(0, 2)
    assert not timing.placed_together(2, 2)  # not known, not even against itself


def test_a_jump_between_bars_not_known_against_each_other_lands_where_the_music_before_matches():
    """The music before the landing lies 20 ms later than before the cut: it lands there; where
    it matches nowhere, on the grid."""
    attacks, per_s = attacks_of(band("ABABAB", late_s=0.02, late_from=3), RATE)
    unknown = np.full(6, UNKNOWN)
    timing = Timing(np.full(6, np.nan), unknown, attacks, per_s)
    bar_s = BAR_BEATS * BEAT_S
    assert timing.shift(2 * bar_s, 2, 4 * bar_s, 4) == pytest.approx(0.02, abs=0.002)
    silent = Timing(np.full(6, np.nan), unknown, np.zeros_like(attacks), per_s)
    assert lag(silent.attacks, per_s, 2 * bar_s, 4 * bar_s, -1)[1] < SURE_FIT
    assert silent.shift(2 * bar_s, 2, 4 * bar_s, 4) == 0.0


def test_a_downbeat_the_grid_places_off_the_music_is_placed_where_the_music_plays_it():
    """The grid places the downbeat of the 11th bar EARLY_S early: placed against the bars that
    repeat it, it lies that much later than the grid; the bars of the intro and the outro, which
    nothing repeats, are not known."""
    song = told(WORD)
    beats = list(song.beats)
    beats[OFF_BAR * BAR_BEATS] -= EARLY_S
    form = SongForm(replace(song, beats=beats))
    timing = timing_of(form, band(WORD), RATE)
    same = [bar for bar in range(len(WORD)) if timing.groups[bar] == timing.groups[OFF_BAR]]
    assert OFF_BAR - 4 in same and OFF_BAR + 4 in same
    others = [bar for bar in same if bar != OFF_BAR]
    apart = timing.offsets[OFF_BAR] - np.median(timing.offsets[others])
    assert apart == pytest.approx(EARLY_S, abs=0.002)
    assert timing.shift(0.0, OFF_BAR - 4, 0.0, OFF_BAR) == pytest.approx(EARLY_S, abs=0.002)
    assert set(timing.groups[[0, 1, -2, -1]]) == {UNKNOWN}


def test_the_measures_are_solved_for_one_offset_of_each_bar_and_tie_their_bars():
    measures = [(0, 1, 10), (1, 2, 10), (0, 2, 20)]
    assert solved(4, measures)[2] - solved(4, measures)[0] == pytest.approx(20.0, abs=0.1)
    assert grouped(5, [(0, 1, 0), (3, 4, 0)]).tolist()[2] == UNKNOWN
    groups = grouped(5, [(0, 1, 0), (3, 4, 0)])
    assert groups[0] == groups[1] != groups[3] == groups[4]


def test_a_song_keeps_its_tempo_where_its_downbeats_follow_from_the_two_before():
    count = STEADY_LEAST + 3
    grid = np.arange(count) * 2.0
    one = np.zeros(count, dtype=int)
    assert steady(grid, one)
    wavering = grid + np.where(np.arange(count) % 2, 2 * STEADY_S, 0.0)
    assert not steady(wavering, one)
    assert not steady(grid[:STEADY_LEAST], one[:STEADY_LEAST])  # too few to tell


def test_a_group_after_another_is_tied_to_it_by_the_tempo_of_its_last_two_bars():
    grid = np.arange(6) * 2.0
    offsets = np.array([0.0, 0.01, 0.02, 0.5, 0.5, 0.5])
    groups = np.array([0, 0, 0, 3, 3, 3])
    tie_by_tempo(grid, offsets, groups)
    assert groups.tolist() == [0] * 6
    assert offsets.tolist() == pytest.approx([0.0, 0.01, 0.02, 0.03, 0.03, 0.03])


def test_a_bar_not_known_near_known_ones_is_placed_on_their_line_where_the_bars_are_regular():
    count = LINE_BARS + FILL_BARS
    grid = np.arange(count) * 2.0
    offsets = np.concatenate([[np.nan] * FILL_BARS, np.arange(LINE_BARS) * 0.001])
    groups = np.concatenate([[UNKNOWN] * FILL_BARS, [7] * LINE_BARS])
    fill_by_tempo(grid, offsets, groups)
    assert groups.tolist() == [7] * count
    assert offsets[0] == pytest.approx(-FILL_BARS * 0.001)
    uneven = grid.copy()
    uneven[1:] += 0.5  # a beat the tracker added: the grid's bars are not regular
    offsets = np.concatenate([[np.nan] * FILL_BARS, np.zeros(LINE_BARS)])
    groups = np.concatenate([[UNKNOWN] * FILL_BARS, [7] * LINE_BARS])
    fill_by_tempo(uneven, offsets, groups)
    assert groups[0] == UNKNOWN and groups[FILL_BARS - 1] == 7
