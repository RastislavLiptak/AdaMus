"""riff_holds: the blocks of riffs rest may hold, how many times the song plays each in a row,
the runs of its riffs, and how rest holds a block bar by bar.

The songs of these tests are told bar by bar (bar_songs): each letter a bar, bars of one letter
alike and of the same chord, bars of two letters as unlike as any two."""

import numpy as np
import pytest

from adamus.riff_holds import (
    Block,
    Holding,
    RiffHolds,
    bar_tolerance,
    next_riff,
    played_in_a_row,
    runs,
)
from adamus.song_form import ALIKE, NO_BAR, PHRASE_BARS, SongForm
from tests.support.bar_songs import ONE_RIFF, mapped, not_placed, told

BAR_S = 2.0
BLOCK_AT = 8


def rest_plays(holds: RiffHolds, since: int, bars: int) -> list[int]:
    """The bars rest plays from bar ``since`` on, as far as its holds take it, ``bars`` of them
    at most, or to the end of the song."""
    holding, bar, heard = Holding(since, since), since, []
    while len(heard) < bars and bar < len(holds.blocks):
        holding, back = holds.at(holding, bar)
        bar = bar if back is None else back
        heard.append(bar)
        holding = holds.played(holding, bar)
        bar += 1
    return heard


def one_block(times: int, before: int = 0, count: int = 24) -> RiffHolds:
    """Holds of a song of ``count`` bars of BAR_S, with a block of four bars from bar BLOCK_AT the
    song plays ``times`` in a row, the next riff after it, in a run that begins ``before`` bars
    before the block and lasts to the end."""
    blocks, played, beyond = np.zeros(count, int), np.zeros(count, int), np.full(count, NO_BAR)
    blocks[BLOCK_AT], played[BLOCK_AT], beyond[BLOCK_AT] = 4, times, BLOCK_AT + 4
    first = BLOCK_AT - before
    run = np.where(np.arange(count) < first, 0, 1)
    return RiffHolds(
        blocks, played, beyond, run, np.array([first, count]),
        np.array([first * BAR_S, (count - first) * BAR_S]), np.full(count, BAR_S),
    )  # fmt: skip


def test_a_block_is_a_phrase_the_song_plays_twice_in_a_row_or_more_the_longest_first():
    holds = mapped(told(ONE_RIFF)).holds
    assert holds.blocks[4] == 8 and holds.plays[4] == 3  # bars 2 to 25 hold three of eight
    assert holds.blocks[16] == PHRASE_BARS and holds.plays[16] == 6
    assert (holds.blocks[:4] == 0).all()  # the intro and the phrase after it lead in


def test_no_block_ends_where_the_song_never_comes_past_its_seam():
    """ONE_RIFF goes back after bar 22: its riff goes on to bar 25, which it never plays."""
    song_map = mapped(told(ONE_RIFF))
    end, _ = song_map.seam
    starts = np.flatnonzero(song_map.holds.blocks)
    assert len(starts) and (starts + song_map.holds.blocks[starts] < end).all()
    assert not song_map.focus_jumps[end:].any() and not song_map.rest_jumps[end:].any()


def test_no_block_is_held_where_its_ends_are_not_placed_against_each_other():
    holds = mapped(told(ONE_RIFF), timing=not_placed(len(ONE_RIFF))).holds
    assert (holds.blocks == 0).all()


def test_no_block_is_held_over_a_bar_rest_cannot_go_on_from():
    heard = [bar != 14 for bar in range(len(ONE_RIFF))]
    song_map = mapped(told(ONE_RIFF), bed_heard=heard)
    assert not song_map.safe[14]
    for b in np.flatnonzero(song_map.holds.blocks):
        assert not b <= 14 < b + song_map.holds.blocks[b]


def test_rest_holds_a_block_as_long_as_the_song_plays_its_run_and_then_plays_on():
    """Rest begins at bar 16 of a run of 23 bars (46 s): the block of four bars from it four
    times is 32 s, with the six bars after it 44 s; a fifth time would be 52 s."""
    heard = rest_plays(mapped(told(ONE_RIFF)).holds, 16, 40)
    assert heard == [*[16, 17, 18, 19] * 4, *range(20, len(ONE_RIFF))]


def test_rest_holds_a_block_no_more_times_than_the_song_plays_it_in_a_row():
    """Focus played two passes of the run before the block: room for two more, the song plays it
    twice in a row (one more) or three times (two more)."""
    block = list(range(BLOCK_AT, BLOCK_AT + 4))
    after = list(range(BLOCK_AT + 4, BLOCK_AT + 8))
    assert rest_plays(one_block(times=2, before=8), BLOCK_AT, 12) == [*block * 2, *after]
    assert rest_plays(one_block(times=3, before=8), BLOCK_AT, 16) == [*block * 3, *after]


def test_rest_holds_no_block_whose_pass_would_outlast_the_run():
    """Focus played one bar of the run before the block, 2 s: no room for a pass of 8 s."""
    heard = rest_plays(one_block(times=3, before=1), BLOCK_AT, 8)
    assert heard == list(range(BLOCK_AT, BLOCK_AT + 8))


def test_a_block_begins_only_where_rest_has_played_whole_from_its_first_bar():
    holds = one_block(times=3)
    later = BLOCK_AT + 1
    holding, back = holds.at(Holding(played_from=later, next_from=later), BLOCK_AT)
    assert holding.block is None and back is None
    holding, back = holds.at(Holding(played_from=2, next_from=2), BLOCK_AT)
    assert holding.block == Block(BLOCK_AT + 4, BLOCK_AT, 2) and back is None


def test_after_a_block_rest_holds_only_another_riff():
    holds = one_block(times=2)
    end = BLOCK_AT + 4
    holding = Holding(BLOCK_AT, BLOCK_AT, block=Block(end, BLOCK_AT, 0), run=1, spent_s=16.0)
    holding, back = holds.at(holding, end)
    assert back is None and holding.block is None and holding.next_from == end


def test_rest_counts_the_bars_it_plays_in_a_run():
    holds = one_block(times=2, before=2)  # the run begins at bar 6
    holding = holds.played(holds.played(Holding(played_from=4, next_from=4), 4), 5)
    assert holding.run == 0 and holding.spent_s == 2 * BAR_S
    assert holds.played(holding, 6).spent_s == BAR_S and holds.played(holding, 6).run == 1


def test_the_song_plays_a_block_in_a_row_as_often_as_its_bars_repeat_one_after_another():
    """Bars 0-1 repeat at 2-3 and at 6-7, not at 4-5: twice in a row at most."""
    repeats = np.eye(8, dtype=bool)
    for a, b in [(2, 0), (3, 1), (6, 0), (7, 1)]:
        repeats[a, b] = repeats[b, a] = True
    assert played_in_a_row(repeats, 0, 2) == 2


def test_the_next_riff_is_where_a_block_no_longer_repeats_on_average_with_its_chords():
    song = told("IJ" + "ABCD" * 3 + "ABEF" + "GHKL")
    form = SongForm(song)
    unlike, chords = form.distance(), form.same_chords()
    assert next_riff(unlike, chords, 2, 4) == 14  # ABEF is ABCD varied, yet half its chords differ


def test_a_bar_is_on_the_run_of_a_riff_where_it_is_alike_a_bar_one_two_or_four_before():
    form = SongForm(told("IJ" + "ABCD" * 2 + "ABCB" + "EFGH"))
    assert runs(form.distance()).tolist() == [0, 1, 2, 3, 4, *[5] * 9, 6, 7, 8, 9]


def test_a_repetition_may_vary_a_bar_as_much_as_the_song_varies_its_riffs():
    count = 24
    unlike = np.ones((count, count))
    for bar in range(PHRASE_BARS, count):
        unlike[bar, bar - PHRASE_BARS] = unlike[bar - PHRASE_BARS, bar] = 0.3
    assert bar_tolerance(unlike) == pytest.approx(0.3)
    assert bar_tolerance(np.ones((count, count))) == ALIKE  # nothing repeats to tell
