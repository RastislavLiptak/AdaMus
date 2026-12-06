"""conductor: which bar of a song plays after which, in focus as the song goes, at rest held on
its riff.

The songs of these tests are told bar by bar (bar_songs), each bar BAR_S long: each letter a
bar, bars of one letter alike and of the same chord, bars of two letters as unlike as any two.
TWO_RIFFS begins, as the music does, on bar 3, its first B: a riff of A B from bar 3 to bar 9, one
of C D from bar 11 to bar 17, the first bar of each, A and C, a run of its own, as no bar before it
is like it."""

from dataclasses import replace
from string import ascii_uppercase

import numpy as np
import pytest

from adamus import constants as c
from adamus.realtime.conductor import HOLD_S, LOOSE_DB, SEAM_DB, SEAM_DISTANCE, SETTLE_S, Conductor
from adamus.riffs import BAR_BEATS, CHANGE_DB, LONG_RUN, SAME_RIFF, THIN_DB, Riffs
from tests.support.bar_songs import BEAT_S, BED, LOUD_DB, QUIET_DB, TWO_RIFFS, told

BAR_S = BAR_BEATS * BEAT_S
LOUDER = [0.0] * 12 + [CHANGE_DB + 2] * 8 + [0.0] * 2  # of a song of the riff of C after bar 11
# A riff of one sound whose chords come round every two bars, the part before it unlike it, and
# one louder after it, so that rest holds it; the same with its chords every four bars.
ONE_SOUND = (
    "IJ" + "A" * 8 + "KL" + "C" * 8 + "MN",
    "IJ" + "AB" * 4 + "KL" + "CD" * 4 + "MN",
    LOUDER,
)
FOUR = ("IJ" + "A" * 8 + "KLMNOPQR", "IJ" + "ABCB" * 2 + "KLMNOPQR", None)


def riffs_of(word, chords=None, levels=None) -> Riffs:
    return Riffs(told(word, chords, levels))


def walk(conductor: Conductor, beat: int, seconds: float) -> tuple[list[int], int]:
    """The bars ``conductor`` goes on into over ``seconds`` from ``beat``, and the beat it is at."""
    riffs, bars = conductor.riffs, []
    for _ in range(round(seconds / BEAT_S)):
        beat = conductor.following(beat)
        if riffs.place[beat] == 0:
            bars.append(int(riffs.bar_of[beat]))
    return bars, beat


def played(word, chords=None, levels=None, state=c.REST, seconds=60.0, bar=None) -> list[int]:
    """The bars the song ``word`` plays one after another over ``seconds``, told ``state`` from
    the first beat of ``bar``, or of the bar the music begins at."""
    riffs = riffs_of(word, chords, levels)
    conductor = Conductor(riffs)
    conductor.switch(state)
    beat = riffs.start if bar is None else int(riffs.bar_start[bar])
    return [int(riffs.bar_of[beat]), *walk(conductor, beat, seconds)[0]]


def test_in_focus_the_song_plays_on_and_after_its_last_beat_again_where_the_music_began():
    bars = played(TWO_RIFFS, state=c.FOCUS, seconds=19 * BAR_S)
    assert bars == [*range(3, 20), 3, 4, 5]


def test_at_rest_too_the_song_goes_on_after_its_last_beat_where_the_music_began():
    """And holds the riff it begins again in, as any other."""
    bars = played(TWO_RIFFS, seconds=14 * BAR_S, bar=18)
    assert bars == [18, 19, *range(3, 10), *range(4, 10)]


def test_at_rest_a_riff_is_held_going_back_by_whole_periods_as_far_as_it_repeats():
    """A B A B, never B B, back over six bars, not the last two."""
    bars = played(TWO_RIFFS, seconds=12 * BAR_S)
    assert bars == [*range(3, 10), *range(4, 10)]
    assert "".join(TWO_RIFFS[bar] for bar in bars) == "BABABAB" + "ABABAB"


def test_rest_holds_its_riff_as_soon_as_settle_s_is_over():
    """From bar 7, SETTLE_S over at the end of the riff of A B: back there."""
    assert 3 * BAR_S == SETTLE_S
    assert played(TWO_RIFFS, seconds=4 * BAR_S, bar=7) == [7, 8, 9, 4, 5]


def test_rest_plays_on_as_the_song_goes_for_settle_s_then_holds_where_it_is():
    """From bar 8, into the riff of C D at bar 10, SETTLE_S not over: held there."""
    assert 2 * BAR_S < SETTLE_S
    assert played(TWO_RIFFS, seconds=11 * BAR_S, bar=8) == [*range(8, 18), 12, 13]


@pytest.mark.parametrize("under_db", [0.0, 20.0])
def test_after_hold_s_rest_goes_on_into_the_next_riff_as_the_song_goes_and_holds_it(under_db):
    """Back at the end of the riff of A B after seven bars, as HOLD_S is not over; after
    thirteen, on into the riff of C D, through its first bar, then held: no riff comes after it.
    So however loud the song is."""
    assert 7 * BAR_S < HOLD_S <= 13 * BAR_S
    bars = played(TWO_RIFFS, levels=[-under_db] * len(TWO_RIFFS), seconds=30 * BAR_S)
    assert bars == [*range(3, 10), *range(4, 10), *range(10, 18), *range(12, 18), *range(12, 16)]


def test_after_hold_s_rest_goes_on_into_a_riff_it_holds_by_its_loop_alone():
    """The last bar of the riff of C D louder by more than LOOSE_DB: no seam at its end, but its
    loop holds it."""
    levels = [0.0] * 17 + [LOOSE_DB + 1] + [0.0] * 2
    bars = played(TWO_RIFFS, levels=levels, seconds=30 * BAR_S)
    assert bars == [*range(3, 10), *range(4, 10), *range(10, 17), *range(11, 17), *range(11, 16)]


def test_a_riff_from_the_songs_first_bar_is_held_back_to_that_bar():
    """No part before it whose decay would sound there."""
    bars = played("A" * 8 + "KLMN", "AB" * 4 + "KLMN", seconds=20 * BAR_S)
    assert bars == [*range(8), *range(8), *range(5)]


def test_after_hold_s_rest_goes_on_into_a_riff_of_long_run_bars():
    """The riff of C D four bars long, from its first D."""
    word = "IJ" + "AB" * 4 + "CD" * 2 + "C" + "EF"
    assert Riffs(told(word)).runs[5] == (11, 11 + LONG_RUN)
    bars = played(word, seconds=24 * BAR_S)
    assert bars == [*range(3, 10), *range(4, 10), *range(10, 15), *range(11, 15), *range(11, 14)]


def test_rest_finishes_a_riff_whose_last_bar_is_past_its_loop_where_hold_s_is_over_after_it():
    """The last bar of the riff of A B louder by more than SEAM_DB: no seam goes back from its
    end. Rest from bar 2 is at the end of its loop seven bars on, HOLD_S over a bar later: it plays
    that bar and goes on, not back for six bars more."""
    levels = [0.0] * 9 + [(SEAM_DB + LOOSE_DB) / 2] + [0.0] * 10
    assert 7 * BAR_S < HOLD_S <= 8 * BAR_S
    assert played(TWO_RIFFS, levels=levels, seconds=10 * BAR_S, bar=2) == list(range(2, 13))


@pytest.mark.parametrize("change_db", [CHANGE_DB + 1, -CHANGE_DB - 1])
def test_rest_never_goes_on_into_a_riff_louder_or_quieter_than_change_db(change_db):
    """Rest must neither build nor drop: the riff of A B is held."""
    assert -THIN_DB < change_db
    levels = [0.0] * 10 + [change_db] * 8 + [0.0] * 2
    assert set(played(TWO_RIFFS, levels=levels)) == set(range(3, 10))


def test_where_the_song_builds_next_rest_never_plays_a_riff_out_to_a_loose_seam():
    """The last bar of the riff of A B leads into a louder riff, louder itself by more than
    SEAM_DB, but less than LOOSE_DB: rest holds the riff by its loop, never playing that bar."""
    levels = [0.0] * 9 + [(SEAM_DB + LOOSE_DB) / 2] + [CHANGE_DB + 2] * 10
    bars = played(TWO_RIFFS, levels=levels)
    assert 9 not in bars and bars[:13] == [*range(3, 9), *range(3, 9), 3]


THIN = ("IJ" + "AB" * 4 + "XYZ" + "CD" * 4 + "EF", None, [0.0] * 10 + [-10.0] * 3 + [0.0] * 10)


def test_rest_never_goes_on_into_a_thin_part_even_within_settle_s():
    """Three bars THIN_DB and more under the rest of the song after the riff of A B."""
    assert played(*THIN, seconds=3 * BAR_S, bar=8) == [8, 9, 4, 5]


@pytest.mark.parametrize("under_db", [0.0, 20.0])
def test_after_hold_s_rest_goes_over_a_thin_part_into_the_next_riff_as_loud(under_db):
    """Back before the thin part the first time, over it the second: an even number of bars, to
    the first bar of the riff after it; so however loud the song is."""
    word, chords, levels = THIN
    bars = played(word, chords, [level - under_db for level in levels], seconds=20 * BAR_S)
    assert bars == [*range(3, 10), *range(4, 10), *range(14, 21), 15]


def test_rest_goes_over_a_thin_part_only_by_an_even_number_of_bars():
    """Two thin bars: the riff after them begins an odd number of bars on; held where it is."""
    levels = [0.0] * 10 + [-10.0] * 2 + [0.0] * 10
    assert set(played("IJ" + "AB" * 4 + "XY" + "CD" * 4 + "EF", levels=levels)) == set(range(3, 10))


@pytest.mark.parametrize(("under_db", "cut"), [(0.0, 0), (20.0, 0), (0.0, 1)])
@pytest.mark.parametrize(
    ("song", "stand_in", "turn"), [(ONE_SOUND, 4, "AB"), (FOUR, 6, "ABCB")], ids=["two", "four"]
)
def test_a_loop_onto_its_riffs_first_bar_lands_whole_periods_later_and_goes_on_into_its_second(
    song, stand_in, turn, under_db, cut
):
    """Bar 2, the riff's first, follows the part before it: rest plays it once, then lands on the
    bar whole periods after it, and after that bar goes on into bar 3, the riff's chords coming
    round as they do; so however loud the song is, and with one bar before the riff (``cut``)."""
    word, chords, levels = (part[cut:] for part in (*song[:2], song[2] or [0.0] * len(song[0])))
    levels = [level - under_db for level in levels]
    bars = [bar + cut for bar in played(word, chords, levels, seconds=17 * BAR_S)]
    assert bars == [*range(2, 10), stand_in, *range(3, 10), stand_in, 3]
    assert "".join(chords[bar - cut] for bar in bars) == (turn * len(bars))[: len(bars)]


def test_a_switch_clears_what_rest_counted_and_focus_goes_on_where_the_music_is():
    """Rest on the stand-in for the riff's first bar, focus goes on from it, not into bar 3; back
    at rest, the song plays on SETTLE_S again before it goes back."""
    riffs = riffs_of(*ONE_SOUND)
    conductor = Conductor(riffs)
    rest, beat = walk(conductor, riffs.start, 8 * BAR_S)
    assert rest == [*range(3, 10), 4]
    conductor.switch(c.FOCUS)
    focus, beat = walk(conductor, beat, 2 * BAR_S)
    assert focus == [5, 6]
    conductor.switch(c.REST)
    assert walk(conductor, beat, 6 * BAR_S)[0] == [7, 8, 9, 4, 3, 4]


def test_rest_begun_in_a_thin_part_plays_on_out_of_it_into_the_riff_after_it():
    assert played(*THIN, seconds=8 * BAR_S, bar=10) == list(range(10, 19))


def test_rest_never_goes_over_a_thin_part_into_a_riff_not_as_loud():
    """The riff after the thin part CHANGE_DB + 1 under the riff of A B: held where it is."""
    word, _, levels = THIN
    quieter = [*levels[:13], *[-CHANGE_DB - 1] * 8, 0.0, 0.0]
    assert set(played(word, levels=quieter)) == set(range(3, 10))


def test_rest_goes_on_into_the_next_riff_through_a_fill_of_bars_unlike_each_other():
    """Two bars of a fill, X Y, between the riffs: after HOLD_S rest goes through both into the
    riff of C D and holds that."""
    bars = played("IJ" + "AB" * 4 + "XY" + "CD" * 4 + "EF", seconds=24 * BAR_S)
    assert bars == [*range(3, 10), *range(4, 10), *range(10, 20), 14, 15]


def test_rest_never_goes_over_a_thin_part_after_which_no_riff_comes():
    word, levels = "IJ" + "AB" * 4 + "XYZ" + "EFGHIJKL", [0.0] * 10 + [-10.0] * 3 + [0.0] * 8
    assert set(played(word, levels=levels)) == set(range(3, 10))


def test_within_settle_s_rest_goes_back_at_its_loop_where_no_seam_at_its_end_keeps_it_from_thin():
    """The last bar of the riff of A B louder than LOOSE_DB, a thin part after it: from bar 7,
    within SETTLE_S, rest goes back at the end of its loop, not on into that bar and the thin part;
    louder by less, the loose seam at the riff's end keeps it, and it plays the bar."""

    def levels(last_db):
        return [0.0] * 9 + [last_db] + [-10.0] * 3 + [0.0] * 10

    word = THIN[0]
    assert played(word, levels=levels(LOOSE_DB + 1), seconds=3 * BAR_S, bar=7) == [7, 8, 3, 4]
    middle = (SEAM_DB + LOOSE_DB) / 2
    assert played(word, levels=levels(middle), seconds=3 * BAR_S, bar=7) == [7, 8, 9, 4]


def test_at_rest_a_riff_the_song_ends_in_is_held_as_any_other():
    """The riff of C D to the song's last bar: held by its loop, not begun again where the music
    began, by an odd number of bars, D D."""
    bars = played("IJ" + "AB" * 4 + "CD" * 4, seconds=10 * BAR_S, bar=10)
    assert bars == [*range(10, 18), 12, 13, 14]


def test_rest_never_goes_on_into_a_riff_it_cannot_hold_and_on_through_it():
    """After the riff of A B one of C that never comes round, no seam to hold it by, a thin part
    after it: rest holds the riff of A B, never going on into the thin part through the next."""
    word = "IJ" + "AB" * 4 + "C" * 8 + "XYZ" + "MNOP"
    chords = "IJ" + "AB" * 4 + "CDEFGHKL" + "XYZ" + "MNOP"
    levels = [0.0] * 18 + [-10.0] * 3 + [0.0] * 4
    assert set(played(word, chords, levels)) == set(range(3, 10))


def test_rest_never_lands_on_the_beats_before_the_first_downbeat():
    """The riff from the song's first beat, its first downbeat two beats in: a loop going back to
    that short bar would play half a bar."""
    song = told("AB" * 6 + "KLMN")
    riffs = Riffs(replace(song, downbeats=[beat + 2 for beat in song.downbeats]))
    conductor = Conductor(riffs)
    conductor.switch(c.REST)
    assert 0 not in walk(conductor, riffs.start, 60.0)[0]


def test_a_switch_lets_the_song_play_on_settle_s_again():
    """Rest for ten seconds, a bar of focus, rest again before the end of the riff of A B: within
    SETTLE_S it plays on, into the riff of C D, and does not go back at the riff's end."""
    riffs = riffs_of(TWO_RIFFS)
    conductor = Conductor(riffs)
    conductor.switch(c.REST)
    beat = walk(conductor, riffs.start, 5 * BAR_S)[1]
    conductor.switch(c.FOCUS)
    beat = walk(conductor, beat, BAR_S)[1]
    conductor.switch(c.REST)
    assert walk(conductor, beat, 2 * BAR_S)[0] == [10, 11]


def test_a_switch_lets_rest_hold_its_riff_hold_s_again():
    """Rest for HOLD_S, a bar of focus, rest again: at the end of the riff of A B it goes back, as
    it has held it for less than HOLD_S since."""
    riffs = riffs_of(TWO_RIFFS)
    conductor = Conductor(riffs)
    conductor.switch(c.REST)
    beat = walk(conductor, riffs.start, HOLD_S)[1]
    conductor.switch(c.FOCUS)
    beat = walk(conductor, beat, BAR_S)[1]
    conductor.switch(c.REST)
    assert walk(conductor, beat, 6 * BAR_S)[0] == [7, 8, 9, 4, 5, 6]


FILL = "IJ" + "AB" * 4 + "XY" + "CD" * 3 + "GH" * 4 + "EF"  # a riff of C D of 12 s after a fill


def test_rest_holds_the_riff_after_a_fill_hold_s_from_its_first_bar():
    """Gone on at bar 10 through the fill X Y, rest holds the riff of C D from bar 12, where it is
    held from: at its end, 12 s on, it goes back."""
    bars = played(FILL, seconds=40 * BAR_S)
    assert bars[13:30] == [*range(10, 18), 14, 15, 16, 17, *range(18, 23)]


def test_a_switch_in_a_fill_ends_the_way_on_and_rest_holds_from_the_switch():
    """Rest gone on into the fill X Y, a switch at its first bar: the riff of C D is held from
    there, HOLD_S over at its end, and rest goes on into the riff of G H."""
    riffs = riffs_of(FILL)
    conductor = Conductor(riffs)
    conductor.switch(c.REST)
    bars, beat = walk(conductor, riffs.start, 13 * BAR_S)
    assert bars[-1] == 10
    conductor.switch(c.FOCUS)
    conductor.switch(c.REST)
    assert walk(conductor, beat, 10 * BAR_S)[0] == list(range(11, 21))


def test_a_seam_is_smooth_only_where_the_ends_of_the_bars_before_it_sound_alike_too():
    """The last bar of the riff of A B sounds another band over its last two beats: a seam from
    its end is not smooth, though the bar is as alike as any over all its beats, and rest goes back
    by the loop before it."""
    song = told(TWO_RIFFS)
    for beat in (38, 39):  # the last two of bar 9
        song.sound[BED][ascii_uppercase.index("Z")][beat] = LOUD_DB
    riffs = Riffs(song)
    assert riffs.distance(9, 7) <= SEAM_DISTANCE < riffs.tail_distance(9, 7)
    conductor = Conductor(riffs)
    conductor.switch(c.REST)
    assert walk(conductor, riffs.start, 11 * BAR_S)[0] == [*range(4, 9), *range(3, 9)]


def test_rest_goes_on_at_the_end_of_its_loop_only_one_bar_before_the_riffs_end():
    """The last two bars of the riff of A B louder by more than SEAM_DB: its loop ends two bars
    before the riff does; there HOLD_S is over by the riff's end, but rest goes back, not on."""
    levels = [0.0] * 8 + [(SEAM_DB + LOOSE_DB) / 2] * 2 + [0.0] * 10
    assert played(TWO_RIFFS, levels=levels, seconds=8 * BAR_S, bar=2) == [*range(2, 8), 4, 5, 6]


def test_a_riff_whose_chords_come_round_every_bar_goes_back_by_an_even_number_of_bars():
    """A riff of seven bars of one chord: its loop is six bars, not seven."""
    bars = played("IJ" + "A" * 7 + "KLMN", seconds=13 * BAR_S)
    assert bars == [*range(2, 9), *range(3, 9), 3]


@pytest.mark.parametrize(
    ("chords", "levels"),
    [
        ("IJ" + "QR" + "AB" * 5 + "KLMN", None),
        ("IJ" + "AB" * 6 + "KLMN", [0.0] * 4 + [-(SEAM_DB + LOOSE_DB) / 2] * 2 + [0.0] * 12),
    ],
    ids=["chords", "level"],
)
def test_a_loop_is_lengthened_only_over_periods_of_the_same_chords_as_loud(chords, levels):
    """The riff's first period of other chords, or its second quieter by more than SEAM_DB: the
    loop is not lengthened over it onto the riff's first bar."""
    bars = played("IJ" + "A" * 12 + "KLMN", chords, levels, seconds=22 * BAR_S)
    assert bars == [*range(2, 14), *range(4, 14), 4]


def test_a_loop_is_lengthened_only_over_periods_that_sound_alike():
    """Bar 5 of a riff of one sound sounds another band too, less alike than SEAM_DISTANCE but
    the riff still: the loop is not lengthened over the period of bars 2 and 3 onto the riff's
    first bar, as the period after it is not alike."""
    word, chords = "IJ" + "A" * 12 + "KLMN", "IJ" + "AB" * 6 + "KLMN"
    song = told(word, chords)
    apart = (SEAM_DISTANCE + SAME_RIFF) / 2 * np.sqrt(2)  # of the band, against two letters
    for beat in range(5 * BAR_BEATS, 6 * BAR_BEATS):
        song.sound[BED][ascii_uppercase.index("Z")][beat] = QUIET_DB + apart * (LOUD_DB - QUIET_DB)
    riffs = Riffs(song)
    assert SEAM_DISTANCE < riffs.distance(5, 3) <= SAME_RIFF
    conductor = Conductor(riffs)
    conductor.switch(c.REST)
    assert walk(conductor, riffs.start, 21 * BAR_S)[0] == [*range(3, 14), *range(4, 14)]
