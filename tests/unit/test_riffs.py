"""riffs: the bars of a song, the runs of bars in which its rest sounds as one riff, how often
each riff comes round, and where the music begins.

The songs of these tests are told bar by bar (bar_songs): each letter a bar, bars of one letter
alike and of the same chord, bars of two letters as unlike as any two."""

from dataclasses import replace
from string import ascii_uppercase

import numpy as np
import pytest

from adamus.errors import AdamusError
from adamus.riffs import (
    BAR_BEATS,
    CHANGE_DB,
    GRID_CHANGE,
    LEVEL_DB,
    LONG_RUN,
    MASKED_DB,
    RANGE_DB,
    REPEATS,
    SAME_CHORD,
    THIN_DB,
    UNHEARD_DB,
    UNPLAYABLE,
    Riffs,
    regular_places,
)
from adamus.song_analysis import rest_of
from adamus.stems import BEAT
from tests.support.bar_songs import (
    BED,
    LOUD_DB,
    PITCH_CLASSES,
    SECOND,
    TWO_RIFFS,
    told,
    with_second,
)

BEATS = 32


def riffs(word, chords=None, levels=None):
    return Riffs(told(word, chords, levels))


def test_the_bars_follow_the_downbeats_found():
    places = regular_places(BEATS, list(range(0, BEATS, BAR_BEATS)))
    assert places.tolist() == [beat % BAR_BEATS for beat in range(BEATS)]


def test_a_downbeat_found_a_beat_off_now_and_then_does_not_break_a_bar():
    downbeats = [0, 4, 8, 13, 16, 20, 24, 28]
    assert regular_places(BEATS, downbeats).tolist() == [beat % BAR_BEATS for beat in range(BEATS)]


def test_the_bars_move_where_more_than_grid_change_downbeats_agree_on_it_and_not_for_fewer():
    """Six downbeats on the bars, then four a beat later: moving the grid gains more than it
    costs; two a beat later do not."""
    count, early = 48, list(range(0, 24, BAR_BEATS))
    later = [*early, *range(25, 41, BAR_BEATS)]
    assert len(later) - len(early) > GRID_CHANGE
    places = regular_places(count, later)
    assert places[:21].tolist() == [beat % BAR_BEATS for beat in range(21)]
    assert places[25:].tolist() == [(beat - 1) % BAR_BEATS for beat in range(25, count)]
    fewer = [*early, 25, 29]
    assert len(fewer) - len(early) < GRID_CHANGE
    assert regular_places(count, fewer).tolist() == [beat % BAR_BEATS for beat in range(count)]


def test_the_first_downbeat_alone_places_the_bars():
    count = 2 * BAR_BEATS
    assert regular_places(count, [0]).tolist() == [beat % BAR_BEATS for beat in range(count)]


def test_the_beats_before_the_first_downbeat_are_a_bar_of_their_own_and_the_music_begins_after():
    """The riff from the song's first beat, its first downbeat two beats in: those two beats are a
    run of their own, likened to no bar, and the music begins at the first whole bar."""
    song = told("A" * 8 + "KLMNOPQR", "AB" * 4 + "KLMNOPQR")
    whole = Riffs(song)
    assert whole.first_whole == 0 and whole.runs[0] == (0, 8) and whole.start == 0
    later = Riffs(replace(song, downbeats=[beat + 2 for beat in song.downbeats]))
    assert later.bar_start[:3].tolist() == [0, 2, 6] and later.first_whole == 1
    assert later.runs[0] == (0, 1) and later.start == 2


def test_bars_sound_alike_against_how_unlike_two_bars_of_the_song_usually_are():
    found = riffs(TWO_RIFFS)
    assert found.distance(2, 4) == 0.0 and found.distance(2, 3) == pytest.approx(1.0)
    assert found.tail_distance(3, 9) == 0.0 and found.tail_distance(3, 10) == pytest.approx(1.0)
    assert found.same_chord(2, 8) and not found.same_chord(2, 3)


def test_each_bar_ends_where_the_next_begins_the_last_at_the_end_of_the_song():
    found = riffs(TWO_RIFFS)  # no two bars side by side alike
    bars = len(found.bar_start)
    assert [found.tail_distance(k, k + 1) for k in range(bars - 1)] == pytest.approx(
        [1.0] * (bars - 1)
    )


def test_two_triads_sharing_two_notes_are_not_the_same_chord_however_loud():
    """C major against A minor, cosine distance 1/3: SAME_CHORD is half that; C major played
    louder is C major still."""
    c_major, a_minor = np.zeros(PITCH_CLASSES), np.zeros(PITCH_CLASSES)
    c_major[[0, 4, 7]], a_minor[[9, 0, 4]] = 1.0, 1.0
    apart = 1 - c_major @ a_minor / (np.linalg.norm(c_major) * np.linalg.norm(a_minor))
    assert apart == pytest.approx(2 * SAME_CHORD)
    song = told(TWO_RIFFS)
    harmony = np.array(song.harmony)
    for bar, chord in ((2, 3 * c_major), (3, 3 * a_minor), (4, c_major)):
        harmony[:, bar * BAR_BEATS : (bar + 1) * BAR_BEATS] = chord[:, None]
    found = Riffs(replace(song, harmony=harmony.tolist()))
    assert found.same_chord(2, 4) and not found.same_chord(2, 3)


def test_a_bar_goes_on_the_riff_where_it_is_like_one_a_period_before_it():
    """A riff of A B begins its run at its first B, the first bar like one a period before."""
    assert riffs(TWO_RIFFS).runs == [(0, 1), (1, 2), (2, 3), (3, 10), (10, 11), (11, 18),
                                     (18, 19), (19, 20)]  # fmt: skip


def test_a_bar_louder_than_level_db_than_the_bars_before_begins_a_run():
    levels = [0.0] * 6 + [LEVEL_DB + 1] + [0.0] * 13
    assert riffs(TWO_RIFFS, levels=levels).runs[3:5] == [(3, 6), (6, 10)]


def test_bars_where_the_rest_is_unheard_db_under_its_loudest_are_alike_however_quiet():
    """Bars of B at -60 and -100 dB: none is heard, so they are one run, and none to rest on."""
    quiet = [-60.0, -100.0] * 2
    assert max(quiet) <= -UNHEARD_DB
    found = riffs("IJKL" + "AAAA" + "MNOP" + "BBBB", levels=[0.0] * 12 + quiet)
    assert found.runs[-1] == (12, 16) and not found.restable[-1]


def test_a_run_more_than_thin_db_under_the_median_bar_is_not_rested_on():
    thin = [0.0] * 10 + [-THIN_DB - 1] * 8 + [0.0] * 2
    found = riffs(TWO_RIFFS, levels=thin)
    assert found.restable == [True] * 4 + [False] * 2 + [True] * 2


def test_bars_where_no_stem_of_the_rest_is_heard_are_not_rested_on():
    """The bed not heard over bar 4, from its start to its end (8 to 10 s): the riff of A B is
    no riff to rest on, however loud its power tells it is."""
    song = told(TWO_RIFFS)
    found = Riffs(replace(song, unheard={BED: [[8.0, 10.0]]}))
    assert found.runs[3] == (3, 10) and not found.restable[3] and found.restable[5]
    in_part = replace(song, unheard={BED: [[8.1, 9.9]]})  # heard in part of the bar
    assert Riffs(in_part).restable[3]


def test_a_rest_that_sounds_exactly_alike_in_most_bars_is_refused():
    """As one silent most of the song: no two bars usually differ, and none is a riff."""
    with pytest.raises(AdamusError, match=UNPLAYABLE):
        riffs("A" * 8 + "BCD", "AB" * 4 + "BCD")


def test_a_riff_comes_round_after_as_many_bars_as_its_chords_do():
    """A B A B: 2 bars, not 4 as well (the fewer of two as good); X Y Z Y on one sound: 4, not 2,
    as #thatPOWER's riff was looped B B B (2026-12-04); chords that never come round: none."""
    assert riffs(TWO_RIFFS).periods == [None, None, None, 2, None, 2, None, None]
    four = riffs("IJ" + "A" * 8 + "KLMNOPQR", "IJ" + "ABCB" * 2 + "KLMNOPQR")
    assert four.periods[2] == 4
    never = riffs("IJ" + "A" * 8 + "KLMNOPQR", "IJ" + "ABCDEFGH" + "KLMNOPQR")
    assert never.runs[2] == (2, 10) and never.periods[2] is None


def test_a_riff_comes_round_after_eight_bars_where_half_of_eight_bars_more_are_compared():
    """Beat It's riff X Y X Y W Y X Y, then its first half again: 8, as all four bars have the
    chords of the bar eight before; with three bars after the eight, too few to tell: 2."""
    riff = "ABABCBAB"
    found = riffs("IJ" + "A" * 12 + "KLMNOPQR", "IJ" + riff + riff[:4] + "KLMNOPQR")
    assert found.runs[2] == (2, 14) and found.periods[2] == 8
    found = riffs("IJ" + "A" * 11 + "KLMNOPQR", "IJ" + riff + riff[:3] + "KLMNOPQR")
    assert found.runs[2] == (2, 13) and found.periods[2] == 2


def test_a_riff_whose_chords_come_round_in_repeats_of_its_bars_comes_round():
    """A B A B A B A B, then C D: six of eight bars have the chords of the bar two before."""
    assert 6 / 8 == REPEATS
    found = riffs("IJ" + "A" * 10 + "KLMNOPQR", "IJ" + "ABABABABCD" + "KLMNOPQR")
    assert found.runs[2] == (2, 12) and found.periods[2] == 2


def test_a_riff_of_two_bars_alike_comes_round_after_one():
    found = riffs("IJ" + "AA" + "KL" + "B" * 8 + "MNOP")
    assert found.runs[2] == (2, 4) and found.periods[2] == 1


def test_a_riff_ending_on_a_turnaround_still_comes_round():
    """A B A B A B A C: five of six bars have the chords of the bar two before."""
    assert 5 / 6 >= REPEATS
    found = riffs("IJ" + "A" * 8 + "KLMNOPQR", "IJ" + "ABABABAC" + "KLMNOPQR")
    assert found.runs[2] == (2, 10) and found.periods[2] == 2


def test_the_music_begins_on_the_first_riff_of_long_run_bars():
    found = riffs(TWO_RIFFS)
    assert found.runs[3][1] - found.runs[3][0] >= LONG_RUN
    assert found.start == found.bar_start[3]


def test_the_music_begins_on_a_riff_as_loud_as_the_songs_riffs_usually_are():
    """An intro riff CHANGE_DB + 1 under the two after it, as If You Want Blood's quiet guitar
    intro: the music begins on the first of the two."""
    word = "AB" * 3 + "CD" * 4 + "EF" * 4 + "GH"
    found = riffs(word, levels=[-CHANGE_DB - 1] * 6 + [0.0] * 18)
    assert found.runs[1] == (1, 6) and found.restable[1]
    assert found.start == found.bar_start[7]


def test_a_song_whose_rest_has_no_riff_of_long_run_bars_is_refused():
    with pytest.raises(AdamusError, match=UNPLAYABLE):
        riffs("IJKLMNOPQRST")


@pytest.mark.parametrize(("over_db", "one_riff"), [(-5.0, False), (-MASKED_DB - 5, True)])
def test_a_stem_masked_db_under_the_loudest_of_its_bar_is_as_quiet_as_any_there(over_db, one_riff):
    """A second stem of the bed drops by more than LEVEL_DB from bar 6 of the riff of A B: it
    breaks the riff where it is heard over the bass, not where it is MASKED_DB under it."""
    drop = LEVEL_DB + 1
    song = with_second(told(TWO_RIFFS), [over_db] * 6 + [over_db - drop] * 14)
    assert set(rest_of(song)) == {BED, SECOND}
    assert ((3, 10) in Riffs(song).runs) == one_riff


def test_drums_joining_a_bed_far_under_its_song_follow_the_riffs_of_the_bed():
    """The bass of TWO_RIFFS under drums 12 dB louder, which carry the song: the drums join the
    bed at rest (song_analysis.rest_of) but its riffs are the bed's, as loud as it alone, where
    Winner's rest was heard as well so (2026-12-05)."""
    alone = told(TWO_RIFFS)
    drums = (np.array(alone.power[BED]) * 10 ** (12 / 10)).tolist()
    song = replace(
        alone,
        unheard={**alone.unheard, BEAT: []},
        register={**alone.register, BEAT: 3000.0},
        power={**alone.power, BEAT: drums},
    )
    assert list(rest_of(song)) == [BED, BEAT]
    found, bed = Riffs(song), Riffs(alone)
    assert (found.runs, found.run_loud, found.start) == (bed.runs, bed.run_loud, bed.start)


def test_bands_range_db_under_the_loudest_of_a_stem_are_as_quiet_as_any():
    """Two bars of A, all but its band far under the loudest of the song, one 30 dB under the
    other: alike."""
    song = told(TWO_RIFFS)
    floor = LOUD_DB - RANGE_DB
    for bar, under_db in ((3, 10.0), (5, 40.0)):
        for band in range(len(song.sound[BED])):
            for beat in range(bar * BAR_BEATS, (bar + 1) * BAR_BEATS):
                if band != ascii_uppercase.index("B"):
                    song.sound[BED][band][beat] = floor - under_db
    assert Riffs(song).distance(3, 5) == 0
