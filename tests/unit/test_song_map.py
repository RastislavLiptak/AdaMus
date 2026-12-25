"""song_map: where the music may jump in focus and at rest, where its bed is heard at rest, the seam
that keeps the song from ending, the holes rest skips, the bars rest can go on from for ever and
where the music begins.

The songs of these tests are told bar by bar (bar_songs): each letter a bar, bars of one letter
alike, bars of two letters as unlike as any two."""

from dataclasses import replace

import numpy as np
import pytest

from adamus.song_form import ALIKE, BAR_BEATS, NO_BAR, PHRASE_BARS, SongForm, section_of
from adamus.song_map import (
    BREAK_S,
    LEAST_JUMP,
    LEAST_LOOP,
    MOSTLY,
    RUNWAY_MOST,
    SEAM_ALIKE,
    SILENT_DB,
    STOPPED_DB,
    VOCAL_HOLE_S,
    heard_at_rest,
    jump_cost,
    runways,
    safe_bars,
    seam_of,
    singer_back_late,
)
from adamus.stems import VOICE
from tests.support.bar_songs import (
    BEAT_S,
    BED,
    ONE_RIFF,
    THREE_SECTIONS,
    mapped,
    not_placed,
    spectrum,
    told,
)  # fmt: skip

# three sections of a riff of two bars each, the first taken for the intro
BAR_S = BAR_BEATS * BEAT_S
OTHER_OVER_DB = 35.0  # the bed so far under them is heard a quarter as much (song_form.MASK_DB)


def test_a_jump_costs_as_much_as_the_phrases_before_and_after_it_differ():
    unlike = SongForm(told(ONE_RIFF)).distance()
    cost = jump_cost(unlike)
    assert cost[6, 10] == pytest.approx(0.0, abs=1e-6)  # A to A, the riff all around
    assert cost[6, 9] > ALIKE  # A where B is
    assert cost[4, 8] == pytest.approx(0.5, abs=1e-6)  # half the phrase before bar 4 is intro
    assert np.isinf(cost[:PHRASE_BARS]).all() and np.isinf(cost[:, -PHRASE_BARS:]).all()


def test_a_bar_unlike_next_to_the_cut_costs_in_full_and_far_from_it_as_a_share_of_its_phrase():
    count, a, b = 20, 8, 12
    near, far = np.zeros((count, count)), np.zeros((count, count))
    near[a - 1, b - 1] = near[b - 1, a - 1] = 1.0
    far[a - 4, b - 4] = far[b - 4, a - 4] = 1.0
    assert jump_cost(near)[a, b] == 1.0 and jump_cost(far)[a, b] == 1 / PHRASE_BARS


def test_the_music_jumps_only_within_a_section_after_the_intro_and_from_and_to_before_the_seam():
    song_map = mapped(told(THREE_SECTIONS))
    starts = SongForm(told(THREE_SECTIONS)).section_starts()
    assert starts == [14, 26]
    section = section_of(len(THREE_SECTIONS), starts)
    for jumps in (song_map.focus_jumps, song_map.rest_jumps):
        found = list(zip(*np.nonzero(jumps), strict=True))
        assert {int(section[a]) for a, _ in found} == {1, 2}  # never in the intro
        for a, b in found:
            assert section[a] == section[b] and abs(a - b) >= LEAST_JUMP
            assert THREE_SECTIONS[a] == THREE_SECTIONS[b] and max(a, b) < song_map.seam[0]


def test_at_rest_jumps_are_judged_by_the_bed_alone():
    """Over a bed of bass and piano playing a riff of two bars, other instruments that come and go
    play a riff of four, far louder: in focus the music jumps by four bars only, at rest, where
    only the bed plays, by two as well."""
    four = "IJ" + "ABCD" * 6 + "EF"
    song = told(ONE_RIFF, chords=four)
    louder = 10 ** (OTHER_OVER_DB / 10)
    song = replace(
        song,
        timbre={**song.timbre, "piano": song.timbre[BED], "other": spectrum(four)},
        level={**song.level, "piano": song.level[BED],
               "other": [level + OTHER_OVER_DB for level in song.level[BED]]},
        power={**song.power, "piano": song.power[BED],
               "other": [power * louder for power in song.power[BED]]},
        unheard={BED: [], "piano": [], "other": [[0.0, song.beats[-1] / 3]]},
        register={BED: 100.0, "piano": 800.0, "other": 1500.0},
    )  # fmt: skip
    song_map = mapped(song)
    assert song_map.rest_jumps[6, 8] and not song_map.focus_jumps[6, 8]
    assert song_map.rest_jumps[6, 10] and song_map.focus_jumps[6, 10]


def test_the_bed_is_heard_at_rest_where_its_melody_is_near_its_usual_level():
    """Bar 3 is too quiet; bar 5 is silent in one beat only, a riff with a rest in it; the bars
    of the last beats are not whole."""
    song = told("ABCDEFGH")
    melody = np.zeros(len(song.beats) - 1)
    melody[3 * BAR_BEATS : 4 * BAR_BEATS] = -SILENT_DB - 1
    melody[5 * BAR_BEATS] = -60.0
    heard = heard_at_rest(SongForm(song), song, melody[: -BAR_BEATS + 1])
    assert heard.tolist() == [True, True, True, False, True, True, True, False]


def test_the_bed_is_not_heard_at_rest_in_a_bar_it_falls_silent_in_for_longer_than_a_break():
    song = told("ABCDEFGH")
    longer = replace(song, unheard={BED: [[2 * BAR_S + 0.5, 2 * BAR_S + 0.6 + BREAK_S]]})
    shorter = replace(song, unheard={BED: [[2 * BAR_S + 0.5, 2 * BAR_S + 0.4 + BREAK_S]]})
    melody = np.zeros(len(song.beats) - 1)
    assert heard_at_rest(SongForm(longer), longer, melody).tolist() == [
        True, True, False, False, True, True, True, True,
    ]  # fmt: skip
    assert heard_at_rest(SongForm(shorter), shorter, melody).all()


def test_the_bed_is_heard_at_rest_where_it_stops_but_not_where_it_plays_faint():
    """Bar 2 hits on its first beat and is silent in the rest, a stop-time; bar 4 hits as well but
    plays on faint in its rest; bar 6 is silent in its last beat for less than MOSTLY of it. As
    faint as STOPPED_DB under the usual, what is left between the hits is a trace, not heard."""
    song = told("ABCDEFGH")
    melody = np.zeros(len(song.beats) - 1)
    for bar in (2, 4, 6):
        melody[bar * BAR_BEATS + 1 : (bar + 1) * BAR_BEATS] = 1.0 - STOPPED_DB
    silent = replace(song, unheard={BED: [
        [2 * BAR_S + BEAT_S, 3 * BAR_S],
        [6 * BAR_S + BEAT_S, 7 * BAR_S - BEAT_S * (1 - MOSTLY) - 0.01],
    ]})  # fmt: skip
    assert heard_at_rest(SongForm(silent), silent, melody).tolist() == [
        True, True, True, True, False, True, False, True,
    ]  # fmt: skip
    assert not heard_at_rest(SongForm(song), song, melody)[2]  # faint, not silent
    assert heard_at_rest(SongForm(song), song, melody - (melody < 0)).all()  # a trace


def test_the_song_goes_back_at_its_latest_bar_by_a_quarter_of_it_at_least():
    song_map = mapped(told(ONE_RIFF))
    end, back = song_map.seam
    assert ONE_RIFF[end] == ONE_RIFF[back] and end - back >= LEAST_LOOP
    assert end == len(ONE_RIFF) - PHRASE_BARS - 1  # the latest bar with a phrase after it
    assert song_map.sings_through  # it has no vocals to break
    assert song_map.beat_after(int(song_map.bars[end]) - 1) == song_map.bars[back]


def seam_among(cuts, song=None):
    """The seam of a song of 48 bars, its phrases beginning on every fourth, that may go back at
    ``cuts`` alone."""
    song = song or told("AB" * 24)
    seams = np.zeros((48, 48), dtype=bool)
    seams[tuple(zip(*cuts, strict=True))] = True
    starts = list(range(0, 48, 2 * PHRASE_BARS))
    return seam_of(SongForm(song), song, seams, starts, 0)[0]


def test_the_song_goes_back_from_the_start_of_a_phrase_to_the_start_of_another_where_it_can():
    """Within the phrase before its latest seam: one a phrase or more before it, or from or to the
    middle of a phrase, is not taken instead of it."""
    assert seam_among([(39, 10), (36, 12), (36, 8)]) == (36, 8)  # the longest of them
    assert seam_among([(40, 10), (36, 12)]) == (40, 10)
    assert seam_among([(39, 10), (36, 11), (37, 12)]) == (39, 10)


def test_the_vocals_sing_through_the_seam_taken_not_the_latest_one():
    """Every bar sung differently but those around bar 39, sung as around bar 11: they would sing
    on across that seam, and come back after the one taken, at the starts of phrases."""
    words = [chr(ord("A") + bar % 26) for bar in range(48)]
    words[37:42] = words[9:14]
    song = replace(told("AB" * 24, sung="".join(words)), pauses=[[24.1, 24.3], [70.0, 71.0]])
    seams, starts = np.zeros((48, 48), dtype=bool), list(range(0, 48, 2 * PHRASE_BARS))
    seams[39, 11] = True
    assert seam_of(SongForm(song), song, seams, starts, 0) == ((39, 11), True)
    seams[36, 12] = True
    assert seam_of(SongForm(song), song, seams, starts, 0) == ((36, 12), False)


def test_the_song_goes_back_only_where_its_vocals_come_back_nearly_as_soon_as_in_it():
    """Every bar sung differently; the line before bar 36, at 72 s, ends at 70 s and the next one
    begins a second later; after bar 12, at 24 s, one begins at 24.3 s, 1.3 s late, or at 24.6 s."""
    sung = "".join(chr(ord("A") + bar % 26) for bar in range(48))
    for begins, seam in ((24.3, (36, 12)), (24.6, (47, 0))):
        song = replace(told("AB" * 24, sung=sung), pauses=[[24.1, begins], [70.0, 71.0]])
        assert seam_among([(36, 12)], song) == seam


def test_the_song_goes_back_where_it_is_a_little_less_alike_than_it_may_jump_in_focus(monkeypatch):
    seam = mapped(told(ONE_RIFF)).seam
    monkeypatch.setattr(
        "adamus.song_map.jump_cost", lambda unlike: np.maximum(jump_cost(unlike), 0.77)
    )
    assert ALIKE < 0.77 < SEAM_ALIKE
    less_alike = mapped(told(ONE_RIFF))
    assert less_alike.seam == seam
    assert not (less_alike.focus_jumps | less_alike.rest_jumps).any()


def test_the_seam_and_the_stops_are_set_as_heard():
    """Picked blind, or between what was heard as good and as broken (2026-12-24)."""
    assert (SEAM_ALIKE, VOCAL_HOLE_S, STOPPED_DB) == (0.78, 1.4, 32.0)


def test_the_seam_lies_before_the_band_fades_out():
    levels = [0.0] * (len(ONE_RIFF) - 8) + [-30.0] * 8
    end, _ = mapped(told(ONE_RIFF, levels=levels)).seam
    assert end <= len(ONE_RIFF) - 8


def test_where_the_vocals_repeat_across_the_seam_they_sing_through_it():
    song_map = mapped(told(ONE_RIFF, sung=ONE_RIFF))
    assert song_map.sings_through and song_map.seam == mapped(told(ONE_RIFF)).seam


def test_where_the_vocals_neither_repeat_nor_come_back_in_time_there_is_no_seam_but_the_end():
    """Every bar sung differently, without a pause: the song goes back from its last bar to the
    end of its intro."""
    sung = "".join(chr(ord("a") + bar % 26).upper() for bar in range(len(ONE_RIFF)))
    song_map = mapped(told(ONE_RIFF, sung=sung))
    assert song_map.seam == (len(ONE_RIFF) - 1, 0) and not song_map.sings_through


def test_vocals_too_sparse_to_tell_their_bars_apart_do_not_sing_through_the_seam():
    """Sung in one bar only, the vocals of no two bars differ for most of them: they are not taken
    as repeating across the seam, and with no line told there is no seam but the end."""
    song_map = mapped(told(ONE_RIFF, sung="A" + " " * (len(ONE_RIFF) - 1)))
    assert not song_map.sings_through and song_map.seam == (len(ONE_RIFF) - 1, 0)


def test_the_vocals_sing_on_across_the_seam_only_where_they_sing_through_it():
    song_map = mapped(told(ONE_RIFF, sung=ONE_RIFF))
    (end, back), bars = song_map.seam_beats(), song_map.bars
    assert song_map.sings_across(end - 1, back)
    assert not song_map.sings_across(int(bars[12]) - 1, int(bars[8]))  # a jump
    assert not replace(song_map, sings_through=False).sings_across(end - 1, back)


def test_the_song_comes_to_the_next_downbeat_along_its_way_across_the_seam_too():
    song_map = mapped(told(ONE_RIFF))
    end, back = song_map.seam
    assert song_map.bar_at(int(song_map.bars[7])) == 7 and song_map.bar_at(1) is None
    assert song_map.next_bar(int(song_map.bars[7])) == 8
    assert song_map.next_bar(int(song_map.bars[end - 1]) + 1) == back
    assert song_map.after[end - 1] == back and song_map.after[back] == back + 1


def test_rest_may_leave_a_bar_by_its_jumps_and_by_skipping_its_hole():
    heard = [bar not in (10, 11) for bar in range(len(ONE_RIFF))]
    song_map = mapped(told(ONE_RIFF), bed_heard=heard)
    (cut,) = np.flatnonzero(song_map.skips != NO_BAR)
    none = np.zeros_like(song_map.rest_jumps)
    assert np.flatnonzero(song_map.ways_out(cut, none)).tolist() == [song_map.skips[cut]]
    skipped = np.arange(len(ONE_RIFF)) == song_map.skips[cut]
    ways = song_map.ways_out(cut, song_map.rest_jumps)
    assert (ways == song_map.rest_jumps[cut] | skipped).all()


def test_the_singer_comes_back_across_a_cut_as_late_as_the_lines_around_it_say():
    """Lines end at 9, 19 and 29 s and begin again a second later; from 15 s to 25 s the singer
    ends at 9 and comes in at 30, 6 s more than the 1 s they would have waited."""
    song = replace(told(ONE_RIFF, sung=ONE_RIFF), pauses=[[9.0, 10.0], [19.0, 20.0], [29.0, 30.0]])
    late = singer_back_late(song)
    assert late(15.0, 25.0) == pytest.approx((15 - 9) + (30 - 25) - 1)
    assert late(5.0, 25.0) == np.inf  # no line ends before the cut
    assert abs(late(9.5, 19.5)) <= VOCAL_HOLE_S


def test_a_line_ends_and_begins_only_where_the_singer_is_heard():
    song = replace(told(ONE_RIFF, sung=ONE_RIFF), pauses=[[9.0, 10.0], [19.0, 20.0]],
                   unheard={BED: [], VOICE: [[8.0, 9.5]]})  # fmt: skip
    assert singer_back_late(song)(15.0, 15.0) == np.inf  # the only line end heard is at 19


def test_rest_skips_a_hole_where_the_two_sides_are_placed_against_each_other():
    """The bed is not heard in bars 10 and 11: rest skips from where it goes into the hole to
    where it comes out, never where the two sides are not placed in the music."""
    heard = [bar not in (10, 11) for bar in range(len(ONE_RIFF))]
    skips = mapped(told(ONE_RIFF), bed_heard=heard).skips
    (cut,) = np.flatnonzero(skips != NO_BAR)
    assert cut in (9, 10) and skips[cut] in (12, 13)
    timing = not_placed(len(ONE_RIFF))
    not_placed_skips = mapped(told(ONE_RIFF), bed_heard=heard, timing=timing).skips
    assert (not_placed_skips == NO_BAR).all()


def test_no_hole_is_skipped_past_the_seam():
    heard = [bar < len(ONE_RIFF) - 4 for bar in range(len(ONE_RIFF))]
    assert (mapped(told(ONE_RIFF), bed_heard=heard).skips == NO_BAR).all()


def test_a_bar_is_safe_where_rest_can_go_on_from_it_for_ever():
    """Six bars, the last two played round and round, the bed silent in bars 2 and 3: bars 0 and
    1 lead into the hole, unless a jump leaves bar 2 for bar 4."""
    heard = np.array([True, True, False, False, True, True])
    after = np.array([1, 2, 3, 4, 5, 4])
    none = np.zeros((6, 6), dtype=bool)
    assert safe_bars(heard, after, none).tolist() == [False, False, False, False, True, True]
    leaving = none.copy()
    leaving[2, 4] = True
    assert safe_bars(heard, after, leaving).tolist() == [True, True, False, False, True, True]


def test_the_runway_of_a_bar_counts_the_bars_the_bed_is_heard_in_from_it_on():
    heard = np.array([True, True, False, True, True])
    after = np.array([1, 2, 3, 4, 3])
    assert runways(heard, after).tolist() == [2, 1, 0, RUNWAY_MOST, RUNWAY_MOST]


def test_the_music_begins_at_the_first_section_whose_bed_is_heard():
    heard = [bar >= 3 for bar in range(len(THREE_SECTIONS))]
    assert mapped(told(THREE_SECTIONS)).start == 0
    assert mapped(told(THREE_SECTIONS), bed_heard=heard).start == 14
