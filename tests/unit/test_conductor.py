"""conductor: how the music goes on through its song beat by beat, in focus as the song goes, at
rest slowed down: holding its riffs, skipping its holes, leaving a bar it cannot go on from, and
carrying the band through a break just after a switch.

The songs of these tests are told bar by bar (bar_songs): each letter a bar, bars of one letter
alike, bars of two letters as unlike as any two."""

from dataclasses import replace

import numpy as np

from adamus import constants as c
from adamus.realtime.conductor import Conductor, Place
from adamus.riff_holds import RiffHolds
from adamus.session_format import MUSIC_STARTS
from adamus.song_form import BAR_BEATS, NO_BAR, PHRASE_BARS
from adamus.song_map import SongMap, safe_bars
from tests.support.bar_songs import (
    BEAT_S,
    ONE_RIFF,
    THREE_SECTIONS,
    mapped,
    not_placed,
    played_straight,
    told,
)  # fmt: skip

LAST_BEAT = BAR_BEATS - 1
HOLE = (10, 11)  # bars the bed is not heard in at rest
BAR_S = BAR_BEATS * BEAT_S
SEAM = (20, 8)  # of the songs mapped by hand: bar 19 goes back to bar 8
BLOCK = (8, 12)  # their block, held three times; its run lies from bar 4 to bar 16


def song(holes=(), placed=True) -> SongMap:
    """The map of ONE_RIFF, its bed not heard at rest in the bars ``holes``, its bars placed in
    the music against each other unless not ``placed``."""
    heard = [bar not in holes for bar in range(len(ONE_RIFF))]
    timing = None if placed else not_placed(len(ONE_RIFF))
    return mapped(told(ONE_RIFF), bed_heard=heard, timing=timing)


def by_hand(heard=None, rest_jumps=(), runway=None) -> SongMap:
    """ONE_RIFF mapped by hand: it goes back at SEAM, holds BLOCK, its bed is heard at rest in
    the bars ``heard`` (all if not told); rest may jump by ``rest_jumps`` (a, b), the bed heard as
    ``runway`` says from each bar on."""
    straight = played_straight(told(ONE_RIFF))
    count = len(straight.bars)
    after = np.where(np.arange(count) + 1 == SEAM[0], SEAM[1], straight.after)
    blocks, plays, beyond = np.zeros(count, int), np.zeros(count, int), np.full(count, NO_BAR)
    start, end = BLOCK
    blocks[start], plays[start], beyond[start] = end - start, 3, end
    run = np.searchsorted([4, 16], np.arange(count), side="right")
    holds = RiffHolds(
        blocks, plays, beyond, run, np.array([4, 16, count]),
        np.array([4, 12, count - 16]) * BAR_S, np.full(count, BAR_S),
    )  # fmt: skip
    every = np.ones(count, dtype=bool)
    heard = every if heard is None else np.array(heard)
    jumps = np.zeros((count, count), dtype=bool)
    for a, b in rest_jumps:
        jumps[a, b] = True
    safe = safe_bars(heard, after, jumps)
    return replace(
        straight, seam=SEAM, after=after, holds=holds, bed_heard=heard, safe=safe,
        rest_jumps=jumps, runway=straight.runway if runway is None else np.array(runway),
    )  # fmt: skip


def walk(song_map: SongMap, bar: int, beat: int, state: str, bars: int) -> list[int]:
    """The bars the music plays one after another, ``bars`` of them, switched to ``state`` in
    focus at beat ``beat`` of ``bar``."""
    conductor = Conductor(song_map)
    place = conductor.switched(Place(int(song_map.bars[bar]) + beat, c.FOCUS), state)
    found: list[int] = []
    while len(found) < bars:
        place = conductor.after(place)
        if (downbeat := song_map.bar_at(place.beat)) is not None:
            found.append(downbeat)
    return found


def test_the_music_begins_on_the_first_bar_of_the_first_section_whose_bed_is_heard():
    heard = [bar >= 3 for bar in range(len(THREE_SECTIONS))]
    song_map = mapped(told(THREE_SECTIONS), bed_heard=heard)
    assert Conductor(song_map).start() == Place(int(song_map.bars[14]), MUSIC_STARTS)


def test_in_focus_the_song_plays_on_and_goes_back_at_its_seam_only():
    assert walk(song(), 20, 0, c.FOCUS, 8) == [21, 22, 7, 8, 9, 10, 11, 12]


def test_in_focus_the_song_plays_on_through_a_hole_rest_would_skip():
    assert walk(song(HOLE), 7, 0, c.FOCUS, 5) == [8, 9, 10, 11, 12]


def test_a_switch_never_jumps_and_focus_goes_on_from_wherever_rest_is():
    conductor = Conductor(song())
    at_rest = conductor.switched(Place(70, c.FOCUS), c.REST)
    assert at_rest.beat == 70 and at_rest.fading and at_rest.holding is not None
    assert conductor.switched(at_rest, c.FOCUS) == Place(70, c.FOCUS)


def test_at_rest_a_riff_played_whole_is_held_and_then_the_song_plays_on():
    """Rest begins at bar 16 as the band fades out over it; from bar 17, played whole, it holds
    the riff of four bars four times (as long as the song plays its run), then plays on."""
    heard = walk(song(), 15, LAST_BEAT, c.REST, 21)
    assert heard == [16, *[17, 18, 19, 20] * 4, 21, 22, 7, 8]


def test_rest_skips_a_hole_forward():
    assert walk(song(HOLE), 7, 0, c.REST, 3) == [8, 12, 13]


def test_while_the_band_fades_out_at_rest_no_hole_is_skipped():
    """Rest begins on the last beat of bar 8: bar 9, which the skip leaves from, is played."""
    assert walk(song(HOLE), 8, LAST_BEAT, c.REST, 2) == [9, 12]


def test_while_the_band_fades_out_a_jump_out_of_a_hole_is_judged_as_in_focus():
    """Where rest may not jump at all, the band fading out over bar 10 still leaves it for bar 12
    as focus may; a beat later rest goes into the hole."""
    song_map = song(HOLE, placed=False)
    nowhere = replace(song_map, rest_jumps=np.zeros_like(song_map.rest_jumps))
    assert walk(nowhere, 9, LAST_BEAT, c.REST, 1) == [12]
    assert walk(nowhere, 9, 0, c.REST, 1) == [10]


def test_rest_leaves_a_bar_it_cannot_go_on_from_forward_first_the_nearest():
    """Bar 10 leads into the hole and nothing skips it: rest leaves it for bar 12."""
    assert walk(song(HOLE, placed=False), 7, 0, c.REST, 4) == [8, 9, 12, 13]


def test_rest_leaves_a_bar_back_by_a_whole_phrase_where_it_cannot_go_forward():
    """The bed is silent from bar 20 to the seam: rest leaves bar 20 for bar 16."""
    assert walk(song((20, 21, 22)), 16, 0, c.REST, 8) == [17, 18, 19, 16, 17, 18, 19, 16]


def test_rest_begun_just_before_a_break_it_cannot_leave_carries_the_band_through_it():
    """The bed is silent in bars 2 and 3, nothing skips them or leads out: begun in the bar before
    or the one before that, rest carries the band on to bar 4, where the bed is heard again."""
    song_map = song((2, 3), placed=False)
    for bar, beat in ((1, LAST_BEAT), (0, 0)):
        conductor = Conductor(song_map)
        place = conductor.switched(Place(int(song_map.bars[bar]) + beat, c.FOCUS), c.REST)
        assert place.carrying_to == 4
    assert walk(song_map, 1, LAST_BEAT, c.REST, 3) == [2, 3, 4]


def test_rest_carries_nothing_where_it_can_skip_or_leave_the_break():
    song_map = song(HOLE)
    place = Conductor(song_map).switched(Place(int(song_map.bars[9]), c.FOCUS), c.REST)
    assert place.carrying_to is None


def test_the_carry_ends_where_the_bed_is_heard_again():
    song_map = song((2, 3), placed=False)
    conductor = Conductor(song_map)
    place = conductor.switched(Place(int(song_map.bars[1]) + LAST_BEAT, c.FOCUS), c.REST)
    while song_map.bar_at(place.beat) != 4:
        place = conductor.after(place)
    assert place.carrying_to is None


def test_after_the_seam_rest_holds_a_riff_it_plays_whole_again():
    """Rest begins at bar 18, past the run of the block, and goes back at the seam to bar 8 in
    it: what it played before is behind, and from bar 8 it plays the block whole. Focus played
    four bars of the run before it (8 s): room for one more pass."""
    start, end = BLOCK
    block = list(range(start, end))
    assert walk(by_hand(), 17, LAST_BEAT, c.REST, 14) == [18, 19, *block * 2, 12, 13, 14, 15]


def test_rest_begun_just_before_the_seam_carries_the_band_through_a_break_after_it():
    """The bed is silent at rest in bars 8 and 9, where the seam goes back to from bar 19."""
    heard = [bar not in (8, 9) for bar in range(len(ONE_RIFF))]
    song_map = by_hand(heard)
    place = Conductor(song_map).switched(Place(int(song_map.bars[19]) + LAST_BEAT, c.FOCUS), c.REST)
    assert place.carrying_to == 10
    assert walk(song_map, 19, LAST_BEAT, c.REST, 3) == [8, 9, 10]


def test_a_carry_across_the_seam_ends_only_where_the_bed_is_heard_again():
    """The bed is silent at rest in bar 19: begun in bar 18, rest carries the band through it
    and across the seam on to bar 8."""
    song_map = by_hand([bar != 19 for bar in range(len(ONE_RIFF))])
    conductor = Conductor(song_map)
    place = conductor.switched(Place(int(song_map.bars[17]) + LAST_BEAT, c.FOCUS), c.REST)
    carried = {}
    for _ in range(3 * BAR_BEATS):
        place = conductor.after(place)
        if (bar := song_map.bar_at(place.beat)) is not None:
            carried[bar] = place.carrying_to
    assert carried == {18: 8, 19: 8, 8: None}


def test_rest_leaves_for_a_bar_a_phrase_of_the_bed_is_heard_from_before_a_nearer_one():
    """The bed is not heard at rest from bar 10 to 12; rest may leave bar 10 for bar 13 or 16,
    and leaves for 16, the nearer where the bed is heard as briefly from both."""
    heard = [bar not in (10, 11, 12) for bar in range(len(ONE_RIFF))]
    short = [PHRASE_BARS - 1] * len(ONE_RIFF)
    long = [PHRASE_BARS if bar == 16 else PHRASE_BARS - 1 for bar in range(len(ONE_RIFF))]
    ways = [(10, 13), (10, 16)]
    assert walk(by_hand(heard, ways, long), 8, 0, c.REST, 2) == [9, 16]
    assert walk(by_hand(heard, ways, short), 8, 0, c.REST, 2) == [9, 13]
