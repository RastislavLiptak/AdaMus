"""song_form: the bars of a song, how alike any two sound, of the band, of the bed at its gains
and of the vocals, whether they play the same chords, and where its sections begin.

The songs of these tests are told bar by bar (bar_songs): each letter a bar, bars of one letter
alike and of the same chord, bars of two letters as unlike as any two."""

from dataclasses import replace

import numpy as np
import pytest

from adamus.song_analysis import SLICES
from adamus.song_form import (
    BAR_BEATS,
    GRID_CHANGE,
    MASK_DB,
    SAME_CHORD,
    SongForm,
    novelty_peaks,
    regular_places,
    section_of,
)
from adamus.stems import VOICE
from tests.support.bar_songs import BED, LOUD_DB, QUIET_DB, TWO_RIFFS, spectrum, told

BEATS = 32
WORD = "ABCDABCDEFGH"
SAME = pytest.approx(0.0, abs=1e-6)  # the chroma, made one in length, is so a hair short of it


def test_the_bars_follow_the_downbeats_found():
    places = regular_places(BEATS, list(range(0, BEATS, BAR_BEATS)), BAR_BEATS)
    assert places.tolist() == [beat % BAR_BEATS for beat in range(BEATS)]


def test_a_downbeat_found_a_beat_off_now_and_then_does_not_break_a_bar():
    downbeats = [0, 4, 8, 13, 16, 20, 24, 28]
    places = regular_places(BEATS, downbeats, BAR_BEATS)
    assert places.tolist() == [beat % BAR_BEATS for beat in range(BEATS)]


def test_the_bars_move_where_more_than_grid_change_downbeats_agree_on_it_and_not_for_fewer():
    """Six downbeats on the bars, then four a beat later: moving the grid gains more than it
    costs; two a beat later do not."""
    count, early = 48, list(range(0, 24, BAR_BEATS))
    later = [*early, *range(25, 41, BAR_BEATS)]
    assert len(later) - len(early) > GRID_CHANGE
    places = regular_places(count, later, BAR_BEATS)
    assert places[:21].tolist() == [beat % BAR_BEATS for beat in range(21)]
    assert places[25:].tolist() == [(beat - 1) % BAR_BEATS for beat in range(25, count)]
    fewer = [*early, 25, 29]
    assert len(fewer) - len(early) < GRID_CHANGE
    kept = regular_places(count, fewer, BAR_BEATS)
    assert kept.tolist() == [beat % BAR_BEATS for beat in range(count)]


def test_the_places_are_told_in_whatever_length_of_a_bar_or_a_phrase():
    assert regular_places(8, [2, 5], 3).tolist() == [1, 2, 0, 1, 2, 0, 1, 2]


def test_the_beats_before_the_first_downbeat_are_no_bar():
    song = told(WORD)
    late = SongForm(replace(song, downbeats=[beat + 2 for beat in song.downbeats[:-1]]))
    assert late.bars.tolist() == list(range(2, len(WORD) * BAR_BEATS, BAR_BEATS))


def test_bars_of_one_letter_are_alike_and_of_two_as_unlike_as_any_two():
    unlike = SongForm(told(WORD)).distance()
    assert unlike[0, 4] == SAME and unlike[1, 5] == SAME
    assert unlike[0, 1] == pytest.approx(1.0) and unlike[0, 8] == pytest.approx(1.0)


def test_a_bar_not_whole_is_like_no_other():
    """The song's last downbeat two beats before its end."""
    song = told(WORD)
    short = replace(song, beats=song.beats[: -BAR_BEATS + 2])
    unlike = SongForm(short).distance()
    assert np.isnan(unlike[-1]).all() and not np.isnan(unlike[:-1, :-1]).any()


def test_where_two_bars_are_compared_slice_by_slice_a_note_late_tells_them_apart():
    """Bars 0 and 4 play their letter on the first slice of each beat; then bar 4 plays it a
    slice later: the same in each beat on average, unlike slice by slice."""
    song = told(WORD)

    def struck(late):
        timbre = np.array(song.timbre[BED])
        for bar, at in ((0, 0), (4, late)):
            bar_slices = timbre[:, bar * BAR_BEATS * SLICES : (bar + 1) * BAR_BEATS * SLICES]
            band = bar_slices.argmax(axis=0)[0]
            bar_slices[band] = QUIET_DB
            bar_slices[band, at::SLICES] = LOUD_DB
        return SongForm(replace(song, timbre={BED: timbre.tolist()})).distance()[0, 4]

    assert struck(0) == SAME and struck(1) > 0.1


def test_a_stem_far_under_the_loudest_counts_as_little_as_it_is_heard():
    """A second stem plays the word backwards: as loud as the bed, the two bars of a letter are
    no longer alike; MASK_DB[1] under it, it does not count at all."""
    song = told(WORD)

    def with_second(under_db):
        level = (np.array(song.level[BED]) - under_db).tolist()
        return replace(song, timbre={**song.timbre, "piano": spectrum(WORD[::-1])},
                       level={**song.level, "piano": level})  # fmt: skip

    assert SongForm(with_second(0.0)).distance()[0, 4] > 0.3
    assert SongForm(with_second(MASK_DB[1])).distance()[0, 4] == SAME
    halfway = SongForm(with_second(sum(MASK_DB) / 2)).distance()[0, 4]
    assert 0.0 < halfway < SongForm(with_second(0.0)).distance()[0, 4]


def test_the_bed_is_compared_alone_at_its_gains():
    """The piano plays the word backwards; at rest only the bass plays: its bars of a letter are
    alike."""
    song = told(WORD)
    both = replace(song, timbre={**song.timbre, "piano": spectrum(WORD[::-1])},
                   level={**song.level, "piano": song.level[BED]})  # fmt: skip
    form = SongForm(both)
    assert form.distance()[0, 4] > 0.3 and form.distance({BED: 0.0})[0, 4] == SAME


def test_the_vocals_are_compared_alone_and_silent_bars_of_them_are_alike():
    sung = "AB  AB  CDCD"
    unlike = SongForm(told(WORD, sung=sung)).vocals_distance()
    assert unlike is not None
    assert unlike[0, 4] == 0.0 and unlike[2, 3] == 0.0 and unlike[2, 6] == 0.0
    assert unlike[0, 2] > 0.5
    assert SongForm(told(WORD)).vocals_distance() is None


def test_vocals_alike_all_along_tell_no_bars_apart():
    assert SongForm(told(WORD, sung="A" * len(WORD))).vocals_distance() is None


def test_two_bars_play_the_same_chords_only_where_their_chroma_is_alike_enough():
    """A triad and one sharing two of its notes, as far apart as twice SAME_CHORD."""
    song = told(WORD)
    chroma = np.array(song.chroma)
    triad, other = np.zeros(12), np.zeros(12)
    triad[[0, 4, 7]], other[[0, 4, 9]] = 1.0, 1.0
    first, second = (
        slice(0, BAR_BEATS * SLICES),
        slice(4 * BAR_BEATS * SLICES, 5 * BAR_BEATS * SLICES),
    )
    chroma[:, first], chroma[:, second] = triad[:, None], other[:, None]
    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
    assert 1 - unit(triad) @ unit(other) == pytest.approx(2 * SAME_CHORD)
    same = SongForm(replace(song, chroma=chroma.tolist())).same_chords()
    assert not same[0, 4] and same[1, 5] and same[0, 0]


def test_a_section_begins_where_the_song_stops_repeating_one_riff_and_repeats_another():
    assert SongForm(told(TWO_RIFFS)).section_starts() == [10]


def test_novelty_peaks_lie_apart_the_higher_kept():
    changes = np.array([0, 0.1, 0.3, 0.2, 0.25, 0.1, 0, 0.05, 0.5, 0.1])
    assert novelty_peaks(changes) == [2, 8]  # 4 is too near 2, 7 too low


def test_each_bar_lies_in_the_section_it_comes_after_the_start_of():
    assert section_of(6, [2, 4]).tolist() == [0, 0, 1, 1, 2, 2]


def test_the_band_level_adds_the_band_up_without_the_vocals():
    """The piano as loud as the bass, bar by bar as loud as ``levels``, the vocals far louder:
    the band is twice as loud as the bass, 3 dB over it."""
    levels = [float(-bar) for bar in range(len(WORD))]
    song = told(WORD, levels=levels, sung=WORD)
    sung = (np.array(song.level[VOICE]) + LOUD_DB - QUIET_DB).tolist()
    song = replace(song, timbre={**song.timbre, "piano": song.timbre[BED]},
                   level={**song.level, "piano": song.level[BED], VOICE: sung})  # fmt: skip
    form = SongForm(song)
    assert form.band == [BED, "piano"]
    expected = np.repeat(levels, BAR_BEATS) + 10 * np.log10(2)
    assert form.band_level == pytest.approx(expected, abs=1e-6)
