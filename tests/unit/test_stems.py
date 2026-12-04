"""stems: what each stem is to the music by its name, and how it is shown."""

from adamus import constants as c
from adamus.stems import (
    BED_HEARD,
    BED_LEAST,
    NEVER_BED,
    SHOWN_FIRST,
    SHOWN_LAST,
    bed_of,
    gain_of,
    ranked,
    shown,
    title_of,
)
from tests.support.synthetic_songs import SEPARATED


def test_every_stem_named_here_is_one_the_separation_gives_and_each_is_shown():
    assert set(NEVER_BED) <= set(SEPARATED)
    assert sorted((*SHOWN_FIRST, *SHOWN_LAST)) == sorted(SEPARATED)


def test_the_stems_are_shown_drums_first_then_carrying_then_vocals_unknown_other():
    """A stem of another name, as a song a session keeps may have, before the other
    instruments."""
    assert shown([*SEPARATED, "backing_vocals"]) == [
        "drums", "bass", "guitar", "piano", "vocals", "backing_vocals", "other"]  # fmt: skip
    assert shown(["vocals", "other", "bass", "drums"]) == ["drums", "bass", "vocals", "other"]


def test_a_stem_is_called_by_its_name_in_words():
    assert [title_of(name) for name in ("backing_vocals", "drums")] == ["Backing Vocals", "Drums"]


def test_at_rest_only_the_bed_plays_as_loud_as_said_in_focus_every_stem():
    rest = {"bass": 0.8, "piano": 0.8}
    assert [gain_of(name, c.REST, rest) for name in ("piano", "bass", "guitar", "drums")] == [
        0.8, 0.8, 0.0, 0.0]  # fmt: skip
    assert all(gain_of(name, c.FOCUS, rest) == 1.0 for name in SEPARATED)


def test_the_bed_is_every_stem_heard_nearly_all_along_whichever_are():
    heard = dict.fromkeys(SEPARATED, BED_HEARD) | {"piano": 0.5}
    register = {name: 2000.0 - 100 * place for place, name in enumerate(SEPARATED)}
    # the piano comes and goes, the drums and vocals never: the rest, lowest first
    assert bed_of(heard, register) == ["guitar", "other", "bass"]
    assert bed_of({"guitar": 1.0, "vocals": 1.0}, {"guitar": 900.0, "vocals": 500.0}) == ["guitar"]


def test_the_stems_join_the_rest_steady_lowest_first_then_heard_most_the_drums_and_vocals_last():
    heard = {"vocals": 1.0, "piano": 0.5, "drums": 0.9, "other": 0.7, "bass": 0.9, "guitar": 0.85}
    register = {"vocals": 500.0, "piano": 800.0, "drums": 100.0, "other": 1500.0, "bass": 150.0,
                "guitar": 1200.0}  # fmt: skip
    assert ranked(heard, register) == ["bass", "guitar", "other", "piano", "drums", "vocals"]


def test_with_fewer_than_two_steady_stems_those_heard_most_join_them():
    """A melody over the foundation: the bass alone was too empty to be music."""
    register = {"bass": 200.0, "piano": 1500.0, "other": 2500.0, "guitar": 1800.0}
    assert bed_of({"bass": 0.9, "piano": 0.6, "other": 0.7, "guitar": 0.2}, register) == [
        "bass", "other"]  # fmt: skip
    assert bed_of({"bass": 0.5, "piano": 0.6, "other": 0.7, "guitar": 0.2}, register) == [
        "other", "piano"]  # fmt: skip


def test_steady_is_heard_in_four_fifths_of_a_song_and_a_bed_has_two_stems_at_least():
    assert (BED_HEARD, BED_LEAST) == (0.8, 2)


def test_the_drums_or_vocals_only_in_a_song_of_nothing_else():
    beats = {"drums": 1.0, "vocals": 1.0}
    register = {"drums": 3000.0, "vocals": 2000.0}
    assert bed_of(beats | {"other": 0.1}, register | {"other": 2500.0}) == ["other"]
    assert bed_of(beats, register) == ["vocals"]  # the lowest
    assert bed_of({}, {}) == []
