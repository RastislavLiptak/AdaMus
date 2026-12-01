"""stems: what each stem is to the music by its name, and how it is shown."""

from adamus import constants as c
from adamus.stems import BED_HEARD, BED_LEAST, bed_of, gain_of, shown, title_of

# as a data.json of MoisesDB may list them
MOISESDB = ["vocals", "bass", "other", "guitar", "drums", "piano", "wind", "other_keys",
            "bowed_strings", "percussion", "other_plucked"]  # fmt: skip


def test_the_stems_are_shown_coming_and_going_first_then_carrying_then_vocals_unknown_other():
    assert shown([*MOISESDB, "theremin"]) == [
        "drums", "percussion", "bass", "guitar", "piano", "other_keys", "other_plucked",
        "bowed_strings", "wind", "vocals", "theremin", "other",
    ]  # fmt: skip
    assert shown(["vocals", "other", "bass", "drums"]) == ["drums", "bass", "vocals", "other"]


def test_a_stem_is_called_by_its_name_in_words():
    assert [title_of(name) for name in ("other_keys", "bowed_strings", "drums")] == [
        "Other Keys", "Bowed Strings", "Drums"]  # fmt: skip


def test_at_rest_only_the_bed_plays_as_loud_as_said_in_focus_every_stem():
    rest = {"bass": 0.8, "piano": 0.8}
    assert [gain_of(name, c.REST, rest) for name in ("piano", "bass", "guitar", "drums")] == [
        0.8, 0.8, 0.0, 0.0]  # fmt: skip
    assert all(gain_of(name, c.FOCUS, rest) == 1.0 for name in [*MOISESDB, "theremin"])


def test_the_bed_is_every_stem_heard_nearly_all_along_however_many():
    heard = dict.fromkeys(MOISESDB, BED_HEARD) | {"wind": 0.3, "piano": 0.5}
    register = {name: 1000.0 + 100 * place for place, name in enumerate(MOISESDB)}
    # the wind and the piano come and go, the drums, percussion and vocals never: the rest, lowest
    # first
    assert bed_of(heard, register) == ["bass", "other", "guitar", "other_keys", "bowed_strings",
                                       "other_plucked"]  # fmt: skip
    assert bed_of({"guitar": 1.0, "vocals": 1.0}, {"guitar": 900.0, "vocals": 500.0}) == ["guitar"]


def test_with_fewer_than_two_steady_stems_those_heard_most_join_them():
    """A melody over the foundation: the bass alone was too empty to be music."""
    register = {"bass": 200.0, "piano": 1500.0, "wind": 2500.0, "guitar": 1800.0}
    assert bed_of({"bass": 0.9, "piano": 0.6, "wind": 0.7, "guitar": 0.2}, register) == [
        "bass", "wind"]  # fmt: skip
    assert bed_of({"bass": 0.5, "piano": 0.6, "wind": 0.7, "guitar": 0.2}, register) == [
        "wind", "piano"]  # fmt: skip


def test_steady_is_heard_in_four_fifths_of_a_song_and_a_bed_has_two_stems_at_least():
    assert (BED_HEARD, BED_LEAST) == (0.8, 2)


def test_the_drums_percussion_or_vocals_only_in_a_song_of_nothing_else():
    beats = {"drums": 1.0, "percussion": 1.0, "vocals": 1.0}
    register = {"drums": 3000.0, "percussion": 4000.0, "vocals": 2000.0}
    assert bed_of(beats | {"wind": 0.1}, register | {"wind": 2500.0}) == ["wind"]
    assert bed_of(beats, register) == ["vocals"]  # the lowest
    assert bed_of({}, {}) == []
