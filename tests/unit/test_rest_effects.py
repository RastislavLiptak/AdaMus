"""rest_effects: the music at rest through its presence cut and its occlusion, raised by the
makeup gains that keep its bed as loud as without them and its bass no louder than the song's,
and in focus as it is; partly at rest as loud; and how loud the melody of its bed is heard at
rest beat by beat."""

import numpy as np
import pytest

from adamus import constants as c
from adamus.realtime.filters import FilterChain
from adamus.realtime.occlusion import transmission
from adamus.realtime.presence import presence_cut
from adamus.realtime.rest_effects import (
    BASS_HZ,
    RestEffects,
    bass_band,
    bass_shelf,
    direct_in,
    makeup_gains,
    melody_at_rest,
)
from adamus.song_analysis import decibels
from adamus.song_library import CHANNELS, FULL_SCALE
from tests.support.filter_sounds import (
    RATE,
    SECONDS,
    as_stem,
    level_db,
    loudness_db,
    noise,
    tone,
)


def heard(sound: np.ndarray, direct: float, makeup: float = 1.0) -> np.ndarray:
    return RestEffects(RATE, makeup, makeup).apply(sound, np.full(len(sound), direct))


def at_rest(sound: np.ndarray, makeup: float, bass: float) -> np.ndarray:
    return RestEffects(RATE, makeup, bass).apply(sound, np.zeros(len(sound)))


def through_the_effects(sound: np.ndarray) -> np.ndarray:
    return FilterChain([presence_cut(RATE), transmission(RATE)])(sound)


def gains(stems: dict[str, np.ndarray], rest: dict[str, float]) -> tuple[float, float]:
    return makeup_gains(stems, rest, RATE)


def test_in_focus_the_music_is_as_it_was_whatever_its_gains_at_rest():
    sound = noise()
    effects = RestEffects(RATE, 2.0, 1.0)
    assert direct_in(c.FOCUS) == 1.0
    assert np.abs(effects.apply(sound, np.ones(len(sound))) - sound).max() < 1e-12


def test_at_rest_the_music_goes_through_its_presence_cut_and_its_occlusion_and_its_gains():
    sound = noise()
    raised = 2.0 * FilterChain([bass_shelf(RATE, 0.5)])(through_the_effects(sound))
    assert direct_in(c.REST) == 0.0
    assert np.abs(at_rest(sound, 2.0, 1.0) - raised).max() < 1e-12


def test_at_rest_the_bass_is_raised_by_its_own_gain_and_the_rest_of_the_music_by_the_makeup():
    def raised_db(hz: float, makeup: float, bass: float) -> float:
        return level_db(at_rest(tone(hz), makeup, bass)) - level_db(through_the_effects(tone(hz)))

    assert raised_db(40.0, 2.0, 1.0) == pytest.approx(0.0, abs=0.1)
    assert raised_db(2500.0, 2.0, 1.0) == pytest.approx(6.02, abs=0.1)
    assert raised_db(40.0, 2.0, 2.0) == pytest.approx(6.02, abs=0.1)


def test_partly_at_rest_the_music_is_as_loud_as_at_rest_and_in_focus():
    sound = noise()
    makeup = 10 ** ((loudness_db(sound) - loudness_db(heard(sound, 0.0))) / 20)
    for direct in (0.0, 0.1, 0.3, 0.5, 0.8, 1.0):
        assert loudness_db(heard(sound, direct, makeup)) == pytest.approx(
            loudness_db(sound), abs=0.05
        )


def test_the_music_is_the_same_whatever_blocks_it_is_heard_in():
    sound = noise(seconds=1.0)
    direct = np.clip(np.linspace(-0.5, 1.5, len(sound)), 0.0, 1.0)  # turning as it plays
    whole = RestEffects(RATE, 1.5, 1.2).apply(sound, direct)
    effects, pieces, done = RestEffects(RATE, 1.5, 1.2), [], 0
    for size in np.random.default_rng(1).integers(1, 3000, size=len(sound)):
        if done == len(sound):
            break
        pieces.append(effects.apply(sound[done : done + size], direct[done : done + size]))
        done += len(pieces[-1])
    assert np.abs(np.concatenate(pieces) - whole).max() < 1e-12


def test_the_bass_shelf_scales_what_lies_under_its_corner_and_keeps_what_lies_over_it():
    """Well under BASS_HZ by its gain, half as much in decibels at it, not at all two octaves
    over it; none at a gain of 1."""

    def raised_db(hz: float, gain: float) -> float:
        return level_db(FilterChain([bass_shelf(RATE, gain)])(tone(hz))) - level_db(tone(hz))

    assert raised_db(40.0, 0.5) == pytest.approx(-6.02, abs=0.1)
    assert raised_db(BASS_HZ, 0.5) == pytest.approx(-3.01, abs=0.1)
    assert raised_db(4 * BASS_HZ, 0.5) == pytest.approx(0.0, abs=0.1)
    assert raised_db(40.0, 2.0) == pytest.approx(6.02, abs=0.1)
    sound = noise()
    assert np.abs(FilterChain([bass_shelf(RATE, 1.0)])(sound) - sound).max() < 1e-12


def test_the_bass_of_a_bed_is_what_lies_under_bass_hz():
    """Measured through a Linkwitz-Riley low pass of the fourth order: the bass whole, half as
    loud in amplitude at BASS_HZ (-6 dB), and two octaves over it 48 dB under."""

    def passed_db(hz: float) -> float:
        return level_db(FilterChain(bass_band(RATE))(tone(hz))) - level_db(tone(hz))

    assert passed_db(BASS_HZ / 4) == pytest.approx(0.0, abs=0.1)
    assert passed_db(BASS_HZ) == pytest.approx(-6.02, abs=0.1)
    assert passed_db(4 * BASS_HZ) == pytest.approx(-48.2, abs=0.5)


def test_the_makeup_gain_keeps_the_bed_at_rest_as_loud_as_without_the_effects():
    """Two stems in the bed at half gain, a third out of it; the song much louder than its
    bed, so the gain is not held under its peak nor its bass under the song's."""
    bed, other, out = noise(1), noise(2), noise(3)
    stems = {"bass": as_stem(bed), "piano": as_stem(other), "drums": as_stem(3 * out)}
    makeup, bass = gains(stems, {"bass": 0.5, "piano": 0.5})
    played = 0.5 * (stems["bass"] + stems["piano"].astype(float)) / FULL_SCALE
    assert makeup > 1.0 and bass == makeup
    assert loudness_db(at_rest(played, makeup, bass)) == pytest.approx(
        loudness_db(played), abs=0.05
    )


def test_the_makeup_gain_never_raises_the_bass_of_the_bed_over_the_bass_of_the_song():
    """The bed is all the bass of the song; what the song has besides lies high, where the
    effects take most of the bed: its bass is raised by less than the rest of it, to just the
    song's (none), and lowered by none where the song has less."""
    bed = noise(10)
    stems = {"bass": as_stem(bed), "drums": as_stem(0.1 * tone(5000.0, SECONDS))}
    makeup, bass = gains(stems, {"bass": 1.0})
    assert makeup > 1.5
    assert bass == pytest.approx(1.0, abs=0.01)
    assert gains(stems, {"bass": 0.5})[1] == pytest.approx(2.0, abs=0.02)  # as in the song
    stems["drums"] = as_stem(-0.9 * bed)  # the song has a hundredth of the bed's bass
    makeup, bass = gains(stems, {"bass": 1.0})
    assert makeup == 1.0 and bass < 1.0  # the song peaks under its bed: held under its own


def test_the_makeup_gain_never_raises_the_bed_over_the_peak_of_the_whole_song():
    """A low tone gives the song more bass than its bed, so the bass of the bed is raised by
    less but some; raised to its loudness, the bed would peak over the whole song."""
    stems = {"bass": as_stem(noise(1)), "drums": as_stem(0.1 * tone(40.0, SECONDS))}
    makeup, bass = gains(stems, {"bass": 1.0})
    sound = sum(stem / FULL_SCALE for stem in stems.values())
    bed = stems["bass"] / FULL_SCALE
    heard = at_rest(bed, makeup, bass)
    assert 1.0 < bass < makeup
    assert np.abs(heard).max() == pytest.approx(np.abs(sound).max(), rel=1e-6)
    assert loudness_db(heard) < loudness_db(bed)


def test_the_bed_never_peaks_over_the_whole_song_with_its_bass_held_either():
    """The song has the bass of its bed and little else, so the bass of the bed is held at its
    own as the rest of it is raised; raised to its loudness, the bed would peak over the whole
    song, so both are held under it alike."""
    bed = noise(1)
    low = FilterChain([bass_shelf(RATE, 0.0001)])(bed) - bed  # all but its bass, inverted
    stems = {"bass": as_stem(bed), "drums": as_stem(-0.8 * (bed + low))}
    makeup, bass = gains(stems, {"bass": 1.0})
    sound = sum(stem / FULL_SCALE for stem in stems.values())
    heard = at_rest(stems["bass"] / FULL_SCALE, makeup, bass)
    assert bass < 1.0 < makeup
    assert np.abs(heard).max() == pytest.approx(np.abs(sound).max(), rel=1e-6)


def test_the_makeup_gain_keeps_the_stereo_of_the_bed_as_loud_as_its_middle():
    """BS.1770 adds the power of the channels: what differs between them counts as much. The
    drums give the song far more bass than the bed."""
    left, right = noise(6)[:, 0], noise(7)[:, 1]
    stems = {"bass": as_stem(np.stack([left, right], axis=1)), "drums": as_stem(3 * noise(8))}
    makeup, bass = gains(stems, {"bass": 1.0})
    bed = stems["bass"] / FULL_SCALE
    assert bass == makeup
    assert loudness_db(at_rest(bed, makeup, bass)) == pytest.approx(loudness_db(bed), abs=0.05)


def test_the_makeup_gain_never_lowers_the_bed_where_the_whole_song_peaks_under_it():
    """The drums cancel most of the bass: the song peaks far under its bed."""
    bass = noise(9)
    stems = {"bass": as_stem(bass), "drums": as_stem(-0.9 * bass)}
    assert gains(stems, {"bass": 1.0})[0] == 1.0


def test_the_makeup_gain_never_lowers_the_bed_and_is_none_for_a_silent_one():
    frames = round(SECONDS * RATE)
    silent = {"bass": np.zeros((frames, CHANNELS), dtype=np.int16), "drums": as_stem(noise(4))}
    assert gains(silent, {"bass": 1.0}) == (1.0, 1.0)
    low = {"bass": as_stem(tone(50.0, SECONDS) * 0.1), "drums": as_stem(0.05 * noise(5))}
    assert gains(low, {"bass": 1.0}) == pytest.approx((1.0, 1.0), abs=0.01)


def test_the_makeup_gain_hears_the_bed_from_its_very_first_frame():
    """A click that opens the song, and nothing after it."""
    click = np.zeros((round(SECONDS * RATE), CHANNELS), dtype=np.int16)
    click[0] = FULL_SCALE // 2
    assert gains({"bass": click}, {"bass": 1.0})[0] > 1.0


def test_the_melody_at_rest_is_the_middle_of_the_bed_as_heard_there_beat_by_beat():
    """A tone of 1 kHz in the bed at half its gain, silent in the second of two beats; under it
    the bass of the bed, at 60 Hz, and the drums, out of the bed, loud all along: neither counts
    for much."""
    beats = [0.0, 1.0, 2.0]
    middle = tone(1000.0, 2.0)
    middle[RATE:] = 0.0
    stems = {"piano": as_stem(0.3 * middle), "bass": as_stem(0.3 * tone(60.0, 2.0)),
             "drums": as_stem(noise(seconds=2.0))}  # fmt: skip
    found = melody_at_rest(stems, {"piano": 0.5, "bass": 0.5}, RATE, 1.0, 1.0, beats)
    heard = at_rest(0.5 * stems["piano"] / FULL_SCALE, 1.0, 1.0).mean(axis=1)
    assert found[0] == pytest.approx(float(decibels(np.mean(heard[:RATE] ** 2))), abs=0.5)
    assert found[1] < found[0] - 20
