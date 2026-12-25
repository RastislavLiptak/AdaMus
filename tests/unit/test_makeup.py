"""makeup: the bed at rest raised to be as loud as without its effects, its bass and its peak under
those of the whole song, and all of it stepped back from there, its bass further."""

import numpy as np
import pytest

from adamus.realtime.filters import FilterChain, amplitude
from adamus.realtime.makeup import (
    BASS_HZ,
    BASS_STEP_BACK_DB,
    NO_MAKEUP,
    PIECE,
    STEP_BACK_DB,
    MakeupGains,
    low_shelf,
    makeup_gains,
    power_spectrum,
    response,
    under,
)
from adamus.realtime.occlusion import partition
from adamus.song_library import CHANNELS, FULL_SCALE
from tests.support.filter_sounds import RATE, SECONDS, as_stem, level_db, loudness_db, noise, tone


def decibels_of(gain: float) -> float:
    return float(20 * np.log10(gain))


def gains(stems: dict[str, np.ndarray], rest: dict[str, float], through: np.ndarray) -> MakeupGains:
    return makeup_gains(stems, rest, through, RATE)


def matched(found: MakeupGains) -> MakeupGains:
    """``found`` before it stepped back."""
    return MakeupGains(
        found.makeup * amplitude(STEP_BACK_DB),
        found.bass * amplitude(STEP_BACK_DB + BASS_STEP_BACK_DB),
    )


def raised(sound: np.ndarray, found: MakeupGains) -> np.ndarray:
    return found.makeup * FilterChain([found.bass_shelf(RATE)])(sound)


def darker(sound: np.ndarray) -> np.ndarray:
    """``sound`` without its high frequencies, as the effects at rest leave it."""
    return FilterChain([partition(RATE)])(sound)


def test_the_bass_is_raised_by_its_gain_and_the_rest_by_the_makeup():
    found = MakeupGains(makeup=4.0, bass=1.0)

    def raised_db(hz: float) -> float:
        return level_db(raised(tone(hz), found)) - level_db(tone(hz))

    assert raised_db(30.0) == pytest.approx(0.0, abs=0.15)
    assert raised_db(4000.0) == pytest.approx(12.04, abs=0.1)


def test_a_shelf_scales_what_lies_under_its_corner_and_keeps_what_lies_over_it():
    """Well under it by its gain, half as much in decibels at it, not at all two octaves over it;
    none at a gain of 1."""

    def raised_db(hz: float, gain: float) -> float:
        shelf = low_shelf(RATE, BASS_HZ, gain)
        return level_db(FilterChain([shelf])(tone(hz))) - level_db(tone(hz))

    assert raised_db(40.0, 0.5) == pytest.approx(-6.02, abs=0.1)
    assert raised_db(BASS_HZ, 0.5) == pytest.approx(-3.01, abs=0.1)
    assert raised_db(4 * BASS_HZ, 0.5) == pytest.approx(0.0, abs=0.1)
    assert raised_db(40.0, 2.0) == pytest.approx(6.02, abs=0.1)
    sound = noise()
    assert np.abs(FilterChain([low_shelf(RATE, BASS_HZ, 1.0)])(sound) - sound).max() < 1e-12


def test_what_a_filter_does_to_a_spectrum_is_what_it_does_to_the_sound():
    sound = noise(seconds=1.0)
    shelf = low_shelf(RATE, 1000.0, 0.3)
    filtered = np.sum(power_spectrum(iter([FilterChain([shelf])(sound)])))
    found = np.sum(power_spectrum(iter([sound])) * response(RATE, shelf))
    assert found == pytest.approx(filtered, rel=1e-3)


def test_what_lies_under_a_frequency_is_a_quarter_of_the_power_at_it():
    """A Linkwitz-Riley low pass of the fourth order: 48 dB down two octaves over it."""
    hz = np.fft.rfftfreq(PIECE, 1 / RATE)
    share = np.interp([25.0, 100.0, 400.0], hz, under(100.0, RATE))
    assert 10 * np.log10(share) == pytest.approx([0.0, -6.02, -48.2], abs=0.1)


def test_the_bed_steps_back_from_as_loud_as_without_its_effects_and_its_bass_further():
    """Two stems in the bed at half gain, a third out of it; the song much louder than its bed,
    so the gain is not held under its peak nor its bass under the song's."""
    stems = {"bass": as_stem(noise(1)), "piano": as_stem(noise(2)), "drums": as_stem(3 * noise(3))}
    bed = 0.5 * (stems["bass"] + stems["piano"].astype(float)) / FULL_SCALE
    through = darker(bed)
    found = gains(stems, {"bass": 0.5, "piano": 0.5}, through)
    whole = matched(found)
    assert loudness_db(raised(through, whole)) == pytest.approx(loudness_db(bed), abs=0.05)
    over_bass = found._replace(bass=found.makeup)  # the step back of it all alone
    stepped_back = loudness_db(raised(through, over_bass))
    assert stepped_back == pytest.approx(loudness_db(bed) - STEP_BACK_DB, abs=0.05)
    assert decibels_of(found.makeup / found.bass) == pytest.approx(BASS_STEP_BACK_DB)


def test_a_bed_its_effects_took_nothing_of_is_not_raised():
    stems = {"bass": as_stem(noise(1)), "drums": as_stem(3 * noise(3))}
    whole = matched(gains(stems, {"bass": 1.0}, stems["bass"] / FULL_SCALE))
    assert whole == pytest.approx((1.0, 1.0), abs=1e-3)


def test_the_bass_of_the_bed_is_never_raised_over_the_bass_of_the_song():
    """The bed is all the bass of the song, or less than a half of it."""
    bed = noise(10)
    stems = {"bass": as_stem(bed), "drums": as_stem(0.2 * tone(5000.0, SECONDS))}
    through = darker(bed)
    bass = under(BASS_HZ, RATE)

    def bass_db(sound: np.ndarray) -> float:
        return float(10 * np.log10(np.sum(power_spectrum(iter([sound])) * bass)))

    whole = matched(gains(stems, {"bass": 1.0}, through))
    assert whole.bass < whole.makeup
    assert bass_db(raised(through, whole)) == pytest.approx(bass_db(bed), abs=0.6)
    half = matched(gains(stems, {"bass": 0.4}, 0.4 * through))
    assert half.bass == pytest.approx(half.makeup)


def test_the_bed_never_peaks_over_the_whole_song():
    """A click in the bed that the effects made taller: its peak holds all of the bed down."""
    bed = noise(1)
    stems = {"bass": as_stem(bed), "drums": as_stem(0.1 * tone(40.0, SECONDS))}
    through = darker(bed)
    through[RATE] = 1.0
    whole = matched(gains(stems, {"bass": 1.0}, through))
    song = sum(stem / FULL_SCALE for stem in stems.values())
    assert np.abs(raised(through, whole)).max() == pytest.approx(np.abs(song).max(), rel=1e-6)
    assert loudness_db(raised(through, whole)) < loudness_db(bed) - 1.0


def test_the_loudness_of_a_bed_counts_both_its_channels():
    """BS.1770 adds the power of the channels: what differs between them counts as much."""
    bed = np.stack([noise(6)[:, 0], noise(7)[:, 1]], axis=1)
    stems = {"bass": as_stem(bed), "drums": as_stem(3 * noise(8))}
    through = darker(bed)
    whole = matched(gains(stems, {"bass": 1.0}, through))
    assert loudness_db(raised(through, whole)) == pytest.approx(loudness_db(bed), abs=0.05)


def test_a_bed_that_never_sounds_has_no_makeup():
    silent = np.zeros((round(SECONDS * RATE), CHANNELS))
    stems = {"bass": as_stem(silent), "drums": as_stem(noise(4))}
    assert gains(stems, {"bass": 1.0}, silent) == NO_MAKEUP


def test_a_song_longer_than_a_piece_is_measured_whole():
    """Its bed sounds in the second piece only."""
    late = np.concatenate([np.zeros((PIECE, CHANNELS)), noise(1)])
    stems = {"bass": as_stem(late), "drums": as_stem(np.concatenate([np.zeros((PIECE, CHANNELS)),
                                                                     3 * noise(2)]))}  # fmt: skip
    through = 0.5 * stems["bass"] / FULL_SCALE
    assert matched(gains(stems, {"bass": 1.0}, through)).makeup == pytest.approx(2.0, abs=0.01)
