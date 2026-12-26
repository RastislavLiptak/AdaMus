"""song_analysis: what is found in the sound of a song: its beats and bars, the pauses of its
vocals, where each stem is not heard, how each sounds slice by slice of its beats, the chords of
its instruments, and how loud the bed plays at rest."""

import subprocess
import sys

import numpy as np
import pytest
from scipy.signal import lfilter

from adamus import song_analysis
from adamus.errors import AdamusError
from adamus.song_analysis import (
    ANALYSIS_RATE,
    CHROMA_BINS,
    FAR_UNDER_DB,
    FEATURE_DECIMALS,
    LEVEL_S,
    MELS,
    REST_UNDER_DB,
    SLICES,
    STOP_DB,
    STOP_S,
    STOP_SMOOTH_S,
    UNHEARD_DB,
    Analysis,
    analyse,
    beat_powers,
    breaths_of,
    decibels,
    downbeats_among,
    heard_shares,
    k_filters,
    k_weighted,
    levels,
    power_of,
    present_in,
    register_of,
    rest_heard,
    rest_of,
    rest_silences,
    slice_features,
    slice_times,
    stops_of,
    sync,
    tuning_of,
    unheard,
)

TOLERANCE_S = 0.05  # how far a found beat or edge may lie from where it is


def test_the_downbeats_are_the_beats_a_bar_begins_on_within_half_a_beat():
    """One on a beat, one on the same beat again, one exactly between two beats, one late by
    less than half a beat, one past the beats, further than half a beat from any."""
    beats = np.arange(0.0, 6.0, 0.5)
    assert downbeats_among(beats, np.array([1.0, 1.1, 2.25, 3.2, 9.0])) == [2, 6]


def test_a_beat_is_the_summary_of_its_frames_from_where_it_begins_to_where_the_next_does():
    features = np.array([[1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0]])
    assert sync(features, np.array([0, 3, 7]), np.median).tolist() == [[2.0, 25.0]]
    assert sync(features, np.array([0, 3, 7]), np.mean).tolist() == [[2.0, 25.0]]
    assert sync(features, np.array([0, 2, 7]), np.mean).tolist() == [[1.5, 20.6]]
    assert sync(features, np.array([2, 2, 9]), np.median).tolist() == [[3.0, 20.0]]  # a frame
    assert sync(features, np.array([2, 8, 9]), np.median).tolist() == [[20.0, 40.0]]  # past: last


def test_beats_closer_than_a_stretch_are_one(monkeypatch):
    """Beat This! may find two beats at once: the second would last no time at all."""
    found = np.array([1.0, 1.5, 1.5 + LEVEL_S / 2, *np.arange(2.0, 8.0, 0.5)])
    monkeypatch.setattr(song_analysis, "beats_of", lambda mixture, rate: (found, found[::4]))
    analysis = analysed_song(clicks(8) + mono(8, (0, 8)), mono(8))
    assert np.all(np.diff(analysis.beats) >= LEVEL_S) and 1.5 + LEVEL_S / 2 not in analysis.beats


SIGNALLING_NAN_BITS = 0x7F800001  # a float32 NaN that warns when it is cast


def mono(seconds, *tones):
    """[seconds at ANALYSIS_RATE] of silence, with each (start, end) a sine at full level."""
    out = np.zeros(round(seconds * ANALYSIS_RATE))
    for start, end in tones:
        a, b = round(start * ANALYSIS_RATE), round(end * ANALYSIS_RATE)
        out[a:b] = np.sin(2 * np.pi * 440 * np.arange(b - a) / ANALYSIS_RATE)
    return out


def clicks(seconds):
    """A click every half second: a beat to follow."""
    out = np.zeros(round(seconds * ANALYSIS_RATE))
    out[:: ANALYSIS_RATE // 2] = 1.0
    return out


def analysed_song(mixture, vocals, other=None):
    """The analysis of a song by its tracks: its other instruments as the whole song unless
    given, its drums and its bass silent."""
    silent = np.zeros_like(mixture)
    other = mixture if other is None else other
    return analyse(mixture, {"drums": silent, "bass": silent, "other": other, "vocals": vocals})


def chords(seconds, *sections):
    """[seconds at ANALYSIS_RATE] of chords, each of ``sections`` (start, end, root Hz) a root
    and its fifth, each at half level."""
    out = np.zeros(round(seconds * ANALYSIS_RATE))
    for start, end, root in sections:
        a, b = round(start * ANALYSIS_RATE), round(end * ANALYSIS_RATE)
        t = np.arange(b - a) / ANALYSIS_RATE
        out[a:b] = (np.sin(2 * np.pi * root * t) + np.sin(2 * np.pi * 1.5 * root * t)) / 2
    return out


def test_how_each_stem_sounds_slice_by_slice_and_the_chords_of_its_instruments(
    half_second_beats,
):
    """The bass and the piano play A and its fifth for four seconds, then B and its fifth; the
    vocals sing a C all along, which, as the drums, has no say in the chords: the chroma is of A
    and E, then of B and F sharp. The piano comes in after the second beat: each stem sounds as it
    plays, slice by slice, every one kept so."""
    a, b = chords(8, (0, 4, 220.0)), chords(8, (4, 8, 247.0))
    piano = (a + b) * (np.arange(8 * ANALYSIS_RATE) >= ANALYSIS_RATE)
    stems = {"bass": a + b, "piano": piano, "vocals": chords(8, (0, 8, 261.6)), "drums": clicks(8)}
    song = analyse(np.sum(list(stems.values()), axis=0), stems)
    slices = (len(song.beats) - 1) * SLICES
    chroma = np.array(song.chroma)
    assert chroma.shape == (12, slices)
    pitch = {"A": 9, "E": 4, "B": 11, "F#": 6, "C": 0}  # of the chroma, from C
    first = chroma[:, 2 * SLICES : 6 * SLICES].mean(axis=1)
    last = chroma[:, -6 * SLICES : -2 * SLICES].mean(axis=1)
    assert set(np.argsort(first)[-2:]) == {pitch["A"], pitch["E"]}
    assert set(np.argsort(last)[-2:]) == {pitch["B"], pitch["F#"]}
    assert first[pitch["C"]] < first.max() / 4
    assert set(song.timbre) == set(song.level) == set(stems)
    timbre, level = np.array(song.timbre["piano"]), np.array(song.level["piano"])
    assert timbre.shape == (MELS, slices) and level.shape == (slices,)
    assert timbre[:, 0].max() < timbre[:, 3 * SLICES].max() - 40  # silent, then playing
    assert level[0] < level[3 * SLICES] - 40
    scaled = timbre * 10**FEATURE_DECIMALS
    assert np.allclose(scaled, np.round(scaled))  # kept to FEATURE_DECIMALS


def test_each_beat_is_told_in_slices_of_equal_length():
    times = slice_times(np.array([0.0, 1.0, 3.0]))
    assert times.tolist() == [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]


def test_a_song_of_drums_and_vocals_alone_has_no_chords():
    beats = np.array([0.0, 1.0, 2.0])
    stems = {"drums": clicks(2), "vocals": chords(2, (0, 2, 261.6))}
    _, _, chroma = slice_features(stems, ANALYSIS_RATE, beats)
    assert np.array(chroma).shape == (12, 2 * SLICES) and not np.any(chroma)


def test_the_chords_are_found_without_casting_memory_never_written(monkeypatch):
    """librosa's pitch kernels keep the kind of number they were first compiled for and, given
    another, cast their output before they write it: one first compiled for float64, then
    handed a float32 buffer holding a signalling NaN, as fresh memory may, warns."""
    beats = np.arange(0.0, 9.0)
    slice_features({"other": mono(8, (0, 8))}, ANALYSIS_RATE, beats)  # float64 first
    signalling_nan = np.uint32(SIGNALLING_NAN_BITS).view(np.float32)
    allocate = np.empty_like

    def as_fresh_memory_may_be(prototype, *args, **kwargs):
        out = allocate(prototype, *args, **kwargs)
        if out.dtype == np.float32:
            out[...] = signalling_nan
        return out

    monkeypatch.setattr(np, "empty_like", as_fresh_memory_may_be)
    stems = {"other": mono(8, (0, 8)).astype(np.float32)}
    _, _, chroma = slice_features(stems, ANALYSIS_RATE, beats)  # warns if a cast meets the NaN
    assert np.all(np.isfinite(chroma))


def test_the_tuning_is_how_far_the_notes_lie_from_a440_in_parts_of_a_chroma_bin():
    """A tone 10 cents sharp lies 0.3 of a bin of a third of a semitone sharp, one as flat as far
    flat, within a tenth of a bin (3 cents, as finely as librosa tells it); silence is in tune."""
    t = np.arange(4 * ANALYSIS_RATE) / ANALYSIS_RATE
    bin_cents = 1200 / CHROMA_BINS
    for cents in (10, -10):
        tone = np.sin(2 * np.pi * 440.0 * 2 ** (cents / 1200) * t)
        assert tuning_of(tone, ANALYSIS_RATE) == pytest.approx(cents / bin_cents, abs=0.1)
    assert tuning_of(np.zeros_like(t), ANALYSIS_RATE) == 0.0


def test_where_a_stem_falls_silent_for_a_while_it_is_not_heard():
    song = clicks(12) + mono(12, (0, 12))
    quiet = mono(12, (7, 9)) * 10 ** (-50 / 20)  # 50 dB under the song: as good as silent
    other = mono(12, (0, 4), (4.5, 7), (9, 12)) + quiet  # out for half a second, then for two
    found = analysed_song(song, mono(12, (0, 12)), other)
    assert np.allclose(found.unheard["other"], [[7.0, 9.0]], atol=TOLERANCE_S)
    assert np.allclose(found.unheard["bass"], [[0.0, 12.0]], atol=TOLERANCE_S)


def test_a_track_far_under_the_loudest_of_its_song_for_a_while_is_not_heard():
    level_db = np.full(60, -6.0)  # stretches of a tenth of a second
    level_db[5:20] = -40.5  # a second and a half 40 dB under and more: not heard
    level_db[25:30] = -300.0  # half a second: between two notes
    level_db[35:45] = -300.0  # a second: long enough
    level_db[50:] = -39.5  # quiet, but heard
    found = unheard(level_db, 0.1)
    assert np.flatnonzero(found).tolist() == [*range(5, 20), *range(35, 45)]


def test_vocals_that_breathe_shorter_than_a_pause_sing_on_and_silent_vocals_are_one_pause():
    breathing = analysed_song(clicks(8), mono(8, (2, 4), (4.2, 6)))  # a breath of 0.2 s
    assert np.allclose(breathing.pauses, [[0.0, 2.0], [6.0, 8.0]], atol=TOLERANCE_S)
    instrumental = analysed_song(clicks(8), mono(8))
    assert np.allclose(instrumental.pauses, [[0.0, 8.0]], atol=TOLERANCE_S)


def test_the_vocals_breathe_where_they_are_silent_for_a_fifth_of_a_second_at_any_rate():
    """Told as finely as pauses, at the rate the song plays at; quieter by 10 dB they sing on."""
    rate = 48000
    vocals = np.ones(8 * rate)
    for begin, end, gain in ((2.0, 2.25, 0.0), (4.0, 4.15, 0.0), (5.0, 5.5, 0.3), (6.0, 6.5, 0.1)):
        vocals[round(begin * rate) : round(end * rate)] = gain
    assert np.allclose(breaths_of(vocals, rate), [[2.0, 2.25], [6.0, 6.5]], atol=0.011)


def test_the_rest_stops_where_its_bed_falls_far_under_how_loud_it_mostly_is():
    """Silent for half a second; as briefly as one hit leaves between two; a little over STOP_DB
    under for half a second, and a little less, which is still music; silent to its end. A part
    of it 12 dB louder than the rest does not count."""
    rate = 1000
    bed = np.ones(14 * rate)
    just_under, just_not = (10 ** (-(STOP_DB + more) / 20) for more in (0.5, -0.5))
    for begin, end, gain in ((1.0, 1.5, 0.0), (2.0, 2.4, 0.0), (4.0, 4.5, just_under),
                             (6.0, 7.0, just_not), (9.0, 10.0, 0.0),
                             (10.0, 14.0, 4.0)):  # fmt: skip
        bed[round(begin * rate) : round(end * rate)] = gain
    assert (STOP_DB, STOP_S, STOP_SMOOTH_S) == (22.0, 0.4, 0.1)  # as judged by ear (2026-12-25)
    stops = [[1.0, 1.5], [4.0, 4.5], [9.0, 10.0]]
    for song in (bed, 0.01 * bed):  # however loud it is
        assert np.allclose(stops_of(song, rate), stops, atol=1e-9)


def test_the_rest_silent_for_most_of_the_song_stops_where_it_is_silent():
    """Then how loud it mostly is tells nothing."""
    rate = 1000
    bed = np.zeros(20 * rate)
    bed[2 * rate : 5 * rate] = bed[6 * rate : 9 * rate] = 1.0
    stops = [[0.0, 2.0], [5.0, 6.0], [9.0, 20.0]]
    assert np.allclose(stops_of(bed, rate), stops, atol=2 * STOP_SMOOTH_S)


def test_the_ends_of_the_lines_are_heard_in_the_vocals_as_loud_as_they_sing(monkeypatch):
    given = []

    def line_ends_of(vocals, level_db, level_s):
        given.append((vocals, level_db, level_s))
        return [[3.0, 4.0]]

    monkeypatch.setattr(song_analysis, "line_ends_of", line_ends_of)
    song, vocals = clicks(8) + mono(8, (0, 8)), mono(8, (0, 3), (4, 8))
    assert analysed_song(song, vocals).line_ends == [[3.0, 4.0]]
    ((heard, level_db, level_s),) = given
    assert np.array_equal(heard, vocals.astype(np.float32)) and level_s == LEVEL_S
    assert level_db[50] == pytest.approx(decibels(np.array(0.5)), abs=0.1)
    falls = level_db[50] - level_db[round(3.5 / LEVEL_S)]
    assert falls > UNHEARD_DB and np.abs(np.diff(level_db)).max() < falls / 2  # over some steps


def test_a_pause_is_heard_against_how_loud_the_vocals_sing_around_it():
    """The other instruments bleed into the vocals 20 dB under them: between two phrases the
    vocals pause, though they are not 30 dB under the loudest of the song there."""
    bleed = mono(8, (0, 8)) * 10 ** (-20 / 20)
    vocals = mono(8, (0, 3), (4, 7)) + bleed
    song = clicks(8) + mono(8, (0, 8))
    found = analysed_song(song, vocals).pauses  # between the phrases, and after the last
    assert np.allclose(found, [[3.0, 4.0], [7.0, 8.0]], atol=TOLERANCE_S)


def test_between_words_under_the_reverb_the_vocals_stop_though_they_do_not_pause():
    """Two lines, the reverb of the first 10 dB under them between: a gap, not a pause."""
    reverb = mono(8, (3, 3.4)) * 10 ** (-10 / 20)
    vocals = mono(8, (0, 3), (3.4, 7)) + reverb
    song = analysed_song(clicks(8) + mono(8, (0, 8)), vocals)
    assert not [pause for pause in song.pauses if 2.5 < pause[0] < 3.5]
    assert np.allclose([gap for gap in song.gaps if 2.5 < gap[0] < 3.5], [[3.0, 3.4]], atol=0.06)


def test_a_power_in_decibels_is_ten_times_its_order_of_magnitude():
    assert power_of(np.array([0.0, 10.0, -20.0])) == pytest.approx([1.0, 10.0, 0.01])
    assert decibels(power_of(np.array([-35.0, 3.0]))) == pytest.approx([-35.0, 3.0])


def test_the_level_of_each_whole_stretch_is_its_power_in_decibels():
    mono = np.concatenate([np.full(50, 0.5), np.zeros(50), np.full(10, 1.0)])
    assert levels(mono, 50) == pytest.approx([20 * np.log10(0.5), decibels(np.zeros(1))[0]])


def test_heard_shares_are_of_the_song_from_its_first_beat_to_its_last():
    unheard = {"piano": [[0.0, 3.0], [9.0, 13.0]], "bass": [], "drums": [[5.0, 5.5], [11.5, 12.0]]}
    shares = {"piano": pytest.approx(0.6), "bass": 1.0, "drums": pytest.approx(0.95)}
    assert heard_shares([1.0, 3.0, 5.0, 11.0], unheard) == shares  # not after the last beat


def test_how_high_each_stem_sounds_is_where_its_spectrum_is_centred():
    song = clicks(8) + mono(8, (0, 8))
    t = np.arange(8 * ANALYSIS_RATE) / ANALYSIS_RATE
    low, high = (np.sin(2 * np.pi * hz * t) for hz in (110.0, 1000.0))
    stems = {"bass": low, "piano": high, "vocals": mono(8, (0, 8))}
    register = analyse(song, stems).register
    assert register["bass"] == pytest.approx(110.0, rel=0.1)
    assert register["piano"] == pytest.approx(1000.0, rel=0.05)
    both = register_of(low + high / 2, ANALYSIS_RATE)  # between them, by their magnitudes
    assert both == pytest.approx((110.0 + 1000.0 / 2) / 1.5, rel=0.03)
    assert analyse(song, {**stems, "other": np.zeros_like(song)}).register["other"] == 0.0


def test_loudness_is_weighted_as_bs_1770_weighs_it():
    """Its coefficients at 48 kHz, as the standard gives them."""
    shelf = (
        [1.53512485958697, -2.69169618940638, 1.19839281085285],
        [1.0, -1.69065929318241, 0.73248077421585],
    )
    high_pass = [1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]
    noise = np.random.default_rng(0).standard_normal(48000)
    weighted = np.mean(np.asarray(lfilter(*high_pass, lfilter(*shelf, noise))) ** 2)
    assert np.mean(k_weighted(noise, 48000) ** 2) == pytest.approx(weighted, rel=0.02)
    delay = np.exp(-2j * np.pi * np.geomspace(20.0, 20000.0, 50) / 48000)  # a sample, by pitch

    def response_db(shelf, high_pass):
        numerator, denominator = (
            np.polyval(shelf[i][::-1], delay) * np.polyval(high_pass[i][::-1], delay)
            for i in (0, 1)
        )
        return 20 * np.log10(np.abs(numerator / denominator))

    expected = response_db(shelf, high_pass)
    assert response_db(*k_filters(48000)) == pytest.approx(expected, abs=0.05)  # at every pitch
    low, high = (np.sin(2 * np.pi * hz * np.arange(48000) / 48000) for hz in (40.0, 4000.0))
    assert np.mean(k_weighted(low, 48000) ** 2) < np.mean(k_weighted(high, 48000) ** 2)


def test_the_power_of_a_stem_is_found_beat_by_beat():
    """Two beats of a second, the first silent: nothing in it, the second as loud as a whole
    second of the sound."""
    tone = np.sin(2 * np.pi * 1000.0 * np.arange(48000) / 48000)
    found = beat_powers(np.concatenate([np.zeros(48000), tone]), 48000, np.array([0.0, 1.0, 2.0]))
    assert found == pytest.approx([0.0, np.mean(k_weighted(tone, 48000) ** 2)], rel=0.02)


def test_the_bed_plays_at_rest_at_most_four_db_under_the_whole_song():
    beats = [float(t) for t in range(22)]
    unheard = {name: [] for name in ("drums", "bass", "piano")}
    register = {"drums": 3000.0, "bass": 100.0, "piano": 800.0}
    even = powers(beats, {}, {"drums": 1.0, "bass": 1.0, "piano": 2.0})
    loud = told(beats, unheard, register, even)
    gains = rest_of(loud)  # 3 of 4: 1.2 dB under, so 2.8 dB quieter
    assert gains == pytest.approx(dict.fromkeys(["bass", "piano"], np.sqrt(4 / 3 * 10**-0.4)))
    assert REST_UNDER_DB == 4.0
    drowned = powers(beats, {}, {"drums": 4.0, "bass": 0.5, "piano": 0.5})
    quiet = told(beats, unheard, register, drowned)
    assert rest_of(quiet) == {"bass": 1.0, "piano": 1.0}  # 7 dB under: as in focus


def test_a_bed_far_under_its_song_is_joined_at_rest_by_the_drums_as_quiet_as_brings_it_near():
    """The bass and the piano 10 dB under the song the drums carry: the drums join them at rest,
    as quiet as brings the bed to FAR_UNDER_DB under, as Winner's rest was heard better so
    (2026-12-05); never louder than in focus, where they are too faint to bring it there; and
    nothing joins where the song has no drums."""
    beats = [float(t) for t in range(22)]
    register = {"drums": 3000.0, "vocals": 2000.0, "bass": 100.0, "piano": 800.0}
    unheard = {name: [] for name in register}

    def rest(**levels):
        heard = {name: unheard[name] for name in levels}
        return rest_of(told(beats, heard, register, powers(beats, {}, levels)))

    gains = rest(drums=9.0, bass=0.5, piano=0.5)
    assert FAR_UNDER_DB == 8.0
    assert (gains["bass"], gains["piano"]) == (1.0, 1.0)
    assert 10 * np.log10(10.0 / (1.0 + 9.0 * gains["drums"] ** 2)) == pytest.approx(FAR_UNDER_DB)
    assert rest(drums=0.01, vocals=20.0, bass=0.5, piano=0.5)["drums"] == 1.0
    assert rest(vocals=9.0, bass=0.5, piano=0.5) == {"bass": 1.0, "piano": 1.0}


def test_how_loud_a_stem_is_counts_each_beat_for_as_long_as_it_lasts():
    """Twenty beats of half a second, then ten of a second: the drums play in the first half of
    the song only, half as loud on the whole as the bass or the piano, so that the bed, those
    two, is 1.8 dB under the whole song and plays 2.2 dB quieter at rest."""
    beats = [float(t) for t in (*np.arange(0.0, 10.0, 0.5), *np.arange(10.0, 21.0))]
    register = {"drums": 3000.0, "bass": 100.0, "piano": 800.0}
    power = {"drums": [1.0] * 20 + [0.0] * 10, "bass": [0.5] * 30, "piano": [0.5] * 30}
    unheard = {name: [] for name in register}
    gains = rest_of(told(beats, unheard, register, power))
    assert gains == pytest.approx(dict.fromkeys(["bass", "piano"], np.sqrt(1.5 * 10**-0.4)))


def test_a_stem_quieter_than_80_db_sounds_as_silent_as_any():
    """Its spectrum against a power of 1 in a band, a stem 80.5 dB under it at its loudest is
    told apart from silence no more; one 79.5 dB under is."""
    t = np.arange(2 * ANALYSIS_RATE) / ANALYSIS_RATE
    tone = np.sin(2 * np.pi * 1000.0 * t)

    def timbre(mono):  # of the drums, which have no chords to find in two seconds
        found, _, _ = slice_features({"drums": mono}, ANALYSIS_RATE, np.array([0.0, 1.0, 2.0]))
        return np.array(found["drums"])

    loudest_db, silence = timbre(tone).max(), timbre(np.zeros_like(tone))

    def spectrum(under_db):
        return timbre(tone * 10 ** ((-under_db - loudest_db) / 20))

    assert np.array_equal(spectrum(80.5), silence)
    assert spectrum(79.5).max() > silence.max()


def test_a_song_without_vocals_has_no_pauses_of_them():
    song = clicks(8) + mono(8, (0, 8))
    assert analyse(song, {"piano": mono(8, (0, 8)), "drums": clicks(8)}).pauses == []


@pytest.fixture
def half_second_beats(monkeypatch):
    """Beat This! as a stand-in: a beat every half second of a song, a downbeat every fourth."""

    def found(mixture, rate):
        beats = np.arange(0.0, len(mixture) / rate, 0.5)
        return beats, beats[::4]

    monkeypatch.setattr(song_analysis, "beats_of", found)


def test_quiet_vocals_far_under_the_song_are_not_singing(half_second_beats):
    """Bleed of the other instruments into the vocals, 60 dB under the song, is silence; a
    little louder, they sing."""
    song = mono(8, (0, 8))

    def pauses(under_db):
        return analysed_song(song, song * 10 ** (-under_db / 20)).pauses

    assert np.allclose(pauses(60.5), [[0.0, 8.0]], atol=TOLERANCE_S)
    assert pauses(59.5) == []


def test_the_vocals_pause_15_db_under_how_loud_they_sing_and_stop_between_words_6_db_under(
    half_second_beats,
):
    """A second sung, then 0.6 s softer, four times: 5.5 dB softer they sing on, 6.5 dB they
    stop between words, 14.5 dB still, 15.5 dB they pause."""
    gain = np.ones(8 * ANALYSIS_RATE)
    softer = [(1.0, 5.5), (2.6, 6.5), (4.2, 14.5), (5.8, 15.5)]
    for start, under_db in softer:
        gain[round(start * ANALYSIS_RATE) : round((start + 0.6) * ANALYSIS_RATE)] *= 10 ** (
            -under_db / 20
        )
    song = analysed_song(mono(8, (0, 8)), mono(8, (0, 8)) * gain)
    assert np.allclose(song.pauses, [[5.8, 6.4]], atol=TOLERANCE_S)
    expected = [[start, start + 0.6] for start, _ in softer[1:]]
    assert np.allclose(song.gaps, expected, atol=TOLERANCE_S)


def test_softer_singing_pauses_only_within_a_second_and_a_half_of_louder(half_second_beats):
    """Two seconds sung, then 20 dB softer to the end: heard against how loud they sang in the
    three seconds around, the softer line is a pause until the louder lies a second and a half
    behind."""
    vocals = mono(8, (0, 2)) + mono(8, (2, 8)) * 10 ** (-20 / 20)
    song = analysed_song(mono(8, (0, 8)), vocals)
    assert np.allclose(song.pauses, [[2.0, 3.5]], atol=TOLERANCE_S)


@pytest.mark.parametrize(("count", "refused"), [(1, True), (2, False)])
def test_a_song_of_less_than_a_beat_from_one_to_the_next_is_refused(monkeypatch, count, refused):
    found = np.arange(count) * 0.5 + 1.0
    monkeypatch.setattr(song_analysis, "beats_of", lambda mixture, rate: (found, found[::4]))
    song = mono(8, (0, 8))
    if refused:
        with pytest.raises(AdamusError, match="no beat"):
            analysed_song(song, song)
    else:
        assert len(analysed_song(song, song).beats) == count


@pytest.mark.parametrize(("last_s", "kept"), [(-0.5, True), (0.0, False)], ids=["in", "at"])
def test_the_beats_are_those_from_where_the_song_first_sounds_to_where_it_last_does(
    monkeypatch, last_s, kept
):
    """The song sounds from its hundredth stretch to its seven hundredth: the beat as it begins
    is kept and one before it is not; at its end, one in its last stretch is kept, one where it
    has ended is not. The downbeats are those among the beats kept, one every four from the
    fourth: the one before the song is not."""
    stretch = round(LEVEL_S * ANALYSIS_RATE)
    song = np.zeros(8 * ANALYSIS_RATE)
    song[100 * stretch : 700 * stretch] = mono(8, (0, 8))[: 600 * stretch]
    start_s, end_s = 100 * LEVEL_S, 700 * LEVEL_S
    sounding = start_s + np.arange(12) * 0.5
    last = end_s + last_s * LEVEL_S
    found = np.array([start_s - 0.5, *sounding, last])
    monkeypatch.setattr(song_analysis, "beats_of", lambda mixture, rate: (found, found[::4]))
    expected = [*sounding, last] if kept else list(sounding)
    analysed = analysed_song(song, song)
    assert analysed.beats == pytest.approx(expected)
    assert analysed.downbeats == [3, 7, 11]


def test_a_pause_late_in_a_long_song_is_found_where_it_is():
    """Times are counted in the stretches they are found in, as long as these really are."""
    long = analysed_song(clicks(200), mono(200, (0, 180), (181, 200)))
    assert np.allclose(long.pauses, [[180.0, 181.0]], atol=0.02)
    assert all(t == round(t, 2) for t in long.pauses[0])  # to the hundredth, as finely as found


def test_the_reverb_of_vocals_that_sing_less_than_half_the_song_is_a_pause():
    """Vocals 40 dB under how loud they sing are silent, however rarely they sing."""
    reverb = mono(10, (2, 3)) * 10 ** (-40 / 20)
    vocals = mono(10, (0, 2), (6, 8)) + reverb
    song = clicks(10) + mono(10, (0, 10))
    assert np.allclose(
        analysed_song(song, vocals).pauses, [[2.0, 6.0], [8.0, 10.0]], atol=TOLERANCE_S
    )


@pytest.mark.parametrize("seconds", [8, 0.005, 0], ids=["silent", "a moment", "empty"])
def test_a_song_without_a_beat_is_refused(seconds):
    with pytest.raises(AdamusError, match="^the song has no beat that could be followed$"):
        analysed_song(mono(seconds), mono(seconds))


def powers(beats, unheard, levels):
    """The power of each stem in each beat: its level, nothing in a beat where it is not heard."""
    begins, ends = np.array(beats[:-1]), np.array(beats[1:])
    found = {}
    for name, level in levels.items():
        quiet = np.zeros(len(begins), dtype=bool)
        for start, end in unheard.get(name, []):
            quiet |= (start <= begins) & (ends <= end)
        found[name] = np.where(quiet, 0.0, level).tolist()
    return found


def told(beats, unheard, register, power):
    """A song of ``beats``, as the analysis tells of it where each stem is not heard, how high it
    sounds and how loud; nothing more."""
    return Analysis(beats=beats, downbeats=[], pauses=[], gaps=[], line_ends=[], unheard=unheard,
                    register=register, power=power, timbre={}, level={}, chroma=[])  # fmt: skip


def test_rest_is_heard_where_its_bed_is_anywhere_however_its_silences_are_told():
    """The bass, the bed, silent in two stretches one right after the other, or with a moment
    between them it is heard in."""
    beats = [float(t) for t in range(22)]
    low = {"drums": 3000.0, "bass": 100.0}

    def heard(bass_unheard):
        unheard = {"drums": [], "bass": bass_unheard}
        song = told(beats, unheard, low, powers(beats, {}, dict.fromkeys(low, 1.0)))
        assert list(rest_of(song)) == ["bass"]
        return rest_heard(song)

    assert not heard([[0.0, 10.0], [10.0, 25.0]])
    assert heard([[0.0, 10.0], [10.0 + LEVEL_S, 25.0]])


def test_the_bed_alone_plays_at_rest_however_it_comes_and_goes():
    """The bass and the piano, the bed, silent over a bar the guitar plays through, which is not
    heard in half of the song: the guitar does not join them at rest, nor do the drums or the
    vocals."""
    beats = [float(t) for t in range(22)]
    low = {"drums": 3000.0, "vocals": 2000.0, "bass": 100.0, "piano": 800.0, "guitar": 1500.0}
    bare = [[10.0, 14.0]]
    unheard = {"drums": [], "vocals": [], "bass": bare, "piano": bare, "guitar": [[1.0, 10.0]]}
    song = told(beats, unheard, low, powers(beats, unheard, dict.fromkeys(low, 1.0)))
    assert list(rest_of(song)) == ["bass", "piano"]


def test_the_rest_falls_silent_only_where_no_stem_of_its_bed_is_heard():
    """The bass and the piano, the bed, each silent now and then; the guitar, heard in half of
    the song, not of it: the rest is silent where both of them are, whatever the guitar does,
    nowhere beyond the song, and not where one falls silent as the other comes in (13 s)."""
    beats = [float(t) for t in range(22)]
    low = {"drums": 3000.0, "bass": 100.0, "piano": 800.0, "guitar": 1500.0}
    unheard = {"drums": [], "bass": [[0.0, 1.5], [5.0, 8.0], [12.0, 13.0], [20.0, 25.0]],
               "piano": [[0.0, 2.0], [6.0, 7.0], [7.5, 9.0], [13.0, 14.0], [15.0, 16.0],
                         [19.0, 25.0]],
               "guitar": [[1.0, 11.0]]}  # fmt: skip
    song = told(beats, unheard, low, powers(beats, unheard, dict.fromkeys(low, 1.0)))
    assert list(rest_of(song)) == ["bass", "piano"]
    assert rest_silences(song) == [[0.0, 1.5], [6.0, 7.0], [7.5, 8.0], [20.0, 21.0]]


def test_a_song_of_beats_and_vocals_alone_has_a_bed_too():
    beats = [float(t) for t in range(22)]
    heard, register = {"drums": [], "vocals": []}, {"drums": 3000.0, "vocals": 2000.0}
    song = told(beats, heard, register, powers(beats, {}, dict.fromkeys(register, 1.0)))
    assert list(rest_of(song)) == ["vocals"]  # the lower


def test_the_analysis_brings_torch_only_as_it_runs_a_model():
    """The models bring torch, which takes seconds and much memory to load: what imports the
    analysis, the library and the sessions, does without it until a song is added. A fresh
    interpreter, as the tests have loaded it long since."""
    loads = (
        "import sys, adamus.song_analysis; "
        "print('beat_this' in sys.modules, 'torch' in sys.modules)"
    )
    run = subprocess.run([sys.executable, "-c", loads], capture_output=True, text=True, check=True)
    assert run.stdout.split() == ["False", "False"]


def test_a_stem_silent_all_along_is_not_in_the_song_one_heard_once_is():
    """Heard is UNHEARD_DB under the loudest of the song at most, however briefly: a stem of a
    single click just over it is in the song, one just under it all along is not."""
    rate = 1000
    mixture = np.ones(10 * rate)  # a stretch is LEVEL_S
    once = np.zeros(10 * rate)
    once[rate : rate + 20] = 10 ** ((-UNHEARD_DB + 0.5) / 20)  # two stretches just over
    under = np.full(10 * rate, 10 ** ((-UNHEARD_DB - 0.5) / 20))
    stems = {"under": under, "once": once, "silent": np.zeros(10 * rate), "whole": mixture}
    assert present_in(mixture, stems, rate) == ["once", "whole"]
