"""song_analysis: what is found in the sound of a song: its beats and where it can jump between
them, the pauses of its vocals, where each stem is not heard, and the part the music plays."""

import subprocess
import sys
from urllib.error import URLError

import numpy as np
import pytest
from scipy.signal import lfilter

from adamus import song_analysis
from adamus.errors import AdamusError
from adamus.song_analysis import (
    ANALYSIS_RATE,
    CONTEXT,
    FAR,
    LEVEL_S,
    REST_UNDER_DB,
    SEAM,
    THIN_BEATS,
    THIN_DB,
    UNHEARD_DB,
    Analysis,
    analyse,
    around,
    back_to_start,
    bar_place,
    beat_powers,
    decibels,
    distance,
    heard_shares,
    jumps_from,
    k_filters,
    k_weighted,
    levels,
    log_mel,
    paused,
    present_in,
    register_of,
    rest_heard,
    rest_of,
    section_starts,
    sync,
    unheard,
)
from tests.support import synthetic_songs as synthetic

TOLERANCE_S = 0.05  # how far a found beat or edge may lie from where it is


def test_each_beat_is_told_its_place_in_its_bar_from_the_downbeat_it_falls_on():
    beats = np.arange(0.0, 6.0, 0.5)
    place = bar_place(beats, np.array([1.0, 3.2, 6.0]))  # the second late, the last past the beats
    assert place.tolist() == [-1, -1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5]


def test_a_beat_is_the_median_of_its_frames_from_where_it_begins_to_where_the_next_does():
    features = np.array([[1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0]])
    assert sync(features, np.array([0, 3, 7])).tolist() == [[2.0, 25.0]]
    assert sync(features, np.array([2, 2, 9])).tolist() == [[3.0, 20.0]]  # at least a frame
    assert sync(features, np.array([2, 8, 9])).tolist() == [[20.0, 40.0]]  # past them: the last


def test_distances_are_against_the_usual_one_no_further_than_the_cap_and_none_for_no_change():
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 100.0])
    apart = distance(values[None, :])
    pairs = np.abs(values[:, None] - values[None, :])[np.triu_indices(len(values), 1)]
    assert apart is not None
    assert apart[0, 1] == pytest.approx(1 / np.median(pairs))
    assert apart[0, 5] == 3.0 and np.all(np.diag(apart) == 0)  # three times the usual: the cap
    assert distance(np.zeros((3, 5))) is None  # a stem silent throughout


def test_a_stem_silent_in_most_beats_is_still_compared_where_it_sounds():
    """Silent in 80 % of the beats, so that most pairs are alike to the last: not taken for a
    stem that never changes."""
    values = np.zeros(20)
    values[[3, 9, 15, 17]] = [1.0, 2.0, 1.0, 5.0]
    apart = distance(values[None, :])
    assert apart is not None and apart[3, 15] == 0 and apart[3, 9] > 0


def test_the_vocals_pause_at_a_beat_within_a_pause_not_where_one_ends_or_begins():
    assert paused(np.array([1.0, 2.0, 3.0, 4.0]), [[2.0, 4.0]]).tolist() == [
        False, False, True, False]  # fmt: skip


def test_beats_closer_than_a_stretch_are_one(monkeypatch):
    """Beat This! may find two beats at once: the second would last no time at all."""
    found = np.array([1.0, 1.5, 1.5 + LEVEL_S / 2, *np.arange(2.0, 8.0, 0.5)])
    monkeypatch.setattr(song_analysis, "beats_of", lambda mixture, rate: (found, found[::4]))
    analysis = analysed_song(clicks(8) + mono(8, (0, 8)), mono(8))
    assert np.all(np.diff(analysis.beats) >= LEVEL_S) and 1.5 + LEVEL_S / 2 not in analysis.beats


def test_what_lies_around_two_beats_is_their_neighbours_side_by_side_none_off_the_song():
    count = 3 * CONTEXT
    apart = np.ones((count, count))
    np.fill_diagonal(apart, 0)
    for shift in range(-CONTEXT, CONTEXT):  # beat b + k alike beat b + 4 + k around b = CONTEXT
        apart[CONTEXT + shift, 2 * CONTEXT + shift] = 0
    alike = around(apart)
    assert alike[CONTEXT, 2 * CONTEXT] == 0
    assert alike[CONTEXT + 1, 2 * CONTEXT] == 1  # not side by side
    assert np.isinf(alike[0, CONTEXT]) and np.isinf(alike[count - 1, CONTEXT])


def test_sections_begin_on_the_downbeat_where_the_song_changes_and_every_phrase_after():
    """Two sections of 64 beats, alike within, unlike each other; bars of four beats from beat
    1, so the change at beat 64 is put on the downbeat at 65; then phrases of PHRASE_BARS."""
    count = 128
    section = np.arange(count) // 64
    apart = (section[:, None] != section[None, :]).astype(float)
    place = (np.arange(count) - 1) % 4
    place[0] = -1
    starts = np.flatnonzero(section_starts(apart, place)).tolist()
    assert starts == list(range(65, count, 8 * 4))  # phrases of eight bars


def test_a_song_without_a_downbeat_has_no_sections():
    """The same two sections, but no beat is told its place in a bar: none begins one."""
    count = 128
    section = np.arange(count) // 64
    apart = (section[:, None] != section[None, :]).astype(float)
    starts = section_starts(apart, np.full(count, -1))
    assert starts.tolist() == [False] * count


def sections_of(*parts, beats_in_bar=4):
    """Where the sections and phrases of a song of 128 beats begin, its ``parts`` (beats, sound)
    each sounding alike within and unlike any other, its bars of ``beats_in_bar`` from beat 0."""
    sound = np.concatenate([np.full(beats, kind) for beats, kind in parts])
    apart = (sound[:, None] != sound[None, :]).astype(float)
    place = np.arange(len(sound)) % beats_in_bar
    return np.flatnonzero(section_starts(apart, place)).tolist()


def test_a_section_of_two_bars_begins_and_so_does_the_one_after():
    assert sections_of((64, 0), (8, 1), (56, 2)) == [64, 72, 72 + 8 * 4]


def test_four_bars_at_the_end_of_a_song_begin_a_section_where_they_begin():
    """Sixteen beats compared on either side: an outro of four bars is just long enough."""
    assert sections_of((112, 0), (16, 1)) == [112]


def test_a_change_is_put_on_a_downbeat_at_most_two_beats_away():
    """In the middle of a bar of four, it goes on the bar's first beat; in the middle of a bar of
    six, three beats from either downbeat, on none."""
    assert sections_of((66, 0), (62, 1)) == [64, 64 + 8 * 4]
    assert sections_of((63, 0), (65, 1), beats_in_bar=6) == []


def test_a_busy_section_begins_no_section_within_itself_but_where_it_turns_calm():
    """Each beat of the first half unlike the one before, as two chords alternate; the second
    half on one chord between them: a section begins where the song changes, not where its
    beats are unlike each other anyway."""
    sound = np.where(np.arange(128) < 64, np.arange(128) % 2, 0.5)
    apart = np.abs(sound[:, None] - sound[None, :])
    starts = section_starts(apart, np.arange(128) % 4)
    assert np.flatnonzero(starts).tolist() == [64, 64 + 8 * 4]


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


def drums(seconds):
    """A click every half second, with a kick drum's thump on the first of every four: bars."""
    out = clicks(seconds)
    t = np.arange(round(synthetic.THUMP_S * ANALYSIS_RATE)) / ANALYSIS_RATE
    thump = np.sin(2 * np.pi * synthetic.THUMP_HZ * t) * np.exp(-t / synthetic.THUMP_S * 4)
    for at in range(0, len(out) - len(t), 2 * ANALYSIS_RATE):
        out[at : at + len(t)] += thump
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


def test_a_song_jumps_between_its_parts_that_sound_alike_on_the_beat_of_the_bar_far_away():
    """Two parts of eight bars, A on 220 Hz and B on 247 Hz, as A B A B A B: within a part it
    can jump into another of its kind only; from one part into another where they begin."""
    bar_s = 4 * 0.5
    part_s = 8 * bar_s
    roots = [220.0, 247.0] * 3
    song = drums(6 * part_s) + chords(
        6 * part_s, *[(i * part_s, (i + 1) * part_s, root) for i, root in enumerate(roots)]
    )
    found = analysed_song(song, mono(6 * part_s))
    beats = np.array(found.beats)
    part = (beats // part_s).astype(int)  # which of the six parts each beat is in
    begins = np.abs(beats - np.round(beats / part_s) * part_s) < TOLERANCE_S  # a part
    assert found.jumps
    for a, b, kept in found.jumps:
        apart = (beats[b] - beats[a + 1]) / bar_s  # in bars: whole ones, the same beat of a bar
        assert abs(apart - round(apart)) * bar_s < TOLERANCE_S and abs(b - (a + 1)) >= FAR
        assert kept == 1  # the vocals never sing
        assert roots[part[a + 1]] == roots[part[b]] or (begins[a + 1] and begins[b])
    assert any(roots[part[a + 1]] != roots[part[b]] for a, b, _ in found.jumps)  # a cut too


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


def test_the_level_of_each_whole_stretch_is_its_power_in_decibels():
    mono = np.concatenate([np.full(50, 0.5), np.zeros(50), np.full(10, 1.0)])
    assert levels(mono, 50) == pytest.approx([20 * np.log10(0.5), decibels(np.zeros(1))[0]])


def test_heard_shares_are_of_the_song_from_its_first_beat_to_its_last():
    unheard = {"piano": [[0.0, 3.0], [9.0, 13.0]], "bass": [], "drums": [[5.0, 5.5], [11.5, 12.0]]}
    song = Analysis([1.0, 3.0, 5.0, 11.0], [], [], [], unheard, {}, {})
    shares = {"piano": pytest.approx(0.6), "bass": 1.0, "drums": pytest.approx(0.95)}
    assert heard_shares(song) == shares  # not where the drums rest after the last beat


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
    loud = Analysis(beats, [[19, 1, 1]], [], [], unheard, register,
                    powers(beats, {}, {"drums": 1.0, "bass": 1.0, "piano": 2.0}))  # fmt: skip
    gains = rest_of(loud).gains  # 3 of 4: 1.2 dB under, so 2.8 dB quieter
    assert gains == pytest.approx(dict.fromkeys(["bass", "piano"], np.sqrt(4 / 3 * 10**-0.4)))
    assert REST_UNDER_DB == 4.0
    quiet = Analysis(beats, [[19, 1, 1]], [], [], unheard, register,
                     powers(beats, {}, {"drums": 9.0, "bass": 0.5, "piano": 0.5}))  # fmt: skip
    assert rest_of(quiet).gains == {"bass": 1.0, "piano": 1.0}  # 10 dB under: as in focus


def test_how_loud_a_stem_is_counts_each_beat_for_as_long_as_it_lasts():
    """Twenty beats of half a second, then ten of a second: the drums play in the first half of
    the song only, half as loud on the whole as the bass or the piano, so that the bed, those
    two, is 1.8 dB under the whole song and plays 2.2 dB quieter at rest."""
    beats = [float(t) for t in (*np.arange(0.0, 10.0, 0.5), *np.arange(10.0, 21.0))]
    register = {"drums": 3000.0, "bass": 100.0, "piano": 800.0}
    power = {"drums": [1.0] * 20 + [0.0] * 10, "bass": [0.5] * 30, "piano": [0.5] * 30}
    unheard = {name: [] for name in register}
    song = Analysis(beats, [[28, 1, 1]], [], [], unheard, register, power)
    gains = rest_of(song).gains
    assert gains == pytest.approx(dict.fromkeys(["bass", "piano"], np.sqrt(1.5 * 10**-0.4)))


def test_a_stem_quieter_than_80_db_sounds_as_silent_as_any():
    """Its spectrum against a power of 1 in a band, a stem 80.5 dB under it at its loudest is
    told apart from silence no more; one 79.5 dB under is."""
    t = np.arange(2 * ANALYSIS_RATE) / ANALYSIS_RATE
    tone = np.sin(2 * np.pi * 1000.0 * t)
    loudest_db = log_mel(tone, ANALYSIS_RATE).max()
    silence = log_mel(np.zeros_like(tone), ANALYSIS_RATE)

    def spectrum(under_db):
        return log_mel(tone * 10 ** ((-under_db - loudest_db) / 20), ANALYSIS_RATE)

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


@pytest.mark.parametrize(("count", "refused"), [(9, True), (10, False)])
def test_a_song_of_fewer_beats_than_one_with_all_around_it_and_one_more_is_refused(
    monkeypatch, count, refused
):
    """Four beats on either side of a jump that must sound alike, the beat itself and one to
    follow: ten."""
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
    has ended is not."""
    stretch = round(LEVEL_S * ANALYSIS_RATE)
    song = np.zeros(8 * ANALYSIS_RATE)
    song[100 * stretch : 700 * stretch] = mono(8, (0, 8))[: 600 * stretch]
    start_s, end_s = 100 * LEVEL_S, 700 * LEVEL_S
    sounding = start_s + np.arange(12) * 0.5
    last = end_s + last_s * LEVEL_S
    found = np.array([start_s - 0.5, *sounding, last])
    monkeypatch.setattr(song_analysis, "beats_of", lambda mixture, rate: (found, found[::4]))
    expected = [*sounding, last] if kept else list(sounding)
    assert analysed_song(song, song).beats == pytest.approx(expected)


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


def jumps(count=40, alike=None, voice=None, place=None, starts=None, silent=None):
    """The jumps of a song of ``count`` beats, every two of them as alike as ``alike`` says (by
    default unlike), its bars of four beats from the first, none a section start, its vocals
    never pausing."""
    unlike = np.full((count, count), 1.0)
    return jumps_from(
        unlike if alike is None else alike,
        voice,
        np.arange(count) % 4 if place is None else place,
        np.zeros(count, dtype=bool) if starts is None else starts,
        np.zeros(count, dtype=bool) if silent is None else silent,
    )


def alike_at(count, *pairs):
    alike = np.full((count, count), 1.0)
    for x, y in pairs:
        alike[x, y] = alike[y, x] = SEAM
    return alike


def test_a_seam_joins_beats_alike_on_the_same_beat_of_their_bars_far_enough_apart():
    """Beat 20 alike beat 4 (both first of their bars), 21 alike 4 (not), 10 alike 4 (near)."""
    found = jumps(alike=alike_at(40, (20, 4), (21, 4), (10, 4)))
    assert sorted((a, b) for a, b, _ in found) == [(3, 20), (19, 4)]  # b in place of a + 1


def test_no_jump_leaves_from_before_the_first_beat():
    assert jumps(alike=alike_at(40, (0, 20))) == [[19, 0, 1]]


def test_a_cut_joins_any_two_starts_of_sections_or_phrases_however_unlike():
    starts = np.zeros(40, dtype=bool)
    starts[[4, 24]] = True
    assert sorted(tuple(j) for j in jumps(starts=starts)) == [(3, 24, 1), (23, 4, 1)]


def test_the_vocals_go_on_through_a_jump_where_they_pause_or_sound_alike_on_both_sides():
    alike = alike_at(40, (20, 4), (36, 8))
    voice = np.full((40, 40), 1.0)
    voice[20, 4] = voice[4, 20] = SEAM  # the vocals of 20 and 4 sound alike too
    silent = np.zeros(40, dtype=bool)
    silent[[8, 36]] = True  # paused at 8 and 36
    kept = {(a, b): k for a, b, k in jumps(alike=alike, voice=voice, silent=silent)}
    assert kept == {(3, 20): 1, (19, 4): 1, (7, 36): 1, (35, 8): 1}
    silent[36] = False
    kept = {(a, b): k for a, b, k in jumps(alike=alike, voice=voice, silent=silent)}
    assert kept[(7, 36)] == 0 and kept[(35, 8)] == 0  # it would cut them, or bring them in
    assert all(k == 1 for _, _, k in jumps(alike=alike, voice=None))  # vocals that never sing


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


def test_the_music_plays_the_largest_part_its_bed_carries_that_leads_back_into_itself():
    """Twenty beats; the bass and the other instruments (its bed, which carries the rest) silent
    over beats 4 to 6, where the drums play on; a jump from 3 to 7 goes round them, and one from
    19 back to 1."""
    beats = [float(t) for t in range(22)]
    heard = {"drums": [], "vocals": []}
    bare = [[4.0, 7.0]]
    low = {"drums": 3000.0, "vocals": 2000.0, "bass": 100.0, "other": 500.0}
    song = Analysis(
        beats,
        [[3, 7, 1], [19, 1, 1]],
        [],
        [],
        {**heard, "bass": bare, "other": bare},
        low,
        powers(beats, {"bass": bare, "other": bare}, dict.fromkeys(low, 1.0)),
    )
    assert list(rest_of(song).gains) == ["bass", "other"]
    assert rest_of(song).part.tolist() == [1, 2, 3, *range(7, 20)]
    unplayable = "^no part of the song that its rest carries leads back into itself: it would end$"
    with pytest.raises(AdamusError, match=unplayable):  # nothing leads back
        rest_of(Analysis(beats, [], [], [], {"other": []}, low, powers(beats, {}, {"other": 1.0})))


def test_as_the_last_resort_a_song_that_never_leads_back_plays_on_from_its_first_beat():
    """Its other instruments glide from 200 Hz to 4 kHz: no beat sounds like another, nor is
    there a section to cut to; from its last beat it goes on from its first, the vocals out."""
    t = np.arange(8 * ANALYSIS_RATE) / ANALYSIS_RATE
    glide = np.sin(2 * np.pi * (200 * t + (4000 - 200) / 16 * t**2))
    song = analyse(clicks(8) + glide, {"drums": clicks(8), "other": glide})
    last = len(song.beats) - 2
    assert song.jumps == [[last, 0, 0]]
    assert rest_of(song).part.tolist() == list(range(last + 1))


def test_as_the_last_resort_a_song_that_fades_out_plays_on_from_before_its_fade():
    """The same glide, its last three seconds 30 dB under: the cut is from where it fades, within
    a bar (THIN_BEATS), not from its end."""
    t = np.arange(8 * ANALYSIS_RATE) / ANALYSIS_RATE
    faded = np.where(t < 5, 1, 0.03)
    glide = np.sin(2 * np.pi * (200 * t + (4000 - 200) / 16 * t**2)) * faded
    song = analyse(clicks(8) * faded + glide, {"drums": clicks(8), "other": glide})
    ((last, first, kept),) = song.jumps
    assert kept == 0 and song.beats[first] < 1.0 and 4.0 < song.beats[last + 1] <= 6.0
    assert song.beats[-1] >= 7.0  # where it ends, faded


def test_as_the_last_resort_the_longest_run_where_the_song_sounds_whole_plays_on():
    """From its last beat back to its first; a run of two beats will do, one of one will not."""
    whole = np.array([True, True, True, False, False, True, True])
    assert back_to_start(whole) == [[2, 0, 0]]
    assert back_to_start(np.array([False, True, True, False])) == [[2, 1, 0]]
    assert back_to_start(np.array([False, True, False])) == []
    assert back_to_start(np.array([False, False])) == []


def test_beats_where_most_of_the_bed_falls_silent_are_never_played():
    """The bass, four times as loud as the piano, silent over a bar, beats 10 to 13: over the bar
    around beat 12 the bed is 7 dB under its usual, and the part breaks there; a jump from 9 to
    14 goes round it. A beat or two of the bass resting break nothing."""
    beats = [float(t) for t in range(22)]
    low = {"drums": 3000.0, "bass": 100.0, "piano": 800.0}
    unheard = {"drums": [], "bass": [[10.0, 14.0]], "piano": []}
    power = powers(beats, unheard, {"drums": 1.0, "bass": 0.4, "piano": 0.1})
    song = Analysis(beats, [[9, 14, 1], [19, 1, 1]], [], [], unheard, low, power)
    assert rest_of(song).part.tolist() == [*range(1, 10), *range(14, 20)]
    assert (THIN_DB, THIN_BEATS) == (6.0, 4)
    resting = powers(beats, {"bass": [[10.0, 12.0]]}, {"drums": 1.0, "bass": 0.4, "piano": 0.1})
    song = Analysis(beats, [[19, 1, 1]], [], [], unheard, low, resting)
    assert rest_of(song).part.tolist() == list(range(1, 20))


def test_no_jump_leads_into_or_out_of_beats_where_the_bed_falls_silent():
    """The bed silent over beats 4 to 6, its bar dropping under its usual in 5 and 6, and a jump
    from 3 to 7 round them: one from 3 into 5 and one from 5 on to 7 would lead through 5;
    neither is taken."""
    beats = [float(t) for t in range(22)]
    bare = [[4.0, 7.0]]
    low = {"drums": 3000.0, "bass": 100.0, "other": 500.0}
    unheard = {"drums": [], "bass": bare, "other": bare}
    power = powers(beats, unheard, dict.fromkeys(low, 1.0))
    jumps = [[3, 7, 1], [3, 5, 1], [5, 7, 1], [19, 1, 1]]
    song = Analysis(beats, jumps, [], [], unheard, low, power)
    assert rest_of(song).part.tolist() == [1, 2, 3, *range(7, 20)]


def test_two_beats_that_lead_into_each_other_are_a_part_to_play():
    beats = [float(t) for t in range(22)]
    power = powers(beats, {}, {"bass": 1.0})
    song = Analysis(beats, [[5, 4, 1]], [], [], {"bass": []}, {"bass": 100.0}, power)
    assert rest_of(song).part.tolist() == [4, 5]


def test_a_bed_heard_in_less_than_half_the_song_is_heard_only_where_it_sounds():
    """Against its usual power where it sounds at all, not in the beats where it is silent."""
    beats = [float(t) for t in range(22)]
    power = powers(beats, {"bass": [[8.0, 21.0]]}, {"bass": 1.0})
    heard = rest_heard(Analysis(beats, [], [], [], {}, {}, power), ["bass"])
    assert heard.tolist() == [True] * 9 + [False] * 12  # the last over the bar around it


def test_a_bed_silent_all_along_is_heard_in_no_beat():
    beats = [float(t) for t in range(10)]
    power = powers(beats, {"bass": [[0.0, 9.0]]}, {"drums": 1.0, "bass": 0.4})
    song = Analysis(beats, [], [], [], {}, {"drums": 3000.0, "bass": 100.0}, power)
    assert rest_heard(song, ["bass"]).tolist() == [False] * (len(beats) - 1)


def test_a_bed_that_cannot_carry_a_part_on_its_own_is_joined_by_the_next_stem_ranked():
    """The bass and the piano, its bed, are silent over beats 10 and 11, which nothing jumps
    round: what they carry does not lead back into itself; the guitar joins them."""
    beats = [float(t) for t in range(22)]
    low = {"drums": 3000.0, "vocals": 2000.0, "bass": 100.0, "piano": 800.0, "guitar": 1500.0}
    bare = [[10.0, 12.0]]
    unheard = {"drums": [], "vocals": [], "bass": bare, "piano": bare, "guitar": []}
    song = Analysis(
        beats, [[19, 1, 1]], [], [], unheard, low, powers(beats, unheard, dict.fromkeys(low, 1.0))
    )
    assert list(rest_of(song).gains) == ["bass", "piano", "guitar"]
    assert rest_of(song).part.tolist() == list(range(1, 20))


def test_the_drums_or_vocals_join_the_bed_only_where_nothing_else_lets_a_part_loop():
    """The bass and the piano silent over a bar that nothing jumps round: with a guitar heard all
    along it joins them; without one, the vocals do, the lower of the drums and the vocals: the
    last resort."""
    beats = [float(t) for t in range(22)]
    bare = [[10.0, 14.0]]
    low = {"drums": 3000.0, "vocals": 2000.0, "bass": 100.0, "piano": 800.0, "guitar": 2500.0}
    unheard = {"drums": [], "vocals": [], "bass": bare, "piano": bare, "guitar": []}

    def song(names):
        heard = {name: unheard[name] for name in names}
        power = powers(beats, heard, dict.fromkeys(names, 1.0))
        return Analysis(beats, [[19, 1, 1]], [], [], heard, {n: low[n] for n in names}, power)

    assert list(rest_of(song(low)).gains) == ["bass", "piano", "guitar"]
    without = [name for name in low if name != "guitar"]
    assert list(rest_of(song(without)).gains) == ["bass", "piano", "vocals"]


def test_a_song_of_beats_and_vocals_alone_has_a_bed_too():
    beats = [float(t) for t in range(22)]
    heard, register = {"drums": [], "vocals": []}, {"drums": 3000.0, "vocals": 2000.0}
    song = Analysis(
        beats,
        [[19, 1, 1]],
        [],
        [],
        heard,
        register,
        powers(beats, {}, dict.fromkeys(register, 1.0)),
    )
    assert list(rest_of(song).gains) == ["vocals"]  # the lower


def test_without_the_internet_the_model_that_finds_the_beats_says_what_it_needs(monkeypatch):
    def offline(**_):
        raise URLError("no connection")

    song_analysis.tracker.cache_clear()
    monkeypatch.setattr("beat_this.inference.Audio2Beats", offline)
    told = (
        "^the model that finds the beats of a song could not be downloaded; the first song is "
        "added with the Mac connected to the internet: <urlopen error no connection>$"
    )
    with pytest.raises(AdamusError, match=told):
        song_analysis.tracker()
    song_analysis.tracker.cache_clear()  # the real one again for the tests after


def test_the_analysis_brings_torch_only_as_it_finds_the_beats():
    """Beat This! brings torch, which takes seconds and much memory to load: what imports the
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
