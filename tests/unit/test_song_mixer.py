"""song_mixer: which stems of a song are heard when, how they come and go, and how the song
goes on through its jumps.

The song of these tests is 20 s at RATE, its beats every half second from START_S to END_S,
where it sounds, in bars of four, its vocals pausing where PAUSES says. It is mapped to play
straight on (bar_songs.played_straight): at rest as in focus, and after its last beat back to its
first; the tests of where the music goes take ONE_RIFF (bar_songs), as test_conductor does. Each
stem is a constant LEVEL, nothing where it is not heard, and the music is played once per stem with
that stem alone on the left, so that the output there is that stem's gain; the music does not step
back at rest (Unaffected) but where a test says so.
"""

from dataclasses import replace

import numpy as np
import pytest

from adamus import constants as c
from adamus.realtime import song_mixer
from adamus.realtime.makeup import NO_MAKEUP
from adamus.realtime.rest_effects import RestEffects
from adamus.realtime.song_mixer import (
    JUMP_FADE_S,
    LEAD_S,
    LINE_END_LEAST_S,
    LINE_WAIT_S,
    MAX_WAIT_S,
    NEAR_END_S,
    NEAR_STOP_S,
    OUT_WAIT_S,
    RISE_S,
    SET_IN_S,
    SLOW_FADE_S,
    STOP_TIME_S,
    VOCAL_FADE_S,
    Decision,
    Mixer,
    Move,
    Share,
    VocalMove,
)
from adamus.session_format import (
    INSTRUMENTS_CHANGE,
    JUMP,
    METER,
    METER_HZ,
    START,
    SWITCH,
    VOCALS_CHANGE,
)
from adamus.song_analysis import BREATH_S, FAR_UNDER_DB, Analysis, rest_of
from adamus.song_form import BAR_BEATS
from adamus.song_library import CHANNELS, FULL_SCALE
from adamus.song_map import BREAK_S
from tests.support import bar_songs
from tests.support.bar_songs import ONE_RIFF, played_straight
from tests.support.synthetic_songs import STEMS

RATE = 1000
SECONDS = 20.0
BEAT_S = 0.5
START_S, END_S = 1.0, 19.0
BEATS = np.arange(START_S, END_S + BEAT_S / 2, BEAT_S).tolist()
PAUSES = [[0.0, 1.0], [3.0, 4.0], [12.0, 13.0], [19.0, 20.0]]
LEVEL = FULL_SCALE // 2
# How high each stem sounds (Hz): the bass and the other instruments, and the piano, low enough
# to be the bed with the bass; the guitar not.
REGISTER = {"drums": 3000.0, "bass": 100.0, "other": 500.0, "piano": 800.0, "guitar": 2000.0,
            "vocals": 2000.0}  # fmt: skip
# How loud each sounds: the drums and the vocals loud over the rest, which plays at full, alone:
# 6.4 dB under the song, between REST_UNDER_DB and FAR_UNDER_DB
POWER = {"drums": 1.0, "vocals": 1.0, "bass": 0.3, "other": 0.3, "piano": 0.3, "guitar": 0.3}


class Unaffected(RestEffects):
    """Changes nothing at rest: the output is the gains of the stems, as they are."""

    def __init__(self) -> None:
        super().__init__(RATE, 1, NO_MAKEUP)

    def hear_ahead(self, coming: np.ndarray) -> None:
        assert coming.shape[1] == self.ahead > 0

    def apply(
        self, sound: np.ndarray, coming: np.ndarray, gains: np.ndarray, direct: np.ndarray
    ) -> np.ndarray:
        return sound


def frame(seconds: float) -> int:
    return round(seconds * RATE)


def analysis(
    beats=BEATS, pauses=PAUSES, unheard=None, names=STEMS, power=POWER, gaps=None, line_ends=()
):
    """The song of these tests; its vocals stop between words only where they pause, unless
    ``gaps`` says where, and no end of a line is found in them, unless ``line_ends`` tells some."""
    return Analysis(
        beats=beats, downbeats=list(range(0, len(beats) - 1, BAR_BEATS)), pauses=pauses,
        gaps=pauses if gaps is None else gaps, line_ends=list(line_ends),
        unheard={name: (unheard or {}).get(name, []) for name in names},
        register={name: REGISTER[name] for name in names},
        power=beat_power(beats, unheard or {}, names, power), timbre={}, level={}, chroma=[],
    )  # fmt: skip


def beat_power(beats, unheard, names, power):
    """The power of each stem in each beat: as POWER says, nothing where it is not heard."""
    begins, ends = np.array(beats[:-1]), np.array(beats[1:])
    found = {}
    for name in names:
        quiet = np.zeros(len(begins), dtype=bool)
        for start, end in unheard.get(name, []):
            quiet |= (start <= begins) & (ends <= end)
        found[name] = np.where(quiet, 0.0, power[name]).tolist()
    return found


def stems_of(sounding=STEMS, level=LEVEL, names=STEMS, silent=None):
    """The stems at ``level``, those ``sounding`` on both sides, the others on the right alone,
    which the tests do not listen to; ``silent`` says where a stem does not sound."""
    stems = {name: np.full((frame(SECONDS), 2), (level if name in sounding else 0, level),
                           dtype=np.int16) for name in names}  # fmt: skip
    for name, stretches in (silent or {}).items():
        for a, b in stretches:
            stems[name][frame(a) : frame(b)] = 0
    return stems


def mixer(sounding=STEMS, **given):
    level = given.pop("level", LEVEL)
    silent = {**given.get("unheard", {}), **given.pop("silent", {})}
    rest_effects = given.pop("rest_effects", Unaffected())
    start = given.pop("start", 0)
    names = given.get("names", STEMS)
    stems = stems_of(sounding, level, names, silent)
    song = analysis(**given)
    return Mixer(stems, RATE, song, rest_effects, played_straight(song, start))


def play(music, seconds, states=()):
    """Render ``seconds`` of output in blocks of one frame, told each (at_s, state) of
    ``states`` as it comes to it."""
    out, told = [], list(states)
    for done in range(frame(seconds)):
        while told and told[0][0] <= done / RATE:
            music.want(told.pop(0)[1])
        out.append(music.render(1)[0, 0])
    return np.array(out)


def gains(seconds, states=(), names=STEMS, **given):
    """The gain of each stem over ``seconds`` of output."""
    return {name: play(mixer((name,), names=names, **given), seconds, states) * FULL_SCALE / LEVEL
            for name in names}  # fmt: skip


def vocals(seconds, states=(), **given):
    """The gain of the vocals over ``seconds`` of output."""
    return play(mixer(("vocals",), **given), seconds, states) * FULL_SCALE / LEVEL


def beats_with(beat_s):
    """The beats of the song with the one nearest ``beat_s`` moved there."""
    beats = list(BEATS)
    beats[int(np.argmin(np.abs(np.array(BEATS) - beat_s)))] = beat_s
    return beats


def at(gains_of, seconds):
    return {name: round(float(g[frame(seconds)]), 2) for name, g in gains_of.items()}


def decisions_of(music):
    found = []
    while not music.decisions.empty():
        found.append(music.decisions.get())
    return found


def decisions(states, seconds, **given):
    music = mixer(**given)
    play(music, seconds, states)
    return decisions_of(music)


JUMP_AT = END_S - START_S  # in the output, the jump after the song's last beat to its first
LATE_S = 0.02


def holed():
    """ONE_RIFF (bar_songs) and its map, its bed not heard at rest in bars 10 and 11."""
    song = bar_songs.told(ONE_RIFF)
    heard = [bar not in (10, 11) for bar in range(len(ONE_RIFF))]
    return song, bar_songs.mapped(song, bed_heard=heard)


REST_GAINS = {"drums": 0.0, "bass": 1.0, "other": 1.0, "vocals": 0.0}  # its bed alone
BEFORE_LINE_S = LEAD_S + VOCAL_FADE_S  # the vocals begin to come in this long before a line
# In focus from the first beat, the vocals are in by here, in the output: LEAD_S before their line
# at 4 s of the song, where the pause from 3 s ends.
IN_BY = 4.0 - START_S - LEAD_S


def test_a_bed_too_loud_against_the_song_plays_quieter_at_rest():
    """All four as loud: the bass and the other are half the song, 3 dB under it, not 4."""
    heard = gains(3.0, [(1.2, c.FOCUS)], power=dict.fromkeys(POWER, 1.0))
    quieter = np.sqrt(2 * 10**-0.4)
    assert at(heard, 1.3) == pytest.approx({"drums": 0.0, "bass": quieter, "other": quieter,
                                            "vocals": 0.0}, abs=0.01)  # fmt: skip
    assert at(heard, 2.5)["bass"] == 1.0  # all of it in focus


def test_the_music_starts_at_the_first_beat_of_the_song_with_the_stems_of_rest():
    assert at(gains(RISE_S + 0.1), RISE_S) == REST_GAINS
    started = decisions([], 0.1)
    assert [(d.kind, d.state, d.song_s) for d in started] == [(START, c.REST, START_S)]


def test_the_music_begins_from_silence_rising_to_where_it_plays_at_rest():
    bass = gains(2.0)["bass"]
    assert bass[0] == 0.0 and np.all(np.diff(bass[: frame(RISE_S)]) > 0)
    assert bass[frame(RISE_S / 2)] == pytest.approx(0.5, abs=0.01)
    assert np.all(bass[frame(RISE_S) :] == 1.0)


def test_a_switch_to_focus_brings_the_instruments_in_from_the_next_beat_over_two():
    heard = gains(3.0, [(1.2, c.FOCUS)])  # told at 2.2 s of the song; its next beat at 2.5 s
    assert at(heard, 1.49) == REST_GAINS  # not before the beat
    for at_s, gain in ((1.6, 0.024), (1.75, 0.146), (2.0, 0.5), (2.25, 0.854)):
        assert at(heard, at_s)["drums"] == pytest.approx(gain, abs=0.01)  # on a raised cosine
    assert {name: at(heard, 2.5)[name] for name in ("drums", "bass", "other")} == {
        "drums": 1.0, "bass": 1.0, "other": 1.0}  # fmt: skip
    switch = decisions([(1.2, c.FOCUS)], 2.0)[1]
    assert switch == Decision(SWITCH, c.FOCUS, 2.5)  # at the beat after it was told, 1.5 s in


def test_what_comes_in_rises_gently_from_wherever_it_is_and_exactly_to_where_it_goes():
    rising = Move(begin=10, length=100, start=0.3, end=1.0)
    assert rising.at(0) == rising.at(10) == pytest.approx(0.3)
    assert rising.at(15) < 0.31 and rising.at(105) > 0.99
    assert rising.at(60) == pytest.approx(0.65)
    assert rising.at(110) == rising.at(500) == 1.0


def test_the_instruments_come_in_over_the_next_two_beats_however_long_they_are():
    beats = [1.0, 1.5, 2.3, 2.8, *np.arange(3.3, END_S, BEAT_S)]  # a beat of 0.8 s from 1.5 s
    drums = gains(2.0, [(0.2, c.FOCUS)], beats=beats)["drums"]
    assert drums[frame(0.5 + 0.65)] == pytest.approx(0.5, abs=0.01)  # halfway through them
    assert drums[frame(1.8) - 1] < 1.0 and drums[frame(1.8)] == 1.0


def test_the_instruments_move_over_a_beat_longer_than_the_slow_fade_seconds_on():
    beats = [beat for beat in BEATS if not 9.0 < beat < 12.0]  # one of 3 s from 9 s of the song
    drums = gains(12.0, [(7.7, c.FOCUS)], beats=beats)["drums"]
    assert drums[frame(8.0 + 1.75)] == pytest.approx(0.5, abs=0.01)  # halfway through both
    assert drums[frame(8.0) - 1] == 0.0 and drums[frame(11.5)] == 1.0


def test_at_a_switch_to_focus_the_vocals_come_in_with_the_instruments_over_its_beat():
    """Focus at the beat at 1.5 s of the song, within a line: the vocals come in from that beat on
    as the instruments do, not waiting for the line at 4 s (the owner, 2026-12-08)."""
    heard = gains(2.0, [(0.2, c.FOCUS)])
    assert np.array_equal(heard["vocals"], heard["drums"])
    change = decisions([(0.2, c.FOCUS)], 2.0)[2]
    assert change == Decision(VOCALS_CHANGE, c.FOCUS, 1.5)


def test_going_to_rest_the_vocals_sing_on_to_their_next_pause():
    states = [(0.2, c.FOCUS), (8.7, c.REST)]  # rest at the beat at 10 s of the song; a pause at 12
    assert 12.0 - 10.0 <= OUT_WAIT_S
    vocals = gains(12.0, states)["vocals"]
    assert np.all(vocals[frame(8.0) : frame(11.0)] == 1.0)  # the phrase is not cut
    assert vocals[frame(11.0 + VOCAL_FADE_S)] == 0.0


def test_going_to_rest_the_vocals_sing_on_to_a_pause_exactly_as_far_as_their_wait():
    states = [(0.2, c.FOCUS), (7.7, c.REST)]  # rest at the beat at 9 s of the song; a pause at 12
    assert 12.0 - 9.0 == OUT_WAIT_S
    sung = vocals(12.0, states)
    assert np.all(sung[frame(8.0) : frame(11.0)] == 1.0) and sung[frame(11.0 + VOCAL_FADE_S)] == 0


def test_going_to_rest_the_vocals_finish_a_line_ending_soon_and_fade_through_a_longer_one():
    """A line cut off at a breath within it, or sung on for seconds, was heard as a fault
    (2026-12-01): rest at the beat at 9.5 s of the song, the line ends 2.5 s on, at 12 s: sung
    to its end; at the beat at 5.5 s, 6.5 s before, they fade from there, not out at a breath
    between words at 6 s."""
    assert 12.0 - 9.5 <= OUT_WAIT_S < 12.0 - 5.5
    gaps = [*PAUSES, [6.0, 6.3]]
    sung = gains(12.0, [(0.2, c.FOCUS), (8.2, c.REST)], gaps=gaps)["vocals"]
    assert np.all(sung[frame(IN_BY) : frame(11.0)] == 1.0) and sung[frame(11.0 + VOCAL_FADE_S)] == 0
    faded = gains(12.0, [(0.2, c.FOCUS), (4.2, c.REST)], gaps=gaps)["vocals"]
    assert 0.5 < faded[frame(5.0 + VOCAL_FADE_S)] < 1.0  # fading through the breath
    assert faded[frame(4.5 + SLOW_FADE_S)] == 0.0


TO_REST_AT_5_5 = [(0.2, c.FOCUS), (4.2, c.REST)]  # rest at the beat at 5.5 s of the song
FADED_BY = 5.5 + SLOW_FADE_S - START_S  # with no pause near, the vocals are out by here


def silent_rest(begin, end):
    """Where the bed of the song (the bass and the other) is not heard."""
    return {"bass": [[begin, end]], "other": [[begin, end]]}


@pytest.mark.parametrize("silent_s", [0.5, 1.0])
@pytest.mark.parametrize(("begin", "carried"), [(6.5, True), (7.4, True), (7.6, False)])
def test_going_to_rest_with_no_pause_near_the_vocals_sing_through_a_stop_of_the_rest(
    begin, carried, silent_s
):
    """Rest at the beat at 5.5 s, no pause within OUT_WAIT_S: they would be out by 7.5 s. Where the
    rest stops before then, for a second as Winner's at 0:54.9 or for half as Scream & Shout's at
    2:56.6, they sing through it and fade from its end: music gone silent just after the switch was
    heard as cut off (2026-12-05, 2026-12-25). A later stop changes nothing: led on to it with no
    end of a line known, they sang a new one (If You Want Blood at 3:18, 2026-12-26)."""
    pauses = [PAUSES[0], PAUSES[1]]
    sung = vocals(11.5, TO_REST_AT_5_5, unheard=silent_rest(begin, begin + silent_s), pauses=pauses)
    if carried:
        after = begin + silent_s - START_S
        assert np.all(sung[frame(4.5) : frame(after) + 1] == 1.0)
        assert sung[frame(after + SLOW_FADE_S / 2)] == pytest.approx(np.sqrt(0.5), abs=0.01)
        assert sung[frame(after + SLOW_FADE_S) - 1] > 0.0 == sung[frame(after + SLOW_FADE_S)]
    else:
        assert np.array_equal(sung, vocals(11.5, TO_REST_AT_5_5, pauses=pauses))


@pytest.mark.parametrize(("begin", "carried"), [(7.8, True), (7.9, False)])
def test_going_to_rest_the_vocals_sing_through_a_stop_soon_after_the_end_of_their_line(
    begin, carried
):
    """They would be out by 6.6 s, just after the line that ends at 6.5 s: they sing on through a
    stop of the rest heard within NEAR_STOP_S of it, and are out before a later one."""
    assert (begin < 6.6 + NEAR_STOP_S) == carried
    ends = [[6.5, 7.0]]
    stop = silent_rest(begin, begin + 0.5)
    sung = vocals(11.0, TO_REST_AT_5_5, unheard=stop, line_ends=ends, pauses=PAUSES[:2])
    if carried:
        assert np.all(sung[frame(4.5) : frame(begin + 0.5 - START_S)] == 1.0)
    else:
        without = vocals(11.0, TO_REST_AT_5_5, line_ends=ends, pauses=PAUSES[:2])
        assert np.array_equal(sung, without)


@pytest.mark.parametrize(
    ("end", "breath", "out"),
    [
        (7.3, None, 7.3),  # the line ends in the stop, before its end
        (6.7, None, 6.7),
        (6.6, None, None),  # too long before its end: they sing on
        (7.3, [6.8, 7.1], 6.8),  # a breath is quieter than the end of a line without one
    ],
)
def test_going_to_rest_the_vocals_led_through_a_stop_end_with_a_line_that_ends_near_its_end(
    end, breath, out
):
    """The rest stops from 6 s to 7.5 s: they are out as a line ends NEAR_END_S before its end at
    most, over VOCAL_FADE_S, and do not sing the next one, which ends at 9 s (picked blind, Beat It
    at 3:51 and #thatPOWER at 2:45, 2026-12-26)."""
    assert 7.5 - 6.7 <= NEAR_END_S < 7.5 - 6.6
    sung = vocals(
        9.0, TO_REST_AT_5_5, unheard=silent_rest(6.0, 7.5), line_ends=[[end, 7.6], [9.0, 9.3]],
        silent={"vocals": [breath] if breath else []}, pauses=PAUSES[:2],
    )  # fmt: skip
    if out is None:
        assert np.all(sung[frame(4.5) : frame(7.5 - START_S)] == 1.0)
        assert sung[frame(9.1 - START_S)] == 0.0
    else:
        out_by = frame(out - START_S)
        assert sung[out_by - frame(0.05)] == 1.0
        assert np.all(sung[out_by + frame(VOCAL_FADE_S + 0.05) :] == 0.0)


def test_going_to_rest_the_vocals_led_through_a_stop_are_not_cut_where_the_next_line_follows():
    """The rest stops from 6 s to 7.5 s, the next line begins 10 ms after one ends at 7 s: they are
    out before it over as long as ever."""
    sung = vocals(
        9.0, TO_REST_AT_5_5, unheard=silent_rest(6.0, 7.5), line_ends=[[7.0, 7.01]],
        pauses=PAUSES[:2],
    )  # fmt: skip
    out = frame(7.01 - START_S)
    assert sung[out - frame(VOCAL_FADE_S)] == 1.0 and np.all(sung[out:] == 0.0)
    assert sung[out - frame(VOCAL_FADE_S / 2)] == pytest.approx(np.sqrt(0.5), abs=0.01)


def test_going_to_rest_the_vocals_sing_through_a_stop_only_where_the_whole_bed_makes_it():
    """The bass, the most of the bed, silent from 6.5 s to 7.5 s, the other playing on."""
    bass = {"bass": [[6.5, 7.5]]}
    assert np.array_equal(vocals(9.0, TO_REST_AT_5_5, silent=bass), vocals(9.0, TO_REST_AT_5_5))


def test_the_rest_stops_as_loud_as_its_stems_play_in_it():
    """The bass and the other silent from 6.5 s to 7.5 s, the drums, joining them at rest so quiet
    that they lie 26 dB under them, playing on: a stop, which it would not be with loud drums."""
    joined = 0.1  # the gain of the drums
    far = 10 ** (-FAR_UNDER_DB / 10)
    each = (2 * far - joined**2) / (2 - 2 * far)  # the power of the bass and of the other
    power = {**POWER, "bass": each, "other": each}
    assert rest_of(analysis(power=power)) == pytest.approx({"bass": 1, "other": 1, "drums": joined})
    sung = vocals(9.0, TO_REST_AT_5_5, silent=silent_rest(6.5, 7.5), power=power)
    assert sung[frame(7.5 - START_S)] == 1.0


def test_going_to_rest_the_vocals_go_out_after_a_stop_as_late_as_one_may_end():
    """A line ending 3 s after the switch at 2.5 s, a stop-time begun 1.2 s after it that lasts
    3.9 s, and the pause 2.9 s after that: seen at the switch, though 11.1 s ahead."""
    ends = [[5.5, 5.8]]
    stops = {name: [[6.8, 8.7], [8.9, 10.7]] for name in ("bass", "other")}
    pauses = [[0.0, 1.0], [13.6, 14.1]]
    states = [(0.0, c.FOCUS), (1.2, c.REST)]
    sung = vocals(14.0, states, unheard=stops, line_ends=ends, pauses=pauses)
    assert np.all(sung[frame(1.5) : frame(13.6 - START_S)] == 1.0)
    assert sung[frame(13.6 - START_S + VOCAL_FADE_S)] == 0.0


def test_going_to_rest_the_vocals_pausing_near_sing_through_no_stop_shorter_than_a_silence():
    """The rest stops from 6.2 s to 6.8 s, no stem of it told as not heard, their phrase ending at
    6.5 s: they are out in that pause, as led through the stop they would begin the next one
    (Scream & Shout at 1:25.7, 2026-12-25)."""
    pauses = [*PAUSES, [6.5, 7.0]]
    short = {"bass": [[6.2, 6.8]], "other": [[6.2, 6.8]]}
    sung = vocals(8.0, TO_REST_AT_5_5, silent=short, pauses=pauses)
    assert np.all(sung[frame(4.5) : frame(6.5 - START_S)] == 1.0)
    assert sung[frame(6.5 - START_S + VOCAL_FADE_S)] == 0.0


@pytest.mark.parametrize(
    ("ends", "begin", "out"),
    [
        ([[8.0, 8.4]], 6.1, 8.1),  # over the two seconds before it
        ([[8.0, 8.03]], 6.03, 8.03),  # by the next line, where it follows sooner
        ([[6.5, 7.0], [8.0, 8.4]], 5.5, 6.6),  # by the first of them; from the beat, as it is near
        ([[5.6, 5.9], [8.0, 8.4]], 6.1, 8.1),  # a line over as the switch comes is not the one
        ([[5.5 + LINE_END_LEAST_S, 6.0]], 5.5, 5.75),
        ([[5.5 + OUT_WAIT_S, 9.0]], 6.6, 8.6),
        ([[5.6 + OUT_WAIT_S, 9.0]], 5.5, 7.5),  # too far to be waited for: from the beat
    ],
)
def test_going_to_rest_with_no_pause_near_the_vocals_are_out_as_their_line_ends(ends, begin, out):
    """Rest at the beat at 5.5 s of the song. They sing on whole until SLOW_FADE_S before they are
    out, and fall on a quarter of a cosine: sung to the end of the line they were picked blind over
    fading from the beat, and so over cut there (2026-12-25)."""
    sung = vocals(8.0, TO_REST_AT_5_5, line_ends=ends)
    first, last = frame(begin - START_S), frame(out - START_S)
    assert np.all(sung[frame(4.5) : first + 1] == 1.0) and np.all(sung[last:] == 0.0)
    fall = np.cos(np.pi / 2 * np.arange(last - first) / (last - first))
    assert sung[first:last] == pytest.approx(fall, abs=1e-6)


def test_going_to_rest_vocals_still_coming_in_fade_at_once_and_wait_for_no_line():
    """Focus at the beat at 5.5 s of the song, rest at the next: half in, they rise no further,
    though a line ends at 8.4 s."""
    states = [(4.2, c.FOCUS), (4.7, c.REST)]
    sung = vocals(8.0, states, line_ends=[[8.4, 8.8]])
    turned = frame(6.0 - START_S)
    assert sung[turned] == pytest.approx(0.5, abs=1e-3)
    assert np.all(np.diff(sung[turned:]) <= 0.0)
    assert sung[turned + frame(SLOW_FADE_S)] == 0.0


def test_going_to_rest_the_vocals_go_out_in_a_pause_near_even_after_a_line_ends_without_one():
    pauses, ends = [*PAUSES, [8.0, 8.5]], [[6.5, 6.6], [8.0, 8.5]]
    sung = vocals(8.0, TO_REST_AT_5_5, pauses=pauses, line_ends=ends)
    assert np.array_equal(sung, vocals(8.0, TO_REST_AT_5_5, pauses=pauses))


def test_going_to_rest_the_vocals_led_through_a_stop_are_out_as_the_line_after_it_ends():
    """The rest stops from 7 s to 7.5 s, a line ending before it at 6.5 s and one after it at 9 s,
    their pause far."""
    ends = [[6.5, 6.6], [9.0, 9.3]]
    sung = vocals(9.0, TO_REST_AT_5_5, unheard=silent_rest(7.0, 7.5), line_ends=ends)
    begin = 7.5  # they fade no sooner than the music is back
    assert np.all(sung[frame(4.5) : frame(begin - START_S) + 1] == 1.0)
    assert sung[frame(begin - START_S) + 100] < 1.0
    assert sung[frame(9.1 - START_S) - 1] > 0.0 == sung[frame(9.1 - START_S)]


def test_going_to_rest_before_a_jump_that_cuts_them_the_vocals_end_a_line_only_before_it():
    """Rest at the beat at 16.5 s of the song, the jump at 19 s, a gap between words at 17.5 s: a
    line ending at 18 s they sing to its end, one ending as the jump begins its fade they do not,
    and go out in the gap."""
    states = [(0.2, c.FOCUS), (15.2, c.REST)]
    pauses = PAUSES[:2]
    given = {"pauses": pauses, "gaps": [*pauses, [17.5, 17.8]]}
    sung = vocals(JUMP_AT, states, line_ends=[[18.0, 18.5]], **given)
    assert sung[frame(18.1 - START_S) - 1] > 0.0 == sung[frame(18.1 - START_S)]
    sung = vocals(JUMP_AT, states, line_ends=[[END_S - JUMP_FADE_S, END_S]], **given)
    assert np.all(sung[frame(15.5) : frame(17.5 - START_S)] == 1.0)
    assert sung[frame(17.5 - START_S + VOCAL_FADE_S)] == 0.0


def test_the_vocals_fall_from_wherever_they_are_exactly_to_where_they_go():
    falling = VocalMove(begin=10, length=100, start=0.8, end=0.0)
    assert falling.at(0) == falling.at(10) == 0.8
    assert falling.at(60) == pytest.approx(0.8 * np.sqrt(0.5))
    assert falling.at(110) == falling.at(500) == 0.0  # not nearly: they would be taken to sing
    frames = np.arange(120)
    assert np.array_equal(VocalMove(10, 100, 0.3, 1.0).at(frames),
                          Move(10, 100, 0.3, 1.0).at(frames))  # fmt: skip


def test_going_to_rest_the_vocals_sing_through_a_break_on_to_their_pause_after_it():
    """The break from 6.5 s to 7.5 s, their phrase ending at 9 s: beyond OUT_WAIT_S of the switch,
    within it of the break's end; they sing on to that pause and go out in it."""
    assert 9.0 - 5.5 > OUT_WAIT_S >= 9.0 - 7.5
    pauses = [*PAUSES, [9.0, 9.5]]
    sung = vocals(9.5, TO_REST_AT_5_5, unheard=silent_rest(6.5, 7.5), pauses=pauses)
    assert np.all(sung[frame(4.5) : frame(9.0 - START_S)] == 1.0)
    assert sung[frame(9.0 - START_S + VOCAL_FADE_S)] == 0.0


@pytest.mark.parametrize("silent_s", [VOCAL_FADE_S / 2, VOCAL_FADE_S + 0.3])
def test_going_to_rest_the_vocals_out_in_their_pause_sing_through_a_break_only_within_its_fade(
    silent_s,
):
    """Their phrase ends at 6 s, in a pause of half a second: the rest falling silent while they
    go out in it, over VOCAL_FADE_S, would be heard as cut off, so they sing through the break and
    fade after it; falling silent once they are out, it changes nothing."""
    pauses = [*PAUSES, [6.0, 6.5]]
    begin = 6.0 + silent_s
    sung = vocals(11.0, TO_REST_AT_5_5, unheard=silent_rest(begin, begin + 1.0), pauses=pauses)
    if silent_s < VOCAL_FADE_S:
        assert np.all(sung[frame(4.5) : frame(begin + 1.0 - START_S)] == 1.0)
    else:
        assert np.array_equal(sung, vocals(11.0, TO_REST_AT_5_5, pauses=pauses))


@pytest.mark.parametrize(
    ("breath", "pause", "out"),
    [(7.0, 9.0, 7.0), (7.0, None, 7.0), (7.0, 7.7, 7.7), (6.6, 9.0, 9.0)],
)
def test_going_to_rest_into_a_break_the_vocals_go_out_in_the_pause_nearest_its_end(
    breath, pause, out
):
    """The rest silent from 6.5 s to 7.5 s, the vocals breathing for a quarter of a second before
    its end: they go out in that breath, unless they pause sooner after the end, or it begins more
    than NEAR_END_S before it (Scream & Shout at 0:14, picked blind, 2026-12-24)."""
    assert 7.5 - 7.0 <= NEAR_END_S < 7.5 - 6.6
    silent = {"vocals": [[breath, breath + 0.25]]}
    pauses = PAUSES if pause is None else [*PAUSES, [pause, pause + 0.5]]
    unheard = silent_rest(6.5, 7.5)
    sung = vocals(11.0, TO_REST_AT_5_5, unheard=unheard, pauses=pauses, silent=silent)
    sounding = np.ones(len(sung), dtype=bool)
    sounding[frame(breath - START_S) : frame(breath + 0.25 - START_S)] = False
    before = np.arange(len(sung)) < frame(out - START_S)
    assert np.all(sung[frame(4.5) :][(before & sounding)[frame(4.5) :]] == 1.0)
    assert np.all(sung[frame(out + VOCAL_FADE_S - START_S) :] == 0.0)


@pytest.mark.parametrize(("apart", "end"), [(0.8, 8.3), (1.2, 7.0)])
def test_breaks_near_each_other_are_one_the_vocals_sing_into(apart, end):
    """The rest silent for half a second from 6.5 s, and again ``apart`` after it: the vocals fade
    from the end of the second where the hits between them are too short to go on, else from the
    end of the first."""
    again = 7.0 + apart
    unheard = {name: [[6.5, 7.0], [again, again + 0.5]] for name in ("bass", "other")}
    sung = vocals(11.0, TO_REST_AT_5_5, unheard=unheard)
    assert np.all(sung[frame(4.5) : frame(end - START_S) + 1] == 1.0)
    assert 0.0 < sung[frame(end - START_S + SLOW_FADE_S / 2)] < 1.0


@pytest.mark.parametrize(("breath", "out"), [(5.4, 5.5), (5.1, 8.0)])
def test_going_to_rest_within_a_breath_near_the_end_of_a_break_the_vocals_go_out_at_once(
    breath, out
):
    """Rest at the beat at 5.5 s within a break up to 6 s, the vocals breathing from ``breath`` to
    5.7 s, their pause at 8 s: they go out at once, unless the breath began more than NEAR_END_S
    before the end of the break."""
    assert 6.0 - 5.4 <= NEAR_END_S < 6.0 - 5.1
    silent = {"vocals": [[breath, 5.7]]}
    pauses = [*PAUSES, [8.0, 8.5]]
    unheard = silent_rest(5.0, 6.0)
    sung = vocals(11.0, TO_REST_AT_5_5, unheard=unheard, pauses=pauses, silent=silent)
    assert np.all(sung[frame(out + VOCAL_FADE_S - START_S) :] == 0.0)
    assert np.all(sung[frame(5.7 - START_S) : frame(out - START_S)] == 1.0)


def test_going_to_rest_the_vocals_sing_into_the_first_break_and_not_the_one_after_it():
    """The rest silent from 6 s to 7 s and again from 8.5 s, the vocals pausing at 9 s: they are
    to go out from the end of the first, as settled at the switch; planned anew on the beats
    between the two they would sing into the second as well."""
    unheard = {name: [[6.0, 7.0], [8.5, 9.5]] for name in ("bass", "other")}
    sung = vocals(11.0, TO_REST_AT_5_5, unheard=unheard, pauses=[*PAUSES, [9.0, 9.2]])
    first = vocals(
        11.0, TO_REST_AT_5_5, unheard=silent_rest(6.0, 7.0), pauses=[*PAUSES, [9.0, 9.2]]
    )
    assert np.array_equal(sung, first)


def test_going_to_rest_the_vocals_settled_to_go_out_after_a_jump_are_out_before_it():
    """The song ends at 14 s and goes back to 1 s; the rest is silent from 7.4 s to 11.3 s, and the
    vocals' next pause after it lies beyond the jump, at 1.2 s: it is too far to be seen at the
    switch, at 5.5 s, and once it is, they go out in the last gap before it, at 13 s."""
    end = 14.0
    assert end - 5.5 > MAX_WAIT_S
    beats = [beat for beat in BEATS if beat <= end]
    unheard = {name: [[7.4, 9.3], [9.5, 11.3]] for name in ("bass", "other")}
    pauses, gaps = [[0.0, 1.0], [1.2, 1.6], [3.0, 4.0]], [[0.0, 1.0], [13.0, 13.3]]
    sung = vocals(14.0, TO_REST_AT_5_5, beats=beats, unheard=unheard, pauses=pauses, gaps=gaps)
    assert np.all(sung[frame(4.5) : frame(13.0 - START_S)] == 1.0)
    assert np.all(sung[frame(13.0 - START_S + VOCAL_FADE_S) :] == 0.0)


def test_going_to_rest_into_a_break_of_several_breaths_the_vocals_go_out_in_the_last():
    """The rest silent from 6.5 s to 7.5 s, two breaths of the vocals near its end."""
    silent = {"vocals": [[6.8, 7.0], [7.2, 7.45]]}
    assert 7.5 - 6.8 <= NEAR_END_S
    sung = vocals(8.0, TO_REST_AT_5_5, unheard=silent_rest(6.5, 7.5), silent=silent)
    assert np.all(sung[frame(7.0 - START_S) : frame(7.2 - START_S)] == 1.0)
    assert np.all(sung[frame(7.2 - START_S) :] == 0.0)


def test_breaks_near_each_other_are_one_no_longer_than_a_stop_time():
    """Six breaks of half a second a beat apart, from 5 s: the first four, of 3.5 s in all, are
    one break, a fifth would make it longer than STOP_TIME_S."""
    silent = [[float(a), a + BEAT_S] for a in range(5, 11)]
    assert 8.5 - 5.0 <= STOP_TIME_S < 9.5 - 5.0
    breaks = song_mixer.breaks_of(silent)
    assert breaks == [[5.0, 8.5], [9.0, 10.5]]


def test_a_beat_longer_than_the_way_ahead_is_planned_is_played():
    """A song whose beats were found far apart: 12 s, longer than AHEAD_S."""
    music = mixer(beats=[1.0, 13.0, 13.5, 14.0, 14.5, 15.0], names=("bass",), sounding=("bass",))
    assert song_mixer.AHEAD_S < 12.0
    assert np.all(play(music, 16.0)[frame(RISE_S) :] > 0)


def test_going_to_rest_an_instrument_goes_out_as_long_as_it_rings_up_to_a_jump(monkeypatch):
    """The drums ring on for 1.3 s from the beat rest begins at, longer than it lasts; from the
    last beat but one before the jump, at 17 s of the output, for both of them only."""
    asked = []

    def rings(sound, rate, beat_s):
        asked.append((len(sound), rate, beat_s))
        return 1.3

    monkeypatch.setattr(song_mixer, "rings_on", rings)
    drums = play(mixer(("drums",)), 6.0, TO_REST_AT_5_5) * FULL_SCALE / LEVEL
    assert drums[frame(4.5 + 0.65)] == pytest.approx(np.sqrt(0.5), abs=0.01)
    assert drums[frame(4.5 + 1.3) - 1] > 0.0 == drums[frame(4.5 + 1.3)]
    assert set(asked) == {(frame(SECONDS - 5.5), RATE, BEAT_S)}  # as it sounds from there on
    states = [(0.2, c.FOCUS), (16.8, c.REST)]
    drums = play(mixer(("drums",)), 18.5, states) * FULL_SCALE / LEVEL
    assert drums[frame(17.9)] > 0.0 == drums[frame(18.0)]


def test_going_to_rest_an_instrument_ringing_shorter_than_the_beat_goes_out_over_it(monkeypatch):
    monkeypatch.setattr(song_mixer, "rings_on", lambda *_: BEAT_S / 5)
    drums = play(mixer(("drums",)), 6.0, TO_REST_AT_5_5) * FULL_SCALE / LEVEL
    assert drums[frame(4.5 + BEAT_S / 2)] == pytest.approx(np.sqrt(0.5), abs=0.01)
    assert drums[frame(4.5 + BEAT_S)] == 0.0


def test_the_vocals_sing_through_a_break_exactly_as_long_as_they_carry():
    """From 6 s, a bar of the song half silent on either side, as below."""
    sung = vocals(11.0, TO_REST_AT_5_5, unheard=silent_rest(6.0, 6.0 + BREAK_S))
    assert np.all(sung[frame(4.5) : frame(6.0 + BREAK_S - START_S)] == 1.0)


def test_going_to_rest_the_vocals_pausing_before_a_break_are_out_before_it():
    """Their phrase ends at 6 s, the rest falls silent from 6.5 s: they go out in their pause."""
    pauses = [*PAUSES, [6.0, 6.3]]
    sung = vocals(11.0, TO_REST_AT_5_5, unheard=silent_rest(6.5, 7.5), pauses=pauses)
    assert np.array_equal(sung, vocals(11.0, TO_REST_AT_5_5, pauses=pauses))
    assert sung[frame(6.0 - START_S + VOCAL_FADE_S)] == 0.0


def test_the_vocals_sing_through_no_silence_of_the_rest_longer_than_they_carry():
    """A silence of the rest longer than BREAK_S (from 6 s, a bar of the song half silent on
    either side, so that the rest can still rest on it) is no break: they fade from the beat."""
    longer = vocals(11.0, TO_REST_AT_5_5, unheard=silent_rest(6.0, 6.2 + BREAK_S))
    assert longer[frame(FADED_BY)] == 0.0


def test_after_a_jump_with_no_line_within_their_wait_the_vocals_come_in_at_the_next_gap():
    """In focus; out at the pause at 17 s of the song before the jump at its end, which goes back
    to its first beat at 1 s: the next line begins at 13 s, beyond LINE_WAIT_S of it; they come in
    at the breath between words at 2 s, just before the word after it, as waiting for a line kept
    them out through a whole focus at times (2026-12-04)."""
    assert 13.0 - START_S > LINE_WAIT_S
    pauses = [[0.0, 1.0], [12.0, 13.0], [17.0, 17.5]]
    gaps = sorted([*pauses, [2.0, 2.3]])
    sung = vocals(JUMP_AT + 2.0, [(0.2, c.FOCUS)], pauses=pauses, gaps=gaps)
    begin = JUMP_AT + 2.3 - BEFORE_LINE_S - START_S
    assert np.all(sung[frame(17.0 - START_S + VOCAL_FADE_S) : frame(begin)] == 0.0)
    assert sung[frame(begin + VOCAL_FADE_S)] == 1.0


def test_the_vocals_wait_and_fade_as_long_as_the_owner_chose():
    """Going out, a line ends within 3 s, else a 2 s fade (2026-12-01), over that long to the end
    of a line too, and through a stop up to NEAR_STOP_S after it (2026-12-25); coming in, a line
    begins within 3 s (heard 2026-12-04)."""
    assert (OUT_WAIT_S, SLOW_FADE_S, LINE_WAIT_S) == (3.0, 2.0, 3.0)
    assert (LINE_END_LEAST_S, NEAR_STOP_S) == (0.15, 1.25)


def test_the_music_begins_and_goes_out_near_breaks_as_the_owner_chose():
    """Picked or heard as no different, blind (2026-12-24)."""
    assert (RISE_S, NEAR_END_S, BREATH_S) == (1.0, 0.8, 0.2)
    assert (song_mixer.BREAKS_APART_S, STOP_TIME_S) == (1.0, 4.0)


def test_after_a_jump_the_vocals_never_come_in_within_a_word():
    """No line begins and no gap between words comes along the way after the jump at the end of
    the song: in focus they stay out."""
    sung = vocals(2 * JUMP_AT - 1.0, [(0.2, c.FOCUS)], pauses=[[0.0, 1.0], [17.0, 17.5]])
    assert np.all(sung[frame(17.0 - START_S + VOCAL_FADE_S) :] == 0.0)


def test_the_vocals_change_within_a_pause_shorter_than_their_fade():
    """Rest at the beat at 5.5 s of the song, a pause of 30 ms at 6 s: they are out by its end."""
    sung = vocals(6.0, TO_REST_AT_5_5, pauses=sorted([*PAUSES, [6.0, 6.03]]))
    assert sung[frame(6.0 - START_S) - 1] == 1.0 and sung[frame(6.03 - START_S)] == 0.0


def test_focus_again_before_the_pause_they_were_to_go_out_at_calls_their_change_off():
    """Rest at the beat at 10 s of the song: they would go out at the pause at 12 s; focus again
    at the beat at 10.5 s: they sing on through it (out only at 17 s, before the jump)."""
    states = [(0.2, c.FOCUS), (8.7, c.REST), (9.2, c.FOCUS)]
    pauses = [*PAUSES[:3], [17.0, 17.5]]
    assert np.all(vocals(12.0, states, pauses=pauses)[frame(1.5) :] == 1.0)
    kinds = [d.kind for d in decisions(states, 12.0, pauses=pauses)]
    assert kinds == [START, SWITCH, VOCALS_CHANGE, SWITCH, SWITCH]


def test_vocals_faded_out_come_in_again_from_the_beat_of_the_next_switch_to_focus():
    """Rest at the beat at 5.5 s of the song fades them out over SLOW_FADE_S, to the beat at 7.5 s;
    focus at that beat: they come in from it with the instruments."""
    heard = gains(7.6, [(0.2, c.FOCUS), (4.2, c.REST), (6.2, c.FOCUS)])
    sung = heard["vocals"]
    assert sung[frame(6.5) - 1] < 0.05 and sung[frame(7.5)] == 1.0
    assert np.array_equal(sung[frame(6.5) :], heard["drums"][frame(6.5) :])


@pytest.mark.parametrize(("focus_s", "in_s"), [(6.0, 7.0), (7.1, 8.0), (7.3, 8.5)])
def test_vocals_fading_out_where_focus_comes_back_come_back_from_where_they_are(focus_s, in_s):
    """Rest at the beat at 5.5 s of the song fades them out over SLOW_FADE_S, no pause within
    OUT_WAIT_S; focus at a beat within the fade, however far into it: they come back from where
    they are over two beats, never a step."""
    assert 12.0 - 5.5 > OUT_WAIT_S
    states = [(0.2, c.FOCUS), (4.2, c.REST), (focus_s - START_S - 0.3, c.FOCUS)]
    sung = vocals(in_s - START_S + 0.1, states, beats=beats_with(focus_s))
    assert 0.0 < sung[frame(focus_s - START_S)] < 1.0 and sung[frame(in_s - START_S)] == 1.0
    assert np.all(np.abs(np.diff(sung[frame(IN_BY) :])) < 0.01)


def test_after_a_jump_a_line_exactly_as_far_as_their_wait_is_waited_for_and_one_further_not():
    """In focus; out at the pause at 17 s of the song before the jump at its end, which goes back
    to its first beat at 1 s, a breath between words at 1.2 s: a line beginning LINE_WAIT_S on is
    waited for; one a moment further is not, and they come in at the breath, over it, as it is
    shorter than their fade and lead."""
    line = START_S + LINE_WAIT_S
    for line_s, in_by in ((line, line - LEAD_S), (line + 0.1, 1.3)):
        pauses = [[0.0, 1.0], [line_s - 0.5, line_s], [17.0, 17.5]]
        given = {"pauses": pauses, "gaps": sorted([*pauses, [1.2, 1.3]])}
        sung = vocals(JUMP_AT + line_s - START_S, [(0.2, c.FOCUS)], **given)
        back = JUMP_AT + in_by - START_S  # in the output
        assert np.all(sung[frame(17.0 - START_S + VOCAL_FADE_S) : frame(back - VOCAL_FADE_S)] == 0)
        assert sung[frame(back)] == 1.0


def test_the_vocals_follow_the_instruments_not_a_switch_still_waiting_for_its_beat():
    """In focus the vocals come in just before the line at 4 s of the song; rest is told at 3.8 s,
    which the instruments take up at the beat at 4 s: until then the vocals come in, as they play,
    and fade out from there."""
    sung = vocals(3.0 + SLOW_FADE_S, [(0.2, c.FOCUS), (2.8, c.REST)])
    assert sung[frame(IN_BY)] == 1.0 and sung[frame(3.0 + SLOW_FADE_S) - 1] < 0.1


def test_the_song_never_ends_it_jumps_on_and_is_never_silent():
    heard = gains(2 * (END_S - START_S) + 1.0)
    risen = frame(RISE_S)
    assert all(np.all(heard[name][risen:] == REST_GAINS[name]) for name in STEMS)
    jumped = [d for d in decisions([], END_S - START_S + 0.2) if d.kind == JUMP]
    assert jumped == [Decision(JUMP, c.REST, START_S)]  # back to its first beat


def test_a_jump_fades_the_beat_it_leaves_out_and_the_one_it_goes_to_in_before_it():
    """Before the first beat of the song, where the jump goes to, the other instruments are
    silent: over the fade they come in as nothing, and the beat after it is heard whole."""
    music = mixer(("other",), silent={"other": [[0.0, START_S]]})
    other = play(music, END_S - START_S + 0.1) * FULL_SCALE / LEVEL
    fade, end = frame(JUMP_FADE_S), frame(END_S - START_S)
    assert np.all(other[frame(RISE_S) : end - fade] == 1.0) and np.all(other[end:] == 1.0)
    leaving = 1 - np.arange(1, fade + 1) / fade  # the coming beat silent: only the leaving one
    assert other[end - fade : end] == pytest.approx(leaving, abs=1e-6)


def test_a_jump_between_beats_that_sound_alike_is_not_heard():
    out = play(mixer(("other",)), END_S - START_S + 1.0) * FULL_SCALE / LEVEL
    assert np.all(out[frame(RISE_S) :] == 1.0)


def test_a_jump_lets_the_vocals_out_at_the_pause_before_it_and_back_after():
    """In focus; the jump at the end of the song cuts them: they go out in the pause at 17 s of
    the song, the last before it, and come back before the line at 4 s after it."""
    pauses = [[0.0, 1.0], [3.0, 4.0], [17.0, 17.5]]
    vocals = gains(21.0, [(0.2, c.FOCUS)], pauses=pauses)["vocals"]
    after = END_S - START_S + 4.0 - START_S  # the line at 4 s of the song, after the jump
    assert np.all(vocals[frame(IN_BY) : frame(16.0)] == 1.0)
    assert vocals[frame(16.0 + VOCAL_FADE_S)] == 0.0  # out at the pause at 17 s
    assert np.all(vocals[frame(16.0 + VOCAL_FADE_S) : frame(after - BEFORE_LINE_S)] == 0.0)
    assert vocals[frame(after - LEAD_S)] == 1.0


def test_going_to_rest_before_a_jump_that_cuts_them_the_vocals_still_go_out_at_a_near_pause():
    """Rest at the beat at 11 s of the song; a pause at 12 s, the jump at 19 s cutting them, a
    gap before it at 17 s: out at the pause, within OUT_WAIT_S, not at the gap seconds later."""
    pauses = [[0.0, 1.0], [3.0, 4.0], [12.0, 13.0]]
    states = [(0.2, c.FOCUS), (9.7, c.REST)]
    vocals = gains(13.0, states, pauses=pauses, gaps=[*pauses, [17.0, 17.5]])
    assert (
        vocals["vocals"][frame(10.9)] == 1.0 and vocals["vocals"][frame(11.0 + VOCAL_FADE_S)] == 0
    )


def test_in_focus_before_a_jump_that_cuts_them_the_vocals_go_out_where_their_last_line_ends():
    """Focus at the beat at 11 s of the song, the jump that cuts them at 19 s: they come in at once,
    go out at the pause at 12 s, the end of their last line before it, as a sentence ends, and
    come back after the jump before the line at 4 s of the song."""
    pauses = [[0.0, 1.0], [3.0, 4.0], [12.0, 13.0]]
    sung = vocals(JUMP_AT + 3.0, [(9.7, c.FOCUS)], pauses=pauses)
    line = JUMP_AT + 4.0 - START_S  # after the jump, in the output
    assert sung[frame(11.0)] == 1.0 and sung[frame(11.0 + VOCAL_FADE_S)] == 0.0
    assert np.all(sung[frame(11.0 + VOCAL_FADE_S) : frame(line - BEFORE_LINE_S)] == 0.0)
    assert sung[frame(line - LEAD_S)] == 1.0


def test_going_to_rest_the_vocals_are_out_before_a_jump_that_cuts_them_not_after_it():
    """Rest at 13 s of the song: their next pause is at 3 s after the jump at 19 s, too late; they
    go out before the jump instead, by its fade."""
    states = [(0.2, c.FOCUS), (12.2, c.REST)]
    vocals = gains(20.0, states, pauses=[[0.0, 1.0], [3.0, 4.0]])["vocals"]
    end = END_S - START_S
    assert vocals[frame(12.0)] == 1.0 and vocals[frame(end - JUMP_FADE_S)] == 0.0


def test_a_jump_to_the_first_frames_of_the_song_fades_in_from_silence_before_them():
    beats = np.arange(0.0, END_S + BEAT_S / 2, BEAT_S).tolist()  # the first at the first frame
    seconds = END_S + 0.5
    out = play(mixer(("other",), beats=beats, pauses=[]), seconds) * FULL_SCALE / LEVEL
    fade = frame(JUMP_FADE_S)
    leaving = 1 - np.arange(1, fade + 1) / fade  # what comes in is silence before the song
    assert out[frame(END_S) - fade : frame(END_S)] == pytest.approx(leaving, abs=1e-6)
    assert np.all(out[frame(END_S) :] == 1.0)
    music = mixer(("other",), beats=beats, pauses=[])
    assert np.array_equal(music.render(frame(seconds))[:, 0] * FULL_SCALE / LEVEL, out)  # one block


def test_a_jump_to_a_beat_half_its_fade_into_the_song_fades_in_its_first_frames():
    """The first beat half the jump's fade after the song's first frame: the beat coming in is
    silent over the first half of the fade, and the song from its first frame over the second."""
    fade, seconds = frame(JUMP_FADE_S), END_S + 0.5
    beats = [fade / 2 / RATE, *np.arange(BEAT_S, END_S + BEAT_S / 2, BEAT_S).tolist()]
    jump = frame(END_S) - fade // 2  # in the output, which begins at the first beat
    coming = np.arange(1, fade + 1) / fade
    heard = 1 - coming + coming * (np.arange(fade) >= fade // 2)
    for block in (1, frame(seconds)):
        music = mixer(("other",), beats=beats, pauses=[])
        out = np.concatenate([music.render(block)[:, 0] for _ in range(frame(seconds) // block)])
        assert out[jump - fade : jump] * FULL_SCALE / LEVEL == pytest.approx(heard)


def test_with_no_pause_before_a_jump_that_cuts_them_the_vocals_fade_out_by_it():
    states = [(0.2, c.FOCUS)]
    pauses = [[0.0, 1.0], [3.0, 4.0]]  # none in the MAX_WAIT_S before the jump at 19 s
    vocals = gains(19.0, states, pauses=pauses)["vocals"]
    end = END_S - START_S
    fade = frame(end - JUMP_FADE_S - SLOW_FADE_S)  # over SLOW_FADE_S into the jump's fade
    assert np.all(vocals[frame(end - SLOW_FADE_S - 0.5) : fade + 1] == 1.0) and vocals[fade + 1] < 1
    assert 0.0 < vocals[frame(end - SLOW_FADE_S / 2)] < 1.0
    assert vocals[frame(end - JUMP_FADE_S)] == 0.0


CUT = END_S - START_S - JUMP_FADE_S  # where the fade into the jump at the end of the song begins


def test_at_rest_a_jump_changes_nothing_of_the_vocals_as_they_do_not_sing():
    kinds = [d.kind for d in decisions([], END_S - START_S + 0.5)]
    assert kinds == [START, JUMP]


def test_out_before_a_jump_the_vocals_come_in_again_before_it_only_to_sing_a_while():
    """In focus, out at the pause at 14.5 s of the song, the last before the jump at 19 s that
    cuts them: the line after it is one to come in again before, as a gap OUT_WAIT_S after it is
    left to go out in before the jump; a gap a moment sooner is not."""
    pauses = [[0.0, 1.0], [3.0, 4.0], [14.5, 15.0]]
    for gap_s, comes_in in ((15.0 + OUT_WAIT_S, True), (15.0 + OUT_WAIT_S - 0.1, False)):
        gaps = [*pauses[:2], [gap_s, gap_s + 0.5]]
        sung = vocals(15.0, [(0.2, c.FOCUS)], pauses=pauses, gaps=gaps)
        line = 15.0 - START_S  # in the output
        assert sung[frame(14.5 - START_S + VOCAL_FADE_S)] == 0.0
        assert sung[frame(line - LEAD_S)] == float(comes_in)


def test_a_jump_that_cuts_them_max_wait_ahead_lets_the_vocals_out_at_the_last_gap_before_it():
    """The fade into the jump begins MAX_WAIT_S after the beat at 10.98 s of the song; the last
    gap before it, at 11 s, is at once: they go out there, not over SLOW_FADE_S before the jump."""
    assert CUT - MAX_WAIT_S == 10.98 - START_S
    gaps = [[0.0, 1.0], [3.0, 4.0], [11.0, 11.3]]
    sung = vocals(11.0, [(0.2, c.FOCUS)], beats=beats_with(10.98), pauses=gaps[:2], gaps=gaps)
    assert sung[frame(9.99)] == 1.0 and np.all(sung[frame(10.0 + VOCAL_FADE_S) :] == 0.0)


def test_before_a_jump_that_cuts_them_the_vocals_go_out_in_a_gap_beginning_where_its_fade_does():
    gaps = [[0.0, 1.0], [3.0, 4.0], [END_S - JUMP_FADE_S, END_S]]
    sung = vocals(END_S - START_S, [(0.2, c.FOCUS)], pauses=gaps[:2], gaps=gaps)
    assert np.all(sung[frame(IN_BY) : frame(CUT) + 1] == 1.0)
    assert sung[frame(CUT) + 1 : frame(END_S - START_S)].max() < 1.0  # out within the gap


def test_going_to_rest_within_their_slow_fade_of_a_jump_that_cuts_them_they_go_out_before_it():
    """Rest at the beat at 17.5 s of the song, 1.5 s before the jump that cuts them, no pause
    near: they sing on to the gap between words before it, at 17.6 s, and go out there."""
    gaps = [[0.0, 1.0], [3.0, 4.0], [17.6, 17.7]]
    states = [(0.2, c.FOCUS), (16.2, c.REST)]
    sung = vocals(END_S - START_S, states, pauses=gaps[:2], gaps=gaps)
    assert np.all(sung[frame(IN_BY) : frame(16.6)] == 1.0)
    assert np.all(sung[frame(16.6 + VOCAL_FADE_S) :] == 0.0)


def test_going_to_rest_where_the_next_pause_is_after_a_jump_that_cuts_them_they_go_out_before():
    """Rest at the beat at 16.5 s of the song, 2.5 s before the jump: the next pause, at its
    first beat after the jump, is within OUT_WAIT_S, but the jump would cut them before it; they
    fade out by the jump. A pause beginning where the jump's fade does is still before it."""
    states = [(0.2, c.FOCUS), (15.2, c.REST)]
    sung = vocals(END_S - START_S, states, pauses=[[0.0, 1.0], [3.0, 4.0], [1.0, 1.5]])
    assert sung[frame(CUT - SLOW_FADE_S / 2)] == pytest.approx(np.sqrt(0.5), abs=0.01)
    assert sung[frame(CUT)] == 0.0
    at_the_fade = [[0.0, 1.0], [3.0, 4.0], [END_S - JUMP_FADE_S, END_S]]
    sung = vocals(END_S - START_S, states, pauses=at_the_fade, gaps=at_the_fade[:2])
    assert np.all(sung[frame(IN_BY) : frame(CUT) + 1] == 1.0)


def test_going_to_rest_at_the_beat_their_slow_fade_before_a_jump_that_cuts_them_they_fade_by_it():
    """Rest at the beat at 16.98 s of the song, SLOW_FADE_S before the jump's fade: no pause near,
    they fade from the beat as at any rest, over by the jump, not out at the gap between."""
    gaps = [[0.0, 1.0], [3.0, 4.0], [17.5, 17.6]]
    states = [(0.2, c.FOCUS), (15.7, c.REST)]
    given = {"beats": beats_with(16.98), "pauses": gaps[:2], "gaps": gaps}
    sung = vocals(END_S - START_S, states, **given)
    assert sung[frame(16.6)] == pytest.approx(np.cos(np.pi / 2 * 0.62 / SLOW_FADE_S), abs=0.01)
    assert sung[frame(CUT)] == 0.0


def test_singing_on_to_a_pause_in_focus_again_before_a_jump_they_go_out_at_that_pause():
    """Rest at the beat at 16.5 s of the song: they sing on to their pause at 18 s; focus again at
    the beat at 16.98 s: the jump would cut them, so they go out at that pause, the end of their
    line before it."""
    states = [(0.2, c.FOCUS), (15.2, c.REST), (15.7, c.FOCUS)]
    pauses = [[0.0, 1.0], [3.0, 4.0], [18.0, 18.5]]
    sung = vocals(END_S - START_S, states, beats=beats_with(16.98), pauses=pauses, gaps=pauses)
    assert np.all(sung[frame(IN_BY) : frame(18.0 - START_S)] == 1.0)
    assert np.all(sung[frame(18.0 - START_S + VOCAL_FADE_S) :] == 0.0)


def test_at_rest_the_music_goes_where_its_map_says_and_focus_on_from_where_it_is():
    """ONE_RIFF, its bed not heard at rest in bars 10 and 11: at rest the music
    skips from bar 9, at 18 s of the song and of the output, to bar 12, at 24 s; focus taken up
    before plays on through the hole; focus taken up after goes on from where rest is."""
    song, song_map = holed()
    stems = {bar_songs.BED: np.full((frame(song.beats[-1]), 2), LEVEL, dtype=np.int16)}

    def heard(states):
        music = Mixer(stems, RATE, song, Unaffected(), song_map)
        play(music, 20.0, states)
        return [(d.kind, d.song_s) for d in decisions_of(music)]

    assert heard([]) == [(START, 0.0), (JUMP, 24.0)]
    assert heard([(16.9, c.FOCUS)]) == [(START, 0.0), (SWITCH, 17.0)]
    assert heard([(18.2, c.FOCUS)]) == [(START, 0.0), (JUMP, 24.0), (SWITCH, 24.5)]


def test_a_jump_lands_where_the_music_of_the_bar_it_goes_to_lies_against_the_one_it_leaves():
    """The downbeat of bar 12 lies 20 ms later in the music than the grid has it against bar 9's:
    the skip lands there."""
    song, song_map = holed()
    offsets = np.zeros(len(song_map.bars))
    offsets[12] = LATE_S
    placed = replace(song_map, timing=replace(song_map.timing, offsets=offsets))
    stems = {bar_songs.BED: np.full((frame(song.beats[-1]), 2), LEVEL, dtype=np.int16)}
    music = Mixer(stems, RATE, song, Unaffected(), placed)
    play(music, 18.5)
    assert [d.song_s for d in decisions_of(music)] == [0.0, pytest.approx(24.0 + LATE_S)]


def test_a_jump_that_would_land_before_the_song_begins_lands_at_its_beginning():
    """ONE_RIFF goes back at its seam, after bar 22 (46 s), to bar 0, whose downbeat lies LATE_S
    before the song begins against bar 23's."""
    song, song_map = holed()
    offsets = np.zeros(len(song_map.bars))
    offsets[0] = -LATE_S
    end = song_map.seam[0]
    after = np.where(np.arange(len(song_map.bars)) + 1 == end, 0, song_map.after)
    back_to_start = replace(
        song_map, seam=(end, 0), after=after, timing=replace(song_map.timing, offsets=offsets)
    )
    stems = {bar_songs.BED: np.full((frame(song.beats[-1]), 2), LEVEL, dtype=np.int16)}
    music = Mixer(stems, RATE, song, Unaffected(), back_to_start)
    played = play(music, 46.5, [(0.0, c.FOCUS)]) * FULL_SCALE / LEVEL
    assert [(d.kind, d.song_s) for d in decisions_of(music)][-1] == (JUMP, 0.0)
    assert np.all(played[frame(46.0) :] == 1.0)  # the song from its beginning


def test_at_rest_begun_just_before_a_break_the_band_plays_on_through_it_as_in_focus(monkeypatch):
    """ONE_RIFF's bed is not heard at rest in bars 2 and 3, from 4 s, and nothing leads out:
    rest taken up at the last beat of bar 1, at 3.5 s, plays the band on as in focus to the last
    beat of bar 3, at 7.5 s, and moves it to rest over that one, however long it rings: none of it
    is left where bar 4 begins, at 8 s."""
    monkeypatch.setattr(song_mixer, "rings_on", lambda *_: 1.3)
    song = bar_songs.told(ONE_RIFF)
    heard = [bar not in (2, 3) for bar in range(len(ONE_RIFF))]
    song_map = bar_songs.mapped(song, bed_heard=heard, timing=bar_songs.not_placed(len(ONE_RIFF)))
    stems = {bar_songs.BED: np.full((frame(song.beats[-1]), 2), LEVEL, dtype=np.int16)}
    music = Mixer(stems, RATE, song, Unaffected(), song_map)
    bass = play(music, 9.0, [(0.2, c.FOCUS), (3.2, c.REST)]) * FULL_SCALE / LEVEL
    assert np.all(bass[frame(1.5) : frame(7.5) + 1] == 1.0) and bass[frame(7.6)] < 1.0
    assert bass[frame(8.0)] == pytest.approx(music.rest[bar_songs.BED], abs=1e-6)
    kinds = [(d.kind, d.song_s) for d in decisions_of(music)]
    assert kinds == [(START, 0.0), (SWITCH, 0.5), (SWITCH, 3.5), (INSTRUMENTS_CHANGE, 7.5)]


def test_focus_taken_up_again_while_the_band_plays_through_a_break_changes_no_instruments():
    """As above, focus comes back at 5.5 s, within the break: the band plays on as it did."""
    song = bar_songs.told(ONE_RIFF)
    heard = [bar not in (2, 3) for bar in range(len(ONE_RIFF))]
    song_map = bar_songs.mapped(song, bed_heard=heard, timing=bar_songs.not_placed(len(ONE_RIFF)))
    stems = {bar_songs.BED: np.full((frame(song.beats[-1]), 2), LEVEL, dtype=np.int16)}
    music = Mixer(stems, RATE, song, Unaffected(), song_map)
    bass = play(music, 9.0, [(0.2, c.FOCUS), (3.2, c.REST), (5.2, c.FOCUS)]) * FULL_SCALE / LEVEL
    assert np.all(bass[frame(1.5) :] == 1.0)
    kinds = [(d.kind, d.song_s) for d in decisions_of(music)]
    assert kinds == [(START, 0.0), (SWITCH, 0.5), (SWITCH, 3.5), (SWITCH, 5.5)]


def test_the_vocals_sing_on_across_a_seam_their_song_repeats_them_across():
    pauses = [[0.0, 1.0], [3.0, 4.0]]
    song = analysis(pauses=pauses)
    stems = stems_of(("vocals",))
    song_map = replace(played_straight(song), sings_through=True)
    music = Mixer(stems, RATE, song, Unaffected(), song_map)
    sung = play(music, JUMP_AT + 1.0, [(0.2, c.FOCUS)]) * FULL_SCALE / LEVEL
    assert np.all(sung[frame(1.5) :] == 1.0)


def test_the_music_begins_where_its_map_begins_it_and_goes_back_there_after_the_last_beat():
    """The map begins it at bar 5, at 11 s of the song."""
    music = mixer(start=5)
    play(music, 2 * (END_S - 11.0) + 0.5)
    found = [(d.kind, d.song_s) for d in decisions_of(music) if d.kind in (START, JUMP)]
    assert found == [(START, 11.0), (JUMP, 11.0), (JUMP, 11.0)]


def test_at_rest_a_song_plays_its_bed_alone_whichever_stems_carry_it_and_without_vocals_too():
    """The piano, the bass and the guitar are heard all along: they are its bed, the drums
    never; 6.4 dB under the drums, they play at rest as in focus."""
    names = ("piano", "drums", "bass", "guitar")
    loud = {**POWER, "drums": 3.0}
    heard = gains(3.0, [(1.2, c.FOCUS)], names=names, pauses=[], power=loud)
    assert at(heard, 1.2) == {"piano": 1.0, "drums": 0.0, "bass": 1.0, "guitar": 1.0}
    assert at(heard, 2.5) == dict.fromkeys(names, 1.0)


def test_each_stem_is_measured_as_it_played_slice_by_slice_in_the_order_of_the_song():
    music = mixer()
    play(music, 2.0, [(0.2, c.FOCUS)])
    rows = music.measured().rows.reshape(-1, len(STEMS), len(METER))
    taken_again = music.measured()
    assert len(rows) == 2.0 * METER_HZ and all(len(none) == 0 for none in taken_again)  # once
    drums = rows[:, STEMS.index("drums")]
    assert np.all(drums[:50, :2] == 0) and drums[-1, 2] == 1.0  # silent at rest, then in
    assert drums[-1, 1] == pytest.approx(LEVEL / FULL_SCALE)
    heard = gains(2.0, [(0.2, c.FOCUS)])["drums"]  # coming in over 0.5 to 1 s
    for at_s in (0.6, 0.75, 0.9):  # the gain it played at the last frame of the slice
        assert drums[row(at_s), 2] == pytest.approx(heard[frame(at_s) - 1], abs=1e-6)


def test_the_meter_has_its_rows_a_second_whatever_the_rate_of_the_output():
    rate = 1050  # not a whole number of frames a row
    stems = {name: np.full((round(SECONDS * rate), 2), LEVEL, dtype=np.int16) for name in STEMS}
    song = analysis()
    music = Mixer(stems, rate, song, Unaffected(), played_straight(song))
    music.render(3 * rate)
    rows, at_rest, positions, sounds = music.measured()
    assert [len(rows), len(at_rest), len(positions)] == [3 * METER_HZ] * 3
    assert len(sounds) == 3 * rate  # every frame, as the recording has


def test_each_stem_sounds_as_it_played_and_together_they_are_the_music_before_its_effects():
    """In focus from 0.2 s and back at rest at 4.1, through a jump: the drums come in and go,
    the rest play on."""
    quiet = LEVEL // 4  # never cut at full scale
    music = mixer(level=quiet)
    heard = play(music, END_S - START_S + 2.0, [(0.2, c.FOCUS), (4.1, c.REST)])
    sounds = music.measured().sounds
    assert sounds.shape == (len(heard), len(STEMS), CHANNELS)
    np.testing.assert_allclose(sounds.sum(axis=1)[:, 0], heard, atol=1e-6)
    drums = sounds[:, STEMS.index("drums"), 0]
    assert np.all(drums[: frame(0.5)] == 0) and drums[frame(2.0)] == pytest.approx(
        quiet / FULL_SCALE
    )


def test_each_row_of_the_meter_says_where_in_the_song_it_began_on_and_after_a_jump():
    """The map begins it at bar 5, at 11 s of the song, and takes it back there after the last
    beat: once, the row after that does not follow on from the one before."""
    music = mixer(start=5)
    play(music, END_S - 11.0 + 1.0)
    positions = music.measured().song_positions.astype(float)
    assert positions[0] == 11.0
    jumped = np.flatnonzero(np.abs(np.diff(positions) - 1 / METER_HZ) > 1e-4) + 1
    assert jumped.tolist() == [round((END_S - 11.0) * METER_HZ)]
    assert 11.0 <= positions[jumped[0]] < 11.0 + 1 / METER_HZ  # on from where it landed


def test_the_music_is_the_same_whatever_blocks_it_is_rendered_in():
    states = [(0.2, c.FOCUS), (4.1, c.REST), (4.3, c.FOCUS), (11.7, c.REST), (17.0, c.FOCUS)]
    seconds = END_S - START_S + 3.0  # through a jump
    pauses = [[0.0, 1.0], [3.2, 4.0], [12.3, 13.0], [19.0, 20.0]]  # beginning between beats
    quiet = LEVEL // 4  # never cut at full scale
    whole = mixer(level=quiet, pauses=pauses)
    expected = play(whole, seconds, states)
    music, out, told = mixer(level=quiet, pauses=pauses), [], list(states)
    rng = np.random.default_rng(0)
    done = 0
    while done < frame(seconds):
        while told and told[0][0] <= done / RATE:
            music.want(told.pop(0)[1])
        size = min(int(rng.integers(1, 700)), frame(seconds) - done,
                   *[frame(t) - done for t, _ in told[:1]])  # fmt: skip
        out.append(music.render(size)[:, 0])
        done += size
    assert np.array_equal(np.concatenate(out), expected)
    for measured, expected_too in zip(music.measured(), whole.measured(), strict=True):
        assert np.array_equal(measured, expected_too)


def through(states, seconds):
    """How far the music was through its effects at rest, row by row of the stems' meter, over
    ``seconds``."""
    music = mixer()
    play(music, seconds, states)
    return music.measured().at_rest


def row(seconds: float) -> int:
    """The row of the stems' meter that ends at ``seconds``, measured at the frame before."""
    return round(seconds * METER_HZ) - 1


def test_the_music_goes_through_the_effects_at_rest_from_its_start():
    assert np.all(through([], 2.0) == 1.0)


def test_the_effects_lift_with_the_instruments_as_they_come_in_on_their_curve():
    heard = gains(2.0, [(0.2, c.FOCUS)])  # the next beat at 0.5 s of output
    measured = through([(0.2, c.FOCUS)], 2.0)
    assert measured[row(0.5)] == 1.0  # not before the beat
    for at_s in (0.6, 0.75, 1.0, 1.25, 1.5):
        assert measured[row(at_s)] == pytest.approx(1 - heard["drums"][frame(at_s) - 1], abs=1e-6)
    assert np.all(measured[row(1.5) + 1 :] == 0.0)


def test_the_effects_set_in_slower_from_the_beat_the_instruments_leave_at():
    states = [(0.2, c.FOCUS), (3.2, c.REST)]  # rest from the beat at 3.5 s of output
    measured = through(states, 3.5 + SET_IN_S + 0.5)
    assert SET_IN_S > BEAT_S
    assert measured[row(3.5)] == 0.0
    halfway = row(3.5 + SET_IN_S / 2)
    assert measured[halfway] == pytest.approx(np.sqrt(0.5), abs=1e-3)  # on the equal-power curve
    assert measured[row(3.5 + SET_IN_S) - 1] < 1.0
    assert np.all(measured[row(3.5 + SET_IN_S) + 1 :] == 1.0)


def test_the_share_heard_direct_falls_to_wherever_it_goes_on_the_curve_of_the_effects():
    """Halfway, the share through the effects has risen to the equal-power middle of where it
    goes."""
    falling = Share(begin=0, length=100, start=1.0, end=0.5)
    assert falling.at(0) == 1.0 and falling.at(100) == pytest.approx(0.5)
    assert falling.at(50) == pytest.approx(1 - np.sqrt(0.5 * 0.5**2))


def test_vocals_singing_on_to_their_pause_at_rest_sink_into_the_music_at_rest():
    states = [(0.2, c.FOCUS), (8.7, c.REST)]  # rest at the beat at 9 s of output, a pause at 11
    vocals = gains(12.0, states)["vocals"]
    measured = through(states, 12.0)
    assert vocals[frame(10.0)] == 1.0 and measured[row(10.0)] > 0.7  # its highs 10 dB down
    assert measured[row(9.25)] > 0.35  # falling from the beat on


def test_the_effects_turn_back_from_where_it_is_however_often_the_state_turns():
    """Focus, rest and focus a beat apart: it turns each time without a jump, lifting over two
    beats from wherever it had come to."""
    states = [(0.2, c.FOCUS), (1.2, c.REST), (1.7, c.FOCUS), (2.2, c.REST), (2.7, c.FOCUS)]
    measured = through(states, 5.0)
    steps = np.abs(np.diff(measured))
    assert steps.max() < 0.25  # each 10 ms; no jump back to where it began
    turned = row(2.0)  # rest from 1.5 s set in for half a beat before focus at 2.0 s
    assert 0.0 < measured[turned] < 1.0
    assert np.all(measured[row(4.0) + 1 :] == 0.0)  # in focus two beats after the last turn


def test_at_rest_the_bed_goes_through_the_effects_and_in_focus_as_it_is():
    """A constant stem is all low frequencies: the low cut leaves nothing of it at rest."""
    effects = RestEffects(RATE, len(STEMS), 2.5)
    heard = play(mixer(("bass",), rest_effects=effects), 6.0, [(4.2, c.FOCUS)])
    gain = heard * FULL_SCALE / LEVEL
    assert gain[frame(4.4)] == pytest.approx(0.0, abs=1e-2)
    assert gain[frame(5.5)] == pytest.approx(1.0, abs=1e-3)


class Heard(Unaffected):
    """Keeps what the effects at rest are given."""

    def __init__(self) -> None:
        super().__init__()
        self.came: list[np.ndarray] = []
        self.gains: list[np.ndarray] = []

    def hear_ahead(self, coming: np.ndarray) -> None:
        self.came.append(coming)

    def apply(
        self, sound: np.ndarray, coming: np.ndarray, gains: np.ndarray, direct: np.ndarray
    ) -> np.ndarray:
        self.came.append(coming)
        self.gains.append(gains)
        return sound


def test_the_effects_at_rest_hear_what_is_to_be_played_ahead_of_it():
    """Each stem before its gain, through switches and a jump: what comes in ahead is played just
    so long after, whatever the state has turned to meanwhile."""
    song, rng = analysis(), np.random.default_rng(3)
    stems = {name: rng.integers(-3000, 3000, size=(frame(SECONDS), 2), dtype=np.int16)
             for name in STEMS}  # fmt: skip
    effects = Heard()
    music = Mixer(stems, RATE, song, effects, played_straight(song))
    play(music, END_S - START_S + 3.0, [(0.2, c.FOCUS), (9.0, c.REST), (16.9, c.FOCUS)])
    came, gains = np.concatenate(effects.came, axis=1), np.concatenate(effects.gains, axis=1)
    sounds = np.swapaxes(music.measured().sounds, 0, 1)
    np.testing.assert_allclose(came[:, : -effects.ahead] * gains[:, :, None], sounds, atol=1e-7)
    first = stems["drums"][frame(START_S) : frame(START_S) + effects.ahead] / FULL_SCALE
    assert np.array_equal(effects.came[0][STEMS.index("drums")], first)


def test_stems_louder_together_than_full_scale_are_cut_at_it():
    music = mixer(level=FULL_SCALE - 1)
    music.want(c.FOCUS)
    out = play(music, 1.5)  # all four in focus, from the beat at 1.5 s of the song
    assert out.max() == 1.0
    music = mixer(level=-(FULL_SCALE - 1))
    music.want(c.FOCUS)
    assert play(music, 1.5).min() == -1.0
