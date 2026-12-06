"""song_mixer: which stems of a song are heard when, how they come and go, and how the song
goes on through its jumps.

The song of these tests is 20 s at RATE, its beats every half second from START_S to END_S,
where it sounds, in bars of four, its vocals pausing where PAUSES says. Each bar sounds a little
unlike the one before (DRIFT_DB) and plays a chord none near it plays: its bed is one riff with
no seam to go back at, so that at rest the song plays on as in focus, and after its last beat
jumps back to its first (conductor). Each stem is a constant LEVEL, and the music is played once
per stem with only that stem sounding, so that the output is that stem's gain; the music does not
step back at rest (Unaffected) but where a test says so.
"""

import numpy as np
import pytest

from adamus import constants as c
from adamus.realtime.rest_effects import RestEffects
from adamus.realtime.song_mixer import (
    CARRY_S,
    JUMP_FADE_S,
    LEAD_S,
    LINE_WAIT_S,
    MAX_WAIT_S,
    OUT_WAIT_S,
    SET_IN_S,
    SLOW_FADE_S,
    VOCAL_FADE_S,
    Decision,
    Mixer,
    Share,
)
from adamus.riffs import BAR_BEATS
from adamus.session_format import JUMP, METER, METER_HZ, START, SWITCH, VOCALS_CHANGE
from adamus.song_analysis import Analysis
from adamus.song_library import FULL_SCALE
from tests.support import bar_songs
from tests.support.bar_songs import PITCH_CLASSES
from tests.support.synthetic_songs import STEMS

RATE = 1000
SECONDS = 20.0
BEAT_S = 0.5
START_S, END_S = 1.0, 19.0
BEATS = np.arange(START_S, END_S + BEAT_S / 2, BEAT_S).tolist()
DRIFT_DB = 1.0  # each bar sounds this much louder than the bar before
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

    def apply(self, sound: np.ndarray, direct: np.ndarray) -> np.ndarray:
        return sound


def frame(seconds: float) -> int:
    return round(seconds * RATE)


def analysis(beats=BEATS, pauses=PAUSES, unheard=None, names=STEMS, power=POWER, gaps=None):
    """The song of these tests; its vocals stop between words only where they pause, unless
    ``gaps`` says where."""
    count = len(beats) - 1
    bars = range(-(-count // BAR_BEATS))
    downbeats, sound, harmony = bar_songs.features(
        count, [[bar * DRIFT_DB] for bar in bars], [bar % PITCH_CLASSES for bar in bars], names
    )
    return Analysis(
        beats=beats, downbeats=downbeats, pauses=pauses, gaps=pauses if gaps is None else gaps,
        unheard={name: (unheard or {}).get(name, []) for name in names},
        register={name: REGISTER[name] for name in names},
        power=beat_power(beats, unheard or {}, names, power), sound=sound, harmony=harmony,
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
    """The stems, those ``sounding`` at ``level``, ``silent`` saying where a stem is not."""
    stems = {name: np.full((frame(SECONDS), 2), level if name in sounding else 0, dtype=np.int16)
             for name in names}  # fmt: skip
    for name, stretches in (silent or {}).items():
        for a, b in stretches:
            stems[name][frame(a) : frame(b)] = 0
    return stems


def mixer(sounding=STEMS, **given):
    level = given.pop("level", LEVEL)
    silent = given.pop("silent", None)
    rest_effects = given.pop("rest_effects", Unaffected(RATE, 1.0, 1.0))
    names = given.get("names", STEMS)
    stems = stems_of(sounding, level, names, silent)
    return Mixer(stems, RATE, analysis(**given), rest_effects)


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
    """The gain of the vocals over ``seconds`` of output, they alone sounding."""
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


REST_GAINS = {"drums": 0.0, "bass": 1.0, "other": 1.0, "vocals": 0.0}  # its bed alone
BEFORE_LINE_S = LEAD_S + VOCAL_FADE_S  # the vocals begin to come in this long before a line
# In focus from the first beat, the vocals are in by here, in the output: LEAD_S before their line
# at 4 s of the song, where the pause from 3 s ends.
IN_BY = 4.0 - START_S - LEAD_S


def test_a_bed_too_loud_against_the_song_plays_quieter_at_rest():
    """All four as loud: the bass and the other are half the song, 3 dB under it, not 4."""
    heard = gains(2.0, [(0.2, c.FOCUS)], power=dict.fromkeys(POWER, 1.0))
    quieter = np.sqrt(2 * 10**-0.4)
    assert at(heard, 0.3) == pytest.approx({"drums": 0.0, "bass": quieter, "other": quieter,
                                            "vocals": 0.0}, abs=0.01)  # fmt: skip
    assert at(heard, 1.5)["bass"] == 1.0  # all of it in focus


def test_the_music_starts_at_the_first_beat_of_the_song_with_the_stems_of_rest():
    assert at(gains(0.4), 0.0) == REST_GAINS
    started = decisions([], 0.1)
    assert [(d.kind, d.state, d.song_s) for d in started] == [(START, c.REST, START_S)]


def test_a_switch_moves_the_instruments_at_the_next_beat_over_that_beat():
    heard = gains(2.0, [(0.2, c.FOCUS)])  # told at 1.2 s of the song; its next beat at 1.5 s
    assert at(heard, 0.49) == REST_GAINS  # not before the beat
    halfway = at(heard, 0.75)
    assert halfway["drums"] == pytest.approx(np.sqrt(0.5), abs=0.01)  # equal power
    assert {name: at(heard, 1.0)[name] for name in ("drums", "bass", "other")} == {
        "drums": 1.0, "bass": 1.0, "other": 1.0}  # fmt: skip
    switch = decisions([(0.2, c.FOCUS)], 2.0)[1]
    assert switch == Decision(SWITCH, c.FOCUS, 1.5)  # at the beat after it was told, 0.5 s in


def test_the_instruments_move_over_the_beat_they_switch_at_however_long_it_is():
    beats = [1.0, 1.5, 2.3, 2.8, *np.arange(3.3, END_S, BEAT_S)]  # a beat of 0.8 s from 1.5 s
    drums = gains(2.0, [(0.2, c.FOCUS)], beats=beats)["drums"]
    assert drums[frame(0.5 + 0.4)] == pytest.approx(np.sqrt(0.5), abs=0.01)  # halfway through it
    assert drums[frame(1.3)] == 1.0


def test_the_instruments_move_over_a_beat_longer_than_the_slow_fade_seconds_on():
    beats = [beat for beat in BEATS if not 9.0 < beat < 12.0]  # one of 3 s from 9 s of the song
    drums = gains(11.5, [(7.7, c.FOCUS)], beats=beats)["drums"]
    assert drums[frame(8.0 + 1.5)] == pytest.approx(np.sqrt(0.5), abs=0.01)  # halfway through it
    assert drums[frame(8.0) - 1] == 0.0 and drums[frame(11.0)] == 1.0


def test_the_vocals_come_in_just_before_the_line_that_begins_next():
    """Focus at the beat at 1.5 s of the song: the next line begins at 4 s, where their pause
    ends, within LINE_WAIT_S; they come in over VOCAL_FADE_S to be in LEAD_S before it, not
    mid-line nor mid-word, as they were heard to (2026-12-04)."""
    assert 4.0 - 1.5 <= LINE_WAIT_S
    vocals = gains(3.5, [(0.2, c.FOCUS)])["vocals"]
    begin = IN_BY - VOCAL_FADE_S
    assert np.all(vocals[: frame(begin)] == 0.0)
    assert vocals[frame(begin + VOCAL_FADE_S / 2)] == pytest.approx(np.sqrt(0.5), abs=0.01)
    assert vocals[frame(IN_BY)] == 1.0
    change = decisions([(0.2, c.FOCUS)], 3.5)[2]
    assert (change.kind, change.state) == (VOCALS_CHANGE, c.FOCUS)
    assert change.song_s == pytest.approx(begin + START_S)


def test_in_a_pause_the_vocals_still_wait_for_its_line():
    """Focus told at 3.2 s of the song, within the pause: from its beat they stay out until just
    before the line at 4 s."""
    vocals = gains(3.0, [(2.2, c.FOCUS)])["vocals"]
    assert np.all(vocals[: frame(IN_BY - VOCAL_FADE_S)] == 0.0) and vocals[frame(IN_BY)] == 1.0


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


@pytest.mark.parametrize(("begin", "carried"), [(6.5, True), (7.4, True), (7.5, False)])
def test_going_to_rest_the_vocals_sing_through_a_break_the_rest_falls_silent_in_before_they_are_out(
    begin, carried
):
    """Rest at the beat at 5.5 s, no pause within OUT_WAIT_S: they would be out by 7.5 s. Where
    the rest falls silent for a second before then, as Winner's at 0:54.9 while its vocals sing
    on alone, they sing through it and fade from its end: music gone silent just after the switch
    was heard as cut off (2026-12-05). A break they would be out by changes nothing."""
    sung = vocals(11.0, TO_REST_AT_5_5, unheard=silent_rest(begin, begin + 1.0))
    if carried:
        after = begin + 1.0 - START_S
        assert np.all(sung[frame(4.5) : frame(after)] == 1.0)
        assert 0.0 < sung[frame(after + SLOW_FADE_S / 2)] < 1.0
        assert sung[frame(after + SLOW_FADE_S)] == 0.0
    else:
        assert np.array_equal(sung, vocals(11.0, TO_REST_AT_5_5))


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


def test_the_vocals_sing_through_a_break_exactly_as_long_as_they_carry():
    """From 6 s, a bar of the song half silent on either side, as below."""
    sung = vocals(11.0, TO_REST_AT_5_5, unheard=silent_rest(6.0, 6.0 + CARRY_S))
    assert np.all(sung[frame(4.5) : frame(6.0 + CARRY_S - START_S)] == 1.0)


def test_going_to_rest_the_vocals_pausing_before_a_break_are_out_before_it():
    """Their phrase ends at 6 s, the rest falls silent from 6.5 s: they go out in their pause."""
    pauses = [*PAUSES, [6.0, 6.3]]
    sung = vocals(11.0, TO_REST_AT_5_5, unheard=silent_rest(6.5, 7.5), pauses=pauses)
    assert np.array_equal(sung, vocals(11.0, TO_REST_AT_5_5, pauses=pauses))
    assert sung[frame(6.0 - START_S + VOCAL_FADE_S)] == 0.0


def test_the_vocals_sing_through_no_silence_of_the_rest_longer_than_they_carry():
    """A silence of the rest longer than CARRY_S (from 6 s, a bar of the song half silent on
    either side, so that the rest can still rest on it) is no break: they fade from the beat."""
    longer = vocals(11.0, TO_REST_AT_5_5, unheard=silent_rest(6.0, 6.1 + CARRY_S))
    assert longer[frame(FADED_BY)] == 0.0


def test_with_no_line_within_their_wait_the_vocals_come_in_at_the_next_gap_between_words():
    """Focus at the beat at 5.5 s of the song: the next line begins at 13 s, beyond LINE_WAIT_S;
    they come in at the breath between words at 6 s, just before the word after it, as waiting
    for a line kept them out through a whole focus at times (2026-12-04)."""
    assert 13.0 - 5.5 > LINE_WAIT_S
    into = vocals(6.0, [(4.2, c.FOCUS)], gaps=[*PAUSES, [6.0, 6.3]])
    begin = 6.3 - BEFORE_LINE_S - START_S
    assert np.all(into[: frame(begin)] == 0.0) and into[frame(begin + VOCAL_FADE_S)] == 1.0


def test_the_vocals_wait_and_fade_as_long_as_the_owner_chose():
    """Going out, a line ends within 3 s, else a 2 s fade (2026-12-01); coming in, a line begins
    within 3 s (heard 2026-12-04)."""
    assert (OUT_WAIT_S, SLOW_FADE_S, LINE_WAIT_S) == (3.0, 2.0, 3.0)


def test_the_vocals_never_come_in_within_a_word():
    """No line begins and no gap between words comes along the way: in focus they stay out."""
    sung = vocals(END_S - START_S, [(0.2, c.FOCUS)], pauses=[[0.0, 1.0], [19.0, 20.0]])
    assert np.all(sung == 0.0)


def test_the_pauses_are_looked_for_along_the_way_the_song_goes_on_after_its_jump():
    """Focus at the beat at 18.5 s of the song: past its end it goes on from its first beat,
    where the line at 3 s of the song begins 2.5 s on: they come in just before it."""
    vocals = gains(20.0, [(17.2, c.FOCUS)], pauses=[[0.0, 1.0], [2.0, 3.0]])["vocals"]
    line = END_S - START_S + 3.0 - START_S  # in the output
    assert np.all(vocals[: frame(line - BEFORE_LINE_S)] == 0.0)
    assert vocals[frame(line - LEAD_S)] == 1.0


def test_the_vocals_change_within_a_pause_shorter_than_their_fade():
    vocals = gains(2.5, [(0.2, c.FOCUS)], pauses=[[0.0, 1.0], [3.0, 3.03]])["vocals"]
    assert vocals[frame(2.03)] == 1.0  # in, as the pause ends


def test_a_switch_back_before_the_pause_calls_the_vocals_off():
    states = [(0.2, c.FOCUS), (0.7, c.REST)]
    assert np.all(gains(4.0, states)["vocals"] == 0.0)
    assert [d.kind for d in decisions(states, 4.0)] == [START, SWITCH, SWITCH]


def test_vocals_faded_out_by_the_beat_come_in_again_as_after_any_switch():
    """Rest at the beat at 5.5 s of the song fades them out over SLOW_FADE_S, to the beat at 7.5 s;
    focus at that beat: they are out, not fading, and come in just before the line at 13 s, a gap
    at 16.5 s left to go out in before the jump at the song's end."""
    gaps = [*PAUSES[:3], [16.5, 17.0], PAUSES[3]]
    sung = vocals(12.0, [(0.2, c.FOCUS), (4.2, c.REST), (6.2, c.FOCUS)], gaps=gaps)
    begin = 13.0 - BEFORE_LINE_S - START_S
    assert sung[frame(6.5) - 1] > 0.0 and np.all(sung[frame(6.5) : frame(begin)] == 0.0)
    assert sung[frame(begin + VOCAL_FADE_S)] == 1.0


@pytest.mark.parametrize("focus_s", [7.3, 7.1])
def test_vocals_under_half_as_loud_where_focus_comes_back_fade_out_and_wait_for_a_line(focus_s):
    """Rest at the beat at 5.5 s of the song fades them out over SLOW_FADE_S; focus at the beat at
    7.3 s, 1.8 s into the fade, or at 7.1 s, where they are under half as loud: they fade on out,
    and come in just before the line at 13 s, not at once."""
    gaps = [*PAUSES[:3], [16.5, 17.0], PAUSES[3]]
    states = [(0.2, c.FOCUS), (4.2, c.REST), (6.05, c.FOCUS)]
    sung = vocals(12.0, states, beats=beats_with(focus_s), gaps=gaps)
    focus = frame(focus_s - START_S)
    assert 0.0 < sung[focus] < 0.5 and np.all(np.diff(sung[focus : frame(6.5)]) <= 0.0)
    begin = 13.0 - BEFORE_LINE_S - START_S
    assert np.all(sung[frame(6.5) : frame(begin)] == 0.0)
    assert sung[frame(begin + VOCAL_FADE_S)] == 1.0


def test_a_line_exactly_as_far_as_their_wait_is_waited_for_and_one_further_is_not():
    """Focus at the beat at 1.5 s of the song, a breath between words at 2 s: a line beginning
    LINE_WAIT_S on is waited for; one a moment further is not, and they come in at the breath,
    over it, as it is shorter than their fade and lead."""
    line = 1.5 + LINE_WAIT_S
    for line_s, in_by in ((line, line - LEAD_S), (line + 0.1, 2.1)):
        pauses = [[0.0, 1.0], [line_s - 0.5, line_s], [19.0, 20.0]]
        given = {"pauses": pauses, "gaps": sorted([*pauses, [2.0, 2.1]])}
        sung = vocals(line_s - START_S, [(0.2, c.FOCUS)], **given)
        assert np.all(sung[: frame(in_by - VOCAL_FADE_S - START_S)] == 0.0)
        assert sung[frame(in_by - START_S)] == 1.0


def test_vocals_still_singing_as_they_fade_out_come_back_at_once_from_where_they_are():
    """Rest at the beat at 5.5 s of the song, no pause within OUT_WAIT_S: they fade out over
    SLOW_FADE_S; focus again at the next beat, still more than half as loud: they come back at
    once, from where they are, never a step."""
    assert 12.0 - 5.5 > OUT_WAIT_S
    sung = vocals(6.0, [(0.2, c.FOCUS), (4.2, c.REST), (4.7, c.FOCUS)])
    assert sung[frame(5.0)] == pytest.approx(np.sqrt(1 - 0.5 / SLOW_FADE_S), abs=0.01)
    assert sung[frame(5.0 + VOCAL_FADE_S)] == 1.0
    assert np.all(np.abs(np.diff(sung[frame(IN_BY) :])) < 0.01)


def test_vocals_exactly_half_as_loud_where_focus_comes_back_come_back_at_once():
    """Focus at the beat at 7 s of the song, 1.5 s into their fade, where they are half as loud."""
    sung = vocals(6.5, [(0.2, c.FOCUS), (4.2, c.REST), (5.7, c.FOCUS)])
    assert sung[frame(6.0) - 1] == pytest.approx(0.5, abs=0.01)
    assert sung[frame(6.0 + VOCAL_FADE_S)] == 1.0


def test_vocals_turned_back_while_coming_in_in_a_pause_go_back_within_it():
    """In focus they come in just before the line at 4 s of the song; rest at a beat at 3.9 s, as
    they come in, turns them back within the pause, not over SLOW_FADE_S into the line."""
    states = [(0.2, c.FOCUS), (IN_BY - VOCAL_FADE_S, c.REST)]
    sung = vocals(3.5, states, beats=beats_with(3.9))
    assert sung[frame(2.9)] > 0.5 and sung[frame(3.0)] == 0.0


def test_the_vocals_follow_the_instruments_not_a_switch_still_waiting_for_its_beat():
    """In focus the vocals come in just before the line at 4 s of the song; rest is told at 3.8 s,
    which the instruments take up at the beat at 4 s: until then the vocals come in, as they play,
    and fade out from there."""
    sung = vocals(3.0 + SLOW_FADE_S, [(0.2, c.FOCUS), (2.8, c.REST)])
    assert sung[frame(IN_BY)] == 1.0 and sung[frame(3.0 + SLOW_FADE_S) - 1] < 0.1


def test_the_song_never_ends_it_jumps_on_and_is_never_silent():
    heard = gains(2 * (END_S - START_S) + 1.0)
    assert all(np.all(heard[name] == REST_GAINS[name]) for name in STEMS)
    jumped = [d for d in decisions([], END_S - START_S + 0.2) if d.kind == JUMP]
    assert jumped == [Decision(JUMP, c.REST, START_S)]  # back to its first beat


def test_a_jump_fades_the_beat_it_leaves_out_and_the_one_it_goes_to_in_before_it():
    """Before the first beat of the song, where the jump goes to, the other instruments are
    silent: over the fade they come in as nothing, and the beat after it is heard whole."""
    music = mixer(("other",), silent={"other": [[0.0, START_S]]})
    other = play(music, END_S - START_S + 0.1) * FULL_SCALE / LEVEL
    fade, end = frame(JUMP_FADE_S), frame(END_S - START_S)
    assert np.all(other[: end - fade] == 1.0) and np.all(other[end:] == 1.0)
    leaving = 1 - np.arange(1, fade + 1) / fade  # the coming beat silent: only the leaving one
    assert other[end - fade : end] == pytest.approx(leaving, abs=1e-6)


def test_a_jump_between_beats_that_sound_alike_is_not_heard():
    out = play(mixer(("other",)), END_S - START_S + 1.0) * FULL_SCALE / LEVEL
    assert np.all(out == 1.0)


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


def test_in_focus_before_a_jump_that_cuts_them_the_vocals_come_in_where_they_can_sing_a_while():
    """Focus at the beat at 11 s of the song: a line at 13 s, the jump that cuts them at 19 s,
    6 s after it, a gap before it at 17 s: in before the line, out at the gap, back after the
    jump before the line at 4 s of the song."""
    pauses = [[0.0, 1.0], [3.0, 4.0], [12.0, 13.0]]
    vocals = gains(21.0, [(9.7, c.FOCUS)], pauses=pauses, gaps=[*pauses, [17.0, 17.5]])["vocals"]
    line, after = 13.0 - START_S, END_S - START_S + 4.0 - START_S  # in the output
    assert vocals[frame(line - BEFORE_LINE_S) - 1] == 0.0 and vocals[frame(line - LEAD_S)] == 1.0
    assert vocals[frame(15.9)] == 1.0 and vocals[frame(16.0 + VOCAL_FADE_S)] == 0.0
    assert vocals[frame(after - BEFORE_LINE_S) - 1] == 0.0 and vocals[frame(after - LEAD_S)] == 1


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


def test_in_focus_the_vocals_come_in_before_a_jump_that_cuts_them_only_to_sing_a_while():
    """Focus at the beat at 13 s of the song, the jump that cuts them at 19 s: a line beginning
    OUT_WAIT_S before a gap before the jump is one to come in before, to go out at the gap; one
    beginning a moment later is not, nor one beginning where the fade into the jump does: they come
    in after the jump, before the line at 4 s of the song."""
    states = [(11.7, c.FOCUS)]
    long_before = [[0.0, 1.0], [3.0, 4.0], [14.5, 15.0]]
    for gap_s, comes_in in ((15.0 + OUT_WAIT_S, True), (15.0 + OUT_WAIT_S - 0.1, False)):
        gaps = [*long_before[:2], [gap_s, gap_s + 0.5]]  # where they go out again
        sung = vocals(15.0, states, pauses=long_before, gaps=gaps)
        line = long_before[2][1] - START_S  # in the output
        assert np.all(sung[: frame(line - BEFORE_LINE_S)] == 0.0)
        assert sung[frame(line - LEAD_S)] == float(comes_in)
    at_the_fade = [END_S - JUMP_FADE_S, END_S]
    after = vocals(21.0, states, pauses=[[0.0, 1.0], [3.0, 4.0], at_the_fade])
    line = END_S - START_S + 4.0 - START_S
    assert np.all(after[: frame(line - BEFORE_LINE_S)] == 0.0) and after[frame(line - LEAD_S)] == 1


def test_a_jump_that_cuts_them_max_wait_ahead_lets_the_vocals_out_at_the_last_gap_before_it():
    """The fade into the jump begins MAX_WAIT_S after the beat at 10.98 s of the song; the last
    gap before it, at 11 s, is at once: they go out there, not over SLOW_FADE_S before the jump."""
    assert CUT - MAX_WAIT_S == 10.98 - START_S
    gaps = [[0.0, 1.0], [3.0, 4.0], [11.0, 11.3]]
    sung = vocals(11.0, [(0.2, c.FOCUS)], beats=beats_with(10.98), gaps=gaps)
    assert sung[frame(9.99)] == 1.0 and np.all(sung[frame(10.0 + VOCAL_FADE_S) :] == 0.0)


def test_before_a_jump_that_cuts_them_the_vocals_go_out_in_a_gap_beginning_where_its_fade_does():
    gaps = [[0.0, 1.0], [3.0, 4.0], [END_S - JUMP_FADE_S, END_S]]
    sung = vocals(END_S - START_S, [(0.2, c.FOCUS)], gaps=gaps)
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
    assert sung[frame(16.6)] == pytest.approx(np.sqrt(1 - 0.62 / SLOW_FADE_S), abs=0.01)
    assert sung[frame(CUT)] == 0.0


def test_singing_on_to_a_pause_in_focus_again_slow_fade_before_a_jump_they_fade_out_by_it():
    """Rest at the beat at 16.5 s of the song: they sing on to their pause at 18 s; focus again
    at the beat at 16.98 s, SLOW_FADE_S before the jump's fade: the jump would cut them, and no
    gap is near, so they fade out by it from there."""
    states = [(0.2, c.FOCUS), (15.2, c.REST), (15.7, c.FOCUS)]
    pauses = [[0.0, 1.0], [3.0, 4.0], [18.0, 18.5]]
    given = {"beats": beats_with(16.98), "pauses": pauses,
             "gaps": pauses[:2]}  # fmt: skip
    sung = vocals(END_S - START_S, states, **given)
    assert np.all(sung[frame(IN_BY) : frame(CUT - SLOW_FADE_S) + 1] == 1.0)
    assert sung[frame(CUT - SLOW_FADE_S / 2)] == pytest.approx(np.sqrt(0.5), abs=0.01)
    assert sung[frame(CUT)] == 0.0


def test_at_rest_the_music_goes_where_its_conductor_says_and_focus_on_from_where_it_is():
    """TWO_RIFFS (bar_songs) at rest, from its bar 3 at 6 s of the song: at the end of its riff of
    A B, at 20 s of the song and 14 s of output, it goes back to bar 4, at 8 s; focus taken up at
    the beat a second before goes on into bar 10 instead, the way planned at rest given up."""
    song = bar_songs.told(bar_songs.TWO_RIFFS)
    stems = {bar_songs.BED: np.full((frame(len(song.beats) * BEAT_S), 2), LEVEL, dtype=np.int16)}

    def heard(states):
        music = Mixer(stems, RATE, song, Unaffected(RATE, 1.0, 1.0))
        play(music, 14.5, states)
        return [(d.kind, d.song_s) for d in decisions_of(music)]

    assert heard([]) == [(START, 6.0), (JUMP, 8.0)]
    assert heard([(12.9, c.FOCUS)]) == [(START, 6.0), (SWITCH, 19.0)]
    assert heard([(13.4, c.FOCUS)]) == [(START, 6.0), (SWITCH, 19.5)]  # at its last beat


def test_the_music_begins_on_a_riff_its_rest_can_rest_on_and_goes_back_to_it_at_the_end():
    """From 6 to 11 s of the song only its drums and vocals sound, its bed silent: the music
    begins at the first bar after, at 11 s, and after the song's last beat goes on from there."""
    bare = {"bass": [[6.0, 11.0]], "other": [[6.0, 11.0]]}
    music = mixer(unheard=bare)
    play(music, 2 * (END_S - 11.0) + 0.5)
    found = [(d.kind, d.song_s) for d in decisions_of(music) if d.kind in (START, JUMP)]
    assert found == [(START, 11.0), (JUMP, 11.0), (JUMP, 11.0)]


def test_at_rest_a_song_plays_its_bed_alone_whichever_stems_carry_it_and_without_vocals_too():
    """The piano, the bass and the guitar are heard all along: they are its bed, the drums
    never; 6.4 dB under the drums, they play at rest as in focus."""
    names = ("piano", "drums", "bass", "guitar")
    loud = {**POWER, "drums": 3.0}
    heard = gains(3.0, [(1.2, c.FOCUS)], names=names, pauses=[], power=loud)
    assert at(heard, 0.5) == {"piano": 1.0, "drums": 0.0, "bass": 1.0, "guitar": 1.0}
    assert at(heard, 2.5) == dict.fromkeys(names, 1.0)


def test_each_stem_is_measured_as_it_played_slice_by_slice_in_the_order_of_the_song():
    music = mixer()
    play(music, 2.0, [(0.2, c.FOCUS)])
    measured, _ = music.measured()
    rows = measured.reshape(-1, len(STEMS), len(METER))
    taken_again, _ = music.measured()
    assert len(rows) == 2.0 * METER_HZ and len(taken_again) == 0  # taken once
    drums = rows[:, STEMS.index("drums")]
    assert np.all(drums[:50, :2] == 0) and drums[-1, 2] == 1.0  # silent at rest, then in
    assert drums[-1, 1] == pytest.approx(LEVEL / FULL_SCALE)
    heard = gains(2.0, [(0.2, c.FOCUS)])["drums"]  # coming in over 0.5 to 1 s
    for at_s in (0.6, 0.75, 0.9):  # the gain it played at the last frame of the slice
        assert drums[row(at_s), 2] == pytest.approx(heard[frame(at_s) - 1], abs=1e-6)


def test_the_meter_has_its_rows_a_second_whatever_the_rate_of_the_output():
    rate = 1050  # not a whole number of frames a row
    stems = {name: np.full((round(SECONDS * rate), 2), LEVEL, dtype=np.int16) for name in STEMS}
    music = Mixer(stems, rate, analysis(), Unaffected(rate, 1.0, 1.0))
    music.render(3 * rate)
    assert [len(measured) for measured in music.measured()] == [3 * METER_HZ] * 2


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
    _, measured = music.measured()
    return measured


def row(seconds: float) -> int:
    """The row of the stems' meter that ends at ``seconds``, measured at the frame before."""
    return round(seconds * METER_HZ) - 1


def test_the_music_goes_through_the_effects_at_rest_from_its_start():
    assert np.all(through([], 2.0) == 1.0)


def test_the_effects_lift_with_the_instruments_over_the_beat_they_come_in_at_on_their_curve():
    heard = gains(2.0, [(0.2, c.FOCUS)])  # the next beat at 0.5 s of output
    measured = through([(0.2, c.FOCUS)], 2.0)
    assert measured[row(0.5)] == 1.0  # not before the beat
    for at_s in (0.6, 0.75, 0.9, 1.0):
        assert measured[row(at_s)] == pytest.approx(1 - heard["drums"][frame(at_s) - 1], abs=1e-6)
    assert np.all(measured[row(1.0) + 1 :] == 0.0)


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
    """Focus, rest and focus a beat apart: it turns each time without a jump, lifting over one
    beat from wherever it had come to."""
    states = [(0.2, c.FOCUS), (1.2, c.REST), (1.7, c.FOCUS), (2.2, c.REST), (2.7, c.FOCUS)]
    measured = through(states, 5.0)
    steps = np.abs(np.diff(measured))
    assert steps.max() < 0.25  # each 10 ms; no jump back to where it began
    turned = row(2.0)  # rest from 1.5 s set in for half a beat before focus at 2.0 s
    assert 0.0 < measured[turned] < 1.0
    assert np.all(measured[row(3.5) + 1 :] == 0.0)  # in focus a beat after the last turn


def test_at_rest_the_bed_is_raised_by_its_makeup_gains_and_in_focus_as_it_is():
    """A constant stem passes the effects whole and is all bass, so the bed reads the makeup
    gain of its bass at rest."""
    effects = RestEffects(RATE, 2.5, 2.0)
    heard = play(mixer(("bass",), rest_effects=effects), 2.0, [(0.2, c.FOCUS)])
    gain = heard * FULL_SCALE / LEVEL
    assert gain[frame(0.4)] == pytest.approx(2.0, abs=1e-3)
    assert gain[frame(1.5)] == pytest.approx(1.0, abs=1e-3)


def test_stems_louder_together_than_full_scale_are_cut_at_it():
    music = mixer(level=FULL_SCALE - 1)
    music.want(c.FOCUS)
    out = play(music, 1.5)  # all four in focus, from the beat at 1.5 s of the song
    assert out.max() == 1.0
    music = mixer(level=-(FULL_SCALE - 1))
    music.want(c.FOCUS)
    assert play(music, 1.5).min() == -1.0
