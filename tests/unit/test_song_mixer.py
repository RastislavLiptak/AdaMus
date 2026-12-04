"""song_mixer: which stems of a song are heard when, how they come and go, and how the song
goes on through its jumps.

The song of these tests is 20 s at RATE, its beats every half second from START_S to END_S,
where it sounds, its vocals pausing where PAUSES says; after its last beat it jumps back to its
first (BACK_TO_START), so that it plays on. Each stem is a constant LEVEL, and the music is
played once per stem with only that stem sounding, so that the output is that stem's gain; the
music is not occluded (Unoccluded) but where a test says so.
"""

import numpy as np
import pytest

from adamus import constants as c
from adamus.realtime.occlusion import Occlusion
from adamus.realtime.song_mixer import (
    JUMP_FADE_S,
    MAX_WAIT_S,
    OCCLUSION_S,
    OUT_WAIT_S,
    SLOW_FADE_S,
    VOCAL_FADE_S,
    Decision,
    Mixer,
    Share,
)
from adamus.session_format import JUMP, METER, METER_HZ, START, SWITCH, VOCALS_CHANGE
from adamus.song_analysis import Analysis
from adamus.song_library import FULL_SCALE
from tests.support.synthetic_songs import STEMS

RATE = 1000
SECONDS = 20.0
BEAT_S = 0.5
START_S, END_S = 1.0, 19.0
BEATS = np.arange(START_S, END_S + BEAT_S / 2, BEAT_S).tolist()
LAST = len(BEATS) - 2  # the last beat, which lasts until END_S
BACK_TO_START = [[LAST, 0, 1]]
PAUSES = [[0.0, 1.0], [3.0, 4.0], [12.0, 13.0], [19.0, 20.0]]
LEVEL = FULL_SCALE // 2
# How high each stem sounds (Hz): the bass and the other instruments, and the piano, low enough
# to be the bed with the bass; the guitar not.
REGISTER = {"drums": 3000.0, "bass": 100.0, "other": 500.0, "piano": 800.0, "guitar": 2000.0,
            "vocals": 2000.0}  # fmt: skip
# How loud each sounds: the drums and the vocals loud over the rest, which plays at full
POWER = {"drums": 1.0, "vocals": 1.0, "bass": 0.1, "other": 0.1, "piano": 0.1, "guitar": 0.1}
# The same song with a beat of 0.2 s, shorter than the vocals' slow fade, so that a switch can
# come while they fade.
QUICK = np.arange(START_S, END_S + 0.1, 0.2).tolist()
QUICK_BACK = [[len(QUICK) - 2, 0, 1]]


class Unoccluded(Occlusion):
    """Occludes nothing: the output is the gains of the stems, as they are."""

    def apply(self, sound: np.ndarray, direct: np.ndarray) -> np.ndarray:
        return sound


def frame(seconds: float) -> int:
    return round(seconds * RATE)


def analysis(beats=None, jumps=None, pauses=PAUSES, unheard=None, names=STEMS, power=POWER,
             gaps=None):  # fmt: skip
    """The song of these tests; its vocals stop between words only where they pause, unless
    ``gaps`` says where."""
    return Analysis(
        beats=BEATS if beats is None else beats,
        jumps=BACK_TO_START if jumps is None else jumps,
        pauses=pauses,
        gaps=pauses if gaps is None else gaps,
        unheard={name: (unheard or {}).get(name, []) for name in names},
        register={name: REGISTER[name] for name in names},
        power=beat_power(BEATS if beats is None else beats, unheard or {}, names, power),
    )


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


def mixer(sounding=STEMS, seed=0, **given):
    level = given.pop("level", LEVEL)
    silent = given.pop("silent", None)
    occlusion = given.pop("occlusion", Unoccluded(RATE, 1.0))
    names = given.get("names", STEMS)
    stems = stems_of(sounding, level, names, silent)
    return Mixer(stems, RATE, analysis(**given), np.random.default_rng(seed), occlusion)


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
    drums = gains(2.0, [(0.2, c.FOCUS)], beats=beats, jumps=[[len(beats) - 2, 0, 1]])["drums"]
    assert drums[frame(0.5 + 0.4)] == pytest.approx(np.sqrt(0.5), abs=0.01)  # halfway through it
    assert drums[frame(1.3)] == 1.0


def test_the_instruments_move_over_a_beat_longer_than_the_slow_fade_seconds_on():
    beats = [beat for beat in BEATS if not 9.0 < beat < 12.0]  # one of 3 s from 9 s of the song
    drums = gains(11.5, [(7.7, c.FOCUS)], beats=beats, jumps=[[len(beats) - 2, 0, 1]])["drums"]
    assert drums[frame(8.0 + 1.5)] == pytest.approx(np.sqrt(0.5), abs=0.01)  # halfway through it
    assert drums[frame(8.0) - 1] == 0.0 and drums[frame(11.0)] == 1.0


def test_the_vocals_wait_for_the_next_pause_and_come_in_inside_it():
    vocals = gains(3.5, [(0.2, c.FOCUS)])["vocals"]  # their next pause at 3 s of the song
    assert np.all(vocals[: frame(2.0)] == 0.0)  # mid-phrase: still out
    halfway = vocals[frame(2.0 + VOCAL_FADE_S / 2)]
    assert halfway == pytest.approx(np.sqrt(0.5), abs=0.01)  # over VOCAL_FADE_S, equal power
    assert vocals[frame(2.0 + VOCAL_FADE_S)] == 1.0  # in, well before the pause ends
    change = decisions([(0.2, c.FOCUS)], 3.5)[2]
    assert (change.kind, change.state, change.song_s) == (VOCALS_CHANGE, c.FOCUS, 3.0)


def test_in_a_pause_the_vocals_change_at_the_beat():
    vocals = gains(3.0, [(2.2, c.FOCUS)])["vocals"]  # told at 3.2 s of the song, in a pause
    assert vocals[frame(2.49)] == 0.0 and vocals[frame(2.5 + VOCAL_FADE_S)] == 1.0


def test_going_to_rest_the_vocals_sing_on_to_their_next_pause():
    states = [(0.2, c.FOCUS), (8.7, c.REST)]  # rest at the beat at 10 s of the song; a pause at 12
    assert 12.0 - 10.0 <= OUT_WAIT_S
    vocals = gains(12.0, states)["vocals"]
    assert np.all(vocals[frame(8.0) : frame(11.0)] == 1.0)  # the phrase is not cut
    assert vocals[frame(11.0 + VOCAL_FADE_S)] == 0.0


def test_going_to_rest_the_vocals_finish_a_line_ending_soon_and_fade_through_a_longer_one():
    """A line cut off at a breath within it, or sung on for seconds, was heard as a fault
    (2026-12-01): rest at the beat at 9.5 s of the song, the line ends 2.5 s on, at 12 s: sung
    to its end; at the beat at 5.5 s, 6.5 s before, they fade from there, not out at a breath
    between words at 6 s."""
    assert 12.0 - 9.5 <= OUT_WAIT_S < 12.0 - 5.5
    gaps = [*PAUSES, [6.0, 6.3]]
    sung = gains(12.0, [(0.2, c.FOCUS), (8.2, c.REST)], gaps=gaps)["vocals"]
    assert np.all(sung[frame(2.2) : frame(11.0)] == 1.0) and sung[frame(11.0 + VOCAL_FADE_S)] == 0
    faded = gains(12.0, [(0.2, c.FOCUS), (4.2, c.REST)], gaps=gaps)["vocals"]
    assert 0.5 < faded[frame(5.0 + VOCAL_FADE_S)] < 1.0  # fading through the breath
    assert faded[frame(4.5 + SLOW_FADE_S)] == 0.0


def test_the_vocals_come_in_where_a_line_begins_seconds_later_not_at_a_breath():
    """Focus at the beat at 5.5 s of the song: a breath between words at 6 s, the next line at
    12 s, 6.5 s on, within MAX_WAIT_S: they come in there."""
    assert 12.0 - 5.5 <= MAX_WAIT_S
    into = gains(12.0, [(4.2, c.FOCUS)], gaps=[*PAUSES, [6.0, 6.3]])["vocals"]
    assert np.all(into[: frame(11.0)] == 0.0) and into[frame(11.0 + VOCAL_FADE_S)] == 1.0


def test_the_vocals_wait_and_fade_as_long_as_the_owner_chose():
    """Coming in, a line begins within 8 s; going out, it ends within 3 s; else a 2 s fade
    (2026-12-01)."""
    assert (MAX_WAIT_S, OUT_WAIT_S, SLOW_FADE_S) == (8.0, 3.0, 2.0)


def test_with_no_pause_near_the_vocals_fade_slowly_from_the_beat():
    seconds = 0.5 + SLOW_FADE_S + 0.5
    vocals = gains(seconds, [(0.2, c.FOCUS)], pauses=[[0.0, 1.0], [19.0, 20.0]])["vocals"]
    assert vocals[frame(0.5 + SLOW_FADE_S / 2)] == pytest.approx(np.sqrt(0.5), abs=0.01)
    assert vocals[frame(0.5 + SLOW_FADE_S)] == 1.0


def test_a_pause_further_than_the_vocals_wait_is_not_waited_for():
    beyond = 1.5 + MAX_WAIT_S + BEAT_S  # after the beat at 1.5 s of the song
    pauses = [[0.0, 1.0], [beyond, beyond + 0.5], [19.0, 20.0]]
    vocals = gains(0.5 + SLOW_FADE_S, [(0.2, c.FOCUS)], pauses=pauses)["vocals"]
    assert vocals[frame(0.5 + SLOW_FADE_S / 2)] == pytest.approx(np.sqrt(0.5), abs=0.01)


def test_the_pauses_are_looked_for_along_the_way_the_song_goes_on_after_its_jump():
    """Focus at the beat at 18.5 s of the song: past its end it goes on from its first beat,
    where the vocals pause from 2 s of the song, 1.5 s later: they wait for it."""
    pauses = [[0.0, 1.0], [2.0, 3.0]]
    vocals = gains(20.0, [(17.2, c.FOCUS)], pauses=pauses)["vocals"]
    assert np.all(vocals[: frame(19.0)] == 0.0)
    assert vocals[frame(19.0 + VOCAL_FADE_S)] == 1.0


def test_the_vocals_change_within_a_pause_shorter_than_their_fade():
    vocals = gains(2.5, [(0.2, c.FOCUS)], pauses=[[0.0, 1.0], [3.0, 3.03]])["vocals"]
    assert vocals[frame(2.03)] == 1.0  # in, as the pause ends


def test_a_switch_back_before_the_pause_calls_the_vocals_off():
    states = [(0.2, c.FOCUS), (0.7, c.REST)]
    assert np.all(gains(4.0, states)["vocals"] == 0.0)
    assert [d.kind for d in decisions(states, 4.0)] == [START, SWITCH, SWITCH]


def test_vocals_faded_out_by_the_beat_wait_for_the_next_pause_to_come_in_again():
    """Rest at the beat at 5.5 s of the song fades them out over SLOW_FADE_S, to the beat at 7.5 s;
    focus at that beat: they are out, not fading, and wait for the pause at 12 s."""
    sung = vocals(11.5, [(0.2, c.FOCUS), (4.2, c.REST), (6.2, c.FOCUS)])
    assert sung[frame(6.5) - 1] > 0.0 and np.all(sung[frame(6.5) : frame(11.0)] == 0.0)
    assert sung[frame(11.0 + VOCAL_FADE_S)] == 1.0


def test_a_pause_exactly_as_far_as_the_vocals_wait_is_waited_for():
    pauses = [[0.0, 1.0], [1.5 + MAX_WAIT_S, 2.0 + MAX_WAIT_S], [19.0, 20.0]]
    sung = vocals(9.0, [(0.2, c.FOCUS)], pauses=pauses)  # focus at the beat at 1.5 s of the song
    assert np.all(sung[: frame(8.5)] == 0.0) and sung[frame(8.5 + VOCAL_FADE_S)] == 1.0


def test_vocals_fading_through_a_phrase_turn_back_at_once_with_the_instruments():
    """Rest at the beat at 1.2 s (2.2 s of the song) has no pause within MAX_WAIT_S, so the
    vocals fade out from there; focus again at the next beat would find the pause at 10.3 s of
    the song, but they are in a phrase already."""
    states = [(0.1, c.FOCUS), (1.05, c.REST), (1.25, c.FOCUS)]
    assert 10.3 - 2.2 > MAX_WAIT_S >= 10.3 - 2.4
    quick = {"beats": QUICK, "jumps": QUICK_BACK, "pauses": [[0.0, 0.4], [10.3, 11.0]]}
    vocals = gains(1.4 + SLOW_FADE_S + 0.5, states, **quick)["vocals"]
    assert 0.0 < vocals[frame(1.4)] < 1.0 and vocals[frame(1.4 + SLOW_FADE_S)] == 1.0


def test_vocals_kept_fading_by_a_turning_state_change_within_a_pause_where_it_has_begun():
    """The state turns every 1.5 s, each time within their slow fade, so that they fade on
    through the phrases; focus at the beat at 10.5 s of the song, where a pause begins: they come
    in within it."""
    turns = [(0.2 + 1.5 * turn, (c.FOCUS, c.REST)[turn % 2]) for turn in range(7)]
    sung = vocals(10.0, turns, pauses=[[0.0, 1.0], [10.5, 11.5], [19.0, 20.0]])
    assert 0.0 < sung[frame(9.5)] < 1.0 and sung[frame(9.5 + VOCAL_FADE_S)] == 1.0


def test_vocals_turned_back_while_coming_in_in_a_pause_go_back_within_it():
    """In focus the vocals come in at the pause at 1.95 s of the song; rest at the beat at 2 s
    (1 s of output) turns them back within the pause, not over SLOW_FADE_S into the phrase."""
    states = [(0.2, c.FOCUS), (0.9, c.REST)]
    vocals = gains(2.0, states, pauses=[[0.0, 0.4], [1.95, 3.0]])["vocals"]
    assert vocals[frame(1.0)] > 0.5 and vocals[frame(1.0 + VOCAL_FADE_S)] == 0.0


def test_the_vocals_follow_the_instruments_not_a_switch_still_waiting_for_its_beat():
    """In focus the vocals wait for a pause at 3.2 s; rest is told at 3.1 s, which the
    instruments take up at the beat at 3.5 s: until then the vocals come in, as they play."""
    states = [(0.2, c.FOCUS), (2.1, c.REST)]
    vocals = gains(3.0, states, pauses=[[0.0, 1.0], [3.2, 4.0]])["vocals"]
    assert vocals[frame(2.2 + VOCAL_FADE_S)] == 1.0 and vocals[frame(2.9)] == 0.0


def test_a_switch_during_a_move_goes_back_from_where_the_gain_is():
    """The instruments are where they were going by the next beat; the vocals fading slowly
    are not, and turn back from where they are."""
    states = [(0.1, c.FOCUS), (0.35, c.REST)]  # in from 0.2 s, back at 0.4 s, before they are in
    quick = {"beats": QUICK, "jumps": QUICK_BACK}
    seconds = 0.4 + SLOW_FADE_S + 0.5
    vocals = gains(seconds, states, pauses=[[0.0, 1.0], [19.0, 20.0]], **quick)["vocals"]
    peak = int(np.argmax(vocals))
    halfway = np.sqrt(0.2 / SLOW_FADE_S)  # 0.2 s into the fade, on an equal-power curve
    assert peak == frame(0.4) and vocals[peak] == pytest.approx(halfway, abs=0.01)
    assert np.all(np.abs(np.diff(vocals)) < 0.05)  # never a step
    assert vocals[frame(0.4 + SLOW_FADE_S)] == 0.0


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


def test_a_jump_that_would_cut_the_vocals_lets_them_out_at_the_pause_before_it_and_back_after():
    """In focus; the jump at the end of the song does not keep the vocals: they go out in the
    pause at 17 s of the song and come back in the one at 3 s after it."""
    states = [(0.2, c.FOCUS)]
    cut = [[LAST, 0, 0]]
    pauses = [[0.0, 1.0], [3.0, 4.0], [17.0, 17.5]]
    vocals = gains(24.0, states, jumps=cut, pauses=pauses)["vocals"]
    end = END_S - START_S  # where the song jumps, in the output
    assert vocals[frame(2.0 + VOCAL_FADE_S)] == 1.0  # in at the pause at 3 s
    assert np.all(vocals[frame(2.0 + VOCAL_FADE_S) : frame(16.0)] == 1.0)
    assert vocals[frame(16.0 + VOCAL_FADE_S)] == 0.0  # out at the pause at 17 s, the last before
    assert np.all(vocals[frame(16.0 + VOCAL_FADE_S) : frame(end + 2.0)] == 0.0)
    assert vocals[frame(end + 2.0 + VOCAL_FADE_S)] == 1.0  # back at 3 s of the song again
    # the same jump keeping them: they sing on through it
    kept = gains(24.0, states, pauses=pauses)["vocals"]
    assert np.all(kept[frame(2.0 + VOCAL_FADE_S) : frame(24.0)] == 1.0)


def test_going_to_rest_before_a_jump_that_cuts_them_the_vocals_still_go_out_at_a_near_pause():
    """Rest at the beat at 11 s of the song; a pause at 12 s, the jump at 19 s cutting them, a
    gap before it at 17 s: out at the pause, within OUT_WAIT_S, not at the gap seconds later."""
    pauses = [[0.0, 1.0], [3.0, 4.0], [12.0, 13.0]]
    states = [(0.2, c.FOCUS), (9.7, c.REST)]
    vocals = gains(13.0, states, jumps=[[LAST, 0, 0]], pauses=pauses, gaps=[*pauses, [17.0, 17.5]])
    assert (
        vocals["vocals"][frame(10.9)] == 1.0 and vocals["vocals"][frame(11.0 + VOCAL_FADE_S)] == 0
    )


def test_in_focus_before_a_jump_that_cuts_them_the_vocals_come_in_where_they_can_sing_a_while():
    """Focus at the beat at 11 s of the song: a pause at 12 s, the jump that cuts them at 19 s,
    6 s on, a gap before it at 17 s: in at the pause, out at the gap, back after the jump at the
    pause at 3 s of the song."""
    pauses = [[0.0, 1.0], [3.0, 4.0], [12.0, 13.0]]
    vocals = gains(21.0, [(9.7, c.FOCUS)], jumps=[[LAST, 0, 0]], pauses=pauses,
                   gaps=[*pauses, [17.0, 17.5]])["vocals"]  # fmt: skip
    assert vocals[frame(10.9)] == 0.0 and vocals[frame(11.0 + VOCAL_FADE_S)] == 1.0
    assert vocals[frame(15.9)] == 1.0 and vocals[frame(16.0 + VOCAL_FADE_S)] == 0.0
    assert vocals[frame(20.0 + VOCAL_FADE_S)] == 1.0


def test_going_to_rest_the_vocals_are_out_before_a_jump_that_cuts_them_not_after_it():
    """Rest at 13 s of the song: their next pause is at 3 s after the jump at 19 s, too late; they
    go out before the jump instead, by its fade."""
    states = [(0.2, c.FOCUS), (12.2, c.REST)]
    vocals = gains(20.0, states, jumps=[[LAST, 0, 0]], pauses=[[0.0, 1.0], [3.0, 4.0]])["vocals"]
    end = END_S - START_S
    assert vocals[frame(12.0)] == 1.0 and vocals[frame(end - JUMP_FADE_S)] == 0.0


def test_a_jump_to_the_first_frames_of_the_song_fades_in_from_silence_before_them():
    beats = np.arange(0.0, 4.01, BEAT_S).tolist()  # the first beat at the song's first frame
    music = mixer(("other",), beats=beats, jumps=[[len(beats) - 2, 0, 1]], pauses=[])
    out = play(music, 4.5) * FULL_SCALE / LEVEL
    fade = frame(JUMP_FADE_S)
    leaving = 1 - np.arange(1, fade + 1) / fade  # what comes in is silence before the song
    assert out[frame(4.0) - fade : frame(4.0)] == pytest.approx(leaving, abs=1e-6)
    assert np.all(out[frame(4.0) :] == 1.0)
    music = mixer(("other",), beats=beats, jumps=[[len(beats) - 2, 0, 1]], pauses=[])
    assert np.array_equal(music.render(frame(4.5))[:, 0] * FULL_SCALE / LEVEL, out)  # one block


def test_a_jump_to_a_beat_half_its_fade_into_the_song_fades_in_its_first_frames():
    """The first beat half the jump's fade after the song's first frame: the beat coming in is
    silent over the first half of the fade, and the song from its first frame over the second."""
    fade = frame(JUMP_FADE_S)
    beats = [fade / 2 / RATE, *np.arange(BEAT_S, 4.01, BEAT_S)]
    jump = frame(4.0) - fade // 2  # in the output, which begins at the first beat
    coming = np.arange(1, fade + 1) / fade
    heard = 1 - coming + coming * (np.arange(fade) >= fade // 2)
    for block in (1, frame(4.5)):
        music = mixer(("other",), beats=beats, jumps=[[len(beats) - 2, 0, 1]], pauses=[])
        out = np.concatenate([music.render(block)[:, 0] for _ in range(frame(4.5) // block)])
        assert out[jump - fade : jump] * FULL_SCALE / LEVEL == pytest.approx(heard)


def test_with_no_pause_before_a_jump_that_cuts_them_the_vocals_fade_out_by_it():
    states = [(0.2, c.FOCUS)]
    pauses = [[0.0, 1.0], [3.0, 4.0]]  # none in the MAX_WAIT_S before the jump at 19 s
    vocals = gains(19.0, states, jumps=[[LAST, 0, 0]], pauses=pauses)["vocals"]
    end = END_S - START_S
    fade = frame(end - JUMP_FADE_S - SLOW_FADE_S)  # over SLOW_FADE_S into the jump's fade
    assert np.all(vocals[frame(end - SLOW_FADE_S - 0.5) : fade + 1] == 1.0) and vocals[fade + 1] < 1
    assert 0.0 < vocals[frame(end - SLOW_FADE_S / 2)] < 1.0
    assert vocals[frame(end - JUMP_FADE_S)] == 0.0


CUT = END_S - START_S - JUMP_FADE_S  # where the fade into the jump at the end of the song begins


def test_at_rest_a_jump_that_would_cut_the_vocals_changes_nothing_as_they_do_not_sing():
    kinds = [d.kind for d in decisions([], END_S - START_S + 0.5, jumps=[[LAST, 0, 0]])]
    assert kinds == [START, JUMP]


def test_in_focus_the_vocals_come_in_before_a_jump_that_cuts_them_only_to_sing_a_while():
    """Focus at the beat at 13 s of the song, the jump that cuts them at 19 s: a pause ending
    OUT_WAIT_S before its fade begins is one to come in at, and go out at a gap after; one
    beginning where its fade does is not, and they come in after the jump, at the pause at 3 s of
    the song."""
    states, cut = [(11.7, c.FOCUS)], [[LAST, 0, 0]]
    long_before = [[0.0, 1.0], [3.0, 4.0], [15.5, END_S - JUMP_FADE_S - OUT_WAIT_S]]
    gaps = [*long_before[:2], [17.0, 17.5]]  # where they go out again
    sung = vocals(15.0, states, jumps=cut, pauses=long_before, gaps=gaps)
    assert np.all(sung[: frame(14.5)] == 0.0) and sung[frame(14.5 + VOCAL_FADE_S)] == 1.0
    at_the_fade = [END_S - JUMP_FADE_S, END_S]
    after = vocals(20.5, states, jumps=cut, pauses=[[0.0, 1.0], [3.0, 4.0], at_the_fade])
    assert np.all(after[: frame(20.0)] == 0.0) and after[frame(20.0 + VOCAL_FADE_S)] == 1.0


def test_a_jump_that_cuts_them_max_wait_ahead_lets_the_vocals_out_at_the_last_gap_before_it():
    """The fade into the jump begins MAX_WAIT_S after the beat at 10.98 s of the song; the last
    gap before it, at 11 s, is at once: they go out there, not over SLOW_FADE_S before the jump."""
    assert CUT - MAX_WAIT_S == 10.98 - START_S
    gaps = [[0.0, 1.0], [3.0, 4.0], [11.0, 11.3]]
    sung = vocals(11.0, [(0.2, c.FOCUS)], beats=beats_with(10.98), jumps=[[LAST, 0, 0]], gaps=gaps)
    assert sung[frame(9.99)] == 1.0 and np.all(sung[frame(10.0 + VOCAL_FADE_S) :] == 0.0)


def test_before_a_jump_that_cuts_them_the_vocals_go_out_in_a_gap_beginning_where_its_fade_does():
    gaps = [[0.0, 1.0], [3.0, 4.0], [END_S - JUMP_FADE_S, END_S]]
    sung = vocals(END_S - START_S, [(0.2, c.FOCUS)], jumps=[[LAST, 0, 0]], gaps=gaps)
    assert np.all(sung[frame(2.0 + VOCAL_FADE_S) : frame(CUT) + 1] == 1.0)
    assert sung[frame(CUT) + 1 : frame(END_S - START_S)].max() < 1.0  # out within the gap


def test_going_to_rest_within_their_slow_fade_of_a_jump_that_cuts_them_they_go_out_before_it():
    """Rest at the beat at 17.5 s of the song, 1.5 s before the jump that cuts them, no pause
    near: they sing on to the gap between words before it, at 17.6 s, and go out there."""
    gaps = [[0.0, 1.0], [3.0, 4.0], [17.6, 17.7]]
    states = [(0.2, c.FOCUS), (16.2, c.REST)]
    sung = vocals(END_S - START_S, states, jumps=[[LAST, 0, 0]], pauses=gaps[:2], gaps=gaps)
    assert np.all(sung[frame(2.0 + VOCAL_FADE_S) : frame(16.6)] == 1.0)
    assert np.all(sung[frame(16.6 + VOCAL_FADE_S) :] == 0.0)


def test_going_to_rest_where_the_next_pause_is_after_a_jump_that_cuts_them_they_go_out_before():
    """Rest at the beat at 16.5 s of the song, 2.5 s before the jump: the next pause, at its
    first beat after the jump, is within OUT_WAIT_S, but the jump would cut them before it; they
    fade out by the jump. A pause beginning where the jump's fade does is still before it."""
    states, cut = [(0.2, c.FOCUS), (15.2, c.REST)], [[LAST, 0, 0]]
    sung = vocals(END_S - START_S, states, jumps=cut, pauses=[[0.0, 1.0], [3.0, 4.0], [1.0, 1.5]])
    assert sung[frame(CUT - SLOW_FADE_S / 2)] == pytest.approx(np.sqrt(0.5), abs=0.01)
    assert sung[frame(CUT)] == 0.0
    at_the_fade = [[0.0, 1.0], [3.0, 4.0], [END_S - JUMP_FADE_S, END_S]]
    sung = vocals(END_S - START_S, states, jumps=cut, pauses=at_the_fade, gaps=at_the_fade[:2])
    assert np.all(sung[frame(2.0 + VOCAL_FADE_S) : frame(CUT) + 1] == 1.0)


def test_going_to_rest_at_the_beat_their_slow_fade_before_a_jump_that_cuts_them_they_fade_by_it():
    """Rest at the beat at 16.98 s of the song, SLOW_FADE_S before the jump's fade: no pause near,
    they fade from the beat as at any rest, over by the jump, not out at the gap between."""
    gaps = [[0.0, 1.0], [3.0, 4.0], [17.5, 17.6]]
    states = [(0.2, c.FOCUS), (15.7, c.REST)]
    given = {"beats": beats_with(16.98), "jumps": [[LAST, 0, 0]], "pauses": gaps[:2], "gaps": gaps}
    sung = vocals(END_S - START_S, states, **given)
    assert sung[frame(16.6)] == pytest.approx(np.sqrt(1 - 0.62 / SLOW_FADE_S), abs=0.01)
    assert sung[frame(CUT)] == 0.0


def test_singing_on_to_a_pause_in_focus_again_slow_fade_before_a_jump_they_fade_out_by_it():
    """Rest at the beat at 16.5 s of the song: they sing on to their pause at 18 s; focus again
    at the beat at 16.98 s, SLOW_FADE_S before the jump's fade: the jump would cut them, and no
    gap is near, so they fade out by it from there."""
    states = [(0.2, c.FOCUS), (15.2, c.REST), (15.7, c.FOCUS)]
    pauses = [[0.0, 1.0], [3.0, 4.0], [18.0, 18.5]]
    given = {"beats": beats_with(16.98), "jumps": [[LAST, 0, 0]], "pauses": pauses,
             "gaps": pauses[:2]}  # fmt: skip
    sung = vocals(END_S - START_S, states, **given)
    assert np.all(sung[frame(2.0 + VOCAL_FADE_S) : frame(CUT - SLOW_FADE_S) + 1] == 1.0)
    assert sung[frame(CUT - SLOW_FADE_S / 2)] == pytest.approx(np.sqrt(0.5), abs=0.01)
    assert sung[frame(CUT)] == 0.0


def test_beats_where_no_stem_of_rest_is_heard_are_never_played():
    """From 6 to 11 s of the song only its drums and vocals sound; a jump from 5.5 s to 11 s
    goes round them."""
    bare = {"bass": [[6.0, 11.0]], "other": [[6.0, 11.0]]}
    around = [[BEATS.index(5.5), BEATS.index(11.0), 1], *BACK_TO_START]
    music = mixer(unheard=bare, jumps=around)
    play(music, 30.0)
    assert [d.song_s for d in decisions_of(music) if d.kind == JUMP] == [11.0, START_S] * 2
    assert music.jukebox.first == 0  # and the beats from 6 s are never reached


def test_at_rest_a_song_plays_its_bed_alone_whichever_stems_carry_it_and_without_vocals_too():
    """The piano, the bass and the guitar are heard all along: they are its bed, the drums
    never; quiet under the drums, they play at rest as in focus."""
    names = ("piano", "drums", "bass", "guitar")
    heard = gains(3.0, [(1.2, c.FOCUS)], names=names, pauses=[])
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
    stems = {name: np.full((4 * rate, 2), LEVEL, dtype=np.int16) for name in STEMS}
    beats = np.arange(0.0, 4.0, BEAT_S).tolist()
    song = analysis(beats=beats, jumps=[[len(beats) - 2, 0, 1]], pauses=[])
    music = Mixer(stems, rate, song, np.random.default_rng(0), Unoccluded(rate, 1.0))
    music.render(3 * rate)
    assert [len(measured) for measured in music.measured()] == [3 * METER_HZ] * 2


def test_the_music_is_the_same_whatever_blocks_it_is_rendered_in():
    states = [(0.2, c.FOCUS), (4.1, c.REST), (4.3, c.FOCUS), (11.7, c.REST), (17.0, c.FOCUS)]
    seconds = END_S - START_S + 3.0  # through a jump
    pauses = [[0.0, 1.0], [3.2, 4.0], [12.3, 13.0], [19.0, 20.0]]  # beginning between beats
    quiet = LEVEL // 4  # never cut at full scale
    whole = mixer(jumps=[[LAST, 0, 0]], level=quiet, pauses=pauses)
    expected = play(whole, seconds, states)
    music, out, told = mixer(jumps=[[LAST, 0, 0]], level=quiet, pauses=pauses), [], list(states)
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


def occlusion(states, seconds):
    """How occluded the music was, row by row of the stems' meter, over ``seconds``."""
    music = mixer()
    play(music, seconds, states)
    _, occluded = music.measured()
    return occluded


def row(seconds: float) -> int:
    """The row of the stems' meter that ends at ``seconds``, measured at the frame before."""
    return round(seconds * METER_HZ) - 1


def test_the_music_is_occluded_from_its_start_at_rest():
    assert np.all(occlusion([], 2.0) == 1.0)


def test_occlusion_lifts_with_the_instruments_over_the_beat_they_come_in_at_on_their_curve():
    heard = gains(2.0, [(0.2, c.FOCUS)])  # the next beat at 0.5 s of output
    occluded = occlusion([(0.2, c.FOCUS)], 2.0)
    assert occluded[row(0.5)] == 1.0  # not before the beat
    for at_s in (0.6, 0.75, 0.9, 1.0):
        assert occluded[row(at_s)] == pytest.approx(1 - heard["drums"][frame(at_s) - 1], abs=1e-6)
    assert np.all(occluded[row(1.0) + 1 :] == 0.0)


def test_occlusion_sets_in_slower_from_the_beat_the_instruments_leave_at():
    states = [(0.2, c.FOCUS), (3.2, c.REST)]  # rest from the beat at 3.5 s of output
    occluded = occlusion(states, 3.5 + OCCLUSION_S + 0.5)
    assert OCCLUSION_S > BEAT_S
    assert occluded[row(3.5)] == 0.0
    halfway = row(3.5 + OCCLUSION_S / 2)
    assert occluded[halfway] == pytest.approx(np.sqrt(0.5), abs=1e-3)  # the occlusion: equal power
    assert occluded[row(3.5 + OCCLUSION_S) - 1] < 1.0
    assert np.all(occluded[row(3.5 + OCCLUSION_S) + 1 :] == 1.0)


def test_the_share_heard_direct_falls_to_wherever_it_goes_on_the_curve_of_the_occlusion():
    """Halfway, the occlusion has risen to the equal-power middle of where it goes."""
    falling = Share(begin=0, length=100, start=1.0, end=0.5)
    assert falling.at(0) == 1.0 and falling.at(100) == pytest.approx(0.5)
    assert falling.at(50) == pytest.approx(1 - np.sqrt(0.5 * 0.5**2))


def test_vocals_singing_on_to_their_pause_at_rest_sink_into_the_occluded_music():
    states = [(0.2, c.FOCUS), (8.7, c.REST)]  # rest at the beat at 9 s of output, a pause at 11
    vocals = gains(12.0, states)["vocals"]
    occluded = occlusion(states, 12.0)
    assert vocals[frame(10.0)] == 1.0 and occluded[row(10.0)] > 0.7  # its highs 10 dB down
    assert occluded[row(9.25)] > 0.35  # falling from the beat on


def test_occlusion_turns_back_from_where_it_is_however_often_the_state_turns():
    """Focus, rest and focus a beat apart: it turns each time without a jump, lifting over one
    beat from wherever it had come to."""
    states = [(0.2, c.FOCUS), (1.2, c.REST), (1.7, c.FOCUS), (2.2, c.REST), (2.7, c.FOCUS)]
    occluded = occlusion(states, 5.0)
    steps = np.abs(np.diff(occluded))
    assert steps.max() < 0.25  # each 10 ms; no jump back to where it began
    turned = row(2.0)  # rest from 1.5 s set in for half a beat before focus at 2.0 s
    assert 0.0 < occluded[turned] < 1.0
    assert np.all(occluded[row(3.5) + 1 :] == 0.0)  # in focus a beat after the last turn


def test_occluded_at_rest_the_bed_is_raised_by_its_makeup_gain_and_clear_in_focus():
    """A constant stem passes the partition whole, so the bed reads its makeup gain at rest."""
    heard = play(mixer(("bass",), occlusion=Occlusion(RATE, 2.0)), 2.0, [(0.2, c.FOCUS)])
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
