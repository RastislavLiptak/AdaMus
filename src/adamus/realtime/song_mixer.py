"""How a song plays, stem by stem: the conductor (conductor.Conductor) takes it on from beat to
beat without end, and the state the music follows changes which of its stems are heard, as MBUX
Sound Drive mixed its songs, and whether the music steps back at rest (realtime.rest_effects).

In focus every stem plays as the song was mixed; at rest only its bed (song_analysis.rest_of), so
that the rest of the music is always there. A switch of the state moves the instruments from the
beat after it, out over that beat and in over COME_IN_BEATS, from wherever they are, so that a
switch back during a move goes back smoothly; the way on is planned anew from the beat that plays.
What rings on over that beat goes out as long as it rings (ringing), not across a jump, which goes
to other notes. What comes in rises on a raised cosine, gently at first: on an equal-power curve
(its power goes in a straight line), the steepest at its start, focus was heard to come in with a
kick (2026-12-22). What goes out falls on the equal-power curve. Where the conductor carries the
band through a break of the bed at rest, the instruments stay as in focus until its last beat and go
out over that one: going out over the beat after it, they began the part it leads to, and a drum
heard for that beat alone was taken for a fault (Scream & Shout, 2026-12-23). The music begins from
silence, rising over RISE_S.

At a switch to focus the vocals come in at once with the instruments, as fast, in the middle of a
line if one is sung: the owner asked for it on the sessions of 2026-12-08, picked it blind (page 1
k2) and heard the music without them 3.2 s as a fault (page 9 w3). After a jump they come in where a
line begins within LINE_WAIT_S, just before it, else at the next gap between words, never within a
word. They go out in a pause between phrases within OUT_WAIT_S, over VOCAL_FADE_S at most, or with
none so near fade over SLOW_FADE_S from the beat instead; a change still waiting for its pause is
called off, or planned anew, when what they are to play changes meanwhile. Where the rest falls
silent before they are out, for song_map.BREAK_S at most, a break the song may have its vocals sing
alone (Winner at 0:54.9), they sing into it and go out in the pause nearest its end: the first after
it, or a breath closer to it that begins NEAR_END_S before it at most. The music gone silent just
after the switch was heard as cut off, while further into rest the break is the song's own
(2026-12-05); the vocals sung on for seconds after it were heard as too long, and out in the breath
before its end was picked blind (2026-12-24). Breaks less than BREAKS_APART_S apart are one, a
stop-time whose hits alone are too little (Black or White at 2:02), of STOP_TIME_S at most. Where
they pause before it, they are out before it. Every jump cuts them, as what is sung around it is not
alike, but the seam of a song whose vocals repeat across it too (song_map), where they sing on: they
go out at the end of their line before it within MAX_WAIT_S, as a sentence ends, else at the last
gap between words, or fade out over the SLOW_FADE_S before it where there is none, and come back
after it.

Where the music jumps, the beat it leaves fades out and the one it goes to fades in over the
JUMP_FADE_S before it, each as much as the other is not, so that nothing is cut; what is joined
sounds alike (song_map), and the two add up to as loud as either. The beat jumped to plays from
where its music lies as the music of the beat left (song_timing), not from the grid. The way ahead
is planned at least AHEAD_S on, so that the pauses of the vocals are known along it.

At rest the music goes through its effects at rest (realtime.rest_effects), in focus through none.
They lift as the instruments come in, the direct path rising on their curve, so that the music is
clear as soon as they are heard; they set in over SET_IN_S from the beat they leave at, no faster,
the share through them rising on the equal-power curve (Share), so that the high frequencies fall
from the beat on, evenly in decibels, and vocals still singing on to their pause sink into the music
with them. They turn from wherever they are, as the gains do. How far they are in is recorded. They
hear the song a little ahead of the output, on the way it is planned to go on: no further than into
the beat after the one that plays, which no switch changes.

It is driven by the output: each call renders the next frames, of any number, the same audio
whatever they are cut into; it measures each stem as it played it (session_format.METER), where in
the song each row of the measure began, and keeps the sound of each stem. The state wanted is set
from another thread and taken up at the next beat.
"""

import itertools
import queue
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from adamus import constants as c
from adamus.realtime.conductor import Conductor, Place
from adamus.realtime.rest_effects import RestEffects, direct_in
from adamus.realtime.ringing import rings_on
from adamus.session_format import (
    INSTRUMENTS_CHANGE,
    JUMP,
    METER,
    METER_HZ,
    MUSIC_STARTS,
    START,
    SWITCH,
    VOCALS_CHANGE,
)
from adamus.song_analysis import Analysis, breaths_of, rest_of, rest_silences
from adamus.song_library import CHANNELS, FULL_SCALE, sound_of
from adamus.song_map import BREAK_S, SongMap
from adamus.stems import VOICE, gain_of

# Focus comes in over 0.8 to 1.3 s in the songs of the library, about as long as editors bring music
# back up after speech; over one beat, 3 dB from all there within 0.3 s, it startled (2026-12-22).
COME_IN_BEATS = 2
RISE_S = 1.0  # none was heard as a fault, 2 s as no different (blind, 2026-12-24)
VOCAL_FADE_S = 0.1
LINE_WAIT_S = 3.0
LEAD_S = 0.05  # the vocals are in this long before the line or the word they come in at
# The vocals finish their line where it ends within OUT_WAIT_S: one sung on for seconds, or cut off
# at a breath within it, was heard as a fault (2026-12-01); the rest of the music tells the state
# at once. Where no line ends so near (half of the time in the songs of the library,
# song_analysis) they fade slowly instead. They go out before a jump within MAX_WAIT_S.
MAX_WAIT_S = 8.0
OUT_WAIT_S = 3.0
SLOW_FADE_S = 2.0  # 3 s was heard as singing on, a dB-even 1.5 s as worse (2026-12-01)
NEAR_END_S = 0.8  # a breath that begins so near the end of a break of the bed is taken
BREAKS_APART_S = 1.0  # the bed heard between two breaks for less is not back
STOP_TIME_S = 4.0  # breaks and the hits between them are one only as long as this
# The longest the music takes to change where it does not wait for a pause; the effects at rest set
# in over it, no faster than the instruments leave, but not so slow that rest would be heard as
# focus.
SET_IN_S = SLOW_FADE_S
LOW, HIGH, GAIN = (METER.index(column) for column in ("low", "high", "gain"))
JUMP_FADE_S = 0.02  # long enough not to click, short enough to end before the beat sounds
AHEAD_S = MAX_WAIT_S + SLOW_FADE_S


@dataclass(frozen=True)
class Decision:
    """What the music did: ``kind`` (session_format), following ``state``, at ``song_s`` of its
    song."""

    kind: str
    state: str
    song_s: float


class Measured(NamedTuple):
    """Rows of the stems' meter measured whole [rows x stems * METER] (session_format.METER), how
    far the music was through its effects at rest at the end of each [rows], the seconds of the
    song each began at [rows] (session_format), and the sound of each stem as it played it, frame
    by frame of the output, before the effects at rest [frames x stems x CHANNELS]."""

    rows: np.ndarray
    at_rest: np.ndarray
    song_positions: np.ndarray
    sounds: np.ndarray


@dataclass(frozen=True)
class Move:
    """A gain going from ``start`` to ``end`` over ``length`` frames of the output from frame
    ``begin`` of it, up on a raised cosine and down on an equal-power curve; before it ``start``,
    after it ``end``."""

    begin: int
    length: int
    start: float
    end: float

    def at(self, frames: np.ndarray | int) -> np.ndarray:
        x = self.gone(frames)
        if self.end > self.start:
            return self.end - (self.end - self.start) * (1 + np.cos(np.pi * x)) / 2
        return equal_power(self.start, self.end, x)

    def gone(self, frames: np.ndarray | int) -> np.ndarray:
        """How much of its length is over at ``frames`` of the output, 0 to 1."""
        return np.clip((frames - self.begin) / self.length, 0.0, 1.0)


class Share(Move):
    """The share of the music heard on the direct path (realtime.rest_effects) going from ``start``
    to ``end``: rising as the instruments do, as the effects at rest lift; as they set in, the share
    through them, the rest of it, rises on the equal-power curve."""

    def at(self, frames: np.ndarray | int) -> np.ndarray:
        if self.end >= self.start:
            return super().at(frames)
        return 1 - equal_power(1 - self.start, 1 - self.end, self.gone(frames))


class Mixer:
    """Renders a song in stems at ``rate`` [frames x 2], mixed as described above and stepping
    back at rest by ``rest_effects``, going through it as ``song_map`` says it may. The stems are
    16-bit, all as long, in the song's order (song_library.stems_in)."""

    def __init__(
        self, stems: dict[str, np.ndarray], rate: int, analysis: Analysis,
        rest_effects: RestEffects, song_map: SongMap,
    ) -> None:  # fmt: skip
        self._stems = stems
        self._rest_effects = rest_effects
        self._rate = rate
        frames = len(next(iter(stems.values())))
        self._beats = np.minimum(np.round(np.array(analysis.beats) * rate).astype(int), frames)
        self._pauses = frames_of(analysis.pauses, rate)  # the vocals change in these
        self._gaps = frames_of(analysis.gaps, rate)  # and go out in these before a cut
        self._breaks = frames_of(breaks_of(analysis), rate)  # and going out sing into these
        self._breaths = frames_of(
            breaths_of(stems[VOICE].mean(axis=1) / FULL_SCALE, rate) if VOICE in stems else [], rate
        )  # and go out in these near their ends: found here, as the analyses kept do not tell them
        self._fade = max(1, round(JUMP_FADE_S * rate))  # frames
        self.rest = rest_of(analysis)  # how loud the stems of its bed play at rest
        self._map = song_map
        self._conductor = Conductor(song_map)
        self._landings: dict[tuple[int, int], int] = {}  # frame each jump lands on, once found
        self._wanted = MUSIC_STARTS
        self._route = [self._conductor.start()]  # the place that plays, and those planned after it
        self._at = int(self._beats[self._route[0].beat])  # the next frame of the song to play
        self._carrying = False  # the band plays through a break of the bed at rest
        self._rendered = 0  # frames
        rise = round(RISE_S * rate)
        self._moves = {
            name: Move(0, rise, 0.0, gain_of(name, MUSIC_STARTS, self.rest)) for name in stems
        }
        self._direct = Share(0, 1, direct_in(MUSIC_STARTS), direct_in(MUSIC_STARTS))
        self._vocals_due: tuple[int, int, float] | None = None  # output frame, length, gain
        self._meter = StemMeter(len(stems), rate)
        self._played: list[np.ndarray] = []  # how each stem sounded [frames x stems x 2]
        self.decisions: queue.SimpleQueue[Decision] = queue.SimpleQueue()
        self._plan()
        self._coming = self._sound(0, rest_effects.ahead)  # from now on, as the effects heard it
        rest_effects.hear_ahead(self._coming)
        self._decide(START)

    @property
    def stems(self) -> list[str]:
        """The names of the stems of the song, in its order."""
        return list(self._stems)

    def want(self, state: str) -> None:
        """The state the music is to follow from the next beat on."""
        self._wanted = state

    def render(self, frames: int) -> np.ndarray:
        out = np.zeros((frames, CHANNELS), dtype=np.float32)
        filled = 0
        for _ in range(frames):  # each turn fills at least a frame
            if filled == frames:
                break
            count = min(frames - filled, self._next_event() - self._rendered)
            self._mix(out[filled : filled + count])
            filled += count
            self._at += count
            self._rendered += count
            self._happen()
        return np.clip(out, -1.0, 1.0, out=out)  # the stems added up as their song was mixed

    def measured(self) -> Measured:
        """What the music measured since the last call, and how each stem sounded meanwhile."""
        played = np.zeros((0, len(self._stems), CHANNELS), np.float32)
        played = np.concatenate([played, *self._played])
        self._played = []
        return Measured(*self._meter.taken(), played)

    # --- the way through the song ---------------------------------------------------------

    def _end(self, beat: int) -> int:
        return int(self._beats[beat + 1])

    def _begin(self, before: Place, place: Place) -> int:
        """The frame of the song ``place`` plays from after ``before``: its beat on the grid, or
        where a jump to it lands (song_timing), never before the song begins."""
        if place.beat == before.beat + 1:
            return int(self._beats[place.beat])
        key = (before.beat, place.beat)
        if key not in self._landings:
            cut, grid = int(self._beats[before.beat + 1]), int(self._beats[place.beat])
            shift = self._map.timing.shift(
                cut / self._rate, self._map.bar_at(before.beat + 1),
                grid / self._rate, self._map.bar_at(place.beat),
            )  # fmt: skip
            self._landings[key] = max(0, round((grid / self._rate + shift) * self._rate))
        return self._landings[key]

    def _plan(self) -> None:
        """The way on, at least AHEAD_S and COME_IN_BEATS beyond the beat that plays: the effects
        at rest hear into the first of them, which sounds as what follows it lets it."""
        ahead = sum(length for *_, length in self._pieces())
        wanted = round(AHEAD_S * self._rate)
        for _ in range(wanted):  # a beat lasts a frame at least, so these are enough
            if ahead >= wanted and len(self._route) > COME_IN_BEATS:
                return
            before, place = self._route[-1], self._conductor.after(self._route[-1])
            self._route.append(place)
            ahead += self._end(place.beat) - self._begin(before, place)

    def _jumps_next(self) -> bool:
        return self._route[1].beat != self._route[0].beat + 1

    def _beat_ends(self) -> int:
        """The frame of the output the beat that plays ends at."""
        return self._rendered + self._end(self._route[0].beat) - self._at

    def _lasts(self, beats: int) -> int:
        """How many frames of the output the next ``beats`` of the way ahead last from now."""
        return sum(length for *_, length in self._pieces()[:beats])

    def _pieces(self) -> list[tuple[int, int, int]]:
        """The way ahead from now, piece by piece: where each begins in the output and in the
        song, and how long it is, in frames."""
        pieces = [(self._rendered, self._at, self._beat_ends() - self._rendered)]
        for before, place in itertools.pairwise(self._route):
            begin, song = pieces[-1][0] + pieces[-1][2], self._begin(before, place)
            pieces.append((begin, song, self._end(place.beat) - song))
        return pieces

    # --- rendering --------------------------------------------------------------------------

    def _next_event(self) -> int:
        """The next frame of the output where something happens: a beat, or the vocals' change
        due."""
        if self._vocals_due is None:
            return self._beat_ends()
        return min(self._beat_ends(), self._vocals_due[0])

    def _mix(self, part: np.ndarray) -> None:
        count = len(part)
        frames = self._rendered + np.arange(count)
        coming = self._sound(self._rendered + self._rest_effects.ahead, count)
        on = np.concatenate([self._coming, coming], axis=1)
        self._coming = on[:, count:]
        moves = [self._moves[name] for name in self._stems]
        gains = np.stack([move.at(frames) for move in moves])
        played = on[:, :count] * gains[:, :, None]
        direct = self._direct.at(frames)
        part[:] = self._rest_effects.apply(played.sum(axis=0), coming, gains, direct)
        self._meter.measure(played, frames, moves, self._direct, self._at)
        self._played.append(np.swapaxes(played, 0, 1).astype(np.float32))

    def _sound(self, begin: int, count: int) -> np.ndarray:
        """How the stems sound from frame ``begin`` of the output, on the way ahead, for ``count``
        frames, before their gains [stems x frames x CHANNELS]; before a jump the beat it leaves
        fades out and the one it goes to in."""
        stems = list(self._stems.values())
        sound = np.zeros((len(stems), count, CHANNELS))
        for (out, song, length), (cut, into, _) in itertools.pairwise(self._pieces()):
            first, last = max(begin, out), min(begin + count, cut)
            if out >= begin + count:
                break
            if first >= last:
                continue
            piece = sound_of(stems, song + first - out, last - first)
            if into != song + length:  # the song jumps
                left = cut - np.arange(first, last)  # frames to the jump
                coming = np.clip((self._fade - left + 1) / self._fade, 0.0, 1.0)[:, None]
                piece *= 1 - coming
                piece += sound_of(stems, into - (cut - first), last - first) * coming
            sound[:, first - begin : last - begin] = piece
        return sound

    def _happen(self) -> None:
        """Whatever happens at the frame of the output the music has come to."""
        if self._vocals_due is not None and self._vocals_due[0] == self._rendered:
            self._change_vocals(self._vocals_due[1], self._vocals_due[2])
        if self._at == self._end(self._route[0].beat):
            jumped = self._jumps_next()
            self._at = self._begin(self._route[0], self._route[1])
            self._route.pop(0)
            if jumped:
                self._decide(JUMP)
            wanted = self._wanted  # once: it is set from another thread
            switched = wanted != self._route[0].state
            if switched:  # the way on planned from the beat that plays
                self._route = [self._conductor.switched(self._route[0], wanted)]
                self._decide(SWITCH)
            self._plan()
            self._on_beat(switched)

    # --- what the stems play ------------------------------------------------------------------

    def _on_beat(self, switched: bool) -> None:
        """What the instruments are to play, the state ``switched`` at this beat or not, moves
        them from this beat on, and the vocals follow at their next pause."""
        wanted = self._route[0].state
        carrying = self._route[1].carrying_to is not None  # at rest only, until its last beat
        if self._carrying and not carrying and wanted != c.FOCUS:
            self._decide(INSTRUMENTS_CHANGE)
        self._carrying = carrying
        leaving, coming = self._lasts(1), self._lasts(COME_IN_BEATS)
        for name in self._stems:
            gain = gain_of(name, c.FOCUS if carrying else wanted, self.rest)
            going_to = self._moves[name].end
            if name == VOICE or gain == going_to:
                continue
            frames = coming if gain > going_to else leaving
            if switched and gain < going_to:
                frames = max(leaving, self._rings_on(name))
            self._move(name, gain, frames)
        direct = direct_in(wanted)
        if direct != self._direct.end:
            frames = coming if direct > self._direct.end else round(SET_IN_S * self._rate)
            self._direct = toward(self._direct, direct, self._rendered, frames)
        if VOICE in self._stems:
            self._plan_vocals(gain_of(VOICE, wanted, self.rest), switched)

    def _rings_on(self, name: str) -> int:
        """How many frames of the output the stem ``name`` rings on from now (ringing), up to the
        next jump at most."""
        rings = rings_on(self._stems[name][self._at :], self._rate, self._lasts(1) / self._rate)
        route = enumerate(itertools.pairwise(self._route), start=1)
        to_jump = (beats for beats, (left, right) in route if right.beat != left.beat + 1)
        return min(round(rings * self._rate), self._lasts(next(to_jump, len(self._route))))

    def _plan_vocals(self, gain: float, switched: bool) -> None:
        """Have the vocals go to ``gain`` (see above), the state ``switched`` at this beat, and out
        before a jump where they would sing across it. Planned on every beat, a change still
        waiting finds its pause again, or is called off; but where they go out at rest is settled
        at the switch, unless a jump comes before it: found again on every beat, a second break
        after the one they sing into led them on through that one too."""
        if self._vocals_due is not None and gain == 0 and not switched:
            begin, frames, _ = self._vocals_due
            cut = self._cut_ahead()
            if cut is None or begin + frames <= cut:
                return
        self._vocals_due = None
        move = self._moves[VOICE]
        if move.end == gain:
            cut = self._cut_ahead()
            if cut is not None and move.at(cut) > 0:  # they would sing across it
                self._out_before(cut, self._vocals_fading())
        elif gain > 0:
            self._come_in(gain, switched)
        else:
            self._go_out()

    def _vocals_fading(self) -> bool:
        """Whether the vocals are on their way out over more than a change within a pause takes."""
        move, quick = self._moves[VOICE], round(VOCAL_FADE_S * self._rate)
        on_the_way = self._rendered < move.begin + move.length
        return on_the_way and move.end < move.start and move.length > quick

    def _go_out(self) -> None:
        """The vocals out in the next pause within OUT_WAIT_S, else fading from the beat, and out
        before a jump where it comes first; where the rest falls silent in a break before they
        would be out, in the pause nearest its end, else fading from there."""
        cut = self._cut_ahead()  # coming in or in, they never fade slowly (_vocals_at)
        begin = self._rendered
        pause = self._pause_after(begin)
        silent_until = self._silent_until(pause)
        if silent_until is not None:
            begin = silent_until
            pause = self._pause_nearest(begin)
        fade = round(SLOW_FADE_S * self._rate)
        if pause is None:
            if cut is not None and begin + fade > cut:
                self._out_before(cut, False)
            elif begin > self._rendered:
                self._vocals_due = (begin, fade, 0.0)
            else:
                self._change_vocals(fade, 0.0)
        elif cut is not None and pause[0] > cut:
            self._out_before(cut, False)
        else:
            self._vocals_at(pause, 0.0)

    def _pause_after(self, begin: int) -> tuple[int, int] | None:
        """The pause of the vocals ahead they are in at frame ``begin`` of the output, or the
        next within OUT_WAIT_S of it, from there on; None where there is none."""
        reach = begin + OUT_WAIT_S * self._rate
        pauses = self._ahead(self._pauses)
        return next(((max(a, begin), b) for a, b in pauses if b > begin and a <= reach), None)

    def _pause_nearest(self, end: int) -> tuple[int, int] | None:
        """The pause of the vocals nearest ``end`` (a frame of the output): the first after it
        (_pause_after), or a breath that began closer before it, NEAR_END_S at most, the one they
        are in now too."""
        after = self._pause_after(end)
        reach = NEAR_END_S * self._rate
        if after is not None:
            reach = min(reach, after[0] - end)
        begun = next((self._at - a for a, b in self._breaths if a <= self._at < b), 0)
        breaths = [
            (a, b) for a, b in self._ahead(self._breaths)
            if a < end and end - a + (begun if a == self._rendered else 0) <= reach
        ]  # fmt: skip
        return breaths[-1] if breaths else after

    def _silent_until(self, pause: tuple[int, int] | None) -> int | None:
        """The end of the break the vocals going out sing into: the first ahead, where it begins
        before they would be out, in ``pause`` or faded from now; None where there is none so
        near."""
        out = self._rendered + round(SLOW_FADE_S * self._rate)
        if pause is not None:
            out = pause[0] + round(VOCAL_FADE_S * self._rate)
        breaks = self._ahead(self._breaks)
        return breaks[0][1] if breaks and breaks[0][0] < out else None

    def _come_in(self, gain: float, switched: bool) -> None:
        """The vocals in at ``gain``: over COME_IN_BEATS where the state has ``switched``, else
        just before the next line within LINE_WAIT_S or the next word; before a jump only where
        they sing OUT_WAIT_S at least and a gap between words is left before it to go out in,
        never to fade out within words, else after it."""
        if switched:
            self._change_vocals(self._lasts(COME_IN_BEATS), gain)
            return
        cut, sung = self._cut_ahead(), OUT_WAIT_S * self._rate
        lead = round((VOCAL_FADE_S + LEAD_S) * self._rate)
        reach = self._rendered + LINE_WAIT_S * self._rate
        lines = [line for line in self._ahead(self._pauses) if line[1] <= reach]
        gaps = self._ahead(self._gaps)
        for begin, end in [*lines, *gaps]:
            if cut is None or begin > cut or any(end + sung <= gap[0] <= cut for gap in gaps):
                self._vocals_at((max(begin, end - lead), end), gain)
                return

    def _out_before(self, cut: int, fading: bool) -> None:
        """The vocals out before the jump whose fade begins at ``cut`` (a frame of the output): in
        the last pause between phrases before it, else the last gap between words, or fading out
        by it where there is none, or as they fade already."""
        for stretches in (self._pauses, self._gaps):
            before = [quiet for quiet in self._ahead(stretches) if quiet[0] <= cut]
            if before and not fading:
                self._vocals_at(before[-1], 0.0)
                return
        fade = round(SLOW_FADE_S * self._rate)
        if cut - fade > self._rendered and not fading:
            self._vocals_due = (cut - fade, fade, 0.0)
        else:
            self._change_vocals(cut - self._rendered, 0.0)

    def _vocals_at(self, pause: tuple[int, int], gain: float) -> None:
        """The vocals to ``gain`` in ``pause`` (frames of the output): at once if it has begun."""
        begin = max(pause[0], self._rendered)
        frames = min(round(VOCAL_FADE_S * self._rate), pause[1] - begin)
        if begin == self._rendered:
            self._change_vocals(frames, gain)
        else:
            self._vocals_due = (begin, frames, gain)

    def _ahead(self, stretches: np.ndarray) -> list[tuple[int, int]]:
        """``stretches`` of the song (pauses or gaps of the vocals, in frames) along the way ahead,
        in frames of the output, each as long as it lasts there: the one they are in first, if
        they are in one."""
        found: list[tuple[int, int]] = []
        for out, song, length in self._pieces():
            for a, b in stretches:
                begin, end = max(a, song), min(b, song + length)
                if begin >= end:
                    continue
                begin, end = out + begin - song, out + end - song
                if found and found[-1][1] == begin:  # it goes on across the beat
                    found[-1] = (found[-1][0], end)
                else:
                    found.append((begin, end))
        return found  # each within the way ahead, which begins now: none is over

    def _cut_ahead(self) -> int | None:
        """Where in the output the first jump ahead within MAX_WAIT_S that cuts the vocals begins
        its fade; None when there is none."""
        reach = self._rendered + MAX_WAIT_S * self._rate
        for (out, _, length), left, right in zip(
            self._pieces(), self._route, self._route[1:], strict=False
        ):
            fade = out + length - self._fade
            if fade > reach:
                return None
            if right.beat != left.beat + 1 and not self._map.sings_across(left.beat, right.beat):
                return max(fade, self._rendered + 1)
        return None

    def _change_vocals(self, frames: int, gain: float) -> None:
        self._move(VOICE, gain, frames)
        self._vocals_due = None
        self._decide(VOCALS_CHANGE)

    def _move(self, name: str, gain: float, frames: int) -> None:
        """Move the gain of the stem ``name`` from where it is to ``gain`` over ``frames``."""
        self._moves[name] = toward(self._moves[name], gain, self._rendered, frames)

    def _decide(self, kind: str) -> None:
        self.decisions.put(Decision(kind, self._route[0].state, self._at / self._rate))


class StemMeter:
    """How each of ``stems`` stems played, slice by slice of the output at ``rate``: METER_HZ
    rows a second, whatever the rate, each its lowest and highest sample and its gain at the end
    of the slice (session_format.METER), how far the music was through its effects at rest
    then, and where in the song the slice began; the same whatever blocks it is measured in."""

    def __init__(self, stems: int, rate: int) -> None:
        self._rate = rate
        self._rows = 0  # measured whole
        self._row = np.zeros((stems, len(METER)), dtype=np.float32)
        self._position = 0.0  # where in the song the row being measured began
        self._measured: list[np.ndarray] = []
        self._at_rest: list[float] = []
        self._positions: list[float] = []

    def taken(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What was measured whole since the last call: its rows, how far the music was through
        its effects at rest and where in the song each began (Measured)."""
        taken = (
            np.array(self._measured, dtype=np.float32).reshape(-1, self._row.size),
            np.array(self._at_rest, dtype=np.float32),
            np.array(self._positions, dtype=np.float32),
        )
        self._measured, self._at_rest, self._positions = [], [], []
        return taken

    def measure(
        self, played: np.ndarray, frames: np.ndarray, gains: list[Move], direct: Move,
        song_frame: int,
    ) -> None:  # fmt: skip
        """Each stem as ``played`` on ``frames`` of the output [stems x frames x CHANNELS], at the
        ``gains`` it played at, the music heard on the direct path as much as ``direct`` says, the
        first of the frames played from ``song_frame`` of the song and the rest on from there."""
        mono = played.mean(axis=2)  # measured as one channel
        done = 0
        for _ in range(len(frames)):  # each turn measures at least a frame
            if done == len(frames):
                break
            begin, end = int(frames[done]), self._row_begins(self._rows + 1)
            count = min(len(frames) - done, end - begin)
            first = begin == self._row_begins(self._rows)
            if first:
                self._position = (song_frame + done) / self._rate
            for row, sound in zip(self._row, mono, strict=True):
                piece = sound[done : done + count]
                low, high = float(piece.min()), float(piece.max())
                row[LOW] = low if first else min(row[LOW], low)
                row[HIGH] = high if first else max(row[HIGH], high)
            done += count
            if begin + count == end:
                for row, gain in zip(self._row, gains, strict=True):
                    row[GAIN] = float(gain.at(end - 1))
                self._measured.append(self._row.ravel().copy())
                self._at_rest.append(1.0 - float(direct.at(end - 1)))
                self._positions.append(self._position)
                self._rows += 1

    def _row_begins(self, row: int) -> int:
        """The frame of the output that row ``row`` begins with."""
        return round(row * self._rate / METER_HZ)


def equal_power(start: float, end: float, x: np.ndarray) -> np.ndarray:
    """The gain ``x`` of the way, 0 to 1, from ``start`` to ``end``, its power going in a straight
    line."""
    return np.sqrt(start**2 * (1 - x) + end**2 * x)


def toward[Moving: Move](move: Moving, end: float, at: int, frames: int) -> Moving:
    """From where ``move`` is at frame ``at`` of the output to ``end`` over ``frames``, on its
    own curve."""
    return type(move)(at, max(frames, 1), float(move.at(at)), end)


def breaks_of(analysis: Analysis) -> list[list[float]]:
    """The breaks of the song ``analysis`` tells: where its rest falls silent for BREAK_S at most,
    those less than BREAKS_APART_S apart as one, of STOP_TIME_S at most, each [start_s, end_s]."""
    breaks: list[list[float]] = []
    for a, b in rest_silences(analysis):
        if b - a > BREAK_S:
            continue
        if breaks and a - breaks[-1][1] < BREAKS_APART_S and b - breaks[-1][0] <= STOP_TIME_S:
            breaks[-1][1] = b
        else:
            breaks.append([a, b])
    return breaks


def frames_of(stretches: list[list[float]], rate: int) -> np.ndarray:
    """Stretches of the song, each [start_s, end_s], in frames."""
    return np.round(np.array(stretches, dtype=float).reshape(-1, 2) * rate).astype(int)
