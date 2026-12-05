"""Which beat of the song plays next: in focus the song as it goes; at rest the riff the music is
in (riffs), held, so that rest stays the same, then the next, as the song goes.

At rest the song plays on for SETTLE_S first: a loop within a short rest made the focus after it
repeat what was just heard. Then it holds its riff: where the song would leave it, it goes back
within it at a seam, a bar the riff comes round to, after HOLD_S on into the next riff of
LONG_RUN bars as the song goes, if it is as loud within CHANGE_DB (rest must neither build nor
drop), through a fill or a turnaround on the way; a change after 11 s was heard too early, after
16 to 22 s good; never into a riff it cannot hold, which it would go on through. Where the song
goes thin next it goes over the thin part into the next riff as loud, and never on into it: Black
or White went silent 7 s into a rest. Where the song builds or drops next it holds the riff by its
loop, so played out to its end only where its loop is a strict seam there: every riff played out
to a loose seam was heard wrong (#thatPOWER's end loops of 3, 2 and 4 bars, "seklo", A B B B, "the
same over and over"; Scream & Shout's last bar leading into the part after it, "a run-up, then
cut back to the riff", 2026-12-04). It never jumps over a build or a drop: such a splice was
heard as a glitch. In focus the music goes on from where it is, never a jump at a switch.

A seam goes back from the start of bar ``end`` to bar ``land``: the bars before each at a distance
of SEAM_DISTANCE at most (riffs), also over their last beats, and each stem as loud within SEAM_DB
(a build going back was heard); at the end of a riff, where there is no such seam, LOOSE_DISTANCE
and LOOSE_DB. It goes back by an even number of bars (each seam heard by an odd number was a
glitch, none by an even: bars come in pairs and fours) and by a whole number of the riff's periods
(A B A B, not A B B B).
A loop is the longest such, the later of two as long, lengthened by whole periods as far as the
riff repeats (the bars of a period alike, as loud and of the same chords as those of the next):
a loop of one period was heard as the same short stretch over and over. A loop so lengthened
onto its riff's first bar would land where the decay of the part before the riff still sounds
(#thatPOWER bar 16, "a faint exhale of something else", 2026-12-04): it lands instead on the bar
a whole number of periods later that a seam lands on smoothly, and after that bar goes on into
the riff's second, both seams checked as any other.

The music begins at rest on the riff riffs.Riffs.start; after its last beat the song begins
again there, but at rest a riff the song ends in is held as any other."""

from collections.abc import Callable

from adamus import constants as c
from adamus.riffs import CHANGE_DB, LONG_RUN, Riffs
from adamus.session_format import MUSIC_STARTS

SETTLE_S = 6.0
HOLD_S = 16.0
MIN_LOOP = 2  # bars a loop has at least
SEAM_DISTANCE, SEAM_DB = 0.5, 3.0
LOOSE_DISTANCE, LOOSE_DB = 0.6, 4.0

Seam = Callable[[int, int], bool]  # whether a seam from bar end lands smoothly on bar land


class Conductor:
    """The way through the song of ``riffs``, beat by beat, following the state it is told."""

    def __init__(self, riffs: Riffs) -> None:
        self.riffs = riffs
        self.count = len(riffs.place)
        self.bars = len(riffs.bar_start)
        runs = riffs.runs
        self.loops = [self._loop(a, b) for a, b in runs]  # (land, end) of each run, or None
        self.ends = [self._land(a, b, self._strict) for a, b in runs]  # strict seam at its end
        self.loose = [end if end is not None else self._land(a, b, self._loose)
                      for end, (a, b) in zip(self.ends, runs, strict=True)]  # fmt: skip
        self.stand_in: dict[tuple[int, int], int] = {}  # (end, run's first bar): bar instead
        for i, (a, _) in enumerate(runs):
            for end, land, smooth in self._seams(i):
                if land == a and a > 0 and not smooth(end, land):
                    stand = self._stand(a, end, smooth)
                    assert stand is not None, "lands on a run's first bar only so (_standable)"
                    self.stand_in[(end, land)] = stand
        self.state = MUSIC_STARTS
        self.elapsed = self.held = 0.0  # s at rest, and in the riff held
        self.transit = False  # going on into the next riff
        self.pending: tuple[int, int] | None = None  # (bar, bar gone on to there) after a stand-in

    def switch(self, state: str) -> None:
        self.state = state
        self.elapsed = self.held = 0.0
        self.transit = False
        self.pending = None  # focus goes on where the music is

    def following(self, beat: int) -> int:
        """The beat that is to follow ``beat``."""
        on = self._next(beat)
        if on < self.count:
            return on
        self.held = 0.0  # the song begins again where the music began, a riff not held yet
        self.transit = False
        return self.riffs.start

    def _next(self, beat: int) -> int:
        """The beat that is to follow ``beat``, the song's end ``count`` where it begins again."""
        on = beat + 1
        if self.state == c.FOCUS:
            return on
        step = float(self.riffs.beats[on] - self.riffs.beats[beat])
        self.elapsed += step
        self.held += step
        if on < self.count and self.riffs.place[on] != 0:
            return on
        bar = self._bar_at(on)
        if self.pending is not None and bar == self.pending[0]:
            to = self.pending[1]
            self.pending = None
            return self._beat_of(to)
        return self._at_bar(beat, bar)

    def _at_bar(self, beat: int, m: int) -> int:
        """At rest, the beat that is to follow ``beat``, the last of the bar before bar ``m``
        (``bars`` after the song's last)."""
        on, r = beat + 1, self.riffs
        i = int(r.run_of[m - 1])
        b = r.runs[i][1]
        ahead = int(r.run_of[b]) if b < self.bars else None
        thin_ahead = ahead is not None and not r.restable[ahead]
        if self.transit:  # on through a fill or a turnaround, none thin (_natural), into a riff
            if m == b and self._long(ahead):
                self.transit = False
                self.held = 0.0
            return on
        if not r.restable[i]:
            return on
        loop = self.loops[i]
        at_end = m == b
        at_loop_end = loop is not None and m == loop[1] and not at_end
        natural = self._natural(i, ahead)
        last_bar = at_loop_end and b - m <= 1 and natural and self.held + self._span(m, b) >= HOLD_S
        if self.held >= HOLD_S or last_bar:
            if natural:
                if at_end:  # on into the next riff, as the song goes
                    self.held = 0.0
                    self.transit = not self._long(ahead)
                return on
            to = self._over_thin(i, m) if thin_ahead and (at_end or at_loop_end) else None
            if to is not None:
                self.held = 0.0
                return self._back(m, to)
        return self._hold(beat, i, m, thin_ahead)

    def _hold(self, beat: int, i: int, m: int, thin_ahead: bool) -> int:
        """Holding run ``i`` at the start of bar ``m``, back only at a seam known to be smooth:
        within SETTLE_S on, but never into a thin part; at the riff's end by the seam there, on
        where it has none; at the end of its loop by the loop, within SETTLE_S only where no seam
        at the riff's end would keep it from a thin part. A loop ending at the riff's end lands
        where the seam there does."""
        b, loose = self.riffs.runs[i][1], self.loose[i]
        land, end = self.loops[i] or (None, None)
        if self.elapsed < SETTLE_S and not thin_ahead:
            return beat + 1
        if m == b:
            return self._back(m, loose)
        if m == end and (self.elapsed >= SETTLE_S or loose is None):
            return self._back(m, land)
        return beat + 1

    def _back(self, end: int, bar: int | None) -> int:
        """The first beat of ``bar``, going there from the start of bar ``end``; of the bar
        standing in for it, where it is a riff's first bar a lengthened loop lands on; of bar
        ``end`` itself where ``bar`` is None."""
        if bar is None:
            return self._beat_of(end)
        stand = self.stand_in.get((end, bar))
        if stand is not None:
            self.pending = (stand + 1, bar + 1)
            return self._beat_of(stand)
        return self._beat_of(bar)

    def _over_thin(self, i: int, m: int) -> int | None:
        """The first bar of the next riff of LONG_RUN bars that can be rested on, past the thin
        part after run ``i``, from bar ``m`` an even number of bars on, if it is as loud within
        CHANGE_DB and rest can hold it; None if there is none."""
        for j in range(i + 1, len(self.riffs.runs)):
            if self.riffs.restable[j] and self._long(j):
                to = self.riffs.runs[j][0]
                near = abs(self.riffs.run_loud[j] - self.riffs.run_loud[i]) <= CHANGE_DB
                return to if near and self._holds(j) and (to - m) % 2 == 0 else None
        return None

    def _natural(self, i: int, ahead: int | None) -> bool:
        """Whether rest may go on from run ``i`` into run ``ahead`` as the song goes: through
        short runs, none thin, into a riff of LONG_RUN bars as loud within CHANGE_DB that rest
        can hold, so that it never goes on through one into whatever comes after it."""
        if ahead is None:
            return False
        for j in range(ahead, len(self.riffs.runs)):
            if not self.riffs.restable[j]:
                return False
            if self._long(j):
                near = abs(self.riffs.run_loud[j] - self.riffs.run_loud[i]) <= CHANGE_DB
                return near and self._holds(j)
        return False

    def _long(self, j: int | None) -> bool:
        return j is not None and self.riffs.runs[j][1] - self.riffs.runs[j][0] >= LONG_RUN

    def _holds(self, j: int) -> bool:
        """Whether rest can hold run ``j``: it has a seam to go back by."""
        return self.loops[j] is not None or self.loose[j] is not None

    def _span(self, x: int, y: int) -> float:
        """s from the start of bar ``x`` to that of bar ``y``."""
        return float(self.riffs.beats[self._beat_of(y)] - self.riffs.beats[self._beat_of(x)])

    def _beat_of(self, bar: int) -> int:
        return int(self.riffs.bar_start[bar]) if bar < self.bars else self.count

    def _bar_at(self, beat: int) -> int:
        return int(self.riffs.bar_of[beat]) if beat < self.count else self.bars

    # --- the seams of each riff, found once ------------------------------------------------------

    def _seam(self, end: int, land: int, distance: float, db: float) -> bool:
        x, y = end - 1, land - 1
        if y < self.riffs.first_whole:  # no whole bar before it
            return False
        r = self.riffs
        return (r.distance(x, y) <= distance and r.tail_distance(x, y) <= distance
                and abs(r.level[:, x] - r.level[:, y]).max() <= db)  # fmt: skip

    def _strict(self, end: int, land: int) -> bool:
        return self._seam(end, land, SEAM_DISTANCE, SEAM_DB)

    def _loose(self, end: int, land: int) -> bool:
        return self._seam(end, land, LOOSE_DISTANCE, LOOSE_DB)

    def _loop(self, a: int, b: int) -> tuple[int, int] | None:
        """The loop of run [a, b): the longest with a strict seam, the later of two as long."""
        best = None
        for end in range(b, a + MIN_LOOP - 1, -1):
            land = self._land(a, end, self._strict)
            if land is not None and (best is None or end - land > best[1] - best[0]):
                best = (land, end)
        return best

    def _land(self, a: int, end: int, smooth: Seam) -> int | None:
        """The earliest bar of the run from bar ``a`` a seam at bar ``end`` lands on by whole
        periods, smoothly, lengthened as far as the riff repeats; None if there is none, as in a
        riff that never comes round."""
        p = self.riffs.periods[int(self.riffs.run_of[a])]
        if p is None:
            return None
        return next((j for j in range(a, end - MIN_LOOP + 1)
                     if self._turns(a, end, j) and self._smooth(end, j, p, smooth)
                     and self._standable(a, end, j, smooth)), None)  # fmt: skip

    def _turns(self, a: int, end: int, land: int) -> bool:
        """Whether going back from bar ``end`` to bar ``land`` moves the riff from bar ``a`` by
        whole periods, an even number of bars."""
        p = self.riffs.periods[int(self.riffs.run_of[a])]
        return p is not None and (end - land) % p == 0 and (end - land) % 2 == 0

    def _smooth(self, end: int, land: int, p: int, smooth: Seam) -> bool:
        """Whether a seam at bar ``end`` lands smoothly on bar ``land``: itself, or as one that
        lands whole periods of ``p`` bars later does where each period on the way repeats the
        next."""
        for j in range(land, end - MIN_LOOP + 1, p):
            if smooth(end, j):
                return True
            if j + p > end - MIN_LOOP or not self._repeats(j, p):
                return False
        return False

    def _repeats(self, x: int, p: int) -> bool:
        """Whether the ``p`` bars from bar ``x`` sound as the ``p`` after them: alike, as loud,
        of the same chords."""
        r = self.riffs
        return all(r.distance(y, y + p) <= SEAM_DISTANCE and r.same_chord(y, y + p)
                   and abs(r.level[:, y] - r.level[:, y + p]).max() <= SEAM_DB
                   for y in range(x, x + p))  # fmt: skip

    def _stand(self, a: int, end: int, smooth: Seam) -> int | None:
        """The bar whole periods after the run's first bar ``a`` that a seam at bar ``end``
        lands on smoothly, and from whose end a strict seam goes on into bar a + 1."""
        on = a + 1
        return next((s for s in range(on, end - MIN_LOOP + 1)
                     if self._turns(a, end, s) and smooth(end, s)
                     and self._turns(a, s + 1, on) and self._strict(s + 1, on)), None)  # fmt: skip

    def _standable(self, a: int, end: int, land: int, smooth: Seam) -> bool:
        """A seam lengthened onto a run's first bar is taken only where a bar can stand in."""
        return land != a or a == 0 or smooth(end, land) or self._stand(a, end, smooth) is not None

    def _seams(self, i: int) -> list[tuple[int, int, Seam]]:
        """The seams of run ``i``: (end, land, how smooth it must be)."""
        b, loop, loose = self.riffs.runs[i][1], self.loops[i], self.loose[i]
        found = [] if loop is None else [(loop[1], loop[0], self._strict)]
        if loose is not None:
            found.append((b, loose, self._strict if self.ends[i] is not None else self._loose))
        return found
