"""Which beat of the song plays next, so that the music never ends nor begins again, and what was
heard lately is not heard again while there is something else to hear, as an infinite jukebox
plays a song.

A song is its beats; after a beat comes the next one, or a beat it can jump to (its analysis
finds them: song_analysis). The jukebox plays the part of them that the music plays
(song_analysis.rest_of), from its first beat.

After each beat it goes on to the next unless what comes next was heard lately (within RECENT
of the beats it plays) or it has gone on for its run, a number of beats drawn anew after each
jump (RUN_BEATS), but never within AHEAD_BEATS of a jump, so that no jump is a stutter; then it
jumps where what follows was heard longest ago, of the places it can go to from this beat, one
of those as long ago as each other (within TIE_BEATS) drawn at random. Where it cannot go on,
it must jump. So the whole song is heard, in an order that changes,
before anything is heard again.

Where it had to jump into what it had just heard, as at the end of the part where its only jump
leads a few bars back, it does not go on for AHEAD_BEATS first: in "Black or White" (2026-12-02)
those bars ran into that end again, and the music went round the same eight seconds until the
session ended. It jumps on from there as soon as somewhere heard longer ago can be reached.

Measured over an hour of each of the 150 songs of MUSDB18 (2026-11-30): every beat it plays is
heard within twice the song's length, and before it is heard again the rest of the song has
been, almost always; it jumps about twice a minute.
"""

import numpy as np

RUN_BEATS = (64, 129)  # [low, high) beats between two jumps taken for a change: 30 s to 1 min
RECENT = 0.5  # what was heard within this share of the beats it plays is not heard again yet
AHEAD_BEATS = 16  # how much of what follows a beat is looked at: four bars of four beats
TIE_BEATS = 32  # heard this many beats apart, two places are heard as long ago as each other


class Jukebox:
    """The way through the beats ``part`` of a song (song_analysis.rest_of), in order; after
    beat a of each of ``jumps`` (a, b) beat b may come. ``rng`` draws the runs and the choices,
    so that the same draws take the same way."""

    def __init__(
        self, part: np.ndarray, jumps: list[tuple[int, int]], rng: np.random.Generator
    ) -> None:
        self._rng = rng
        kept = set(part.tolist())
        self._goes_on = {beat for beat in kept if beat + 1 in kept}
        self._jumps: dict[int, list[int]] = {}
        for a, b in jumps:
            if a in kept and b in kept:
                self._jumps.setdefault(a, []).append(b)
        self._heard = np.full(int(part.max()) + 1, -np.inf)  # the step each beat was last heard
        self._step = 0
        self._recent = round(RECENT * len(part))
        self._run = self._draw_run()
        self._since_jump = 0
        self._landed_new = True  # where it last jumped to (or began) was not heard lately
        self.first = int(part[0])
        self._hear(self.first)

    def following(self, beat: int) -> int:
        """The beat that is to follow ``beat``, which is heard then."""
        on = beat + 1 if beat in self._goes_on else None
        places = self._jumps.get(beat, [])
        if not places:
            assert on is not None, "every beat of the part leads on"
            return self._went_on(on)
        if on is not None and (
            (self._since_jump < AHEAD_BEATS and self._landed_new)
            or (self._since_jump < self._run and self._ago(on) > self._recent)
        ):
            return self._went_on(on)
        ago = np.array([self._ago(place) for place in places])
        if on is not None and self._ago(on) >= ago.max():  # nowhere better to go
            return self._went_on(on)
        near = np.flatnonzero(ago >= ago.max() - TIE_BEATS)
        chosen = int(self._rng.choice(near))
        self._since_jump, self._run = 0, self._draw_run()
        self._landed_new = on is not None or bool(ago[chosen] > self._recent)
        return self._hear(places[chosen])

    def _went_on(self, beat: int) -> int:
        self._since_jump += 1
        return self._hear(beat)

    def _hear(self, beat: int) -> int:
        self._step += 1
        self._heard[beat] = self._step
        return beat

    def _ago(self, beat: int) -> float:
        """How many steps ago what follows ``beat`` was heard: the latest of AHEAD_BEATS;
        infinitely long ago if never."""
        return self._step - self._heard[beat : beat + AHEAD_BEATS].max()

    def _draw_run(self) -> int:
        return int(self._rng.integers(*RUN_BEATS))
