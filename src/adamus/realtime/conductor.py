"""How the music goes on through its song beat by beat, as what the music may do there says
(song_map) and the state it follows: from each place it is at, the next.

In focus the song plays on as it goes, going back at its seam only: the story moves on. At rest
it slows down: rest plays on from wherever focus left it, and focus goes on from wherever rest is,
never jumping at a switch (the owner, 2026-12-21). Where rest jumps, or the song goes back at its
seam, what rest played before is behind as far as its holds go (riff_holds.Holding). On each
downbeat at rest, in this order:

- where rest begins at the beat before, the band still fades out over this one: a jump here is
  heard by it, so it is judged as in focus (song_map.focus_jumps), and no hole is skipped yet;
- where rest begins just before a break its bed falls silent in, within the next bar, and no jump
  leads out, the band plays on through the break until the bed is heard again (carrying), going
  out over its last beat: silence just after a switch is heard as the music cut off, as with the
  vocals (realtime.song_mixer);
- rest holds a riff it has played whole (riff_holds);
- rest skips a hole forward, as a film runs on while one is out;
- in a bar from which it cannot go on for ever, it leaves before the hole by a jump the song
  allows to a bar it can (safe), the runway of a phrase ahead if it can (PHRASE_BARS bars the bed
  is heard in): forward first, the nearest; else back by whole phrases, the nearest; else by any.
"""

from dataclasses import dataclass, replace

import numpy as np

from adamus import constants as c
from adamus.riff_holds import Holding
from adamus.session_format import MUSIC_STARTS
from adamus.song_form import NO_BAR, PHRASE_BARS
from adamus.song_map import SongMap


@dataclass(frozen=True)
class Place:
    """Where the music is: the ``beat`` it plays, the ``state`` it follows, whether the band still
    fades out over this beat as rest began at the beat before (``fading``), the bar the band plays
    on through a break of the bed until (``carrying_to``), and what rest holds (``holding``): none
    in focus, nor before rest is first told."""

    beat: int
    state: str
    fading: bool = False
    carrying_to: int | None = None
    holding: Holding | None = None


class Conductor:
    """Takes the music on through the song ``song_map`` describes (see above)."""

    def __init__(self, song_map: SongMap) -> None:
        self.map = song_map

    def start(self) -> Place:
        """Where the music begins."""
        return Place(int(self.map.bars[self.map.start]), MUSIC_STARTS)

    def switched(self, place: Place, state: str) -> Place:
        """``place`` as the music is switched to ``state`` at its beat."""
        if state == c.FOCUS:
            return Place(place.beat, state)
        first = self.map.next_bar(place.beat)
        return Place(place.beat, state, True, self._break_ahead(first), Holding(first, first))

    def after(self, place: Place) -> Place:
        """Where the music goes after ``place``."""
        on = self.map.beat_after(place.beat)
        if place.state == c.FOCUS:
            return Place(on, place.state)
        bar = self.map.bar_at(on)
        if bar is None:
            return replace(place, beat=on, fading=False)
        holding = place.holding
        if holding is not None and on != place.beat + 1:  # back at the seam
            holding = holding.wrapped(bar)
        if holding is not None and not place.fading and place.carrying_to is None:
            holding, back = self.map.holds.at(holding, bar)
            if back is not None:
                return Place(
                    self._beat(back), place.state, holding=self.map.holds.played(holding, back)
                )
        goes, carrying = self._at_rest(bar, place.fading, place.carrying_to)
        if holding is not None:
            if goes != bar:
                holding = holding.jumped(goes)
            holding = self.map.holds.played(holding, goes)
        return Place(self._beat(goes), place.state, carrying_to=carrying, holding=holding)

    def _at_rest(self, bar: int, fading: bool, carrying: int | None) -> tuple[int, int | None]:
        """The bar rest plays where ``bar`` comes, as it comes ``fading`` or ``carrying`` the band
        to a bar, and the bar it carries the band to after it."""
        song = self.map
        if carrying is not None and (bar == carrying or song.safe[bar]):
            carrying = None
        if carrying is not None:
            return bar, carrying
        if not fading and song.skips[bar] != NO_BAR:
            return int(song.skips[bar]), None
        if song.safe[bar]:
            return bar, None
        ways = self._leaves(bar, song.focus_jumps if fading else song.rest_jumps)
        return (ways[0] if ways else bar), None

    def _leaves(self, bar: int, jumps: np.ndarray) -> list[int]:
        """The safe bars rest may leave ``bar`` for by ``jumps`` or by skipping its hole, the best
        first (see above)."""
        song = self.map
        out = song.ways_out(bar, jumps)
        found = np.flatnonzero(out & song.safe & (song.runway >= PHRASE_BARS))
        if not len(found):
            found = np.flatnonzero(out & song.safe)

        def order(to: int) -> tuple[bool, bool, int]:
            back = bar - to
            return to < bar, back > 0 and (back % PHRASE_BARS != 0 or back < PHRASE_BARS), abs(back)

        return sorted((int(to) for to in found), key=order)

    def _break_ahead(self, bar: int) -> int | None:
        """The first bar the bed is heard in again after a break that comes within ``bar``, the
        next to come, or the one after it, and that rest cannot leave before; None where there is
        none."""
        song = self.map
        heard = song.bed_heard
        if heard[bar] and heard[song.after[bar]]:
            return None
        if song.safe[bar] or (song.ways_out(bar, song.focus_jumps) & song.safe).any():
            return None
        on = song.after[bar] if heard[bar] else bar
        for _ in range(len(song.bars)):  # the song played through once at most
            if heard[on]:
                return on
            on = song.after[on]
        return None

    def _beat(self, bar: int) -> int:
        return int(self.map.bars[bar])
