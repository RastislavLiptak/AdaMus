"""The effects the music goes through at rest, where it steps back as film music does under
dialogue and waits; in focus it is heard as it is. Rest and focus then differ in timbre too, not
only in which stems play.

At rest it goes through EFFECTS in their order: each stem through its own leveler (leveler) and
envelope smearing (envelope_smearing), which take the pulse of the beat and the articulation of
the notes out of it, and all of them together through the presence cut (presence) and the
occlusion (occlusion), which take its high frequencies; then it is raised by its makeup gains
(makeup). On 61 s of each of the 8 songs of the library (2026-12-22) rest has so half the strength
of the onsets of focus and of the movement of its bass; the lighter effects of before, the last two
alone, left it 70 and 87 % of them, and still drew attention.

The effects on the stems hear the music ``ahead`` of the output: a song is known before it plays,
so nothing is delayed, neither the music in focus nor its way to rest and back. They act on a stem
before its gain, so that they do not work against its moves.

Between rest and focus the music is heard on the direct path as much as ``direct`` says, from 0, at
rest, to 1, in focus, and through the effects for the rest, as Steam Audio mixes a partly occluded
source: its loudness goes from the one to the other without a dip. The effects run through every
block whatever ``direct`` is, so that the music is the same however it is cut into blocks and
however often it turns.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from adamus import constants as c
from adamus.realtime.envelope_smearing import EnvelopeSmearing
from adamus.realtime.filters import Filter, FilterChain
from adamus.realtime.leveler import Leveler
from adamus.realtime.makeup import NO_MAKEUP, PIECE, MakeupGains
from adamus.realtime.occlusion import transmission
from adamus.realtime.presence import presence_cut
from adamus.session_format import ENVELOPE_SMEARING, LEVELER, OCCLUSION, PRESENCE
from adamus.song_library import sound_of

STEM_EFFECTS = {LEVELER: Leveler, ENVELOPE_SMEARING: EnvelopeSmearing}  # on each stem alone
MIX_EFFECTS: dict[str, Callable[[int], list[Filter]]] = {  # on all of them together
    PRESENCE: lambda rate: [presence_cut(rate)],
    OCCLUSION: transmission,
}
EFFECTS = [*STEM_EFFECTS, *MIX_EFFECTS]


class RestEffects:
    """The effects at rest on the music of ``stems`` stems at ``rate``, its bed at rest raised by
    its ``makeup`` gains. What comes in is heard ``ahead`` frames later."""

    def __init__(self, rate: int, stems: int, makeup: MakeupGains) -> None:
        self._on_stems = [effect(rate, stems) for effect in STEM_EFFECTS.values()]
        self._on_mix = FilterChain(
            [stage for effect in MIX_EFFECTS.values() for stage in effect(rate)]
        )
        self._shelves = FilterChain(makeup.shelves(rate))
        self._makeup = makeup.makeup
        self.ahead = sum(effect.latency for effect in self._on_stems)

    def hear_ahead(self, coming: np.ndarray) -> None:
        """The first ``ahead`` frames of the stems, before any is heard."""
        self.through(coming, np.zeros(coming.shape[:2]))

    def through(self, coming: np.ndarray, gains: np.ndarray) -> np.ndarray:
        """The next frames of the stems together through EFFECTS, not raised [frames x CHANNELS],
        each stem at its ``gains`` [stems x frames] by then; ``coming`` is how the stems sound
        ``ahead`` frames later, before their gains [stems x frames x CHANNELS]."""
        for effect in self._on_stems:
            coming = effect(coming)
        return self._on_mix(np.sum(coming * gains[:, :, None], axis=0))

    def apply(
        self, sound: np.ndarray, coming: np.ndarray, gains: np.ndarray, direct: np.ndarray
    ) -> np.ndarray:
        """``sound``, the stems together at their ``gains``, with each of its frames heard on the
        direct path as much as ``direct`` says, through the effects for the rest, of which
        ``coming`` comes in ahead (see through)."""
        through = self._shelves(self.through(coming, gains))
        share = direct[:, None]
        gain = 1 / np.sqrt(share**2 + (1 - share**2) / self._makeup**2)
        return gain * (through + share * (sound - through))


def direct_in(state: str) -> float:
    """How much of the music is heard on the direct path in ``state``: all of it in focus,
    none at rest."""
    return 1.0 if state == c.FOCUS else 0.0


def bed_at_rest(stems: dict[str, np.ndarray], rest: dict[str, float], rate: int) -> np.ndarray:
    """The bed of a song, its ``stems`` 16-bit at ``rate`` (song_library.stems_in) at their gains
    at rest ``rest``, through the effects at rest from its beginning to its end, not raised
    [frames x CHANNELS]. The effects on the mix are linear, so each stem goes through them alone,
    side by side with the others."""
    with ThreadPoolExecutor(len(rest)) as side_by_side:
        heard = side_by_side.map(lambda name: at_rest(stems[name], rest[name], rate), rest)
        bed = np.zeros_like(next(iter(stems.values())), dtype=np.float32)
        for stem in heard:
            bed += stem
        return bed


def at_rest(stem: np.ndarray, gain: float, rate: int) -> np.ndarray:
    """The whole ``stem`` at its ``gain`` through the effects at rest."""
    effects = RestEffects(rate, 1, NO_MAKEUP)
    effects.hear_ahead(sound_of([stem], 0, effects.ahead))
    heard = np.empty(stem.shape, dtype=np.float32)
    for begin in range(0, len(stem), PIECE):
        piece = heard[begin : begin + PIECE]
        coming = sound_of([stem], begin + effects.ahead, len(piece))
        piece[:] = effects.through(coming, np.full((1, len(piece)), gain))
    return heard
