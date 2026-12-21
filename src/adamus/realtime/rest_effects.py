"""The effects the music goes through at rest, where it steps back as film music does under
dialogue and waits; in focus it is heard as it is. Rest and focus then differ in timbre too, not
only in which stems play.

At rest it goes through EFFECTS, its presence cut (presence) and its occlusion (occlusion), and is
raised by a makeup gain so that it is as loud as without them, as ITU-R BS.1770 weighs loudness.
Without its high frequencies the bed would then be bassier than the song, so its bass, under
BASS_HZ, is raised by a gain of its own through a low shelf (Bristow-Johnson's), never over the bass
of the whole song (within 0.25 dB, the shelf half-way at BASS_HZ); the bed then lacks what its bass
would have given of its loudness (0.8 dB in Shot In The Dark, whose bass is held most in the
library, by 1.4 dB).

Between the two the music is heard on the direct path as much as ``direct`` says, from 0, at rest,
to 1, in focus, and through the effects for the rest, as Steam Audio mixes a partly occluded source:
the low frequencies are the same all along, the higher ones scaled by ``direct``. Its power goes
between that at rest and that in focus with the square of ``direct``: exactly through the occlusion
alone, within 0.02 dB with the presence cut, and within 0.3 dB with the bass held by 1.4 dB (pink
noise). The effects run through every block whatever ``direct`` is, so that the music is the same
however it is cut into blocks and however often it turns.

What of the bed is heard at rest is its band MELODY_HZ, over its bass, where a melody is
(melody_at_rest): the bass alone left was heard as a faint melody that "may well be a resting
riff" (page 10, question 4, 2026-12-21), while the middle 14-19 dB under its usual level was
heard as silence (#thatPOWER's breakdown, pages 5 and 8).
"""

from collections.abc import Callable, Iterator

import numpy as np
from scipy.signal import butter, sosfilt

from adamus import constants as c
from adamus.realtime.filters import Filter, FilterChain
from adamus.realtime.occlusion import transmission
from adamus.realtime.presence import presence_cut
from adamus.session_format import OCCLUSION, PRESENCE
from adamus.song_analysis import decibels, k_filters
from adamus.song_library import FULL_SCALE

EFFECTS: dict[str, Callable[[int], Filter]] = {PRESENCE: presence_cut, OCCLUSION: transmission}
BASS_HZ = 150.0  # the bass of the bed, its kick in it (the octaves of 63 and 125 Hz), lies under
PIECE = 2**18  # frames of a song measured at once, so that a whole song is never in memory twice
MELODY_HZ = (BASS_HZ, 4000.0)
MELODY_ORDER = 4  # of the Butterworth band pass that keeps it


class RestEffects:
    """The effects at rest on the music at ``rate`` [frames x CHANNELS], its bed at rest raised
    by ``makeup`` and its bass by ``bass`` (makeup_gains)."""

    def __init__(self, rate: int, makeup: float, bass: float) -> None:
        self._makeup = makeup
        self._chain = chain(rate, bass / makeup)

    def apply(self, sound: np.ndarray, direct: np.ndarray) -> np.ndarray:
        """``sound`` with each of its frames heard on the direct path as much as ``direct``
        says, through the effects for the rest."""
        through = self._chain(sound)
        share = direct[:, None]
        gain = 1 / np.sqrt(share**2 + (1 - share**2) / self._makeup**2)
        return gain * (through + share * (sound - through))


def chain(rate: int, bass_ratio: float) -> FilterChain:
    """EFFECTS at ``rate`` in their order, then the low shelf that scales the bass by
    ``bass_ratio`` against the rest of the music."""
    return FilterChain(
        [*(effect(rate) for effect in EFFECTS.values()), bass_shelf(rate, bass_ratio)]
    )


def direct_in(state: str) -> float:
    """How much of the music is heard on the direct path in ``state``: all of it in focus,
    none at rest."""
    return 1.0 if state == c.FOCUS else 0.0


def makeup_gains(
    stems: dict[str, np.ndarray], rest: dict[str, float], rate: int
) -> tuple[float, float]:
    """The gains of the bed of a song at rest and of its bass: the bed through EFFECTS as loud
    as without them (BS.1770: the power of each channel K-weighted, added, over the whole song
    without gating), its bass as much but never raised over the bass of the whole song; the
    stems of the song 16-bit at ``rate`` (song_library.stems_in) and ``rest`` the gains of
    those of its bed at rest. Never so much that the bed peaks over the whole song, which lowers
    the two alike, and the gain of the bed never under 1."""
    through = chain(rate, 1.0)
    weighted, weighted_through = (
        FilterChain(list(k_filters(rate))),
        FilterChain(list(k_filters(rate))),
    )
    bed_bass, song_bass = FilterChain(bass_band(rate)), FilterChain(bass_band(rate))
    power = power_through = bed_bass_power = song_bass_power = peak = peak_through = 0.0
    for song, bed in pieces(stems, rest):
        filtered = through(bed)
        power += float(np.sum(weighted(bed) ** 2))
        power_through += float(np.sum(weighted_through(filtered) ** 2))
        bed_bass_power += float(np.sum(bed_bass(filtered) ** 2))
        song_bass_power += float(np.sum(song_bass(song) ** 2))
        peak = max(peak, float(np.abs(song).max()))
        peak_through = max(peak_through, float(np.abs(filtered).max()))
    if peak_through == 0:  # a bed that never sounds
        return 1.0, 1.0
    loudness_gain = float(np.sqrt(power / power_through))
    bass_room = np.sqrt(song_bass_power / bed_bass_power) if bed_bass_power > 0 else loudness_gain
    bass_ratio = min(loudness_gain, max(1.0, float(bass_room))) / loudness_gain
    if bass_ratio < 1:  # the bed peaks otherwise with its bass held
        held = chain(rate, bass_ratio)
        peak_through = max(float(np.abs(held(bed)).max()) for _, bed in pieces(stems, rest))
    makeup = max(1.0, min(loudness_gain, peak / peak_through))
    return makeup, makeup * bass_ratio


def bass_shelf(rate: int, gain: float) -> Filter:
    """At ``rate``: what lies under BASS_HZ scaled by ``gain``, what lies over it kept, the
    shelf of slope 1 (the steepest with no overshoot); none at a ``gain`` of 1."""
    level = np.sqrt(gain)
    w = 2 * np.pi * BASS_HZ / rate
    root, cos = np.sqrt(level) * np.sin(w) * np.sqrt(2), np.cos(w)
    up, down = (level + 1) - (level - 1) * cos, (level + 1) + (level - 1) * cos
    return (
        level * np.array([up + root, 2 * ((level - 1) - (level + 1) * cos), up - root]),
        np.array([down + root, -2 * ((level - 1) + (level + 1) * cos), down - root]),
    )


def bass_band(rate: int) -> list[Filter]:
    """What lies under BASS_HZ at ``rate``: a Linkwitz-Riley low pass of the fourth order, two
    Butterworth low passes of the second order (Bristow-Johnson's biquads)."""
    w = 2 * np.pi * BASS_HZ / rate
    a, cos = np.sin(w) / np.sqrt(2), np.cos(w)  # its Q 1 / sqrt(2)
    low_pass = (np.array([1 - cos, 2 * (1 - cos), 1 - cos]) / 2, np.array([1 + a, -2 * cos, 1 - a]))
    return [low_pass, low_pass]


def pieces(
    stems: dict[str, np.ndarray], rest: dict[str, float]
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The whole song and its bed at rest, PIECE frames at a time, from ``stems`` 16-bit and
    ``rest`` the gains of those of the bed."""
    for begin in range(0, len(next(iter(stems.values()))), PIECE):
        parts = {name: stem[begin : begin + PIECE] / FULL_SCALE for name, stem in stems.items()}
        bed = np.asarray(sum(parts[name] * gain for name, gain in rest.items()))
        yield np.asarray(sum(parts.values())), bed


def melody_at_rest(
    stems: dict[str, np.ndarray], rest: dict[str, float], rate: int, makeup: float, bass: float,
    beats: list[float],
) -> np.ndarray:  # fmt: skip
    """How loud the melody of the bed is heard at rest in each beat from each of ``beats`` (s) to
    the next, in dB: its band MELODY_HZ, both channels as one, of the stems at their gains at rest
    ``rest`` through the effects at rest, raised by ``makeup`` and its bass by ``bass``."""
    effects = RestEffects(rate, makeup, bass)
    band = np.asarray(butter(MELODY_ORDER, MELODY_HZ, btype="band", fs=rate, output="sos"))
    state = np.zeros((len(band), 2))
    edges = (np.asarray(beats) * rate).astype(int)
    power = np.zeros(len(edges) - 1)
    done = 0
    for _, bed in pieces(stems, rest):
        heard = effects.apply(bed, np.zeros(len(bed))).mean(axis=1)
        melody, state = sosfilt(band, heard, zi=state)
        beat = np.searchsorted(edges, done + np.arange(len(bed)), side="right") - 1
        inside = (beat >= 0) & (beat < len(power))
        power += np.bincount(beat[inside], melody[inside] ** 2, minlength=len(power))
        done += len(bed)
    return decibels(power / np.maximum(np.diff(edges), 1))
