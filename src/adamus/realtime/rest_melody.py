"""How loud the melody of the bed is at rest, beat by beat: whether rest is heard there at all
(song_map). It is the band MELODY_HZ of the bed, over its bass: the bass alone left was heard as a
faint melody that "may well be a resting riff" (page 10, question 4, 2026-12-21), while the middle
14-19 dB under its usual level was heard as silence (#thatPOWER's breakdown, pages 5 and 8).

It is measured in the balance the presence cut and the occlusion give rest, not through the leveler,
the envelope smearing and the low cut too (rest_effects): they move the levels of quiet bars, and
what song_map calls quiet was found without them.
"""

import numpy as np
from scipy.signal import butter, sosfilt

from adamus.realtime.filters import FilterChain
from adamus.realtime.makeup import played
from adamus.realtime.occlusion import partition
from adamus.realtime.presence import presence_cut
from adamus.song_analysis import decibels

MELODY_HZ = (150.0, 4000.0)
MELODY_ORDER = 4  # of the Butterworth band pass that keeps it


def melody_at_rest(
    stems: dict[str, np.ndarray], rest: dict[str, float], rate: int, beats: list[float]
) -> np.ndarray:
    """How loud the melody of the bed, the ``stems`` at their gains at rest ``rest``, is in each
    beat from each of ``beats`` (s) to the next, in dB, both channels as one."""
    balance = FilterChain([presence_cut(rate), partition(rate)])
    band = np.asarray(butter(MELODY_ORDER, MELODY_HZ, btype="band", fs=rate, output="sos"))
    state = np.zeros((len(band), 2))
    edges = (np.asarray(beats) * rate).astype(int)
    power = np.zeros(len(edges) - 1)
    done = 0
    for bed in played(stems, rest):
        melody, state = sosfilt(band, balance(bed).mean(axis=1), zi=state)
        beat = np.searchsorted(edges, done + np.arange(len(bed)), side="right") - 1
        inside = (beat >= 0) & (beat < len(power))
        power += np.bincount(beat[inside], melody[inside] ** 2, minlength=len(power))
        done += len(bed)
    return decibels(power / np.maximum(np.diff(edges), 1))
