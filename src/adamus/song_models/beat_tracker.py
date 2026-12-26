"""The model that finds the beats and the bars of a song: Beat This! (Foscarin, Schlüter and
Widmer, ISMIR 2024; MIT licence), the version it uses by default (final0), trained on all their data
but GTZAN."""

from functools import cache
from typing import TYPE_CHECKING

import numpy as np

from adamus.song_models.downloads import BEAT_TRACKER

if TYPE_CHECKING:
    from beat_this.inference import Audio2Beats


@cache
def beat_tracker() -> "Audio2Beats":
    """The model, loaded once. Imported here, as it brings torch, which nothing but the models
    needs."""
    from beat_this.inference import Audio2Beats

    return Audio2Beats(checkpoint_path=str(BEAT_TRACKER.file()), device="cpu")


def beats_of(mixture: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """The beats and the downbeats of a song (mono at ``rate``), in seconds."""
    beats, downbeats = beat_tracker()(mixture, rate)
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)
