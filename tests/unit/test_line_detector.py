"""line_detector: the model that hears where the lines of the lyrics begin."""

import numpy as np
import pytest

from adamus.song_models import line_detector
from adamus.song_models.line_detector import LOUD, OVERLAP_S, PIECE_S, RATE, STEP, answer

# What the model of its authors, run from their own code with these weights, answers to the voice
# of test_the_model_answers_as_its_authors_built_it, every tenth step (2026-12-25).
AUTHORS = [0.0044, 0.0052, 0.0123, 0.0125, 0.0116, 0.0435, 0.1, 0.0085, 0.0093,
           0.0066, 0.0105, 0.0329, 0.0173, 0.0044, 0.0041, 0.0037, 0.003, 0.0099]  # fmt: skip


def test_the_model_answers_as_its_authors_built_it():
    """A voice of six notes, a rest after every other."""
    times = np.arange(6 * RATE) / RATE
    phase = 2 * np.pi * np.cumsum(np.repeat([220, 247, 262, 294, 330, 196], RATE)) / RATE
    voice = 1.2 * LOUD * (np.sin(phase) + 0.5 * np.sin(2 * phase)) * (times % 2 < 1.5)
    answered = answer(voice)
    assert len(answered) == len(voice) // STEP
    assert answered[::10] == pytest.approx(AUTHORS, abs=2e-4)


def test_the_model_hears_every_song_as_loud_piece_by_piece_as_one(monkeypatch):
    """A voice longer than two pieces, however loud: each piece is heard at the loudness of the
    whole, and where two overlap their answers, here the same, add up to one."""
    given: list[np.ndarray] = []

    def answered(voice):
        given.append(voice)
        return np.full(len(voice) // STEP, 0.5)

    monkeypatch.setattr(line_detector, "answer", answered)
    seconds = 2 * PIECE_S
    voice = 0.01 * np.sin(np.arange(round(seconds * RATE)))
    likely = line_detector.line_starts(voice)
    assert len(likely) == len(voice) // STEP
    assert likely == pytest.approx(np.full(len(likely), 0.5), abs=1e-6)
    assert [len(piece) / RATE for piece in given] == pytest.approx(
        [PIECE_S, PIECE_S, seconds - 2 * (PIECE_S - OVERLAP_S)], abs=0.1
    )
    assert np.sqrt(np.mean(given[0] ** 2)) == pytest.approx(LOUD, rel=1e-3)
