"""The model that hears where a line of lyrics begins, from the voice alone: no words are
recognised, so it works in any language.

It is the boundary detector of Huang, Benetos and Ewert (Improving Lyrics Alignment through Joint
Pitch Detection, ICASSP 2022), with the weights they published: a residual convolution over a mel
spectrogram, then three recurrent layers. Built here as they built it, the names of its parts those
its weights carry; the last two recurrent layers take each step of time for itself, as theirs do.
It follows their code, Copyright (c) 2022 Jiawen Huang, under the MIT License, whose text is in
LICENSE.

This module brings torch as it is imported: line_ends imports it only as it needs it.
"""

import warnings
from functools import cache

import librosa
import numpy as np
import torch
from torch import nn
from torch.nn import functional

from adamus.song_models.downloads import LINE_DETECTOR
from adamus.song_models.pieces import pieces

RATE = 22050  # Hz: of the voice it hears
FFT, HOP, MEL_BANDS = 512, 256, 128  # its spectrogram
KERNEL = 3  # of each of its convolutions
POOLED = 3  # frames of the spectrogram one step of its answer stands for
STEP = POOLED * HOP  # samples of the voice from one step of its answer to the next
STEP_S = STEP / RATE
LOUD = 10 ** (-24.0 / 20)  # the root mean square of the voice of a song as it hears it
PIECE_S, OVERLAP_S = 60.0, 10.0
FEATURE_MAPS = WIDTH = 32


class NormedOverMels(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(MEL_BANDS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [batch x channels x mels x frames]
        return self.layer_norm(x.mT).mT


class Residual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cnn1 = nn.Conv2d(FEATURE_MAPS, FEATURE_MAPS, KERNEL, padding=KERNEL // 2)
        self.cnn2 = nn.Conv2d(FEATURE_MAPS, FEATURE_MAPS, KERNEL, padding=KERNEL // 2)
        self.layer_norm1, self.layer_norm2 = NormedOverMels(), NormedOverMels()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cnn1(functional.gelu(self.layer_norm1(x)))
        return x + self.cnn2(functional.gelu(self.layer_norm2(y)))


class BothWays(nn.Module):
    def __init__(self, width: int, batch_first: bool) -> None:
        super().__init__()
        self.BiLSTM = nn.LSTM(width, WIDTH, batch_first=batch_first, bidirectional=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.BiLSTM(x)[0]


class LineDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cnn_layers = nn.Sequential(
            nn.Conv2d(1, FEATURE_MAPS, KERNEL, padding=KERNEL // 2), nn.ReLU()
        )
        self.rescnn_layers = nn.Sequential(Residual())
        self.maxpooling = nn.MaxPool2d((2, POOLED))
        self.fully_connected = nn.Linear(FEATURE_MAPS * MEL_BANDS // 2, WIDTH)
        self.bilstm_layers = nn.Sequential(
            BothWays(WIDTH, True), BothWays(2 * WIDTH, False), BothWays(2 * WIDTH, False)
        )
        self.classifier = nn.Sequential(nn.Linear(2 * WIDTH, 1))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:  # [batch x 1 x mels x frames]
        heard = self.maxpooling(self.rescnn_layers(self.cnn_layers(mel)))
        steps = self.fully_connected(heard.flatten(1, 2).transpose(1, 2))
        return torch.sigmoid(self.classifier(self.bilstm_layers(steps)))[..., 0]


@cache
def line_detector() -> LineDetector:
    """The model with the weights its authors published, loaded once."""
    detector = LineDetector()
    published = torch.load(LINE_DETECTOR.file(), map_location="cpu", weights_only=True)
    detector.load_state_dict(published["model_state_dict"])
    return detector.eval()


def line_starts(voice: np.ndarray) -> np.ndarray:
    """How likely a line begins at each STEP of ``voice`` (mono at RATE, not silent), 0 to 1: every
    song is heard LOUD, as the answer depends on it, and piece by piece, for the memory."""
    voice = voice * LOUD / np.sqrt(np.mean(voice**2))
    likely = np.zeros(len(voice) // STEP)
    piece, overlap = (round(seconds / STEP_S) for seconds in (PIECE_S, OVERLAP_S))
    for start, end, heard in pieces(len(likely), piece, overlap):
        likely[start:end] += answer(voice[start * STEP : end * STEP]) * heard
    return likely


def answer(voice: np.ndarray) -> np.ndarray:
    """What the model answers to a piece of the voice, at each STEP of it."""
    with warnings.catch_warnings():  # as trained: its lowest bands are narrower than a bin
        warnings.filterwarnings("ignore", "Empty filters detected in mel frequency basis")
        mel = librosa.feature.melspectrogram(
            y=voice.astype(np.float32), sr=RATE, n_fft=FFT, hop_length=HOP, n_mels=MEL_BANDS,
            htk=True, norm=None, pad_mode="reflect",
        )  # fmt: skip
    with torch.inference_mode():
        return line_detector()(torch.from_numpy(mel)[None, None])[0].numpy()
