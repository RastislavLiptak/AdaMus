"""Temporal envelope smearing of the music at rest (Drullman, Festen and Plomp, JASA 1994): the
articulation of each stem is blurred, its timbre and its notes stay. In every band over LOW_HZ the
power is drawn towards its own average over AVERAGE_S, so that the long-term spectrum is kept and
the quick swings within the band are not: those of 4 to 16 Hz, which carry the articulation of
speech and of played notes alike. A sound that changes from moment to moment disrupts one's own
thoughts, one that holds still hardly does, and it is the change of its spectrum that counts
(Schlittenlacher, Staab, Celebi, Samel and Ellermeier, JASA 2019).

It works on the short-time Fourier transform of each stem, both its channels scaled alike so that
the stereo stays: windows of WINDOW_S, a quarter of one apart, BANDS bands of equal width in octaves
from LOW_HZ up. The gain is AMOUNT of what would hold the band wholly at its average, lifting it by
MOST_BOOST_DB at the most (the two averages part by too little to cut it by more than 5 dB); a band
that does not play is not lifted. What lies under LOW_HZ is left as it is, as there a window holds a
few cycles of a tone only.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter

from adamus.realtime.filters import amplitude
from adamus.song_analysis import POWER_FLOOR
from adamus.song_library import CHANNELS

AMOUNT = 0.6  # 0 leaves a band as it is, 1 holds it wholly at its average
AVERAGE_S = 0.08
NOW_S = 0.01  # what the power of a band now is averaged over
LOW_HZ = 250.0
BANDS = 24
WINDOW_S = 1024 / 48000  # to the nearest power of two of samples
OVERLAP = 4  # windows over each sample
MOST_BOOST_DB = 9.0
GREATEST = amplitude(MOST_BOOST_DB)  # the gain
UNHEARD = 1e-6  # a band this far under the loudest of its stem (60 dB in power) does not play


class EnvelopeSmearing:
    """The smearing of ``stems`` stems at ``rate``, whose sound comes in pieces [stems x frames x
    CHANNELS] and is heard ``latency`` frames after it came."""

    def __init__(self, rate: int, stems: int) -> None:
        size = 2 ** round(np.log2(WINDOW_S * rate))
        self.latency = size
        self._hop = size // OVERLAP
        self._window = np.sin(np.pi * np.arange(size) / size) ** 2  # Hann
        # on the way in and out, OVERLAP windows over each sample, they add up to this
        self._scale = OVERLAP * np.mean(self._window**2)
        edges = np.geomspace(LOW_HZ, rate / 2, BANDS + 1)
        # which band each frequency of a window lies in: 0 under them all, which is left alone
        self._bands = np.digitize(np.fft.rfftfreq(size, 1 / rate), edges[:-1])
        self._within = np.eye(BANDS + 1)[self._bands]  # the same as 1 in its band, 0 in the others
        self._smoothing = np.exp(-self._hop / (np.array([NOW_S, AVERAGE_S]) * rate))
        self._averages = np.zeros((2, stems, 1, BANDS + 1))  # the states of the two averages
        self._come = np.zeros((stems, size - self._hop, CHANNELS))  # of the window next to fill
        self._made = np.zeros((stems, size, CHANNELS))  # sound made whole, then that being made
        self._whole = self._hop  # frames of it made whole and not heard yet

    def __call__(self, sound: np.ndarray) -> np.ndarray:
        size, hop, frames = self.latency, self._hop, sound.shape[1]
        come = np.concatenate([self._come, sound], axis=1)
        windows = max(0, (come.shape[1] - size) // hop + 1)
        self._come = come[:, windows * hop :]
        made = np.concatenate([self._made, np.zeros((len(sound), windows * hop, CHANNELS))], axis=1)
        if windows:
            smeared = self._smeared(sliding_window_view(come, size, axis=1)[:, ::hop])
            for index in range(windows):
                begin = self._whole + index * hop
                made[:, begin : begin + size] += smeared[:, index]
        self._whole += windows * hop - frames
        self._made = made[:, frames:]
        return made[:, :frames]

    def _smeared(self, windows: np.ndarray) -> np.ndarray:
        """``windows`` of the stems [stems x windows x CHANNELS x frames] smeared [stems x
        windows x frames x CHANNELS], to be added up where they overlap."""
        spectra = np.fft.rfft(windows * self._window)
        power = np.sum(spectra.real**2 + spectra.imag**2, axis=2)
        smeared = np.fft.irfft(spectra * self._gain(power @ self._within)[:, :, None, self._bands])
        return np.swapaxes(smeared * self._window / self._scale, -2, -1)

    def _gain(self, power: np.ndarray) -> np.ndarray:
        """The gain of each band in each window by its ``power`` [stems x windows x bands]."""
        now, average = (self._averaged(index, power) for index in range(2))
        loudest = average[:, :, 1:].max(axis=2, keepdims=True)
        most = np.where(average >= loudest * UNHEARD, GREATEST, 1.0)
        gain = np.minimum(((average + POWER_FLOOR) / (now + POWER_FLOOR)) ** (AMOUNT / 2), most)
        gain[:, :, 0] = 1.0  # what lies under LOW_HZ
        return gain

    def _averaged(self, index: int, power: np.ndarray) -> np.ndarray:
        keep = self._smoothing[index]
        averaged, self._averages[index] = lfilter(
            [1 - keep], [1, -keep], power, axis=1, zi=self._averages[index]
        )
        return averaged
