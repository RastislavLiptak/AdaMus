"""What is found in the sound of a song, which the music follows: its beats and bars, the pauses
of its vocals and the ends of their lines (line_ends), where each of its stems is not heard, how
high and how loud each sounds, and how each sounds slice by slice of its beats, and the chords of
its instruments.

The beats and the downbeats, the first beats of the bars, are found by a model
(song_models.beat_tracker): librosa finds beats but not bars, and the music goes back only by
whole bars (song_form). A beat here is the stretch from one beat to the next; only those from
where the song first sounds to where it last does are kept, and of the downbeats those within half
a beat of one. Each beat is told in SLICES equal slices, sixteenths in a bar of
four, so that where in a beat a note sounds tells two beats apart: of each stem its log-mel
spectrum (MELS bands, the mean over the slice), which tells which instruments play and how, not
their notes, and its level; of its instruments that have pitch, all but the drums and the vocals,
the chroma (the mean over the slice), which tells their notes, their tuning as librosa estimates
it from them. They are kept to FEATURE_DECIMALS, far finer than any difference heard: kept so,
the form of each song of the library is the same as with every digit (2026-12-21).

The vocals pause between phrases where they are VOICE_DB under how loud they sang in the
VOICE_AROUND_S around for PAUSE_S at least: against how loud they sing there, not in the loudest
part of the song, so that a phrase sung softly, or over the reverb and the other instruments its
stem also holds, ends too. Measured on 25 songs of MoisesDB, their own stems (2026-12-01): their
phrases end 16.7 times a minute of singing (7.3 against the loudest of the song with 30 dB), the
next end 3.0 s on (median; 7.9 s), within 8 s 75 % of the time (50 %); some vocals never pause.
In the vocals the separation gives of those songs it finds the same pauses (F1 0.94, median), and
the bed is the same where the stems are (2026-12-01).
They stop between words where, their level averaged over GAP_SMOOTH_S, they are GAP_DB under the
loudest around for GAP_S at least: where a word is not cut, which they go out in before a jump
that would cut them, as any is better than the cut. On the same songs: 70 gaps a minute of
singing, the next 0.8 s on (median), within 3 s 90 % of the time. Going out at rest, they wait
for a pause instead: a breath within a line, half a second and 11 dB under, was heard as the line
cut off too soon (2026-12-01); but near the end of a stop of the bed they go out in a breath as
well (breaths_of, realtime.song_mixer), and where no pause comes, by the end of a line.

The bed stops where its level averaged over STOP_SMOOTH_S is STOP_DB under its median for STOP_S at
least, or UNHEARD_DB under its loudest, where it is silent for most of the song: a hole in the music
at rest, though a stem still sounds faintly in it or it is too short for the stems to be told as not
heard. In the songs of the library (2026-12-25) every
silence of all its stems that long is one, and 24 more are, half a second to a second mostly.

A stem is not heard where it is UNHEARD_DB under the loudest of the song for UNHEARD_S at least.
How high it sounds is where its spectrum is centred (its spectral centroid), the median over
where it is no more than UNHEARD_DB under its own loudest. How loud it sounds is the mean power
of its sound weighted as ITU-R BS.1770 weighs loudness (K-weighting), which counts the bass for
less than a power would: the bed, the stems that carry the rest (stems.bed_of), plays at rest no
louder than REST_UNDER_DB under the whole song, the stems added up, so that what joins it in
focus stands out of it; 4 dB is the median of how much louder the whole song is than its steady
stems in 25 songs of MoisesDB (1.5 to 7.9 dB, 2026-12-01), and twice and more a step the ear
notices. A bed more than FAR_UNDER_DB under its song, beyond any of those, is joined at rest by
the drums, as quiet as brings it to FAR_UNDER_DB: Winner's piano and other instruments, 11 dB
under the song its drums and vocals carry, were heard at rest as empty, and with its drums 7.3 dB
quieter joining them as better at both places tried (2026-12-05).
"""

import itertools
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import lfilter

from adamus.errors import AdamusError
from adamus.line_ends import line_ends_of
from adamus.song_models.beat_tracker import beats_of
from adamus.stems import BEAT, VOICE, bed_of

ANALYSIS_RATE = 22050  # Hz: the song is analysed at this rate
NO_BEAT = "the song has no beat that could be followed"
# How long a stretch the silence and the pauses are told by: a whole number of samples near
# 10 ms, and times counted in it as long as it really is, not drifting late along a song.
STRETCH = ANALYSIS_RATE // 100
LEVEL_S = STRETCH / ANALYSIS_RATE
SILENCE_DB = 60.0  # a stretch this far under the loudest of the song is silence
VOICE_DB = 15.0  # vocals this far under how loud they sang around pause, the reverb dying away
VOICE_AROUND_S = 3.0  # the stretches around one, it in their middle: a phrase or so
PAUSE_S = 0.3  # vocals silent this long pause between phrases; shorter they breathe in one
BREATH_S = 0.2  # vocals silent this long breathe, within a phrase too
GAP_DB, GAP_S = 6.0, 0.2  # vocals this far under the loudest around this long rest between words
GAP_SMOOTH_S = 0.05  # how long the level of the vocals is averaged over for their gaps
STOP_SMOOTH_S = 0.1  # how long the level of the bed is averaged over for its stops
STOP_DB, STOP_S = 22.0, 0.4  # so averaged, the bed stops this far under its median for this long
UNHEARD_DB = 40.0
UNHEARD_S = 1.0
HEARD_LEAST_S = LEVEL_S / 2  # heard for less than this, a stem is not: times added up round
POWER_FLOOR = 1e-12  # the power of a silent stretch, which has no level in decibels
DECIBELS = 10  # times the logarithm of a power
LOG_BASE = 10  # of that logarithm
SLICES = 4  # of a beat: sixteenths in a bar of four
HOP = 256  # samples between two frames of the features: 12 ms, a slice of a beat at 300 BPM is 50
MELS = 32  # bands of a stem's spectrum: its sound, not its notes, which the chroma tells
FLOOR_DB = -80.0  # a band of a stem quieter than this is as silent as it gets
LEVEL_FLOOR_DB = -100.0  # and a stem
FEATURE_DECIMALS = 3
LEAST_BEATS = 2  # a beat is the stretch from one to the next
PITCH_CLASSES = 12
CHROMA_BINS = 3 * PITCH_CLASSES  # of the spectrum the chroma is taken from, an octave
REGISTER_FFT = 4096  # samples of a spectrum whose centre is found: low notes apart, 0.19 s
# Hz, Q, and the gain of 4 dB as Bristow-Johnson's shelf takes it (the root of its amplitude):
# the head's own lift of what is high
K_SHELF = (1500.0, 1 / np.sqrt(2), 10 ** (4.0 / 40))
K_HIGH_PASS = (38.0, 0.5)  # Hz, Q: what is too low to be heard as loud
REST_UNDER_DB = 4.0
REST_UNDER = 10 ** (-REST_UNDER_DB / DECIBELS)  # as a share of the power of the whole song
FAR_UNDER_DB = 8.0
FAR_UNDER = 10 ** (-FAR_UNDER_DB / DECIBELS)


@dataclass(frozen=True)
class Analysis:
    beats: list[float]  # s, from where the song first sounds to where it last does
    downbeats: list[int]  # the beats a bar begins on
    pauses: list[list[float]]  # of its vocals between phrases, each [start_s, end_s]
    gaps: list[list[float]]  # of its vocals between words, each [start_s, end_s]
    line_ends: list[list[float]]  # of its vocals, from each to the next line [end_s, next_s]
    unheard: dict[str, list[list[float]]]  # of each stem, where it is not heard [start_s, end_s]
    register: dict[str, float]  # of each stem, where its spectrum is centred while it is heard (Hz)
    power: dict[str, list[float]]  # of each stem in each beat, the mean power of it K-weighted
    # in each slice of each beat (SLICES), the beats one after another: of each stem its log-mel
    # [MELS x slices] and its level (dB), and the chroma of the instruments with pitch [12 x slices]
    timbre: dict[str, list[list[float]]]
    level: dict[str, list[float]]
    chroma: list[list[float]]


def levels(mono: np.ndarray, stretch: int = STRETCH) -> np.ndarray:
    """The level of ``mono`` in each whole stretch of ``stretch`` samples, in decibels: of
    LEVEL_S at ANALYSIS_RATE unless told."""
    count = len(mono) // stretch
    return decibels(np.mean(mono[: count * stretch].reshape(count, stretch) ** 2, axis=1))


def decibels(power: np.ndarray) -> np.ndarray:
    """``power`` (against 1) in decibels."""
    return DECIBELS * np.log10(power + POWER_FLOOR)


def power_of(level_db: np.ndarray) -> np.ndarray:
    """The power (against 1) of ``level_db`` in decibels."""
    return LOG_BASE ** (level_db / DECIBELS)


def analyse(mixture: np.ndarray, stems: dict[str, np.ndarray]) -> Analysis:
    """Of a song, as it is heard and as its stems by name (mono, at ANALYSIS_RATE): its beats
    from where it first sounds to where it last does and the downbeats among them, the pauses of
    its vocals between phrases, in which they can come or go unheard, and between words, the ends
    of their lines, where each stem is not heard, how each sounds slice by slice and the chords of
    its instruments; refused when it has too few beats."""
    # one kind of number, whatever it is given: the analysis is compiled for the first kind
    mixture = mixture.astype(np.float32)
    stems = {name: stem.astype(np.float32) for name, stem in stems.items()}
    heard = levels(mixture)
    if len(heard) == 0:  # shorter than a stretch: nothing in it to follow
        raise AdamusError(NO_BEAT)
    silent = heard.max() - SILENCE_DB
    sounding = np.flatnonzero(heard >= silent)
    start_s, end_s = sounding[0] * LEVEL_S, (sounding[-1] + 1) * LEVEL_S
    beats, downbeats = beats_of(mixture, ANALYSIS_RATE)
    beats = beats[(beats >= start_s) & (beats < end_s)]  # none in the silence at either end
    beats = beats[np.diff(beats, prepend=-np.inf) >= LEVEL_S]  # each lasts a while
    if len(beats) < LEAST_BEATS:
        raise AdamusError(NO_BEAT)
    pauses: list[list[float]] = []
    gaps: list[list[float]] = []
    line_ends: list[list[float]] = []
    if VOICE in stems:
        sung = levels(stems[VOICE])
        singing = under_around(sung) <= VOICE_DB
        pauses = times_of(quiet_runs(singing & (sung >= silent), PAUSE_S, LEVEL_S))
        smooth = uniform_filter1d(sung, round(GAP_SMOOTH_S / LEVEL_S))
        voicing = (under_around(smooth) <= GAP_DB) & (sung >= silent)
        gaps = times_of(quiet_runs(voicing, GAP_S, LEVEL_S))
        line_ends = line_ends_of(stems[VOICE], smooth, LEVEL_S)
    unheard = {name: times_of(unheard_runs(levels(stem) - heard.max(), LEVEL_S))
               for name, stem in stems.items()}  # fmt: skip
    timbre, level, chroma = slice_features(stems, ANALYSIS_RATE, beats)
    return Analysis(
        beats=[float(t) for t in beats],
        downbeats=downbeats_among(beats, downbeats),
        pauses=pauses,
        gaps=gaps,
        line_ends=line_ends,
        unheard=unheard,
        register={name: register_of(stem, ANALYSIS_RATE) for name, stem in stems.items()},
        power={name: beat_powers(stem, ANALYSIS_RATE, beats) for name, stem in stems.items()},
        timbre=timbre,
        level=level,
        chroma=chroma,
    )


def under_around(sung: np.ndarray) -> np.ndarray:
    """How far the vocals, ``sung`` as loud in each stretch of LEVEL_S (dB), are under the loudest
    they are in the VOICE_AROUND_S around each."""
    return np.asarray(maximum_filter1d(sung, round(VOICE_AROUND_S / LEVEL_S)) - sung)


def breaths_of(vocals: np.ndarray, rate: int) -> list[list[float]]:
    """Where ``vocals`` (mono at ``rate``) pause for BREATH_S at least, each [start_s, end_s]: the
    pauses between phrases, and the shorter ones they breathe in within one."""
    stretch = round(LEVEL_S * rate)
    under = under_around(levels(vocals, stretch))
    runs = quiet_runs(under <= VOICE_DB, BREATH_S, stretch / rate)
    return [[a * stretch / rate, b * stretch / rate] for a, b in runs]


def stops_of(bed: np.ndarray, rate: int) -> list[list[float]]:
    """Where ``bed``, all that plays at rest (mono at ``rate``), stops (see above), each [start_s,
    end_s]. An average is so quiet only where all it is of is, so a stop reaches as far around its
    quiet averages as they do."""
    stretch = round(LEVEL_S * rate)
    averaged = round(STOP_SMOOTH_S / LEVEL_S)
    level = decibels(uniform_filter1d(power_of(levels(bed, stretch)), averaged))
    before, after = averaged // 2, (averaged - 1) // 2  # how far one reaches (uniform_filter1d)
    lasts_s = stretch / rate
    stopped = max(np.median(level) - STOP_DB, level.max() - UNHEARD_DB)
    quiet = quiet_runs(level > stopped, STOP_S, lasts_s)
    return [[(start - before) * lasts_s, (end + after) * lasts_s] for start, end in quiet]


def slice_features(
    stems: dict[str, np.ndarray], rate: int, beats: np.ndarray
) -> tuple[dict[str, list[list[float]]], dict[str, list[float]], list[list[float]]]:
    """In each slice of each beat from each of ``beats`` (s) to the next: the log-mel and the level
    of each of ``stems`` (mono at ``rate``) and the chroma of those with pitch played together, as
    the analysis keeps them."""
    # one kind of number, whatever it is given: librosa's pitch kernels are compiled for the kind
    # they first meet and, given another, cast what they have not yet written, which may hold
    # anything (a signalling NaN warns)
    stems = {name: stem.astype(np.float32) for name, stem in stems.items()}
    frames = librosa.time_to_frames(slice_times(beats), sr=rate, hop_length=HOP)
    timbre, level = {}, {}
    for name, stem in stems.items():
        mel = librosa.feature.melspectrogram(y=stem, sr=rate, hop_length=HOP, n_mels=MELS)
        power = sync(mel, frames, np.mean)
        timbre[name] = kept(np.maximum(librosa.power_to_db(power, ref=1.0, top_db=None), FLOOR_DB))
        level[name] = kept(np.maximum(decibels(power.sum(axis=0)), LEVEL_FLOOR_DB))
    pitched = [stem for name, stem in stems.items() if name not in (BEAT, VOICE)]
    if not pitched:
        return timbre, level, kept(np.zeros((PITCH_CLASSES, len(frames) - 1)))
    together = sum(pitched, np.zeros_like(pitched[0]))
    chroma = librosa.feature.chroma_cqt(
        y=together, sr=rate, hop_length=HOP, bins_per_octave=CHROMA_BINS,
        tuning=tuning_of(together, rate),
    )  # fmt: skip
    return timbre, level, kept(sync(chroma, frames, np.mean))


def tuning_of(mono: np.ndarray, rate: int) -> float:
    """How far the notes of ``mono`` at ``rate`` lie from A440, in parts of a bin of CHROMA_BINS
    an octave, as librosa estimates it; none where nothing in it has a pitch to tell it by."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Trying to estimate tuning from empty frequency set")
        return float(librosa.estimate_tuning(y=mono, sr=rate, bins_per_octave=CHROMA_BINS))


def slice_times(beats: np.ndarray) -> np.ndarray:
    """Where each slice of each beat from each of ``beats`` (s) to the next begins, and where the
    last ends."""
    within = [np.linspace(a, b, SLICES, endpoint=False) for a, b in itertools.pairwise(beats)]
    return np.concatenate([*within, beats[-1:]])


def downbeats_among(beats: np.ndarray, downbeats: np.ndarray) -> list[int]:
    """The beats ``downbeats`` (s) fall on, each within half a beat of one, in order."""
    half = np.median(np.diff(beats)) / 2  # a song has many beats: LEAST_BEATS at least
    found: list[int] = []
    for time in downbeats:
        beat = int(np.argmin(np.abs(beats - time)))
        if abs(beats[beat] - time) < half and (not found or beat > found[-1]):
            found.append(beat)
    return found


def kept(features: np.ndarray) -> list[Any]:
    """``features`` (a row, or rows of them) as the analysis keeps them, to FEATURE_DECIMALS,
    each as short as it is written (numpy's rounding leaves digits beyond them)."""
    rows = [[round(float(value), FEATURE_DECIMALS) for value in row]
            for row in np.atleast_2d(features)]  # fmt: skip
    return rows if features.ndim > 1 else rows[0]


def register_of(mono: np.ndarray, rate: int) -> float:
    """Where the spectrum of ``mono`` is centred (Hz), the median over the frames no more than
    UNHEARD_DB under its loudest; 0 if it is silent."""
    power = np.abs(librosa.stft(mono, n_fft=REGISTER_FFT, hop_length=REGISTER_FFT // 2)) ** 2
    if not power.any():
        return 0.0
    level = decibels(power.sum(axis=0))
    centre = librosa.feature.spectral_centroid(S=np.sqrt(power), sr=rate)[0]
    return float(np.median(centre[level >= level.max() - UNHEARD_DB]))


def beat_powers(mono: np.ndarray, rate: int, beats: np.ndarray) -> list[float]:
    """The mean power of ``mono`` (at ``rate``) K-weighted (k_weighted) in each beat, from each
    of ``beats`` (s) to the next."""
    total = np.concatenate([[0.0], np.cumsum(k_weighted(mono, rate) ** 2)])
    edges = np.minimum(np.round(np.asarray(beats) * rate).astype(int), len(mono))
    begins, ends = edges[:-1], edges[1:]
    return [float(p) for p in (total[ends] - total[begins]) / np.maximum(ends - begins, 1)]


def k_weighted(mono: np.ndarray, rate: int) -> np.ndarray:
    """``mono`` weighted as ITU-R BS.1770 weighs loudness (k_filters)."""
    shelf, high_pass = k_filters(rate)
    return np.asarray(lfilter(*high_pass, lfilter(*shelf, mono)))


def k_filters(rate: int) -> tuple[tuple[list[float], list[float]], ...]:
    """How ITU-R BS.1770 weighs loudness at ``rate``: a high shelf, then a high pass, each a
    biquad (Bristow-Johnson's) as pyloudnorm builds them for any rate, its numerator and
    denominator."""
    shelf_hz, shelf_q, level = K_SHELF
    pass_hz, pass_q = K_HIGH_PASS
    w, a = 2 * np.pi * shelf_hz / rate, np.sin(2 * np.pi * shelf_hz / rate) / (2 * shelf_q)
    root, cos = 2 * np.sqrt(level) * a, np.cos(w)
    up, down = (level + 1) + (level - 1) * cos, (level + 1) - (level - 1) * cos
    shelf = (
        [level * (up + root), -2 * level * ((level - 1) + (level + 1) * cos), level * (up - root)],
        [down + root, 2 * ((level - 1) - (level + 1) * cos), down - root],
    )
    w = 2 * np.pi * pass_hz / rate
    a, cos = np.sin(w) / (2 * pass_q), np.cos(w)
    high_pass = ([(1 + cos) / 2, -(1 + cos), (1 + cos) / 2], [1 + a, -2 * cos, 1 - a])
    return shelf, high_pass


def present_in(mixture: np.ndarray, stems: dict[str, np.ndarray], rate: int) -> list[str]:
    """The names of ``stems`` (mono, at ``rate``) the song ``mixture`` (mono) has, in their
    order: each heard somewhere in it, however briefly, its loudest stretch no more than
    UNHEARD_DB under the loudest of the song. A stem silent all along, an instrument the song has
    not, is left out. Of the songs of the library and those the sessions keep (2026-12-02), the
    loudest stretch of a stem silent all along was 71 dB under the song at least; of any other,
    23 dB at most, a guitar heard for 2 s among them."""
    stretch = round(LEVEL_S * rate)
    loudest = levels(mixture, stretch).max()
    return [name for name, stem in stems.items()
            if levels(stem, stretch).max() >= loudest - UNHEARD_DB]  # fmt: skip


def quiet_runs(sounding: np.ndarray, least_s: float, stretch_s: float) -> list[tuple[int, int]]:
    """The runs of stretches of ``stretch_s`` not ``sounding`` at least ``least_s`` long, each
    [start, end)."""
    edges = np.flatnonzero(np.diff(np.concatenate([[1], sounding.astype(int), [1]])))
    runs = zip(edges[::2], edges[1::2], strict=True)  # a run begins as sounding ends, and ends
    return [(int(a), int(b)) for a, b in runs if (b - a) * stretch_s >= least_s]


def unheard_runs(level_db: np.ndarray, stretch_s: float) -> list[tuple[int, int]]:
    """The runs of stretches of ``stretch_s`` in which a track is not heard, from its level in
    each in decibels against a loudest of 0, each [start, end): UNHEARD_DB under it for
    UNHEARD_S at least."""
    return quiet_runs(level_db >= -UNHEARD_DB, UNHEARD_S, stretch_s)


def unheard(level_db: np.ndarray, stretch_s: float) -> np.ndarray:
    """unheard_runs, as whether each stretch is in one."""
    found = np.zeros(len(level_db), dtype=bool)
    for start, end in unheard_runs(level_db, stretch_s):
        found[start:end] = True
    return found


def times_of(runs: list[tuple[int, int]]) -> list[list[float]]:
    """Runs of stretches, each [start_s, end_s]."""
    return [[round(start * LEVEL_S, 2), round(end * LEVEL_S, 2)] for start, end in runs]


def heard_shares(beats: list[float], unheard: dict[str, list[list[float]]]) -> dict[str, float]:
    """The share of the song, from its first of ``beats`` to its last, in which each stem is
    heard, as ``unheard`` says where it is not."""
    first, last = beats[0], beats[-1]
    return {
        name: 1 - sum(max(0.0, min(b, last) - max(a, first)) for a, b in stretches) / (last - first)
        for name, stretches in unheard.items()
    }


def rest_of(analysis: Analysis) -> dict[str, float]:
    """How loud each stem plays at rest, the others silent there: the bed (bed_in) all as one at
    most REST_UNDER_DB under the whole song, as loud as in focus where it is under it anyway;
    where it is more than FAR_UNDER_DB under, joined by the drums as quiet as brings it there, at
    most as in focus."""
    bed = bed_in(analysis)
    loud = {name: mean_power(analysis, name) for name in analysis.power}
    whole, rest = sum(loud.values()), sum(loud[name] for name in bed)
    gain = 1.0 if rest <= whole * REST_UNDER else float(np.sqrt(whole * REST_UNDER / rest))
    gains = dict.fromkeys(bed, gain)
    if rest < whole * FAR_UNDER and BEAT not in bed and loud.get(BEAT, 0.0) > 0:
        gains[BEAT] = min(1.0, float(np.sqrt((whole * FAR_UNDER - rest) / loud[BEAT])))
    return gains


def bed_in(analysis: Analysis) -> list[str]:
    """The stems of the bed of the song ``analysis`` tells (stems.bed_of)."""
    return bed_of(heard_shares(analysis.beats, analysis.unheard), analysis.register)


def rest_silences(analysis: Analysis) -> list[list[float]]:
    """Where the rest falls silent, no stem it plays heard, each [start_s, end_s] in order."""
    silent = [[analysis.beats[0], analysis.beats[-1]]]
    for name in rest_of(analysis):
        silent = [[max(a, c), min(b, d)] for a, b in silent for c, d in analysis.unheard[name]
                  if max(a, c) < min(b, d)]  # fmt: skip
    return silent


def rest_heard(analysis: Analysis) -> bool:
    """Whether anything the rest plays is heard between the first beat and the last at all."""
    silent_s = sum(end - start for start, end in rest_silences(analysis))
    return analysis.beats[-1] - analysis.beats[0] - silent_s > HEARD_LEAST_S


def mean_power(analysis: Analysis, name: str) -> float:
    """The mean power of the stem ``name`` K-weighted, over the song from its first beat to its
    last."""
    lengths = np.diff(analysis.beats)
    return float(np.sum(np.array(analysis.power[name]) * lengths) / np.sum(lengths))


def sync(
    features: np.ndarray, frames: np.ndarray, summary: Callable[..., np.ndarray]
) -> np.ndarray:
    """``features`` [dims x frames] as one column for each beat, the ``summary`` (np.median or
    np.mean) of the frames from the one it begins at to the one the next begins at."""
    last = features.shape[1] - 1
    begins = np.minimum(frames[:-1], last)
    ends = np.maximum(frames[1:], begins + 1)  # up to the last frame, however far past it
    return np.stack(
        [summary(features[:, a:b], axis=1) for a, b in zip(begins, ends, strict=True)], axis=1
    )
