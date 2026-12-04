"""What is found in the sound of a song, which the music follows: its beats and where it can
jump between them, the pauses of its vocals, where each of its stems is not heard, how high
each sounds and how loud.

The beats and the downbeats, the first beats of the bars, are found by Beat This! (Foscarin,
Schlüter and Widmer, ISMIR 2024; MIT licence): librosa finds beats but not bars, and a jump
must land on the beat of the bar it leaves. A beat here is the stretch from one beat to the
next; only those from where the song first sounds to where it last does are kept.

A jump from beat a to beat b plays b in place of a + 1 (realtime.jukebox). It is a seam when
what is around them sounds alike: the beats from CONTEXT before to CONTEXT after, side by side,
compared by the harmony of the song (its chroma) and by how each stem sounds (its log-mel
spectrum), each against how far apart its beats usually are (the median distance) and no
further than CAP, then averaged over all of these but a stem that never changes; a seam is at
most SEAM apart, lands on the same beat of its bar and goes at least FAR beats away. It is a cut
when both beats begin a section, or a phrase of PHRASE_BARS bars of one: the downbeat nearest
to where the sound of the song changes most (Foote's novelty of the distances of its beats), and
every PHRASE_BARS bars after it within its section. Whether the vocals go on through a jump is
told with it: they do where they pause on both sides, or where they sound alike there as a seam
does; elsewhere the mixer lets them out before it.

Measured on the 150 songs of MUSDB18 (2026-11-30): of the pairs of beats as close as SEAM, 78 to
93 % lie on the same beat of their bars; cuts at the starts of sections and phrases let the
jukebox play 91 % of a song's beats (median, 80 % for the tenth worst) rather than the 20 to 35 %
its repeated parts give with seams alone, and in an hour hardly anything is heard again before
the rest of the song has been.

The vocals pause between phrases where they are VOICE_DB under how loud they sang in the
VOICE_AROUND_S around for PAUSE_S at least: against how loud they sing there, not in the loudest
part of the song, so that a phrase sung softly, or over the reverb and the other instruments its
stem also holds, ends too. Measured on 25 songs of MoisesDB, their own stems (2026-12-01): their
phrases end 16.7 times a minute of singing (7.3 against the loudest of the song with 30 dB), the
next end 3.0 s on (median; 7.9 s), within 8 s 75 % of the time (50 %); some vocals never pause.
In the vocals the separation gives of those songs it finds the same pauses (F1 0.94, median), the
bed is the same where the stems are, and the jukebox plays as many beats (2026-12-01).
They stop between words where, their level averaged over GAP_SMOOTH_S, they are GAP_DB under the
loudest around for GAP_S at least: where a word is not cut, which they go out in before a jump
that would cut them, as any is better than the cut. On the same songs: 70 gaps a minute of
singing, the next 0.8 s on (median), within 3 s 90 % of the time. Going out at rest, they wait
for a pause instead: a breath within a line, half a second and 11 dB under, was heard as the line
cut off too soon (2026-12-01).

A song so short, or so unlike itself, that no part of it leads back into itself, whatever its
stems, has one more cut, from the last beat of the longest run of beats where it sounds whole to
the first, so that any song plays on (on MUSDB18,
5 excerpts of 20 to 40 s of the 150 songs, 2026-12-01); the vocals go out before it.

A stem is not heard where it is UNHEARD_DB under the loudest of the song for UNHEARD_S at least.
How high it sounds is where its spectrum is centred (its spectral centroid), the median over
where it is no more than UNHEARD_DB under its own loudest. How loud it sounds is the mean power
of its sound weighted as ITU-R BS.1770 weighs loudness (K-weighting), which counts the bass for
less than a power would: the bed, the stems that carry the rest (stems.bed_of), plays at rest no
louder than REST_UNDER_DB under the whole song, the stems added up, so that what joins it in
focus stands out of it; 4 dB is the median of how much louder the whole song is than its steady
stems in 25 songs of MoisesDB (1.5 to 7.9 dB, 2026-12-01), and twice and more a step the ear
notices.

The music plays only beats where the bed sounds as it usually does, so that the rest of the
music is always there and the same: the largest part of them that leads back into itself. Where
most of the bed falls silent, as the bass and the guitar of Cruising do for six seconds from
2:12.7, the rest would not be the same, and focus, the bed being its ground too, would sound as
thin as rest (heard so, 2026-12-01): a beat whose bed, over the bar around it, is THIN_DB under
its median is such. Beat by beat, a stem resting for a beat cut the part the jukebox plays to
28 % of a song; over a bar it plays 85 % of a song's beats in those 25 songs (median, 54 % at
least), and still leaves out the six seconds of Cruising.
"""

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks, lfilter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from adamus.errors import AdamusError
from adamus.stems import VOICE, bed_of, ranked

if TYPE_CHECKING:
    from beat_this.inference import Audio2Beats

ANALYSIS_RATE = 22050  # Hz: the song is analysed at this rate
NO_BEAT = "the song has no beat that could be followed"
UNPLAYABLE = "no part of the song that its rest carries leads back into itself: it would end"
# How long a stretch the silence and the pauses are told by: a whole number of samples near
# 10 ms, and times counted in it as long as it really is, not drifting late along a song.
STRETCH = ANALYSIS_RATE // 100
LEVEL_S = STRETCH / ANALYSIS_RATE
SILENCE_DB = 60.0  # a stretch this far under the loudest of the song is silence
VOICE_DB = 15.0  # vocals this far under how loud they sang around pause, the reverb dying away
VOICE_AROUND_S = 3.0  # the stretches around one, it in their middle: a phrase or so
PAUSE_S = 0.3  # vocals silent this long pause between phrases; shorter they breathe in one
GAP_DB, GAP_S = 6.0, 0.2  # vocals this far under the loudest around this long rest between words
GAP_SMOOTH_S = 0.05  # how long the level of the vocals is averaged over for their gaps
UNHEARD_DB = 40.0
UNHEARD_S = 1.0
FLOOR = 1e-12  # the power of a silent stretch, which has no level in decibels
DECIBELS = 10  # times the logarithm of a power
CHECKPOINT = "final0"  # Beat This!'s own model, trained on all its data but GTZAN
MODEL_HINT = (
    "the model that finds the beats of a song could not be downloaded; the first song is added "
    "with the Mac connected to the internet"
)
HOP = 512  # samples between two frames of the features
MELS = 32  # bands of a stem's spectrum: its sound, not its notes, which the chroma tells
FLOOR_DB = -80.0  # a stem quieter than this is as silent as it gets
CAP = 3.0  # two beats this far apart (against the median) are as unlike as any
CONTEXT = 4  # beats on either side of a jump that must sound alike
LEAST_BEATS = 2 * CONTEXT + 2  # for one beat with all that lies around it, and one to follow
# what lies around two beats this alike sounds alike: on MUSDB18 such pairs lie on the same beat
# of their bars 78 to 93 % of the time, those 0.4 apart no more than by chance
SEAM = 0.25
FAR = 16  # beats: four bars, so that a jump is never a stutter
NOVELTY = 16  # beats on either side of a section start that are compared
PEAK_GAP = 8  # beats between two section starts at least
PEAK_RISE = 0.05  # how much a section start stands out of the novelty around it
SNAP = 2  # beats from where the sound changes to the downbeat it is put on, at most
PHRASE_BARS = 8
REGISTER_FFT = 4096  # samples of a spectrum whose centre is found: low notes apart, 0.19 s
# Hz, Q, and the gain of 4 dB as Bristow-Johnson's shelf takes it (the root of its amplitude):
# the head's own lift of what is high
K_SHELF = (1500.0, 1 / np.sqrt(2), 10 ** (4.0 / 40))
K_HIGH_PASS = (38.0, 0.5)  # Hz, Q: what is too low to be heard as loud
REST_UNDER_DB = 4.0
REST_UNDER = 10 ** (-REST_UNDER_DB / DECIBELS)  # as a share of the power of the whole song
THIN_DB = 6.0
THIN = 10 ** (-THIN_DB / DECIBELS)  # as a share of the power of its bed where it is heard
THIN_BEATS = 4  # a bar: a beat or two of a stem resting is no part without it


@dataclass(frozen=True)
class Analysis:
    beats: list[float]  # s, from where the song first sounds to where it last does
    jumps: list[list[int]]  # [a, b, vocals go on]: beat b may follow beat a
    pauses: list[list[float]]  # of its vocals between phrases, each [start_s, end_s]
    gaps: list[list[float]]  # of its vocals between words, each [start_s, end_s]
    unheard: dict[str, list[list[float]]]  # of each stem, where it is not heard [start_s, end_s]
    register: dict[str, float]  # of each stem, where its spectrum is centred while it is heard (Hz)
    power: dict[str, list[float]]  # of each stem in each beat, the mean power of it K-weighted


def levels(mono: np.ndarray, stretch: int = STRETCH) -> np.ndarray:
    """The level of ``mono`` in each whole stretch of ``stretch`` samples, in decibels: of
    LEVEL_S at ANALYSIS_RATE unless told."""
    count = len(mono) // stretch
    return decibels(np.mean(mono[: count * stretch].reshape(count, stretch) ** 2, axis=1))


def decibels(power: np.ndarray) -> np.ndarray:
    """``power`` (against 1) in decibels."""
    return DECIBELS * np.log10(power + FLOOR)


def analyse(mixture: np.ndarray, stems: dict[str, np.ndarray]) -> Analysis:
    """Of a song, as it is heard and as its stems by name (mono, at ANALYSIS_RATE): its beats
    from where it first sounds to where it last does, where it can jump between them, the pauses
    of its vocals between phrases, in which they can come or go unheard, and where each stem is
    not heard; refused when it has too few beats."""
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
    if VOICE in stems:
        sung = levels(stems[VOICE])
        span = round(VOICE_AROUND_S / LEVEL_S)  # centred on each stretch
        singing = (sung >= maximum_filter1d(sung, span) - VOICE_DB) & (sung >= silent)
        pauses = times_of(quiet_runs(singing, PAUSE_S, LEVEL_S))
        smooth = uniform_filter1d(sung, round(GAP_SMOOTH_S / LEVEL_S))
        voicing = (smooth >= maximum_filter1d(smooth, span) - GAP_DB) & (sung >= silent)
        gaps = times_of(quiet_runs(voicing, GAP_S, LEVEL_S))
    analysis = Analysis(
        beats=[float(t) for t in beats],
        jumps=jumps_of(stems, mixture, ANALYSIS_RATE, beats, downbeats, pauses),
        pauses=pauses,
        gaps=gaps,
        unheard={
            name: times_of(unheard_runs(levels(stem) - heard.max(), LEVEL_S))
            for name, stem in stems.items()
        },  # fmt: skip
        register={name: register_of(stem, ANALYSIS_RATE) for name, stem in stems.items()},
        power={name: beat_powers(stem, ANALYSIS_RATE, beats) for name, stem in stems.items()},
    )
    if part_carried(analysis, list(stems)) is None:  # the last resort: it plays on from a start
        analysis.jumps.extend(back_to_start(rest_heard(analysis, list(stems))))
    return analysis


def back_to_start(whole: np.ndarray) -> list[list[int]]:
    """The jump of the last resort: from the last beat of the longest run of beats where the
    song sounds ``whole`` to the first, the vocals out; none for a run of one beat, which would
    play on in itself."""
    runs = quiet_runs(~whole, 0.0, 1.0)
    first, end = max(runs, key=lambda run: run[1] - run[0], default=(0, 0))
    return [[end - 1, first, 0]] if end - first > 1 else []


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


def heard_shares(analysis: Analysis) -> dict[str, float]:
    """The share of the song, from its first beat to its last, in which each stem is heard."""
    first, last = analysis.beats[0], analysis.beats[-1]
    return {
        name: 1 - sum(max(0.0, min(b, last) - max(a, first)) for a, b in stretches) / (last - first)
        for name, stretches in analysis.unheard.items()
    }


@dataclass(frozen=True)
class Rest:
    gains: dict[str, float]  # how loud each stem of the bed plays at rest; the others are silent
    part: np.ndarray  # the beats the music plays, in order


def rest_of(analysis: Analysis) -> Rest:
    """The rest of the song: its bed, the stems that carry it (stems.bed_of), and as many more
    as it takes, in the order they carry it (stems.ranked), for a part of the song to lead back
    into itself (part_carried), played all as one at most REST_UNDER_DB under the whole song, as
    loud as in focus where they are under it anyway; refused when not even all its stems carry
    a part."""
    heard, register = heard_shares(analysis), analysis.register
    first = bed_of(heard, register)
    more = [name for name in ranked(heard, register) if name not in first]
    for count in range(len(more) + 1):
        carrying = [*first, *more[:count]]
        part = part_carried(analysis, carrying)
        if part is not None:
            whole = sum(mean_power(analysis, name) for name in analysis.power)
            rest = sum(mean_power(analysis, name) for name in carrying)
            gain = 1.0 if rest <= whole * REST_UNDER else float(np.sqrt(whole * REST_UNDER / rest))
            return Rest(gains=dict.fromkeys(carrying, gain), part=part)
    raise AdamusError(UNPLAYABLE)


def mean_power(analysis: Analysis, name: str) -> float:
    """The mean power of the stem ``name`` K-weighted, over the song from its first beat to its
    last."""
    lengths = np.diff(analysis.beats)
    return float(np.sum(np.array(analysis.power[name]) * lengths) / np.sum(lengths))


def rest_heard(analysis: Analysis, carrying: list[str]) -> np.ndarray:
    """Whether ``carrying`` sounds in each beat as it usually does: its power there, its stems
    added up and averaged over the THIN_BEATS around, no more than THIN_DB under its median over
    the beats where it sounds at all."""
    together = np.sum([analysis.power[name] for name in carrying], axis=0)
    power = uniform_filter1d(together, THIN_BEATS, mode="nearest")
    if not np.any(power > 0):
        return np.zeros(len(power), dtype=bool)
    return power >= np.median(power[power > 0]) * THIN


def part_carried(analysis: Analysis, carrying: list[str]) -> np.ndarray | None:
    """The largest part of the beats a stem of ``carrying`` is heard in (rest_heard) in which
    every beat leads to every other, going on or jumping; none of fewer than two beats."""
    playable = rest_heard(analysis, carrying)
    count = len(playable)
    after = [(a, a + 1) for a in range(count - 1) if playable[a] and playable[a + 1]]
    after += [(a, b) for a, b, _ in analysis.jumps if playable[a] and playable[b]]
    found = csr_matrix(
        (np.ones(len(after)), ([a for a, _ in after], [b for _, b in after])), shape=(count, count)
    )
    _, part = connected_components(found, directed=True, connection="strong")
    sizes = np.bincount(part[playable])
    if sizes.max(initial=0) < 2:
        return None
    return np.flatnonzero(part == np.argmax(sizes))


@cache
def tracker() -> "Audio2Beats":
    """Beat This!, loaded once: its weights are downloaded the first time, then kept. Imported
    here, as it brings torch, which nothing but finding the beats needs."""
    from beat_this.inference import Audio2Beats

    try:
        return Audio2Beats(checkpoint_path=CHECKPOINT, device="cpu")
    except OSError as problem:  # urllib's errors are these: no connection, a server that refuses
        raise AdamusError(f"{MODEL_HINT}: {problem}") from problem


def beats_of(mixture: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """The beats and the downbeats of a song (mono at ``rate``), in seconds."""
    beats, downbeats = tracker()(mixture, rate)
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def jumps_of(
    stems: dict[str, np.ndarray],
    mixture: np.ndarray,
    rate: int,
    beats: np.ndarray,
    downbeats: np.ndarray,
    pauses: list[list[float]],
) -> list[list[int]]:
    """Every jump of a song (jumps_from), from its stems and its mixture (mono at ``rate``), its
    beats and downbeats (s) and the pauses of its vocals (s)."""
    frames = librosa.time_to_frames(beats, sr=rate, hop_length=HOP)
    chroma = librosa.feature.chroma_cqt(y=mixture, sr=rate, hop_length=HOP)
    harmony = distance(sync(chroma, frames))
    sounds = {name: distance(sync(log_mel(stem, rate), frames)) for name, stem in stems.items()}
    changing = [apart for apart in [harmony, *sounds.values()] if apart is not None]
    count = len(beats) - 1
    apart = np.mean(changing, axis=0) if changing else np.zeros((count, count))
    place = bar_place(beats[:count], downbeats)
    sung = sounds.get(VOICE)
    return jumps_from(
        around(apart),
        None if sung is None else around(sung),  # none: they never change, nor sing
        place,
        section_starts(apart, place),
        paused(beats[:count], pauses),
    )


def jumps_from(
    alike: np.ndarray,
    voice: np.ndarray | None,
    place: np.ndarray,
    starts: np.ndarray,
    silent: np.ndarray,
) -> list[list[int]]:
    """Every jump as [a, b, whether the vocals go on through it (1) or not (0)], from how alike
    what lies around each two beats is (around), and so the vocals (None: they never sing),
    which beat of its bar each is, which begin a section or a phrase, and in which the vocals
    pause."""
    index = np.arange(len(alike))
    far = np.abs(index[:, None] - index[None, :]) >= FAR
    in_bars = (place[:, None] >= 0) & (place[:, None] == place[None, :])
    seams = far & (alike <= SEAM) & in_bars
    cuts = far & starts[:, None] & starts[None, :]
    found = []
    for x, y in zip(*np.nonzero(seams | cuts), strict=True):
        if x == 0:  # no beat before it to jump from
            continue
        kept = voice is None or (silent[x] and silent[y]) or voice[x, y] <= SEAM
        found.append([int(x) - 1, int(y), int(kept)])
    return found


def paused(beats: np.ndarray, pauses: list[list[float]]) -> np.ndarray:
    """Whether the vocals pause at each beat: within a pause, not where one ends or begins,
    where they sing up to the beat or from it."""
    return np.array([any(a < t < b for a, b in pauses) for t in beats], dtype=bool)


def sync(features: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """``features`` [dims x frames] as one column for each beat, from the frame it begins at to
    the one the next begins at: their median."""
    last = features.shape[1] - 1
    begins = np.minimum(frames[:-1], last)
    ends = np.maximum(frames[1:], begins + 1)  # up to the last frame, however far past it
    return np.stack(
        [np.median(features[:, a:b], axis=1) for a, b in zip(begins, ends, strict=True)], axis=1
    )


def log_mel(mono: np.ndarray, rate: int) -> np.ndarray:
    mel = librosa.feature.melspectrogram(y=mono, sr=rate, hop_length=HOP, n_mels=MELS)
    return np.maximum(librosa.power_to_db(mel, ref=1.0, top_db=None), FLOOR_DB)


def distance(features: np.ndarray) -> np.ndarray | None:
    """How far apart each two beats are [beats x beats], against the median distance of two
    beats that differ at all, at most CAP; None for what never changes (a stem silent
    throughout), which tells nothing of where the song is."""
    columns = features.T
    squares = (columns**2).sum(axis=1)
    apart = np.sqrt(np.maximum(squares[:, None] + squares[None, :] - 2 * columns @ columns.T, 0))
    pairs = apart[np.triu_indices(len(apart), 1)]
    changed = pairs[pairs > 0]  # beats alike to the last (a stem silent in both) tell nothing
    return np.minimum(apart / np.median(changed), CAP) if len(changed) else None


def around(apart: np.ndarray) -> np.ndarray:
    """How far apart what lies around each two beats is: the mean distance of the beats from
    CONTEXT before them to CONTEXT after, side by side; infinite where that runs off the song."""
    count = len(apart)
    padded = np.full((count + 2 * CONTEXT,) * 2, np.inf)
    padded[CONTEXT:-CONTEXT, CONTEXT:-CONTEXT] = apart
    total = np.zeros_like(apart)
    for shift in range(-CONTEXT, CONTEXT):
        total += padded[
            CONTEXT + shift : CONTEXT + shift + count, CONTEXT + shift : CONTEXT + shift + count
        ]
    return total / (2 * CONTEXT)


def bar_place(beats: np.ndarray, downbeats: np.ndarray) -> np.ndarray:
    """Which beat of its bar each beat is (0 on a downbeat); -1 before the first downbeat. A
    downbeat is the beat it falls on, within half a beat: none past the beats."""
    half = np.median(np.diff(beats)) / 2  # a song has many beats: LEAST_BEATS at least
    down = np.abs(beats[:, None] - downbeats[None, :]).min(axis=1, initial=np.inf) < half
    place = np.full(len(beats), -1)
    last = None
    for index, first in enumerate(down):
        last = index if first else last
        if last is not None:
            place[index] = index - last
    return place


def section_starts(apart: np.ndarray, place: np.ndarray) -> np.ndarray:
    """Whether each beat begins a section of the song or a phrase of PHRASE_BARS bars of one."""
    count = len(apart)
    novelty = np.zeros(count)
    for b in range(NOVELTY, count - NOVELTY):
        before, after = slice(b - NOVELTY, b), slice(b, b + NOVELTY)
        within = (apart[before, before].mean() + apart[after, after].mean()) / 2
        novelty[b] = apart[before, after].mean() - within
    peaks, _ = find_peaks(novelty, distance=PEAK_GAP, prominence=PEAK_RISE)
    downs = np.flatnonzero(place == 0)
    found = np.zeros(count, dtype=bool)
    if len(downs) == 0:
        return found
    nearest = [int(downs[np.argmin(np.abs(downs - peak))]) for peak in peaks]
    sections = sorted(
        {down for down, peak in zip(nearest, peaks, strict=True) if abs(down - peak) <= SNAP}
    )
    for begins, ends in zip(sections, [*sections[1:], count][: len(sections)], strict=True):
        within = downs[(downs >= begins) & (downs < ends)]
        found[within[::PHRASE_BARS]] = True
    return found
