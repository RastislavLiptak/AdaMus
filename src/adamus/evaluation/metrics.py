"""Evaluation metrics of a session, computed after it ended.

Every metric is computed from the files of the session folder alone. A metric
that cannot be computed (no clean step, no audio, ...) is null.
"""

import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import soundfile
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import uniform_filter1d
from scipy.signal import get_window
from scipy.stats import mannwhitneyu, pearsonr

from adamus import constants as c
from adamus.errors import AdamusError
from adamus.evaluation.session_reader import NOT_COMPLETE, SessionFolder, load_session_folder
from adamus.session_format import (
    EVENT_MUSIC_END,
    EVENT_MUSIC_START,
    JUMP,
    METER,
    METER_HZ,
    MUSIC_STARTS,
)
from adamus.song_analysis import decibels
from adamus.song_library import song_in
from adamus.stems import gain_of

Result = dict[str, Any]  # a part of metrics.json
AUDIO_BLOCK = 1 << 20  # audio frames read at a time: a session has no upper length, and the
# whole file at once as two channels of floats would need gigabytes
# a stem's gain this near the one a state wants is the one it wants (they are stored as float32)
GAIN_TOLERANCE = 1e-3
# How the music followed the state it was told is measured as Music ControlNet (Wu et al., IEEE/ACM
# TASLP 2024) measures how music follows a time-varying control: Pearson's correlation of the
# control with what is measured of the audio, frame by frame, that measure smoothed over a second
# (its "micro" correlation, of one piece). What AdaMus changes between the states is the timbre of
# the music (its effects at rest, its bed alone), not its loudness (makeup gain), so what is
# measured is the spectral centroid, the correlate of brightness (Schubert & Wolfe, Acta Acustica
# 2006). Each song of the library rendered whole in each state (2026-12-06), it told them apart best
# of the measures of brightness with no cut-off to choose; with the presence cut at rest too
# (2026-12-07): r 0.94 the median, 0.85 the least; the loudness 0.41 and 0.22.
SPECTRUM_FRAMES = 2048  # samples in a frame (43 ms at 48 kHz); half or twice moves r by under 0.02
FRAME_HOP = SPECTRUM_FRAMES // 4
SMOOTH_S = 1.0  # as Music ControlNet; a moving average (Savitzky-Golay of first order), which
# told the states apart better than of the third
SILENCE_DB = -70.0  # a frame this far under full scale is left out, as BS.1770 gates silence
SPECTRUM_BLOCK = 4096  # frames whose spectra are taken at once: a session has no upper length
PERCENTILE_KEY = f"p{c.PERCENTILE}"  # how the high percentile is called in metrics.json


def summary_of(values: list[float]) -> dict[str, float] | None:
    """Median, high percentile and maximum; None for no data."""
    if not values:
        return None
    return {
        "median": float(np.median(values)),
        PERCENTILE_KEY: float(np.percentile(values, c.PERCENTILE)),
        "max": float(np.max(values)),
    }


def sampling_rate(timestamps: np.ndarray) -> float | None:
    """Sampling rate actually received: (samples - 1) / (last timestamp - first timestamp)."""
    if len(timestamps) < 2 or timestamps[-1] <= timestamps[0]:
        return None
    return float((len(timestamps) - 1) / (timestamps[-1] - timestamps[0]))


def longest_gap(timestamps: np.ndarray) -> float | None:
    """The largest difference between neighbouring timestamps."""
    return float(np.diff(timestamps).max()) if len(timestamps) >= 2 else None


def valid_share(session: SessionFolder) -> list[Result]:
    """Valid full steps / full steps, for each block."""
    blocks = []
    for span in session.spans:
        full = [t for t in session.ticks if t["block_index"] == span.index and t["full_window"]]
        valid = sum(tick["valid"] for tick in full)
        ratio = valid / len(full) if full else None
        blocks.append({"index": span.index, "label": span.label,
                       "full": len(full), "valid": valid, "ratio": ratio})  # fmt: skip
    return blocks


def state_separation(session: SessionFolder) -> tuple[float | None, float | None]:
    """How well f separates FOCUS from REST, over valid full steps of the evaluation blocks.

    Returns the AUC, U / (n1 * n2) of the Mann-Whitney test of f (0.5 = chance,
    1 = complete separation), and the mean f in FOCUS minus the mean f in REST.
    """
    f: dict[str, list[float]] = {c.FOCUS: [], c.REST: []}
    for span in session.evaluation_spans:
        f[span.label] += session.block_f(span)
    focus, rest = f[c.FOCUS], f[c.REST]
    if not focus or not rest:
        return None, None
    return auc_of(focus, rest), float(np.mean(focus) - np.mean(rest))


def auc_of(higher: Any, lower: Any) -> float:
    """The chance a value of ``higher`` is above one of ``lower``, ties counting half: U / (n1 *
    n2) of the Mann-Whitney test (0.5 = chance, 1 = complete separation)."""
    test: Any = mannwhitneyu(higher, lower)  # the types scipy gives its results are incomplete
    return float(test.statistic / (len(higher) * len(lower)))


def response_times(session: SessionFolder) -> dict[str, Any]:
    """Seconds from the start of an evaluation block to the first valid step
    with f at least FOCUS_THRESHOLD (FOCUS block: rise) or below it (REST block: fall)."""
    times: dict[str, list[float | None]] = {c.FOCUS: [], c.REST: []}
    for span in session.evaluation_spans:
        reached = None
        for tick in session.controlled_ticks():
            assert tick["f"] is not None, "every controlled step has an f"
            focus_on = tick["f"] >= c.FOCUS_THRESHOLD
            if tick["block_index"] == span.index and focus_on == (span.label == c.FOCUS):
                reached = (tick["n_end"] - span.start) / session.fs
                break
        times[span.label].append(reached)
    medians = {}
    for label in (c.FOCUS, c.REST):
        known = [seconds for seconds in times[label] if seconds is not None]
        medians[label] = float(np.median(known)) if known else None
    return {
        "rise_s": times[c.FOCUS],
        "fall_s": times[c.REST],
        "rise_median_s": medians[c.FOCUS],
        "fall_median_s": medians[c.REST],
    }


def step_regularity(session: SessionFolder) -> dict[str, float] | None:
    """Differences of t_sent between neighbouring sent steps."""
    sent = [tick["t_sent"] for tick in session.ticks if tick["t_sent"] is not None]
    return summary_of(np.diff(sent).tolist())


def dropouts(session: SessionFolder) -> dict[str, Any] | None:
    """How often the output played a block of the music before it was ready; None when the
    music never began, or the session did not end it."""
    ended = session.event(EVENT_MUSIC_END)
    return None if ended is None else {"count": ended.get("dropouts")}


def told_changes(session: SessionFolder) -> list[tuple[float, str]]:
    """Each time the state the music was told changed: seconds from the start of the music, and
    the state, the music starting at MUSIC_STARTS."""
    began = session.music_began
    if began is None:
        return []
    changes: list[tuple[float, str]] = []
    playing = MUSIC_STARTS
    for tick in session.ticks:
        sent, told = tick["t_sent"], tick["told"]
        if sent is not None and told is not None and told != playing:
            changes.append((sent - began, told))
            playing = told
    return changes


def music_response_times(session: SessionFolder) -> list[float]:
    """Seconds from each change of the state the music was told until every stem plays as that
    state wants it (stems.gain_of, at rest as the music said when it started), as the stems'
    meter has it. A change told back before the music followed it is left out, and so is one the
    music still played as it was told, the change before it told back before it was followed;
    all of them where the music did not say what it plays at rest."""
    began, meter = session.event(EVENT_MUSIC_START), session.stem_meter()
    rest = None if began is None else began.get("rest")
    if rest is None or meter is None:  # recorded before the session said what played at rest
        return []
    names, rows = meter
    gains = rows[:, :, METER.index("gain")]  # at the end of each row
    changes = told_changes(session)
    # the rows of each change: from the first that ends after it to that of the next change, or
    # to the end of the meter
    spans = pairwise([*(int(np.ceil(at * METER_HZ)) for at, _ in changes), len(rows)])
    times = []
    for (at, state), (first, last) in zip(changes, spans, strict=True):
        wanted = np.array([gain_of(name, state, rest) for name in names])
        playing = np.all(np.abs(gains - wanted) < GAIN_TOLERANCE, axis=1)
        if first == 0 or first > len(rows) or playing[first - 1]:
            continue
        reached = np.flatnonzero(playing[first:last])
        if reached.size:
            times.append((first + reached[0] + 1) / METER_HZ - at)
    return times


def song_heard(session: SessionFolder) -> float | None:
    """The share of the length of the song that the music played at least once, as adamus.log
    has it: it goes on through the song from each place the log says it was at, and after each
    jump from where it jumped to, until the next jump or its end. The log says each within a
    step of the session (poll_s), so each stretch played is known to within that. None when the
    music never began, or the session did not end it."""
    ended, moves = session.event(EVENT_MUSIC_END), session.music_moves()
    if session.song is None or ended is None or not moves:
        return None
    at, _, place = moves[0]
    begun, stretches = place, []
    for written, kind, where in moves[1:]:
        if kind == JUMP:
            stretches.append((begun, place + written - at))
            begun = where
        at, place = written, where
    stretches.append((begun, place + ended["t"] - at))
    length = song_in(session.song).duration_s
    heard, reached = 0.0, 0.0  # seconds heard, and how far into the song they are counted
    for begin, end in sorted(stretches):
        heard += max(0.0, min(end, length) - max(begin, reached))
        reached = max(reached, min(end, length))
    return heard / length


def state_at(changes: list[tuple[float, str]], times: np.ndarray) -> np.ndarray:
    """Whether the music was told focus at each of ``times``: 1 if it was, 0 if rest."""
    at = np.array([seconds for seconds, _ in changes])
    told = [MUSIC_STARTS, *(state for _, state in changes)]  # before each change, and after all
    focus = np.array([state == c.FOCUS for state in told], dtype=float)
    return focus[np.searchsorted(at, times, side="right")]


def brightness(mono: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """The spectral centroid of ``mono`` (Hz) in each frame of SPECTRUM_FRAMES, every FRAME_HOP
    samples, averaged over the frames heard within SMOOTH_S around it, and when the middle of
    each frame is (seconds); only the frames heard, louder than SILENCE_DB."""
    if len(mono) < SPECTRUM_FRAMES:
        return np.empty(0), np.empty(0)
    frames = sliding_window_view(mono, SPECTRUM_FRAMES)[::FRAME_HOP]
    window = get_window("hann", SPECTRUM_FRAMES)
    bins = np.fft.rfftfreq(SPECTRUM_FRAMES, 1 / rate)
    centroid, level = np.empty(len(frames)), np.empty(len(frames))
    for begin in range(0, len(frames), SPECTRUM_BLOCK):
        block = frames[begin : begin + SPECTRUM_BLOCK].astype(np.float64)
        magnitude = np.abs(np.fft.rfft(block * window, axis=1))
        total = magnitude.sum(axis=1)
        centroid[begin : begin + len(block)] = magnitude @ bins / np.where(total > 0, total, 1)
        level[begin : begin + len(block)] = decibels(np.mean(block**2, axis=1))
    heard = (level > SILENCE_DB).astype(np.float64)
    size = max(1, round(SMOOTH_S * rate / FRAME_HOP))
    summed = uniform_filter1d(centroid * heard, size, mode="nearest")
    weight = uniform_filter1d(heard, size, mode="nearest")  # above 0 around each frame heard
    middles = (np.arange(len(frames)) * FRAME_HOP + SPECTRUM_FRAMES / 2) / rate
    kept = heard == 1
    return summed[kept] / weight[kept], middles[kept]


def music_following(session: SessionFolder, mono: np.ndarray, rate: int) -> Result | None:
    """How the brightness of the music followed the state it was told, frame by frame as it was
    told, so that the time the music took to follow counts against it: their correlation ("r":
    1 when the music is brighter in focus and duller at rest, every frame of the session; 0 when
    it does not follow), and the chance a frame of focus is brighter than one of rest ("auc": 0.5
    when it is not). None when the control never changed, or one state was never heard."""
    changes = told_changes(session)
    if not changes:
        return None
    bright, times = brightness(mono, rate)
    control = state_at(changes, times)
    focus, rest = bright[control == 1], bright[control == 0]
    if not len(focus) or not len(rest):
        return None
    auc = auc_of(focus, rest)
    if np.ptp(bright) == 0:
        return {"r": None, "auc": auc}
    correlation: Any = pearsonr(control, bright)  # as for the test above
    return {"r": float(correlation.statistic), "auc": auc}


def mono_of(pcm: np.ndarray) -> np.ndarray:
    """Whole-number samples [frames x channels] as one channel between -1 and 1."""
    full_scale = np.float32(np.iinfo(pcm.dtype).max + 1)
    mono: np.ndarray = pcm.mean(axis=1, dtype=np.float32) / full_scale
    return mono


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """The audio as one channel, and its rate: read a block at a time, never as two channels
    at once."""
    with soundfile.SoundFile(path) as audio:
        mono = np.empty(audio.frames, dtype=np.float32)
        for start in range(0, audio.frames, AUDIO_BLOCK):
            pcm = audio.read(AUDIO_BLOCK, dtype="int16", always_2d=True)
            mono[start : start + len(pcm)] = mono_of(pcm)
        return mono, audio.samplerate


def audio_metrics(session: SessionFolder) -> dict[str, Any]:
    """The metrics of the music as it was heard: how often it dropped out, and how it followed
    the control; the second null when there is no audio.wav that can be read."""
    try:
        mono, rate = read_audio(session.directory / c.FILE_AUDIO)
    except soundfile.SoundFileError:  # also when the file is not there
        return {"audio_dropouts": dropouts(session), "music_following": None}
    return {
        "audio_dropouts": dropouts(session),
        "music_following": music_following(session, mono, rate),
    }


def completeness(session: SessionFolder, samples: int) -> Result:
    """Lines of ticks = records of filtered = the steps of the samples (Steps.count).

    A step needs the whole context of its filters, so the first one ends there.
    """
    value_bytes = np.dtype(c.FILTERED_DTYPE).itemsize
    record_bytes = value_bytes * len(c.DETECTOR_ELECTRODES) * session.steps.window
    records, rest = divmod((session.directory / c.FILE_FILTERED).stat().st_size, record_bytes)
    expected = session.steps.count(samples)
    passed = rest == 0 and len(session.ticks) == records == expected
    return {
        "ticks": len(session.ticks),
        "filtered_records": records,
        "expected": expected,
        "passed": passed,
    }


def received_timestamps(session: SessionFolder) -> np.ndarray:
    """The timestamp of every sample received; none when no sample was received."""
    raw = session.raw_samples()
    return raw[session.meta["timestamp_row"]] if raw.size else np.empty(0)


def compute_metrics(directory: Path) -> Result:
    session = load_session_folder(directory)
    timestamps = received_timestamps(session)
    try:
        completeness_result = completeness(session, len(timestamps))
    except OSError as problem:  # e.g. no filtered.f32
        raise AdamusError(f"{directory} {NOT_COMPLETE}: {problem}") from problem
    auc, f_difference = state_separation(session)
    response = response_times(session)
    music = summary_of(music_response_times(session))
    response_s = music["median"] if music else None
    rise, fall = response["rise_median_s"], response["fall_median_s"]
    return {
        "session": session.directory.name,
        "sampling_rate_hz": sampling_rate(timestamps),
        "longest_sample_gap_s": longest_gap(timestamps),
        "valid_steps_per_block": valid_share(session),
        "processing_time_s": summary_of(
            [t["t_proc_end"] - t["t_proc_start"] for t in session.ticks]
        ),
        "state_separation_auc": auc,
        "mean_f_difference": f_difference,
        "response_time_s": response,
        "control_latency_s": summary_of(session.control_latencies()),
        "step_interval_s": step_regularity(session),
        "music_response_s": music,
        **audio_metrics(session),
        "song_heard": song_heard(session),
        # From a change of state to an audible change: the detector's response time, then the
        # music's.
        "total_response_s": None if response_s is None else {
            "rise_s": None if rise is None else rise + response_s,
            "fall_s": None if fall is None else fall + response_s,
        },
        "record_completeness": completeness_result,
    }  # fmt: skip


def analyze(directory: Path) -> Path:
    """Compute all metrics of a session and write them to metrics.json: whole, at once, as
    the dashboard of the session may read it meanwhile."""
    path = Path(directory) / c.FILE_METRICS
    metrics = compute_metrics(directory)
    written = path.with_name(f".{path.name}.writing")
    with written.open("w", encoding="utf-8") as handle:
        print(json.dumps(metrics, indent=2), file=handle)
    written.replace(path)
    return path
