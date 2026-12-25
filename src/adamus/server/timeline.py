"""The tracks of the timeline of one session, read from its folder.

Time 0 is the first sample of EEG, and the time of the timeline is that of the samples: what
has a time of day (the music, the lines of the logs) lies at the samples that came then.

Every electrode the source recorded is a track: its raw signal, less its median so that it
lies around zero as the filtered one does, and for an electrode of the detector the filtered
signal the detector worked on. filtered.f32 holds the window of every step; the steps
overlap, so each adds what it ends with that the step before did not cover: the hop, or its
whole window when it is the first or follows a gap. The music is an envelope with one bucket
per sample of EEG; it begins when its first frame went to the output, once the stream had. Each
stem of it is its envelope in clips where it played and was heard, cut where its song jumped,
each named by where in the song it came from (as an editor names a clip by where in its source
it lies), in a group of their own under the music, which folds apart from it, and under them
how far the music was through each of its effects at rest (realtime.rest_effects), in a group of
their own.
Then come the blocks the person was asked to keep, the chance of focus after every step (and
which steps had a signal too disturbed to use), and which state the music was told to follow.
The lines of adamus.log come with the moment each was written, so that playing the session
shows them as they came (among them what the music did, and where in its song); a line without
a time goes on with the one before it, as a traceback does. So do the events of the session,
each at the sample it came with. The app is told what to draw only: titles, groups,
captions, the colours of the palette and what they stand for.
"""

import itertools
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile

from adamus import constants as c
from adamus.evaluation.metrics import read_audio
from adamus.evaluation.session_reader import SessionFolder, load_session_folder
from adamus.server.api_models import (
    AudioTrack,
    Band,
    Clip,
    ClipTrack,
    Colour,
    Console,
    ConsoleLine,
    CurveStep,
    CurveTrack,
    LegendEntry,
    Severity,
    SignalTrack,
    Timeline,
    Track,
    TrackGroup,
)
from adamus.session_format import (
    ENVELOPE_SMEARING,
    EVENT_ERROR,
    LEVELER,
    LOW_CUT,
    METER,
    METER_HZ,
    MUSIC_STARTS,
    OCCLUSION,
    PRESENCE,
    read_log_line,
    song_place,
)
from adamus.song_analysis import decibels, quiet_runs, unheard
from adamus.stems import shown, title_of

SCALE_PERCENTILE = 99.5  # of the filtered signal that fits into its track; spikes may leave it
NICE_STEPS = (1.0, 2.0, 5.0)  # a scale is one of these times a power of ten
DECIMAL = 10.0
# track ids; those of the effects at rest are their names
MUSIC, DETECTION, CONTROL = "music", "detection", "control"
SIGNAL_PREFIX = "signal-"  # then the name of the electrode
STEM_PREFIX = "stem-"  # then the name of the stem
# A row of a stems' meter that began further than this from where the row before led in its song
# began where the song jumped: half a row, as a row ends where the next begins to a frame.
SEAM_S = 0.5 / METER_HZ
TITLES = {MUSIC: "Music", DETECTION: "Detection", CONTROL: "Music Control",
          LEVELER: "Leveler", ENVELOPE_SMEARING: "Envelope Smearing",
          PRESENCE: "Presence Cut", OCCLUSION: "Occlusion", LOW_CUT: "Low Cut"}  # fmt: skip
# the groups of the tracks, from the top: what was heard, the stems it was heard in, the effects
# it went through at rest, the focus that steered it, the EEG the focus was found in
MUSIC_GROUP, STEMS_GROUP, EFFECTS_GROUP = "Music", "Stems", "Effects"
FOCUS_GROUP, EEG_GROUP = "Focus", "EEG"
# Their colours, which the results of each kind take on the dashboard too.
GROUP_COLOURS: dict[str, Colour] = {
    EEG_GROUP: "teal", FOCUS_GROUP: "purple", MUSIC_GROUP: "pink", STEMS_GROUP: "pink",
    EFFECTS_GROUP: "pink",
}  # fmt: skip
CAPTIONS = {DETECTION: "chance of focus under the protocol", CONTROL: "the state it followed",
            LEVELER: "0 none, 1 fully leveled",
            ENVELOPE_SMEARING: "0 none, 1 fully smeared",
            PRESENCE: "0 none, 1 fully cut",
            OCCLUSION: "0 unoccluded, 1 fully occluded",
            LOW_CUT: "0 none, 1 fully cut"}  # fmt: skip
SIGNAL_UNIT = "µV"
# the colours the states are drawn in
FOCUSED: Colour = "orange"
RESTING: Colour = "indigo"
REJECTED: Colour = "gray"
STATE_COLOURS: dict[str, Colour] = {c.FOCUS: FOCUSED, c.REST: RESTING}  # of the blocks
LEGEND: dict[Colour, str] = {FOCUSED: "Focus", RESTING: "Rest", REJECTED: "Rejected"}
LOG, EVENTS = "Log", "Events"  # the titles of the consoles
SAMPLE_TYPE = np.float32  # of the samples sent to the app
Placing = Callable[[float], float]  # a moment of the time of day to its time on the timeline
SEVERITIES: dict[str, Severity] = {
    "DEBUG": "debug", "INFO": "info", "WARNING": "warning", "ERROR": "error", "CRITICAL": "error",
}  # fmt: skip  # the levels adamus.log writes


@dataclass(frozen=True)
class SessionTracks:
    """Everything the timeline of one session shows; the samples, ready to be sent."""

    timeline: Timeline
    samples: dict[str, np.ndarray]  # by track id


def nice_scale(values: np.ndarray) -> float:
    """The smallest of 1, 2 and 5 times a power of ten that holds most of ``values``."""
    finite = np.abs(values[np.isfinite(values)])
    if not finite.any():
        return NICE_STEPS[0]
    high = float(np.percentile(finite, SCALE_PERCENTILE))
    power = DECIMAL ** math.floor(math.log10(high)) if high > 0 else 1.0
    return next(step * power for step in (*NICE_STEPS, DECIMAL) if step * power >= high)


def filtered_signal(session: SessionFolder, samples: int) -> np.ndarray:
    """The filtered signal of every electrode of the detector [electrodes x samples]; NaN
    where no step covered a sample."""
    steps = session.steps
    signal = np.full((len(c.DETECTOR_ELECTRODES), samples), np.nan)
    path = session.directory / c.FILE_FILTERED
    if not path.is_file():  # the session ended before it was opened
        return signal
    size = len(c.DETECTOR_ELECTRODES) * steps.window
    values = np.fromfile(path, dtype=c.FILTERED_DTYPE)
    whole = len(values) // size  # a record cut short when the session was killed is left out
    records = values[: whole * size].reshape(whole, len(c.DETECTOR_ELECTRODES), steps.window)
    previous_end: int | None = None
    # Record k is the window of the step of line k of ticks.jsonl: both are written together.
    for tick, record in zip(session.ticks, records, strict=False):
        end = int(tick["n_end"])
        if end > samples:
            break
        new = steps.window if previous_end is None else min(steps.window, end - previous_end)
        signal[:, end - new : end] = record[:, -new:]
        previous_end = end
    return signal


def signal_tracks(
    session: SessionFolder, raw: np.ndarray
) -> tuple[list[Track], dict[str, np.ndarray]]:
    """One track per electrode the source recorded, whatever the program computes with: its
    raw signal, and over it the filtered one where the session filtered it."""
    samples = raw.shape[1] if raw.size else 0
    filtered = filtered_signal(session, samples)
    tracks: list[Track] = []
    data: dict[str, np.ndarray] = {}
    for name, row_index in session.meta["electrode_rows"].items():
        row = raw[row_index] if samples else np.empty(0)
        centered = row - np.nanmedian(row) if samples else row
        layers = [centered]
        if name in c.DETECTOR_ELECTRODES:
            own = filtered[c.DETECTOR_ELECTRODES.index(name)]
            layers += [own] if np.isfinite(own).any() else []
        scale = nice_scale(layers[-1])
        tracks.append(
            SignalTrack(
                id=SIGNAL_PREFIX + name, title=name, caption=f"±{scale:g} {SIGNAL_UNIT}",
                scale=scale, rate_hz=session.fs, samples=samples, layers=len(layers),
            )
        )  # fmt: skip
        data[SIGNAL_PREFIX + name] = np.concatenate(layers).astype(SAMPLE_TYPE)
    return tracks, data


def envelope(mono: np.ndarray, rate: int, buckets_per_s: int) -> np.ndarray:
    """The lowest sample of every bucket, then the highest of every bucket."""
    count = math.ceil(len(mono) * buckets_per_s / rate)
    if count == 0:
        return np.empty(0, dtype=SAMPLE_TYPE)
    edges = np.minimum(np.round(np.arange(count) * rate / buckets_per_s).astype(int), len(mono) - 1)
    low, high = np.minimum.reduceat(mono, edges), np.maximum.reduceat(mono, edges)
    peaks: np.ndarray = np.concatenate([low, high]).astype(SAMPLE_TYPE)
    return peaks


def on_the_samples(stamps: np.ndarray, fs: float) -> Placing:
    """Where a moment of the time of day lies on the timeline, whose time is that of the samples
    (sample k at k / fs): between two samples, at the samples that came then; before the first
    and after the last, at the pace of the clock. So samples a headset lost do not shift the
    music and the logs against the signals."""
    on_the_axis = np.arange(len(stamps)) / fs

    def place(moment: float) -> float:
        if moment <= stamps[0]:
            return moment - float(stamps[0])
        if moment >= stamps[-1]:
            return float(on_the_axis[-1]) + moment - float(stamps[-1])
        return float(np.interp(moment, stamps, on_the_axis))

    return place


def placing(stamps: np.ndarray | None, fs: float, began: float | None) -> Placing | None:
    """How moments are put on the timeline: by the samples that came then; without samples
    from the start of the music; None when there is neither."""
    if stamps is not None:
        return on_the_samples(stamps, fs)
    return None if began is None else (lambda moment: moment - began)


def music_track(
    session: SessionFolder, place: Placing | None
) -> tuple[AudioTrack, np.ndarray] | None:
    """The music and its envelope, placed where it began; None without audio or without a
    start of it."""
    try:
        mono, rate = read_audio(session.music.recording)
    except soundfile.SoundFileError:  # also when the file is not there
        return None
    began = session.music_began
    if began is None or place is None or len(mono) == 0:
        return None
    peaks = envelope(mono, rate, session.fs)
    start = place(began)
    track = AudioTrack(
        id=MUSIC, title=TITLES[MUSIC], caption=None, start_s=start, duration_s=len(mono) / rate,
        rate_hz=session.fs, buckets=len(peaks) // 2,
    )  # fmt: skip
    return track, peaks


def protocol_bands(session: SessionFolder, end_s: float) -> list[Band]:
    """The blocks of the protocol; one that lasts until the stop ends with the timeline."""
    return [
        Band(
            start_s=span.start / session.fs,
            end_s=end_s if span.end is None else span.end / session.fs,
            title=span.label.capitalize(), colour=STATE_COLOURS.get(span.label),
        )
        for span in session.spans
        if span.start / session.fs < end_s
    ]  # fmt: skip


def step_times(session: SessionFolder) -> list[tuple[float, float]]:
    """The hop every step ends with: (start, end) in seconds."""
    hop_s = session.steps.hop / session.fs
    ends = [tick["n_end"] / session.fs for tick in session.ticks]
    return [(end - hop_s, end) for end in ends]


def detection_track(session: SessionFolder, end_s: float) -> CurveTrack:
    """The chance of focus after every step under the blocks asked for, the area from it to the
    threshold tinted by what the step found: focus over the threshold, rest under it. A step
    whose signal was too disturbed to use is tinted as rejected (f was kept from the step
    before)."""
    steps = [
        CurveStep(
            start_s=start, end_s=end, value=tick["f"], colour=None if tick["valid"] else REJECTED
        )
        for (start, end), tick in zip(step_times(session), session.ticks, strict=True)
    ]
    return CurveTrack(
        id=DETECTION, title=TITLES[DETECTION], caption=CAPTIONS[DETECTION], steps=steps,
        reference=c.FOCUS_THRESHOLD, above=FOCUSED, below=RESTING,
        bands=protocol_bands(session, end_s), stepped=False,
    )  # fmt: skip


def told_spans(
    session: SessionFolder, start_s: float, end_s: float
) -> list[tuple[float, float, str]]:
    """The state the music was told to follow, span by span, from MUSIC_STARTS: a step tells it
    at its end, and what it told holds until the next, so a step that told nothing leaves the
    music as it was."""
    ends = [tick["n_end"] / session.fs for tick in session.ticks]
    state = MUSIC_STARTS
    spans = [(start_s, ends[0] if ends else end_s, state)]
    for index, tick in enumerate(session.ticks):
        state = tick["told"] or state
        spans.append((ends[index], ends[index + 1] if index + 1 < len(ends) else end_s, state))
    return spans


def control_steps(session: SessionFolder, start_s: float, end_s: float) -> list[CurveStep]:
    """The state the music was told to follow: focus up, rest down."""
    return [
        CurveStep(
            start_s=start, end_s=end, value=float(state == c.FOCUS), colour=STATE_COLOURS[state]
        )
        for start, end, state in told_spans(session, start_s, end_s)
    ]


def sound_tracks(
    session: SessionFolder, audio: AudioTrack | None, start_s: float, end_s: float
) -> list[Track]:
    """The music, with how far it was steered faded behind it in one lane; without a sound,
    how far it was steered alone."""
    steps = control_steps(session, start_s, end_s)
    if audio is None:
        return [CurveTrack(
            id=CONTROL, title=TITLES[CONTROL], caption=CAPTIONS[CONTROL], steps=steps,
            reference=None, above=None, below=None, bands=[], stepped=True,
        )]  # fmt: skip
    return [audio.model_copy(update={"caption": f"faded: {CAPTIONS[CONTROL]}", "level": steps})]


def stem_tracks(
    session: SessionFolder, start_s: float
) -> tuple[list[Track], dict[str, np.ndarray]]:
    """Each stem of the music, beginning with the music at ``start_s``: its envelope in clips
    where it played and was heard (song_analysis.unheard, against the loudest any stem played),
    cut and named by where in its song they came from where that was recorded; none without its
    stems' meter, or the song it played."""
    meter = session.stem_meter()
    if meter is None:
        return [], {}
    names, rows = meter
    positions = session.song_positions()
    low, high, gain = (rows[:, :, METER.index(column)] for column in ("low", "high", "gain"))
    peaks = np.maximum(np.abs(low), np.abs(high))  # of each stem, row by row
    loudest = float(peaks.max(initial=0.0)) or 1.0  # all silent: none heard
    tracks: list[Track] = []
    data: dict[str, np.ndarray] = {}
    for name in shown(names):
        index = names.index(name)
        level_db = decibels((peaks[:, index] / loudest) ** 2)
        played = (gain[:, index] > 0) & ~unheard(level_db, 1 / METER_HZ)
        track_id = STEM_PREFIX + name
        tracks.append(ClipTrack(
            id=track_id, title=title_of(name), caption=None, start_s=start_s,
            duration_s=len(rows) / METER_HZ, rate_hz=METER_HZ, buckets=len(rows),
            clips=clips_of(played, start_s, positions),
        ))  # fmt: skip
        data[track_id] = np.concatenate([low[:, index], high[:, index]]).astype(SAMPLE_TYPE)
    return tracks, data


def effect_tracks(session: SessionFolder, start_s: float) -> list[Track]:
    """How far the music was through each of its effects at rest, in their order, beginning
    with it at ``start_s``, held from one change to the next, the area under it tinted; none
    without their measure."""
    measured = session.rest_effects()
    if measured is None or len(measured[1]) == 0:
        return []
    effects, through = measured
    edges = [0, *(np.flatnonzero(np.diff(through)) + 1).tolist(), len(through)]
    steps = [
        CurveStep(start_s=start_s + a / METER_HZ, end_s=start_s + b / METER_HZ,
                  value=float(through[a]), colour=None)
        for a, b in zip(edges, edges[1:], strict=False)
    ]  # fmt: skip
    return [
        CurveTrack(id=effect, title=TITLES[effect], caption=CAPTIONS[effect], steps=steps,
                   reference=0.0, above=GROUP_COLOURS[EFFECTS_GROUP], below=None, bands=[],
                   stepped=True)
        for effect in effects
    ]  # fmt: skip


def seams_of(positions: np.ndarray) -> list[int]:
    """The rows of a stems' meter where its song jumped, by where in the song each row began
    (session_format): those that do not follow on from the row before, by its length within
    SEAM_S."""
    jumped = np.abs(np.diff(positions.astype(np.float64)) - 1 / METER_HZ) > SEAM_S
    return (np.flatnonzero(jumped) + 1).tolist()


def clips_of(playing: np.ndarray, start_s: float, positions: np.ndarray | None) -> list[Clip]:
    """Each run of the rows of a stems' meter, METER_HZ a second from ``start_s``, in which a
    stem played; where ``positions`` tells where in the song each row began, cut where the song
    jumped and named by where in it the clip came from, as far as they reach."""
    seams = [] if positions is None else seams_of(positions)
    clips = []
    for a, b in quiet_runs(~playing, 0.0, 1 / METER_HZ):
        for x, y in itertools.pairwise([a, *(seam for seam in seams if a < seam < b), b]):
            title = None
            if positions is not None and y <= len(positions):
                begin = float(positions[x])
                title = f"{song_place(begin)}–{song_place(begin + (y - x) / METER_HZ)}"
            clips.append(
                Clip(start_s=start_s + x / METER_HZ, end_s=start_s + y / METER_HZ, title=title)
            )
    return clips


def severity_of(said: str) -> Severity:
    """How grave a line of the log is: the level it begins with; otherwise information."""
    return SEVERITIES.get(said.split(" ", 1)[0], "info")


def log_lines(path: Path, source: str, place: Placing) -> list[ConsoleLine]:
    """The lines of one log, each where ``place`` puts its moment; none when it was not written."""
    lines: list[ConsoleLine] = []
    if not path.is_file():
        return lines
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        read = read_log_line(line)
        if read is not None:
            moment, said = read
            lines.append(
                ConsoleLine(
                    time_s=place(moment), source=source, severity=severity_of(said), text=said
                )
            )
        elif lines:
            lines[-1].text += c.LINE_END + line
    return lines


def session_log(folder: Path, place: Placing | None) -> list[ConsoleLine]:
    """The lines of the log of the session in ``folder``; ``place`` puts a moment on the
    timeline, None when it has no time to put it at."""
    return [] if place is None else log_lines(folder / c.FILE_LOG, c.PROGRAM_NAME, place)


SAID = ("message",)  # what an event says, shown as it is after what else it holds
NOT_SHOWN = ("t", "n", "type", *SAID)  # its time and type have places of their own


def event_lines(session: SessionFolder) -> list[ConsoleLine]:
    """The events of the session as a console shows them: the type, ``field=value`` of what it
    holds, then what it says; each at the samples received when it happened."""
    lines = []
    for event in session.events:
        held = [
            f"{key}={shown_value(value)}" for key, value in event.items() if key not in NOT_SHOWN
        ]
        said = [str(value) for key, value in event.items() if key in SAID]
        text = " ".join([event["type"], *held, *said])
        severity: Severity = "error" if event["type"] == EVENT_ERROR else "info"
        lines.append(
            ConsoleLine(time_s=event["n"] / session.fs, source=None, severity=severity, text=text)
        )
    return lines


def shown_value(value: object) -> str:
    """A value of an event as the console shows it: a list as its items and a mapping as its
    keys with their values, comma by comma."""
    if isinstance(value, dict):
        return ",".join(f"{key}:{item:.2g}" for key, item in value.items())
    return ",".join(map(str, value)) if isinstance(value, list) else str(value)


def colours_of(track: Track) -> list[Colour | None]:
    """The colours a track tints what it draws with."""
    if not isinstance(track, CurveTrack):
        return []
    parts = [*track.bands, *track.steps]
    return [track.above, track.below, *(part.colour for part in parts)]


def legend_of(colours: Iterable[Colour | None]) -> list[LegendEntry]:
    """What each of ``colours`` stands for, in the order of the legend."""
    used = set(colours)
    return [
        LegendEntry(colour=colour, title=title)
        for colour, title in LEGEND.items()
        if colour in used
    ]


def session_tracks(folder: Path) -> SessionTracks:
    """Every track of the session in ``folder``."""
    session = load_session_folder(folder)
    raw = session.raw_samples()
    signals, data = signal_tracks(session, raw)
    stamps = raw[session.meta["timestamp_row"]] if raw.size else None
    place = placing(stamps, session.fs, session.music_began)
    music = music_track(session, place)
    audio = [] if music is None else [music[0]]
    ends = [raw.shape[1] / session.fs if raw.size else 0.0]
    ends += [track.start_s + track.duration_s for track in audio]
    ends += [tick["n_end"] / session.fs for tick in session.ticks[-1:]]
    start_s, end_s = min([0.0, *(track.start_s for track in audio)]), max(ends)
    focus: list[Track] = [detection_track(session, end_s)]
    sound = sound_tracks(session, music[0] if music else None, start_s, end_s)
    stems, stem_data = stem_tracks(session, music[0].start_s) if music else ([], {})
    effects = effect_tracks(session, music[0].start_s) if music else []
    grouped = [(MUSIC_GROUP, sound), *([(STEMS_GROUP, stems)] if stems else []),
               *([(EFFECTS_GROUP, effects)] if effects else []),
               (FOCUS_GROUP, focus), (EEG_GROUP, signals)]  # fmt: skip
    groups = [TrackGroup(title=title, colour=GROUP_COLOURS[title], tracks=tracks)
              for title, tracks in grouped]  # fmt: skip
    consoles = [Console(title=LOG, lines=session_log(folder, place)),
                Console(title=EVENTS, lines=event_lines(session))]  # fmt: skip
    drawn = [track for group in groups for track in group.tracks]
    colours: list[Colour | None] = [colour for track in drawn for colour in colours_of(track)]
    timeline = Timeline(
        start_s=start_s, end_s=end_s, groups=groups, legend=legend_of(colours), consoles=consoles,
    )  # fmt: skip
    samples = {**data, **stem_data, **({MUSIC: music[1]} if music else {})}
    return SessionTracks(timeline, samples)
