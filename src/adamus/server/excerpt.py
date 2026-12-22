"""A part of a session, as the operator marked it on the timeline: the session and where the part
lies in its recordings, its logs and its music, as one small JSON document to look into the
session from.

It holds none of the data, which whoever reads it reads in the files, from where it says: the
session (its folder, what it played, whether the focus model learned from the person of its
recording) and the part (from when to when, over which tracks by their ids, none: every
track; its samples, the lines of the recordings, the time of day of the logs, the seconds of
the music and of the sound of each stem, the steps). Its size does not grow with the part.
Times are seconds of the timeline: 0 is the first sample of EEG. A comment on a part says,
before them, which comment it is and where it is kept.
"""

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from adamus import constants as c
from adamus.datasets import person_of
from adamus.evaluation.metrics import received_timestamps
from adamus.evaluation.session_reader import SessionFolder, load_session_folder
from adamus.server.api_models import AudioTrack, ClipTrack, Comment
from adamus.server.dashboard_sections import caution_of
from adamus.server.timeline import STEM_PREFIX, SessionTracks, step_times
from adamus.session_format import MusicFiles, log_time, name_of
from adamus.song_library import song_in

SECONDS = 3  # decimals kept of a time
RECORDING_LINE_OF_SAMPLE_0 = 2  # of eeg.csv: its first line names the electrodes
RAW_LINE_OF_SAMPLE_0 = 1  # of raw.csv: it has no names
INDENT = 2


def session_data(session: SessionFolder) -> dict[str, Any]:
    meta = session.meta
    played = meta["playback_path"]
    data: dict[str, Any] = {
        "name": name_of(session.directory),
        "folder": str(session.directory.resolve()),
        "started": datetime.fromtimestamp(meta["started"])
        .astimezone()
        .isoformat(timespec="seconds"),
        "adamus_commit": meta["adamus_commit"],
    }
    if played is None:
        data["headset"] = session.settings["board"]["name"]
    else:
        data["recording"] = {"eeg_csv": played, "person": person_of(Path(played).parent)}
        data["focus_model_trained_on_this_person"] = caution_of(session) is not None
    song = None if session.song is None else song_in(session.song)
    data["song"] = None if song is None else {"title": song.title, "artist": song.artist}
    data["sampling_rate_hz"] = session.fs
    return data


def time_of_day(stamps: np.ndarray, fs: float, seconds: float) -> float:
    """When the moment ``seconds`` of the timeline came: at the samples that came then, before
    the first and after the last at the pace of the clock (timeline.on_the_samples, the other
    way)."""
    last = (len(stamps) - 1) / fs
    if seconds <= 0:
        return float(stamps[0]) + seconds
    if seconds >= last:
        return float(stamps[-1]) + seconds - last
    return float(np.interp(seconds, np.arange(len(stamps)) / fs, stamps))


def part_data(
    session: SessionFolder, tracks: SessionTracks, start_s: float, end_s: float,
    marked: list[str] | None,
) -> dict[str, Any]:  # fmt: skip
    """The part, and where it lies in the files of the session: its samples (of raw.csv, and
    the n of an event), the lines of the recording played, the time of day the logs write, the
    seconds of audio.wav, which are those of the sound of each stem too, the files of that sound
    of the stems among its tracks (none recorded: none), the k of the steps; None where it holds
    none (the music goes on for a while after the last sample)."""
    fs = session.fs
    stamps = received_timestamps(session)
    first = max(0, math.ceil(start_s * fs))
    last = min(len(stamps), math.floor(end_s * fs)) - 1
    samples = [first, last] if last >= first else None
    groups = tracks.timeline.groups
    audio = next((t for g in groups for t in g.tracks if isinstance(t, AudioTrack)), None)
    steps = [
        tick["k"]
        for (start, end), tick in zip(step_times(session), session.ticks, strict=True)
        if start < end_s and end > start_s
    ]
    data: dict[str, Any] = {
        "from_s": round(start_s, SECONDS) + 0.0, "to_s": round(end_s, SECONDS) + 0.0,  # not −0.0
        "tracks": marked,
        "samples": samples,
        "raw_csv_lines": None if samples is None else [n + RAW_LINE_OF_SAMPLE_0 for n in samples],
    }  # fmt: skip
    if session.meta["playback_path"] is not None:
        data["eeg_csv_lines"] = (
            None if samples is None else [n + RECORDING_LINE_OF_SAMPLE_0 for n in samples]
        )
    data["log_time"] = (
        None
        if not stamps.size
        else [log_time(time_of_day(stamps, fs, moment)) for moment in (start_s, end_s)]
    )
    data["audio_wav_s"] = None if audio is None else wav_seconds(audio, start_s, end_s)
    data["stem_sounds"] = stem_sounds(session.directory, tracks, marked)
    data["ticks_k"] = [steps[0], steps[-1]] if steps else None
    return data


def wav_seconds(audio: AudioTrack, start_s: float, end_s: float) -> list[float] | None:
    """Where the part lies in audio.wav; None where it does not reach the music."""
    heard = [moment - audio.start_s for moment in (start_s, end_s)]
    if heard[1] <= 0 or heard[0] >= audio.duration_s:
        return None
    return [round(min(max(0.0, moment), audio.duration_s), SECONDS) for moment in heard]


def stem_sounds(folder: Path, tracks: SessionTracks, marked: list[str] | None) -> list[str]:
    """The files in ``folder`` of the sound of the stems among the tracks ``marked`` (None:
    every track), each as its track is shown, and as far as they were recorded."""
    files = MusicFiles.in_folder(folder)
    every = [track for group in tracks.timeline.groups for track in group.tracks]
    stems = [t for t in every if isinstance(t, ClipTrack) and (marked is None or t.id in marked)]
    sounds = [files.stem_sound(stem.id.removeprefix(STEM_PREFIX)) for stem in stems]
    return [str(sound.relative_to(folder)) for sound in sounds if sound.is_file()]


def excerpt_data(
    folder: Path, tracks: SessionTracks, start_s: float, end_s: float,
    marked: list[str] | None,
) -> dict[str, Any]:  # fmt: skip
    session = load_session_folder(folder)
    return {
        "session": session_data(session),
        "part": part_data(session, tracks, start_s, end_s, marked),
    }


def excerpt_of(
    folder: Path, tracks: SessionTracks, start_s: float, end_s: float,
    marked: list[str] | None,
) -> str:  # fmt: skip
    """The part of the session in ``folder`` from ``start_s`` to ``end_s`` of its timeline, over
    the tracks of the ids ``marked`` (every track: None); ``tracks`` are what its timeline
    shows."""
    return written(excerpt_data(folder, tracks, start_s, end_s, marked))


def comment_excerpt(folder: Path, tracks: SessionTracks, comment: Comment) -> str:
    """A comment on the session in ``folder``: which it is and the file that keeps it (its
    texts are read there), then the session and the part it is on, as excerpt_of has them."""
    kept = {"id": comment.id, "file": str((folder / c.FILE_COMMENTS).resolve())}
    part = excerpt_data(folder, tracks, comment.start_s, comment.end_s, comment.tracks)
    return written({"comment": kept, **part})


def written(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=INDENT, ensure_ascii=False) + c.LINE_END
