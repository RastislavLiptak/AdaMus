"""The sound of a part of a stored session, as the app plays it apart from the timeline: what the
tracks marked sound like, and nothing else; silence where none of them sounds.

The music is its recording, in which every stem is heard: with it marked, it plays alone. A stem
is the sound it played, before the effects at rest, which act on the music as a whole and are
tracks of their own that make no sound; it is heard in its clips, as the timeline shows it, and
is silent between them, where it played too quietly to be heard among the others. Stems marked
together play together. A part over no sound, as over the EEG only, is silence as long as it
lasts. A session from before the stems were recorded one by one plays its music only.

The part is written block by block, so that one an hour long takes no more memory than a block.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import soundfile

from adamus.errors import AdamusError
from adamus.server.api_models import AudioTrack, ClipTrack, Timeline, Track
from adamus.server.timeline import MUSIC, STEM_PREFIX
from adamus.session_format import SOUND_FORMAT, MusicFiles
from adamus.song_library import CHANNELS
from adamus.stems import title_of

PART_RATE = 48_000  # of a part of a session that played no music: silence, at a common rate
BLOCK_S = 10.0  # how much of the part is put together at a time


@dataclass(frozen=True)
class Source:
    """A sound of a part: the file it is recorded in, beginning ``start_s`` seconds into the
    timeline; heard only from and to the seconds of the timeline ``heard`` says (None: all
    along)."""

    path: Path
    start_s: float
    heard: list[tuple[float, float]] | None


def part_sound(
    folder: Path, timeline: Timeline, start_s: float, end_s: float, marked: list[str] | None,
    into: BinaryIO,
) -> None:  # fmt: skip
    """The sound of the part from ``start_s`` to ``end_s`` of the session in ``folder`` (seconds
    of ``timeline``) over the tracks ``marked`` (None: every track), as a WAV file ``into``."""
    files = MusicFiles.in_folder(folder)
    tracks = [track for group in timeline.groups for track in group.tracks]
    plays = any(isinstance(track, AudioTrack) for track in tracks)
    sources = sounding(files, tracks, marked) if plays else []
    rate = rate_of(files.recording) if plays else PART_RATE
    frames = round((end_s - start_s) * rate)
    block = round(BLOCK_S * rate)
    with soundfile.SoundFile(into, "w", rate, CHANNELS, SOUND_FORMAT, format="WAV") as part:
        for begin in range(0, frames, block):
            sound = np.zeros((min(block, frames - begin), CHANNELS), dtype=np.float32)
            for source in sources:
                add(source, start_s + begin / rate, rate, sound)
            part.write(np.clip(sound, -1.0, 1.0, out=sound))


def rate_of(recording: Path) -> int:
    try:
        return soundfile.info(str(recording)).samplerate
    except soundfile.SoundFileError as problem:
        raise damaged(recording, problem) from problem


def sounding(files: MusicFiles, tracks: list[Track], marked: list[str] | None) -> list[Source]:
    """What sounds over the tracks ``marked`` of ``tracks``, the tracks of a timeline: the music,
    if it is among them; or the stems among them, each in its clips; none of the tracks that make
    no sound, nor of what is not a track of the timeline."""
    music = next(track for track in tracks if isinstance(track, AudioTrack))
    if marked is None or MUSIC in marked:
        return [Source(files.recording, music.start_s, None)]
    stems = [track for track in tracks if isinstance(track, ClipTrack) and track.id in marked]
    names = [stem.id.removeprefix(STEM_PREFIX) for stem in stems]  # the clips are of stems
    missing = [name for name in names if not files.stem_sound(name).is_file()]
    if missing:
        raise AdamusError(
            f"The stems of this session were not recorded one by one, so "
            f"{', '.join(map(title_of, missing))} cannot be heard alone; mark the music to hear "
            f"all of it."
        )
    return [
        Source(
            files.stem_sound(name),
            stem.start_s,
            [(clip.start_s, clip.end_s) for clip in stem.clips],
        )
        for name, stem in zip(names, stems, strict=True)
    ]


def add(source: Source, start_s: float, rate: int, part: np.ndarray) -> None:
    """``source`` from ``start_s`` seconds of the timeline on, at ``rate``, added into ``part``
    where it is heard and as far as it reaches: before its start, or after its end, nothing."""
    offset = round((start_s - source.start_s) * rate)  # where the part begins in the source
    first = max(offset, 0)
    into = first - offset  # where in the part the source begins
    try:
        with soundfile.SoundFile(source.path) as sound:
            if first >= sound.frames or into >= len(part):
                return
            sound.seek(first)
            read = sound.read(len(part) - into, dtype="float32", always_2d=True)
    except soundfile.SoundFileError as problem:
        raise damaged(source.path, problem) from problem
    heard = np.ones(len(part), bool) if source.heard is None else np.zeros(len(part), bool)
    for clip in source.heard or []:
        begin, end = (max(0, round((at - start_s) * rate)) for at in clip)
        heard[begin:end] = True
    part[into : into + len(read)] += read * heard[into : into + len(read), None]


def damaged(path: Path, problem: Exception) -> AdamusError:
    """A sound of a session that cannot be read, as one recorded by a session that did not
    end."""
    return AdamusError(f"{path.name} of this session is damaged and cannot be played ({problem})")
