"""The library of songs a session can play, each a song in stems, which the music mixes.

A song is added from a Stems file (.stem.mp4), as songs are sold to DJs and as MUSDB18 holds
them: an MP4 file whose first track is the song as it is heard and whose next four are its
drums, its bass, its other instruments and its vocals (STEMS_FILE); or from a folder of
multitracks as MoisesDB holds them: a data.json naming the song, its artist and its stems, and a
folder for each stem with the sound files of its instruments, which together are the stem, as
the stems together are the song (multitrack_of).

A song is a folder: the song as it is heard (AUDIO_FILE) and each of its stems in STEMS_DIR, as
Apple Lossless (ALAC) files at STORED_RATE, whatever it was added from, which the app's player
seeks in exactly and puts together; song.json (what the song is called, how long it is, and how
loud it and each of its stems are along it, nothing where a stem is not heard, the stems in their
order); analysis.json (song_analysis.Analysis: what is found in its sound, which the music
follows) and the picture the file carries, if any. The library is a folder of songs; a session
keeps a copy of the song it played, as the library had it then.

A song is changed in a draft: a file is analysed into one, a song of the library is copied into
one; it goes into the library, called as its owner says, with the picture they chose, in place
of the song it was copied from. The drafts are put aside as the library is opened: one the app
left behind is never finished. The server changes the library from several threads, so a change
is made under a lock, and a file is written whole or not at all.
"""

import json
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile
from tinytag import TinyTag, TinyTagException

from adamus import constants as c
from adamus.errors import AdamusError
from adamus.song_analysis import ANALYSIS_RATE, Analysis, analyse, rest_of
from adamus.stems import STEMS_FILE

STEMS_SUFFIX = ".stem.mp4"
MULTITRACK = "data.json"  # in the folder of a multitrack, as MoisesDB holds songs
AUDIO_FILE = "song.m4a"
STEMS_DIR = "stems"
SOUND_SUFFIX = ".m4a"
STORED_RATE = 44100  # Hz: as songs are sold, and as MUSDB18 and MoisesDB hold them
STORED_FORMAT, STORED_SAMPLES = "alac", "PCM_16"  # 16-bit, as the sounds are decoded
FILE_ANALYSIS = "analysis.json"
SOURCES_HINT = (
    "a song is added from a Stems file (.stem.mp4), which holds the song and then its drums, "
    "bass, other instruments and vocals, each a track of its own; or from a folder of "
    "multitracks with a data.json, as MoisesDB holds songs"
)
COVER_SUFFIXES = {"image/jpeg": ".jpg", "image/png": ".png"}  # of a picture the tags carry
PICTURE_SUFFIXES = {".jpg": ".jpg", ".jpeg": ".jpg", ".png": ".png"}  # of a picture chosen
CHANNELS = 2  # a song is decoded to stereo, and played so
FULL_SCALE = np.iinfo(np.int16).max + 1  # of a 16-bit sample, as the stems are decoded
# How loud the song is along it, in this many slices, for drawing it: a tenth of a second or so
# of a song of a few minutes.
LOUDNESS_BARS = 2000
LOUDNESS_DECIMALS = 3  # as many as a drawing shows
PLAIN = "plain.wav"  # a sound as it is decoded, or before it is encoded
WRITING = ".writing"  # after the name of a file while it is written
DRAFTS = ".drafts"  # in the library: hidden, and never taken for a song
DRAFT_OF = "draft_of"  # in the song.json of a draft: the song it was copied from, if any
TITLE_HINT = "A song has a title."


@dataclass(frozen=True)
class Song:
    id: str  # the name of its folder
    title: str
    artist: str | None
    duration_s: float
    loudness: list[float]  # of equal slices of the song, the loudest 1
    # how loud each stem is in the same slices, in their order; none where it is not heard
    stems: dict[str, list[float | None]]
    cover: Path | None


def decode(
    path: Path, rate: int, track: int = 0, dtype: Literal["float32", "int16"] = "float32"
) -> np.ndarray:
    """The track ``track`` of a sound file [frames x 2] at ``rate``, in 16-bit samples read as
    ``dtype``: macOS decodes it."""
    if not path.is_file():
        raise AdamusError(f"{path.name} is missing")
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / PLAIN
        command = [
            "afconvert", "-f", "WAVE", "-d", f"LEI16@{rate}", "-c", str(CHANNELS),
            "--read-track", str(track), str(path), str(wav),
        ]  # fmt: skip
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise AdamusError(f"{path.name}: macOS cannot read track {track + 1} of it as sound")
        audio, _ = soundfile.read(wav, dtype=dtype, always_2d=True)
    return audio


def decoded(
    paths: list[Path], rate: int, dtype: Literal["float32", "int16"] = "float32"
) -> list[np.ndarray]:
    """The sound files ``paths``, each as ``decode`` gives it and as long as the shortest, so
    that they go together frame by frame. Decoded side by side, so that they are there as soon
    as one of them would be."""
    with ThreadPoolExecutor(len(paths)) as decoding:
        sounds = list(decoding.map(lambda path: decode(path, rate, dtype=dtype), paths))
    frames = min(len(sound) for sound in sounds)
    return [sound[:frames] for sound in sounds]


def stem_files(folder: Path) -> dict[str, Path]:
    """The sound file of each stem of the song kept in ``folder``, in their order."""
    return {name: stem_file(folder, name) for name in song_in(folder).stems}


def stem_file(folder: Path, name: str) -> Path:
    return folder / STEMS_DIR / (name + SOUND_SUFFIX)


def stems_in(folder: Path, rate: int) -> dict[str, np.ndarray]:
    """The stems of the song kept in ``folder`` by name, in their order, each [frames x 2] at
    ``rate`` in 16-bit integers: half the memory of floats, for the minutes they last."""
    files = stem_files(folder)
    return dict(zip(files, decoded(list(files.values()), rate, "int16"), strict=True))


def name_of(path: Path) -> str:
    """What a song file is called, without what tells its kind: ".stem.mp4", or its suffix."""
    name = path.name
    return name[: -len(STEMS_SUFFIX)] if name.lower().endswith(STEMS_SUFFIX) else path.stem


def loudness(
    mixture: np.ndarray, stems: dict[str, np.ndarray], unheard: dict[str, list[list[float]]]
) -> tuple[list[float], dict[str, list[float | None]]]:
    """How loud the song (as it is heard) and each of its stems are in each of LOUDNESS_BARS
    equal slices of it, against its loudest slice: a stem as loud against the song as it
    sounds, none where its analysis does not hear it (``unheard``)."""

    def slices(mono: np.ndarray) -> np.ndarray:
        return np.array([np.sqrt(np.mean(part**2)) if len(part) else 0.0
                         for part in np.array_split(mono, LOUDNESS_BARS)])  # fmt: skip

    song = slices(mixture)
    loudest = song.max() or 1.0

    def kept(levels: np.ndarray) -> list[float]:
        return [round(float(level), LOUDNESS_DECIMALS) for level in levels / loudest]

    seconds = len(mixture) / ANALYSIS_RATE
    return kept(song), {
        name: heard_in(kept(slices(stem)), seconds, unheard[name]) for name, stem in stems.items()
    }


def heard_in(levels: list[float], seconds: float, unheard: list[list[float]]) -> list[float | None]:
    """``levels`` of equal slices of ``seconds``, none where the middle of a slice lies where a
    stem is not heard (``unheard``, [start_s, end_s] each)."""
    middles = (2 * np.arange(len(levels)) + 1) * seconds / (2 * len(levels))
    quiet = np.zeros(len(levels), dtype=bool)
    for start, end in unheard:
        quiet |= (start <= middles) & (middles < end)
    return [None if silent else level for level, silent in zip(levels, quiet, strict=True)]


def song_in(folder: Path) -> Song:
    """The song kept in ``folder``: of the library, a draft of one, or the copy a session keeps."""
    try:
        kept = json.loads((folder / c.FILE_SONG).read_text(encoding="utf-8"))
        return Song(
            id=folder.name, title=kept["title"], artist=kept["artist"],
            duration_s=kept["duration_s"], loudness=kept["loudness"], stems=kept["stems"],
            cover=cover_in(folder),
        )  # fmt: skip
    except (OSError, ValueError, KeyError, TypeError) as problem:
        raise AdamusError(f"{folder.name}: {c.FILE_SONG} cannot be read: {problem}") from problem


def analysis_in(folder: Path) -> Analysis:
    try:
        return Analysis(**json.loads((folder / FILE_ANALYSIS).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as problem:
        raise AdamusError(f"{folder.name}: {FILE_ANALYSIS} cannot be read: {problem}") from problem


def cover_in(folder: Path) -> Path | None:
    """The picture of the song kept in ``folder``, if it carries one."""
    return next(iter(sorted(folder.glob(c.FILE_COVER + ".*"))), None)


def write_whole(path: Path, text: str) -> None:
    """Write ``path`` so that it is never seen half written: beside it first, then put in place."""
    beside = path.with_name(path.name + WRITING)
    beside.write_text(text, encoding="utf-8")
    beside.replace(path)


def tags_of(path: Path) -> TinyTag | None:
    """The title, artist and pictures the file carries; None when its tags cannot be read."""
    try:
        return TinyTag.get(path, image=True)
    except (TinyTagException, OSError, ValueError):
        return None


@dataclass(frozen=True)
class Added:
    """What a song was added as: what it is called, by whom, and its stems in their order."""

    title: str
    artist: str | None
    stems: tuple[str, ...]


def stems_file_of(path: Path, folder: Path) -> Added:
    """The song of the Stems file at ``path`` stored in ``folder``: its tracks, and the picture
    its tags carry."""
    try:
        sounds = [decode(path, STORED_RATE, track) for track in range(1 + len(STEMS_FILE))]
    except AdamusError as problem:
        raise AdamusError(f"{path.name} is not a song: {SOURCES_HINT}.") from problem
    frames = min(len(sound) for sound in sounds)
    store(folder / AUDIO_FILE, sounds[0][:frames])
    for name, sound in zip(STEMS_FILE, sounds[1:], strict=True):
        store(stem_file(folder, name), sound[:frames])
    tags = tags_of(path)
    picture = None if tags is None else tags.images.any
    if picture is not None and picture.mime_type in COVER_SUFFIXES:
        (folder / (c.FILE_COVER + COVER_SUFFIXES[picture.mime_type])).write_bytes(picture.data)
    return Added(title=(tags and tags.title) or name_of(path),
                 artist=(tags and tags.artist) or None, stems=STEMS_FILE)  # fmt: skip


def multitrack_of(path: Path, folder: Path) -> Added:
    """The song of the multitrack folder at ``path`` stored in ``folder``: each stem the sum of
    the sound files of its instruments, wherever data.json lists them, the song the sum of its
    stems, all made quieter together where the song or a stem would go past full scale, so that
    it is as it was mixed."""
    try:
        told = json.loads((path / MULTITRACK).read_text(encoding="utf-8"))
        parts: dict[str, list[Path]] = {}  # a stem may be listed more than once: all of it
        for stem in told["stems"]:
            name = stem["stemName"]
            files = [
                path / name / f"{track['id']}.{track['extension']}" for track in stem["tracks"]
            ]
            parts.setdefault(name, []).extend(files)
        title, artist = str(told["song"]), told.get("artist") or None
    except (OSError, ValueError, KeyError, TypeError) as problem:
        raise AdamusError(f"{path.name}: its {MULTITRACK} cannot be read: {problem}") from problem
    if not parts or any(not files for files in parts.values()):
        raise AdamusError(f"{path.name}: its {MULTITRACK} names no sound of a stem")
    if not all(file.is_file() for files in parts.values() for file in files):
        raise AdamusError(
            f"{path.name}: the sounds of its stems are not in the folder, only its {MULTITRACK}"
        )
    stems = {name: sum_of(files) for name, files in parts.items()}
    frames = max(len(stem) for stem in stems.values())
    stems = {name: np.pad(stem, ((0, frames - len(stem)), (0, 0))) for name, stem in stems.items()}
    song = np.sum(list(stems.values()), axis=0)
    loudest = max(np.abs(sound).max() for sound in [song, *stems.values()])  # stems may cancel
    scale = min(1.0, (1 - 1 / FULL_SCALE) / (loudest or 1.0))
    store(folder / AUDIO_FILE, song * scale)
    for name, stem in stems.items():
        store(stem_file(folder, name), stem * scale)
    return Added(title=title, artist=artist, stems=tuple(stems))


def sum_of(files: list[Path]) -> np.ndarray:
    """The sound files ``files`` played together [frames x 2] at STORED_RATE, as long as the
    longest of them."""
    sounds = [decode(file, STORED_RATE) for file in files]
    frames = max(len(sound) for sound in sounds)
    return np.sum([np.pad(sound, ((0, frames - len(sound)), (0, 0))) for sound in sounds], axis=0)


def store(path: Path, sound: np.ndarray) -> None:
    """``sound`` [frames x 2], as an Apple Lossless file at STORED_RATE: macOS encodes it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / PLAIN
        soundfile.write(wav, sound, STORED_RATE, STORED_SAMPLES)
        command = ["afconvert", "-f", "m4af", "-d", STORED_FORMAT, str(wav), str(path)]
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise AdamusError(f"{path.name}: macOS cannot write it: {done.stderr.strip()}")


class Library:
    """The songs in one folder, and the drafts in its DRAFTS folder."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.drafts = self.root / DRAFTS
        self._changing = threading.Lock()
        shutil.rmtree(self.drafts, ignore_errors=True)

    def songs(self) -> list[Song]:
        """Every song, by title; songs of one title by the names of their folders. Read while
        nothing changes: a song deleted meanwhile would be listed but not found."""
        if not self.root.is_dir():
            return []
        with self._changing:
            folders = [path for path in self.root.iterdir() if (path / c.FILE_SONG).is_file()]
            found = [song_in(folder) for folder in folders]
        return sorted(found, key=lambda s: (s.title.casefold(), s.id))

    def folder(self, song_id: str) -> Path:
        return kept_in(self.root, song_id, "song")

    def draft_folder(self, draft_id: str) -> Path:
        return kept_in(self.drafts, draft_id, "draft")

    def song(self, song_id: str) -> Song:
        return song_in(self.folder(song_id))

    def draft(self, path: Path) -> Song:
        """A draft of the song in the Stems file or the multitrack folder at ``path``, its
        sounds stored and analysed. It is called as it says, or by its file name."""
        path = Path(path)
        self.drafts.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=self.drafts))
        try:
            added = (multitrack_of if (path / MULTITRACK).is_file() else stems_file_of)(
                path, folder
            )
            files = [folder / AUDIO_FILE] + [stem_file(folder, name) for name in added.stems]
            mixture, *each = (sound.mean(axis=1) for sound in decoded(files, ANALYSIS_RATE))
            mono = dict(zip(added.stems, each, strict=True))
            analysis = analyse(mixture, mono)
            rest_of(analysis)  # a song the music could not play on without end is none
            write_whole(folder / FILE_ANALYSIS, json.dumps(asdict(analysis)))
            song, stems = loudness(mixture, mono, analysis.unheard)
            kept = {"title": added.title, "artist": added.artist,
                    "duration_s": len(mixture) / ANALYSIS_RATE, "loudness": song,
                    "stems": stems, DRAFT_OF: None}  # fmt: skip
            write_whole(folder / c.FILE_SONG, json.dumps(kept, ensure_ascii=False))
        except BaseException:
            shutil.rmtree(folder)
            raise
        return song_in(folder)

    def draft_of(self, song_id: str) -> Song:
        """A draft of the song ``song_id`` of the library, which is changed in it."""
        self.drafts.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=self.drafts))
        try:
            with self._changing:
                shutil.copytree(self.folder(song_id), folder, dirs_exist_ok=True)
            self._change(folder, {DRAFT_OF: song_id})
        except BaseException:
            shutil.rmtree(folder)
            raise
        return song_in(folder)

    def keep(
        self, draft_id: str, title: str, artist: str | None, picture: Path | None = None
    ) -> Song:
        """Put the draft into the library, called ``title``, by ``artist`` (none when it is left
        empty), with the picture in the file ``picture`` if one is given: a new song, or in
        place of the song it was copied from."""
        title = title.strip()
        if not title:
            raise AdamusError(TITLE_HINT)
        if picture is not None and Path(picture).suffix.lower() not in PICTURE_SUFFIXES:
            raise AdamusError(f"{Path(picture).name}: a picture is a JPEG or PNG file")
        with self._changing:
            folder = self.draft_folder(draft_id)
            if picture is not None:
                for old in folder.glob(c.FILE_COVER + ".*"):
                    old.unlink()
                suffix = PICTURE_SUFFIXES[Path(picture).suffix.lower()]
                shutil.copyfile(picture, folder / (c.FILE_COVER + suffix))
            of = json.loads((folder / c.FILE_SONG).read_text(encoding="utf-8"))[DRAFT_OF]
            artist = (artist or "").strip() or None
            self._change(folder, {"title": title, "artist": artist}, drop=DRAFT_OF)
            if of is None:
                song = self._new_folder(title)
                folder.replace(song)  # onto the empty folder that holds its name
            else:  # the song as it was is put aside, the draft put in its place, then it goes
                song = self.folder(of)
                aside = Path(tempfile.mkdtemp(dir=self.drafts))
                song.replace(aside)
                folder.replace(song)
                shutil.rmtree(aside)
            return song_in(song)

    def discard(self, draft_id: str) -> None:
        with self._changing:
            shutil.rmtree(self.draft_folder(draft_id))

    def copy(self, song_id: str, to: Path) -> Path:
        """A copy of the song ``song_id`` in the new folder ``to``, as the library has it now."""
        with self._changing:
            return Path(shutil.copytree(self.folder(song_id), to))

    def delete(self, song_id: str) -> None:
        with self._changing:
            shutil.rmtree(self.folder(song_id))

    @staticmethod
    def _change(folder: Path, changes: dict[str, Any], drop: str | None = None) -> None:
        """Write the song.json of ``folder`` with ``changes``, and without the key ``drop``."""
        kept = json.loads((folder / c.FILE_SONG).read_text(encoding="utf-8"))
        kept.update(changes)
        kept.pop(drop, None)
        write_whole(folder / c.FILE_SONG, json.dumps(kept, ensure_ascii=False))

    def _new_folder(self, title: str) -> Path:
        """A new folder for a song, named as its title, or with a number after it when a song
        is called so already: as the file system compares names, which on a Mac ignores case
        and how a letter with an accent is written."""
        name = title.replace("/", "-").replace(":", "-").strip(" .") or "song"
        taken = len(list(self.root.iterdir()))
        for number in range(1, taken + 2):  # one of these is free: there are only so many
            folder = self.root / (name if number == 1 else f"{name} {number}")
            try:
                folder.mkdir()
                return folder
            except FileExistsError:
                continue
        raise AdamusError(f"{name}: no free name for the song in {self.root}")


def kept_in(root: Path, name: str, kind: str) -> Path:
    """The folder ``name`` of a song or a draft in ``root``: never one outside it."""
    folder = root / name
    named = name.strip(" .") != "" and "/" not in name and not name.startswith(".")
    if not named or not (folder / c.FILE_SONG).is_file():
        raise AdamusError(f"{name}: no such {kind}")
    return folder
