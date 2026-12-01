"""A song in stems with a known beat and known phrases, for the tests of the library, the mixer
and the player.

The song is silent for its first and last SILENCE_S. Between, its drums click on every beat at
TEMPO_BPM, with a low thump on the first beat of each bar as a kick drum gives it; its bass and
its other part hold a low and a middle tone, in two sections of SECTION_BARS bars as A B A B,
each on tones of its own (A_HZ, B_HZ), so that the song can jump from one A or B into the
other; its vocals sing a high tone in phrases of PHRASE_S, each followed by a pause of PAUSE_S.
Its mixture is the four added up.

The Stems files in STEMS_DIR hold this song, made once from ``stems_audio`` (mono AAC): macOS
reads such a file track by track but cannot write one, so they were written with PyAV, and the
tags and the picture of TAGGED with mutagen, neither of them a dependency of the project.
TAGGED is called TITLE, by ARTIST, and carries a PNG picture; UNTAGGED carries no tags at all.
"""

import json
from pathlib import Path

import numpy as np
import soundfile

from adamus.song_library import MULTITRACK
from adamus.stems import STEMS_FILE

RATE = 44100  # Hz: not the player's rate, so that a song is converted as a real one is
TEMPO_BPM = 120.0
BEAT_S = 60.0 / TEMPO_BPM
BEATS_PER_BAR = 4
SECTION_BARS = 4
SECTIONS = 4  # A B A B
SILENCE_S = 1.0  # at either end
SECONDS = 2 * SILENCE_S + SECTIONS * SECTION_BARS * BEATS_PER_BAR * BEAT_S
PHRASE_S, PAUSE_S = 2.0, 1.0  # of the vocals
CLICK_HZ, THUMP_HZ = 2000.0, 60.0
CLICK_S, THUMP_S = 0.03, 0.12
A_HZ = {"bass": 55.0, "other": 330.0}  # of each held part in the sections A
B_HZ = {"bass": 65.4, "other": 392.0}  # and in the sections B: a third higher
VOICE_HZ = 440.0
DRUMS, BASS, OTHER, VOICE = 0.4, 0.2, 0.1, 0.2  # levels: added up they stay below full scale
# how high each stem sounds (song_analysis.register_of), in its sections A: the drums click
REGISTER = {"drums": CLICK_HZ, "bass": A_HZ["bass"], "other": A_HZ["other"], "vocals": VOICE_HZ}
FADE = 4.0  # a drum sound dies away this many times faster than it lasts
EDGE_S = 0.01  # a held tone begins and ends over this long, without a click

STEMS_DIR = Path(__file__).parent / "songs"
TAGGED = STEMS_DIR / "tagged.stem.mp4"
UNTAGGED = STEMS_DIR / "untagged.stem.mp4"
TITLE, ARTIST = "Synthetic Stems", "AdaMus Tests"


def sounding_s() -> tuple[float, float]:
    return SILENCE_S, SECONDS - SILENCE_S


def beat_times() -> np.ndarray:
    start, end = sounding_s()
    return np.arange(start, end - BEAT_S / 2, BEAT_S)


def phrases() -> list[tuple[float, float]]:
    """Where the vocals sing, each phrase from its start to its end (s)."""
    start, end = sounding_s()
    starts = np.arange(start, end - PHRASE_S + PAUSE_S / 2, PHRASE_S + PAUSE_S)
    return [(float(a), float(a) + PHRASE_S) for a in starts]


def pauses() -> list[tuple[float, float]]:
    """Where the vocals are silent: before the first phrase, between two, after the last."""
    sung = phrases()
    edges = [0.0, *[edge for phrase in sung for edge in phrase], SECONDS]
    return list(zip(edges[::2], edges[1::2], strict=True))


def held(seconds: float, start: float, end: float, hz: float, level: float) -> np.ndarray:
    """A tone of ``hz`` from ``start`` to ``end`` in a song of ``seconds``."""
    out = np.zeros(round(seconds * RATE))
    a, b = round(start * RATE), round(end * RATE)
    t = np.arange(b - a) / RATE
    edge = np.clip(np.minimum(t, t[-1] - t) / EDGE_S, 0, 1)
    out[a:b] = level * np.sin(2 * np.pi * hz * t) * edge
    return out


def drums(seconds: float) -> np.ndarray:
    out = np.zeros(round(seconds * RATE))
    for index, start in enumerate(beat_times()):
        sounds = [(CLICK_HZ, CLICK_S)] + (
            [(THUMP_HZ, THUMP_S)] if index % BEATS_PER_BAR == 0 else []
        )
        for hz, length in sounds:
            t = np.arange(round(length * RATE)) / RATE
            at = round(start * RATE)
            out[at : at + len(t)] += DRUMS * np.sin(2 * np.pi * hz * t) * np.exp(-t / length * FADE)
    return out


def sections() -> list[tuple[float, float, dict[str, float]]]:
    """Each section of the song: where it begins and ends, and the tones of its held parts."""
    start, _ = sounding_s()
    length = SECTION_BARS * BEATS_PER_BAR * BEAT_S
    return [(start + i * length, start + (i + 1) * length, (A_HZ, B_HZ)[i % 2])
            for i in range(SECTIONS)]  # fmt: skip


def held_parts(seconds: float, part: str, level: float) -> np.ndarray:
    """The held part ``part``, section by section on its tone."""
    return np.sum([held(seconds, a, b, hz[part], level) for a, b, hz in sections()], axis=0)


def stems_audio(seconds: float = SECONDS) -> dict[str, np.ndarray]:
    """The mono tracks of the song by name: "mixture" and each of STEMS_FILE."""
    tracks = {
        "drums": drums(seconds),
        "bass": held_parts(seconds, "bass", BASS),
        "other": held_parts(seconds, "other", OTHER),
        "vocals": np.sum([held(seconds, a, b, VOICE_HZ, VOICE) for a, b in phrases()], axis=0),
    }
    assert tuple(tracks) == STEMS_FILE, "in the order a Stems file holds them"
    return {"mixture": np.sum(list(tracks.values()), axis=0), **tracks}


def multitrack(folder: Path, stems: dict[str, list[np.ndarray]], song: str = "Multitrack",
               artist: str = "Band") -> Path:  # fmt: skip
    """A folder of multitracks as MoisesDB holds a song: ``stems`` by name, each a list of the
    mono sounds of its instruments at RATE, the rate songs are stored at, each listed in
    data.json as a stem of its own, as MoisesDB lists some."""
    listed = []
    for name, sounds in stems.items():
        (folder / name).mkdir(parents=True, exist_ok=True)
        for number, sound in enumerate(sounds):  # each listed on its own, as MoisesDB may
            soundfile.write(folder / name / f"{name}-{number}.wav", sound, RATE)
            track = {"id": f"{name}-{number}", "extension": "wav", "trackType": name}
            listed.append({"stemName": name, "tracks": [track]})
    told = {"song": song, "artist": artist, "genre": "Pop", "stems": listed}
    (folder / MULTITRACK).write_text(json.dumps(told))
    return folder
