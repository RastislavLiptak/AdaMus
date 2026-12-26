"""Songs placed into a library as the library keeps them, without analysing a song: for the
tests of what uses the library (the form, the API, the sessions), not of the library itself.
The song is the synthetic one in stems, with the analysis its making tells: its beats and bars,
its pauses, every stem heard throughout, and how each sounds, as the analysis finds that."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from adamus import constants as c
from adamus.song_analysis import Analysis, beat_powers, slice_features
from adamus.song_library import AUDIO_FILE, FILE_ANALYSIS, stem_file, store
from tests.support import synthetic_songs
from tests.support.project_paths import ROOT
from tests.support.synthetic_songs import BEATS_PER_BAR, STEMS

SONG = "Stand-in Song"
ARTIST = "Nobody"  # of the song the stand-in music plays
LOUDNESS_SLICES = 40
LOUDER_OVER = 4  # slices
# a picture as the tags of a song may carry one: the app's icon, as large as a cover shows it
PICTURE = ROOT / "src/ui/AdaMus/Assets.xcassets/AppIcon.appiconset/icon_128x128.png"


def analysis() -> Analysis:
    """What is found in the synthetic song, as its analysis would find it: its beats and bars,
    the pauses of its vocals, each stem heard all along, as high as its tones, as loud as it is
    and sounding as it does slice by slice, and the chords of its instruments."""
    beats = synthetic_songs.beat_times()
    tracks = {name: synthetic_songs.stems_audio()[name] for name in STEMS}
    unheard: dict[str, list[list[float]]] = {name: [] for name in STEMS}
    timbre, level, chroma = slice_features(tracks, synthetic_songs.RATE, beats)
    return Analysis(
        beats=beats.tolist(), downbeats=list(range(0, len(beats) - 1, BEATS_PER_BAR)),
        pauses=[list(pause) for pause in synthetic_songs.pauses()],
        gaps=[list(pause) for pause in synthetic_songs.pauses()],  # it sings no words
        line_ends=[list(pause) for pause in synthetic_songs.pauses()[1:]],  # none before the first
        unheard=unheard, register=synthetic_songs.REGISTER,
        power={name: beat_powers(tracks[name], synthetic_songs.RATE, beats) for name in STEMS},
        timbre=timbre, level=level, chroma=chroma,
    )  # fmt: skip


def place_song(
    library: Path, song_id: str = SONG, pictured: bool = False, title: str | None = None,
    artist: str | None = None,
) -> Path:  # fmt: skip
    """The synthetic song in the folder ``song_id`` of ``library``, called ``title`` or as its
    folder, by ``artist``; with a picture when ``pictured``."""
    folder = library / song_id
    folder.mkdir(parents=True)
    tracks = synthetic_songs.stems_audio()
    for name, mono in tracks.items():
        path = folder / AUDIO_FILE if name == "mixture" else stem_file(folder, name)
        store(path, np.column_stack([mono, mono]))
    (folder / FILE_ANALYSIS).write_text(json.dumps(asdict(analysis())), encoding="utf-8")
    loudness = [(1 + at % LOUDER_OVER) / LOUDER_OVER for at in range(LOUDNESS_SLICES)]
    kept = {
        "title": title or song_id, "artist": artist, "duration_s": synthetic_songs.SECONDS,
        # louder slice by slice through each LOUDER_OVER, so that the app draws a track; each stem
        # a quarter as loud
        "loudness": loudness,
        "stems": {name: [level / len(STEMS) for level in loudness] for name in STEMS},
    }  # fmt: skip
    (folder / c.FILE_SONG).write_text(json.dumps(kept), encoding="utf-8")
    if pictured:
        shutil.copyfile(PICTURE, folder / (c.FILE_COVER + ".png"))
    return folder
