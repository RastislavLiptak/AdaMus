"""A session with its real music: the player of a song of the library, on an output that takes
the music faster than it plays, as the session of the tests runs faster than time."""

import pytest
import soundfile

from adamus import constants as c
from adamus.realtime.song_player import SongPlayer
from adamus.server.dashboard import dashboard_of
from adamus.song_library import AUDIO_FILE, Library, analysis_in, song_in
from tests.support.finished_sessions import FinishedSession, config_with, synthetic_matrix
from tests.support.short_sessions import CONTROL
from tests.support.stand_in_outputs import (
    BLOCK,
    OUTPUT,
    RATE,
    FastOutput,
    MusicClock,
    stand_in_output,
)
from tests.support.stand_in_songs import place_song
from tests.support.synthetic_songs import SECONDS, SILENCE_S, sounding_s

TITLE = "A Beat"


@pytest.fixture
def played(tmp_path, monkeypatch):
    stand_in_output(monkeypatch, FastOutput)
    FastOutput.made = []
    place_song(tmp_path / "library", title=TITLE)
    (song,) = Library(tmp_path / "library").songs()
    music = SongPlayer(Library(tmp_path / "library"), song.id, OUTPUT, lambda: [OUTPUT])
    clock = MusicClock()
    return FinishedSession(tmp_path, config_with(CONTROL), synthetic_matrix(CONTROL),
                           music=music, clock=clock)  # fmt: skip


def test_the_music_given_to_the_output_is_the_recording_of_the_session(played):
    (output,) = FastOutput.made
    info = soundfile.info(played.directory / c.FILE_AUDIO)
    assert (info.samplerate, info.channels, info.subtype) == (RATE, 2, "PCM_16")
    assert info.frames == output.blocks * BLOCK > 0  # every block, none since it stopped
    assert played.events_of("MUSIC_END")[0]["dropouts"] == 0


def test_what_the_music_did_follows_the_states_it_was_told(played):
    did = played.music_lines
    first = did[0]
    assert (first["kind"], first["state"]) == ("start", c.REST)
    assert first["song_s"] == pytest.approx(SILENCE_S, abs=0.01)  # where the song first sounds
    switches = [line for line in did if line["kind"] == "switch"]
    assert switches and switches[0]["state"] == c.FOCUS  # the first focus block was found
    start_s, end_s = sounding_s()
    assert all(start_s <= line["song_s"] <= end_s for line in did)  # never in its silence


def test_the_session_keeps_the_song_as_the_library_had_it(played, tmp_path):
    """Whatever the library does with the song later: the session can be played again."""
    library = Library(tmp_path / "library")
    (song,) = library.songs()
    library.keep(library.draft_of(song.id).id, "Another", None)
    played_from = (library.folder(song.id) / AUDIO_FILE).read_bytes()
    library.delete(song.id)
    kept = played.directory / c.SONG_DIR
    assert song_in(kept).title == TITLE
    assert (kept / AUDIO_FILE).read_bytes() == played_from
    assert analysis_in(kept).beats


def test_the_overview_shows_the_song_the_session_kept(played):
    song = dashboard_of(played.directory, None, False).song
    assert song is not None and (song.title, song.length_s) == (TITLE, SECONDS)
