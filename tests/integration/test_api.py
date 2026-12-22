"""server.api: what the user interface can ask the program, and what it gets."""

# A test puts the runner into the phase that follows a session, which takes seconds otherwise.
# pyright: reportPrivateUsage=false

import io
import json
import re
import shutil
import tempfile
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from adamus import constants as c
from adamus.activity_log import ActivityLog
from adamus.evaluation.session_reader import load_session_folder
from adamus.server import api as api_module
from adamus.server.api import (
    MAX_PAGE,
    TOKEN_HEADER,
    Services,
    create_api,
    create_app,
)
from adamus.server.api_models import BACKWARDS, RunState
from adamus.server.comments import operator
from adamus.server.dashboard import PENDING
from adamus.server.electrodes import electrodes_of, head_model
from adamus.server.excerpt import excerpt_of
from adamus.server.new_session import NAME_HINT, NewSession
from adamus.server.part_sound import part_sound
from adamus.server.session_catalogue import SessionCatalogue
from adamus.server.session_runner import SessionRunner
from adamus.server.song_adder import SongAdder
from adamus.server.timeline import session_tracks
from adamus.session_format import MusicFiles
from adamus.song_library import AUDIO_FILE, stem_file
from tests.support import synthetic_songs
from tests.support.finished_sessions import synthetic_signals
from tests.support.project_paths import ROOT
from tests.support.stand_in_devices import SPEAKERS, TV
from tests.support.stand_in_machine import StandInMachine
from tests.support.stand_in_preflight import Checked
from tests.support.stand_in_songs import PICTURE, SONG, place_song
from tests.support.synthetic_dataset import write_recording
from tests.support.synthetic_songs import SECONDS, STEMS

SHORT = [("REST", 10), ("FOCUS", 10)]
TOKEN = "secret"
LOOK_AGAIN_S = 0.01  # how soon the tests ask again how a song being added goes


class Api:
    def __init__(self, folder, played_session):
        self.folder = folder
        self.session_id = played_session.directory.name
        shutil.copytree(played_session.directory, folder / "sessions" / self.session_id)
        write_recording(folder / "data" / "synthetic" / "short", synthetic_signals(SHORT), SHORT)
        self.checked = Checked()
        self.activity = ActivityLog()
        self.machine = machine = StandInMachine(folder / "sessions", folder / "data")
        self.song = place_song(machine.library_root, pictured=True)
        self.runner = SessionRunner(machine, self.activity, threading.Event().is_set)
        self.services = Services(
            catalogue=SessionCatalogue(folder / "sessions", folder / "data"),
            new_session=NewSession(self.checked, machine, self.activity), runner=self.runner,
            library=machine.library, adder=SongAdder(machine.library), token=TOKEN,
        )  # fmt: skip
        self.client = TestClient(create_app(self.services), headers={TOKEN_HEADER: TOKEN})


@pytest.fixture
def api(tmp_path, played):  # noqa: F811
    return Api(tmp_path, played)


@pytest.fixture
def kept(tmp_path, monkeypatch):
    """The folder the program keeps its temporary files in, empty."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def sound_of(folder, timeline, start_s, end_s, marked):
    """The WAV file part_sound writes."""
    into = io.BytesIO()
    part_sound(folder, timeline, start_s, end_s, marked, into)
    return into.getvalue()


class TestToken:
    def test_the_api_answers_only_with_the_token(self, api):
        bare = TestClient(api.client.app)
        assert bare.get("/api/sessions?offset=0&limit=5").status_code == 404
        wrong = {TOKEN_HEADER: "guess"}
        assert bare.get("/api/sessions?offset=0&limit=5", headers=wrong).status_code == 404
        assert bare.get(f"/api/sessions?offset=0&limit=5&token={TOKEN}").status_code == 404
        assert api.client.get("/api/sessions?offset=0&limit=5").status_code == 200
        sound = f"/api/sessions/{api.session_id}/tracks/music/sound"  # a player sends no header
        assert bare.get(f"{sound}?token={TOKEN}").status_code == 200
        assert bare.get(f"{sound}?token=guess").status_code == 404

    def test_the_token_is_taken_in_the_header_the_app_sends_it_in(self, api):
        """As the app names it (APIClient.tokenHeader)."""
        client = (ROOT / "src/ui/AdaMus/API/APIClient.swift").read_text(encoding="utf-8")
        (header,) = re.findall(r'static let tokenHeader = "([^"]+)"', client)
        given = {header: TOKEN}
        assert TestClient(api.client.app).get("/api/run", headers=given).status_code == 200

    @pytest.mark.parametrize("path", ["/openapi.json", "/docs", "/redoc"])
    def test_no_description_of_the_api_is_given_without_the_token(self, api, path):
        answer = TestClient(api.client.app).get(path)
        assert "openapi" not in answer.text.lower() and "/api/" not in answer.text

    def test_any_text_given_as_the_token_is_only_refused(self, api):
        assert TestClient(api.client.app).get("/api/run?token=é").status_code == 404

    def test_every_route_takes_the_token(self):
        routes = create_api().openapi()["paths"]
        assert routes
        for route in routes.values():
            for call in route.values():
                given = {(p["in"], p["name"]) for p in call["parameters"]}
                assert {("header", TOKEN_HEADER), ("query", "token")} <= given

    def test_nothing_but_the_api_is_served(self, api):
        assert api.client.get("/").status_code == 404

    def test_nothing_can_be_deleted_or_renamed_without_the_token(self, api):
        bare = TestClient(api.client.app)
        assert bare.delete(f"/api/sessions/{api.session_id}").status_code == 404
        renamed = bare.patch(f"/api/sessions/{api.session_id}", json={"name": "y"})
        assert renamed.status_code == 404
        assert api.services.catalogue.folder(api.session_id) is not None


class TestSessions:
    def test_a_page_of_sessions(self, api):
        page = api.client.get("/api/sessions", params={"offset": 0, "limit": 20}).json()
        assert page == {
            "total": 1, "sessions": [{"id": api.session_id, "name": "S01", "open_comments": 0}],
        }  # fmt: skip

    @pytest.mark.parametrize(
        "query", [{"offset": -1, "limit": 5}, {"offset": 0, "limit": 0},
                  {"offset": 0, "limit": MAX_PAGE + 1}, {"offset": 0}],
    )  # fmt: skip
    def test_a_page_must_lie_within_the_list(self, api, query):
        assert api.client.get("/api/sessions", params=query).status_code == 422

    @pytest.mark.parametrize("limit", [1, MAX_PAGE])
    def test_a_page_may_hold_one_session_or_as_many_as_a_page_holds(self, api, limit):
        page = api.client.get("/api/sessions", params={"offset": 0, "limit": limit})
        assert page.status_code == 200 and len(page.json()["sessions"]) == 1

    def test_the_dashboard_of_a_session(self, api):
        dashboard = api.client.get(f"/api/sessions/{api.session_id}/dashboard").json()
        assert dashboard["name"] == "S01" and dashboard["pending"] is None
        assert dashboard["summary"][0]["label"] == "Started"

    def test_the_head_and_the_electrodes_of_a_session_on_it(self, api):
        folder = api.folder / "sessions" / api.session_id
        assert api.client.get("/api/head").json() == head_model().model_dump()
        answer = api.client.get(f"/api/sessions/{api.session_id}/electrodes")
        expected = electrodes_of(load_session_folder(folder))
        assert answer.json() == [electrode.model_dump() for electrode in expected]

    def test_the_electrodes_of_a_session_that_cannot_be_read_say_why(self, api):
        (api.folder / "sessions" / api.session_id / c.FILE_META).write_text("{}")
        answer = api.client.get(f"/api/sessions/{api.session_id}/electrodes")
        assert answer.status_code == 422 and "electrode_rows" in answer.json()["detail"]

    def test_a_part_of_the_timeline_written_out(self, api):
        folder = api.folder / "sessions" / api.session_id
        answer = api.client.get(
            f"/api/sessions/{api.session_id}/excerpt", params={"start_s": 10, "end_s": 20}
        )
        assert answer.status_code == 200
        assert answer.json() == {
            "text": excerpt_of(folder, session_tracks(folder), 10.0, 20.0, None)
        }

    def test_a_part_of_some_tracks_written_out(self, api):
        folder = api.folder / "sessions" / api.session_id
        answer = api.client.get(
            f"/api/sessions/{api.session_id}/excerpt",
            params={"start_s": 10, "end_s": 20, "tracks": "signal-AF7,stem-drums"},
        )
        marked = ["signal-AF7", "stem-drums"]
        assert answer.json() == {
            "text": excerpt_of(folder, session_tracks(folder), 10.0, 20.0, marked)
        }

    def test_the_sound_of_a_part_over_some_tracks_and_as_far_as_the_session_reaches(
        self, api, kept
    ):
        folder = api.folder / "sessions" / api.session_id
        timeline = session_tracks(folder).timeline
        marked = ["signal-AF7", "stem-drums"]
        answer = api.client.get(
            f"/api/sessions/{api.session_id}/sound",
            params={"start_s": 10, "end_s": 20, "tracks": ",".join(marked)},
        )
        assert answer.status_code == 200 and answer.headers["content-type"] == "audio/wav"
        assert answer.content == sound_of(folder, timeline, 10.0, 20.0, marked)
        whole = api.client.get(
            f"/api/sessions/{api.session_id}/sound", params={"start_s": -1000, "end_s": 1e6}
        )
        assert whole.content == sound_of(folder, timeline, timeline.start_s, timeline.end_s, None)
        assert not any(kept.iterdir())  # written for sending only

    def test_stems_that_were_not_recorded_one_by_one_are_not_played_and_say_why(self, api, kept):
        folder = api.folder / "sessions" / api.session_id
        shutil.rmtree(MusicFiles.in_folder(folder).stem_sounds)
        answer = api.client.get(
            f"/api/sessions/{api.session_id}/sound",
            params={"start_s": 10, "end_s": 20, "tracks": "stem-drums"},
        )
        assert (
            answer.status_code == 409 and "Drums cannot be heard alone" in answer.json()["detail"]
        )
        assert not any(kept.iterdir())

    def test_a_part_is_written_out_as_far_as_the_session_reaches(self, api):
        folder = api.folder / "sessions" / api.session_id
        timeline = session_tracks(folder).timeline
        answer = api.client.get(
            f"/api/sessions/{api.session_id}/excerpt", params={"start_s": -1000, "end_s": 1e6}
        )
        whole = excerpt_of(folder, session_tracks(folder), timeline.start_s, timeline.end_s, None)
        assert answer.json()["text"] == whole

    @pytest.mark.parametrize("asked", ["excerpt", "sound"])
    @pytest.mark.parametrize(("start_s", "end_s"), [(20, 10), (10, 10), (1e6, 2e6)])
    def test_a_part_that_ends_before_it_begins_or_lies_outside_is_refused(
        self, api, asked, start_s, end_s
    ):
        answer = api.client.get(
            f"/api/sessions/{api.session_id}/{asked}", params={"start_s": start_s, "end_s": end_s}
        )
        assert (answer.status_code, answer.json()["detail"]) == (
            422, "the part ends before it begins, or lies outside the session",
        )  # fmt: skip

    def test_a_session_that_is_not_there(self, api):
        part = api.client.get(
            "/api/sessions/20200101-000000_x/excerpt", params={"start_s": 0, "end_s": 1}
        )
        assert (part.status_code, part.json()["detail"]) == (404, "no session 20200101-000000_x")
        for path in ("dashboard", "timeline", "electrodes", "tracks/music/sound", "tracks/music"):
            answer = api.client.get(f"/api/sessions/20200101-000000_x/{path}")
            assert (answer.status_code, answer.json()["detail"]) == (
                404,
                "no session 20200101-000000_x",
            )
        deleted = api.client.delete("/api/sessions/20200101-000000_x")
        assert (deleted.status_code, deleted.json()["detail"]) == (
            404,
            "no session 20200101-000000_x",
        )
        renamed = api.client.patch("/api/sessions/20200101-000000_x", json={"name": "y"})
        assert (renamed.status_code, renamed.json()["detail"]) == (
            404,
            "no session 20200101-000000_x",
        )

    def test_the_timeline_of_a_session_is_read_once_however_often_it_is_asked_for(
        self, api, monkeypatch
    ):
        read = []
        monkeypatch.setattr(api_module, "session_tracks", lambda folder: read.append(folder)
                            or session_tracks(folder))  # fmt: skip
        for _ in range(3):
            assert api.client.get(f"/api/sessions/{api.session_id}/timeline").status_code == 200
        assert len(read) == 1

    def test_a_timeline_shown_before_is_not_shown_once_its_session_cannot_be_read(self, api):
        folder = api.folder / "sessions" / api.session_id
        assert api.client.get(f"/api/sessions/{api.session_id}/timeline").status_code == 200
        folder.chmod(0o000)
        try:
            response = api.client.get(f"/api/sessions/{api.session_id}/timeline")
            track = api.client.get(f"/api/sessions/{api.session_id}/tracks/signal-AF7")
        finally:
            folder.chmod(0o755)
        assert (response.status_code, track.status_code) == (422, 422)
        assert response.json()["detail"].startswith("This session cannot be read")

    def test_a_timeline_whose_files_changed_is_read_again(self, api):
        folder = api.folder / "sessions" / api.session_id
        assert api.client.get(f"/api/sessions/{api.session_id}/timeline").status_code == 200
        (folder / c.FILE_CONFIG).write_text("x: 1\n")
        assert api.client.get(f"/api/sessions/{api.session_id}/timeline").status_code == 422

    def test_each_session_shows_its_own_timeline_one_after_another(self, api, played):  # noqa: F811
        other = "20261110-160000_S02"
        shutil.copytree(played.directory, api.folder / "sessions" / other)
        (api.folder / "sessions" / other / c.FILE_AUDIO).unlink()  # a timeline of its own
        first = api.client.get(f"/api/sessions/{api.session_id}/timeline").json()
        second = api.client.get(f"/api/sessions/{other}/timeline").json()
        assert first != second
        assert api.client.get(f"/api/sessions/{api.session_id}/timeline").json() == first

    def test_the_timeline_and_the_samples_of_its_tracks(self, api):
        timeline = api.client.get(f"/api/sessions/{api.session_id}/timeline").json()
        expected = session_tracks(api.folder / "sessions" / api.session_id)
        assert timeline == expected.timeline.model_dump()
        response = api.client.get(f"/api/sessions/{api.session_id}/tracks/signal-AF7")
        assert response.headers["content-type"] == "application/octet-stream"
        received = np.frombuffer(response.content, dtype=np.float32)
        np.testing.assert_array_equal(received, expected.samples["signal-AF7"])
        missing = api.client.get(f"/api/sessions/{api.session_id}/tracks/protocol")
        assert (missing.status_code, missing.json()["detail"]) == (404, "no samples of protocol")

    def test_a_timeline_that_cannot_be_read_says_why_without_the_path(self, api):
        folder = api.folder / "sessions" / api.session_id
        (folder / c.FILE_CONFIG).write_text("x: 1\n")
        response = api.client.get(f"/api/sessions/{api.session_id}/timeline")
        detail = response.json()["detail"]
        assert response.status_code == 422
        assert detail.startswith("This session cannot be read: invalid configuration:")
        assert str(folder) not in detail

    def test_a_timeline_of_files_of_another_version_says_why(self, api):
        meta_path = api.folder / "sessions" / api.session_id / c.FILE_META
        meta = json.loads(meta_path.read_text())
        del meta["electrode_rows"]
        meta_path.write_text(json.dumps(meta))
        response = api.client.get(f"/api/sessions/{api.session_id}/timeline")
        assert response.status_code == 422
        assert response.json()["detail"].endswith("its files have no 'electrode_rows'")

    def test_the_sound_of_an_audio_track_can_be_played_from_any_point(self, api):
        """The audio element asks for parts of the file when the playhead jumps."""
        whole = (api.folder / "sessions" / api.session_id / c.FILE_AUDIO).read_bytes()
        part = api.client.get(
            f"/api/sessions/{api.session_id}/tracks/music/sound", headers={"Range": "bytes=100-199"}
        )
        assert part.status_code == 206 and part.content == whole[100:200]
        assert part.headers["content-type"] == "audio/wav"

    def test_the_song_a_session_played_is_its_own_copy_its_sound_and_picture(self, api):
        kept = api.folder / "sessions" / api.session_id / c.SONG_DIR
        path = f"/api/sessions/{api.session_id}/song"
        none = api.client.get(path + "/cover")  # the stand-in song carried none
        assert (none.status_code, none.json()["detail"]) == (404, "the song carries no picture")
        (kept / "cover.jpg").write_bytes(b"a picture")
        bare = TestClient(api.client.app)  # as a player and an image ask: without a header
        answer = bare.get(f"{path}/cover?token={TOKEN}")
        assert (answer.status_code, answer.headers["content-type"]) == (200, "image/jpeg")
        assert answer.content == b"a picture"
        assert bare.get(f"{path}/sound?token=guess").status_code == 404
        sound = bare.get(f"{path}/sound?token={TOKEN}", headers={"Range": "bytes=0-99"})
        assert (sound.status_code, sound.headers["content-type"]) == (206, "audio/mp4")
        assert sound.content == (kept / AUDIO_FILE).read_bytes()[:100]  # played from anywhere
        (kept / AUDIO_FILE).unlink()
        lost = api.client.get(path + "/sound")
        assert (lost.status_code, lost.json()["detail"]) == (404, f"no {AUDIO_FILE}")
        shutil.rmtree(kept)
        gone = api.client.get(path + "/sound")
        assert (gone.status_code, gone.json()["detail"]) == (404, "the session kept no song")

    @pytest.mark.parametrize("track", ["signal-AF7", "protocol", "nothing", "stem-drums"])
    def test_a_track_that_is_not_the_music_has_no_sound(self, api, track):
        sound = api.client.get(f"/api/sessions/{api.session_id}/tracks/{track}/sound")
        assert (sound.status_code, sound.json()["detail"]) == (404, f"no sound of {track}")

    def test_deleting_a_session(self, api):
        api.client.get(f"/api/sessions/{api.session_id}/timeline")
        assert api.client.delete(f"/api/sessions/{api.session_id}").status_code == 204
        assert (
            api.client.get("/api/sessions", params={"offset": 0, "limit": 5}).json()["total"] == 0
        )
        assert api.client.get(f"/api/sessions/{api.session_id}/timeline").status_code == 404

    def test_a_session_or_a_song_that_cannot_be_deleted_says_why_and_stays(self, api):
        """Its folder, which the system will not let go of, as a disk locked."""
        folders = [api.song.parent / SONG, *(api.song.parent.parent / "sessions").iterdir()]
        for folder in folders:
            folder.chmod(0o555)
        try:
            for path in (f"/api/sessions/{api.session_id}", f"/api/songs/{SONG}"):
                refused = api.client.delete(path)
                assert (
                    refused.status_code == 422 and "Permission denied" in refused.json()["detail"]
                )
        finally:
            for folder in folders:
                folder.chmod(0o755)
        assert (
            api.song.exists()
            and api.client.get(f"/api/sessions/{api.session_id}/timeline").status_code == 200
        )

    def test_renaming_a_session(self, api):
        api.client.get(f"/api/sessions/{api.session_id}/timeline")
        started = api.session_id.partition("_")[0]
        renamed = api.client.patch(f"/api/sessions/{api.session_id}", json={"name": " Karel 8 "})
        assert renamed.json() == {"id": f"{started}_Karel 8", "name": "Karel 8", "open_comments": 0}
        page = api.client.get("/api/sessions", params={"offset": 0, "limit": 5}).json()
        assert page["sessions"] == [renamed.json()]
        new = renamed.json()["id"]
        assert api.client.get(f"/api/sessions/{new}/timeline").status_code == 200
        assert api.client.get(f"/api/sessions/{new}/dashboard").status_code == 200
        assert api.client.get(f"/api/sessions/{api.session_id}/timeline").status_code == 404

    @pytest.mark.parametrize("name", ["", "   ", "a/b", "a:b", "x" * 51])
    def test_a_session_cannot_be_given_a_name_no_folder_can_have(self, api, name):
        refused = api.client.patch(f"/api/sessions/{api.session_id}", json={"name": name})
        assert (refused.status_code, refused.json()["detail"]) == (422, NAME_HINT)
        assert api.services.catalogue.folder(api.session_id) is not None

    def test_a_name_a_session_of_the_same_start_has_is_refused(self, api):
        taken = api.session_id.partition("_")[0] + "_taken"
        (api.folder / "sessions" / taken).mkdir()
        refused = api.client.patch(f"/api/sessions/{api.session_id}", json={"name": "taken"})
        assert (refused.status_code, refused.json()["detail"]) == (
            409,
            "A session that started at the same time is called taken.",
        )

    def test_a_folder_that_cannot_be_renamed_says_why_without_its_path(self, api, monkeypatch):
        def refused(session_id, name):
            raise PermissionError(13, "Permission denied", str(api.folder))

        monkeypatch.setattr(api.services.catalogue, "rename", refused)
        answer = api.client.patch(f"/api/sessions/{api.session_id}", json={"name": "y"})
        assert (answer.status_code, answer.json()["detail"]) == (
            422,
            "The session could not be renamed: Permission denied.",
        )

    def test_a_session_stored_again_where_a_deleted_one_was_is_read_anew(self, api, played):  # noqa: F811
        folder = api.folder / "sessions" / api.session_id
        assert api.client.get(f"/api/sessions/{api.session_id}/timeline").status_code == 200
        api.client.delete(f"/api/sessions/{api.session_id}")
        shutil.copytree(played.directory, folder)
        (folder / c.FILE_CONFIG).write_text("x: 1\n")  # not the session that was deleted
        assert api.client.get(f"/api/sessions/{api.session_id}/timeline").status_code == 422

    # starting: its folder is being made; finishing: its recording stored, its metrics computed
    @pytest.mark.parametrize("phase", ["starting", "running", "finishing"])
    def test_a_session_not_finished_yet_cannot_be_deleted_or_renamed(self, api, monkeypatch, phase):
        running = api.runner.state().model_copy(
            update={"phase": phase, "session_id": api.session_id}
        )
        monkeypatch.setattr(api.runner, "state", lambda: running)
        refused = api.client.delete(f"/api/sessions/{api.session_id}")
        assert (refused.status_code, refused.json()["detail"]) == (
            409,
            "the session is still running",
        )
        renamed = api.client.patch(f"/api/sessions/{api.session_id}", json={"name": "y"})
        assert (renamed.status_code, renamed.json()["detail"]) == (
            409,
            "the session is still running",
        )
        assert api.services.catalogue.folder(api.session_id) is not None
        dashboard = api.client.get(f"/api/sessions/{api.session_id}/dashboard").json()
        assert dashboard["pending"] == PENDING


class TestComments:
    """Comments on parts of a stored session: every change answers with all of them."""

    def path(self, api, *rest):
        return "/".join([f"/api/sessions/{api.session_id}/comments", *rest])

    def test_a_comment_replied_to_resolved_and_deleted(self, api):
        assert api.client.get(self.path(api)).json() == []
        new = {"start_s": 10.0, "end_s": 12.5, "tracks": ["signal-AF7"], "text": "Noisy."}
        (added,) = api.client.post(self.path(api), json=new).json()
        assert (added["start_s"], added["end_s"], added["tracks"]) == (10.0, 12.5, ["signal-AF7"])
        assert [(e["author"], e["text"]) for e in added["entries"]] == [(operator(), "Noisy.")]
        (replied,) = api.client.post(self.path(api, added["id"]), json={"text": "Yes."}).json()
        reply = replied["entries"][1]
        assert (reply["author"], reply["text"], added["resolved"]) == (operator(), "Yes.", False)
        (resolved,) = api.client.patch(self.path(api, added["id"]), json={"resolved": True}).json()
        assert resolved == replied | {"resolved": True}
        folder = api.folder / "sessions" / api.session_id
        assert (
            api.client.get(self.path(api)).json()
            == [resolved]
            == json.loads((folder / c.FILE_COMMENTS).read_text())
        )
        (opened,) = api.client.patch(self.path(api, added["id"]), json={"resolved": False}).json()
        assert opened == replied
        written = api.client.patch(self.path(api, added["id"], reply["id"]), json={"text": "No."})
        assert written.status_code == 405  # what is written stays as it was written
        (left,) = api.client.delete(self.path(api, added["id"], reply["id"])).json()
        assert left["entries"] == added["entries"]
        gone = api.client.delete(self.path(api, added["id"], added["entries"][0]["id"]))
        assert gone.json() == [] and api.client.get(self.path(api)).json() == []

    def test_what_is_not_there_is_not_found_and_what_cannot_be_is_said_why(self, api):
        (added,) = api.client.post(  # without tracks: over every track, as the app sends it
            self.path(api), json={"start_s": 1, "end_s": 2, "text": "A."}
        ).json()
        assert added["tracks"] is None
        missing = [
            api.client.post(self.path(api, "gone"), json={"text": "B."}),
            api.client.patch(self.path(api, "gone"), json={"resolved": True}),
            api.client.delete(self.path(api, added["id"], "gone")),
        ]
        assert [(m.status_code, m.json()["detail"]) for m in missing] == [
            (404, "no comment gone"), (404, "no comment gone"), (404, "no entry gone"),
        ]  # fmt: skip
        empty = api.client.post(self.path(api, added["id"]), json={"text": " "})
        assert empty.status_code == 422 and "at least 1 character" in str(empty.json()["detail"])
        backwards = api.client.post(self.path(api), json={"start_s": 2, "end_s": 1, "text": "C."})
        assert backwards.status_code == 422 and BACKWARDS in str(backwards.json()["detail"])
        (api.folder / "sessions" / api.session_id / c.FILE_COMMENTS).write_text("{")
        broken = api.client.get(self.path(api))
        assert (
            broken.status_code == 422 and "comments.json cannot be read" in broken.json()["detail"]
        )

    def test_a_comment_written_out_as_which_it_is_where_it_is_kept_and_where_its_part_lies(
        self, api
    ):
        folder = api.folder / "sessions" / api.session_id
        new = {"start_s": 10.0, "end_s": 12.5, "tracks": ["signal-AF7"], "text": "Noisy."}
        (added,) = api.client.post(self.path(api), json=new).json()
        answer = api.client.get(self.path(api, added["id"], "excerpt"))
        tracks = session_tracks(folder)
        part = json.loads(excerpt_of(folder, tracks, 10.0, 12.5, ["signal-AF7"]))
        kept = {"id": added["id"], "file": str((folder / c.FILE_COMMENTS).resolve())}
        assert (
            answer.json()["text"]
            == json.dumps({"comment": kept, **part}, indent=2, ensure_ascii=False) + "\n"
        )
        missing = api.client.get(self.path(api, "gone", "excerpt"))
        assert (missing.status_code, missing.json()["detail"]) == (404, "no comment gone")

    def test_the_comments_of_a_session_that_is_not_there(self, api):
        answer = api.client.get("/api/sessions/20200101-000000_x/comments")
        assert (answer.status_code, answer.json()["detail"]) == (
            404,
            "no session 20200101-000000_x",
        )


class TestNewSession:
    def test_the_form(self, api):
        form = api.client.get("/api/new-session").json()
        assert [source["id"] for source in form["sources"]] == ["dataset:synthetic"]
        assert form["name_hint"] == NAME_HINT

    def test_the_recordings_and_the_check_of_a_source(self, api):
        sources = api.client.get("/api/new-session").json()["sources"]
        assert {s["id"]: s["recordings"] for s in sources}["dataset:synthetic"] == ["short"]
        check = api.client.get(
            "/api/sources/dataset:synthetic/check", params={"recording": "short"}
        )
        assert check.json() == {"warning": None, "problem": None}

    def test_a_session_is_asked_for_once(self, api):
        request = {
            "song_id": SONG,
            "source_id": "dataset:synthetic",
            "recording": "short",
            "name": "S02",
            "output": SPEAKERS,
        }
        first = api.client.post("/api/run", json=request)
        assert first.status_code == 202
        assert first.json() == {"run": 1, "phase": "starting", "session_id": None, "problem": None}
        again = api.client.post("/api/run", json=request)
        assert (again.status_code, again.json()["detail"]) == (409, "a session is running")
        assert api.client.get("/api/run").json()["phase"] == "starting"
        assert api.client.post("/api/new-session/refresh").status_code == 409
        assert api.client.post("/api/run/stop").status_code == 204
        assert [action["type"] for action in api.activity.waiting] == ["STOP_REQUESTED"]

    @pytest.mark.parametrize("phase", ["running", "finishing"])
    def test_the_phase_of_a_run_is_told_as_it_is(self, api, phase):
        """As one of the phases the API declares, which are those the app knows."""
        api.runner._set(phase)
        assert RunState.model_validate(api.client.get("/api/run").json()).phase == phase

    def test_a_session_with_the_headset_is_asked_for_without_a_recording(self, api):
        """As the app asks: a value it does not have it leaves out."""
        api.client.post("/api/new-session/refresh")  # the headset found
        request = {
            "song_id": SONG,
            "source_id": "headset:Muse 2",
            "name": "live",
            "output": SPEAKERS,
        }
        assert api.client.post("/api/run", json=request).status_code == 202

    def test_while_a_session_runs_that_is_what_a_new_one_waits_for_whatever_else_goes_on(self, api):
        api.runner._set("running")
        api.runner._looking = True  # were the headset looked for meanwhile
        answer = api.client.post("/api/run", json=recording_request())
        assert (answer.status_code, answer.json()["detail"]) == (409, "a session is running")

    def test_while_the_last_session_is_finished_a_new_one_waits_for_it(self, api):
        api.runner._set("finishing")  # its recording stored, its metrics computed
        request = {
            "song_id": SONG,
            "source_id": "dataset:synthetic",
            "recording": "short",
            "name": "S02",
            "output": SPEAKERS,
        }
        for answer in (api.client.post("/api/run", json=request),
                       api.client.post("/api/new-session/refresh")):  # fmt: skip
            assert answer.status_code == 409
            assert answer.json()["detail"] == (
                "the last session is still being analysed: try again in a moment"
            )

    def test_a_request_that_cannot_run_says_why(self, api):
        request = {
            "song_id": SONG,
            "source_id": "dataset:synthetic",
            "recording": "short",
            "name": "a/b",
            "output": SPEAKERS,
        }
        response = api.client.post("/api/run", json=request)
        assert (response.status_code, response.json()["detail"]) == (422, NAME_HINT)
        assert api.client.get("/api/run").json()["run"] == 0

    def test_looking_for_the_headset(self, api):
        sources = api.client.post("/api/new-session/refresh").json()["sources"]
        assert [source["id"] for source in sources] == ["headset:Muse 2", "dataset:synthetic"]
        assert api.client.get("/api/new-session").json()["sources"] == sources

    def test_while_the_headset_is_looked_for_it_cannot_be_looked_for_or_used(self, api):
        api.client.post("/api/new-session/refresh")  # found
        api.runner._looking = True  # as while a look takes its seconds
        headset = {
            "song_id": SONG,
            "source_id": "headset:Muse 2",
            "recording": None,
            "name": "S02",
            "output": SPEAKERS,
        }
        for answer in (api.client.post("/api/new-session/refresh"),
                       api.client.post("/api/run", json=headset)):  # fmt: skip
            assert answer.status_code == 409
            assert (
                answer.json()["detail"] == "the headset is being looked for: try again in a moment"
            )
        recording = {
            "song_id": SONG,
            "source_id": "dataset:synthetic",
            "recording": "short",
            "name": "S02",
            "output": SPEAKERS,
        }
        assert api.client.post("/api/run", json=recording).status_code == 202


def recording_request(output=SPEAKERS):
    return {
        "song_id": SONG,
        "source_id": "dataset:synthetic",
        "recording": "short",
        "name": "S02",
        "output": output,
    }


class TestAudioOutput:
    """The music plays on the output asked for with the session: at first the system's."""

    def test_the_outputs_of_the_mac_and_the_one_the_system_plays_on(self, api):
        outputs = api.client.get("/api/audio-outputs").json()
        assert outputs["outputs"] == [{"id": TV, "title": TV}, {"id": SPEAKERS, "title": SPEAKERS}]
        hint = "Connect headphones or speakers and look again."  # as the form says it
        assert outputs["system"] == SPEAKERS and outputs["hint"] == hint

    def test_a_mac_that_plays_on_no_output(self, api):
        api.machine.audio, api.machine.outputs = None, []
        assert api.client.get("/api/audio-outputs").json()["system"] is None

    def test_an_output_that_is_not_connected_is_refused(self, api):
        answer = api.client.post("/api/run", json=recording_request("AirPods"))
        assert (answer.status_code, answer.json()["detail"]) == (422, "AirPods is not connected.")
        assert api.client.get("/api/run").json()["run"] == 0

    def test_an_output_put_away_after_it_was_chosen_starts_no_session(self, api):
        """Headphones chosen in the form, then put back in their case before Start."""
        api.machine.outputs = [api.machine.outputs[0]]  # the speakers the music plays on: gone
        answer = api.client.post("/api/run", json=recording_request(SPEAKERS))
        assert (answer.status_code, answer.json()["detail"]) == (
            422, f"{SPEAKERS} is not connected.",
        )  # fmt: skip
        assert api.client.get("/api/run").json()["run"] == 0


def added(api, path):
    """How adding the song in the recording at ``path`` ended, once it has."""
    assert api.client.post("/api/adding", json={"path": str(path)}).status_code == 200
    return followed(api, lambda adding: adding["ended"])


def followed(api, until):
    """How the song being added goes, once ``until`` holds of it."""
    while not until(adding := api.client.get("/api/adding").json()):
        time.sleep(LOOK_AGAIN_S)
    return adding


def listed(api, song_id):
    """The song ``song_id`` as the library lists it."""
    page = api.client.get("/api/songs", params={"offset": 0, "limit": 100}).json()
    return next(song for song in page["songs"] if song["id"] == song_id)


class TestSongs:
    """The library: songs listed a page at a time, played, described and deleted; a song is
    named in a draft, of a recording of this computer or of a song of the library."""

    def test_the_library_lists_its_songs_a_page_at_a_time(self, api):
        place_song(api.song.parent, "Another")
        page = api.client.get("/api/songs", params={"offset": 1, "limit": 5}).json()
        assert page["total"] == 2 and [song["id"] for song in page["songs"]] == [SONG]
        (song,) = page["songs"]
        assert song["cover"] is not None and song["length_s"] == SECONDS
        assert set(song) == {"id", "title", "artist", "length_s", "loudness", "stems", "cover"}
        shown = [(stem["title"], stem["track"]) for stem in song["stems"]]
        assert shown == [("Drums", 0), ("Bass", 1), ("Vocals", 3), ("Other", 2)]
        assert all(len(stem["loudness"]) == len(song["loudness"]) for stem in song["stems"])

    def test_a_song_goes_into_the_library_from_a_draft_of_a_recording(self, api, monkeypatch):
        synthetic_songs.separating(monkeypatch)
        ended = added(api, synthetic_songs.TAGGED)
        assert (ended["problem"], ended["done"]) == (None, 1.0)
        draft = ended["draft"]
        assert (draft["title"], draft["artist"]) == (synthetic_songs.TITLE, synthetic_songs.ARTIST)
        assert [stem["title"] for stem in draft["stems"]] == ["Drums", "Bass", "Vocals", "Other"]
        assert api.client.get(f"/api/drafts/{draft['id']}/cover").status_code == 200
        keep = f"/api/drafts/{draft['id']}/keep"
        kept = api.client.post(keep, json={"title": "Beat", "artist": "Nobody"}).json()
        assert (kept["id"], kept["artist"], kept["length_s"]) == ("Beat", "Nobody", SECONDS)
        assert listed(api, "Beat") == kept
        assert api.client.post(keep, json={"title": "Beat"}).status_code == 404  # it is gone

    def test_a_song_being_added_says_how_far_it_is_and_is_cancelled(self, api, monkeypatch):
        """Held after the first window of its separation, until it is cancelled."""
        none = api.client.get("/api/adding")
        assert (none.status_code, none.json()["detail"]) == (404, "no song is being added")
        held = synthetic_songs.held_after_first_window(lambda: True, LOOK_AGAIN_S)
        synthetic_songs.separating(monkeypatch, held)
        started = api.client.post("/api/adding", json={"path": str(synthetic_songs.TAGGED)})
        assert started.status_code == 200 and started.json()["ended"] is False
        assert started.json()["step"] == "Reading the recording…"  # as the app shows it
        going = followed(api, lambda adding: adding["done"] is not None)
        assert going["step"] == "Separating the stems…"
        assert 0 < going["done"] < 1 and going["seconds_left"] >= 0
        again = api.client.post("/api/adding", json={"path": str(synthetic_songs.TAGGED)})
        assert (again.status_code, again.json()["detail"]) == (
            409,
            "A song is being added already.",
        )  # as the operator reads it
        assert api.client.delete("/api/adding").status_code == 204  # at once
        cancelled = followed(api, lambda adding: adding["ended"])
        assert (cancelled["draft"], cancelled["problem"]) == (None, None)
        assert not any(api.machine.library.drafts.iterdir())

    def test_a_song_changes_in_a_draft_of_it(self, api, tmp_path):
        draft = api.client.post(f"/api/songs/{SONG}/draft").json()
        before = listed(api, SONG)
        picture = tmp_path / "front.jpg"
        picture.write_bytes(b"a picture")
        asked = {"title": "Tokyo", "artist": "", "picture": str(picture)}
        kept = api.client.post(f"/api/drafts/{draft['id']}/keep", json=asked)
        assert (kept.json()["title"], kept.json()["artist"]) == ("Tokyo", None)
        assert listed(api, SONG)["title"] == "Tokyo"
        assert listed(api, SONG)["cover"] not in (None, before["cover"])  # read anew by the app
        cover = api.client.get(f"/api/songs/{SONG}/cover")
        assert (cover.headers["content-type"], cover.content) == ("image/jpeg", b"a picture")

    def test_a_discarded_draft_is_gone(self, api):
        draft = api.client.post(f"/api/songs/{SONG}/draft").json()["id"]
        assert api.client.delete(f"/api/drafts/{draft}").status_code == 204
        assert api.client.delete(f"/api/drafts/{draft}").status_code == 404

    def test_what_cannot_be_drafted_or_kept_says_why(self, api, tmp_path):
        text = tmp_path / "notes.mp3"
        text.write_text("no song")
        refused = added(api, text)
        assert refused["draft"] is None and "notes.mp3 is not a song" in refused["problem"]
        draft = api.client.post(f"/api/songs/{SONG}/draft").json()["id"]
        untitled = api.client.post(f"/api/drafts/{draft}/keep", json={"title": " "})
        assert (untitled.status_code, untitled.json()["detail"]) == (422, "A song has a title.")

    @pytest.mark.parametrize("path", ["Jazz/sound", "Jazz/cover", "..%2Fsessions/sound"])
    def test_a_song_or_draft_that_is_not_there_is_not_found(self, api, path):
        assert api.client.get(f"/api/songs/{path}").status_code == 404
        assert api.client.get(f"/api/drafts/{path}").status_code == 404
        assert api.client.delete("/api/songs/Jazz").status_code == 404
        assert api.client.post("/api/songs/Jazz/draft").status_code == 404
        assert api.client.post("/api/drafts/Jazz/keep", json={"title": "A"}).status_code == 404
        # a song of the library is never changed where it is: only in a draft of it
        assert api.client.post(f"/api/drafts/{SONG}/keep", json={"title": "A"}).status_code == 404

    def test_a_song_plays_from_any_point_and_shows_its_picture_as_a_player_asks(self, api):
        bare = TestClient(api.client.app)
        sound = f"/api/songs/{SONG}/sound"
        assert bare.get(sound).status_code == 404
        part = bare.get(f"{sound}?token={TOKEN}", headers={"Range": "bytes=0-99"})
        assert part.status_code == 206 and part.headers["content-type"] == "audio/mp4"
        assert part.content == (api.song / AUDIO_FILE).read_bytes()[:100]
        for track, name in enumerate(STEMS):  # each stem by its place among them
            stem = bare.get(f"/api/songs/{SONG}/stems/{track}/sound?token={TOKEN}")
            assert stem.status_code == 200 and stem.headers["content-type"] == "audio/mp4"
            assert stem.content == stem_file(api.song, name).read_bytes()
        beyond = bare.get(f"/api/songs/{SONG}/stems/{len(STEMS)}/sound?token={TOKEN}")
        assert (beyond.status_code, beyond.json()["detail"]) == (
            404,
            f"the song has no stem {len(STEMS)}",
        )
        cover = bare.get(f"/api/songs/{SONG}/cover?token={TOKEN}")
        assert (cover.status_code, cover.headers["content-type"]) == (200, "image/png")
        assert cover.content == PICTURE.read_bytes()

    def test_a_song_without_a_picture_has_none(self, api):
        (api.song / "cover.png").unlink()
        assert api.client.get(f"/api/songs/{SONG}/cover").status_code == 404
        assert listed(api, SONG)["cover"] is None

    def test_a_deleted_song_is_gone_from_the_library_and_no_session_plays_it(self, api):
        assert api.client.delete(f"/api/songs/{SONG}").status_code == 204
        page = api.client.get("/api/songs", params={"offset": 0, "limit": 5}).json()
        assert page == {"total": 0, "songs": []}
        assert not api.song.exists()
        started = api.client.post("/api/run", json=recording_request(SPEAKERS))
        assert started.status_code == 422 and SONG in started.json()["detail"]
