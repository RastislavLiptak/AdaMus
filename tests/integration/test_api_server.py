"""server.api_server: the server on a free local port, its token, the sessions it runs."""

import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest
import uvicorn

from adamus import constants as c
from adamus.activity_log import ActivityLog
from adamus.errors import AdamusError
from adamus.server import api_server
from adamus.server.api import TOKEN_HEADER
from adamus.server.api_server import ApiServer
from adamus.song_library import SEPARATING, Library
from tests.support.project_paths import ROOT
from tests.support.stand_in_machine import StandInMachine
from tests.support.stand_in_preflight import Checked


class Server:
    """An API server over an empty stand-in machine; ``gone`` is the app's end."""

    def __init__(self, folder):
        (folder / "data").mkdir(parents=True)
        self.gone = threading.Event()
        machine = StandInMachine(folder / "sessions", folder / "data")
        self.api = ApiServer(Checked(), machine, ActivityLog(), self.gone.is_set)


@pytest.fixture
def server(tmp_path):
    opened = Server(tmp_path)
    yield opened
    opened.api.close()


LOOK_S = 0.001  # how often a song being added looks whether it is cancelled
WINDING_UP_S = 0.5  # how long a cancelled song takes to end where it can
START_S = 0.05  # the time a server that never starts is given in a test
ENDS_S = 30  # the longest a program that opened a server may take to end
# A program that opens the API in the folder it is given, and ends without closing it. It
# imports the program as this process found it (the changed copy a mutation test puts in front
# of it, or the one installed).
OPENS_THEN_ENDS = """
import sys
from pathlib import Path
from adamus.activity_log import ActivityLog
from adamus.server.api_server import ApiServer
from tests.support.stand_in_machine import StandInMachine
from tests.support.stand_in_preflight import Checked
folder = Path(sys.argv[1])
machine = StandInMachine(folder / "sessions", folder / "data")
ApiServer(Checked(), machine, ActivityLog(), lambda: True).open()
"""


def get(url, token=None):
    request = urllib.request.Request(url, headers={TOKEN_HEADER: token} if token else {})
    with urllib.request.urlopen(request) as response:
        return response.read().decode()


def post(url, token, sent):
    headers = {TOKEN_HEADER: token, "Content-Type": "application/json"}
    request = urllib.request.Request(url, json.dumps(sent).encode(), headers, method="POST")
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def test_the_api_answers_on_a_local_port_to_calls_with_its_token(server):
    address, token = server.api.open()
    assert address.startswith("http://127.0.0.1:")
    page = json.loads(get(address + "/api/sessions?offset=0&limit=5", token))
    assert page == {"total": 0, "sessions": []}
    with pytest.raises(urllib.error.HTTPError) as refused:
        get(address + "/api/sessions?offset=0&limit=5")
    refused.value.close()  # the answer it holds


def test_every_server_has_a_token_of_its_own(tmp_path):
    first, second = Server(tmp_path / "1"), Server(tmp_path / "2")
    try:
        assert first.api.open()[1] != second.api.open()[1]
    finally:
        first.api.close()
        second.api.close()


def test_the_sessions_are_run_until_the_app_has_gone(server):
    server.api.open()
    server.gone.set()
    server.api.serve()  # returns at once


def test_closing_stops_the_server_at_once(server):
    before = set(threading.enumerate())
    address, token = server.api.open()
    began = time.monotonic()
    server.api.close()
    assert time.monotonic() - began < c.STOP_WAIT_S  # told to stop, not waited out
    assert set(threading.enumerate()) <= before  # the thread it answered in has ended
    with pytest.raises(urllib.error.URLError):
        get(address + "/api/run", token)


def test_a_program_that_ends_without_closing_its_server_is_not_held_by_it(tmp_path):
    """As one that fails on its way: the server answers in a thread that ends with it."""
    (tmp_path / "data").mkdir()
    subprocess.run(
        [sys.executable, "-c", OPENS_THEN_ENDS, str(tmp_path)], cwd=ROOT, check=True,
        timeout=ENDS_S,
    )  # fmt: skip


def test_closing_cancels_a_song_being_added_and_waits_until_it_has_ended(server, monkeypatch):
    """A song cut off in the GPU as the program ends would leave its separation half done."""
    separating, ended = threading.Event(), threading.Event()

    def separated_until_cancelled(library, path, told):
        try:
            separating.set()
            for _ in range(round(2 * c.STOP_WAIT_S / LOOK_S)):  # until it is cancelled
                told.step(SEPARATING)
                time.sleep(LOOK_S)
        finally:
            time.sleep(WINDING_UP_S)  # it ends where it can
            ended.set()
        raise AdamusError("the song was never cancelled")

    monkeypatch.setattr(Library, "draft", separated_until_cancelled)
    address, token = server.api.open()
    post(address + "/api/adding", token, {"path": "song.m4a"})
    assert separating.wait(c.STOP_WAIT_S)
    server.api.close()
    assert ended.is_set()


def test_a_server_never_opened_is_closed_without_ado(server):
    server.api.close()


def test_a_server_that_does_not_start_in_time_is_reported_and_its_port_released(
    server, monkeypatch
):
    handed: list[socket.socket] = []  # the port it was to answer on

    class NeverStarts:
        started = False

        def __init__(self, config):
            self.should_exit = False

        def run(self, sockets):
            handed.extend(sockets)

    monkeypatch.setattr(uvicorn, "Server", NeverStarts)
    monkeypatch.setattr(api_server, "SERVER_START_S", START_S)
    with pytest.raises(AdamusError) as failed:
        server.api.open()
    assert str(failed.value) == f"the server of the API did not start within {START_S} s"
    (listening,) = handed
    server.api.close()
    assert listening.fileno() == -1  # closed
