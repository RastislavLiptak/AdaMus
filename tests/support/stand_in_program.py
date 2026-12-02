"""The program as the app runs it, on the stand-in computer of the tests: what the tests of the
app (src/ui) start in its place, so that they talk to the real program and its real API.

    python -m tests.support.stand_in_program <folder> [paced]

It runs in ``folder``, over the sessions and the data a test put there, with the configuration
of the repository, the focus models of the tests and a song in its library, unless the test put
one there; its music is a stand-in that plays nothing; its headset is the stand-in one, which is
on; a recording added to its library is separated into the stems of the synthetic song
(synthetic_songs.separated), as the model would separate it, without the wait, unless the
machine holds it after its first window (separation_held), so that a test sees it under way and
can cancel it. Paced, a session with the headset takes seconds of real time, so that a person,
or a test acting as one, can stop it, while one over a recording runs as fast as it can. It
speaks to the app as the program does (app_link.py) and ends when its input closes.

The tests of the window change the computer under it as it runs, as an operator's computer
changes, through COMPUTER, which answers at the address it writes into COMPUTER_FILE: they may
read the folder, but not change it, nor anything else, as macOS keeps them in a sandbox.
"""

import json
import os
import shutil
import sys
import threading
from collections.abc import Callable
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from adamus import constants as c
from adamus import song_library
from adamus.app_link import AppMessages, messages_only_on_output
from adamus.config import read_yaml, write_yaml
from adamus.main import Program
from tests.support.project_paths import CONFIG_FILE
from tests.support.stand_in_machine import StandInMachine, place_focus_model
from tests.support.stand_in_songs import SONG, place_song
from tests.support.synthetic_songs import held_after_first_window

PACED = "paced"
BY_HAND_POLL_S = 0.025  # of real time per poll, paced: a session with the headset takes ~30 s
COMPUTER_FILE = "computer.address"  # in the folder it runs in
ASIDE = ".aside"  # after the name of a folder put aside
PROGRAM = Path(".venv", "bin", "adamus")  # in a project folder, as the app runs it
UNREADABLE, READ_ONLY, OPEN = 0o000, 0o555, 0o755  # what may be done in a folder


def folders(name: str) -> list[Path]:
    """The folder ``name`` and every folder in it."""
    return [Path(name), *(path for path in Path(name).rglob("*") if path.is_dir())]


class Computer(BaseHTTPRequestHandler):
    """The stand-in computer as the tests of the window change it, every change of the machine
    and of the folders undone, the last first, by DELETE /, which a test asks at its start and
    its end:

    - PUT /machine {name: value}: what the machine has, as StandInMachine names it (its audio
      outputs, the headsets on, what its music says when it fails);
    - PUT /unreadable/<folder>: a folder of the program, which it cannot read;
    - PUT /readonly/<folder>: a folder of the program in which nothing can be changed, nor
      deleted, as no folder in it can;
    - PUT /aside/<folder>: a folder of the program put aside, as if it were not there;
    - PUT /programs/<name>, the body a script: a project folder whose program is the script,
      answered with where it is, for a test to see how the app starts a program;
    - PUT /files/<path>: an empty file, which such a program may wait for.
    """

    machine: StandInMachine
    undo: list[Callable[[], None]] = []  # of the changes made, in turn

    def do_PUT(self) -> None:  # noqa: N802 - the name http.server calls
        kind, _, name = self.path.lstrip("/").partition("/")
        said = b""
        if kind == "machine":
            for key, value in json.loads(self.body()).items():
                was = getattr(self.machine, key)
                setattr(self.machine, key, value)
                self.undo.append(partial(setattr, self.machine, key, was))
        elif kind in ("unreadable", "readonly"):
            changed = [Path(name)] if kind == "unreadable" else folders(name)
            for folder in changed:
                folder.chmod(UNREADABLE if kind == "unreadable" else READ_ONLY)
                self.undo.append(partial(folder.chmod, OPEN))
        elif kind == "aside":
            Path(name).rename(name + ASIDE)
            self.undo.append(partial(self.put_back, name))
        elif kind == "programs":
            program = Path(kind, name, PROGRAM)
            program.parent.mkdir(parents=True, exist_ok=True)
            program.write_bytes(self.body())
            program.chmod(OPEN)
            said = str(Path(kind, name).resolve()).encode()
        elif kind == "files":
            Path(name).touch()
        else:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self.answer(said)

    def do_DELETE(self) -> None:  # noqa: N802 - the name http.server calls
        """Each change undone once, the last first, all of them even when one cannot be."""
        undone, self.undo[:] = list(reversed(self.undo)), []
        failed = []
        for undo in undone:
            try:
                undo()
            except OSError as problem:
                failed.append(str(problem))
        if failed:
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "; ".join(failed))
            return
        self.answer(b"")

    @staticmethod
    def put_back(name: str) -> None:
        shutil.rmtree(name, ignore_errors=True)  # what the program made in its place meanwhile
        Path(name + ASIDE).rename(name)

    def body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def answer(self, said: bytes) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Length", str(len(said)))
        self.end_headers()
        self.wfile.write(said)

    def log_message(self, format: str, *args: Any) -> None:  # no message to the app, nor its own
        pass


def serve(machine: StandInMachine) -> None:
    """The stand-in computer answers the tests, at the address it writes into COMPUTER_FILE."""
    Computer.machine = machine
    server = ThreadingHTTPServer(("127.0.0.1", 0), Computer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    Path(COMPUTER_FILE).write_text(f"http://{host}:{port}")


def main() -> int:
    folder = Path(sys.argv[1])
    raw = read_yaml(CONFIG_FILE)
    os.chdir(folder)
    if not (c.LIBRARY_DIR / SONG).is_dir():
        place_song(c.LIBRARY_DIR, pictured=True)
    place_focus_model(Path())
    write_yaml(raw, Path("config.yaml"))
    machine = StandInMachine(Path("sessions"), Path("data"))
    # for as long as it runs; held as the machine holds it
    song_library.stems_of = held_after_first_window(lambda: machine.separation_held, BY_HAND_POLL_S)
    machine.paced = sys.argv[2:] == [PACED]
    machine.poll_takes_s = BY_HAND_POLL_S
    serve(machine)
    messages = AppMessages(messages_only_on_output())
    return Program(Path("config.yaml"), machine, messages, sys.stdin).run()


if __name__ == "__main__":
    sys.exit(main())
