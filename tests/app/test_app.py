"""The app (src/ui): its own tests, which Xcode builds and runs, pass. Its tests of the program
talk to the real program, run here on the stand-in computer over a session played for them
(tests/support/stand_in_program.py): this test starts it, and gives the tests of the app what it
printed and where its API answers, so that the app and the program cannot drift apart."""

import base64
import json
import os
import plistlib
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from adamus.app_link import READY
from adamus.server.api_models import Dashboard, RunState, SourceCheck
from tests.support import synthetic_songs
from tests.support.played_sessions import play_session
from tests.support.project_paths import ROOT
from tests.support.stand_in_program import COMPUTER_FILE, PACED
from tests.support.xcode_builds import one_build_at_a_time

PROTOCOL = [["REST", 20], ["FOCUS", 20], ["REST", 20], ["FREE", 0]]
# The longest one test of the app may take, whatever test is added: one stuck waiting ends there
# as a failure, and the others still run. A scenario of the window takes up to a minute and a half.
TEST_S = 180
# The longest a build and run of the tests of the app may take: room for the build, and for each
# scenario of the window to be stopped at TEST_S.
XCODE_S = 1800
READY_S = 120  # the longest the program may take to say where its API answers
STOP_S = 30  # the longest the program may take to end once its input closes
# Where Xcode keeps what it built, between runs, so that a run builds only what changed: out of
# the project, whose folder (Documents, say) macOS may guard, asking whether an app run from it
# may use it; tests that run on their own cannot wait for an answer.
BUILT = Path.home() / "Library" / "Caches" / "AdaMus" / "xcode-tests"
UNITS, WINDOW = "AdaMusTests", "AdaMusUITests"  # the targets of the tests of the app
# The app the tests start is called apart from the operator's (src/ui/AdaMus.xcodeproj adds this
# to its bundle identifier), so that it keeps defaults of its own: it neither reopens its windows
# where the operator left theirs nor moves theirs where the tests leave its own.
APART = ".tests"
OWN_DEFAULTS = f"ADAMUS_ID_SUFFIX={APART}"
PROJECT = ROOT / "src/ui/AdaMus.xcodeproj/project.pbxproj"
SHOWN_OUTPUT = 6000  # characters of the end of what xcodebuild printed, when it failed
PICTURE = ROOT / "src/ui/AdaMus/Assets.xcassets/AppIcon.appiconset/icon_32x32.png"


def xcode(action, target, environment=None, results=None):
    """An action of Xcode on the tests of ``target``; what they did into ``results``. Each test
    may take TEST_S at most; while the window is tested, the display stays awake, so that the
    screen does not lock under the tests. Past XCODE_S, Xcode is ended with all it started, so
    that nothing goes on driving the window."""
    kept = ["-resultBundlePath", str(results)] if results is not None else []
    limited = ["-test-timeouts-enabled", "YES", "-default-test-execution-time-allowance",
               str(TEST_S), "-maximum-test-execution-time-allowance", str(TEST_S)]  # fmt: skip
    awake = ["caffeinate", "-d"] if target.split("/")[0] == WINDOW else []
    with subprocess.Popen(
        [*awake, "xcodebuild", action, "-project", "src/ui/AdaMus.xcodeproj", "-scheme", "AdaMus",
         "-destination", "platform=macOS,arch=arm64", "-derivedDataPath", str(BUILT),
         f"-only-testing:{target}", "-quiet", OWN_DEFAULTS, *kept, *limited],
        cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
    ) as running:  # fmt: skip
        try:
            printed, complained = running.communicate(timeout=XCODE_S)
        except subprocess.TimeoutExpired:
            os.killpg(running.pid, signal.SIGKILL)
            raise
    return subprocess.CompletedProcess(running.args, running.returncode, printed, complained)


def app_of_the_tests():
    """The bundle identifier of the app the tests start."""
    found = re.search(
        r'PRODUCT_BUNDLE_IDENTIFIER = "(.+)\$\(ADAMUS_ID_SUFFIX\)"', PROJECT.read_text()
    )
    assert found is not None, "the identifier of the app, which the tests' own is made from"
    return found[1] + APART


def open_panel_in(folder):
    """The open panel of the app the tests start opens in ``folder``, as if it had been left
    there: macOS keeps where an app's panel was left among the app's defaults, as a bookmark of
    the folder."""
    script = (
        "ObjC.import('Foundation'); "
        f"$.NSURL.fileURLWithPath({json.dumps(str(folder))})"
        ".bookmarkDataWithOptionsIncludingResourceValuesForKeysRelativeToURLError(0, $(), $(), $())"
        ".base64EncodedStringWithOptions(0).js"
    )
    made = subprocess.run(
        ["osascript", "-l", "JavaScript", "-e", script], capture_output=True, text=True, check=True
    )
    bookmark = base64.b64decode(made.stdout.strip()).hex()
    subprocess.run(
        ["defaults", "write", app_of_the_tests(), "NSOSPLastRootDirectory", "-data", bookmark],
        check=True,
    )


def screen_locked():
    """Whether the screen of the Mac is locked: no window can be clicked then."""
    shown = subprocess.run(["ioreg", "-n", "Root", "-d1", "-a"], capture_output=True, check=True)
    return bool(plistlib.loads(shown.stdout).get("IOConsoleLocked", False))


def counted(results):
    """How many of the tests in ``results`` passed, failed and were skipped: a test that finds
    nothing to test skips itself, and Xcode counts a run of skipped tests as one that passed."""
    summary = json.loads(subprocess.run(
        ["xcrun", "xcresulttool", "get", "test-results", "summary", "--path", str(results)],
        capture_output=True, text=True, check=True,
    ).stdout)  # fmt: skip
    return summary["passedTests"], summary["failedTests"], summary["skippedTests"]


def lines_into(output, said):
    """Every line of ``output`` into ``said``, then an empty one at its end, where it is closed."""
    with output:
        for line in output:
            said.put(line)
    said.put("")


def started_program(folder, *options):
    """The program of the tests, and every line it printed until its API answers: within
    READY_S, so that a program that never says it fails the test, not hangs it."""
    program = subprocess.Popen(
        [sys.executable, "-m", "tests.support.stand_in_program", str(folder), *options], cwd=ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )  # fmt: skip
    output = program.stdout
    assert output is not None
    said: queue.Queue[str] = queue.Queue()
    threading.Thread(target=lines_into, args=(output, said), daemon=True).start()
    deadline = time.monotonic() + READY_S
    printed: list[str] = []
    while not printed or READY not in printed[-1]:  # it says where its API answers once ready
        try:
            line = said.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty:
            program.kill()
            program.wait()
            message = f"the program said nothing more within {READY_S} s: {printed}"
            raise AssertionError(message) from None
        assert line, f"the program ended before it was ready: {printed}"
        printed.append(line)
    return program, printed


def rare_answers():
    """Answers the program gives only now and then, each optional value of them set to its own
    name: the app must read every one under the name the program gives it."""
    return json.dumps({
        "dashboard": Dashboard(
            name="name", problem="problem", pending="pending", summary=[], failures=["failure"],
            caution="caution",
            highlights=[], song=None, sections=[],
        ).model_dump(mode="json"),
        "source_check": SourceCheck(warning="warning", problem="problem").model_dump(mode="json"),
        "run_state": RunState(
            run=1, phase="idle", session_id="session_id", problem="problem"
        ).model_dump(mode="json"),
    })  # fmt: skip


def run_on_a_program(folder, target, *options, given=None):
    """Run the Swift tests of ``target`` against a program of their own over ``folder``: they
    get what it printed, where its API answers, where its stand-in computer does, and ``given``.
    Whether they passed, how many passed, failed and were skipped, and how the program ended once
    its input closed, as the end of the app closes it."""
    results = folder / f"{target}.xcresult"
    program, printed = started_program(folder, *options)
    try:
        ready = json.loads(printed[-1])[READY]
        told = {
            "MESSAGES": "".join(printed), "ADDRESS": ready["address"], "TOKEN": ready["token"],
            "COMPUTER": (folder / COMPUTER_FILE).read_text(), **(given or {}),
        }  # fmt: skip
        environment = {
            **os.environ, **{f"TEST_RUNNER_ADAMUS_{name}": value for name, value in told.items()}
        }  # fmt: skip
        with one_build_at_a_time():  # the build only: the tests that follow build nothing
            done = xcode("build-for-testing", target)
        if done.returncode == 0:
            done = xcode("test-without-building", target, environment, results)
    finally:
        assert program.stdin is not None
        program.stdin.close()
        ended = program.wait(STOP_S)
    return done, counted(results) if results.exists() else None, ended


def test_the_tests_of_the_app_pass(tmp_path):
    """Without the app: the tests compile its code, so that no window opens."""
    folder = tmp_path / "run"
    play_session(folder, "morning_focus", PROTOCOL, recording="short")
    done, counts, ended = run_on_a_program(folder, UNITS, given={"ANSWERS": rare_answers()})
    assert done.returncode == 0, (done.stdout + done.stderr)[-SHOWN_OUTPUT:]
    assert counts is not None and counts[0] > 0 and counts[1:] == (0, 0), counts  # none skipped
    assert ended == 0


def test_the_apps_of_the_tests_are_built_out_of_the_project():
    """macOS guards folders such as Documents, where the project may lie: an app run from there
    would be asked about it, and tests that run on their own cannot answer."""
    assert not BUILT.is_relative_to(ROOT) and not BUILT.is_relative_to(Path.home() / "Documents")


@pytest.mark.window
def test_the_window_does_what_the_operator_asks(tmp_path):
    """The window used as a person would, with the mouse and the keyboard: the app started by
    the tests of the window (src/ui/AdaMusUITests), on a program whose sessions with the headset
    take seconds, to be stopped by hand. They are told the folder it runs in, which they change
    as the computer of an operator would change, and the files the operator picks."""
    assert not screen_locked(), "the screen is locked: the window can be tested only on an open one"
    folder = tmp_path / "run"
    play_session(folder, "morning_focus", PROTOCOL, recording="short")
    files = tmp_path / "files"  # what the operator picks in the open panel, out of Documents
    files.mkdir()
    shutil.copyfile(synthetic_songs.TAGGED, files / synthetic_songs.TAGGED.name)
    shutil.copyfile(PICTURE, files / "cover.png")
    (files / "broken.mp3").write_text("not a song")  # named as a sound, which it is not
    names = [path.name for path in files.iterdir()]
    assert len({name[0] for name in names}) == len(names), "each picked by its first letter"
    open_panel_in(files)
    given = {"FILES": str(files.resolve())}
    done, counts, ended = run_on_a_program(folder, WINDOW, PACED, given=given)
    assert done.returncode == 0, (done.stdout + done.stderr)[-SHOWN_OUTPUT:]
    assert counts is not None and counts[0] > 0 and counts[1:] == (0, 0), counts  # none skipped
    assert ended == 0
