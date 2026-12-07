"""Mutation testing: does some test fail when the program is changed a little?

    python scripts/mutation_testing.py                        # the whole program
    python scripts/mutation_testing.py src/adamus/config.py   # only the named Python files

A mutant is one small change of one source file: a comparison turned around,
a number increased, a call left out. The tests that run the changed line are
run against the mutant. When they all pass, the mutant survived: no test
checks what that line does.

Every run tests every mutant: nothing an earlier run found is taken for still
holding.

How a run stays correct and quiet:
- The repository is never changed. Every worker tests a private copy of the
  source folder, put in front of the installed one on the import path.
- The tests of a mutant may delete more than their own files (once, all the
  copies of the source folder went): each copy is compared with the source
  folder before and after each mutant, and made anew when it changed; the
  mutant whose tests changed it is named and tested again.
- Every mutant is tested by a fresh Python process. A process that crashes
  ends with an exit code instead of a crash report of the operating system.
- A process that takes too long, or more memory than MEMORY_GROWTH times what
  its tests take unchanged, is stopped: a mutant may turn a loop into an
  endless one, or a small array into a huge one, and the computer must stay
  usable meanwhile. Such a mutant counts as caught, and is listed as TIMEOUT
  or TOO_LARGE to be looked at. What each test file takes is measured before
  the first mutant, each file run alone and unchanged, as against a mutant;
  each must pass so, or a mutant whose tests fail anyway would count as
  caught. Like the program, the tool runs on macOS: it reads the memory of a
  process from the system's libproc. It also runs on Linux, as on a computing
  cluster, where /proc tells the memory.
- A mutant inside a function is tested by the tests that run its line. A line
  a fixture shared by several tests runs as it is set up (of a module, of the
  session) is run by every test that uses it: each of them may check what it
  made, though only the first sets it up.
- A mutant in code that runs when a module is imported changes what the names
  it binds hold (a constant, the default of an argument, an attribute of a
  class): it is tested first by the tests that run the lines that use those
  names, or the names they are handed on to at import (a constant made of
  others, the default of an argument), then by every test of the test files
  that name them. One that binds no name, or whose names no test uses, is
  tested by every test file, each in a process of its own: all the tests in
  one process would take more memory than any file alone.

Not mutated: this tool (its tests run whole mutation runs, minutes for one mutant), and the
app (src/ui), which its own tests check.
"""

import argparse
import ast
import ctypes
import dataclasses
import hashlib
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from adamus import parallel

RUN_TESTS = "--run-tests"  # internal: this process runs pytest against one mutant
PYTEST_OPTIONS = [
    "-q", "-x", "-p", "no:cacheprovider",
    "-p", "no:faulthandler",  # crashes are dealt with by run_tests_quietly
    "--numprocesses=0",  # the mutants run side by side, their tests one by one
]  # fmt: skip
CRASH_SIGNALS = ("SIGSEGV", "SIGBUS", "SIGABRT", "SIGILL", "SIGFPE", "SIGTRAP")
NO_TESTS_COLLECTED = 5  # exit code of pytest
TEMPORARY = "temporary"  # the folder of the temporary files of the tests, in the work folder
RUNS = "runs"  # the folder of the temporary folders of pytest, one for each worker, in it too
TIMES_FILE = "MUTATION_TEST_TIMES"  # the variable naming where a run writes how long each test took
# and which shared fixtures each test uses (FIXTURES, a property pytest hands on with the test)
FIXTURES = "mutation_shared_fixtures"
# A context of coverage that names a shared fixture as it is set up, not a test: "fixture:<id>".
FIXTURE = "fixture:"
FUNCTION_SCOPE = "function"  # a fixture of this scope is set up for each test, by that test
# A process a test starts (a program, a pool of workers) is measured too, as run by that test:
# the variable naming the configuration of coverage for such processes, and the one naming the
# test that runs, which that configuration reads when a process starts.
CHILD_COVERAGE, RUNNING_TEST = "MUTATION_CHILD_COVERAGE", "MUTATION_RUNNING_TEST"
KILLED, SURVIVED, TIMEOUT, NOT_RUN = "killed", "survived", "timeout", "no test runs this line"
TOO_LARGE = "too large"
CHANGED_COPY = "The tests changed the source folder they ran in"  # said of a mutant, as it is
# A test process of one mutant may take this many times the memory its test files take
# unchanged, alone (measured before the first mutant), so that only a mutant that grows is stopped.
MEMORY_GROWTH = 2
TEST_MEMORY = parallel.GIGABYTE  # a process of the tests, as tests/conftest.py plans its workers
TIME_MARGIN_S = 60  # a mutant may take twice as long as the tests, and this much more
NOTES = {
    SURVIVED: "",
    NOT_RUN: "  (not tested)",
    TIMEOUT: "  (stopped: took too long)",
    TOO_LARGE: "  (stopped: too much memory)",
}  # the mutants listed: those no test caught, and those that were stopped
WATCH_S = 0.1  # how often a test process is looked at
KILOBYTE = 1024  # as /proc counts memory
SHOWN_OUTPUT = 3000  # characters of the end of what failing tests printed
UUID_BYTES = 16  # of struct rusage_info_v0
RUSAGE_INFO_V0 = 0  # the flavour of proc_pid_rusage below

Edit = Callable[[ast.AST], None]  # changes a node in place
Change = tuple[str, Edit]  # what changes, and the edit that does it
Counterparts = dict[type[ast.AST], type[ast.AST]]  # an operator and what it is replaced by

COMPARISONS: Counterparts = {
    ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq, ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In,
}  # fmt: skip
ARITHMETIC: Counterparts = {
    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult,
    ast.FloorDiv: ast.Div, ast.Mod: ast.Mult,
}  # fmt: skip
LOGIC: Counterparts = {ast.And: ast.Or, ast.Or: ast.And}
SYMBOLS: dict[type[ast.AST], str] = {
    ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
    ast.Is: "is", ast.IsNot: "is not", ast.In: "in", ast.NotIn: "not in", ast.Add: "+",
    ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%",
    ast.And: "and", ast.Or: "or",
}  # fmt: skip


@dataclass(frozen=True)
class Project:
    """What is mutated and what tests it."""

    root: Path  # tests are run from here
    source: Path  # the folder on the import path that holds the package
    package: str  # name of the package inside ``source``
    tests: tuple[str, ...]  # test paths, relative to ``root``


@dataclass(frozen=True)
class Mutant:
    file: Path  # relative to the source folder
    lines: range  # the lines of the statement that was changed
    line: int  # the line of what was changed
    change: str  # e.g. "< became <="
    text: str  # the whole file with the change made
    runs_at_import: bool  # not inside a function: it runs when the module is imported
    names: tuple[str, ...] = ()  # what it changes, when it runs at import: _names_at_import
    code: str = ""  # the text of its line in the file, without the spaces around it


ADAMUS = Project(
    root=Path(__file__).resolve().parents[1],
    source=Path(__file__).resolve().parents[1] / "src",
    package="adamus",
    # Not the tests in real time, of the app or over the training data: each mutant runs the
    # tests in workers side by side, where one of those would take minutes, or gigabytes.
    tests=("tests/unit", "tests/integration", "tests/reference_values", "tests/project"),
)


# --- Making mutants -----------------------------------------------------------


def _is_logging(node: ast.AST) -> bool:
    function = getattr(node, "func", None)
    return (
        isinstance(function, ast.Attribute)
        and isinstance(function.value, ast.Name)
        and function.value.id == "log"
    )


def _places(tree: ast.Module) -> dict[int, tuple[ast.stmt, bool]]:
    """For every node worth mutating: its statement, and whether it lies inside a function.

    Left out is what nobody is meant to test: docstrings, type annotations,
    decorators, assertions, log messages and the names of text encodings.
    """
    places: dict[int, tuple[ast.stmt, bool]] = {}
    pending: list[tuple[ast.AST, ast.stmt | None, bool]] = [(tree, None, False)]
    while True:  # until the whole tree has been visited
        if not pending:
            return places
        node, statement, in_function = pending.pop()
        if isinstance(node, ast.stmt):
            statement = node
        if statement is not None:
            places[id(node)] = (statement, in_function)
        is_docstring = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        logs = _is_logging(node) or (isinstance(node, ast.Expr) and _is_logging(node.value))
        if isinstance(node, ast.Assert) or is_docstring or logs:
            del places[id(node)]
            continue
        for field, value in ast.iter_fields(node):
            if field in ("annotation", "returns", "decorator_list"):
                continue
            inside = in_function or (
                isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda)
                and field == "body"
            )
            for child in value if isinstance(value, list) else [value]:
                is_encoding = isinstance(node, ast.keyword) and node.arg == "encoding"
                if isinstance(child, ast.AST) and not is_encoding:
                    pending.append((child, statement, inside))


def _names_at_import(tree: ast.Module) -> dict[int, tuple[str, ...]]:
    """For every statement that runs when its module is imported: the names it binds, and
    those of the classes it is in. A mutant there changes what those names hold."""
    found: dict[int, tuple[str, ...]] = {}
    pending = [(statement, ()) for statement in tree.body]
    while True:  # until every statement outside the functions has been visited
        if not pending:
            return found
        statement, classes = pending.pop()
        found[id(statement)] = (*sorted(_bound(statement)), *classes)
        if isinstance(statement, ast.ClassDef):
            pending += [(inner, (*classes, statement.name)) for inner in statement.body]
        elif not isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            pending += [(inner, classes) for inner in _inner(statement)]


def _inner(statement: ast.stmt) -> list[ast.stmt]:
    """The statements in the blocks of an if, for, while, with or try."""
    blocks = [getattr(statement, field, []) for field in ("body", "orelse", "finalbody")]
    blocks += [handler.body for handler in getattr(statement, "handlers", [])]
    return [inner for block in blocks for inner in block]


def _bound(statement: ast.stmt) -> set[str]:
    """The names a statement binds in the module or class it is in, also in its blocks."""
    names: set[str] = set()
    pending = [statement]
    while True:  # until the statement and those in its blocks have been looked at
        if not pending:
            return names
        bound = pending.pop()
        if isinstance(bound, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(bound.name)
            continue
        if isinstance(bound, ast.Import | ast.ImportFrom):
            names |= {(alias.asname or alias.name).split(".")[0] for alias in bound.names}
        targets: list[ast.expr] = []
        if isinstance(bound, ast.Assign):
            targets = bound.targets
        elif isinstance(bound, ast.AnnAssign | ast.AugAssign | ast.For):
            targets = [bound.target]
        names |= {node.id for target in targets for node in ast.walk(target)
                  if isinstance(node, ast.Name)}  # fmt: skip
        pending += _inner(bound)


def _set(field: str, make: Callable[[Any], Any]) -> Edit:
    """An edit that replaces one field of a node by something made from its old value."""
    return lambda node: setattr(node, field, make(getattr(node, field)))


def _swapped(node: ast.AST, field: str, index: int | None, table: Counterparts) -> list[Change]:
    """Replace the operator in ``field`` (or in its item ``index``) by its counterpart."""
    old = getattr(node, field) if index is None else getattr(node, field)[index]
    if type(old) not in table:
        return []
    new = table[type(old)]

    def edit(node: ast.AST) -> None:
        if index is None:
            setattr(node, field, new())
        else:
            getattr(node, field)[index] = new()

    return [(f"{SYMBOLS[type(old)]} became {SYMBOLS[new]}", edit)]


def _constant_changes(value: object) -> list[Change]:
    if isinstance(value, bool):
        return [(f"{value} became {not value}", _set("value", lambda old: not old))]
    if isinstance(value, int | float):
        return [(f"{value} became {value + 1}", _set("value", lambda old: old + 1))]
    if isinstance(value, str):
        return [(f"text {value!r} changed", _set("value", lambda old: old + "~"))]
    return []


def _changes(node: ast.AST) -> list[Change]:
    """The mutations of one node: what changes, and the edit that makes the change."""
    changes: list[Change] = []
    if isinstance(node, ast.Compare):
        for index in range(len(node.ops)):
            changes += _swapped(node, "ops", index, COMPARISONS)
    elif isinstance(node, ast.BinOp):
        changes = _swapped(node, "op", None, ARITHMETIC)
    elif isinstance(node, ast.BoolOp):
        changes = _swapped(node, "op", None, LOGIC)
    elif isinstance(node, ast.If | ast.While | ast.IfExp):
        changes = [("condition negated", _set("test", lambda test: ast.UnaryOp(ast.Not(), test)))]
    elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call | ast.Await):
        changes = [("call left out", _set("value", lambda _: ast.Constant(None)))]
    elif isinstance(node, ast.Return) and not _gives_none(node):
        changes = [("returns None", _set("value", lambda _: ast.Constant(None)))]
    elif isinstance(node, ast.Constant):
        changes = _constant_changes(node.value)
    return changes


def _gives_none(node: ast.Return) -> bool:
    """A bare return or "return None": returning None instead would change nothing."""
    return node.value is None or (isinstance(node.value, ast.Constant) and node.value.value is None)


def mutants_of(path: Path, source: Path) -> list[Mutant]:
    """Every mutant of one source file."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tree = ast.parse(text)
    places = _places(tree)
    names = _names_at_import(tree)
    mutants = []
    for position, node in enumerate(ast.walk(tree)):
        if id(node) not in places:
            continue
        statement, in_function = places[id(node)]
        line = getattr(node, "lineno", statement.lineno)
        for number, (name, _) in enumerate(_changes(node)):
            copy = ast.parse(text)  # a fresh tree: its nodes come in the same order
            target = list(ast.walk(copy))[position]
            _changes(target)[number][1](target)
            assert statement.end_lineno is not None
            mutants.append(
                Mutant(
                    file=path.relative_to(source),
                    lines=range(statement.lineno, statement.end_lineno + 1),
                    line=line,
                    change=name,
                    text=ast.unparse(ast.fix_missing_locations(copy)),
                    runs_at_import=not in_function,
                    names=() if in_function else names.get(id(statement), ()),
                    code=lines[line - 1].strip(),
                )
            )
    return mutants


# --- Running tests ------------------------------------------------------------


def pytest_runtest_setup(item: Any) -> None:
    """A hook of pytest, loaded by the run that measures which tests run which line: the
    processes the test starts are measured as run by it, and the shared fixtures it uses are
    handed on with its reports (_TestRecord)."""
    if CHILD_COVERAGE in os.environ:
        os.environ[RUNNING_TEST] = item.nodeid
        os.environ["COVERAGE_PROCESS_START"] = os.environ[CHILD_COVERAGE]
        definitions = item._fixtureinfo.name2fixturedefs  # pytest tells it no other way
        shared = {
            fixture_of(definition)
            for name in item.fixturenames
            for definition in definitions.get(name, ())
            if definition.scope != FUNCTION_SCOPE
        }
        item.user_properties.append((FIXTURES, sorted(shared)))


def fixture_of(definition: Any) -> str:
    """The context of coverage a shared fixture is set up in."""
    return f"{FIXTURE}{definition.baseid}::{definition.argname}"


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef: Any) -> Any:
    """A hook of pytest, loaded by the run that measures which tests run which line: what a
    shared fixture runs as it is set up is measured as run by the fixture, not by the test
    that happens to set it up first; the processes it starts too."""
    import coverage

    measuring = coverage.Coverage.current()
    if CHILD_COVERAGE not in os.environ or fixturedef.scope == FUNCTION_SCOPE or not measuring:
        return (yield)
    context, test = fixture_of(fixturedef), os.environ.get(RUNNING_TEST, "")
    before = measuring.switch_context(context)
    os.environ[RUNNING_TEST] = context
    try:
        return (yield)
    finally:
        os.environ[RUNNING_TEST] = test
        measuring.switch_context(before or "")


def _child_coverage(project: Project, data_file: Path) -> list[str]:
    """The configuration of coverage for the processes the tests start, as the tests are
    measured: each process writes its own file next to ``data_file``."""
    return [
        "[run]", f"source = {project.package}", "branch = True", "parallel = True",
        "sigterm = True", f"data_file = {data_file}", f"context = ${{{RUNNING_TEST}}}",
    ]  # fmt: skip


class _TestRecord:
    """A pytest plugin: writes how long each test took, in seconds, and the shared fixtures
    each uses, to the file ``path``."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.seconds: dict[str, float] = {}
        self.fixtures: dict[str, list[str]] = {}

    def pytest_runtest_logreport(self, report: Any) -> None:
        self.seconds[report.nodeid] = self.seconds.get(report.nodeid, 0.0) + report.duration
        for name, value in report.user_properties:
            if name == FIXTURES:
                self.fixtures[report.nodeid] = value

    def pytest_sessionfinish(self) -> None:
        record = {"seconds": self.seconds, "fixtures": self.fixtures}
        Path(self.path).write_text(json.dumps(record), encoding="utf-8")


def run_tests_quietly(pytest_arguments: list[str]) -> int:
    """Run pytest in this process; a crash ends the process with the number of its signal.

    Without this, every crash of a mutant would open a crash report window.
    """
    libc = ctypes.CDLL(None)
    libc.signal.argtypes = [ctypes.c_int, ctypes.c_void_p]
    libc.signal.restype = ctypes.c_void_p
    for name in CRASH_SIGNALS:
        libc.signal(getattr(signal, name), ctypes.cast(libc._exit, ctypes.c_void_p))
    plugins: list[object] = []
    if TIMES_FILE in os.environ:
        plugins.append(_TestRecord(os.environ[TIMES_FILE]))
    return int(pytest.main(pytest_arguments, plugins=plugins))


def _environment(source: Path, work: Path, **more: str) -> dict[str, str]:
    """The import path starts with ``source``; no bytecode is cached for files that change.

    Temporary files go into ``work``, which goes with the run: a test process that is
    stopped, or a mutant that no longer deletes its files, cannot clean up after itself.
    """
    temporary = work / TEMPORARY
    temporary.mkdir(exist_ok=True)
    return {
        **os.environ, "PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(temporary), **more,
    }  # fmt: skip


def tests_of(context: str, users: dict[str, set[str]]) -> set[str]:
    """The tests a context of coverage stands for: the test it names, with the phase it was in
    ("tests/x.py::test_y|run"), or every test that uses the shared fixture it names."""
    if context.startswith(FIXTURE):
        return users.get(context, set())
    return {context.rsplit("|", 1)[0]}


def tests_of_each_line(
    project: Project, work: Path
) -> tuple[dict[Path, dict[int, set[str]]], dict[str, float], float]:
    """Run the tests once: which tests run which line, how long each test takes, and how
    long they all take."""
    data_file, times_file = work / "coverage", work / "times.json"
    child_coverage = work / "child_coverage.ini"
    with child_coverage.open("w", encoding="utf-8") as file:
        for line in _child_coverage(project, data_file):
            print(line, file=file)
    command = [
        sys.executable, str(Path(__file__).resolve()), RUN_TESTS, "-q",
        "-p", "no:cacheprovider", f"--cov={project.package}", "--cov-context=test",
        "--cov-branch", "--cov-report=", "--cov-fail-under=0",
        # pytest_runtest_setup, pytest_fixture_setup: the processes the tests start, and what
        # the shared fixtures run
        "-p", Path(__file__).stem,
        # Half the processes of the computer: the programs and pools the tests start are
        # measured too, and slower so; with a test on every core, a test that waits for its
        # program ran out of time.
        "-n", str(max(1, parallel.processes_here(TEST_MEMORY, alone=True) // 2)),
        "--dist", "loadfile",  # side by side, file by file: the tests of a file in their order
        *project.tests,
    ]  # fmt: skip
    started = time.monotonic()
    run = subprocess.run(
        command,
        cwd=project.root,
        env=_environment(
            project.source,
            work,
            COVERAGE_FILE=str(data_file),
            PYTHONPATH=os.pathsep.join([str(project.source), str(Path(__file__).parent)]),
            **{TIMES_FILE: str(times_file), CHILD_COVERAGE: str(child_coverage)},
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    seconds = time.monotonic() - started
    if run.returncode != 0:
        print(run.stdout[-SHOWN_OUTPUT:])
        print(run.stderr[-SHOWN_OUTPUT:])
        raise SystemExit("the tests must pass before mutation testing")
    record = json.loads(times_file.read_text(encoding="utf-8"))
    users: dict[str, set[str]] = {}
    for test, fixtures in record["fixtures"].items():
        for fixture in fixtures:
            users.setdefault(fixture, set()).add(test)
    data = _measured(data_file)
    tests: dict[Path, dict[int, set[str]]] = {}
    for measured in data.measured_files():
        if project.source.resolve() in Path(measured).resolve().parents:
            file = Path(measured).resolve().relative_to(project.source.resolve())
            tests[file] = {
                line: {test for context in contexts if context for test in tests_of(context, users)}
                for line, contexts in data.contexts_by_lineno(measured).items()
            }
    _check_found(project, sorted(record["seconds"]), work)
    return tests, record["seconds"], seconds


def _measured(data_file: Path) -> Any:
    """The coverage data of the tests, with those of the processes they started added."""
    import coverage
    from coverage.exceptions import DataError

    data = coverage.CoverageData(str(data_file))
    data.read()
    for child in sorted(data_file.parent.glob(f"{data_file.name}.*")):
        measured = coverage.CoverageData(str(child))
        try:
            measured.read()
        except DataError:  # a process stopped as it wrote: nothing to add
            continue
        data.update(measured)
    return data


def _check_found(project: Project, tests: list[str], work: Path) -> None:
    """Stop unless pytest finds every test by its name. Asked for by name, a test of a file
    that cannot be imported is not found either, so a mutant ends pytest the same way; that
    may count as caught only once every name is known to be right."""
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    command += ["--numprocesses=0"]
    run = subprocess.run(
        [*command, *tests],
        cwd=project.root,
        env=_environment(project.source, work),
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode != 0:
        said = (run.stdout + run.stderr)[-SHOWN_OUTPUT:]
        raise SystemExit(f"pytest could not find the tests to run: {said}")


def try_mutant(
    project: Project, mutant: Mutant, copy: Path, tests: list[str], allowed: tuple[float, int]
) -> str:
    """Put the mutant into a copy of the source folder and run ``tests`` against it, for at
    most the seconds and bytes of memory ``allowed``."""
    target = copy / mutant.file
    original = target.read_text(encoding="utf-8")
    target.write_text(mutant.text, encoding="utf-8")
    try:
        return run_tests_of(project.root, copy, tests, allowed)[0]
    finally:
        target.write_text(original, encoding="utf-8")


def run_tests_of(
    root: Path, source: Path, tests: list[str], allowed: tuple[float, int]
) -> tuple[str, int]:
    """Run ``tests`` against the package in ``source`` in a process of their own, watched: the
    verdict, and the most memory the process was seen to take."""
    # pytest keeps the folders of its last runs, and those of a run it thinks still goes on
    # for hours: mutant after mutant, they once filled the disk. Each run has its own folder,
    # which goes with it.
    folder = source.parent / RUNS / source.name
    folder.parent.mkdir(exist_ok=True)  # pytest makes only the folder itself
    command = [
        sys.executable, str(Path(__file__).resolve()), RUN_TESTS, *PYTEST_OPTIONS,
        f"--basetemp={folder}", *tests,
    ]  # fmt: skip
    try:
        return run_watched(command, root, _environment(source, source.parent), *allowed)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def run_watched(
    command: list[str], cwd: Path, environment: dict[str, str], seconds: float, memory: int
) -> tuple[str, int]:
    """The verdict on one run of the tests, and the most memory it was seen to take; a run
    that takes longer than ``seconds``, or more than ``memory`` bytes, is stopped, with the
    verdict TIMEOUT or TOO_LARGE."""
    started, most = time.monotonic(), 0
    with subprocess.Popen(
        command, cwd=cwd, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ) as process:
        while True:  # until the tests end, or take too long or too much memory
            if process.poll() is not None:
                ended = SURVIVED if process.returncode in (0, NO_TESTS_COLLECTED) else KILLED
                return ended, most
            most = max(most, memory_of(process.pid))
            verdict = None
            if time.monotonic() - started > seconds:
                verdict = TIMEOUT
            elif most > memory:
                verdict = TOO_LARGE
            if verdict is not None:
                process.kill()
                process.wait()
                return verdict, most
            time.sleep(WATCH_S)


class _Usage(ctypes.Structure):
    """struct rusage_info_v0 of macOS."""

    _fields_ = [("uuid", ctypes.c_uint8 * UUID_BYTES)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user_time",
            "system_time",
            "pkg_idle_wkups",
            "interrupt_wkups",
            "pageins",
            "wired_size",
            "resident_size",
            "phys_footprint",
            "proc_start_abstime",
            "proc_exit_abstime",
        )  # fmt: skip
    ]


def memory_of(pid: int) -> int:
    """Bytes of memory the process takes, as the Activity Monitor counts them; 0 when gone.
    On Linux (a computing cluster): its resident memory, as /proc tells it."""
    if sys.platform != "darwin":
        return _resident_memory(pid)
    usage = _Usage()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if libproc.proc_pid_rusage(pid, RUSAGE_INFO_V0, ctypes.byref(usage)) != 0:
        return 0
    return int(usage.phys_footprint)


def _resident_memory(pid: int) -> int:
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:  # gone
        return 0
    resident = next(
        (line.split()[1] for line in status.splitlines() if line.startswith("VmRSS:")), "0"
    )
    return int(resident) * KILOBYTE


def try_all(
    project: Project, mutants: list[Mutant], workers: int, work: Path
) -> list[tuple[Mutant, str]]:
    """What each mutant is."""
    print("The tests run once, to see which run each line ...", flush=True)
    tests, times, seconds = tests_of_each_line(project, work)
    files = test_files(project)
    copies: queue.Queue[Path] = queue.Queue()
    for number in range(workers):
        copy = work / f"worker{number}"
        _copy_source(project, copy)
        copies.put(copy)
    print("Each test file alone, to see the memory it takes ...", flush=True)
    memory = memory_of_test_files(project, sorted(files), copies, workers)
    largest = max(memory.values()) / parallel.GIGABYTE
    print(
        f"The tests take {seconds:.0f} s, a test file alone {largest:.1f} GB at the most."
        f" {len(mutants)} mutants ...",
        flush=True,
    )
    run = _Run(
        project, tests, times, uses_of_names(project), files, memory, copies, len(mutants),
        # All the memory the system does not need, as the tests take it (processes_for).
        MemoryBudget(int(parallel.memory_of_the_computer() * (1 - parallel.SYSTEM_MEMORY_SHARE))),
        _contents(project.source),
    )  # fmt: skip
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(run.verdict, mutants))


@dataclass
class _Run:
    """The mutants of one run, tested side by side, each in a copy of the source folder."""

    project: Project
    tests: dict[Path, dict[int, set[str]]]  # which tests run each line (tests_of_each_line)
    times: dict[str, float]  # how long each test took
    uses: "Uses"
    files: dict[str, str]  # the test files, and their texts
    memory: dict[str, int]  # what each test file takes, alone
    copies: queue.Queue[Path]
    total: int  # mutants in the run
    budget: "MemoryBudget"
    pristine: dict[str, str]  # what a copy of the source folder holds (_contents)
    done: list[str] = dataclasses.field(default_factory=list[str])
    # held while a verdict is counted and told: the workers end their mutants side by side
    counting: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    def verdict(self, mutant: Mutant) -> tuple[Mutant, str]:
        rounds = self.rounds_of(mutant)
        result = self.tested(mutant, rounds) if rounds else NOT_RUN
        with self.counting:
            self.done.append(result)
            if len(self.done) % 100 == 0:
                killed = self.done.count(KILLED)
                print(f"  {len(self.done)} of {self.total}, {killed} killed", flush=True)
        return mutant, result

    def rounds_of(self, mutant: Mutant) -> list[list[str]]:
        """The tests that run a mutant, round after round, each round in a process of its own,
        the quickest first."""

        def order(test: str) -> tuple[float, str]:
            return self.times.get(test, 0.0), test

        if mutant.runs_at_import:
            return rounds_at_import(mutant, self.tests, order, self.uses, self.files)
        lines = self.tests.get(mutant.file, {})
        own = {test for line in mutant.lines for test in lines.get(line, ())}
        return [sorted(own, key=order)] if own else []

    def tested(self, mutant: Mutant, rounds: list[list[str]]) -> str:
        """Test the mutant in a copy of the source folder that holds what the source folder
        does. Should the copy have changed by the end (the tests of a mutant deleted files
        outside their temporary folders, this one's or one tested beside it), the verdict may
        be that of a broken copy: the copy is made anew and the mutant tested again, once."""
        copy = self.copies.get()
        try:
            if _contents(copy) != self.pristine:  # changed by a mutant tested beside it
                _copy_source(self.project, copy)
            result = self._tested_in(copy, mutant, rounds)
            if _contents(copy) != self.pristine:
                print(f"  {CHANGED_COPY}: {mutant.file}:{mutant.line} {mutant.change}",
                      flush=True)  # fmt: skip
                _copy_source(self.project, copy)
                result = self._tested_in(copy, mutant, rounds)
                if _contents(copy) != self.pristine:
                    print(f"  {CHANGED_COPY} again: {mutant.file}:{mutant.line}", flush=True)
                    _copy_source(self.project, copy)
        finally:
            self.copies.put(copy)
        return result

    def _tested_in(self, copy: Path, mutant: Mutant, rounds: list[list[str]]) -> str:
        for selected in rounds:
            taken = memory_taken(selected, self.memory)
            reserved = self.budget.take(taken)
            try:
                allowed = limit(selected, self.times), MEMORY_GROWTH * taken
                result = try_mutant(self.project, mutant, copy, selected, allowed)
            finally:
                self.budget.give_back(reserved)
            if result != SURVIVED:
                return result
        return SURVIVED


def _contents(folder: Path) -> dict[str, str]:
    """Every file in ``folder`` but what Python caches of its own, with its digest."""
    return {
        str(path.relative_to(folder)): _digest(path.read_bytes())
        for path in sorted(folder.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def _copy_source(project: Project, copy: Path) -> None:
    """``copy`` made anew: the source folder, without what Python caches of its own."""
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(project.source, copy, ignore=shutil.ignore_patterns("__pycache__"))


def limit(selected: list[str], times: dict[str, float]) -> float:
    """How long the tests ``selected`` (tests, or files of tests) may take against a mutant,
    which may have turned a loop into an endless one: twice what they took, one after
    another, and TIME_MARGIN_S more for the process to start on a busy computer."""
    chosen = set(selected)
    took = sum(seconds for test, seconds in times.items()
               if test in chosen or test.split("::")[0] in chosen)  # fmt: skip
    return 2 * took + TIME_MARGIN_S


def memory_taken(selected: list[str], memory: dict[str, int]) -> int:
    """How much memory the tests ``selected`` (tests, or files of tests) take unchanged: what
    the largest of their files takes. Against a mutant they may take MEMORY_GROWTH times that."""
    return max(memory[test.split("::")[0]] for test in selected)


class MemoryBudget:
    """The memory the test processes of the mutants share: a run waits until the memory its
    tests take is free. Small tests run side by side on every processor; a test file that
    takes gigabytes (one that separates a song into its stems) runs beside few others."""

    def __init__(self, total: int) -> None:
        self.total, self.free = total, total
        self._changed = threading.Condition()

    def take(self, size: int) -> int:
        """Wait until ``size`` bytes are free and take them, all the memory at the most: what
        was taken, to be given back."""
        size = min(size, self.total)
        with self._changed:
            self._changed.wait_for(lambda: self.free >= size)
            self.free -= size
        return size

    def give_back(self, size: int) -> None:
        with self._changed:
            self.free += size
            self._changed.notify_all()


def memory_of_test_files(
    project: Project,
    files: list[str],
    copies: queue.Queue[Path],
    workers: int,
) -> dict[str, int]:
    """The most memory each test file takes, its tests run alone and unchanged in a process of
    their own, as against a mutant, in the unchanged ``copies``. Stops unless each file passes
    so: a mutant whose tests fail anyway would count as caught."""
    # Measured, never stopped: unchanged, as when all the tests were run, they end by themselves.
    unbounded = math.inf, parallel.memory_of_the_computer()

    def measured(file: str) -> tuple[str, int]:
        copy = copies.get()
        try:
            verdict, most = run_tests_of(project.root, copy, [file], unbounded)
        finally:
            copies.put(copy)
        if verdict != SURVIVED:
            raise SystemExit(f"{file} must pass alone before mutation testing ({verdict})")
        return file, most

    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(measured, files))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


Line = tuple[Path, int]  # a file of the package, relative to the source folder, and a line of it


@dataclass(frozen=True)
class Uses:
    """Where the package uses each name, and the names each line that runs at import binds."""

    of_name: dict[str, set[Line]]
    bound_at: dict[Line, tuple[str, ...]]

    def reached(self, names: tuple[str, ...]) -> set[Line]:
        """The lines what the names hold goes to: those using them, and, where such a line
        runs at import and binds names of its own (a constant made of others, the default of
        an argument, a field of a class), the lines using those, and so on."""
        followed, pending, lines = set(names), list(names), set()
        while True:  # until no name is left to follow
            if not pending:
                return lines
            for line in self.of_name.get(pending.pop(), ()):
                lines.add(line)
                handed_on = set(self.bound_at.get(line, ())) - followed
                followed |= handed_on
                pending += sorted(handed_on)


def uses_of_names(project: Project) -> Uses:
    """The lines of the package that use each name (read it, an attribute or a keyword
    argument of that name, or name it in a text; of a function, the lines of its body, where
    the defaults of its arguments go), and what the lines that run at import bind."""
    uses: dict[str, set[Line]] = {}
    bound: dict[Line, tuple[str, ...]] = {}
    for path in sorted((project.source / project.package).rglob("*.py")):
        file = path.relative_to(project.source)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        bound |= {(file, line): names for line, names in _bound_by_line(tree).items()}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):  # the defaults go here
                uses.setdefault(node.name, set()).update(
                    (file, inner.lineno) for inner in node.body
                )
            name = None
            if isinstance(node, ast.Name):
                name = node.id
            elif isinstance(node, ast.Attribute):
                name = node.attr
            elif isinstance(node, ast.keyword):
                name = node.arg
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                name = node.value if node.value.isidentifier() else None
            if name is not None and isinstance(node, ast.expr | ast.keyword):
                uses.setdefault(name, set()).add((file, node.lineno))
    return Uses(uses, bound)


def _bound_by_line(tree: ast.Module) -> dict[int, tuple[str, ...]]:
    """The names each line that runs at import binds: of a statement with blocks, only the
    lines before them (the signature of a function, the bases of a class)."""
    statements = {id(node): node for node in ast.walk(tree) if isinstance(node, ast.stmt)}
    bound: dict[int, tuple[str, ...]] = {}
    for key, names in _names_at_import(tree).items():
        statement = statements[key]
        body = getattr(statement, "body", None)
        end = body[0].lineno - 1 if body else statement.end_lineno or statement.lineno
        for line in range(statement.lineno, max(end, statement.lineno) + 1):
            bound[line] = names
    return bound


def test_files(project: Project) -> dict[str, str]:
    """Every test file of the project, relative to its root, and its text."""
    paths = []
    for place in project.tests:
        found = project.root / place
        paths += [found] if found.is_file() else sorted(found.rglob("test_*.py"))
    return {str(path.relative_to(project.root)): path.read_text(encoding="utf-8") for path in paths}


def rounds_at_import(
    mutant: Mutant,
    tests: dict[Path, dict[int, set[str]]],
    order: Callable[[str], Any],
    uses: Uses,
    files: dict[str, str],
) -> list[list[str]]:
    """The tests a mutant in code that runs at import is tested by, round after round, each
    round in a process of its own: those that run the lines what its names hold goes to,
    file by file, in the ``order`` of the tests; then every test of the test files that name
    them; every test file when there are none."""
    own: dict[str, list[str]] = {}
    for file, line in uses.reached(mutant.names):
        for test in tests.get(file, {}).get(line, ()):
            own.setdefault(test.split("::")[0], []).append(test)
    words = [re.compile(rf"\b{re.escape(name)}\b") for name in mutant.names]
    named = {file for file, text in files.items() if any(word.search(text) for word in words)}
    if not own and not named:
        return [[file] for file in files]
    first = sorted(
        (sorted(set(group), key=order) for group in own.values()), key=lambda r: order(r[0])
    )
    return [*first, *([file] for file in sorted(named))]


# --- Report -------------------------------------------------------------------


def report(project: Project, results: list[tuple[Mutant, str]]) -> None:
    """How many mutants were caught, and the survivors and stopped ones, file by file."""
    verdicts = [result for _, result in results]
    killed = verdicts.count(KILLED) + verdicts.count(TIMEOUT) + verdicts.count(TOO_LARGE)
    print()
    print(f"Mutants     {len(results)}")
    print(f"Killed      {verdicts.count(KILLED)}")
    print(f"Timed out   {verdicts.count(TIMEOUT)}  (counted as killed)")
    print(f"Too large   {verdicts.count(TOO_LARGE)}  (counted as killed)")
    print(f"Survived    {verdicts.count(SURVIVED)}")
    print(f"Not tested  {verdicts.count(NOT_RUN)}  (no test runs the line)")
    if results:
        print(f"Score       {100 * killed / len(results):.1f} %")
    # A stopped mutant counts as caught, but a busy computer may have slowed down a test
    # that would have passed: it is listed too, to be looked at.
    listed = [(mutant, result) for mutant, result in results if result in NOTES]
    shown_file = None
    for mutant, result in sorted(listed, key=lambda item: (item[0].file, item[0].line)):
        if mutant.file != shown_file:
            shown_file = mutant.file
            print()
            print(project.source.relative_to(project.root) / mutant.file)
        print(f"  {mutant.line:4d}  {mutant.change}{NOTES[result]}")
        print(f"        {mutant.code}")


def run(project: Project, files: list[Path], workers: int) -> list[tuple[Mutant, str]]:
    """Mutation testing of the ``files`` of the project."""
    mutants = [mutant for file in sorted(files) for mutant in mutants_of(file, project.source)]
    with tempfile.TemporaryDirectory() as work:
        results = try_all(project, mutants, workers, Path(work))
    report(project, results)
    return results


def main() -> int:
    if sys.argv[1:2] == [RUN_TESTS]:
        return run_tests_quietly(sys.argv[2:])
    parser = argparse.ArgumentParser(description="Mutation testing of AdaMus.")
    parser.add_argument("files", nargs="*", type=Path, help="source files (default: all)")
    workers = parallel.processes_here(TEST_MEMORY, alone=True)  # all the computer has room for
    parser.add_argument("--workers", type=int, default=workers)
    arguments = parser.parse_args()
    package = ADAMUS.source / ADAMUS.package
    files = [path.resolve() for path in arguments.files] or list(package.rglob("*.py"))
    run(ADAMUS, files, arguments.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
