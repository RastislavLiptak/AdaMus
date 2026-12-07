"""scripts/mutation_testing.py: the mutants it makes, and a whole run over a tiny project."""

import ast
import os
import queue
import shutil
import textwrap
import threading
import time
from pathlib import Path

import pytest

from scripts import mutation_testing
from scripts.mutation_testing import KILLED, NOT_RUN, SURVIVED, Project, mutants_of


def mutants(tmp_path, code):
    """The mutants of a module with the given code, as (line, change, mutated statement)."""
    (tmp_path / "pkg").mkdir(exist_ok=True)
    module = tmp_path / "pkg" / "module.py"
    module.write_text(textwrap.dedent(code))
    original = ast.unparse(ast.parse(module.read_text())).splitlines()
    result = []
    for mutant in mutants_of(module, tmp_path):
        assert mutant.file == Path("pkg/module.py")
        changed = [line for line in mutant.text.splitlines() if line not in original]
        result.append((mutant.lines[0], mutant.change, " ".join(changed).strip()))
    return sorted(result, key=lambda mutant: mutant[0])  # by line, otherwise as made


class TestMutants:
    def test_comparisons_are_turned_around(self, tmp_path):
        code = """
            def f(a, b):
                return a < b or a >= b or a == b or a is b or a not in b
            """
        changes = [change for _, change, _ in mutants(tmp_path, code)]
        assert changes == [
            "returns None", "or became and", "< became <=", ">= became >", "== became !=",
            "is became is not", "not in became in",
        ]  # fmt: skip

    def test_each_mutant_is_the_file_with_one_change(self, tmp_path):
        code = """
            def f(a, b):
                total = a + b
                return total
            """
        assert mutants(tmp_path, code) == [
            (3, "+ became -", "total = a - b"),
            (4, "returns None", "return None"),
        ]

    def test_arithmetic_numbers_truth_values_and_texts(self, tmp_path):
        code = """
            def f(a):
                return [a * 2, a / 2.5, a // 3, a % 4, True, "name"]
            """
        changes = [change for _, change, _ in mutants(tmp_path, code)][1:]
        assert changes == [
            "* became /", "/ became *", "// became /", "% became *", "True became False",
            "text 'name' changed", "2 became 3", "2.5 became 3.5", "3 became 4", "4 became 5",
        ]  # fmt: skip

    def test_conditions_are_negated_and_calls_left_out(self, tmp_path):
        code = """
            def f(items, log_line):
                if items:
                    items.clear()
                while items:
                    items.pop()
                return 1 if log_line else 0
            """
        wanted = ("condition negated", "call left out")
        assert [mutant for mutant in mutants(tmp_path, code) if mutant[1] in wanted] == [
            (3, "condition negated", "if not items:"),
            (4, "call left out", "None"),
            (5, "condition negated", "while not items:"),
            (6, "call left out", "None"),
            (7, "condition negated", "return 1 if not log_line else 0"),
        ]

    def test_a_return_that_already_gives_none_is_not_changed(self, tmp_path):
        """Turned into "return None" it would mean the same: a mutant nobody could kill."""
        code = """
            def f(ready):
                if ready:
                    return
                return None
            """
        assert [change for _, change, _ in mutants(tmp_path, code)] == ["condition negated"]

    def test_what_nobody_is_meant_to_test_is_left_alone(self, tmp_path):
        code = '''
            """A module docstring with the number 1 in it."""
            import logging
            from dataclasses import dataclass

            log = logging.getLogger("x")


            @dataclass(frozen=True)
            class Thing:
                """A class docstring."""

                size: int


            def f(path, count: int = 0) -> "list[int] | None":
                """A function docstring."""
                assert count >= 0, "count is never negative"
                log.warning("cannot read %s: %d", path, 1 + 1)
                return path.read_text(encoding="utf-8")
            '''
        assert mutants(tmp_path, code) == [
            (6, "text 'x' changed", "log = logging.getLogger('x~')"),
            (16, "0 became 1", "def f(path, count: int=1) -> 'list[int] | None':"),
            (20, "returns None", "return None"),
        ]

    def test_code_outside_functions_is_marked_as_running_at_import(self, tmp_path):
        (tmp_path / "pkg").mkdir()
        module = tmp_path / "pkg" / "module.py"
        module.write_text(
            textwrap.dedent(
                """
                LIMIT = 10


                class Box:
                    size = 3

                    def grown(self, by=1):
                        return self.size + by + LIMIT
                """
            )
        )
        at_import = sorted(
            (m.lines[0], m.change, m.runs_at_import, m.names) for m in mutants_of(module, tmp_path)
        )
        assert at_import == [  # and what they change: the names bound, the classes they are in
            (2, "10 became 11", True, ("LIMIT",)),
            (6, "3 became 4", True, ("size", "Box")),
            (8, "1 became 2", True, ("grown", "Box")),  # a default value: computed at import
            (9, "+ became -", False, ()),
            (9, "+ became -", False, ()),
            (9, "returns None", False, ()),
        ]

    def test_a_mutant_at_import_in_a_block_changes_the_names_bound_in_it(self, tmp_path):
        (tmp_path / "pkg").mkdir()
        module = tmp_path / "pkg" / "module.py"
        module.write_text("import os\nif os.name:\n    A, (B, C) = 1, (2, 3)\nelse:\n    D = 4\n")
        names = {(m.lines[0], m.change): m.names for m in mutants_of(module, tmp_path)}
        assert names[(2, "condition negated")] == ("A", "B", "C", "D")
        assert names[(3, "1 became 2")] == ("A", "B", "C")

    def test_statement_over_several_lines_is_known_by_all_of_them(self, tmp_path):
        (tmp_path / "pkg").mkdir()
        module = tmp_path / "pkg" / "module.py"
        module.write_text("def f(a):\n    return [\n        a,\n        a + 1,\n    ]\n")
        addition = next(m for m in mutants_of(module, tmp_path) if m.change == "+ became -")
        assert list(addition.lines) == [2, 3, 4, 5]


@pytest.fixture
def tiny_project(tmp_path):
    """A package with one tested function, one half-tested and one that no test calls."""
    source = tmp_path / "src"
    (source / "tiny").mkdir(parents=True)
    (source / "tiny" / "numbers.py").write_text(
        textwrap.dedent(
            """
            LIMIT = 10


            def clipped(value):
                return min(value, LIMIT)


            def is_small(value):
                return value < 3


            def unused(value):
                return value + 1
            """
        )
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_numbers.py").write_text(
        textwrap.dedent(
            """
            from tiny.numbers import clipped, is_small


            def test_clipped():
                assert clipped(5) == 5 and clipped(50) == 10


            def test_is_small():
                assert is_small(1) and not is_small(7)  # says nothing about 3 itself
            """
        )
    )
    return Project(root=tmp_path, source=source, package="tiny", tests=("tests",))


def test_whole_run_tells_killed_mutants_from_survivors(tiny_project, capsys):
    results = mutation_testing.run(
        tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=2
    )
    verdicts = {(mutant.lines[0], mutant.change): verdict for mutant, verdict in results}
    assert verdicts == {
        (2, "10 became 11"): KILLED,
        (6, "returns None"): KILLED,
        (10, "returns None"): KILLED,
        (10, "< became <="): SURVIVED,  # no test looks at the boundary
        (10, "3 became 4"): SURVIVED,
        (14, "returns None"): NOT_RUN,
        (14, "+ became -"): NOT_RUN,
        (14, "1 became 2"): NOT_RUN,
    }
    shown = capsys.readouterr().out
    assert "Mutants     8" in shown and "Killed      3" in shown and "Score       37.5 %" in shown
    assert "    10  < became <=" in shown and "        return value < 3" in shown
    assert "    14  + became -  (not tested)" in shown
    # The project itself was not touched.
    assert "return value < 3" in (tiny_project.source / "tiny" / "numbers.py").read_text()


def test_a_mutant_at_import_is_tested_by_the_tests_using_what_it_changes_not_by_all(
    tiny_project,
):
    """All the tests in one process would take more memory than a mutant may: 10 became 11
    is tested by the test of clipped, which uses LIMIT, and never by the other file's."""
    ran = tiny_project.root / "ran.txt"
    (tiny_project.root / "tests" / "test_a_first.py").write_text(
        f"def test_not_of_limit():\n    open({str(ran)!r}, 'a').write('ran')\n"
    )
    results = mutation_testing.run(
        tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1
    )
    verdicts = {(mutant.lines[0], mutant.change): verdict for mutant, verdict in results}
    assert verdicts[(2, "10 became 11")] == KILLED
    # Before any mutant only: when the tests were run, and when the memory of its file was measured.
    assert ran.read_text() == "ranran"


def test_a_mutant_at_import_is_tested_by_the_tests_using_what_its_names_are_handed_on_to(
    tiny_project,
):
    """LIMIT is used only at import, to make TOP, the default of an argument: the test that
    calls with that default catches 10 became 11, and the other file is never run."""
    (tiny_project.source / "tiny" / "numbers.py").write_text(
        textwrap.dedent(
            """
            LIMIT = 10
            TOP = LIMIT * 2


            def clipped(value, top=TOP):
                return min(value, top)
            """
        )
    )
    (tiny_project.root / "tests" / "test_numbers.py").write_text(
        "from tiny.numbers import clipped\n\n\ndef test_clipped():\n    assert clipped(50) == 20\n"
    )
    ran = tiny_project.root / "ran.txt"
    (tiny_project.root / "tests" / "test_a_first.py").write_text(
        f"def test_of_nothing():\n    open({str(ran)!r}, 'a').write('ran')\n"
    )
    results = mutation_testing.run(
        tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1
    )
    verdicts = {(mutant.lines[0], mutant.change): verdict for mutant, verdict in results}
    assert verdicts[(2, "10 became 11")] == KILLED
    # Before any mutant only: when the tests were run, and when the memory of its file was measured.
    assert ran.read_text() == "ranran"


def test_a_mutant_at_import_binding_no_name_is_tested_by_every_test_file(tiny_project):
    (tiny_project.source / "tiny" / "numbers.py").write_text(
        textwrap.dedent(
            """
            import sys

            sys.modules[__name__].ready = True


            def clipped(value):
                return min(value, 10)
            """
        )
    )
    (tiny_project.root / "tests" / "test_ready.py").write_text(
        "from tiny import numbers\n\n\ndef test_ready():\n    assert numbers.ready\n"
    )
    (tiny_project.root / "tests" / "test_numbers.py").write_text(
        "from tiny.numbers import clipped\n\n\ndef test_clipped():\n    assert clipped(50) == 10\n"
    )
    results = mutation_testing.run(
        tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1
    )
    verdicts = {(mutant.lines[0], mutant.change): verdict for mutant, verdict in results}
    assert verdicts[(4, "True became False")] == KILLED


def test_a_line_run_only_by_a_program_or_a_pool_a_test_starts_is_tested_by_that_test(
    tiny_project,
):
    """Not "no test runs this line": the tests that start them are known, and run."""
    (tiny_project.root / "tests" / "test_numbers.py").write_text(
        textwrap.dedent(
            """
            import multiprocessing
            import subprocess
            import sys

            from tiny.numbers import is_small


            def test_clipped_in_a_program():
                code = "from tiny.numbers import clipped; print(clipped(50), clipped(5))"
                said = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
                assert said.stdout.split() == ["10", "5"]


            def test_is_small_in_a_pool():
                with multiprocessing.get_context("spawn").Pool(1) as pool:
                    assert pool.map(is_small, [1, 7]) == [True, False]
            """
        )
    )
    results = mutation_testing.run(
        tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1
    )
    verdicts = {(mutant.lines[0], mutant.change): verdict for mutant, verdict in results}
    assert verdicts[(6, "returns None")] == KILLED
    assert verdicts[(10, "returns None")] == KILLED
    assert verdicts[(14, "+ became -")] == NOT_RUN  # unused: no process runs it


def test_tests_that_fail_before_any_mutant_stop_the_run(tiny_project):
    (tiny_project.root / "tests" / "test_broken.py").write_text("def test_no():\n    assert 0\n")
    with pytest.raises(SystemExit, match="the tests must pass before mutation testing"):
        mutation_testing.run(tiny_project, [tiny_project.source / "tiny" / "numbers.py"], 1)


def test_mutant_that_crashes_python_is_killed_without_a_crash_report(tiny_project):
    """The test process ends with an exit code; the operating system sees no crash."""
    (tiny_project.source / "tiny" / "numbers.py").write_text(
        textwrap.dedent(
            """
            import ctypes


            def address():
                return 8


            def peek():
                return address() or ctypes.string_at(address())
            """
        )
    )
    (tiny_project.root / "tests" / "test_numbers.py").write_text(
        "from tiny.numbers import peek\n\n\ndef test_peek():\n    assert peek() == 8\n"
    )
    results = mutation_testing.run(
        tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1
    )
    verdicts = {(mutant.lines[0], mutant.change): verdict for mutant, verdict in results}
    assert verdicts[(10, "or became and")] == KILLED  # reads memory at address 8: a crash


def test_mutant_that_takes_ever_more_memory_is_stopped_and_counts_as_killed(tiny_project, capsys):
    """A changed number turns a loop of three into an endless one that keeps memory: it grows
    past twice what its tests took unchanged."""
    (tiny_project.source / "tiny" / "numbers.py").write_text(
        textwrap.dedent(
            """
            def collect(count):
                kept = []
                while len(kept) < count:
                    kept += [bytes(range(256)) * 4096]  # a megabyte
                    count += 0
                return len(kept)
            """
        )
    )
    (tiny_project.root / "tests" / "test_numbers.py").write_text(
        "from tiny.numbers import collect\n\n\ndef test_collect():\n    assert collect(3) == 3\n"
    )
    started = time.monotonic()
    results = mutation_testing.run(
        tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1
    )
    verdicts = {(mutant.lines[0], mutant.change): verdict for mutant, verdict in results}
    assert verdicts[(6, "0 became 1")] == mutation_testing.TOO_LARGE
    assert time.monotonic() - started < 60  # stopped long before its time limit
    shown = capsys.readouterr().out
    assert "Too large   1  (counted as killed)" in shown
    assert "     6  0 became 1  (stopped: too much memory)" in shown  # to be looked at


def test_mutant_that_never_ends_is_stopped_and_shown(tiny_project, monkeypatch, capsys):
    """Stopped mutants count as caught, but a busy computer may have slowed a test that
    would have passed: they are listed, so that each can be looked at."""
    (tiny_project.source / "tiny" / "numbers.py").write_text(
        textwrap.dedent(
            """
            def count_to(count):
                done = 0
                while done < count:
                    done = done + 1
                return done
            """
        )
    )
    (tiny_project.root / "tests" / "test_numbers.py").write_text(
        "from tiny.numbers import count_to\n\n\ndef test_count_to():\n    assert count_to(3) == 3\n"
    )
    monkeypatch.setattr(mutation_testing, "TIME_MARGIN_S", 1)
    results = mutation_testing.run(
        tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1
    )
    verdicts = {(mutant.lines[0], mutant.change): verdict for mutant, verdict in results}
    assert verdicts[(5, "+ became -")] == mutation_testing.TIMEOUT
    shown = capsys.readouterr().out
    # a computer busy with other work may stop a slow mutant that would have ended too
    stopped = sum(verdict == mutation_testing.TIMEOUT for _, verdict in results)
    assert f"Timed out   {stopped}  (counted as killed)" in shown
    assert "     5  + became -  (stopped: took too long)" in shown


def test_what_the_tests_leave_in_the_temporary_folder_goes_with_the_run(
    tiny_project, tmp_path, monkeypatch
):
    """A test process that is stopped, or a mutant that no longer deletes its files, cannot
    clean up after itself; the files would stay in the folder of the system for good."""
    system_temporary = tmp_path / "system"
    system_temporary.mkdir()
    monkeypatch.setenv("TMPDIR", str(system_temporary))
    (tiny_project.root / "tests" / "test_numbers.py").write_text(
        textwrap.dedent(
            """
            import tempfile

            from tiny.numbers import clipped


            def test_clipped():
                tempfile.mkstemp(prefix="left_behind_")
                assert clipped(5) == 5 and clipped(50) == 10
            """
        )
    )
    mutation_testing.run(tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1)
    assert not list(system_temporary.rglob("left_behind_*"))


def test_the_files_the_tests_of_a_mutant_wrote_are_gone_before_the_next_is_tested(tiny_project):
    """pytest keeps the folders of its last runs, and those of a run it thinks still goes on
    for hours: mutant after mutant, they once filled the disk."""
    (tiny_project.root / "tests" / "test_numbers.py").write_text(
        textwrap.dedent(
            """
            from tiny.numbers import clipped, is_small


            def test_clipped():
                assert clipped(5) == 5 and clipped(50) == 10


            def test_is_small(tmp_path):
                earlier = list(tmp_path.parents[1].rglob("written_by_a_test"))
                (tmp_path / "written_by_a_test").write_bytes(bytes(1024))
                assert is_small(1) and not is_small(7) and not earlier
            """
        )
    )
    results = mutation_testing.run(
        tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1
    )
    verdicts = {(mutant.lines[0], mutant.change): verdict for mutant, verdict in results}
    assert verdicts[(10, "< became <=")] == verdicts[(10, "3 became 4")] == SURVIVED


def test_a_copy_of_the_source_the_tests_of_a_mutant_broke_is_made_anew(tiny_project, capsys):
    """The tests of a mutant once deleted files outside their temporary folders, among them
    the copies of the source folder: every mutant tested later in such a copy failed to import
    and counted as caught. The mutant is named, and the mutants after it are tested in whole
    copies, so that those whose tests pass survive."""
    package = tiny_project.source / "tiny"
    (package / "other.py").write_text("def positive(value):\n    return value > 0\n")
    tests = tiny_project.root / "tests"
    (tests / "test_other.py").write_text(
        "from tiny.other import positive\n\n\ndef test_positive():\n    assert positive(5)\n"
    )
    (tests / "test_numbers.py").write_text(
        textwrap.dedent(
            """
            from pathlib import Path

            import tiny.numbers
            from tiny.numbers import clipped, is_small


            def test_clipped():
                assert clipped(5) == 5 and clipped(50) == 10


            def test_is_small():
                if is_small(3):  # the mutant "< became <=": its tests break the copy
                    (Path(tiny.numbers.__file__).parent / "other.py").unlink()
                assert is_small(1) and not is_small(7)
            """
        )
    )
    results = mutation_testing.run(
        tiny_project, [package / "numbers.py", package / "other.py"], workers=1
    )
    verdicts = {(str(mutant.file), mutant.change): verdict for mutant, verdict in results}
    assert verdicts[("tiny/numbers.py", "< became <=")] == SURVIVED
    # Tested after it, in a whole copy: no test looks at 0 itself.
    assert verdicts[("tiny/other.py", "> became >=")] == SURVIVED
    assert verdicts[("tiny/other.py", "0 became 1")] == SURVIVED
    said = capsys.readouterr().out
    assert f"{mutation_testing.CHANGED_COPY}: tiny/numbers.py:10 < became <=" in said
    assert (package / "other.py").is_file()  # the project itself was not touched


def test_a_mutant_may_take_twice_the_memory_its_largest_test_file_takes_unchanged(tiny_project):
    """A test file that itself holds 300 MB is not taken for a mutant that grows: what each file
    takes is measured, alone and unchanged, as the tests of a mutant are run."""
    (tiny_project.root / "tests" / "test_large.py").write_text(
        "def test_holds_much():\n    held = bytes(range(256)) * (300 * 4096)\n    assert held\n"
    )
    copies: queue.Queue[Path] = queue.Queue()
    copies.put(tiny_project.root / "copy")
    shutil.copytree(tiny_project.source, tiny_project.root / "copy")
    files = ["tests/test_large.py", "tests/test_numbers.py"]
    memory = mutation_testing.memory_of_test_files(tiny_project, files, copies, workers=1)
    large, small = memory["tests/test_large.py"], memory["tests/test_numbers.py"]
    assert large > 300 * 1024**2 > small > 0
    assert mutation_testing.memory_taken(["tests/test_numbers.py::test_clipped"], memory) == small
    mixed = ["tests/test_numbers.py::test_clipped", "tests/test_large.py"]
    assert mutation_testing.memory_taken(mixed, memory) == large
    assert mutation_testing.MEMORY_GROWTH == 2  # what a mutant may take, of that
    assert copies.get() == tiny_project.root / "copy"  # given back


def test_a_run_waits_until_the_memory_its_tests_take_is_free():
    """Two runs of three gigabytes fit in eight side by side, a third waits for one to end;
    one larger than all the memory takes it all, alone."""
    budget = mutation_testing.MemoryBudget(8)
    third_began = threading.Event()

    def third():
        budget.take(3)
        third_began.set()

    first, second = budget.take(3), budget.take(3)
    waiting = threading.Thread(target=third)
    waiting.start()
    assert not third_began.wait(0.2) and budget.free == 2
    budget.give_back(first)
    waiting.join(5)
    assert third_began.is_set() and budget.free == 2
    budget.give_back(second)
    budget.give_back(3)
    assert budget.take(20) == 8 and budget.free == 0


def test_a_test_file_that_fails_alone_stops_the_run(tiny_project):
    """Run with the others it passes, alone it fails: against a mutant, which runs it alone, it
    would fail whatever the mutant did, and the mutant would count as caught."""
    (tiny_project.root / "tests" / "test_alone.py").write_text(
        "import os\n\n\ndef test_needs_the_others():\n"
        f"    assert {mutation_testing.CHILD_COVERAGE!r} in os.environ\n"
    )
    with pytest.raises(SystemExit, match="tests/test_alone.py must pass alone"):
        mutation_testing.run(tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1)


def test_memory_of_a_process_and_of_one_that_is_not_there():
    held = bytes(range(256)) * (200 * 4096)  # 200 MB that are written, so they count
    assert mutation_testing.memory_of(os.getpid()) > len(held)
    assert mutation_testing.memory_of(999_999_999) == 0


def test_the_tests_of_a_mutant_may_take_twice_what_they_took_and_time_to_start():
    times = {"tests/a.py::test_x": 2.0, "tests/a.py::test_y": 3.0, "tests/b.py::test_z": 40.0}
    margin = mutation_testing.TIME_MARGIN_S
    assert mutation_testing.limit(["tests/a.py::test_y"], times) == 6.0 + margin
    assert mutation_testing.limit(["tests/a.py"], times) == 10.0 + margin  # a whole file


def test_the_memory_of_a_process_on_linux_is_what_proc_tells(monkeypatch, tmp_path):
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmPeak:\t 900 kB\nVmRSS:\t  512 kB\n")
    monkeypatch.setattr(mutation_testing.sys, "platform", "linux")
    monkeypatch.setattr(mutation_testing, "Path", lambda _: status)
    assert mutation_testing.memory_of(1234) == 512 * 1024
    status.unlink()
    assert mutation_testing.memory_of(1234) == 0  # gone


def test_the_slow_kinds_of_test_are_left_out():
    """Each mutant runs the tests in several workers at once: a test in real time, of the app
    or over the training data would take minutes, or gigabytes, in each."""
    slow = {"tests/system", "tests/app", "tests/training"}
    assert slow.isdisjoint(mutation_testing.ADAMUS.tests)
    tests = Path(__file__).resolve().parents[1]
    assert {f"tests/{folder.name}" for folder in tests.iterdir() if folder.is_dir()} >= slow


class TestWhichTestsRunAMutant:
    """A mutant inside a function is tried by the tests that run its line, the quickest
    first, also by those that use a shared fixture that runs it."""

    @staticmethod
    def project_with(tiny_project, tests):
        (tiny_project.source / "tiny" / "numbers.py").write_text(
            "def double(value):\n    return value * 2\n"
        )
        (tiny_project.root / "tests" / "test_numbers.py").write_text(textwrap.dedent(tests))
        return mutation_testing.run(
            tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1
        )

    def test_the_quickest_test_of_the_line_runs_first_and_a_failure_ends_the_run(
        self, tiny_project
    ):
        """The slow test is first in its file; a mutant it does not catch must not wait for it."""
        results = self.project_with(
            tiny_project,
            """
            import time
            from pathlib import Path

            from tiny.numbers import double

            RAN = Path(__file__).with_name("ran.txt")


            def test_slow():
                RAN.open("a").write("slow\\n")
                double(1)
                time.sleep(0.5)


            def test_quick():
                RAN.open("a").write("quick\\n")
                assert double(3) == 6
            """,
        )
        assert {verdict for _, verdict in results} == {KILLED}
        ran = (tiny_project.root / "tests" / "ran.txt").read_text().split()
        # Before any mutant only: when finding the tests of each line, and the memory of each file.
        assert ran.count("slow") == 2
        assert ran.count("quick") == 2 + len(results)

    def test_a_line_a_shared_fixture_runs_is_tested_by_every_test_that_uses_it(self, tiny_project):
        """The first test sets the fixture up and checks nothing; the second checks what it
        made, and never runs the line itself."""
        results = self.project_with(
            tiny_project,
            """
            import pytest

            from tiny.numbers import double


            @pytest.fixture(scope="module")
            def doubled():
                return double(3)


            def test_sets_it_up(doubled):
                pass


            def test_checks_it(doubled):
                assert doubled == 6
            """,
        )
        assert {verdict for _, verdict in results} == {KILLED}

    def test_a_test_is_found_by_its_name_whatever_its_parameters_hold(self, tiny_project):
        results = self.project_with(
            tiny_project,
            """
            import pytest

            from tiny.numbers import double


            @pytest.mark.parametrize("value", [3], ids=["a b: c/d [e] ::f"])
            def test_double(value):
                assert double(value) == 6
            """,
        )
        assert {verdict for _, verdict in results} == {KILLED}

    def test_a_mutant_that_breaks_the_import_of_a_test_file_is_caught(self, tiny_project):
        """Asked for by name, a test of a file that cannot be imported is not found at all:
        pytest then ends with the code of a wrong command, which the mutant caused."""
        (tiny_project.source / "tiny" / "numbers.py").write_text(
            "def checked(value):\n    if value < 0:\n        raise ValueError\n    return value\n"
        )
        (tiny_project.root / "tests" / "test_numbers.py").write_text(
            textwrap.dedent(
                """
                from tiny.numbers import checked

                ONE = checked(1)


                def test_checked():
                    assert checked(ONE) == 1
                """
            )
        )
        results = mutation_testing.run(
            tiny_project, [tiny_project.source / "tiny" / "numbers.py"], workers=1
        )
        verdicts = {(mutant.lines[0], mutant.change): verdict for mutant, verdict in results}
        assert verdicts[(2, "condition negated")] == KILLED


def test_tests_that_are_named_otherwise_in_the_next_run_stop_it_before_any_mutant(tiny_project):
    """Each mutant asks pytest for tests by the names they had while finding the tests of
    each line; a test pytest could not find would end the run with an error, as if caught.
    Found side by side, such names already differ between the processes that find them."""
    (tiny_project.root / "tests" / "test_numbers.py").write_text(
        textwrap.dedent(
            """
            import time

            import pytest

            from tiny.numbers import clipped


            @pytest.mark.parametrize("value", [5], ids=[str(time.time_ns())])
            def test_clipped(value):
                assert clipped(value) == 5
            """
        )
    )
    stopped = "^(pytest could not find the tests to run|the tests must pass before mutation)"
    with pytest.raises(SystemExit, match=stopped):
        mutation_testing.run(tiny_project, [tiny_project.source / "tiny" / "numbers.py"], 1)
