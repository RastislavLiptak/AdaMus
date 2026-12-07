"""parallel: work spread over the processors, as many processes as the computer has room for."""

import multiprocessing
import os
import signal
import subprocess
import sys
import time

import pytest

from adamus import parallel

INTERRUPT_AFTER_S = 1.0  # after the processes have started
LONG_WORK_S = 30  # more than a test may wait

GB = parallel.GIGABYTE


@pytest.mark.parametrize(
    ("processors", "gigabytes", "each", "processes"),
    [(10, 16, 2, 4), (10, 64, 2, 8), (4, 64, 2, 2), (2, 16, 2, 1), (10, 2, 2, 1), (8, 16, 1, 6)],
)
def test_processes_leave_two_processors_and_half_the_memory_free(
    processors, gigabytes, each, processes
):
    """A 16 GB Mac ran out of memory with eight processes of 2 GB; at least one always works."""
    assert parallel.processes_for(each * GB, processors, gigabytes * GB) == processes


@pytest.mark.parametrize(
    ("processors", "gigabytes", "each", "processes"),
    [(8, 16, 1, 8), (14, 48, 1, 14), (10, 16, 2, 6), (10, 64, 2, 10), (2, 1, 2, 1)],
)
def test_the_tests_take_every_processor_and_the_memory_the_system_does_not_need(
    processors, gigabytes, each, processes
):
    """They are to end as soon as the computer they run on can end them, whatever it is: a
    quarter of its memory stays to the system."""
    assert parallel.processes_for(each * GB, processors, gigabytes * GB, alone=True) == processes


def test_this_computer_is_measured():
    assert parallel.memory_of_the_computer() > GB


def test_a_job_of_a_cluster_takes_the_processors_it_was_given_not_all_of_the_computer(
    monkeypatch,
):
    """Asked for this process (0), Linux tells the processors of the job; another process,
    as the first one of the computer, may have been given all of them."""
    given = {0: {0, 5, 9}, 1: set(range(64))}
    monkeypatch.setattr(os, "sched_getaffinity", given.__getitem__, raising=False)
    assert parallel.processes_here(1, alone=True) == 3


def test_on_a_mac_every_processor_is_taken(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 7)
    assert parallel.processes_here(1, alone=True) == 7


def test_work_beside_the_person_using_the_mac_leaves_them_two_processors(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 7)
    assert parallel.processes_here(1) == 7 - parallel.FREE_PROCESSORS


def test_a_computer_that_cannot_tell_its_processors_is_given_one_process(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: None)  # as Python says it may
    assert parallel.processes_here(1, alone=True) == 1


def added_to_the_shared(item):
    """Runs in a spawned process."""
    return parallel.shared() + item, os.getpid()


def test_every_item_is_done_in_processes_of_their_own_in_the_order_of_the_items():
    done = parallel.spread(added_to_the_shared, [3, 1, 2], GB, shared=10)
    assert [result for result, _ in done] == [13, 11, 12]
    assert os.getpid() not in {process for _, process in done}


def test_no_items_are_no_results():
    assert parallel.spread(added_to_the_shared, [], GB, shared=10) == []


def sleeps(seconds):
    time.sleep(seconds)
    return os.getpid()


def interrupted_after(seconds):
    """[CTRL]+[C], or the end of the app, ``seconds`` from now."""

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def test_an_interruption_ends_the_work_and_its_processes_at_once():
    """A training may take minutes: the end of the app must not wait for it."""
    before = signal.getsignal(signal.SIGALRM)
    began = time.monotonic()
    try:
        interrupted_after(INTERRUPT_AFTER_S)
        with pytest.raises(KeyboardInterrupt):
            parallel.spread(sleeps, [LONG_WORK_S] * 2, memory_each=1)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    assert time.monotonic() - began < LONG_WORK_S / 2
    assert multiprocessing.active_children() == []


THREADS = """
import os, subprocess, numpy
def threads():
    listed = subprocess.run(["ps", "-M", "-p", str(os.getpid())], capture_output=True, text=True)
    return len(listed.stdout.splitlines())
before = threads()
import adamus, scipy.fft
scipy.fft.rfft(numpy.ones(64))
print(before, threads())
"""


def test_a_fourier_transform_leaves_no_threads_for_a_fork_to_wait_for():
    """scipy's transforms (ducc0) stop the threads of their pool before every fork, and one that
    misses the call never ends: a pool of spawned processes, which forks once for each, hung the
    tests now and then. Here, as in a process of the app, nothing has set how many threads."""
    unset = {
        k: v for k, v in os.environ.items() if k not in ("DUCC0_NUM_THREADS", "OMP_NUM_THREADS")
    }
    run = subprocess.run(
        [sys.executable, "-c", THREADS], env=unset, capture_output=True, text=True, check=True
    )
    before, after = run.stdout.split()
    assert after == before
