"""How the test run itself is set up: the folder it runs in, the models it needs, and what
every process of the tests waits for as it starts."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from adamus import constants as c
from adamus.song_models.downloads import DownloadedModel
from tests.support.project_paths import (
    NO_FOCUS_MODEL,
    NO_SONG_MODEL,
    OTHER_FOCUS_MODEL,
    PROJECT_FOCUS_MODEL,
    ROOT,
    require_focus_model,
    require_reference_focus_model,
    require_song_models,
    shipped_datasets,
    what_the_program_keeps,
)
from tests.support.synthetic_dataset import write_recording


def test_the_reference_tests_see_only_the_datasets_shipped_with_the_project(tmp_path):
    """The sessions of the operator are stored in the data folder too; they are no reference."""
    for dataset in ("synthetic", c.OWN_RECORDINGS):
        write_recording(tmp_path / dataset / "one", np.zeros((4, 1)), [("REST", 1 / 256)])
    assert shipped_datasets(tmp_path) == [tmp_path / "synthetic"]


def test_a_file_a_test_would_write_into_the_project_is_noticed(tmp_path):
    (tmp_path / "sessions").mkdir()
    before = what_the_program_keeps(tmp_path)
    (tmp_path / "sessions" / "20261117-090000_S01").mkdir()
    (tmp_path / "sessions" / "20261117-090000_S01" / "ticks.jsonl").write_text("")
    assert what_the_program_keeps(tmp_path) != before


def test_tests_run_in_the_project_folder():
    assert Path.cwd() == ROOT
    assert (ROOT / "pyproject.toml").is_file()


def test_missing_models_stop_the_run_with_how_to_get_them(tmp_path):
    missing = tmp_path / "focus_model.json"
    with pytest.raises(pytest.exit.Exception) as stopped:
        require_focus_model(missing)
    assert str(stopped.value) == f"{missing}: {NO_FOCUS_MODEL}"
    assert not list(tmp_path.iterdir())


def test_missing_models_of_a_song_stop_the_run_with_how_to_get_them():
    missing = DownloadedModel("voice finder", "https://nowhere/model.ckpt", "")
    with pytest.raises(pytest.exit.Exception) as stopped:
        require_song_models((missing,))
    assert str(stopped.value) == f"the voice finder {NO_SONG_MODEL}"


def test_reference_values_need_the_model_they_were_computed_with(tmp_path):
    require_reference_focus_model()  # the project's model is that one
    other = tmp_path / "focus_model.json"
    other.write_bytes(PROJECT_FOCUS_MODEL.read_bytes().replace(b"1", b"2", 1))
    with pytest.raises(pytest.fail.Exception) as failed:
        require_reference_focus_model(other)
    assert str(failed.value) == f"{other} {OTHER_FOCUS_MODEL}"


def test_a_process_of_the_tests_starts_without_torch():
    """What every test imports (the shared fixtures and their helpers) leaves out torch, which
    only the models a song is added with need: it takes a second to import, and a mutation run
    starts a process of the tests for every mutant."""
    imported = "import sys, tests.conftest; print('torch' in sys.modules)"
    run = subprocess.run(
        [sys.executable, "-c", imported], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert run.stdout.strip() == "False"
