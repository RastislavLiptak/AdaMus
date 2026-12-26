"""Where the tests find the files of the project, whatever folder pytest was started in."""

import hashlib
from pathlib import Path

import pytest

from adamus import constants as c
from adamus.datasets import datasets_in
from adamus.song_models.downloads import DOWNLOADED_MODELS, DownloadedModel

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / c.FILE_CONFIG
DATASETS = ROOT / c.DATASETS_DIR
PROJECT_FOCUS_MODEL = ROOT / c.FOCUS_MODEL_PATH  # trained by the program on its first start
NO_FOCUS_MODEL = "the focus models are not trained yet: start AdaMus once, it trains them"
NO_SONG_MODEL = "is not downloaded yet: start AdaMus once, it downloads it"
# The reference values of the tests were computed with exactly this model file.
REFERENCE_FOCUS_MODEL_SHA256 = "60049ee220a08cb31309f56b24162ce6ca531329323eb44972510846ac1cb0ec"
OTHER_FOCUS_MODEL = (
    "is not the model the reference values were computed with: compute them again with it"
    " and put its sha256 into REFERENCE_FOCUS_MODEL_SHA256"
)


def require_focus_model(path: Path = PROJECT_FOCUS_MODEL) -> None:
    """Stop the test run when the program has not trained its models yet. The tests never
    train them themselves: that downloads gigabytes, and under a mutant it would do so into
    the project."""
    if not path.is_file():
        pytest.exit(f"{path}: {NO_FOCUS_MODEL}")


def require_song_models(models: tuple[DownloadedModel, ...] = DOWNLOADED_MODELS) -> None:
    """Stop the test run when the program has not downloaded the models a song is added with yet,
    as with the models it trains."""
    for model in models:
        if not (ROOT / model.path).is_file():
            pytest.exit(f"the {model.name} {NO_SONG_MODEL}")


def require_reference_focus_model(path: Path = PROJECT_FOCUS_MODEL) -> None:
    """Fail at once, saying why, when the models differ from those of the reference values;
    otherwise every reference test would fail on its own, looking like a fault of the
    program."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_FOCUS_MODEL_SHA256:
        pytest.fail(f"{path} {OTHER_FOCUS_MODEL}")


def shipped_datasets(root: Path = DATASETS) -> list[Path]:
    """The datasets that come with the project; the operator's own recordings are left out."""
    return [dataset for dataset in datasets_in(root) if dataset.name != c.OWN_RECORDINGS]


def what_the_program_keeps(root: Path = ROOT) -> list[tuple[str, int, int]]:
    """Every file of the project's sessions and data, and its models, with size and time of
    change: what a test must never write to."""
    files = [
        *(root / c.SESSIONS_DIR).rglob("*"),
        *(root / c.DATASETS_DIR).rglob("*"),
        root / c.FOCUS_MODEL_PATH,
        *(root / model.path for model in DOWNLOADED_MODELS),
    ]
    return sorted(
        (str(path.relative_to(root)), path.stat().st_size, path.stat().st_mtime_ns)
        for path in files
        if path.is_file()
    )
