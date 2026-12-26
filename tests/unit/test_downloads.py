"""downloads: the models a song is added with, each downloaded once, checked and kept."""

import hashlib
import http.client
import io
import re
import urllib.request
from pathlib import Path

import pytest

from adamus.errors import AdamusError
from adamus.song_models import downloads
from adamus.song_models.downloads import (
    DOWNLOAD_TRIES,
    DOWNLOAD_WAIT_S,
    DOWNLOADED_MODELS,
    DownloadedModel,
)

MODEL = b"the model"
# What the app shows when a model could not be downloaded, or is missing.
NOT_DOWNLOADED = "^the voice finder could not be downloaded: ."  # and why
MISSING = "the voice finder is missing (models/voice_finder/offered.ckpt): start AdaMus again"


class StoppedError(Exception):
    """What the end of the program raises as it is told how far the download is."""


@pytest.fixture
def offered(tmp_path):
    """The file the weights are downloaded from, a file of the test."""
    file = tmp_path / "offered.ckpt"
    file.write_bytes(MODEL)
    return file


@pytest.fixture
def model(monkeypatch, tmp_path, offered):
    """The model ``offered``, downloaded in several chunks, the program running in a folder with
    no models yet."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(downloads, "DOWNLOAD_CHUNK", len(MODEL) // 3)
    return DownloadedModel("voice finder", offered.as_uri(), hashlib.sha256(MODEL).hexdigest())


def ignored(name: str, done: int, size: int) -> None:
    """Told how far a download is, and does nothing with it."""


def nothing_kept(model: DownloadedModel) -> bool:
    folder = model.path.parent
    return not folder.is_dir() or not list(folder.iterdir())


def test_a_model_is_downloaded_once_into_its_own_folder_told_by_its_bytes(model):
    told: list[tuple[str, int, int]] = []
    model.obtain(lambda *said: told.append(said))
    assert model.file() == model.path == Path("models/voice_finder/offered.ckpt")
    assert model.path.read_bytes() == MODEL
    assert [path.name for path in model.path.parent.iterdir()] == ["offered.ckpt"]
    thirds = range(0, len(MODEL) + 1, len(MODEL) // 3)
    assert told == [("voice finder", done, len(MODEL)) for done in thirds]
    told.clear()
    model.obtain(lambda *said: told.append(said))
    assert told == []


def test_a_file_on_disk_that_is_not_the_model_is_downloaded_again(model):
    model.path.parent.mkdir(parents=True)
    model.path.write_bytes(MODEL[:3])  # a download cut short
    model.obtain(ignored)
    assert model.path.read_bytes() == MODEL


class Answer(io.BytesIO):
    """The answer of a server that sends ``sent`` and says it is ``size`` bytes."""

    def __init__(self, sent: bytes, size: str | None = str(len(MODEL))) -> None:
        super().__init__(sent)
        self.headers = {"Content-Length": size}


@pytest.mark.parametrize(
    "given",
    [
        ConnectionResetError("reset"), http.client.BadStatusLine("not HTTP"),
        (b"not model",), (MODEL[:3],), (MODEL, None), (b"", "0"),
    ],
)  # fmt: skip
def test_an_answer_that_is_not_the_model_is_asked_for_again_then_told(model, monkeypatch, given):
    """None, one that is not HTTP, another file, one cut short, of a size not told, empty."""
    waits: list[float] = []

    def answering(url: str, timeout: float) -> Answer:
        waits.append(timeout)
        if isinstance(given, Exception):
            raise given
        return Answer(*given)

    monkeypatch.setattr(urllib.request, "urlopen", answering)
    with pytest.raises(AdamusError, match=NOT_DOWNLOADED):
        model.obtain(lambda name, done, size: done / size)  # as the preflight tells it
    assert waits == [DOWNLOAD_WAIT_S] * DOWNLOAD_TRIES
    assert nothing_kept(model)


def test_a_model_whose_download_broke_off_is_downloaded_again(model, monkeypatch):
    urlopen, answers = urllib.request.urlopen, iter([Answer(MODEL[:3])])
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda url, timeout: next(answers, None) or urlopen(url, timeout=timeout),
    )  # fmt: skip
    model.obtain(ignored)
    assert model.path.read_bytes() == MODEL


@pytest.mark.parametrize("when", ["before the server answered", "as the model came"])
def test_a_download_stopped_leaves_nothing(model, monkeypatch, when):
    """As the end of the program stops it."""

    def unanswered(url: str, timeout: float) -> None:
        raise StoppedError

    def stopping(name: str, done: int, size: int) -> None:
        if done > 0:
            raise StoppedError

    if when == "before the server answered":
        monkeypatch.setattr(urllib.request, "urlopen", unanswered)
    with pytest.raises(StoppedError):
        model.obtain(stopping)
    assert nothing_kept(model)


def test_a_model_missing_when_it_is_needed_says_how_to_get_it(model):
    with pytest.raises(AdamusError, match=re.escape(MISSING)):
        model.file()


def test_every_model_named_is_downloaded():
    named = [thing for thing in vars(downloads).values() if isinstance(thing, DownloadedModel)]
    assert named == list(DOWNLOADED_MODELS)


@pytest.mark.parametrize("model", DOWNLOADED_MODELS, ids=lambda model: model.name)
def test_the_models_kept_are_those_measured(model):
    def not_downloaded(name: str, done: int, size: int) -> None:
        raise AssertionError("the file kept is not the one the program names")

    model.obtain(not_downloaded)
