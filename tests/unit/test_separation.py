"""separation: the stems of a recording, by a model whose weights are downloaded once, checked."""

import hashlib
import itertools
import threading
import time
import urllib.request
import weakref
from typing import Any, ClassVar

import bs_roformer
import numpy as np
import pytest
import torch
import yaml
from bs_roformer.download import CHECKPOINT_URL_OVERRIDES, CHECKSUMS, MODELS_DIR_ENV
from bs_roformer.model_registry import MODEL_REGISTRY
from ml_collections import ConfigDict

from adamus import separation
from adamus.errors import AdamusError
from adamus.separation import (
    MODEL,
    PARTIAL,
    RATE,
    model_files,
    obtained_weights,
    pieces,
    stems_of,
    weights_file,
    windows_in,
)
from tests.support import synthetic_songs as synthetic

WEIGHTS = b"the model"
TOGETHER_DB = 20.0  # how far under the song what its stems together miss of it lies, at least
PIECE_S = 3  # s, of a song the small model separates at once
OVERLAP = 512 * 86  # frames, a second or so: the window of the small model, which it gives whole
# What the app shows when the weights could not be downloaded, are missing, or torch failed.
NOT_DOWNLOADED = "^the model that separates a song into its stems could not be downloaded$"
NO_WEIGHTS = "^the model that separates a song into its stems is missing: start AdaMus again$"
NOT_SEPARATED = "^the song could not be separated into its stems: "


class StoppedError(Exception):
    """What a cancel, or the end of the program, raises as it is told how far it is."""


@pytest.fixture
def offered(monkeypatch, tmp_path):
    """The file the weights are downloaded from, a file of the test, several chunks long; the
    folder the package keeps them in, the test's."""
    monkeypatch.setenv(MODELS_DIR_ENV, str(tmp_path / "models"))
    file = tmp_path / "offered.ckpt"
    monkeypatch.setattr(separation, "MODEL_URL", file.as_uri())
    monkeypatch.setattr(separation, "CHECKPOINT_SHA256", hashlib.sha256(WEIGHTS).hexdigest())
    monkeypatch.setattr(separation, "DOWNLOAD_CHUNK", len(WEIGHTS) // 3)
    return file


def nothing_downloaded_kept() -> bool:
    return not weights_file().exists() and not any(weights_file().parent.glob("*" + PARTIAL))


def test_weights_are_downloaded_once_told_by_their_bytes_and_kept_where_the_package_finds_them(
    offered,
):
    offered.write_bytes(WEIGHTS)
    told: list[tuple[int, int]] = []
    checkpoint = obtained_weights(lambda done, size: told.append((done, size)))
    assert checkpoint == weights_file() and checkpoint.read_bytes() == WEIGHTS
    size = len(WEIGHTS)
    assert told[0] == (0, size) and told[-1] == (size, size) and len(told) > 2, "a chunk at a time"
    again: list[tuple[int, int]] = []
    assert obtained_weights(lambda done, size: again.append((done, size))) == checkpoint
    assert again == []
    weights, config = model_files()
    assert weights == checkpoint and config.is_file()  # the package's own, put beside them


def test_the_weights_are_those_the_package_downloads_and_checks_them_by():
    """Downloaded from where the package that runs them downloads them, and checked against
    what it records of them: a release of it that moved on to other weights is noticed here,
    the weights measured left behind."""
    name = MODEL_REGISTRY.get(MODEL).checkpoint
    assert separation.MODEL_URL == CHECKPOINT_URL_OVERRIDES[name]
    assert separation.CHECKPOINT_SHA256 == CHECKSUMS[name]["sha256"]


def test_weights_on_disk_that_are_not_the_model_are_downloaded_again(offered):
    offered.write_bytes(WEIGHTS)
    weights_file().parent.mkdir(parents=True)
    weights_file().write_bytes(WEIGHTS[:3])  # a download cut short
    assert obtained_weights(ignored).read_bytes() == WEIGHTS


@pytest.mark.parametrize("given", [b"not the model", None])
def test_weights_that_cannot_be_downloaded_whole_say_so_and_leave_nothing(offered, given):
    """Other weights than the model's; none, as without a connection."""
    if given is not None:
        offered.write_bytes(given)
    with pytest.raises(AdamusError, match=NOT_DOWNLOADED):
        obtained_weights(ignored)
    assert nothing_downloaded_kept()


class LostMidway:
    """The answer of a server whose connection is lost after the first chunk of the weights."""

    headers: ClassVar = {"Content-Length": str(len(WEIGHTS))}

    def __init__(self) -> None:
        self.sent = False

    def read(self, size: int) -> bytes:
        if self.sent:
            raise ConnectionResetError("the connection was lost")
        self.sent = True
        return WEIGHTS[:size]

    def __enter__(self) -> "LostMidway":
        return self

    def __exit__(self, *raised: object) -> None:
        return None


def test_a_connection_lost_midway_says_so_and_leaves_nothing(offered, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: LostMidway())
    with pytest.raises(AdamusError, match=NOT_DOWNLOADED):
        obtained_weights(ignored)
    assert nothing_downloaded_kept()


@pytest.mark.parametrize("when", ["before the server answered", "as the weights came"])
def test_a_download_stopped_leaves_nothing(offered, monkeypatch, when):
    """As the end of the program stops it."""
    offered.write_bytes(WEIGHTS)

    def unanswered(url: str, timeout: float) -> None:
        raise StoppedError

    def stopping(done: int, size: int) -> None:
        if done > 0:
            raise StoppedError

    if when == "before the server answered":
        monkeypatch.setattr(urllib.request, "urlopen", unanswered)
    with pytest.raises(StoppedError):
        obtained_weights(stopping)
    assert nothing_downloaded_kept()


def test_a_separation_without_the_weights_says_how_to_get_them(offered):
    with pytest.raises(AdamusError, match=NO_WEIGHTS):
        model_files()


def ignored(done: int, size: int) -> None:
    """Told how far a download is, and does nothing with it."""


@pytest.fixture
def small_model(monkeypatch, tmp_path):
    """A model of the same kind, small and untrained, in place of the downloaded one: a song is
    separated in pieces of a few seconds, each fading into the next across a second."""
    settings: dict[str, Any] = {
        "dim": 8, "depth": 1, "stereo": True, "num_stems": len(synthetic.SEPARATED),
        "time_transformer_depth": 1, "freq_transformer_depth": 1, "dim_head": 8, "heads": 1,
        "flash_attn": False, "mask_estimator_depth": 1,
        "multi_stft_resolutions_window_sizes": [2048, 1024],
    }  # fmt: skip
    as_tuples: dict[str, Any] = {"multi_stft_resolutions_window_sizes": (2048, 1024)}  # as taken
    checkpoint, config = tmp_path / "small.ckpt", tmp_path / "small.yaml"
    torch.save(bs_roformer.BSRoformer(**settings | as_tuples).state_dict(), checkpoint)
    told = {"model": settings,
            "training": {"instruments": list(synthetic.SEPARATED), "target_instrument": None},
            "inference": {"chunk_size": OVERLAP, "num_overlap": 2}}  # fmt: skip
    config.write_text(yaml.safe_dump(told))
    monkeypatch.setattr(separation, "model_files", lambda: (checkpoint, config))
    monkeypatch.setattr(separation, "PIECE_S", PIECE_S)


def stereo(seconds: float) -> np.ndarray:
    frames = round(seconds * RATE)
    return np.random.default_rng(0).uniform(-0.5, 0.5, (frames, 2)).astype(np.float32)


@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::UserWarning")  # the model's own
@pytest.mark.parametrize("seconds", [0.1, PIECE_S, 2.5 * PIECE_S])
def test_the_model_gives_each_stem_as_long_as_the_song_in_the_order_it_names_them(
    small_model, seconds
):
    """And it is told of every window the model separated, of as many as there are."""
    song = stereo(seconds)
    told = synthetic.Told()
    stems = separation.separated(song, "cpu", told)
    assert tuple(stems) == synthetic.SEPARATED
    assert all(stem.shape == song.shape and stem.dtype == np.float32 for stem in stems.values())
    windows = told.windows[0][1]
    assert told.windows == [(done, windows) for done in range(windows + 1)]


@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::UserWarning")  # the model's own
def test_what_the_one_told_raises_stops_the_separation(small_model):
    class Stopping(synthetic.Told):
        def separating(self, done: int, windows: int) -> None:
            if done == 1:
                raise StoppedError

    with pytest.raises(StoppedError):
        stems_of(stereo(2.5 * PIECE_S), Stopping())


@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::UserWarning")  # the model's own
@pytest.mark.parametrize("seconds", [0.1, PIECE_S, 2.5 * PIECE_S])
def test_the_pieces_of_a_song_fade_into_each_other_as_one_sound(monkeypatch, small_model, seconds):
    """Each stem as the model gives it of each piece, here the piece times its place among them,
    so that what the pieces give together is the song times it."""

    def demix_track(config, model, mixture, device):
        part = mixture.numpy()
        return {name: part * (place + 1) for place, name in enumerate(synthetic.SEPARATED)}, None

    monkeypatch.setattr(bs_roformer, "demix_track", demix_track)
    song = stereo(seconds)
    stems = separation.separated(song, "cpu", synthetic.Told())
    for place, name in enumerate(synthetic.SEPARATED):
        assert np.allclose(stems[name], song * (place + 1), atol=1e-6)


@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::UserWarning")  # the model's own
def test_a_window_is_told_of_once_the_gpu_has_separated_it(monkeypatch, small_model):
    """The GPU works on while the CPU goes on: told of before it was waited for, a window would
    be told of as separated long before it is."""
    assert torch.backends.mps.is_available()  # as on every Mac AdaMus runs on
    happened: list[str] = []
    synchronize = torch.mps.synchronize

    def waited() -> None:
        synchronize()
        happened.append("waited")

    class Telling(synthetic.Told):
        def separating(self, done: int, windows: int) -> None:
            happened.append("told")

    monkeypatch.setattr(torch.mps, "synchronize", waited)
    separation.separated(stereo(0.1), "mps", Telling())
    windows = (len(happened) - 1) // 2
    assert windows > 0 and happened == ["told", *["waited", "told"] * windows]


def test_across_an_overlap_one_piece_fades_in_as_evenly_as_the_one_before_fades_out():
    """Each heard more than not at all and less than whole there, both together whole, the
    fade in the mirror of the fade out."""
    overlap = 4
    (_, end, before), (start, _, after), _ = pieces(20, 10, overlap)
    fading_out, fading_in = before[-overlap:], after[:overlap]
    assert end - start == overlap
    assert np.all((fading_in > 0) & (fading_in < 1))
    assert np.allclose(fading_in + fading_out, 1.0)
    assert np.allclose(fading_in, fading_out[::-1])


WINDOW, OVERLAPS = 40, 4  # frames of a window of a model, and how many overlap at a frame
BORDERS = 2 * (WINDOW - WINDOW // OVERLAPS)  # frames: what the windows overlap at either end


@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::UserWarning")  # the package's own
@pytest.mark.parametrize("frames", [1, BORDERS - 1, BORDERS, BORDERS + 1])
def test_the_windows_counted_are_those_the_package_separates(frames):
    """Also of a piece just as long as the windows overlap at either end, longer than which the
    package lengthens it by that."""
    config = ConfigDict({
        "inference": {"chunk_size": WINDOW, "num_overlap": OVERLAPS},
        "training": {"instruments": ["bass"], "target_instrument": None},
    })  # fmt: skip
    separated_windows = itertools.count()

    def model(part: torch.Tensor) -> torch.Tensor:
        next(separated_windows)
        return torch.zeros(1, 1, *part.shape[1:])

    bs_roformer.demix_track(config, model, torch.zeros(2, frames), "cpu")
    assert windows_in(frames, WINDOW, OVERLAPS) == next(separated_windows)


@pytest.mark.parametrize(("gpu", "device"), [(True, "mps"), (False, "cpu")])
def test_a_song_is_separated_on_the_gpu_where_the_mac_has_one(monkeypatch, gpu, device):
    on: list[str] = []

    def separated(song, device, told):
        on.append(device)
        return {}

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: gpu)
    monkeypatch.setattr(separation, "separated", separated)
    stems_of(np.zeros((1, 2), np.float32), synthetic.Told())
    assert on == [device]


@pytest.mark.parametrize("ends", ["separated", "torch fails", "stopped"])
def test_the_gpu_is_given_back_its_memory_after_a_song_is_separated(monkeypatch, ends):
    """Also when torch fails, the GPU out of memory, or the separation is stopped: once the
    traceback is gone, that held what it had computed."""
    assert torch.backends.mps.is_available()  # as on every Mac AdaMus runs on
    held: list[weakref.ref[torch.Tensor]] = []
    emptied: list[bool] = []  # whether what was computed was gone by then
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: emptied.append(held[0]() is None))

    def separated(song, device, told):
        computed = torch.zeros(4, device=device)
        held.append(weakref.ref(computed))
        if ends == "torch fails":
            raise RuntimeError("MPS backend out of memory")
        if ends == "stopped":
            raise StoppedError
        return {"bass": song}

    monkeypatch.setattr(separation, "separated", separated)
    song = np.zeros((1, 2), np.float32)
    if ends == "torch fails":
        with pytest.raises(AdamusError, match=f"{NOT_SEPARATED}MPS backend out of memory$"):
            stems_of(song, synthetic.Told())
    elif ends == "stopped":
        with pytest.raises(StoppedError):
            stems_of(song, synthetic.Told())
    else:
        assert list(stems_of(song, synthetic.Told())) == ["bass"]
    assert emptied == [True]


def test_songs_added_at_once_are_separated_one_after_another(monkeypatch):
    at_once: list[int] = [0, 0]  # now, at most

    def separated(song, device, told):
        at_once[0] += 1
        at_once[1] = max(at_once)
        time.sleep(0.2)
        at_once[0] -= 1
        return {}

    monkeypatch.setattr(separation, "separated", separated)
    both = [
        threading.Thread(target=stems_of, args=(np.zeros((1, 2)), synthetic.Told()))
        for _ in range(2)
    ]
    for thread in both:
        thread.start()
    for thread in both:
        thread.join()
    assert at_once == [0, 1]


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::UserWarning")  # the model's own
def test_the_model_separates_a_song_into_its_six_stems_which_together_are_the_song():
    """With its weights downloaded the first time, 700 MB."""
    mixture = synthetic.stems_audio()["mixture"].astype(np.float32)
    song = np.stack([mixture, mixture], axis=1)
    told = synthetic.Told()
    stems = stems_of(song, told)
    assert told.windows[-1][0] == told.windows[-1][1], "every window told of"
    assert tuple(stems) == synthetic.SEPARATED
    assert all(stem.shape == song.shape and stem.dtype == np.float32 for stem in stems.values())
    missed = song - np.sum(list(stems.values()), axis=0)
    assert 10 * np.log10(np.sum(song**2) / np.sum(missed**2)) > TOGETHER_DB
