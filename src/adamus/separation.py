"""The stems of a song, separated from a recording of it by BS-RoFormer SW: its bass, drums, other
instruments, vocals, guitar and piano.

Of the models that can be downloaded it separated the best (2026-12-01, on 25 songs of MoisesDB,
against their own stems): the vocals 11.8 dB SDR, the drums 14.6, the bass 15.4, the guitar 7.1,
the piano 6.7 and the other instruments 4.7 (median), much as MVSep measured it on songs it was
never trained on. What rest plays, all but the drums and the vocals, kept them 21 dB under it
(median; 16 dB in the song that kept them the worst; htdemucs 17 dB), and the stems together are
the song again within 33 dB. Heard blind, its rest could not be told from that of the true
stems. It takes about as long as the song lasts, on the Mac it was measured on.

Its weights (700 MB) are obtained as the program starts (preflight), downloaded from where the
package that runs it downloads them (MODEL_URL), a chunk at a time, so that the app can say how far
the download is; they are kept where the package finds them, outside the project as the weights of
Beat This! are. Who trained them and under what license is not known. Weights on disk are checked
against CHECKPOINT_SHA256, the weights measured above, and downloaded again when they differ, as a
download cut short does.
"""

import hashlib
import itertools
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from adamus.errors import AdamusError

MODEL = "roformer-model-bs-roformer-sw-by-jarredou"  # in the package's list of models
CHECKPOINT_SHA256 = "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e"
MODEL_URL = "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt"
DOWNLOAD_CHUNK = 1 << 20  # bytes downloaded at a time, and told of as often
DOWNLOAD_WAIT_S = 30  # the longest the download waits for the server to answer
PARTIAL = ".part"  # after the name of the weights while they are downloaded
RATE = 44100  # Hz: of the songs it was trained on, and so of those it separates
# A song is separated so many seconds at a time, each piece fading into the next across one window
# of the model: what the GPU holds of a piece grows 0.43 GB a minute, so that a long recording,
# a concert, would not fit in the memory of a Mac whole. In pieces a song of five minutes was
# separated as whole within 33 dB (2026-12-02).
PIECE_S = 240
ONE_SONG_AT_A_TIME = threading.Lock()  # the GPU holds one
MODEL_HINT = "the model that separates a song into its stems could not be downloaded"
MISSING = "the model that separates a song into its stems is missing: start AdaMus again"


Downloading = Callable[[int, int], None]  # told how many bytes of the weights are, of how many


class Told(Protocol):
    """What is told how a separation goes, once the model is ready: how many windows of the song
    are separated, of how many; what it raises stops it."""

    def separating(self, done: int, windows: int) -> None: ...


def stems_of(song: np.ndarray, told: Told) -> dict[str, np.ndarray]:
    """The stems of ``song`` [frames x 2] at RATE by name, each as long as it, separated on the
    GPU where the Mac has one, which is given back the memory it took then: 6 GB for a song of
    a few minutes, kept by torch for what it might compute next, also when the separation
    failed or was stopped, its tensors gone with the traceback that held them. ``told`` is told
    how far it is. Imported here, as the model brings torch, which nothing but separating and
    finding the beats needs."""
    import torch

    on_gpu = torch.backends.mps.is_available()
    with ONE_SONG_AT_A_TIME:
        try:
            return separated(song, "mps" if on_gpu else "cpu", told)
        except RuntimeError as problem:  # torch's, the GPU out of memory among them
            failure: BaseException = AdamusError(
                f"the song could not be separated into its stems: {problem}"
            )
        except BaseException as stopped:  # noqa: BLE001 - raised on below, its traceback let go
            failure = stopped.with_traceback(None)
        finally:
            if on_gpu:
                torch.mps.empty_cache()
    raise failure


def separated(song: np.ndarray, device: str, told: Told) -> dict[str, np.ndarray]:
    import torch
    import yaml
    from bs_roformer import BSRoformer, demix_track
    from ml_collections import ConfigDict

    checkpoint, config_file = model_files()
    config: dict[str, Any] = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    settings: dict[str, Any] = {name: tuple(value) if isinstance(value, list) else value
                                for name, value in config["model"].items()}  # fmt: skip
    model = BSRoformer(**settings)  # its lists are tuples to the model
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    on = torch.device(device)
    model = model.to(on).eval()
    names = config["training"]["instruments"]
    window, overlap = config["inference"]["chunk_size"], config["inference"]["num_overlap"]
    found = {name: np.zeros(song.shape, np.float32) for name in names}
    split = pieces(len(song), PIECE_S * RATE, window)
    windows = sum(windows_in(end - start, window, overlap) for start, end, _ in split)
    told.separating(0, windows)
    separated_so_far = itertools.count(1)

    def counted(part: torch.Tensor) -> torch.Tensor:
        """The model, which separates a window, told of once the GPU has: it works on while
        the CPU goes on, until it is waited for."""
        stems = model(part)
        if on.type == "mps":
            torch.mps.synchronize()
        told.separating(next(separated_so_far), windows)
        return stems

    for start, end, heard in split:
        mixture = torch.from_numpy(song[start:end].T.copy())
        stems, _ = demix_track(ConfigDict(config), counted, mixture, on)
        for name in names:
            found[name][start:end] += stems[name].T * heard[:, None]
    return found


def pieces(frames: int, piece: int, overlap: int) -> list[tuple[int, int, np.ndarray]]:
    """The pieces a song of ``frames`` is separated in, each [start, end) at most ``piece`` long
    and ``overlap`` into the next, and how much of each is heard, frame by frame: across an
    overlap one fades into the next, as much of the one as less of the other."""
    rising = np.arange(1, overlap + 1, dtype=np.float32) / (overlap + 1)
    starts = range(0, max(frames - overlap, 1), piece - overlap)
    found: list[tuple[int, int, np.ndarray]] = []
    for start in starts:
        end = min(start + piece, frames)
        heard = np.ones(end - start, np.float32)
        if start > 0:
            heard[:overlap] = rising
        if end < frames:
            heard[-overlap:] = 1 - rising
        found.append((start, end, heard))
    return found


def windows_in(frames: int, window: int, overlap: int) -> int:
    """How many windows of ``window`` frames the model separates of a piece of ``frames``, each
    ``window // overlap`` after the one before, as the package runs it (bs_roformer.demix_track):
    over the piece lengthened by what the windows overlap at either end, where it is long enough
    for that."""
    step = window // overlap
    border = window - step
    run_over = frames + 2 * border if frames > 2 * border > 0 else frames
    return -(-run_over // step)


def model_files() -> tuple[Path, Path]:
    """The weights of the model, as the program obtained them as it started, and its
    configuration, as the package keeps it."""
    from bs_roformer import ensure_model_assets

    if not weights_file().is_file():
        raise AdamusError(MISSING)
    return ensure_model_assets(MODEL, download_missing=False)


def obtained_weights(downloading: Downloading) -> Path:
    """The weights of the model, downloaded when they are not here yet, or not those of
    CHECKPOINT_SHA256, ``downloading`` told how far the download is."""
    checkpoint = weights_file()
    if not (checkpoint.is_file() and intact(checkpoint)):
        download(checkpoint, downloading)
    return checkpoint


def weights_file() -> Path:
    """Where the package finds the weights, or where it keeps them: the first of its folders."""
    from bs_roformer.download import models_search_dirs
    from bs_roformer.model_registry import MODEL_REGISTRY

    entry = MODEL_REGISTRY.get(MODEL)
    places = [folder / entry.slug / entry.checkpoint for folder in models_search_dirs()]
    return next((place for place in places if place.is_file()), places[0])


def download(checkpoint: Path, downloading: Downloading) -> None:
    """The weights from MODEL_URL into ``checkpoint``, ``downloading`` told how many bytes are, a
    chunk at a time: put in place only whole and checked, and gone when the download is not."""
    partial = checkpoint.with_name(checkpoint.name + PARTIAL)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    try:
        with (
            urllib.request.urlopen(MODEL_URL, timeout=DOWNLOAD_WAIT_S) as answer,
            partial.open("wb") as weights,
        ):
            size, done = int(answer.headers["Content-Length"]), 0
            downloading(done, size)
            for chunk in iter(lambda: answer.read(DOWNLOAD_CHUNK), b""):
                weights.write(chunk)
                done += len(chunk)
                downloading(done, size)
        if not intact(partial):
            raise AdamusError(MODEL_HINT)
        partial.replace(checkpoint)
    except (OSError, TypeError, ValueError) as problem:  # no connection; no size; cut short
        partial.unlink(missing_ok=True)
        raise AdamusError(MODEL_HINT) from problem
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def intact(checkpoint: Path) -> bool:
    with checkpoint.open("rb") as weights:
        return hashlib.file_digest(weights, "sha256").hexdigest() == CHECKPOINT_SHA256
