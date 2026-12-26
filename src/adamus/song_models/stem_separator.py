"""The model that separates a recording of a song into its stems, BS-RoFormer SW: its bass, drums,
other instruments, vocals, guitar and piano.

Of the models that can be downloaded it separated the best (2026-12-01, on 25 songs of MoisesDB,
against their own stems): the vocals 11.8 dB SDR, the drums 14.6, the bass 15.4, the guitar 7.1,
the piano 6.7 and the other instruments 4.7 (median), much as MVSep measured it on songs it was
never trained on. What rest plays, all but the drums and the vocals, kept them 21 dB under it
(median; 16 dB in the song that kept them the worst; htdemucs 17 dB), and the stems together are
the song again within 33 dB. Heard blind, its rest could not be told from that of the true
stems. It takes about as long as the song lasts, on the Mac it was measured on.
"""

import itertools
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from adamus.errors import AdamusError
from adamus.song_models.downloads import STEM_SEPARATOR
from adamus.song_models.pieces import pieces

STEM_SEPARATOR_CONFIG = "BS-Rofo-SW-Fixed.yaml"  # of the model, in the package that runs it
RATE = 44100  # Hz: of the songs it was trained on, and so of those it separates
# A song is separated so many seconds at a time, each piece fading into the next across one window
# of the model: what the GPU holds of a piece grows 0.43 GB a minute, so that a long recording,
# a concert, would not fit in the memory of a Mac whole. In pieces a song of five minutes was
# separated as whole within 33 dB (2026-12-02).
PIECE_S = 240
ONE_SONG_AT_A_TIME = threading.Lock()  # the GPU holds one


class Told(Protocol):
    """What is told how a separation goes, once the model is ready: how many windows of the song
    are separated, of how many; what it raises stops it."""

    def separating(self, done: int, windows: int) -> None: ...


def stems_of(song: np.ndarray, told: Told) -> dict[str, np.ndarray]:
    """The stems of ``song`` [frames x 2] at RATE by name, each as long as it, separated on the
    GPU where the Mac has one, which is given back the memory it took then: 6 GB for a song of
    a few minutes, kept by torch for what it might compute next, also when the separation
    failed or was stopped, its tensors gone with the traceback that held them. ``told`` is told
    how far it is. Imported here, as the model brings torch, which nothing but the models
    needs."""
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

    weights, config_file = separator_files()
    config: dict[str, Any] = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    settings: dict[str, Any] = {name: tuple(value) if isinstance(value, list) else value
                                for name, value in config["model"].items()}  # fmt: skip
    separator = BSRoformer(**settings)  # its lists are tuples to the model
    separator.load_state_dict(torch.load(weights, map_location="cpu"))
    on = torch.device(device)
    separator = separator.to(on).eval()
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
        stems = separator(part)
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


def windows_in(frames: int, window: int, overlap: int) -> int:
    """How many windows of ``window`` frames the model separates of a piece of ``frames``, each
    ``window // overlap`` after the one before, as the package runs it (bs_roformer.demix_track):
    over the piece lengthened by what the windows overlap at either end, where it is long enough
    for that."""
    step = window // overlap
    border = window - step
    run_over = frames + 2 * border if frames > 2 * border > 0 else frames
    return -(-run_over // step)


def separator_files() -> tuple[Path, Path]:
    """The weights of the model and its configuration, which the package that runs it brings."""
    from bs_roformer.download import PACKAGE_ROOT

    return STEM_SEPARATOR.file(), PACKAGE_ROOT / "configs" / STEM_SEPARATOR_CONFIG
