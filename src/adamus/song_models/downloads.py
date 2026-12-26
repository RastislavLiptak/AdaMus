"""The models a song is added with, downloaded as the program starts (preflight): where each is
downloaded from, and the folder of its own it is kept in, models/<its name>/. What each is and does
is told by the module of its name.

They are downloaded a chunk at a time, so that the app can say how far the download is. A model on
disk is checked against the SHA-256 of the one the program was tested with, and downloaded again
when it differs, as a download cut short does. A download that fails is tried again: the server of
the beat tracker broke off 2 of 7 (2026-12-25).
"""

import hashlib
import http.client
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

from adamus import constants as c
from adamus.errors import AdamusError

DOWNLOAD_CHUNK = 1 << 20  # bytes downloaded at a time, and told of as often
DOWNLOAD_TRIES = 3
DOWNLOAD_WAIT_S = 30  # the longest the download waits for the server to answer
PARTIAL = ".part"  # after the name of the file while it is downloaded

#: Told how far a download is: the name of the model, how many of its bytes are here, of how many.
Downloading = Callable[[str, int, int], None]


@dataclass(frozen=True)
class DownloadedModel:
    name: str
    url: str
    sha256: str

    @property
    def path(self) -> Path:
        """Where it is kept, relative to the folder the program runs in: models/<its name>/<the
        name of the file at its URL>."""
        file = PurePosixPath(urlparse(self.url).path).name
        return c.MODELS_DIR / self.name.replace(" ", "_") / file

    def file(self) -> Path:
        """Its file, as the program obtained it as it started."""
        if not self.path.is_file():
            raise AdamusError(f"the {self.name} is missing ({self.path}): start AdaMus again")
        return self.path

    def obtain(self, downloading: Downloading) -> None:
        """Download it when it is not here yet, or another file is in its place."""
        if self.path.is_file() and self._intact(self.path):
            return
        failed: Exception | None = None
        for _ in range(DOWNLOAD_TRIES):
            try:
                self._download(downloading)
                return
            except (OSError, http.client.HTTPException, ValueError) as problem:
                failed = problem
        raise AdamusError(f"the {self.name} could not be downloaded: {failed}") from failed

    def _download(self, downloading: Downloading) -> None:
        """Download it a chunk at a time: put in place only whole and checked, and gone when the
        download is not."""
        partial = self.path.with_name(self.path.name + PARTIAL)
        partial.parent.mkdir(parents=True, exist_ok=True)
        try:
            with (
                urllib.request.urlopen(self.url, timeout=DOWNLOAD_WAIT_S) as answer,
                partial.open("wb") as file,
            ):
                size, done = int(answer.headers["Content-Length"] or 0), 0
                if size <= 0:
                    raise ValueError("the server does not say how large the file is")
                downloading(self.name, done, size)
                for chunk in iter(lambda: answer.read(DOWNLOAD_CHUNK), b""):
                    file.write(chunk)
                    done += len(chunk)
                    downloading(self.name, done, size)
            if not self._intact(partial):
                raise ValueError("another file than the model, or cut short")
            partial.replace(self.path)
        finally:
            partial.unlink(missing_ok=True)

    def _intact(self, path: Path) -> bool:
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest() == self.sha256


STEM_SEPARATOR = DownloadedModel(
    name="stem separator",
    url="https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt",
    sha256="24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e",
)
BEAT_TRACKER = DownloadedModel(
    name="beat tracker",
    url="https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt",
    sha256="8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331",
)
LINE_DETECTOR = DownloadedModel(
    name="line detector",
    url="https://raw.githubusercontent.com/jhuang448/LyricsAlignment-MTL"
    "/dde51396875c65fd4fd4cc8f0c523fffec1002be/checkpoints/checkpoint_BDR",
    sha256="a3955b290311bec16f04253eac328147d444f275f263315490ec5faf1a668fc9",
)
DOWNLOADED_MODELS = (STEM_SEPARATOR, BEAT_TRACKER, LINE_DETECTOR)  # in the order a song needs them
