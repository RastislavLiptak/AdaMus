"""A long sound given to a model piece by piece, for the memory."""

import numpy as np


def pieces(frames: int, piece: int, overlap: int) -> list[tuple[int, int, np.ndarray]]:
    """The pieces ``frames`` of a song are given to a model in, each [start, end) at most
    ``piece`` long and ``overlap`` into the next, and how much of each is heard, frame by frame:
    across an overlap one fades into the next, as much of the one as less of the other."""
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
