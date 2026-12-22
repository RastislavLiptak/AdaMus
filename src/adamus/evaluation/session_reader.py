"""Reading a session folder back, for metrics and statistics.

A session keeps a copy of the configuration it ran with. It is read as it was written, not
against the configuration the program takes today, which may have changed since; only its
protocol is checked, as the evaluation is made of it.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from adamus import constants as c
from adamus.config import Block, parse_protocol, read_yaml
from adamus.detection.signal_processing import Steps
from adamus.errors import AdamusError
from adamus.protocol import BlockSpan, block_spans
from adamus.session_format import (
    EVENT_MUSIC_START,
    METER,
    OCCLUSION,
    RAW_SEPARATOR,
    Event,
    Meta,
    MusicFiles,
    Tick,
    read_json,
    read_jsonl,
    read_log_line,
    read_music_line,
)
from adamus.song_library import song_in

NOT_COMPLETE = "is not a complete session folder"


@dataclass(frozen=True)
class SessionFolder:
    directory: Path
    settings: dict[str, Any]  # the configuration the session ran with, as written
    protocol: list[Block]
    meta: Meta
    ticks: list[Tick]
    events: list[Event]

    @property
    def fs(self) -> int:
        return int(self.meta["fs"])

    @property
    def steps(self) -> Steps:
        return Steps.at(self.fs)

    @property
    def spans(self) -> list[BlockSpan]:
        return block_spans(self.protocol, self.fs)

    @property
    def begun_spans(self) -> list[BlockSpan]:
        """The blocks the session got to: those begun by its last step."""
        end = self.ticks[-1]["n_end"] if self.ticks else 0
        return [span for span in self.spans if span.start < end]

    @property
    def evaluation_spans(self) -> list[BlockSpan]:
        """The REST and FOCUS blocks."""
        return [s for s in self.spans if s.label != c.FREE]

    @property
    def music(self) -> MusicFiles:
        """Where its music is recorded."""
        return MusicFiles.in_folder(self.directory)

    def event(self, kind: str) -> Event | None:
        """The first event of a kind, or None."""
        return next((event for event in self.events if event["type"] == kind), None)

    @property
    def music_began(self) -> float | None:
        """When the first frame of the music went to the output; None when it never did."""
        began = self.event(EVENT_MUSIC_START)
        return None if began is None else float(began["t"])

    @property
    def song(self) -> Path | None:
        """The folder of the song the music played, as the session keeps it; None when the
        music never began (its song is copied before the session starts, which may fail)."""
        folder = self.directory / c.SONG_DIR
        began = self.music_began is not None and (folder / c.FILE_SONG).is_file()
        return folder if began else None

    def stem_meter(self) -> tuple[list[str], np.ndarray] | None:
        """The stems of the song the music played, in their order, and how each played, row by
        row of stems.f32 [rows x stems x METER]; None without the song or the meter. A last row
        cut short, as when the session ended mid-write, is left out."""
        path = self.music.stems
        if self.song is None or not path.is_file():
            return None
        names = list(song_in(self.song).stems)
        values = np.fromfile(path, dtype=np.float32)
        width = len(names) * len(METER)
        return names, values[: len(values) // width * width].reshape(-1, len(names), len(METER))

    def rest_effects(self) -> tuple[list[str], np.ndarray] | None:
        """The effects at rest the music went through, in their order, and how far it was
        through them at the end of each row of its stems' meter (session_format); None when it
        never began or was not measured so. A session from before they were named went through
        its occlusion alone, measured in occlusion.f32."""
        began = self.event(EVENT_MUSIC_START)
        if began is None:
            return None
        path = self.music.rest_effects if "effects" in began else self.directory / c.FILE_OCCLUSION
        if not path.is_file():
            return None
        return began.get("effects", [OCCLUSION]), np.fromfile(path, dtype=np.float32)

    def song_positions(self) -> np.ndarray | None:
        """Where in its song the music was as each row of its stems' meter began (seconds,
        session_format); None from before they were recorded."""
        path = self.music.song_positions
        if not path.is_file():
            return None
        return np.fromfile(path, dtype=np.float32)

    def music_moves(self) -> list[tuple[float, str, float]]:
        """What the music did, as adamus.log says (session_format.MUSIC_LOG): when it was
        written (time of day), what it did, and where in its song it was then (seconds); none
        without the log."""
        path = self.directory / c.FILE_LOG
        if not path.is_file():
            return []
        moves = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            read = read_log_line(line)
            music = None if read is None else read_music_line(read[1])
            if read is not None and music is not None:
                did, _, place = music
                moves.append((read[0], did, place))
        return moves

    def controlled_ticks(self) -> list[Tick]:
        """Valid steps: the steps that set a new f."""
        return [tick for tick in self.ticks if tick["valid"] and tick["f"] is not None]

    def block_f(self, span: BlockSpan) -> list[float]:
        """f of the valid full steps of one block."""
        return [
            f
            for tick in self.controlled_ticks()
            if (f := tick["f"]) is not None
            and tick["block_index"] == span.index
            and tick["full_window"]
        ]

    def raw_samples(self) -> np.ndarray:
        """Every whole row of raw.csv [rows x samples]: none when the session ended before its
        first sample, as BrainFlow then writes an empty raw.csv or none at all."""
        path = self.directory / c.FILE_RAW
        if not path.is_file() or path.stat().st_size == 0:
            return np.empty((0, 0))
        whole_rows = path.read_bytes().count(c.LINE_END.encode())  # not a last row cut short
        try:  # numpy reads the nan and inf that a recording may hold; BrainFlow does not
            samples: np.ndarray = np.loadtxt(
                path, delimiter=RAW_SEPARATOR, ndmin=2, max_rows=whole_rows
            ).T
        except (OSError, ValueError) as problem:
            raise AdamusError(f"{self.directory} {NOT_COMPLETE}: {problem}") from problem
        return samples

    def control_latencies(self) -> list[float]:
        """Control latency: t_sent - t_eeg of every step that was sent, in seconds."""
        return [t["t_sent"] - t["t_eeg"] for t in self.ticks if t["t_sent"] is not None]


def load_session_folder(directory: Path) -> SessionFolder:
    directory = Path(directory)
    try:
        settings = read_yaml(directory / c.FILE_CONFIG)
        return SessionFolder(
            directory,
            settings,
            parse_protocol(settings.get("protocol")),
            read_json(directory / c.FILE_META),
            read_jsonl(directory / c.FILE_TICKS),
            read_jsonl(directory / c.FILE_EVENTS),
        )
    except (AdamusError, OSError, ValueError) as problem:
        raise AdamusError(f"{directory} {NOT_COMPLETE}: {problem}") from problem
