"""Stand-ins for what a session talks to: EEG source, music, clock, stop request."""

import shutil
from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np
import soundfile
from brainflow.board_shim import BoardShim

from adamus.config import Board
from adamus.errors import AdamusError
from adamus.realtime.eeg_source import electrodes_of_headset
from adamus.realtime.makeup import MakeupGains
from adamus.realtime.rest_effects import direct_in
from adamus.realtime.song_mixer import Decision
from adamus.session_format import (
    METER_HZ,
    MUSIC_STARTS,
    SOUND_FORMAT,
    START,
    SWITCH,
    MusicFiles,
)
from adamus.song_analysis import rest_of
from adamus.stems import gain_of
from tests.support import stand_in_songs
from tests.support.stand_in_songs import ARTIST, SONG, place_song
from tests.support.synthetic_songs import STEMS
from tests.support.waiting import wait_until

MUSE_2 = 38  # BrainFlow board id
MAKEUP = MakeupGains(makeup=1.25, low_end=1.1, bass=0.9)  # how much its bed is raised at rest
NUDGE_S = 1e-6  # every reading of the stand-in clock moves it on by this much
HELD_S = 60  # of real time: the longest a test holds the readying of a song
CHUNK = 64  # samples a poll of a stand-in source delivers at most
MUSIC_RATE = 8000  # Hz of what the stand-in music records
TONE = 0.25  # the peak of each stem of the stand-in music at a gain of 1
PITCH_HZ = 440  # of the tone of each stem of the stand-in music


TV, SPEAKERS = "TV", "MacBook Pro Speakers"  # the audio outputs of the stand-in Mac


@cache
def rest_of_song() -> dict[str, float]:
    """How the stand-in song plays at rest: worked out by the first test that asks, as the
    analysis takes a second, which every process of the tests would wait for otherwise."""
    return rest_of(stand_in_songs.analysis())


class StandInClock:
    """Deterministic time: ``sleep`` advances it, every reading nudges it forward.

    ``wall_offset`` moves the time of day only, as when the system clock is set:
    the monotonic time goes on as before.
    """

    def __init__(self, start: float = 1_000.0) -> None:
        self.time = start
        self.wall_offset = 0.0

    def now(self) -> float:
        self.time += NUDGE_S
        return self.time + self.wall_offset

    def monotonic(self) -> float:
        self.time += NUDGE_S
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds


class StandInSource:
    """Stands in for the headset: delivers a prepared board matrix in chunks, without waiting.

    When the stream is stopped, ``held_back`` more samples are still handed
    over, like samples that reach a real board between the last poll of the
    main loop and the end of the stream.
    """

    def __init__(self, matrix, chunk=CHUNK, live=False, held_back=0, board_id=MUSE_2):
        board = BoardShim.get_board_descr(board_id)
        self.board_id = board_id
        self.fs = board["sampling_rate"]
        names = electrodes_of_headset(Board("stand-in", board_id, ""))
        self.electrode_rows = dict(zip(names, board["eeg_channels"], strict=False))
        self.timestamp_row = board["timestamp_channel"]
        self.marker_row = board["marker_channel"]
        self.playback_file = None if live else Path("stand_in.csv")
        self.markers: list[tuple[int, float]] = []  # (samples delivered, value)
        self.raw_csv: Path | None = None
        self.stopped = False
        self.closed = False
        self._matrix = np.array(matrix, dtype=np.float64)
        self._chunk = chunk
        self._held_back = held_back
        self._produced = self._matrix.shape[1] - held_back  # what the board produces while polled
        self._delivered = 0
        self._pending_marker: float | None = None

    def start(self, raw_csv: Path) -> None:
        self.raw_csv = Path(raw_csv)

    def read(self) -> np.ndarray:
        end = self._produced if self.stopped else min(self._delivered + self._chunk, self._produced)
        block = self._matrix[:, self._delivered : end]
        if block.shape[1] and self._pending_marker is not None:
            block[self.marker_row, 0] = self._pending_marker
            self._pending_marker = None
        self._delivered = end
        return block.copy()

    @property
    def delivered(self) -> int:
        """Samples handed over so far."""
        return self._delivered

    def insert_marker(self, value: float) -> None:
        self.markers.append((self._delivered, value))
        self._pending_marker = value

    def close(self) -> None:
        self.closed = True

    def stop(self) -> None:
        self.stopped = True
        self._produced = min(self._delivered + self._held_back, self._matrix.shape[1])
        # Like the BrainFlow streamer: every sample the board produced is in the
        # file, one per line, tab-separated, with six decimals.
        assert self.raw_csv is not None, "stopped after it started"
        np.savetxt(self.raw_csv, self._matrix[:, : self._produced].T, delimiter="\t", fmt="%.6f")


class StandInMusic:
    """Stands in for the song player: notes the state it is told at every step and plays
    nothing. It switches as soon as it is told another state, where the player waits for the
    end of a beat. Prepared, it copies the song in the folder ``song`` into the session, as the
    player does, or places the stand-in song there; stopped, it records what it played as long as
    it played, as the player does: its stems as a tone each, as loud as the gain of the state it
    followed then, measured and as each sounded, and the music all of them together."""

    def __init__(
        self, clock: StandInClock, fail_after_steps: int | None = None,
        fail_to_prepare: str = "", song: Path | None = None,
        held: Callable[[], bool] = lambda: False,
    ) -> None:  # fmt: skip
        self.output = SPEAKERS
        self.song = song
        self.states: list[str] = []  # what it was told, step by step
        self.files: MusicFiles | None = None  # it records into, once started
        self.started = self.stopped = 0
        self.problem_said: str | None = None  # as the test sets it
        self.dropouts = 0
        self._clock = clock
        self._began = 0.0
        self._went_on = 0.0  # monotonic: the player counts what it played, not the time of day
        self._fail_after_steps = fail_after_steps
        self._fail_to_prepare = fail_to_prepare
        self._held = held  # whether readying the song goes on, as that of a long one does
        self._made: list[Decision] = []
        self._switched: list[tuple[float, str]] = []  # (s of output, state) as it followed
        self._playing = MUSIC_STARTS

    def prepare(self, song: Path) -> None:
        wait_until(lambda: not self._held(), "the song was never let go", HELD_S)
        if self._fail_to_prepare:
            raise AdamusError(self._fail_to_prepare)
        if self.song is None:
            place_song(song.parent, song.name, title=SONG, artist=ARTIST)
        else:
            shutil.copytree(self.song, song)

    @property
    def rest(self) -> dict[str, float]:
        return rest_of_song()

    @property
    def makeup(self) -> MakeupGains:
        return MAKEUP

    def start(self, files: MusicFiles) -> float:
        self.started += 1
        self.files = files
        self._began = self._clock.now()
        self._went_on = self._clock.monotonic()
        self._made.append(Decision(START, MUSIC_STARTS, 0.0))
        self._switched = [(0.0, MUSIC_STARTS)]
        self._playing = MUSIC_STARTS
        return self._began

    def want(self, state: str) -> None:
        limit = self._fail_after_steps
        if limit is not None and len(self.states) >= limit:
            raise OSError("the output is gone")
        self.states.append(state)
        if state != self._playing:
            out_s = self._clock.now() - self._began
            self._made.append(Decision(SWITCH, state, out_s))  # the song played on so far
            self._switched.append((out_s, state))
            self._playing = state

    def decisions(self) -> list[Decision]:
        made, self._made = self._made, []
        return made

    def problem(self) -> str | None:
        return self.problem_said

    def stop(self) -> None:
        self.stopped += 1
        if self.files is not None and self.stopped == 1:
            played = round((self._clock.monotonic() - self._went_on) * MUSIC_RATE)
            self._write_music(self.files, played)

    def _write_music(self, files: MusicFiles, frames: int) -> None:
        rows, at_rest, gains = [], [], []
        for row in range(round(frames / MUSIC_RATE * METER_HZ)):
            state = [s for at, s in self._switched if at <= row / METER_HZ][-1]
            gains.append([gain_of(name, state, rest_of_song()) for name in STEMS])  # the stand-in's
            rows.append(
                [value for gain in gains[-1] for value in (-TONE * gain, TONE * gain, gain)]
            )
            at_rest.append(1.0 - direct_in(state))
        np.array(rows, dtype=np.float32).tofile(files.stems)
        np.array(at_rest, dtype=np.float32).tofile(files.rest_effects)
        # where in its song it was: on from its start
        (np.arange(len(rows)) / METER_HZ).astype(np.float32).tofile(files.song_positions)
        # each stem as its tone, as loud as its gain in the row each frame lies in, silent past
        # the last row; the music all of them together, as the mixer adds them up
        files.stem_sounds.mkdir()
        music = np.zeros((frames, 2))
        seconds = np.arange(frames) / MUSIC_RATE
        rows_of = (seconds * METER_HZ).astype(int)
        loud = np.array([*gains, [0.0] * len(STEMS)])[np.minimum(rows_of, len(gains))]
        for index, name in enumerate(STEMS):
            tone = TONE * loud[:, index] * np.sin(2 * np.pi * PITCH_HZ * seconds)
            stereo = np.column_stack([tone, tone])
            soundfile.write(files.stem_sound(name), stereo, MUSIC_RATE, subtype=SOUND_FORMAT)
            music += stereo
        music = np.clip(music, -1.0, 1.0)
        soundfile.write(files.recording, music, MUSIC_RATE, subtype=SOUND_FORMAT)


class StopWhen:
    """A stop request that is set as soon as ``condition()`` says so."""

    def __init__(self, condition=lambda: False) -> None:
        self._condition = condition

    def is_set(self) -> bool:
        return self._condition()
