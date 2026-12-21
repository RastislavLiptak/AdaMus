"""Plays a song of the library on an audio output, its stems mixed as the state wants them, and
records what it plays. It plays its own copy of the song, which the session keeps: the library
may change the song, or delete it, while it plays and later.

The output asks for audio in its own thread (sounddevice's callback): the mixer renders it there,
and a thread of the player writes the same audio into the session's recording, how each stem played
into its meter and how far the music was through its effects at rest into their own, so that the
output never waits for the disk. A failure in the output's thread is kept and told by ``problem``,
and so is an output that has gone from the Mac, as Core Audio tells it. Each block the output had to
play before it was ready (a dropout) is counted.
"""

import contextlib
import queue
import threading
import time
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import sounddevice
import soundfile

from adamus.errors import AdamusError
from adamus.realtime.rest_effects import RestEffects, makeup_gains, melody_at_rest
from adamus.realtime.song_mixer import Decision, Mixer
from adamus.song_analysis import Analysis, rest_of
from adamus.song_library import CHANNELS, FULL_SCALE, Library, analysis_in, stems_in
from adamus.song_map import SongMap, map_of
from adamus.stems import VOICE

RECORDING_FORMAT = "PCM_16"
# The output's buffer. Its own lowest (28 ms here) would leave a 10 ms turn for each block, and
# the session's own work may hold Python longer than that; a switch waits for a beat anyway.
LATENCY_S = 0.1
WATCH_S = 1.0  # how often the output is looked for while the music plays


def output_index(name: str) -> int:
    """PortAudio's number of the output ``name``. PortAudio lists the devices once, when it
    starts, so it is started again first: headphones plugged in since are then there too. The
    player plays one song at a time, so no stream is open meanwhile."""
    # how sounddevice's own documentation reads the devices again
    sounddevice._terminate()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    sounddevice._initialize()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    for index, device in enumerate(sounddevice.query_devices()):
        if device["name"] == name and device["max_output_channels"] >= CHANNELS:
            return index
    raise AdamusError(f"{name} is not connected, or does not play in stereo")


class SongPlayer:
    """One song played once, on one output, into one recording."""

    def __init__(
        self, library: Library, song_id: str, output: str, outputs: Callable[[], Collection[str]]
    ) -> None:
        self.output = output
        self._library = library
        self._song_id = song_id
        self._outputs = outputs  # the names of the outputs the Mac has now
        self._mixer: Mixer | None = None
        self._index = self._rate = 0  # of the output, and its rate, once prepared
        self.makeup = 1.0  # how much the bed of the song is raised at rest, once prepared
        self.bass = 1.0  # and how much the bass of that bed is raised
        self._stream: sounddevice.OutputStream | None = None
        # what was played, how each stem played and how far the music was through its effects
        # at rest, block by block; None ends the recording
        self._recording: queue.SimpleQueue[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = (
            queue.SimpleQueue()
        )
        self._writer: threading.Thread | None = None
        self._failure: str | None = None  # of the output's thread
        self.dropouts = 0  # blocks the output wanted before they were ready
        self._looked_at = 0.0  # on the monotonic clock
        self._lost = False

    def prepare(self, song: Path) -> None:
        """Copy the song into the new folder ``song``, decode its stems at the rate of the output,
        which must be connected, and find what the music may do in it (song_map)."""
        self._index = output_index(self.output)
        self._rate = int(sounddevice.query_devices(self._index)["default_samplerate"])
        self._library.copy(self._song_id, song)
        stems, analysis = stems_in(song, self._rate), analysis_in(song)
        self.makeup, self.bass = makeup_gains(stems, rest_of(analysis), self._rate)
        song_map = song_map_of(stems, analysis, self._rate, self.makeup, self.bass)
        effects = RestEffects(self._rate, self.makeup, self.bass)
        self._mixer = Mixer(stems, self._rate, analysis, effects, song_map)

    @property
    def rest(self) -> dict[str, float]:
        """How loud the stems of the song prepared that play at rest play there."""
        assert self._mixer is not None, "prepared"
        return self._mixer.rest

    def start(self, recording: Path, stems: Path, rest_effects: Path) -> float:
        """Begin the song prepared at rest, recorded into ``recording``, its stems measured into
        ``stems`` and how far it was through its effects at rest into ``rest_effects``; when the
        first frame was handed to the output (time of day)."""
        assert self._mixer is not None, "prepared"
        index, rate = self._index, self._rate
        with contextlib.ExitStack() as opened:  # all closed if one cannot be opened
            files = (
                opened.enter_context(soundfile.SoundFile(recording, "w", rate, CHANNELS,
                                                         RECORDING_FORMAT)),
                opened.enter_context(stems.open("wb")),
                opened.enter_context(rest_effects.open("wb")),
            )  # fmt: skip
            opened.pop_all()  # the writer closes them
        self._writer = threading.Thread(target=self._write, args=files, name="music-recording")
        self._writer.start()
        self._stream = sounddevice.OutputStream(
            samplerate=rate, device=index, channels=CHANNELS, dtype="float32", latency=LATENCY_S,
            callback=self._play,
        )  # fmt: skip
        self._stream.start()
        return time.time()

    def want(self, state: str) -> None:
        assert self._mixer is not None, "the music plays"
        self._mixer.want(state)

    def decisions(self) -> list[Decision]:
        """What the music did since the last call."""
        assert self._mixer is not None, "the music plays"
        made = self._mixer.decisions
        return [made.get_nowait() for _ in range(made.qsize())]  # what comes meanwhile waits

    def problem(self) -> str | None:
        """Why the music is not heard, if it is not: its output failed or has gone."""
        if self._failure is not None:
            return self._failure
        now = time.monotonic()
        if not self._lost and now - self._looked_at >= WATCH_S:
            self._looked_at = now
            self._lost = self.output not in self._outputs()
        if self._lost:
            return (
                f"The audio output {self.output} was disconnected, so the music could not be heard."
            )
        return None

    def stop(self) -> None:
        """End the music and its recording; whatever of them was started."""
        if self._stream is not None:
            with contextlib.suppress(sounddevice.PortAudioError):  # an output gone stops anyway
                self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._writer is not None:
            self._recording.put(None)
            self._writer.join()
            self._writer = None

    def _play(self, out: np.ndarray, frames: int, _time: Any, status: Any) -> None:
        """The output's thread: the next ``frames`` of the music, and a copy for the recording."""
        assert self._mixer is not None
        if status and status.output_underflow:  # the block before came too late
            self.dropouts += 1
        try:
            block = self._mixer.render(frames)
        except Exception as failure:  # noqa: BLE001 - kept for the session, which ends then
            self._failure = f"The music failed: {type(failure).__name__}: {failure}"
            out.fill(0)
            raise sounddevice.CallbackAbort from failure
        out[:] = block
        if self._failure is None:  # nothing writes it any more once the recording failed
            self._recording.put((block, *self._mixer.measured()))

    def _write(self, sound: soundfile.SoundFile, meter: BinaryIO, rest_effects: BinaryIO) -> None:
        """The player's thread: what the output was given, into the recording, how each stem
        played, into its meter, and how far the music was through its effects at rest, into
        their own, until the end. A recording that cannot be written (a full disk) is kept as
        the failure, which ends the session: the music is not recorded."""
        try:
            with sound, meter, rest_effects:
                while True:  # until stop() sends None
                    played = self._recording.get()
                    if played is None:
                        return
                    sound.write(played[0])
                    meter.write(played[1].tobytes())
                    rest_effects.write(played[2].tobytes())
        except Exception as failure:  # noqa: BLE001 - kept for the session, which ends then
            self._failure = f"The music could not be recorded: {type(failure).__name__}: {failure}"


def song_map_of(
    stems: dict[str, np.ndarray], analysis: Analysis, rate: int, makeup: float, bass: float
) -> SongMap:
    """What the music may do in the song ``analysis`` tells (song_map), its ``stems`` at ``rate``
    heard at rest through the effects at rest, raised by ``makeup`` and its bass by ``bass``."""
    melody = melody_at_rest(stems, rest_of(analysis), rate, makeup, bass, analysis.beats)
    return map_of(analysis, band_of(stems), rate, melody)


def band_of(stems: dict[str, np.ndarray]) -> np.ndarray:
    """The band of a song, all its stems but the vocals (16-bit [frames x 2] each), mono."""
    band = [stem.astype(np.float32).mean(axis=1) for name, stem in stems.items() if name != VOICE]
    return sum(band, np.zeros(len(next(iter(stems.values()))), np.float32)) / FULL_SCALE
