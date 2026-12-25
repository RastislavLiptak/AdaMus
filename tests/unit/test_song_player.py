"""song_player: a song played on an output and recorded, without a sound: a stand-in takes the
output's place and asks for the audio as an output does."""

from types import SimpleNamespace

import numpy as np
import pytest
import sounddevice
import soundfile

from adamus import constants as c
from adamus.errors import AdamusError
from adamus.realtime import song_player
from adamus.realtime.makeup import MakeupGains, makeup_gains
from adamus.realtime.rest_effects import RestEffects, bed_at_rest
from adamus.realtime.song_player import SongPlayer, output_index
from adamus.session_format import METER, METER_HZ, START, STEM_SOUND_SUFFIX, SWITCH, MusicFiles
from adamus.song_analysis import rest_of
from adamus.song_library import CHANNELS, FULL_SCALE, Library, analysis_in, stems_in
from tests.support import stand_in_songs
from tests.support.stand_in_outputs import stand_in_output
from tests.support.stand_in_songs import SONG, place_song
from tests.support.synthetic_songs import STEMS

OUTPUT, OTHER = "Speakers", "Microphone"
DEVICE_RATE = 48000
BLOCK = 1024  # frames the stand-in output asks for at a time
BLOCKS = 60  # longer than the music takes to rise to where it plays at rest


class StandInOutput:
    """An output stream that asks for audio only when the test says so."""

    made: list["StandInOutput"] = []

    def __init__(self, samplerate, device, channels, dtype, latency, callback):
        self.rate, self.device, self.callback = samplerate, device, callback
        self.channels, self.dtype = channels, dtype  # of the buffers it hands the callback
        self.given: list[np.ndarray] = []
        self.started = self.stopped = self.closed = False
        StandInOutput.made.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True

    def ask(self, blocks: int) -> None:
        for _ in range(blocks):
            out = np.zeros((BLOCK, self.channels), dtype=self.dtype)
            self.callback(out, BLOCK, None, None)
            self.given.append(out)


DEVICES = [
    {"name": OTHER, "max_output_channels": 0, "default_samplerate": 44100.0},
    {"name": OUTPUT, "max_output_channels": 2, "default_samplerate": float(DEVICE_RATE)},
]


@pytest.fixture(autouse=True)
def asked_by_the_test(monkeypatch):
    StandInOutput.made = []
    stand_in_output(monkeypatch, StandInOutput, DEVICES)


@pytest.fixture
def player(tmp_path):
    """Stopped at the end also when the test fails: its recording's thread would otherwise
    keep the tests from ending."""
    place_song(tmp_path / "library")
    player = SongPlayer(Library(tmp_path / "library"), SONG, OUTPUT, lambda: [OUTPUT])
    yield player
    player.stop()


def test_the_band_is_every_stem_but_the_vocals_in_mono_against_full_scale():
    stems = {"drums": np.array([[1000, 3000]] * 4, dtype=np.int16),
             "bass": np.array([[1000, 1000]] * 4, dtype=np.int16),
             "vocals": np.array([[5000, 5000]] * 4, dtype=np.int16)}  # fmt: skip
    band = song_player.band_of(stems)
    assert band.dtype == np.float32 and band == pytest.approx(np.full(4, 3000 / FULL_SCALE))


def test_the_output_is_found_by_its_name_among_those_that_play_stereo():
    assert output_index(OUTPUT) == 1
    for name in (OTHER, "Headphones"):
        with pytest.raises(AdamusError) as told:
            output_index(name)
        assert str(told.value) == f"{name} is not connected, or does not play in stereo"


def test_an_output_plugged_in_since_portaudio_started_is_found(monkeypatch):
    """PortAudio lists the devices when it starts, and starting it while it runs only counts
    one more user of it: it is ended first, then started again, and lists them anew."""
    headphones = {"name": "Headphones", "max_output_channels": 2, "default_samplerate": 44100.0}
    listed = list(DEVICES)  # when it started, before the headphones were plugged in
    users = [1]  # sounddevice started it when it was imported

    def terminate():
        users[0] -= 1

    def initialize():
        if users[0] == 0:
            listed[:] = [*DEVICES, headphones]
        users[0] += 1

    monkeypatch.setattr(sounddevice, "_terminate", terminate)
    monkeypatch.setattr(sounddevice, "_initialize", initialize)
    monkeypatch.setattr(sounddevice, "query_devices", lambda index=None: listed)
    assert output_index("Headphones") == len(DEVICES)
    assert users == [1]  # running for the player, as before


def test_what_the_output_is_given_is_recorded_as_it_was_given(player, tmp_path):
    wav = MusicFiles.in_folder(tmp_path).recording
    player.prepare(tmp_path / "song")
    player.start(MusicFiles.in_folder(tmp_path))
    stream = StandInOutput.made[-1]
    assert (stream.rate, stream.device, stream.started) == (DEVICE_RATE, 1, True)
    stream.ask(40)
    player.stop()
    assert stream.stopped and stream.closed
    recorded, rate = soundfile.read(wav, dtype="float32")
    given = np.vstack(stream.given)
    assert rate == DEVICE_RATE and recorded.shape == given.shape
    assert np.abs(recorded - given).max() < 1 / 2**14  # stored in 16 bits
    assert np.abs(given).max() > 0  # the song, at its rest, was played
    assert [d.kind for d in player.decisions()] == [START]


def test_the_effects_at_rest_raise_the_bed_by_its_makeup_gains(player, tmp_path, monkeypatch):
    given = []

    class Given(RestEffects):
        def __init__(self, rate: int, stems: int, makeup: MakeupGains) -> None:
            super().__init__(rate, stems, makeup)
            given.append((stems, makeup))

    monkeypatch.setattr(song_player, "RestEffects", Given)
    song = tmp_path / "song"
    player.prepare(song)
    rest, stems = rest_of(analysis_in(song)), stems_in(song, DEVICE_RATE)
    makeup = makeup_gains(stems, rest, bed_at_rest(stems, rest, DEVICE_RATE), DEVICE_RATE)
    assert given == [(len(STEMS), makeup)]
    assert makeup.makeup > 1.0  # the bed loses loudness through the effects
    assert player.makeup == makeup  # told as the music starts


def test_the_stems_of_the_bed_are_told_as_loud_as_the_song_plays_them_at_rest(player, tmp_path):
    song = tmp_path / "song"
    player.prepare(song)
    assert player.rest == rest_of(analysis_in(song))


def test_how_each_stem_played_its_effects_at_rest_and_where_in_the_song_it_was_are_measured(
    player, tmp_path
):
    files = MusicFiles.in_folder(tmp_path)
    player.prepare(tmp_path / "song")
    player.start(files)
    StandInOutput.made[-1].ask(BLOCKS)
    player.stop()
    rows = np.fromfile(files.stems, dtype=np.float32).reshape(-1, len(STEMS), len(METER))
    assert len(rows) == BLOCKS * BLOCK // (DEVICE_RATE // METER_HZ)  # every slice played
    measured = np.fromfile(files.rest_effects, dtype=np.float32)
    assert np.array_equal(measured, np.ones(len(rows)))  # all through them at rest
    positions = np.fromfile(files.song_positions, dtype=np.float32).astype(float)
    assert len(positions) == len(rows)
    assert np.diff(positions) == pytest.approx(1 / METER_HZ, abs=1e-5)  # on through the song
    gains = dict(zip(STEMS, rows[-1, :, 2], strict=True))  # in the order of the song
    rest = rest_of(stand_in_songs.analysis())  # its bed: the bass and the other instruments
    assert gains == pytest.approx({name: rest.get(name, 0.0) for name in STEMS})  # risen to rest
    other, drums = (rows[:, STEMS.index(name)] for name in ("other", "drums"))
    assert np.all(other[:, 0] <= other[:, 1]) and other[:, 1].max() > 0
    assert np.all(drums[:, :2] == 0)


def test_the_sound_of_each_stem_is_recorded_by_its_name_as_long_as_the_music(player, tmp_path):
    files = MusicFiles.in_folder(tmp_path)
    player.prepare(tmp_path / "song")
    player.start(files)
    StandInOutput.made[-1].ask(40)
    player.stop()
    music = soundfile.info(str(files.recording))
    played = {name: soundfile.read(files.stem_sound(name), dtype="float32") for name in STEMS}
    assert sorted(path.name for path in files.stem_sounds.iterdir()) == sorted(
        name + STEM_SOUND_SUFFIX for name in STEMS
    )
    assert {rate for _, rate in played.values()} == {music.samplerate}
    assert {sound.shape for sound, _ in played.values()} == {(music.frames, CHANNELS)}
    assert np.abs(played["other"][0]).max() > 0  # the bed plays at rest
    assert np.all(played["drums"][0] == 0)  # the drums do not


def test_the_music_follows_the_state_it_is_told(player, tmp_path):
    player.prepare(tmp_path / "song")
    player.start(MusicFiles.in_folder(tmp_path))
    stream = StandInOutput.made[-1]
    stream.ask(10)
    player.want(c.FOCUS)
    stream.ask(40)
    player.stop()
    switches = [d for d in player.decisions() if d.kind == SWITCH]
    assert switches and switches[0].state == c.FOCUS
    peak = [
        np.abs(np.concatenate(blocks)).max() for blocks in (stream.given[:10], stream.given[-20:])
    ]
    assert peak[1] > 1.5 * peak[0]  # the clicks of the drums over the bed of the bass and the other


def test_a_block_the_output_played_before_it_was_ready_is_counted(player, tmp_path):
    player.prepare(tmp_path / "song")
    player.start(MusicFiles.in_folder(tmp_path))
    stream = StandInOutput.made[-1]
    late, on_time = SimpleNamespace(output_underflow=True), SimpleNamespace(output_underflow=False)
    for status in (late, on_time, late, None):
        stream.callback(np.zeros((BLOCK, 2), dtype=np.float32), BLOCK, None, status)
    player.stop()
    assert player.dropouts == 2


def test_a_failure_of_the_music_is_told_and_the_output_gets_silence(player, tmp_path, monkeypatch):
    player.prepare(tmp_path / "song")
    player.start(MusicFiles.in_folder(tmp_path))
    stream = StandInOutput.made[-1]

    def broken(frames):
        raise ValueError("broken")

    monkeypatch.setattr(player._mixer, "render", broken)
    out = np.ones((BLOCK, 2), dtype=np.float32)  # what it played before, still in its buffer
    with pytest.raises(sounddevice.CallbackAbort):
        stream.callback(out, BLOCK, None, None)
    assert not out.any()
    assert player.problem() == "The music failed: ValueError: broken"
    player.stop()


def test_an_output_that_has_gone_is_told(player, tmp_path, monkeypatch):
    present = [OUTPUT]
    player._outputs = lambda: present
    monkeypatch.setattr(song_player, "WATCH_S", 0.0)
    player.prepare(tmp_path / "song")
    player.start(MusicFiles.in_folder(tmp_path))
    assert player.problem() is None
    present.clear()
    assert player.problem() == (
        f"The audio output {OUTPUT} was disconnected, so the music could not be heard."
    )
    player.stop()


def test_the_output_is_looked_for_once_in_a_while_not_at_every_poll(player, monkeypatch):
    """The session asks for a problem at every poll; asking Core Audio for its outputs that
    often would take the time of the session's own work."""
    looks, now = [], [1000.0]  # the monotonic clock, long after the Mac started

    def outputs():
        looks.append(now[0])
        return [OUTPUT]

    player._outputs = outputs
    monkeypatch.setattr(song_player, "time", SimpleNamespace(monotonic=lambda: now[0]))
    for at in (0.0, 0.1, song_player.WATCH_S / 2, song_player.WATCH_S, song_player.WATCH_S * 1.5):
        now[0] = 1000.0 + at
        assert player.problem() is None
    assert looks == [1000.0, 1000.0 + song_player.WATCH_S]


def test_stopping_is_safe_whatever_was_started(player, tmp_path, monkeypatch):
    player.stop()  # nothing started
    monkeypatch.setattr(StandInOutput, "start", lambda self: (_ for _ in ()).throw(
        sounddevice.PortAudioError("no output")))  # fmt: skip
    player.prepare(tmp_path / "song")
    with pytest.raises(sounddevice.PortAudioError):
        player.start(MusicFiles.in_folder(tmp_path))
    player.stop()  # the recording that was opened is closed, its thread ended
    assert player._writer is None and (tmp_path / "audio.wav").is_file()
    player.stop()


def test_a_recording_that_cannot_be_written_is_told_and_takes_no_more(
    player, tmp_path, monkeypatch
):
    def full(self, block):
        raise OSError("No space left on device")

    monkeypatch.setattr(soundfile.SoundFile, "write", full)
    player.prepare(tmp_path / "song")
    player.start(MusicFiles.in_folder(tmp_path))
    stream = StandInOutput.made[-1]
    stream.ask(1)
    player._writer.join(timeout=5)  # it ended, having kept why
    assert player.problem() == "The music could not be recorded: OSError: No space left on device"
    stream.ask(40)
    assert player._recording.empty()  # the music played on, but nothing keeps it waiting
    player.stop()
