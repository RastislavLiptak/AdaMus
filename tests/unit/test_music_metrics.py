"""evaluation.metrics of the music: its dropouts, how quickly it followed the state it was told,
how its brightness followed it and how the audio is read, on hand-made sessions and sound with
known answers."""

import json

import numpy as np
import pytest
import soundfile

from adamus import constants as c
from adamus.evaluation import metrics
from adamus.session_format import METER, METER_HZ, MUSIC_LOG, log_time, song_place
from adamus.stems import bed_of, gain_of
from tests.support.handmade_session_folders import (
    event,
    session_builder,
    tick,
)

RATE = 48000
STEMS = ("drums", "bass", "other", "vocals")
REGISTER = {"drums": 3000.0, "bass": 100.0, "other": 500.0, "vocals": 2000.0}  # Hz
REST = dict.fromkeys(bed_of(dict.fromkeys(STEMS, 1.0), REGISTER), 1.0)  # the bass and the other


@pytest.fixture
def folder(tmp_path, raw_config):
    """Build a session folder of the protocol of the metric tests and load it."""
    return session_builder(tmp_path, raw_config)


class TestDropouts:
    """As the output told them: blocks it played before they were ready."""

    def test_counted_as_the_music_ended(self, folder):
        ended = folder([], [event("MUSIC_START", 100.0), event("MUSIC_END", 150.0, dropouts=3)])
        assert metrics.dropouts(ended) == {"count": 3}

    def test_none_when_the_music_never_ended_or_began(self, folder):
        assert metrics.dropouts(folder([], [event("MUSIC_START", 100.0)])) is None
        assert metrics.dropouts(folder([])) is None


SONG_S = 100.0  # the length of the song of the tests of what of it was heard


def heard(folder, moves, end=None, song=True):
    """The share of a song of SONG_S heard, the music logging ``moves`` (time of day, what it
    did, where in the song) and ending at ``end`` (time of day; never when None)."""
    events = [event("MUSIC_START", moves[0][0] if moves else 100.0)]
    session = folder([], events + ([event("MUSIC_END", end, dropouts=0)] if end else []))
    if song:
        (session.directory / c.SONG_DIR).mkdir()
        kept = {"title": "Song", "artist": None, "duration_s": SONG_S, "loudness": [1.0],
                "stems": {"bass": [1.0]}}  # fmt: skip
        (session.directory / c.SONG_DIR / c.FILE_SONG).write_text(json.dumps(kept))
    lines = [f"{log_time(100.0)} INFO adamus.realtime.session: the music begins"]
    for t, kind, place in moves:
        said = MUSIC_LOG % (kind, "rest", song_place(place))
        lines.append(f"{log_time(t)} INFO adamus.realtime.session: {said}")
    (session.directory / c.FILE_LOG).write_text("\n".join([*lines, "  a traceback goes on"]))
    return metrics.song_heard(session)


class TestSongHeard:
    """How much of its song the music played, from where adamus.log says it was."""

    def test_the_song_plays_on_from_where_it_began_until_the_music_ends(self, folder):
        assert heard(folder, [(100.0, "start", 10.0)], end=130.0) == pytest.approx(0.3)

    def test_after_a_jump_it_plays_on_from_where_it_jumped_to(self, folder):
        moves = [(100.0, "start", 10.0), (105.0, "switch", 15.0), (110.0, "jump", 60.0)]
        assert heard(folder, moves, end=120.0) == pytest.approx(0.2)  # 10-20 s and 60-70 s

    def test_where_the_music_was_said_to_be_is_where_it_goes_on_from(self, folder):
        moves = [(100.0, "start", 10.0), (102.0, "vocals", 13.0), (110.0, "jump", 60.0)]
        assert heard(folder, moves, end=110.0) == pytest.approx(0.11)  # 10-21 s

    def test_what_was_heard_again_counts_once(self, folder):
        moves = [(100.0, "start", 10.0), (110.0, "jump", 15.0), (120.0, "jump", 12.0)]
        assert heard(folder, moves, end=125.0) == pytest.approx(0.15)  # 10-20, 15-25, 12-17 s

    def test_no_more_than_the_whole_song_is_heard(self, folder):
        assert heard(folder, [(100.0, "start", 95.0)], end=110.0) == pytest.approx(0.05)
        moves = [(100.0, "start", 0.0), (200.0, "jump", 0.0)]
        assert heard(folder, moves, end=300.0) == pytest.approx(1.0)

    def test_none_when_the_music_never_ended_or_said_nothing_or_had_no_song(self, folder):
        assert heard(folder, [(100.0, "start", 10.0)]) is None
        assert heard(folder, [], end=130.0) is None
        assert heard(folder, [(100.0, "start", 10.0)], end=130.0, song=False) is None

    def test_a_session_without_its_log_says_nothing_of_its_music(self, folder):
        assert folder([]).music_moves() == []

    def test_a_log_with_bytes_that_are_no_text_is_read_all_the_same(self, folder):
        """A library may write anything into adamus.log, and a session cut short may end it in
        the middle of a character: what the music did is read from it all the same."""
        session = folder([], [event("MUSIC_START", 100.0)])
        said = MUSIC_LOG % ("start", "rest", song_place(10.0))
        line = f"{log_time(100.0)} INFO adamus.realtime.session: {said}\n".encode()
        half_a_character = "č".encode()[:1]
        (session.directory / c.FILE_LOG).write_bytes(b"\xff\xfe\n" + line + half_a_character)
        assert session.music_moves() == [(pytest.approx(100.0), "start", pytest.approx(10.0))]


# The state the music is told, step by step (half a second each, from the start of the music):
# focus at 2 s, rest at 10 s, focus at 15 s told back at 15.5 s, before the music followed it.
TOLD = [0.0] * 4 + [1.0] * 16 + [0.0] * 10 + [1.0] + [0.0] * 9
SECONDS = 20.0


def played(session, gains):
    """The session ``session`` played a song of STEMS, each at the gains ``gains[stem]``: a list
    of (from_s, gain) from the start of the music; at rest before the first."""
    song = session.directory / c.SONG_DIR
    song.mkdir()
    kept = {"title": "Song", "artist": None, "duration_s": SECONDS, "loudness": [1.0],
            "stems": {name: [1.0] for name in STEMS}}  # fmt: skip
    (song / c.FILE_SONG).write_text(json.dumps(kept))
    rows = np.zeros((round(SECONDS * METER_HZ), len(STEMS), len(METER)), dtype=np.float32)
    ends = (np.arange(len(rows)) + 1) / METER_HZ  # where each row ends
    for place, name in enumerate(STEMS):
        rows[:, place, METER.index("gain")] = gain_of(name, c.REST, REST)
        for from_s, gain in gains.get(name, []):
            rows[ends >= from_s - 1e-9, place, METER.index("gain")] = gain
    rows.tofile(session.directory / c.FILE_STEMS)


DULL_HZ, BRIGHT_HZ = 200.0, 2000.0  # of the stand-in music at rest and in focus


def bright_where(focus, after_s, seconds=SECONDS, level=0.3, louder=1.0):
    """Audio of ``level``, a tone of BRIGHT_HZ where the music was told focus ``after_s`` before
    and of DULL_HZ elsewhere; ``louder`` times as loud there."""
    times = np.arange(round(seconds * RATE)) / RATE
    step = np.clip(((times - after_s) // c.HOP_S).astype(int), 0, len(focus) - 1)
    told = np.where(times >= after_s, np.asarray(focus)[step], 0.0) == 1
    tone = np.sin(2 * np.pi * np.where(told, BRIGHT_HZ, DULL_HZ) * times)
    return (level * np.where(told, louder, 1.0) * tone).astype(np.float32)


def as_loud_where(focus, seconds=SECONDS, quiet=0.1, loud=0.5):
    """Audio of one tone of DULL_HZ, ``loud`` where the music was told focus, ``quiet`` elsewhere:
    louder in focus, but no brighter."""
    times = np.arange(round(seconds * RATE)) / RATE
    step = np.clip((times // c.HOP_S).astype(int), 0, len(focus) - 1)
    level = np.where(np.asarray(focus)[step] == 1, loud, quiet)
    return (level * np.sin(2 * np.pi * DULL_HZ * times)).astype(np.float32)


def music_told(folder, told):
    """A session whose music was told ``told`` (f of each step), step by step from its start."""
    ticks = [tick(k, block=2, f=f) for k, f in enumerate(told)]
    began = ticks[0]["t_sent"]
    assert began is not None
    music = [
        event("MUSIC_START", began, rest=REST),
        event("MUSIC_END", began + len(told) * c.HOP_S, dropouts=0),
    ]
    return folder(ticks, music)


@pytest.fixture
def session(folder):
    """The music, told TOLD, step by step from its start."""
    return music_told(folder, TOLD)


class TestToldChanges:
    def test_each_change_from_the_start_of_the_music_which_starts_at_rest(self, session):
        changes = metrics.told_changes(session)
        assert [state for _, state in changes] == [c.FOCUS, c.REST, c.FOCUS, c.REST]
        assert [at for at, _ in changes] == pytest.approx([2.0, 10.0, 15.0, 15.5])

    def test_a_step_that_told_nothing_changes_nothing(self, folder, session):
        held = [tick(k, block=2, f=f, valid=k != 4) for k, f in enumerate(TOLD)]
        changes = metrics.told_changes(folder(held, session.events))
        assert changes[0][0] == pytest.approx(2.5)  # told at the step after

    def test_none_when_the_music_never_began(self, folder):
        never_began = folder([tick(k, block=2, f=f) for k, f in enumerate(TOLD)])
        assert metrics.told_changes(never_began) == []

    def test_the_state_at_any_time_is_the_last_told_rest_before_any(self, session):
        changes = metrics.told_changes(session)
        times = np.array([0.0, 1.99, 2.0, 9.9, 10.0, 15.2, 19.0])
        assert metrics.state_at(changes, times).tolist() == [0, 0, 1, 1, 0, 1, 0]


class TestMusicResponse:
    def test_until_every_stem_plays_as_the_state_wants_it(self, session):
        """Focus told at 2 s: the drums by 2.8 s, the vocals by 3.5 s; rest told at 10 s: all by
        10.6 s, the bass and the other instruments of the bed playing on. Focus at 15 s, told back
        at 15.5 s before it was followed, counts neither way."""
        played(session, {"drums": [(2.8, 1.0), (10.6, 0.0)], "vocals": [(3.5, 1.0), (10.2, 0.0)]})
        assert metrics.music_response_times(session) == pytest.approx([1.5, 0.6])

    def test_a_stem_on_its_way_is_not_there_yet(self, session):
        played(session, {"drums": [(2.5, 0.5), (3.0, 1.0)], "vocals": [(2.5, 1.0)]})
        assert metrics.music_response_times(session)[0] == pytest.approx(1.0)

    def test_none_of_music_that_did_not_say_what_it_played_at_rest(self, folder, session):
        """As a session recorded before it said so: the gains it was to reach are not known."""
        untold = [event("MUSIC_START", session.events[0]["t"]), *session.events[1:]]
        played(untold := folder(session.ticks, untold), {"drums": [(2.8, 1.0)]})
        assert metrics.music_response_times(untold) == []

    def test_none_when_the_state_never_changed(self, folder, session):
        at_rest = folder([tick(k, block=2, f=0.0) for k in range(len(TOLD))], session.events)
        played(at_rest, {})
        assert metrics.music_response_times(at_rest) == []

    def test_music_that_follows_within_a_row_of_its_meter_takes_that_row(self, session):
        """Every stem at focus by the end of the first row after focus was told at 2 s, and at
        rest by the end of the first row after rest was told at 10 s."""
        at_once = [(2.01, 1.0), (10.01, 0.0)]
        played(session, {"drums": at_once, "vocals": at_once})
        assert metrics.music_response_times(session) == pytest.approx([0.01, 0.01])

    def test_music_that_began_to_follow_a_change_told_back_is_timed_on_its_way_back(self, session):
        """Focus told at 15 s and rest at 15.5 s: the drums began to rise in the last row before
        rest was told, so the music no longer played at rest, and it is back at rest at 16 s."""
        played(session, {"drums": [(15.495, 0.5), (16.0, 0.0)]})
        assert metrics.music_response_times(session) == pytest.approx([0.5])

    def test_a_change_told_as_the_music_began_is_not_timed(self, folder):
        """Focus told the moment the music began: no row of its meter shows what it played
        before, so how long it took is not known. The rest told at 10 s is timed."""
        session = music_told(folder, [1.0] * 20 + [0.0] * 20)
        followed = [(1.0, 1.0), (10.6, 0.0)]
        played(session, {"drums": followed, "vocals": followed})
        assert metrics.music_response_times(session) == pytest.approx([0.6])

    def test_none_without_the_meter_of_the_stems_or_the_song(self, session):
        assert metrics.music_response_times(session) == []  # no song
        played(session, {})
        (session.directory / c.FILE_STEMS).unlink()
        assert metrics.music_response_times(session) == []


class TestMusicFollowing:
    def test_music_bright_where_focus_was_told_follows_it(self, session):
        found = metrics.music_following(session, bright_where(TOLD, 0.0), RATE)
        assert found is not None
        assert found["r"] > 0.9 and found["auc"] > 0.95

    def test_music_that_follows_late_follows_less(self, session):
        """The control and the music are compared as the control was told: a response of
        seconds counts against the music."""
        on_time, late = (metrics.music_following(session, bright_where(TOLD, after_s), RATE)
                         for after_s in (0.0, 3.0))  # fmt: skip
        assert on_time is not None and late is not None
        assert late["r"] < on_time["r"] - 0.3 and late["auc"] < on_time["auc"] - 0.1

    def test_music_that_ignores_the_control_does_not_follow_it(self, session):
        unrelated = np.random.default_rng(1).integers(0, 2, len(TOLD)).astype(float)
        found = metrics.music_following(session, bright_where(unrelated, 0.0), RATE)
        assert found is not None and abs(found["r"]) < 0.5 and abs(found["auc"] - 0.5) < 0.3

    def test_music_louder_in_focus_but_no_brighter_does_not_follow_it(self, session):
        """What AdaMus changes between the states is the timbre of the music: loudness alone is
        not followed."""
        found = metrics.music_following(session, as_loud_where(TOLD), RATE)
        assert found is not None and abs(found["r"]) < 0.3 and abs(found["auc"] - 0.5) < 0.2

    def test_how_loud_the_music_is_does_not_change_how_it_followed(self, session):
        """Twice as loud in focus or not: what is measured is its brightness alone (but for the
        frames across a switch, where a louder step sounds a little brighter)."""
        found = [metrics.music_following(session, bright_where(TOLD, 0.0, louder=louder), RATE)
                 for louder in (1.0, 2.0)]  # fmt: skip
        assert found[0] == pytest.approx(found[1], abs=1e-3)

    def test_where_the_music_is_silent_is_left_out(self, session):
        """A second of silence in the focus from 4 s: it is neither bright nor dull, and the
        frames around it are averaged over what was heard."""
        music = bright_where(TOLD, 0.0)
        silent = music.copy()
        silent[4 * RATE : 5 * RATE] = 0.0
        found, whole = (metrics.music_following(session, sound, RATE) for sound in (silent, music))
        assert found is not None and whole is not None
        assert found["auc"] == pytest.approx(whole["auc"], abs=1e-3) and found["r"] > 0.9

    def test_frames_are_measured_the_same_however_many_at_once(self, session, monkeypatch):
        whole = metrics.music_following(session, bright_where(TOLD, 0.0), RATE)
        monkeypatch.setattr(metrics, "SPECTRUM_BLOCK", 7)
        found = metrics.music_following(session, bright_where(TOLD, 0.0), RATE)
        assert found == pytest.approx(whole)

    def test_brightness_is_the_spectral_centroid_of_each_frame(self):
        """A tone is as bright as its frequency, each frame at its middle."""
        times = np.arange(3 * RATE) / RATE
        bright, middles = metrics.brightness(np.sin(2 * np.pi * BRIGHT_HZ * times), RATE)
        assert bright == pytest.approx(BRIGHT_HZ, rel=0.01)
        assert middles[0] == pytest.approx(metrics.SPECTRUM_FRAMES / 2 / RATE)
        assert np.diff(middles) == pytest.approx(metrics.FRAME_HOP / RATE)

    def test_brightness_needs_a_whole_frame_and_not_loudness(self):
        """A frame of the tone is measured once it is all there, and a tone just loud enough
        to be heard, 1 dB over SILENCE_DB, is as bright as at full scale."""
        times = np.arange(metrics.SPECTRUM_FRAMES) / RATE
        whole = np.sin(2 * np.pi * BRIGHT_HZ * times)
        for sound in (whole[:-1], np.empty(0)):
            assert [len(found) for found in metrics.brightness(sound, RATE)] == [0, 0]
        bright, middles = metrics.brightness(whole, RATE)
        assert bright == pytest.approx([BRIGHT_HZ], rel=0.01) and len(middles) == 1
        heard = np.sqrt(2) * 10 ** ((metrics.SILENCE_DB + 1) / 20)  # its power, 1 dB over
        quiet, _ = metrics.brightness(heard * whole, RATE)
        assert quiet == pytest.approx(bright)

    def test_brightness_changes_over_a_second(self):
        """Dull for two seconds, then bright: half a second before the change all dull, at it
        half way, half a second after it all bright."""
        times = np.arange(4 * RATE) / RATE
        tone = np.sin(2 * np.pi * np.where(times < 2, DULL_HZ, BRIGHT_HZ) * times)
        bright, middles = metrics.brightness(tone, RATE)

        def at(second):
            return bright[np.argmin(np.abs(middles - second))]

        assert at(1.4) == pytest.approx(DULL_HZ, rel=0.05)
        assert at(2.0) == pytest.approx((DULL_HZ + BRIGHT_HZ) / 2, rel=0.1)
        assert at(2.6) == pytest.approx(BRIGHT_HZ, rel=0.05)

    def test_none_without_a_change_or_a_frame_heard(self, session, folder):
        at_rest = [tick(k, block=2, f=0.0) for k in range(len(TOLD))]
        quiet = folder(at_rest, session.events)
        assert metrics.music_following(quiet, bright_where(TOLD, 0.0), RATE) is None
        shorter_than_a_frame = bright_where(TOLD, 0.0)[: metrics.SPECTRUM_FRAMES - 1]
        assert metrics.music_following(session, shorter_than_a_frame, RATE) is None
        silence = np.zeros(round(SECONDS * RATE), dtype=np.float32)
        assert metrics.music_following(session, silence, RATE) is None

    def test_the_music_counts_from_the_frame_it_began_on(self, folder):
        """Rest was told only as the music began, focus from the next step on: that half second
        of rest is what the focus is compared with."""
        told = [0.0] + [1.0] * 39
        session = music_told(folder, told)
        found = metrics.music_following(session, bright_where(told, 0.0), RATE)
        assert found is not None and found["auc"] > 0.95

    def test_none_when_the_music_was_told_focus_as_it_began_and_never_rest(self, folder):
        """There is no frame of rest to compare the focus with."""
        told = [1.0] * 40
        session = music_told(folder, told)
        assert metrics.music_following(session, bright_where(told, 0.0), RATE) is None

    def test_music_that_never_changes_does_not_rise_with_the_control(self, session):
        """The same hop of a tone over and over: every frame the same, as bright as the next."""
        hop = 0.3 * np.sin(2 * np.pi * np.arange(metrics.FRAME_HOP) / 32)
        music = np.tile(hop, round(SECONDS * RATE) // metrics.FRAME_HOP)
        found = metrics.music_following(session, music, RATE)
        assert found is not None and found["r"] is None and found["auc"] == 0.5


class TestAudio:
    def test_the_metrics_of_the_music_as_it_was_heard(self, session):
        pcm = (bright_where(TOLD, 0.0) * 30000).astype(np.int16)
        soundfile.write(session.directory / c.FILE_AUDIO, np.column_stack([pcm, pcm]), RATE)
        played(session, {"drums": [(3.0, 1.0)], "bass": [(3.0, 1.0)], "vocals": [(3.0, 1.0)]})
        result = metrics.compute_metrics(session.directory)
        assert result["audio_dropouts"] == {"count": 0}
        assert result["music_response_s"]["median"] == pytest.approx(1.0)
        heard = metrics.read_audio(session.directory / c.FILE_AUDIO)[0]
        assert result["music_following"] == metrics.music_following(session, heard, RATE)
        assert result["music_following"]["auc"] > 0.95

    def test_audio_with_one_channel_is_read_like_any_other(self, session):
        pcm = (bright_where(TOLD, 0.0) * 30000).astype(np.int16)
        soundfile.write(session.directory / c.FILE_AUDIO, pcm, RATE, "PCM_16")
        assert metrics.audio_metrics(session)["music_following"]["auc"] > 0.95

    @pytest.mark.parametrize(
        ("rise", "fall", "expected"),
        [(3.5, 1.0, {"rise_s": 5.5, "fall_s": 3.0}), (None, 1.0, {"rise_s": None, "fall_s": 3.0}),
         (3.5, None, {"rise_s": 5.5, "fall_s": None})],
    )  # fmt: skip
    def test_total_response_is_the_response_time_plus_the_musics(
        self, session, monkeypatch, rise, fall, expected
    ):
        """To the listener, rise and fall each take the music's response longer."""
        times = {"rise_s": [rise], "fall_s": [fall], "rise_median_s": rise, "fall_median_s": fall}
        monkeypatch.setattr(metrics, "response_times", lambda session: times)
        monkeypatch.setattr(metrics, "music_response_times", lambda session: [1.0, 2.0, 3.0])
        assert metrics.compute_metrics(session.directory)["total_response_s"] == expected

    @pytest.mark.parametrize("cut_to", [0, 30])  # nothing, or not even the whole header
    def test_audio_that_cannot_be_read_counts_as_none(self, session, cut_to):
        """A recording the disk took only in part: the other metrics of the session still count."""
        audio = session.directory / c.FILE_AUDIO
        soundfile.write(audio, np.zeros((RATE, 2), dtype=np.int16), RATE)
        audio.write_bytes(audio.read_bytes()[:cut_to])
        assert metrics.audio_metrics(session) == {
            "audio_dropouts": {"count": 0}, "music_following": None,
        }  # fmt: skip
        assert metrics.compute_metrics(session.directory)["record_completeness"]["passed"]

    def test_without_audio_or_meter_how_the_music_followed_is_not_known(self, session):
        result = metrics.compute_metrics(session.directory)
        assert (result["music_response_s"], result["music_following"]) == (None, None)
        assert result["total_response_s"] is None
        assert result["audio_dropouts"] == {"count": 0}  # as the output told them


class TestReadInBlocks:
    """A long session is read in blocks; the result is that of all at once."""

    def test_the_file_is_read_in_blocks_into_one_channel(self, tmp_path, monkeypatch):
        t = np.arange(RATE * 2)
        pcm = np.column_stack([(t % 1000) - 500, (t % 700) - 350]).astype(np.int16)
        soundfile.write(tmp_path / "audio.wav", pcm, RATE, "PCM_16")
        monkeypatch.setattr(metrics, "AUDIO_BLOCK", 9999)
        mono, rate = metrics.read_audio(tmp_path / "audio.wav")
        assert rate == RATE and mono.dtype == np.float32
        assert np.array_equal(mono, metrics.mono_of(pcm))


class TestMono:
    def test_channels_are_averaged_and_scaled_to_full_scale_one(self):
        pcm = np.array([[32767, 32767], [-32768, -32768], [100, 300], [0, 0]], dtype=np.int16)
        mono = metrics.mono_of(pcm)
        assert mono.dtype == np.float32
        assert mono.tolist() == [32767 / 32768, -1.0, 200 / 32768, 0.0]

    def test_one_channel_is_itself(self):
        pcm = np.array([[16384], [-16384]], dtype=np.int16)
        assert metrics.mono_of(pcm).tolist() == [0.5, -0.5]
