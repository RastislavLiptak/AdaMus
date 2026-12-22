"""server.part_sound: what a part of a session sounds like over the tracks marked, and nothing
else. The music of the played session is its bass, a low tone all along, and its drums, a high
tone in focus; its other stems are silent (tests.support.played_sessions)."""

import io
import shutil

import numpy as np
import pytest
import soundfile

from adamus.errors import AdamusError
from adamus.server import part_sound as part_sound_module
from adamus.server.api_models import AudioTrack
from adamus.server.part_sound import PART_RATE, part_sound
from adamus.server.timeline import MUSIC, STEM_PREFIX, session_tracks
from adamus.session_format import MusicFiles

LONG_S = 2.0  # how long the parts of these tests are
STEP = 1 / 2**14  # what 16 bits keep of a sample, at most


def music_of(folder):
    tracks = session_tracks(folder)
    (music,) = [t for g in tracks.timeline.groups for t in g.tracks if isinstance(t, AudioTrack)]
    return tracks.timeline, music


def written(folder, timeline, start_s, end_s, marked):
    """The sound part_sound writes, and its rate."""
    into = io.BytesIO()
    part_sound(folder, timeline, start_s, end_s, marked, into)
    into.seek(0)
    return soundfile.read(into, dtype="float32")


def heard(folder, marked, after_s, seconds=LONG_S):
    """The sound of the part ``after_s`` seconds after the music began, ``seconds`` long, over
    ``marked``, and its rate."""
    timeline, music = music_of(folder)
    start = music.start_s + after_s
    return written(folder, timeline, start, start + seconds, marked)


def recorded(path, after_s, seconds=LONG_S):
    """What ``path`` holds from ``after_s`` seconds of the music on, ``seconds`` long."""
    sound, rate = soundfile.read(path, dtype="float32")
    first = round(after_s * rate)
    return sound[first : first + round(seconds * rate)]


def stem(name):
    return STEM_PREFIX + name


def when(played, focus):
    """How long after the music began it played LONG_S in focus (``focus``: its drums loud
    all along) or at rest (its drums silent all along), by 10 ms."""
    drums, rate = soundfile.read(MusicFiles.in_folder(played).stem_sound("drums"), dtype="float32")
    block = rate // 100
    peaks = np.abs(drums[: len(drums) // block * block, 0]).reshape(-1, block).max(axis=1)
    wanted = peaks > 0.2 if focus else peaks == 0
    run = round(LONG_S * 100)
    first = next(at for at in range(len(wanted) - run) if wanted[at : at + run].all())
    return first / 100


@pytest.mark.parametrize("marked", [None, [MUSIC], [MUSIC, stem("bass"), "signal-TP9"]])
def test_with_the_music_marked_or_every_track_the_part_is_the_music_alone(copied, marked):
    after = when(copied, focus=True)
    sound, rate = heard(copied, marked, after)
    music = MusicFiles.in_folder(copied).recording
    assert rate == soundfile.info(str(music)).samplerate
    expected = recorded(music, after)
    assert sound.shape == expected.shape == (round(LONG_S * rate), 2)
    np.testing.assert_allclose(sound, expected, atol=STEP)


def test_a_stem_marked_alone_is_the_sound_it_played_and_nothing_else(copied):
    """In focus the drums play over the bass: the bass alone is the low tone alone."""
    after = when(copied, focus=True)
    sound, _ = heard(copied, [stem("bass")], after)
    expected = recorded(MusicFiles.in_folder(copied).stem_sound("bass"), after)
    music = recorded(MusicFiles.in_folder(copied).recording, after)
    np.testing.assert_allclose(sound, expected, atol=STEP)
    assert np.abs(sound - music).max() > 0.1  # not the music


def test_stems_marked_together_play_together_as_the_music_does(copied):
    after = when(copied, focus=True)
    sound, _ = heard(copied, [stem("bass"), stem("drums"), "signal-TP9"], after)
    np.testing.assert_allclose(
        sound, recorded(MusicFiles.in_folder(copied).recording, after), atol=2 * STEP
    )


def test_a_stem_silent_then_is_silence_though_the_others_played(copied):
    after = when(copied, focus=False)
    sound, rate = heard(copied, [stem("drums")], after)
    assert sound.shape == (round(LONG_S * rate), 2) and np.all(sound == 0)
    assert np.abs(heard(copied, [MUSIC], after)[0]).max() > 0.1  # the bass played


@pytest.mark.parametrize("marked", [["signal-TP9"], ["focus"], []])
def test_a_part_over_tracks_that_make_no_sound_is_silence_as_long_as_it(copied, marked):
    sound, rate = heard(copied, marked, 1.0)
    assert sound.shape == (round(LONG_S * rate), 2) and np.all(sound == 0)


def test_before_the_music_began_and_after_it_ended_a_part_is_silent(copied):
    files = MusicFiles.in_folder(copied)
    before, rate = heard(copied, [stem("bass")], -1.0)  # 1 s before it began, 1 s in
    second = round(rate)
    assert np.all(before[:second] == 0)
    np.testing.assert_allclose(
        before[second:], recorded(files.stem_sound("bass"), 0.0, 1.0), atol=STEP
    )
    music = soundfile.info(str(files.recording))
    after, _ = heard(copied, [MUSIC], music.frames / rate - 1.0)  # 1 s before it ended, 1 s after
    assert np.abs(after[: second - 1]).max() > 0 and np.all(after[second + 1 :] == 0)


def test_a_session_that_played_no_music_is_silence_at_the_usual_rate(copied):
    timeline, _ = music_of(copied)
    kept = [g for g in timeline.groups if not any(isinstance(t, AudioTrack) for t in g.tracks)]
    sound, rate = written(copied, timeline.model_copy(update={"groups": kept}), 1.0, 2.0, None)
    assert rate == PART_RATE and sound.shape == (PART_RATE, 2) and np.all(sound == 0)


def test_stems_of_a_session_from_before_they_were_recorded_cannot_be_heard_alone(copied):
    shutil.rmtree(MusicFiles.in_folder(copied).stem_sounds)
    with pytest.raises(AdamusError, match="Drums, Bass cannot be heard alone; mark the music"):
        heard(copied, [stem("bass"), stem("drums")], 1.0)
    assert np.abs(heard(copied, [MUSIC], 1.0)[0]).max() > 0  # its music still plays


def test_a_stem_is_heard_in_its_clips_only_as_the_timeline_shows_it(copied):
    """Between its clips a stem played too quietly to be heard among the others: silence."""
    after = when(copied, focus=False)
    drums = MusicFiles.in_folder(copied).stem_sound("drums")
    sound, rate = soundfile.read(drums, dtype="float32")
    first = round(after * rate)
    sound[first : first + round(LONG_S * rate)] = 1e-3  # far under the drums in focus
    soundfile.write(drums, sound, rate, subtype=soundfile.info(str(drums)).subtype)
    assert np.all(heard(copied, [stem("drums")], after)[0] == 0)


def test_a_part_is_the_same_whatever_blocks_it_is_put_together_in(copied, monkeypatch):
    after = when(copied, focus=True) - 1.0  # from rest into focus
    whole, _ = heard(copied, [stem("bass"), stem("drums")], after, seconds=3.0)
    monkeypatch.setattr(part_sound_module, "BLOCK_S", 0.37)
    in_blocks, _ = heard(copied, [stem("bass"), stem("drums")], after, seconds=3.0)
    np.testing.assert_array_equal(in_blocks, whole)


@pytest.mark.parametrize("marked", [["stem-violin"], ["stem-../audio"], ["stem-../../meta"]])
def test_a_stem_that_is_not_a_track_of_the_timeline_makes_no_sound(copied, marked):
    sound, _ = heard(copied, marked, 1.0)
    assert np.all(sound == 0)


def test_a_damaged_sound_is_said_so_by_its_file(copied):
    MusicFiles.in_folder(copied).stem_sound("bass").write_bytes(b"fLaC cut short")
    with pytest.raises(AdamusError, match="bass.flac of this session is damaged"):
        heard(copied, [stem("bass")], 1.0)
