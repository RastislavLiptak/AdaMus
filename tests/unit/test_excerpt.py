"""server.excerpt: a part of a session, the session and where the part lies in its files, as
one small JSON document."""

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from adamus import constants as c
from adamus.evaluation.session_reader import load_session_folder
from adamus.server.excerpt import excerpt_of, time_of_day
from adamus.server.timeline import session_tracks, step_times
from adamus.session_format import NAME_SEPARATOR, log_time, read_jsonl

START_S, END_S = 15.0, 25.0  # across the end of the first block and the start of the second
FS = c.DETECTOR_FS


@pytest.fixture(scope="module")
def tracks(played):
    return session_tracks(played.directory)


@pytest.fixture(scope="module")
def written(played, tracks):
    return excerpt_of(played.directory, tracks, START_S, END_S, None)


@pytest.fixture(scope="module")
def data(written):
    return json.loads(written)


def part_of(folder, tracks, start_s=START_S, end_s=END_S, marked=None):
    return json.loads(excerpt_of(folder, tracks, start_s, end_s, marked))


def every(tracks):
    return [track for group in tracks.timeline.groups for track in group.tracks]


def track_of(tracks, track_id):
    (found,) = [track for track in every(tracks) if track.id == track_id]
    return found


def with_meta(folder, **changed):
    meta = json.loads((folder / c.FILE_META).read_text())
    (folder / c.FILE_META).write_text(json.dumps(meta | changed))
    return meta | changed


def test_the_session_and_the_part_and_nothing_else(data, written):
    assert list(data) == ["session", "part"]
    assert written.startswith('{\n  "session": {\n') and written.endswith("}\n")  # indented


@pytest.mark.parametrize("marked", [None, ["signal-AF7"], [f"signal-{n}" for n in range(64)]])
def test_a_part_however_long_has_the_same_size(played, tracks, marked):
    """It tells where the data lies; it holds none of it: a part of the whole session is as long
    as one of a second, but for the digits of its numbers."""
    timeline = tracks.timeline
    whole = excerpt_of(played.directory, tracks, timeline.start_s, timeline.end_s, marked)
    short = excerpt_of(played.directory, tracks, START_S, START_S + 1, marked)
    assert abs(len(whole) - len(short)) < 20


def test_the_tracks_marked_by_their_ids_and_none_for_every_track(played, tracks, data):
    assert data["part"]["tracks"] is None
    marked = ["stem-drums", "signal-AF7"]
    assert part_of(played.directory, tracks, marked=marked)["part"]["tracks"] == marked


def test_the_session_its_folder_and_what_it_played(data, played):
    meta = json.loads((played.directory / c.FILE_META).read_text())
    started = datetime.fromtimestamp(meta["started"]).astimezone()
    song = json.loads((played.directory / c.SONG_DIR / c.FILE_SONG).read_text())
    assert data["session"] == {
        "name": "S01",
        "folder": str(played.directory.resolve()),
        "started": started.isoformat(timespec="seconds"),  # with its offset, as the log
        "adamus_commit": meta["adamus_commit"],
        "recording": {"eeg_csv": meta["playback_path"], "person": None},
        "focus_model_trained_on_this_person": False,
        "song": {"title": song["title"], "artist": song["artist"]},
        "sampling_rate_hz": FS,
    }  # fmt: skip


def test_a_person_the_focus_model_learned_from_is_said(copied, tracks):
    people = json.loads((copied / c.FOCUS_MODEL_FILE).read_text())["trained_on"]["people"]
    recording = copied.parent.parent / "a_recording"
    recording.mkdir()
    (recording / c.FILE_DATASET_PROTOCOL).write_text(yaml.safe_dump({"person": people[0]}))
    with_meta(copied, playback_path=str(recording / c.FILE_DATASET_EEG))
    session = part_of(copied, tracks)["session"]
    assert session["recording"]["person"] == people[0]
    assert session["focus_model_trained_on_this_person"] is True


def test_a_session_of_the_headset_names_the_headset_and_has_no_lines_of_a_recording(copied, tracks):
    with_meta(copied, playback_path=None)
    found = part_of(copied, tracks)
    assert found["session"]["headset"] == "Muse 2"
    assert "recording" not in found["session"]
    assert "focus_model_trained_on_this_person" not in found["session"]
    assert "eeg_csv_lines" not in found["part"]


def test_a_session_whose_music_never_began_has_no_song(copied):
    events = [e for e in read_jsonl(copied / c.FILE_EVENTS) if e["type"] != "MUSIC_START"]
    (copied / c.FILE_EVENTS).write_text("".join(json.dumps(e) + "\n" for e in events))
    found = part_of(copied, session_tracks(copied))
    assert found["session"]["song"] is None and found["part"]["audio_wav_s"] is None


def test_the_part_and_where_it_lies_in_each_file(data, played, tracks):
    session = load_session_folder(played.directory)
    stamps = session.raw_samples()[session.meta["timestamp_row"]]
    audio = track_of(tracks, "music")
    steps = [t["k"] for (a, b), t in zip(step_times(session), session.ticks, strict=True)
             if a < END_S and b > START_S]  # fmt: skip
    first, last = 15 * FS, 25 * FS - 1
    assert data["part"] == {
        "from_s": 15.0, "to_s": 25.0, "tracks": None,
        "samples": [first, last], "raw_csv_lines": [first + 1, last + 1],
        "eeg_csv_lines": [first + 2, last + 2],
        "log_time": [log_time(float(stamps[first])), log_time(float(stamps[25 * FS]))],
        "audio_wav_s": [round(START_S - audio.start_s, 3), round(END_S - audio.start_s, 3)],
        "stem_sounds": [f"stem_sounds/{n}.flac" for n in ("drums", "bass", "vocals", "other")],
        "ticks_k": [steps[0], steps[-1]],
    }  # fmt: skip


def test_the_lines_of_the_files_are_the_samples_of_the_part(data, played):
    """Line n of eeg.csv holds sample n - 2 of the recording, and of raw.csv sample n - 1."""
    meta = json.loads((played.directory / c.FILE_META).read_text())
    eeg = Path(meta["playback_path"]).read_text(encoding="utf-8").splitlines()
    raw = (played.directory / c.FILE_RAW).read_text().splitlines()
    session = load_session_folder(played.directory)
    first = data["part"]["samples"][0]
    sample = session.raw_samples()[:, first]
    row = meta["electrode_rows"]["AF7"]
    in_raw = float(raw[data["part"]["raw_csv_lines"][0] - 1].split("\t")[row])
    names = eeg[0].split(",")
    in_eeg = float(eeg[data["part"]["eeg_csv_lines"][0] - 1].split(",")[names.index("AF7")])
    assert in_raw == pytest.approx(sample[row]) and in_eeg == pytest.approx(sample[row], abs=1e-3)


def test_the_time_of_day_of_a_moment_of_the_timeline_follows_the_samples():
    stamps = np.array([100.0, 100.5, 102.0])  # the second sample came late
    assert time_of_day(stamps, 2, 0.5) == 100.5
    assert time_of_day(stamps, 2, 0.75) == 101.25
    assert time_of_day(stamps, 2, -1.0) == 99.0  # before the first, at the pace of the clock
    assert time_of_day(stamps, 2, 3.0) == 104.0  # after the last too


def test_a_part_from_before_the_first_sample_has_its_samples_from_the_first(played, tracks):
    assert part_of(played.directory, tracks, -1.0, 2.0)["part"]["samples"] == [0, 2 * FS - 1]
    assert part_of(played.directory, tracks, -1.0, 1 / FS)["part"]["samples"] == [0, 0]
    before = part_of(played.directory, tracks, -2.0, -1.0)["part"]
    assert before["samples"] is None and before["raw_csv_lines"] is None
    assert before["eeg_csv_lines"] is None and before["ticks_k"] is None
    assert before["from_s"] == -2.0


def test_a_time_that_rounds_to_zero_is_written_zero_not_minus_zero(played, tracks):
    written = excerpt_of(played.directory, tracks, -0.0001, 1.0, None)
    assert '"from_s": 0.0,' in written
    written = excerpt_of(played.directory, tracks, -1.0, -0.0001, None)
    assert '"to_s": 0.0,' in written


def test_a_name_in_any_letters_is_written_as_it_is(copied, tracks):
    started = copied.name.split(NAME_SEPARATOR, 1)[0]
    folder = copied.rename(copied.with_name(started + NAME_SEPARATOR + "Café Škoda"))
    written = excerpt_of(folder, tracks, START_S, END_S, None)
    assert '"name": "Café Škoda"' in written


def test_a_part_after_the_last_sample_has_its_samples_up_to_the_last(played, tracks):
    """As the music goes on after the last sample, so does the timeline."""
    count = load_session_folder(played.directory).raw_samples().shape[1]
    end = count / FS
    over = part_of(played.directory, tracks, end - 1, end + 2)["part"]
    assert over["samples"] == [count - FS, count - 1]
    assert over["raw_csv_lines"] == [count - FS + 1, count]  # the last line of raw.csv
    after = part_of(played.directory, tracks, end + 1, end + 2)["part"]
    assert after["samples"] is None and after["raw_csv_lines"] is None


def test_the_seconds_of_audio_wav_are_of_the_music_only(played, tracks):
    audio = track_of(tracks, "music")
    start, end = audio.start_s, audio.start_s + audio.duration_s
    assert part_of(played.directory, tracks, start - 2, start - 1)["part"]["audio_wav_s"] is None
    assert part_of(played.directory, tracks, end + 1, end + 2)["part"]["audio_wav_s"] is None
    over = part_of(played.directory, tracks, start - 1, end + 1)["part"]["audio_wav_s"]
    assert over == [0.0, round(audio.duration_s, 3)]
    inside = part_of(played.directory, tracks, start + 1, start + 3)["part"]["audio_wav_s"]
    assert inside == [1.0, 3.0]  # counted from where the music began
    first = part_of(played.directory, tracks, start - 1, start + 0.5)["part"]["audio_wav_s"]
    assert first == [0.0, 0.5]  # its first half second


def test_the_sound_of_the_stems_marked_lies_in_their_files_as_far_as_they_were_recorded(
    copied, tracks
):
    """The sound of each stem is as long as audio.wav, at its seconds."""
    marked = ["signal-AF7", "stem-bass", "stem-drums", "music"]
    sounds = part_of(copied, tracks, marked=marked)["part"]["stem_sounds"]
    assert sounds == ["stem_sounds/drums.flac", "stem_sounds/bass.flac"]  # as the timeline shows
    for sound in sounds:
        assert sf.info(str(copied / sound)).duration == sf.info(str(copied / c.FILE_AUDIO)).duration
    assert part_of(copied, tracks, marked=["signal-AF7"])["part"]["stem_sounds"] == []
    shutil.rmtree(copied / "stem_sounds")  # a session from before they were recorded
    assert part_of(copied, tracks, marked=marked)["part"]["stem_sounds"] == []


def test_a_part_that_only_touches_the_music_has_none_of_it(played, tracks):
    audio = track_of(tracks, "music")
    start, end = audio.start_s, audio.start_s + audio.duration_s
    assert part_of(played.directory, tracks, start - 1, start)["part"]["audio_wav_s"] is None
    assert part_of(played.directory, tracks, end, end + 1)["part"]["audio_wav_s"] is None
