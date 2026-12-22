"""song_library: recordings separated, stored and analysed into drafts and kept in the library;
described, copied, decoded and deleted."""

import json
import re
import shutil
import threading
import unicodedata
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile
from tinytag import TinyTag

from adamus import constants as c
from adamus import song_library
from adamus.errors import AdamusError
from adamus.song_analysis import ANALYSIS_RATE
from adamus.song_library import (
    AUDIO_FILE,
    DRAFT_OF,
    FILE_ANALYSIS,
    FULL_SCALE,
    LOUDNESS_BARS,
    OTHER_ANALYSIS,
    STORED_RATE,
    TITLE_HINT,
    UNHEARD_REST,
    WRITING,
    Library,
    analysis_in,
    decode,
    decoded,
    heard_in,
    loudness,
    recording_of,
    song_in,
    sound_of,
    stem_file,
    stems_in,
    store,
    write_whole,
)
from tests.support import synthetic_songs as synthetic
from tests.support.project_paths import ROOT

TOLERANCE_S = 0.05  # how far a found beat or edge may lie from where it is
THREADS = 8
PNG = ROOT / "src/ui/AdaMus/Assets.xcassets/AppIcon.appiconset/icon_32x32.png"  # TAGGED carries
STORED = 1 / 2**15  # how near a sound stored in 16 bits is to what it was
ALIKE = 0.99  # how much a sound encoded again goes with what it was (correlation)


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    """A draft of the tagged recording. Analysing takes a second, so each test gets a copy."""
    root = tmp_path_factory.mktemp("songs")
    with pytest.MonkeyPatch.context() as patch:
        synthetic.separating(patch)
        draft = Library(root / "library").draft(synthetic.TAGGED, synthetic.Told())
    return shutil.copytree(root / "library" / ".drafts" / draft.id, root / "analysed")


@pytest.fixture
def library(tmp_path):
    return Library(tmp_path / "library")


def drafted(library, analysed):
    """A copy of the analysed draft in ``library``: its id."""
    folder = shutil.copytree(analysed, library.drafts / f"draft {len(list_of(library))}")
    return folder.name


def list_of(library):
    return list(library.drafts.iterdir()) if library.drafts.is_dir() else []


def kept(library, analysed, title=synthetic.TITLE):
    """A song of the library, the analysed draft called ``title``: its id."""
    return library.keep(drafted(library, analysed), title, None).id


@pytest.fixture
def draft(library, analysed):
    return drafted(library, analysed)


@pytest.fixture
def song_id(library, analysed):
    return kept(library, analysed)


def test_a_draft_of_a_recording_stores_it_and_its_stems_called_as_its_tags_say_with_their_picture(
    library, draft
):
    folder = library.draft_folder(draft)
    song = song_in(folder)
    assert (song.title, song.artist) == (synthetic.TITLE, synthetic.ARTIST)
    assert song.duration_s == pytest.approx(synthetic.SECONDS, abs=0.01)
    assert song.cover is not None and song.cover.read_bytes() == PNG.read_bytes()
    heard = decode(synthetic.TAGGED, STORED_RATE)
    expected = {folder / AUDIO_FILE: heard} | {
        stem_file(folder, name): stem
        for name, stem in synthetic.separated(heard, synthetic.Told()).items()
    }  # the song as it is heard, and its stems as the separation gave them
    for path, sound in expected.items():
        kept = TinyTag.get(path)
        assert (kept.samplerate, kept.channels, kept.bitdepth) == (STORED_RATE, 2, 16)
        assert np.allclose(decode(path, STORED_RATE), sound, atol=STORED)
    assert len(song.loudness) == LOUDNESS_BARS and max(song.loudness) == 1.0
    assert tuple(song.stems) == synthetic.STEMS  # in the order the separation gives them
    assert all(len(each) == LOUDNESS_BARS for each in song.stems.values())
    assert all(level < 1.0 for each in song.stems.values() for level in each if level is not None)
    unheard = analysis_in(folder).unheard  # none in a slice exactly where its analysis says
    for name, levels in song.stems.items():
        expected = heard_in([0.0] * len(levels), song.duration_s, unheard[name])
        assert [level is None for level in levels] == [level is None for level in expected]
    silent = round(synthetic.SILENCE_S / synthetic.SECONDS * LOUDNESS_BARS) - 1
    assert max(song.loudness[:silent]) < 0.01 < min(song.loudness[silent + 2 : -silent - 2])
    assert library.songs() == []  # not in the library before it is kept


def test_a_song_is_kept_in_files_named_as_the_library_has_always_kept_them(library, draft):
    """So that the songs already in a library, and the copies sessions keep of them, are found
    again."""
    folder = library.draft_folder(draft)
    files = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*")
                   if path.is_file())  # fmt: skip
    stems = [f"stems/{name}.m4a" for name in synthetic.STEMS]
    assert files == sorted(["song.json", "analysis.json", "song.m4a", "cover.png", *stems])


def test_adding_a_song_tells_each_step_as_it_begins_and_the_windows_separated(monkeypatch, library):
    """Each step in the words the app shows."""
    synthetic.separating(monkeypatch)
    told = synthetic.Told()
    library.draft(synthetic.TAGGED, told)
    assert told.steps == [
        "Reading the recording…", "Preparing the separation model…", "Storing the stems…",
        "Analysing the song…",
    ]  # fmt: skip
    assert told.windows == [(done, synthetic.WINDOWS) for done in range(synthetic.WINDOWS + 1)]


def test_what_is_told_stops_the_adding_and_leaves_no_draft(monkeypatch, library):
    synthetic.separating(monkeypatch)

    class StoppedError(Exception):
        pass

    class Stopping(synthetic.Told):
        def separating(self, done: int, windows: int) -> None:
            if done == 1:
                raise StoppedError  # as a cancel stops it

    with pytest.raises(StoppedError):
        library.draft(synthetic.TAGGED, Stopping())
    assert list_of(library) == []


def test_the_separation_is_given_the_recording_as_it_is_heard(monkeypatch, library):
    given = synthetic.separating(monkeypatch)
    library.draft(synthetic.TAGGED, synthetic.Told())
    assert len(given) == 1 and np.array_equal(given[0], decode(synthetic.TAGGED, STORED_RATE))


def test_the_sound_of_a_video_is_separated(monkeypatch, library):
    given = synthetic.separating(monkeypatch)
    song = library.draft(synthetic.VIDEO, synthetic.Told())
    heard = decode(synthetic.UNTAGGED, STORED_RATE)
    assert song.duration_s == pytest.approx(synthetic.SECONDS, abs=0.05)
    frames = min(len(given[0]), len(heard))
    assert np.corrcoef(given[0][:frames, 0], heard[:frames, 0])[0, 1] > ALIKE


def test_a_mono_recording_is_separated_as_stereo(monkeypatch, tmp_path, library):
    given = synthetic.separating(monkeypatch)
    mono = synthetic.stems_audio()["mixture"]
    soundfile.write(tmp_path / "mono.wav", mono, synthetic.RATE)
    library.draft(tmp_path / "mono.wav", synthetic.Told())
    assert given[0].shape == (len(mono), 2)
    assert np.allclose(given[0], np.stack([mono, mono], axis=1), atol=STORED)


def test_a_recording_without_sound_is_no_song_and_is_not_separated(monkeypatch, tmp_path, library):
    given = synthetic.separating(monkeypatch)
    soundfile.write(tmp_path / "empty.wav", np.zeros((0, 2)), synthetic.RATE)
    with pytest.raises(AdamusError, match=r"^empty\.wav is not a song: it holds no sound\.$"):
        library.draft(tmp_path / "empty.wav", synthetic.Told())
    assert given == [] and list_of(library) == []


def test_the_beats_where_the_song_sounds_and_the_pauses_of_its_vocals_are_found(analysed):
    analysis = analysis_in(analysed)
    found, expected = np.array(analysis.beats), synthetic.beat_times()
    start_s, end_s = synthetic.sounding_s()
    phase = (found - start_s) / synthetic.BEAT_S % 1.0  # on the beat of the song
    assert np.all(np.minimum(phase, 1.0 - phase) * synthetic.BEAT_S < TOLERANCE_S)
    assert len(found) >= len(expected) - 2
    assert start_s - TOLERANCE_S <= found[0] and found[-1] <= end_s  # none in its silence
    assert np.allclose(analysis.pauses, synthetic.pauses(), atol=TOLERANCE_S)
    last_click = synthetic.beat_times()[-1]
    for stretches in analysis.unheard.values():  # each stem heard while the song sounds
        assert all(b <= start_s + TOLERANCE_S or a >= last_click for a, b in stretches)


def test_a_recording_without_tags_is_called_by_its_name_and_has_no_picture(
    monkeypatch, tmp_path, library
):
    synthetic.separating(monkeypatch)
    named = shutil.copyfile(synthetic.UNTAGGED, tmp_path / "My Song v1.0.m4a")
    song = library.draft(named, synthetic.Told())
    assert (song.title, song.artist, song.cover) == ("My Song v1.0", None, None)


@pytest.mark.parametrize(
    ("kind", "kept_as"),
    [("image/jpeg", "cover.jpg"), ("image/png", "cover.png"), ("image/gif", None)],
)
def test_a_picture_the_tags_carry_is_kept_as_what_it_is_when_a_jpeg_or_png(
    monkeypatch, tmp_path, kind, kept_as
):
    synthetic.separating(monkeypatch)
    picture = SimpleNamespace(mime_type=kind, data=b"a picture")
    tags = SimpleNamespace(title="Pictured", artist=None, images=SimpleNamespace(any=picture))
    monkeypatch.setattr(song_library, "tags_of", lambda path: tags)
    recording_of(synthetic.UNTAGGED, tmp_path, synthetic.Told())
    covers = list(tmp_path.glob(c.FILE_COVER + ".*"))
    assert [cover.name for cover in covers] == ([] if kept_as is None else [kept_as])
    assert all(cover.read_bytes() == b"a picture" for cover in covers)


def test_a_recording_and_its_stems_past_full_scale_are_made_quieter_together(
    monkeypatch, tmp_path, library
):
    """Stems may be louder than their song where they cancel. All made quieter by one factor,
    the loudest as loud as a 16-bit sample can be: none clipped."""
    made = synthetic.stems_audio()
    loudest = np.abs(made["mixture"]).max()
    stereo = {name: np.stack([sound, sound], axis=1) / loudest for name, sound in made.items()}
    recording = tmp_path / "Loud Song.wav"
    soundfile.write(recording, stereo["mixture"], STORED_RATE)  # at full scale
    louder = 1.5
    stems = {name: stereo[name] for name in synthetic.STEMS}
    stems |= {"piano": louder * stereo["mixture"], "guitar": -louder * stereo["mixture"]}
    synthetic.separating(monkeypatch, lambda song, told: stems)
    song = library.draft(recording, synthetic.Told())
    folder = library.draft_folder(song.id)
    largest = (FULL_SCALE - 1) / FULL_SCALE  # of a 16-bit sample
    assert np.abs(decode(stem_file(folder, "piano"), STORED_RATE)).max() == largest
    scale = largest / louder
    expected = {folder / AUDIO_FILE: decode(recording, STORED_RATE)} | {
        stem_file(folder, name): stem for name, stem in stems.items()
    }
    for path, sound in expected.items():
        assert np.allclose(decode(path, STORED_RATE), sound * scale, rtol=0, atol=STORED)


def test_a_stem_silent_all_along_is_not_kept_one_heard_only_once_is(monkeypatch, library):
    """As the song's own stems would have none of an instrument it has not."""

    def with_two_more(song, told):
        stems = synthetic.separated(song, told)
        once = np.zeros_like(song)
        once[STORED_RATE : STORED_RATE // 2 * 3] = 0.1  # half a second, once
        return stems | {"guitar": np.zeros_like(song), "piano": once}

    synthetic.separating(monkeypatch, with_two_more)
    song = library.draft(synthetic.TAGGED, synthetic.Told())
    folder = library.draft_folder(song.id)
    assert tuple(song.stems) == (*synthetic.STEMS, "piano")
    assert not stem_file(folder, "guitar").exists()
    assert set(analysis_in(folder).power) == {*synthetic.STEMS, "piano"}


def test_a_song_whose_rest_is_heard_nowhere_is_no_song_and_leaves_no_draft(monkeypatch, library):
    """Its only stem heard but before the song begins to sound: in none of its beats."""

    def heard_before(song, told):
        before = np.zeros_like(song)
        before[: round(synthetic.SILENCE_S * STORED_RATE) // 2] = 0.1
        return {"piano": before}

    synthetic.separating(monkeypatch, heard_before)
    with pytest.raises(AdamusError) as refused:
        library.draft(synthetic.TAGGED, synthetic.Told())
    assert str(refused.value) == UNHEARD_REST and list_of(library) == []


def test_songs_are_added_one_after_another(monkeypatch, library, song_id):
    """The folder of the drafts is there already, as the song added before left it."""
    synthetic.separating(monkeypatch)
    draft = library.draft(synthetic.TAGGED, synthetic.Told())
    library.keep(draft.id, "Another", None)
    assert [song.id for song in library.songs()] == ["Another", song_id]


@pytest.mark.parametrize("name", ["notes.txt", "notes.mp3", "notes"])
def test_what_macos_cannot_read_as_sound_is_no_song_and_leaves_no_draft(tmp_path, library, name):
    """A file of another kind, one named as a sound but none, a folder."""
    path = tmp_path / name
    if path.suffix:
        path.write_text("not a song")
    else:
        path.mkdir()
    said = f"{name} is not a song: a song is added from a recording of it, a file whose sound"
    said += " macOS reads."
    with pytest.raises(AdamusError, match=f"^{re.escape(said)}$"):
        library.draft(path, synthetic.Told())
    assert list_of(library) == [] and library.songs() == []


def test_the_stems_of_a_song_come_at_the_rate_asked_as_long_as_each_other(library, song_id):
    rate = 48000
    stems = stems_in(library.folder(song_id), rate)
    assert tuple(stems) == synthetic.STEMS
    assert {stem.shape for stem in stems.values()} == {(round(synthetic.SECONDS * rate), 2)}
    assert all(stem.dtype == np.int16 for stem in stems.values())
    made = synthetic.stems_audio()
    for name in synthetic.STEMS:  # each as loud as it was made
        level = np.sqrt(np.mean((stems[name][:, 0] / FULL_SCALE) ** 2))
        assert level == pytest.approx(np.sqrt(np.mean(made[name] ** 2)), rel=0.1)
    singing = np.abs(stems["vocals"][round(1.5 * rate) : round(2.5 * rate)]).max()
    pausing = np.abs(stems["vocals"][round(3.3 * rate) : round(3.7 * rate)]).max()
    assert pausing < singing / 100  # each in its own file


def test_sounds_that_end_apart_go_together_as_long_as_the_shortest(monkeypatch, tmp_path):
    lengths = {tmp_path / "a": 10, tmp_path / "b": 7, tmp_path / "c": 9}
    monkeypatch.setattr(
        song_library, "decode", lambda path, rate, dtype: np.full((lengths[path], 2), 1.0)
    )
    assert [sound.shape for sound in decoded(list(lengths), ANALYSIS_RATE)] == [(7, 2)] * 3


def test_a_kept_draft_is_a_song_of_the_library_called_as_its_title(library, draft):
    song = library.keep(draft, "A Beat", "Nobody")
    assert (song.id, song.title, song.artist, song.cover is not None) == (
        "A Beat", "A Beat", "Nobody", True)  # fmt: skip
    assert library.songs() == [song] and list_of(library) == []
    assert DRAFT_OF not in json.loads((library.folder(song.id) / c.FILE_SONG).read_text())
    assert (library.folder(song.id) / AUDIO_FILE).is_file()


def test_a_second_song_of_the_same_title_gets_a_number(library, analysed):
    assert [kept(library, analysed, "A"), kept(library, analysed, "A")] == ["A", "A 2"]


def test_a_name_the_mac_counts_as_taken_gets_a_number_too(library, analysed):
    """The file system of a Mac ignores case and how an accent is written: Café written as one
    letter and as e with an accent is one name, as are Song and song."""
    first, second = (unicodedata.normalize(form, "Café") for form in ("NFC", "NFD"))
    for title in (first, second, "Song", "song", "a/b: c"):
        kept(library, analysed, title)
    named = sorted(unicodedata.normalize("NFC", song.id) for song in library.songs())
    assert named == ["Café", "Café 2", "Song", "a-b- c", "song 2"]


def test_a_song_is_named_as_its_title_but_for_spaces_and_dots_at_either_end(library, analysed):
    """Which would hide its folder; every other letter stays. A title of nothing else gives the
    folder a name of its own."""
    for title in (".Hidden. ", "Waves ~", "..."):
        kept(library, analysed, title)
    assert sorted(song.id for song in library.songs()) == ["Hidden", "Waves ~", "song"]


def test_drafts_kept_at_once_from_many_threads_are_each_a_song(library, analysed):
    drafts = [drafted(library, analysed) for _ in range(THREADS)]
    threads = [threading.Thread(target=library.keep, args=(draft, "Same", None))
               for draft in drafts]  # fmt: skip
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    names = sorted(song.id for song in library.songs())
    assert names == sorted(["Same", *[f"Same {n}" for n in range(2, THREADS + 1)]])
    assert list_of(library) == []


def test_songs_go_by_title_whatever_the_case(library, analysed):
    assert library.songs() == []  # no folder yet
    for title in ("beta", "Gamma", "Alpha"):
        kept(library, analysed, title)
    assert [song.title for song in library.songs()] == ["Alpha", "beta", "Gamma"]


@pytest.mark.parametrize("name", ["missing", "..", ".", "", "a/b", ".hidden", ".drafts"])
def test_only_a_song_of_the_library_or_a_draft_is_found(library, name):
    """Not even where a song is kept: in the folder of the library or of its drafts, the folder
    it is in, a folder within one of its folders, a hidden one."""
    for root in (library.root, library.drafts):
        for place in (root.parent, root, root / "a" / "b", root / ".hidden"):
            place.mkdir(parents=True, exist_ok=True)
            (place / c.FILE_SONG).write_text("{}")
    with pytest.raises(AdamusError, match=f"^{re.escape(name)}: no such song$"):
        library.song(name)
    with pytest.raises(AdamusError, match=f"^{re.escape(name)}: no such draft$"):
        library.keep(name, "A", None)


def test_a_song_of_the_library_is_never_kept_as_a_draft(library, song_id):
    with pytest.raises(AdamusError, match="no such draft"):
        library.keep(song_id, "A", None)


def test_a_draft_of_a_song_changes_it_only_once_kept_and_whole(library, song_id, tmp_path):
    before = library.song(song_id)
    draft = library.draft_of(song_id).id
    assert library.song(song_id) == before
    picture = tmp_path / "Front.PNG"
    picture.write_bytes(b"a chosen picture")
    song = library.keep(draft, "  Renamed ", " Someone ", picture)
    assert (song.id, song.title, song.artist) == (song_id, "Renamed", "Someone")
    assert song.cover is not None and song.cover.name == "cover.png"
    assert song.cover.read_bytes() == b"a chosen picture"  # the one it carried is gone
    assert list_of(library) == [] and len(library.songs()) == 1


@pytest.mark.parametrize(
    ("chosen", "kept_as"),
    [("front.jpg", "cover.jpg"), ("Front.JPEG", "cover.jpg"), ("front.png", "cover.png")],
)
def test_a_picture_chosen_is_kept_as_a_jpeg_or_png_in_place_of_the_one_the_song_carried(
    library, song_id, tmp_path, chosen, kept_as
):
    picture = tmp_path / chosen
    picture.write_bytes(b"a chosen picture")
    library.keep(library.draft_of(song_id).id, synthetic.TITLE, None, picture)
    folder = library.folder(song_id)
    assert sorted(folder.glob(c.FILE_COVER + ".*")) == [folder / kept_as]  # the PNG it carried
    assert (folder / kept_as).read_bytes() == b"a chosen picture"


def test_a_song_kept_without_a_picture_chosen_keeps_its_own_and_an_unknown_artist(library, song_id):
    before = library.song(song_id)
    song = library.keep(library.draft_of(song_id).id, before.title, "  ")
    assert song.artist is None and song.cover == before.cover
    assert song.cover is not None and song.cover.read_bytes() == PNG.read_bytes()


@pytest.mark.parametrize(
    ("title", "picture", "problem"),
    [("   ", None, TITLE_HINT), ("A", "cover.gif", "cover.gif: a picture is a JPEG or PNG file")],
)
def test_a_draft_without_a_title_or_with_a_picture_of_another_kind_is_not_kept(
    library, song_id, tmp_path, title, picture, problem
):
    draft = library.draft_of(song_id).id
    with pytest.raises(AdamusError) as refused:
        library.keep(draft, title, None, None if picture is None else tmp_path / picture)
    assert str(refused.value) == problem
    assert library.song(song_id).title == synthetic.TITLE and len(list_of(library)) == 1


def test_a_discarded_draft_leaves_the_song_as_it_was(library, song_id):
    before = library.song(song_id)
    library.discard(library.draft_of(song_id).id)
    assert library.song(song_id) == before and list_of(library) == []


def test_a_draft_of_a_song_not_in_the_library_is_none_and_leaves_no_draft(library):
    with pytest.raises(AdamusError, match="no such song"):
        library.draft_of("missing")
    assert list_of(library) == []


def test_a_draft_of_a_song_deleted_meanwhile_cannot_be_kept(library, song_id):
    draft = library.draft_of(song_id).id
    library.delete(song_id)
    with pytest.raises(AdamusError, match="no such song"):
        library.keep(draft, "A", None)


def test_the_drafts_left_behind_are_put_aside_as_the_library_is_opened(library, draft):
    again = Library(library.root)
    assert list_of(again) == []
    with pytest.raises(AdamusError, match="no such draft"):
        again.keep(draft, "A", None)


def test_a_copy_of_a_song_stays_as_the_library_had_it(library, song_id, tmp_path):
    copy = library.copy(song_id, tmp_path / "session" / "song")
    library.keep(library.draft_of(song_id).id, "Later", None)
    library.delete(song_id)
    assert song_in(copy).title == synthetic.TITLE and song_in(copy).cover is not None
    assert analysis_in(copy).beats and (copy / AUDIO_FILE).is_file()


@pytest.mark.parametrize("text", ["{", "{}", '{"title": "A", "artist": null}'])
def test_a_song_that_cannot_be_read_says_which(library, song_id, text):
    (library.root / song_id / c.FILE_SONG).write_text(text)
    with pytest.raises(AdamusError) as refused:
        library.song(song_id)
    reason = refused.value.__cause__  # what the file holds wrong
    assert str(refused.value) == f"{song_id}: song.json cannot be read: {reason}"


def test_an_analysis_that_cannot_be_read_says_which(library, song_id):
    (library.root / song_id / FILE_ANALYSIS).write_text("{")
    with pytest.raises(AdamusError) as refused:
        analysis_in(library.folder(song_id))
    reason = refused.value.__cause__  # what the file holds wrong
    assert str(refused.value) == f"{song_id}: analysis.json cannot be read: {reason}"


def test_an_analysis_of_another_version_says_to_add_the_song_again(library, song_id):
    """The analysis as AdaMus told it beat by beat, before it told slices."""
    stored = json.loads((library.root / song_id / FILE_ANALYSIS).read_text())
    stored["features"] = stored.pop("timbre")
    (library.root / song_id / FILE_ANALYSIS).write_text(json.dumps(stored))
    with pytest.raises(AdamusError) as refused:
        analysis_in(library.folder(song_id))
    reason = refused.value.__cause__
    assert str(refused.value) == (
        f"{song_id}: analysis.json cannot be read: {reason} ({OTHER_ANALYSIS})"
    )


def test_a_file_that_is_not_there_is_said_to_be_missing(tmp_path):
    with pytest.raises(AdamusError, match=r"^gone\.m4a is missing$"):
        decode(tmp_path / "gone.m4a", 48000)


def test_a_file_macos_cannot_read_as_sound_says_so_and_prints_nothing(tmp_path, capfd):
    (tmp_path / "notes.txt").write_text("not a sound")
    with pytest.raises(AdamusError, match=r"^notes\.txt: macOS cannot read it as sound$"):
        decode(tmp_path / "notes.txt", STORED_RATE)
    assert capfd.readouterr() == ("", "")  # what macOS says is not on the program's output


def test_a_stem_is_kept_as_nothing_in_the_slices_whose_middle_its_analysis_does_not_hear():
    """Ten slices of a second; not heard from 2.4 to 4.4 s: the slices whose middles are 2.5 and
    3.5 s, not that of 4.5 s. A stretch holds the middle at its start, not the one at its end."""
    levels = [0.5] * 10
    assert heard_in(levels, 10.0, [[2.4, 4.4]]) == [0.5] * 2 + [None] * 2 + [0.5] * 6
    assert heard_in(levels, 10.0, [[0.5, 0.9], [2.5, 3.5]]) == [None, 0.5, None] + [0.5] * 7
    assert heard_in(levels, 10.0, []) == levels


def test_a_sound_shorter_than_the_slices_is_silent_in_those_it_does_not_reach():
    """A sound of fewer frames than there are slices leaves some of them without a frame."""
    frames = LOUDNESS_BARS // 2
    song, stems = loudness(np.ones(frames), {}, {})
    assert song == [1.0] * frames + [0.0] * (LOUDNESS_BARS - frames) and stems == {}


def test_a_sound_is_stored_without_loss_in_16_bits(tmp_path):
    rng = np.random.default_rng(0)
    sound = rng.integers(-FULL_SCALE, FULL_SCALE, (STORED_RATE, 2)) / FULL_SCALE
    store(tmp_path / "sound.m4a", sound)
    assert np.array_equal(decode(tmp_path / "sound.m4a", STORED_RATE), sound)


def test_a_sound_that_cannot_be_written_says_which(tmp_path):
    (tmp_path / "taken.m4a").mkdir()  # a folder where the file would be
    # with why, as macOS says it
    with pytest.raises(AdamusError, match=r"^taken\.m4a: macOS cannot write it: Error: "):
        store(tmp_path / "taken.m4a", np.zeros((STORED_RATE, 2)))


def test_a_deleted_song_is_gone(library, song_id):
    library.delete(song_id)
    assert library.songs() == []
    with pytest.raises(AdamusError):
        library.delete(song_id)


def test_a_file_is_written_whole(tmp_path):
    path = tmp_path / "kept.json"
    write_whole(path, json.dumps({"a": 1}))
    write_whole(path, json.dumps({"a": 2}))
    assert json.loads(path.read_text()) == {"a": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["kept.json"]
    assert not any(p.name.endswith(WRITING) for p in tmp_path.iterdir())


def test_the_sound_of_stems_is_silent_before_they_begin_and_after_they_end():
    stem = np.arange(1, 11, dtype=np.int16).repeat(2).reshape(-1, 2) * 100
    whole = np.concatenate([np.zeros((5, 2)), stem / FULL_SCALE, np.zeros((5, 2))])
    for begin, frames in ((0, 10), (-3, 5), (-3, 15), (-5, 2), (8, 6), (12, 3), (4, 0)):
        found = sound_of([stem, stem], begin, frames)
        assert found.shape == (2, frames, 2)
        assert np.array_equal(found[1], whole[begin + 5 : begin + 5 + frames])
