"""song_library: Stems files and multitrack folders stored and analysed into drafts and kept in
the library; described, copied, decoded and deleted."""

import json
import shutil
import subprocess
import threading
import unicodedata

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
    MULTITRACK,
    STORED_RATE,
    TITLE_HINT,
    WRITING,
    Library,
    analysis_in,
    decode,
    decoded,
    heard_in,
    song_in,
    stem_file,
    stems_in,
    store,
    write_whole,
)
from adamus.stems import STEMS_FILE
from tests.support import synthetic_songs as synthetic
from tests.support.project_paths import ROOT

TOLERANCE_S = 0.05  # how far a found beat or edge may lie from where it is
THREADS = 8
PNG = ROOT / "src/ui/AdaMus/Assets.xcassets/AppIcon.appiconset/icon_32x32.png"  # TAGGED carries
STORED = 1 / 2**15  # how near a sound stored in 16 bits is to what it was


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    """A draft of the tagged Stems file. Analysing takes a second, so each test gets a copy."""
    root = tmp_path_factory.mktemp("songs")
    draft = Library(root / "library").draft(synthetic.TAGGED)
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


def kept(library, analysed, title="Synthetic Stems"):
    """A song of the library, the analysed draft called ``title``: its id."""
    return library.keep(drafted(library, analysed), title, None).id


@pytest.fixture
def draft(library, analysed):
    return drafted(library, analysed)


@pytest.fixture
def song_id(library, analysed):
    return kept(library, analysed)


def test_a_draft_of_a_stems_file_stores_its_tracks_with_the_title_artist_and_picture_it_carries(
    library, draft
):
    folder = library.draft_folder(draft)
    song = song_in(folder)
    assert (song.title, song.artist) == (synthetic.TITLE, synthetic.ARTIST)
    assert song.duration_s == pytest.approx(synthetic.SECONDS, abs=0.01)
    assert song.cover is not None and song.cover.read_bytes() == PNG.read_bytes()
    for track, path in enumerate(
        [folder / AUDIO_FILE, *(stem_file(folder, n) for n in STEMS_FILE)]
    ):
        kept = TinyTag.get(path)
        assert (kept.samplerate, kept.channels, kept.bitdepth) == (STORED_RATE, 2, 16)
        stored = decode(path, STORED_RATE)
        assert np.allclose(stored, decode(synthetic.TAGGED, STORED_RATE, track), atol=STORED)
    assert len(song.loudness) == LOUDNESS_BARS and max(song.loudness) == 1.0
    assert tuple(song.stems) == STEMS_FILE  # in the order of the file
    assert all(len(each) == LOUDNESS_BARS for each in song.stems.values())
    assert all(level < 1.0 for each in song.stems.values() for level in each if level is not None)
    unheard = analysis_in(folder).unheard  # none in a slice exactly where its analysis says
    for name, levels in song.stems.items():
        expected = heard_in([0.0] * len(levels), song.duration_s, unheard[name])
        assert [level is None for level in levels] == [level is None for level in expected]
    silent = round(synthetic.SILENCE_S / synthetic.SECONDS * LOUDNESS_BARS) - 1
    assert max(song.loudness[:silent]) < 0.01 < min(song.loudness[silent + 2 : -silent - 2])
    assert library.songs() == []  # not in the library before it is kept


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


def test_a_stems_file_without_tags_is_called_by_its_name_and_has_no_picture(tmp_path, library):
    named = shutil.copyfile(synthetic.UNTAGGED, tmp_path / "My Song v1.0.stem.mp4")
    song = library.draft(named)
    assert (song.title, song.artist, song.cover) == ("My Song v1.0", None, None)


def test_a_song_of_one_track_is_refused_and_leaves_no_draft(tmp_path, library):
    wav = tmp_path / "song.wav"
    soundfile.write(wav, synthetic.stems_audio()["mixture"], synthetic.RATE)
    m4a = tmp_path / "song.m4a"
    command = ["afconvert", "-f", "m4af", "-d", "aac", str(wav), str(m4a)]
    subprocess.run(command, check=True, capture_output=True)
    with pytest.raises(AdamusError, match="song.m4a is not a song: a song is added from a Stems"):
        library.draft(m4a)
    text = tmp_path / "notes.stem.mp4"
    text.write_text("not a song")
    with pytest.raises(AdamusError, match="notes.stem.mp4 is not a song"):
        library.draft(text)
    assert list_of(library) == [] and library.songs() == []


def test_a_multitrack_folder_is_a_song_of_its_stems_each_the_sum_of_its_instruments(
    tmp_path, library
):
    made = synthetic.stems_audio()
    scale = STORED_RATE / synthetic.RATE
    assert scale == 1  # the synthetic song is made at the rate songs are stored at
    parts = {"vocals": [made["vocals"]], "piano": [made["other"] / 2, made["other"] / 2],
             "drums": [made["drums"]], "bass": [made["bass"]]}  # fmt: skip
    song = library.draft(synthetic.multitrack(tmp_path / "song", parts))
    folder = library.draft_folder(song.id)
    assert (song.title, song.artist, song.cover) == ("Multitrack", "Band", None)
    assert tuple(song.stems) == ("vocals", "piano", "drums", "bass")  # as data.json lists them
    piano = decode(stem_file(folder, "piano"), STORED_RATE)
    assert np.allclose(piano[:, 0], made["other"], atol=2 * STORED)  # its instruments together
    whole = decode(folder / AUDIO_FILE, STORED_RATE)
    assert np.allclose(whole[:, 0], made["mixture"], atol=8 * STORED)  # its stems together
    assert analysis_in(folder).beats


def test_a_multitrack_louder_than_full_scale_is_made_quieter_as_a_whole(tmp_path, library):
    """Each stem within full scale, as its files hold it, but past it together."""
    made = synthetic.stems_audio()["mixture"]
    part = made / np.abs(made).max()  # each at full scale
    song = library.draft(synthetic.multitrack(tmp_path / "loud", {"bass": [part], "other": [part]}))
    folder = library.draft_folder(song.id)
    whole = decode(folder / AUDIO_FILE, STORED_RATE)
    bass = decode(stem_file(folder, "bass"), STORED_RATE)
    assert np.abs(whole).max() == pytest.approx(1.0, abs=4 * STORED)  # as loud as it can be
    assert bass[:, 0] == pytest.approx(part / 2, abs=4 * STORED)  # each stem as much quieter


def test_stems_louder_than_their_song_where_they_cancel_are_not_cut(tmp_path, library):
    made = synthetic.stems_audio()["mixture"]
    part = made / np.abs(made).max()  # at full scale, and the other its opposite: a silent song
    drums = [synthetic.stems_audio()["drums"]]
    stems = {"bass": [part], "other": [-0.9 * part], "drums": drums}
    song = library.draft(synthetic.multitrack(tmp_path / "cancel", stems))
    bass = decode(stem_file(library.draft_folder(song.id), "bass"), STORED_RATE)
    assert bass[:, 0] == pytest.approx(part, abs=4 * STORED)  # whole, not clipped


def test_a_multitrack_folder_without_the_sounds_of_its_stems_says_so(tmp_path, library):
    """As MoisesDB unpacked only in part leaves it: its data.json, no sounds."""
    folder = tmp_path / "song"
    folder.mkdir()
    track = {"id": "x", "extension": "wav"}
    (folder / MULTITRACK).write_text(
        json.dumps({"song": "A", "stems": [{"stemName": "bass", "tracks": [track]}]})
    )
    with pytest.raises(AdamusError, match="song: the sounds of its stems are not in the folder"):
        library.draft(folder)


@pytest.mark.parametrize("text", ["{", "{}", '{"song": "A", "stems": []}'])
def test_a_multitrack_folder_whose_data_cannot_be_read_is_refused(tmp_path, library, text):
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / MULTITRACK).write_text(text)
    with pytest.raises(AdamusError, match=f"bad: its {MULTITRACK}"):
        library.draft(tmp_path / "bad")
    assert list_of(library) == []


def test_the_stems_of_a_song_come_at_the_rate_asked_as_long_as_each_other(library, song_id):
    rate = 48000
    stems = stems_in(library.folder(song_id), rate)
    assert tuple(stems) == STEMS_FILE
    assert {stem.shape for stem in stems.values()} == {(round(synthetic.SECONDS * rate), 2)}
    assert all(stem.dtype == np.int16 for stem in stems.values())
    made = synthetic.stems_audio()
    for name in STEMS_FILE:  # each as loud as it was made (AAC rings where a tone changes)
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
    with pytest.raises(AdamusError, match="no such song"):
        library.song(name)
    with pytest.raises(AdamusError, match="no such draft"):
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
    with pytest.raises(AdamusError, match=problem):
        library.keep(draft, title, None, None if picture is None else tmp_path / picture)
    assert library.song(song_id).title == synthetic.TITLE and len(list_of(library)) == 1


def test_a_discarded_draft_leaves_the_song_as_it_was(library, song_id):
    before = library.song(song_id)
    library.discard(library.draft_of(song_id).id)
    assert library.song(song_id) == before and list_of(library) == []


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
    with pytest.raises(AdamusError, match=f"{song_id}: song.json cannot be read"):
        library.song(song_id)


def test_an_analysis_that_cannot_be_read_says_which(library, song_id):
    (library.root / song_id / FILE_ANALYSIS).write_text('{"beats": []}')
    with pytest.raises(AdamusError, match=f"{song_id}: analysis.json cannot be read"):
        analysis_in(library.folder(song_id))


def test_a_file_that_is_not_there_is_said_to_be_missing(tmp_path):
    with pytest.raises(AdamusError, match="gone.stem.mp4 is missing"):
        decode(tmp_path / "gone.stem.mp4", 48000)


def test_a_stem_is_kept_as_nothing_in_the_slices_whose_middle_its_analysis_does_not_hear():
    """Ten slices of a second; not heard from 2.4 to 4.4 s: the slices whose middles are 2.5 and
    3.5 s, not that of 4.5 s."""
    levels = [0.5] * 10
    assert heard_in(levels, 10.0, [[2.4, 4.4]]) == [0.5] * 2 + [None] * 2 + [0.5] * 6
    assert heard_in(levels, 10.0, []) == levels


def test_a_sound_is_stored_without_loss_in_16_bits(tmp_path):
    rng = np.random.default_rng(0)
    sound = rng.integers(-FULL_SCALE, FULL_SCALE, (STORED_RATE, 2)) / FULL_SCALE
    store(tmp_path / "sound.m4a", sound)
    assert np.array_equal(decode(tmp_path / "sound.m4a", STORED_RATE), sound)


def test_a_sound_that_cannot_be_written_says_which(tmp_path):
    (tmp_path / "taken.m4a").mkdir()  # a folder where the file would be
    with pytest.raises(AdamusError, match="taken.m4a: macOS cannot write it"):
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
