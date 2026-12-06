"""server.comments: comments on parts of a session, kept in comments.json in its folder."""

import json
import re
import threading
from datetime import datetime

import pytest
from pydantic import ValidationError

from adamus import constants as c
from adamus.errors import AdamusError
from adamus.server import comments
from adamus.server.api_models import BACKWARDS, CommentText, NewComment

PART = NewComment(start_s=1.5, end_s=4.0, tracks=["signal-AF7", "stem-drums"], text=" Too loud. ")


def test_a_session_nobody_wrote_about_has_no_comments(tmp_path):
    assert comments.comments_in(tmp_path) == []


def test_a_comment_on_a_part_by_the_person_at_this_computer_now(tmp_path):
    before = datetime.now().astimezone().replace(microsecond=0)
    (added,) = comments.add(tmp_path, PART)
    (first,) = added.entries
    assert (added.start_s, added.end_s, added.tracks) == (1.5, 4.0, ["signal-AF7", "stem-drums"])
    assert (first.author, first.text) == (comments.operator(), "Too loud.")
    assert before <= datetime.fromisoformat(first.written) <= datetime.now().astimezone()
    assert datetime.fromisoformat(first.written).utcoffset() is not None  # said with its offset
    assert comments.comments_in(tmp_path) == [added]


def test_a_comment_over_every_track_has_no_tracks(tmp_path):
    (added,) = comments.add(tmp_path, PART.model_copy(update={"tracks": None}))
    assert added.tracks is None
    assert json.loads((tmp_path / c.FILE_COMMENTS).read_text())[0]["tracks"] is None


def test_the_file_is_the_comments_as_the_api_sends_them_to_be_read_and_written_by_hand(tmp_path):
    (added,) = comments.add(tmp_path, PART)
    written = (tmp_path / c.FILE_COMMENTS).read_text()
    assert json.loads(written) == [added.model_dump()]
    assert written.startswith("[\n  {\n") and written.endswith("]\n")  # indented, a line at its end


def test_comments_and_entries_have_ids_of_their_own(tmp_path):
    comments.add(tmp_path, PART)
    first, second = comments.add(tmp_path, PART)
    replied = comments.reply(tmp_path, second.id, "Yes.")[1]
    ids = [first.id, second.id, *(entry.id for c_ in (first, replied) for entry in c_.entries)]
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch("[0-9a-f]{8}", found) for found in ids)  # as Claude writes them too


def test_a_reply_goes_after_the_entries_of_its_comment_only(tmp_path):
    comments.add(tmp_path, PART)
    first, second = comments.add(tmp_path, PART)
    comments.reply(tmp_path, first.id, "First reply.")
    replied = comments.reply(tmp_path, first.id, "Second reply.")
    assert [entry.text for entry in replied[0].entries] == [
        "Too loud.",
        "First reply.",
        "Second reply.",
    ]
    assert replied[1] == second


def test_a_reply_written_into_the_file_meanwhile_stays(tmp_path):
    """As Claude replies by writing into the file while the app is open."""
    (added,) = comments.add(tmp_path, PART)
    by_hand = json.loads((tmp_path / c.FILE_COMMENTS).read_text())
    claude = {"id": "claude01", "author": "Claude", "written": "2026-12-05T20:00:00+01:00",
              "text": "Fixed."}  # fmt: skip
    by_hand[0]["entries"].append(claude)
    (tmp_path / c.FILE_COMMENTS).write_text(json.dumps(by_hand))
    replied = comments.reply(tmp_path, added.id, "Thanks.")
    assert [(e.author, e.text) for e in replied[0].entries][1:] == [
        ("Claude", "Fixed."), (comments.operator(), "Thanks."),
    ]  # fmt: skip


def test_a_comment_resolved_and_open_again_the_others_as_they_were(tmp_path):
    first, second = comments.add(tmp_path, PART)[0], comments.add(tmp_path, PART)[1]
    assert not first.resolved  # a new comment is open
    resolved = comments.resolve(tmp_path, second.id, True)
    assert resolved == [first, second.model_copy(update={"resolved": True})]
    assert comments.comments_in(tmp_path) == resolved
    assert comments.resolve(tmp_path, second.id, False) == [first, second]


def test_a_reply_deleted_alone_and_a_comment_with_its_replies(tmp_path):
    (added,) = comments.add(tmp_path, PART)
    other = comments.add(tmp_path, PART)[1]
    replied = comments.reply(tmp_path, added.id, "One.")
    replied = comments.reply(tmp_path, added.id, "Two.")[0]
    left = comments.delete(tmp_path, added.id, replied.entries[1].id)
    assert [entry.text for entry in left[0].entries] == ["Too loud.", "Two."]
    assert comments.delete(tmp_path, added.id, added.entries[0].id) == [other]
    assert comments.comments_in(tmp_path) == [other]


@pytest.mark.parametrize("text", ["", "  ", "\n"])
def test_a_comment_or_reply_without_text_is_refused(text):
    for model in (NewComment, CommentText):
        with pytest.raises(ValidationError, match="at least 1 character"):
            model.model_validate({"start_s": 0, "end_s": 1, "text": text})


def test_the_spaces_around_a_text_are_not_kept():
    assert (PART.text, CommentText(text=" Yes.\n").text) == ("Too loud.", "Yes.")


@pytest.mark.parametrize("end_s", [1.5, 1.0])
def test_a_part_that_ends_before_it_begins_is_refused(end_s):
    with pytest.raises(ValidationError, match=BACKWARDS):
        NewComment.model_validate(PART.model_dump() | {"end_s": end_s})


def test_a_comment_or_an_entry_that_is_not_there_is_said_so(tmp_path):
    (added,) = comments.add(tmp_path, PART)
    for missing in (
        lambda: comments.reply(tmp_path, "gone", "Hello."),
        lambda: comments.resolve(tmp_path, "gone", True),
        lambda: comments.delete(tmp_path, "gone", added.entries[0].id),
    ):
        with pytest.raises(LookupError, match="no comment gone"):
            missing()
    with pytest.raises(LookupError, match="no entry gone"):
        comments.delete(tmp_path, added.id, "gone")
    assert comments.comments_in(tmp_path) == [added]


@pytest.mark.parametrize("written", ["{", "{}", '[{"id": "x"}]'])
def test_a_file_that_holds_no_comments_is_said_with_why(tmp_path, written):
    (tmp_path / c.FILE_COMMENTS).write_text(written)
    with pytest.raises(
        AdamusError, match=f"^{c.FILE_COMMENTS} cannot be read: \\d+ validation error"
    ):
        comments.comments_in(tmp_path)


def test_a_file_that_cannot_be_read_is_changed_by_nothing(tmp_path):
    """Read as no comments, it would be written over with the next one, and all lost."""
    written = '[{"id": "a", "start_s": 1, "end_s": 2, "entries": [],}]'  # a comma too many
    (tmp_path / c.FILE_COMMENTS).write_text(written)
    for change in (
        lambda: comments.add(tmp_path, PART),
        lambda: comments.reply(tmp_path, "a", "Hello."),
        lambda: comments.resolve(tmp_path, "a", True),
        lambda: comments.delete(tmp_path, "a", "b"),
    ):
        with pytest.raises(AdamusError, match=f"{c.FILE_COMMENTS} cannot be read"):
            change()
        assert (tmp_path / c.FILE_COMMENTS).read_text() == written


def test_comments_written_at_once_are_all_kept(tmp_path):
    texts = [f"Comment {n}." for n in range(20)]
    parts = [PART.model_copy(update={"text": text}) for text in texts]
    writers = [threading.Thread(target=comments.add, args=(tmp_path, part)) for part in parts]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join()
    assert sorted(found.entries[0].text for found in comments.comments_in(tmp_path)) == sorted(
        texts
    )


def test_the_person_is_their_full_name_or_without_one_their_account(monkeypatch):
    class Account:
        pw_name = "ada"
        pw_gecos = "Ada Lovelace,,,"

    monkeypatch.setattr(comments.pwd, "getpwuid", lambda uid: Account)
    assert comments.operator() == "Ada Lovelace"
    Account.pw_gecos = ""
    assert comments.operator() == "ada"


def test_a_comment_written_by_hand_without_tracks_is_over_every_track_and_its_own_fields_stay(
    tmp_path,
):
    """As Claude might write one into the file."""
    by_hand = [{"id": "hand", "start_s": 1, "end_s": 2, "resolved": True, "entries": [
        {"id": "first", "author": "Claude", "written": "2026-12-05T20:00:00+01:00", "text": "A.",
         "mood": "calm"},
    ]}]  # fmt: skip
    (tmp_path / c.FILE_COMMENTS).write_text(json.dumps(by_hand))
    (found,) = comments.reply(tmp_path, "hand", "B.")
    assert found.tracks is None
    kept = json.loads((tmp_path / c.FILE_COMMENTS).read_text())[0]
    assert kept["resolved"] is True and kept["entries"][0]["mood"] == "calm"


@pytest.mark.parametrize(
    ("written", "why"),
    [
        ('[{"id": "a", "start_s": NaN, "end_s": 2, "entries": [{"id": "b", "author": "A", '
         '"written": "", "text": "T."}]}]', "finite number"),
        ('[{"id": "a", "start_s": 1, "end_s": 2, "entries": []}]', "at least 1 item"),
        ('[{"id": "a", "start_s": 1, "end_s": 2, "entries": [{"id": "a", "author": "A", '
         '"written": "", "text": "T."}, {"id": "b", "author": "A", "written": "", "text": "T."}, '
         '{"id": "b", "author": "A", "written": "", "text": "T."}]}]',
         "cannot be read: ids twice: a, b$"),
        ('[{"id": "a", "start_s": 1, "end_s": 2, "tracks": [], "entries": [{"id": "b", '
         '"author": "A", "written": "", "text": "T."}]}]', "at least 1 item"),
    ],
)  # fmt: skip
def test_a_file_with_a_time_no_number_no_entries_no_tracks_or_an_id_twice_is_said(
    tmp_path, written, why
):
    (tmp_path / c.FILE_COMMENTS).write_text(written)
    with pytest.raises(AdamusError, match=why):
        comments.comments_in(tmp_path)


def test_a_new_comment_at_a_time_no_number_is_refused():
    with pytest.raises(ValidationError, match="finite number"):
        NewComment.model_validate({"start_s": float("nan"), "end_s": 1, "text": "A."})


def test_a_new_comment_over_no_track_is_refused():
    with pytest.raises(ValidationError, match="at least 1 item"):
        NewComment.model_validate(PART.model_dump() | {"tracks": []})
