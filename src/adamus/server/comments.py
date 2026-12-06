"""Comments on parts of a stored session, as a document has them, kept as a log of issues: a
part of its timeline is marked (over every track or some) and written about; anyone may reply,
and resolve a comment, or open it again; what is written stays as it was written; an entry
deleted takes its replies with it when it is the comment itself.

They are kept in comments.json in the folder of the session, a list of Comment as the API sends
it, so that whoever reads the folder reads them too, and may add to them by the same format:
the person at this computer writes through the app, under their name; Claude writes into the
file, under its own. Each change reads the file as it is then, so that neither undoes the other.
A text comes as the API takes it (api_models.Writing): without the spaces around it, never empty.
"""

import os
import pwd
import secrets
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from adamus import constants as c
from adamus.errors import AdamusError
from adamus.server.api_models import Comment, CommentEntry, NewComment
from adamus.song_library import write_whole

ID_BYTES = 4  # of an id of a comment or an entry: eight letters, unique within a session
TIME_PRECISION = "seconds"  # of when an entry was written
COMMENTS = TypeAdapter(list[Comment])
CHANGING = threading.Lock()  # one change of the comments of any session at a time


def comments_in(folder: Path) -> list[Comment]:
    """The comments of the session in ``folder``, in the order they were written; none when
    nobody has written any. A file that is no list of comments, or whose ids are not each its
    own, is said, with why."""
    path = folder / c.FILE_COMMENTS
    if not path.is_file():
        return []
    try:
        found = COMMENTS.validate_json(path.read_bytes())
    except ValidationError as problem:
        raise AdamusError(f"{c.FILE_COMMENTS} cannot be read: {problem}") from problem
    ids = Counter(one.id for comment in found for one in (comment, *comment.entries))
    if twice := sorted(one for one, count in ids.items() if count > 1):
        raise AdamusError(f"{c.FILE_COMMENTS} cannot be read: ids twice: {', '.join(twice)}")
    return found


def written(folder: Path, comments: list[Comment]) -> list[Comment]:
    write_whole(
        folder / c.FILE_COMMENTS, COMMENTS.dump_json(comments, indent=2).decode() + c.LINE_END
    )
    return comments


def operator() -> str:
    """The person at this computer, by the full name of their account; its short name without
    one."""
    account = pwd.getpwuid(os.getuid())
    return account.pw_gecos.split(",")[0].strip() or account.pw_name


def entry(text: str) -> CommentEntry:
    """What the person at this computer writes now."""
    when = datetime.now().astimezone().isoformat(timespec=TIME_PRECISION)
    return CommentEntry(id=secrets.token_hex(ID_BYTES), author=operator(), written=when, text=text)


def find(comments: list[Comment], comment_id: str) -> Comment:
    found = next((comment for comment in comments if comment.id == comment_id), None)
    if found is None:
        raise LookupError(f"no comment {comment_id}")
    return found


def add(folder: Path, new: NewComment) -> list[Comment]:
    """A new comment on the part ``new`` marks, with its text, after the others."""
    first = entry(new.text)
    with CHANGING:
        comment = Comment(
            id=secrets.token_hex(ID_BYTES), start_s=new.start_s, end_s=new.end_s,
            tracks=new.tracks, entries=[first],
        )  # fmt: skip
        return written(folder, [*comments_in(folder), comment])


def reply(folder: Path, comment_id: str, text: str) -> list[Comment]:
    """A reply to a comment, after its other entries."""
    answer = entry(text)
    with CHANGING:
        comments = comments_in(folder)
        find(comments, comment_id).entries.append(answer)
        return written(folder, comments)


def resolve(folder: Path, comment_id: str, resolved: bool) -> list[Comment]:
    """A comment resolved, or open again."""
    with CHANGING:
        comments = comments_in(folder)
        find(comments, comment_id).resolved = resolved
        return written(folder, comments)


def delete(folder: Path, comment_id: str, entry_id: str) -> list[Comment]:
    """An entry deleted: a reply alone, the comment itself with its replies."""
    with CHANGING:
        comments = comments_in(folder)
        comment = find(comments, comment_id)
        index = position(comment.entries, entry_id)
        if index == 0:
            comments.remove(comment)
        else:
            del comment.entries[index]
        return written(folder, comments)


def position(entries: list[CommentEntry], entry_id: str) -> int:
    index = next((i for i, one in enumerate(entries) if one.id == entry_id), None)
    if index is None:
        raise LookupError(f"no entry {entry_id}")
    return index
