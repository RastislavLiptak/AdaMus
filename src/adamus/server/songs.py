"""The songs of the library as the app shows them: what each is called, and how loud it and
each of its stems are along it; a stem not heard as nothing there (song_library.loudness). And a
song being added, as far as it is."""

from adamus import song_library
from adamus.server import api_models
from adamus.server.song_adder import Adding
from adamus.stems import shown, title_of


def song_view(song: song_library.Song) -> api_models.Song:
    order = list(song.stems)
    return api_models.Song(
        id=song.id, title=song.title, artist=song.artist, length_s=song.duration_s,
        loudness=song.loudness,
        stems=[api_models.Stem(title=title_of(name), loudness=song.stems[name],
                               track=order.index(name))
               for name in shown(order)],  # fmt: skip
        cover=None if song.cover is None else str(song.cover.stat().st_mtime_ns),
    )  # fmt: skip


def adding_view(adding: Adding) -> api_models.Adding:
    return api_models.Adding(
        step=adding.step, done=adding.done, seconds_left=adding.seconds_left, ended=adding.ended,
        draft=None if adding.draft is None else song_view(adding.draft), problem=adding.problem,
    )  # fmt: skip


def page_of(songs: list[song_library.Song], offset: int, limit: int) -> api_models.SongPage:
    shown = songs[offset : offset + limit]
    return api_models.SongPage(total=len(songs), songs=[song_view(song) for song in shown])
