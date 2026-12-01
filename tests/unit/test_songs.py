"""songs: the songs of the library as the app shows them."""

from dataclasses import replace

from adamus.server.songs import song_view
from adamus.song_library import song_in
from tests.support.stand_in_songs import place_song


def test_a_stem_is_shown_as_the_library_keeps_it_nothing_where_it_is_not_heard(tmp_path):
    song = song_in(place_song(tmp_path))
    bass = [0.5, None, 0.2]
    shown = song_view(replace(song, stems={**song.stems, "bass": bass}))
    assert [stem.loudness for stem in shown.stems if stem.title == "Bass"] == [bass]
