"""jukebox: the way through a song, beat after beat, without end and without hearing anything
again before the rest has been heard."""

import numpy as np

from adamus.realtime.jukebox import AHEAD_BEATS, RECENT, RUN_BEATS, Jukebox


def walk(jukebox: Jukebox, steps: int) -> list[int]:
    """The beats heard over ``steps`` beats, from the first."""
    heard = [jukebox.first]
    for _ in range(steps - 1):
        heard.append(jukebox.following(heard[-1]))
    return heard


def jukebox(count, jumps, seed=0, part=None):
    """The way through a song of ``count`` beats, all of them its part unless ``part`` says."""
    part = np.arange(count) if part is None else np.array(part)
    return Jukebox(part, jumps, np.random.default_rng(seed))


def test_it_begins_with_the_first_beat_of_its_part_and_goes_on_through_it_again_and_again():
    music = jukebox(12, [(9, 2)], part=range(2, 10))
    assert music.first == 2
    assert walk(music, 20) == [*range(2, 10), *range(2, 10), 2, 3, 4, 5]


def test_beats_left_out_of_its_part_are_jumped_round():
    music = jukebox(20, [(7, 12), (19, 0), (7, 9)], part=[*range(8), *range(12, 20)])
    assert walk(music, 16) == [*range(8), *range(12, 20)]  # never into 9, which is not in it


def test_it_goes_on_in_order_while_what_comes_is_new_however_long_its_run():
    """With a jump from every beat to the first, it still plays the song through first."""
    count = 3 * RUN_BEATS[1]
    music = jukebox(count, [(beat, 0) for beat in range(AHEAD_BEATS, count)])
    assert walk(music, count) == list(range(count))


def test_after_its_run_it_jumps_where_what_follows_was_heard_longest_ago():
    """Four parts A B C D of a run each, every part's end leading to every part's start: after
    the song once through it never goes on into what it has just heard, and every part is heard
    once in every four before any again."""
    part = RUN_BEATS[1]
    starts = [0, part, 2 * part, 3 * part]
    ends = [start + part - 1 for start in starts]
    music = jukebox(
        4 * part, [(end, start) for end in ends for start in starts if start != end + 1]
    )
    heard = walk(music, 12 * part)
    order = [heard[i] // part for i in range(0, len(heard), part)]
    assert order[:4] == [0, 1, 2, 3]
    for at in range(4, len(order) - 3, 4):
        assert sorted(order[at : at + 4]) == [0, 1, 2, 3], order


def test_what_was_heard_lately_is_not_heard_again_while_something_else_can_be():
    """A song of two halves, each leading to the start of the other and of itself: the half
    just heard is never heard again next."""
    half = RUN_BEATS[1]
    count = 2 * half
    music = jukebox(count, [(half - 1, 0), (count - 1, 0), (count - 1, half)])
    heard = walk(music, 6 * half)
    halves = [heard[i] // half for i in range(0, len(heard), half)]
    assert all(a != b for a, b in zip(halves, halves[1:], strict=False)), halves


def test_it_jumps_from_what_was_heard_within_the_recent_share_of_its_beats_not_after_it():
    """A song of 142 beats, of which what was heard within the last 71 was heard lately.
    Back at beat 93, what follows it was heard 57 beats ago: it jumps where what follows was
    heard longest ago, though its run goes on."""
    count = 142
    music = jukebox(count, [(141, 69), (93, 96), (93, 8), (135, 78), (127, 38), (50, 124)])
    heard = walk(music, 200)
    at = [i for i, beat in enumerate(heard) if beat == 93][1]

    def ago(beat):  # beats since what follows ``beat`` was last heard
        window = range(beat, beat + AHEAD_BEATS)
        return at - max(i for i in range(at + 1) if heard[i] in window)

    assert ago(94) == 57 < round(RECENT * count) < ago(8)
    assert heard[at + 1] == 8


def test_what_was_heard_just_the_recent_share_of_its_beats_ago_was_heard_lately():
    """A song of 81 beats, of which what was heard within the last 40 was heard lately. At its
    end it must jump back to beat 25, after which what follows was heard 40 beats before: lately,
    so it does not go on there for AHEAD_BEATS first. At beat 37, what follows was heard 40 beats
    before too: it jumps back to beat 8, heard longer ago, though its run goes on."""
    count = 81
    heard = walk(jukebox(count, [(count - 1, 25), (37, 8)]), 2 * count)
    landed, back = count, count + 12  # the steps it lands on beat 25 and is at beat 37
    recent = round(RECENT * count)
    assert heard[: back + 1] == [*range(count), *range(25, 38)]
    # The last beat of what follows each, heard the recent share of the beats before it.
    assert heard[landed - 1 - recent] == 25 + AHEAD_BEATS - 1
    assert heard[back - recent] == 38 + AHEAD_BEATS - 1
    assert heard[back + 1] == 8 and back - landed < AHEAD_BEATS


def test_the_same_draws_take_the_same_way_and_others_another():
    """Parts shorter than a run, so that where a run ends is drawn: in one part or another."""
    part, parts = AHEAD_BEATS, 24
    count = part * parts
    jumps = [(end, start) for end in range(part - 1, count, part) for start in range(0, count, part)
             if start != end + 1]  # fmt: skip
    ways = [walk(jukebox(count, jumps, seed), 10 * count) for seed in (0, 0, 1)]
    assert ways[0] == ways[1] and ways[0] != ways[2]


def test_after_a_jump_it_goes_on_for_four_bars_at_least_before_jumping_again():
    """Every beat can jump anywhere; however stale what comes next, no run after a jump is
    shorter than AHEAD_BEATS, but where the song ends and it must jump."""
    count = 8 * AHEAD_BEATS
    music = jukebox(count, [(a, b) for a in range(count) for b in range(0, count, 4) if b != a + 1])
    heard = walk(music, 20 * count)
    jumps = [i for i in range(1, len(heard)) if heard[i] != heard[i - 1] + 1]
    chosen = [i for i in jumps if heard[i - 1] != count - 1]
    runs = [b - a for a, b in zip(jumps, jumps[1:], strict=False) if b in chosen]
    assert chosen and min(runs) == AHEAD_BEATS + 1  # the beat it lands on, four bars after it


def test_it_is_never_caught_going_round_the_bars_before_the_end_of_its_part():
    """The part ends in a beat that leads only a few bars back, and the way on lies in those bars,
    within AHEAD_BEATS of where it lands: it takes it, and does not go round them for ever."""
    count = 4 * AHEAD_BEATS
    back = count - 1 - AHEAD_BEATS // 2  # where the end leads, half of AHEAD_BEATS before it
    way_on = back + AHEAD_BEATS // 4  # the way on: to the first beat
    music = jukebox(count, [(count - 1, back), (way_on, 0)])
    heard = walk(music, 10 * count)
    assert set(heard[-2 * count :]) == set(range(count))  # the whole part, again and again


def test_where_it_goes_on_into_what_was_not_heard_lately_it_jumps_after_half_a_minute_to_a_minute():
    """A song of 300 beats whose end leads back to beat 100, and every beat from there on to the
    first: landed at beat 100, what follows was heard a whole time through ago, not lately, and
    the first beat longer ago still. It goes on for its run, drawn anew after every jump: 64 to
    128 beats, half a minute to a minute at 128 beats a minute."""
    count, back = 300, 100
    music = jukebox(count, [(count - 1, back), *((beat, 0) for beat in range(back, count - 1))])
    heard = walk(music, 100 * count)
    runs = {heard[i - 1] - back for i in range(1, len(heard)) if heard[i] == 0}
    assert (min(runs), max(runs)) == (64, 128)
