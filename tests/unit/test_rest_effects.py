"""rest_effects: the music at rest through its effects, in their order, raised by its makeup
gains, and in focus as it is; between the two it goes from the one to the other evenly; the
effects hear ahead, so nothing is delayed."""

import numpy as np

from adamus import constants as c
from adamus.realtime.envelope_smearing import EnvelopeSmearing
from adamus.realtime.filters import FilterChain
from adamus.realtime.leveler import Leveler
from adamus.realtime.makeup import NO_MAKEUP, PIECE, MakeupGains, makeup_gains
from adamus.realtime.occlusion import transmission
from adamus.realtime.presence import presence_cut
from adamus.realtime.rest_effects import (
    EFFECTS,
    RestEffects,
    bed_at_rest,
    direct_in,
)
from adamus.song_library import FULL_SCALE
from tests.support.filter_sounds import RATE, as_stem, in_blocks, loudness_db, noise, tone

MAKEUP = MakeupGains(3.0, 2.0, 1.2)


def played(
    sound: np.ndarray, gains: np.ndarray, direct: np.ndarray, makeup: MakeupGains = NO_MAKEUP
) -> np.ndarray:
    """The stems ``sound`` [stems x frames x CHANNELS] at their ``gains`` [stems x frames] played
    whole, heard on the direct path as much as ``direct`` says."""
    effects = RestEffects(RATE, len(sound), makeup)
    on = np.concatenate([sound, np.zeros((len(sound), effects.ahead, 2))], axis=1)
    effects.hear_ahead(on[:, : effects.ahead])
    together = np.sum(sound * gains[:, :, None], axis=0)
    return effects.apply(together, on[:, effects.ahead :], gains, direct)


def at_rest(sound: np.ndarray, makeup: MakeupGains = NO_MAKEUP) -> np.ndarray:
    """One stem [frames x CHANNELS] at rest."""
    return played(sound[None], np.ones((1, len(sound))), np.zeros(len(sound)), makeup)


def through_the_effects(sound: np.ndarray) -> np.ndarray:
    """One stem through the effects one after another, as it lies in ``sound``."""
    leveler, smearing = Leveler(RATE, 1), EnvelopeSmearing(RATE, 1)
    latency = leveler.latency + smearing.latency
    on = np.concatenate([sound, np.zeros((latency, 2))])
    heard = smearing(leveler(on[None]))[0, latency:]
    return FilterChain([presence_cut(RATE), *transmission(RATE)])(heard)


def test_the_effects_are_named_in_their_order():
    assert EFFECTS == ["leveler", "envelope_smearing", "presence", "occlusion"]


def test_in_focus_the_music_is_as_it_was_whatever_its_gains_at_rest():
    sound = noise()
    assert direct_in(c.FOCUS) == 1.0
    heard = played(sound[None], np.ones((1, len(sound))), np.ones(len(sound)), MAKEUP)
    assert np.abs(heard - sound).max() < 1e-12


def test_at_rest_the_music_goes_through_its_effects_and_its_makeup_gains_with_no_delay():
    sound = noise()
    raised = MAKEUP.makeup * FilterChain(MAKEUP.shelves(RATE))(through_the_effects(sound))
    assert direct_in(c.REST) == 0.0
    assert np.abs(at_rest(sound, MAKEUP) - raised).max() < 1e-6


def test_each_stem_is_leveled_alone_before_its_gain():
    """Hits in one stem move nothing of the other, and a stem that fades out fades as its gain
    says, not lifted back by its leveler."""
    steady, hits = 0.2 * tone(300.0, 2.0), 0.5 * tone(700.0, 2.0)
    hits *= (np.arange(len(hits)) % (RATE // 4) < RATE // 20)[:, None]
    fading = np.linspace(1.0, 0.0, len(hits))
    gains, direct = np.stack([np.ones(len(hits)), fading]), np.zeros(len(hits))
    heard = played(np.stack([steady, hits]), gains, direct)
    alone = at_rest(steady) + played(hits[None], fading[None], direct)
    assert np.abs(heard - alone).max() < 1e-9
    last = heard[-RATE // 4 :] - at_rest(steady)[-RATE // 4 :]
    whole = at_rest(hits)[-RATE // 4 :]
    assert np.abs(last).max() < 0.13 * np.abs(whole).max()


def test_between_rest_and_focus_the_music_grows_louder_all_along():
    """From how loud it is at rest to how loud it is in focus, with no dip and no bump
    that is heard."""
    sound = noise()
    makeup = makeup_gains(
        {"bass": as_stem(sound), "drums": as_stem(3 * noise(2))}, {"bass": 1.0},
        through_the_effects(sound), RATE,
    )  # fmt: skip
    ones = np.ones((1, len(sound)))
    loud = [
        loudness_db(played(sound[None], ones, np.full(len(sound), direct), makeup))
        for direct in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
    ]
    assert loud[0] < loud[-1] - 1.0
    assert np.all(np.diff(loud) > -0.1)  # a tenth of what is heard as a change


def test_the_music_is_the_same_whatever_blocks_it_is_heard_in():
    sound = np.stack([noise(seconds=1.0), noise(1, seconds=1.0)])
    frames = sound.shape[1]
    direct = np.clip(np.linspace(-0.5, 1.5, frames), 0.0, 1.0)  # turning as it plays
    gains = np.stack([np.ones(frames), np.linspace(0.0, 1.0, frames)])
    whole = RestEffects(RATE, 2, MAKEUP).apply(sound[0], sound, gains, direct)
    effects, done = RestEffects(RATE, 2, MAKEUP), [0]

    def block(coming: np.ndarray) -> np.ndarray:
        now = slice(done[0], done[0] + coming.shape[1])
        done[0] = now.stop
        return effects.apply(sound[0, now], coming, gains[:, now], direct[now])[None]

    assert np.abs(in_blocks(block, sound)[0] - whole).max() < 1e-9


def test_the_bed_of_a_song_is_its_stems_through_the_effects_from_its_first_frame_to_its_last():
    """Longer than a piece, two of its three stems in the bed."""
    seconds = PIECE / RATE + 1.0
    stems = {"bass": as_stem(noise(1, seconds)), "piano": as_stem(noise(2, seconds)),
             "drums": as_stem(noise(3, seconds))}  # fmt: skip
    heard = bed_at_rest(stems, {"piano": 0.5, "bass": 0.8}, RATE)
    expected = sum(gain * through_the_effects(stems[name] / FULL_SCALE)
                   for name, gain in (("piano", 0.5), ("bass", 0.8)))  # fmt: skip
    assert heard.shape == stems["bass"].shape
    assert np.abs(heard - expected).max() < 1e-6
