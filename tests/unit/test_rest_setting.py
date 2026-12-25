"""The setting of the effects at rest the owner chose by listening (2026-12-22 and
2026-12-24): changed only by listening again. What each of its numbers does is tested with its
effect."""

from adamus.realtime import envelope_smearing, leveler, makeup, occlusion, presence


def test_the_leveler_is_set_as_chosen():
    assert leveler.AMOUNT == 0.7
    assert leveler.AVERAGE_S == 0.4
    assert (leveler.ATTACK_S, leveler.RELEASE_S) == (0.001, 0.010)
    assert (leveler.DOWN_S, leveler.UP_S) == (0.001, 0.005)
    assert leveler.LOOKAHEAD_S == 0.006
    assert (leveler.MOST_CUT_DB, leveler.MOST_BOOST_DB) == (18.0, 9.0)


def test_the_envelope_smearing_is_set_as_chosen():
    assert envelope_smearing.AMOUNT == 0.6
    assert (envelope_smearing.NOW_S, envelope_smearing.AVERAGE_S) == (0.01, 0.08)
    assert (envelope_smearing.LOW_HZ, envelope_smearing.BANDS) == (250.0, 24)
    assert envelope_smearing.MOST_BOOST_DB == 9.0


def test_the_presence_cut_and_the_occlusion_are_set_as_chosen():
    assert (presence.PRESENCE_CUT_DB, presence.PRESENCE_HZ, presence.PRESENCE_Q) == (
        8.0, 2200.0, 0.7,
    )  # fmt: skip
    assert occlusion.PARTITION_HZ == 689.0


def test_the_makeup_gains_are_set_as_chosen():
    assert (makeup.STEP_BACK_DB, makeup.BASS_HZ, makeup.BASS_STEP_BACK_DB) == (2.0, 150.0, 4.0)
