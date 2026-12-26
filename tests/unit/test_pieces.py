"""pieces: a long sound given to a model piece by piece."""

import numpy as np

from adamus.song_models.pieces import pieces


def test_across_an_overlap_one_piece_fades_in_as_evenly_as_the_one_before_fades_out():
    """Each heard more than not at all and less than whole there, both together whole, the
    fade in the mirror of the fade out."""
    overlap = 4
    (_, end, before), (start, _, after), _ = pieces(20, 10, overlap)
    fading_out, fading_in = before[-overlap:], after[:overlap]
    assert end - start == overlap
    assert np.all((fading_in > 0) & (fading_in < 1))
    assert np.allclose(fading_in + fading_out, 1.0)
    assert np.allclose(fading_in, fading_out[::-1])
