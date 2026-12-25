"""The low cut of the music at rest. The effects before it take the high frequencies, and what the
makeup then gives back in loudness goes to the low ones: rest was heard as boomy. Of the 24 pairs
of timbres of rest told apart blind, the one with no more under 630 Hz than the other won 11 and
lost 1; with more it won 4 and lost 7. Taking the low frequencies away won on 7 of 8 places, deep
or not, and lost on none (blind, 2026-12-25).

A first-order high pass at LOW_CUT_HZ, within 6 % of the loudness of the curve picked there, which
is less than was ever noticed (8 %).
"""

import numpy as np
from scipy.signal import bilinear

from adamus.realtime.filters import Filter

LOW_CUT_HZ = 700.0


def low_cut(rate: int) -> Filter:
    """The low cut at ``rate``."""
    corner = 1 / (2 * np.pi * LOW_CUT_HZ)
    b, a = bilinear([corner, 0.0], [corner, 1.0], rate)
    return np.asarray(b), np.asarray(a)
