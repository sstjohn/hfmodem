# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The pulses of the base and tone levels at 48 kHz, centre tap 1.

Each is a cosine-spectrum pulse for the 512-sample symbol, worked out at 3 kHz and
raised to 48 kHz by one 32-tap low-pass filter. ``P8`` and ``P9`` are the root raised
cosine at roll-off 1, held to 128 and 64 points; ``P500`` is the raised cosine at
roll-off 1 for half that symbol, which ends by itself at offsets -256 and 256.
"""
import numpy as np

_UP = 16


def _root(at):
    return np.sinc(at / 16 + 0.5) + np.sinc(at / 16 - 0.5)


def _raised(points) -> np.ndarray:
    """The 48 kHz pulse whose 3 kHz points, an even count with the centre just past the
    middle, are given."""
    u = np.arange(-_UP, _UP)
    lowpass = (0.54 + 0.46 * np.cos(np.pi * u / _UP)) * np.sinc(2 * 125 / 48000 * u)
    spread = np.zeros(_UP * len(points))
    spread[::_UP] = points
    pulse = np.append(np.convolve(spread, lowpass), (0, 0))
    return pulse / pulse[len(pulse) // 2]


P8 = _raised(_root(np.arange(-64, 64)))
P9 = _raised(_root(np.arange(-32, 32)))
P500 = _raised(_root(np.arange(-16, 16)) * np.sinc(np.arange(-16, 16) / 16))[_UP:-_UP]
