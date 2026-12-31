# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Access signature and station word at the head of a burst."""
import numpy as np

_CHIPS = np.array([75 if bit == "1" else -75 for bit in "11100010010"])


def _word(identifier):
    check = 255
    for shift in range(15, -1, -1):
        feedback = (check >> 7) ^ ((identifier >> shift) & 1)
        check = ((check << 1) & 255) ^ (7 * feedback)
    return (identifier << 8) | check


def signature(identifier: int):
    if not 1 <= identifier <= 65534:
        raise ValueError("access identifier must be in 1..65534")
    tones = ((_word(identifier) >> np.arange(22, -1, -2)) & 3)*100 - 150
    offsets = np.r_[np.zeros(15), _CHIPS.repeat(2), tones, np.zeros(16)]
    phase = (1500 + offsets.repeat(480)).cumsum() * (2*np.pi/48000)
    x = .8 * np.sin(phase)
    x[:480] *= np.arange(480)/480
    x[-480:] *= np.arange(479, -1, -1)/480
    return x.astype(np.float32)


def detect(x):
    """Find the 220 ms chip sequence in 6 kHz baseband, then check the 12 dibits."""
    # Lag 20 gives opposite signs of quadrature for the two chip frequencies.
    z = x[20:] * x[:-20].conj()
    starts = np.arange(0, len(x)-2040+1, 10)
    indices = starts[:, None] + 120*np.arange(11)
    sums = np.r_[0j, z.cumsum(dtype=complex)]
    correlation = (sums[indices+100]-sums[indices]) @ np.sign(_CHIPS)
    power = np.r_[0., np.cumsum(abs(x)**2, dtype=float)]
    norm = power[starts+1320]-power[starts]
    score = abs(correlation)/np.maximum(norm, 1e-20)
    k = score.argmax()
    if score[k] < .43:
        return None
    offset = np.angle(-1j*correlation[k])*300/(2*np.pi)
    if abs(offset) > 80:
        return None
    freq = offset + np.arange(-150, 151, 100)
    bank = np.exp((-2j*np.pi/6000) * np.outer(np.arange(60), freq))
    for j in (k, k-1, k+1):
        if 0 <= j < len(starts):
            y = x[starts[j]+1320:starts[j]+2040].reshape(12, 60)
            digits = abs(y @ bank).argmax(axis=1)
            word = int(digits @ (1 << np.arange(22, -1, -2)))
            station = word >> 8
            if 0 < station < 65535 and _word(station) == word:
                return station, int(starts[j]+2040)
    return None
