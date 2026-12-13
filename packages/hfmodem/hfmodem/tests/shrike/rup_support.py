# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Pure test vectors; no device or host entry point."""
import numpy as np

from hfmodem.shrike import rup
from hfmodem.shrike.coding import crc16


def frame(call='N1ZZZ', tag='0I', locator='FN21BG', x=3, layout=9):
    """Any frame, including ones `rup.frame` refuses to build."""
    value = 0
    for ch in call.ljust(7):
        value = value * 37 + ' 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'.index(ch)
    loc = 0
    for ch, base, radix in zip(locator, 'AA00AA', (18, 18, 10, 10, 25, 25)):
        loc = loc * radix + ord(ch) - ord(base)
    value = ((value * 256 + ((ord(tag[1]) - 65) * 16 + int(tag[0]))) * 20250001 + loc) * 8 + x
    data = value.to_bytes(9, 'big') + bytes([layout])
    return data + crc16(data, 'ccitt-false').to_bytes(2, 'big')


def waveform(raw=None, *, offset=0., timing=6173, noise=0., fading=False, seed=1):
    z = rup.baseband(frame() if raw is None else raw, 12000)
    t = np.arange(len(z)) / 12000
    if fading:
        z *= (0.65 + 0.35 * np.cos(2 * np.pi * .37 * t)) * np.exp(.15j * np.sin(2 * np.pi * .2 * t))
        z += .2 * np.r_[np.zeros(9), z[:-9]]
    x = np.real(z * np.exp(2j * np.pi * (1500 + offset) * t))
    x = np.pad(x, (timing, 16000))
    x += np.random.default_rng(seed).normal(0, noise, len(x))
    return x
