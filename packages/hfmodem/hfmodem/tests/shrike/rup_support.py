# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Pure test vectors; no device or host entry point."""
import numpy as np
from scipy import signal

from hfmodem.shrike.coding import CODE_K9, crc16
from hfmodem.shrike.p4rx import RRC_TAPS


def frame(call='N1ZZZ', tag='0I', locator='FN21BG', x=3, layout=9):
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
    raw = frame() if raw is None else raw
    bits = np.unpackbits(np.frombuffer(raw, np.uint8))
    coded = CODE_K9.encode(np.r_[bits[-8:], bits], terminate=False)[16:]
    air = coded.reshape(12, 16).T.ravel()
    prefix = np.unpackbits(np.frombuffer(bytes.fromhex('121d12e2121ded1d'), np.uint8))
    phases = np.r_[1., np.cumprod(1. - 2 * np.r_[prefix, air])]
    chirp = np.exp(-1j * np.pi * np.arange(96)**2 / 96)
    chips = (phases[:, None] * chirp).ravel()
    shaped = signal.upfirdn(RRC_TAPS, chips, up=16)
    shaped = np.pad(shaped, (0, 64))[64:64 + len(chips) * 16]
    z = signal.resample_poly(shaped, 5, 12)
    z /= np.sqrt(np.mean(abs(z)**2))
    t = np.arange(len(z)) / 12000
    if fading:
        z *= (0.65 + 0.35 * np.cos(2 * np.pi * .37 * t)) * np.exp(.15j * np.sin(2 * np.pi * .2 * t))
        z += .2 * np.r_[np.zeros(9), z[:-9]]
    x = np.real(z * np.exp(2j * np.pi * (1500 + offset) * t))
    x = np.pad(x, (timing, 16000))
    x += np.random.default_rng(seed).normal(0, noise, len(x))
    return x
