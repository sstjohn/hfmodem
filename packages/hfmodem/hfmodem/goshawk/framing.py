# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Header symbols and OFDM cell placement."""
from dataclasses import dataclass
from functools import cache
from math import gcd

import numpy as np

from .codec import crc
from .draw import Draw, splitmix
from .modes import MODES, Mode, bits, labels, points

FRONT_SAMPLES = 2560


def fnv(text):
    x = 2166136261
    for byte in text.upper().encode('ascii'):
        x = ((x ^ byte)*16777619) & 0xffffffff
    return x


def address(call, width):
    h = fnv(call)
    return (h ^ (h >> 16)) % (1 << width)


@cache
def matrix(band):
    seed, size = {500: (157, 200), 1200: (169, 192), 2400: (121, 384),
                  'tone': (395, 96), 'reserved': ([508, 7, 32, 0], 32)}[band]
    rows = 16 if isinstance(band, int) else 20
    return Draw(seed).integers(7 if band == 'reserved' else 2, rows*size).reshape(rows, size).astype('B')


def word(info, tone=False):
    if tone:
        return (info << 8) | crc(bits(info, 12), 8, 7, 255)
    return (info << 6) | crc(bits(info, 10), 6, 3, 16)


def gray(v):
    return v ^ (v >> 1)


@dataclass(frozen=True)
class Header:
    mode: Mode
    count: int
    double: bool = False
    call: int | None = None
    front: bool = True

    def wire_position(self, block):
        return block+1 if self.double and block else block

    @property
    def band(self):
        return max(500, self.mode.band) if self.mode.frames else self.mode.band

    @property
    def samples(self):
        full = self.mode.samples(self.count - bool(self.mode.frames), double=self.double and not self.mode.frames)
        return full if self.front else full-FRONT_SAMPLES

    @property
    def value(self):
        if self.mode.frames:
            w = 5 if self.band == 500 else 6
            value = self.mode.index << w | (self.count-1)
            return word(value if self.call is None else ((1 << (10-w))-1) << w | self.call)
        if self.band == 'T32':
            return word((self.mode.seed-2026+2*self.double) << 6 | self.count)
        if self.call is not None:
            return word(15 << 6 | (self.call + 8*(self.band == 'T8L')) << 2, True)
        return word(self.mode.index << 6 | self.count << 2 | self.double << 1, True)

    def symbols(self):
        if self.mode.frames:
            raw = (bits(self.value, 16) @ matrix(self.band)) % 2
            return points(2)[labels(raw, 2)].reshape(-1, self.band//50)
        if self.band == 'T32':
            return Draw([32, 6250, self.value]).integers(32, 16)
        return gray(labels((bits(self.value, 20) @ matrix('tone')) % 2, 4))


@cache
def candidates(band):
    headers = []
    if band in ('T32', 'tone'):
        for m in MODES.values():
            if not m.frames and (m.band == 'T32') == (band == 'T32'):
                headers.extend(Header(m, n, d) for n in range(9) for d in (False, True))
        if band == 'tone':
            headers.extend(Header(MODES[r], 0, call=h) for r in (3, 1) for h in range(8))
    else:
        count = 32 if band == 500 else 64
        for m in MODES.values():
            if m.frames and max(500, m.band) == band:
                headers.extend(Header(m, n+1) for n in range(count))
        if band != 2400:
            headers.extend(Header(MODES[31 if band == 500 else 9], 1, call=h) for h in range(count))
    return headers, np.array([h.symbols().ravel() for h in headers])


@cache
def rotation(count, carriers, rows):
    g = gcd(count, carriers)
    if g == 1:
        return np.zeros(rows, int)
    sigma = []
    for group in range((rows+count-1)//count):
        rng = splitmix((count << 32)+(carriers << 16)+group)
        order = [*range(g)]
        for remaining in range(g, 1, -1):
            pick = next(rng) % remaining
            last = remaining-1
            order[last], order[pick] = order[pick], order[last]
        sigma.extend((v+g*group) % carriers for v in order for _ in range(count//g))
    return np.array(sigma[:rows])


def rotate(data, count, carriers, reverse=False):
    rows = data.reshape(-1, carriers, *data.shape[1:])
    shift = rotation(count, carriers, len(rows))
    col = (np.arange(carriers) + (1 if reverse else -1)*shift[:, None]) % carriers
    return rows[np.arange(len(rows))[:, None], col].reshape(data.shape)


def pilots(band, frames):
    c = band//50
    mask = np.zeros((frames, 6*c), bool)
    if c <= 10:
        mask[:, np.arange(c)*(17 if c == 4 else 37) % (6*c)] = True
    else:
        air = np.arange(frames)
        air[2:] += 1
        mask.reshape(frames, 6, c)[:, ::2] = air[:, None, None] % 3 == np.arange(c) % 3
    return mask.reshape(-1, c)


def bins(band):
    return np.arange(band//50) + (62-band//50)//2


def ofdm(cells, preamble=False):
    cells = np.atleast_2d(cells)
    grid = np.zeros((len(cells), 81), complex)
    grid[:, bins(cells.shape[1]*50)] = cells
    wave = np.fft.irfft(grid, axis=1)*80
    if preamble:
        return np.r_[wave[0, -64:], np.tile(wave[0], 8)]
    return np.hstack((wave[:, -32:], wave)).ravel()
