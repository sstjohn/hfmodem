# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Physical formats indexed by the control word recommendation."""
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path

import numpy as np

from .draw import Draw
from .tables import load


@dataclass(frozen=True)
class Mode:
    rec: int
    band: int | str
    index: int
    k: int
    frames: int
    alphabet: int | str
    code: str

    @property
    def width(self):
        return 2300 if self.band in (2400, 'T32') else 1200 if self.band == 1200 else 500

    @property
    def carriers(self):
        return self.band // 50

    @property
    def q(self):
        return self.alphabet if isinstance(self.alphabet, int) else 8 if self.alphabet == 'e' else 6

    @property
    def n(self):
        return 5*self.frames*self.carriers*self.q if self.frames else 360 if self.index == -1 else 960

    @property
    def check(self):
        return 24 if self.code == 'polar' else 16 if self.k < 512 else 32

    @property
    def size(self):
        return (self.k - self.check) // 8

    @property
    def symbol(self):
        return {'T16': 320, 'T8': 160, 'T8L': 320, 'T32': 128}[self.band]

    @property
    def seed(self):
        return 2026 + ((4 if self.k == 640 else self.index % 2) if self.code == 'tone' else self.index)

    def samples(self, data, controls=1, double=False):
        if self.frames:
            wide = self.band >= 1200
            return 4416 + 192*(11 if wide else 12) + 1152*self.frames*(data + controls*(1+double))
        head = 8704 if self.band == 'T32' else 12800*(1+double)
        return head + (360*(1+double) + 960*data)//self.q*self.symbol


MODES = {row[0]: Mode(*row) for row in json.loads(Path(__file__).with_name('format.json').read_text())}
for index, band in enumerate(('T16', 'T8', 'T32', 'T8L')):
    for rate in range(2):
        rec = (2*index+2) % 8 + rate
        MODES[rec] = Mode(rec, band, 2*index+rate, 320+160*rate, 0, (4, 3, 5, 3)[index], 'tone')
MODES[8] = Mode(8, 'T32', 8, 640, 0, 5, 'tone')
CONTROL = Mode(-1, '', -1, 184, 0, 1, 'polar')
WIDTHS = (500, 1200, 2300)


def bits(values, width):
    return ((np.asarray(values, dtype=int)[..., None] >> np.arange(width-1, -1, -1)) & 1).astype('B')


def labels(binary, width):
    return np.reshape(binary, (-1, width)) @ (1 << np.arange(width-1, -1, -1))


@cache
def points(alphabet):
    if isinstance(alphabet, str):
        xy = np.asarray(load()['points'][alphabet])
        return xy[:, 0] + 1j*xy[:, 1]
    t = np.arange(1 << (alphabet//2))
    levels = 2*np.argsort(t ^ (t >> 1)) - t[-1]
    return (levels[:, None] + 1j*levels).ravel() / np.sqrt(2*np.mean(levels**2))


@cache
def label_order(alphabet, rate):
    # Measured labels are in rank order. Only 500/17 exchanges the last pair.
    if alphabet == 'e':
        return (0, 1, 2, 3, 4, 5, 7, 6) if rate == 3008/4000 else range(8)
    if isinstance(alphabet, str):
        return range(6)
    constellation = points(alphabet)
    q = int(np.log2(len(constellation)))
    rng = Draw(0)
    sent = rng.integers(2, 20000*q).reshape(-1, q)
    noise = np.array([rng.normal() for _ in range(40000)]).reshape(2, -1)
    noise = (noise[0]+1j*noise[1])/np.sqrt(2)
    signal = constellation[labels(sent, q)]
    selectors = bits(np.arange(1 << q), q).astype(bool)
    low, high = -10., 40.
    for _ in range(30):
        mid = (low + high)/2
        scale = 10**(mid/20)
        y = signal*scale + noise
        weight = np.exp(-abs(y[:, None]-constellation*scale)**2)
        prob = np.where(sent, weight @ selectors, weight @ ~selectors) / weight.sum(axis=1)[:, None]
        score = 1 + np.mean(np.log2(prob), axis=0)
        if score.sum() >= q*rate:
            high, best = mid, score
        else:
            low = mid
    return np.argsort(-best)
