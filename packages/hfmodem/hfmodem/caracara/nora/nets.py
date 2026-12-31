# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""NORA V2 speech nets, one row per 30 ms, with context on both sides."""
from __future__ import annotations

import numpy as np

from .. import speech
from ..net import both_ways, dense, recur
from ..weights import load

HOPS = 3
FEATURES = speech.SHAPE + 2
VALUES = 19


def analysis(samples):
    """Use the same 10 ms analysis as RADE, including the last partial 30 ms."""
    samples = np.asarray(samples, float)
    count = (len(samples) + HOPS * speech.HOP - 1) // (HOPS * speech.HOP)
    padded = np.pad(samples, (0, (count * HOPS + 3) // 4 * 4 * speech.HOP - len(samples)))
    return (speech.frames(padded).reshape(-1, FEATURES)[:count * HOPS],
            speech.spectrum(padded)[:count * HOPS])


class _Net:
    width = VALUES
    mode = 'NORA V2'

    def __init__(self, source, part):
        self.w = {k.removeprefix(part + '.'): np.asarray(v, np.float32)
                  for k, v in load(source).items() if k.startswith(part + '.')}
        self.depth = sum(k.endswith('.weight_ih_l0') for k in self.w)
        inputs = 3 * self.width if part == 'rx' else HOPS * (FEATURES + speech.MELS)
        outputs = HOPS * (FEATURES + speech.MELS) if part == 'rx' else 2 * self.width
        if (not self.depth or 'inp.weight' not in self.w or self.w['inp.weight'].shape[1] != inputs
                or 'out.weight' not in self.w or self.w['out.weight'].shape[0] != outputs):
            raise ValueError(f'expected {self.mode} {part} weights')

    def run(self, rows, states=None, advance=None):
        layers = [np.tanh(dense(self.w, 'inp', rows))]
        for i in range(self.depth):
            name = f'rnn.{i}'
            if states is None:
                layers.append(both_ways(self.w, name, layers[-1]))
            else:
                x = layers[-1]
                forward = recur(self.w, name, x, states.get(i))
                states[i] = forward[advance - 1].copy()
                reverse = recur(self.w, name, x[::-1], suffix='_reverse')[::-1]
                layers.append(np.concatenate([forward, reverse], 1))
        layers = [x[:advance] for x in layers]
        mixed = dense(self.w, 'mix', np.concatenate(layers, 1))
        return dense(self.w, 'out', np.maximum(mixed, 0))


class Encoder(_Net):
    def __init__(self, source):
        super().__init__(source, 'tx')

    def __call__(self, samples):
        if not len(samples):
            return np.empty((0, self.width), np.complex64)
        return self.values(*analysis(samples))

    def values(self, said, spectrum, states=None, advance=None):
        rows = np.c_[said / 3, (spectrum + 4) / 4].reshape(-1, HOPS * (FEATURES + speech.MELS))
        values = self.run(rows, states, advance).view(np.complex64)
        return self.normalize(values)

    @staticmethod
    def normalize(values):
        return values / np.sqrt(np.maximum((abs(values) ** 2).mean(1, keepdims=True), 1e-8))


class Decoder(_Net):
    def __init__(self, source):
        super().__init__(source, 'rx')

    def __call__(self, values, log_snr):
        pairs = np.ascontiguousarray(values, np.complex64).view(np.float32)
        out = self.run(np.c_[pairs, np.asarray(log_snr, np.float32) / 2])
        return (out[:, :HOPS * FEATURES].reshape(-1, FEATURES),
                out[:, HOPS * FEATURES:].reshape(-1, speech.MELS))
