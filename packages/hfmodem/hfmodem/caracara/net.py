# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Run the trained nets: dense layers and gated recurrent units, in numpy."""
from __future__ import annotations

import numpy as np


def dense(weights, name: str, x: np.ndarray) -> np.ndarray:
    return x @ weights[f'{name}.weight'].T + weights[f'{name}.bias']


def recur(weights, name: str, x: np.ndarray, state=None, suffix: str = '') -> np.ndarray:
    """One gated recurrent layer over the rows of x."""
    part = lambda kind: weights[f'{name}.{kind}_l0{suffix}']
    drive = x @ part('weight_ih').T + part('bias_ih')
    loop, bias = part('weight_hh'), part('bias_hh')
    width = loop.shape[1]
    state = np.zeros(width, np.float32) if state is None else state
    out = np.empty((len(x), width), np.float32)
    for i, row in enumerate(drive):
        back = loop @ state + bias
        gate = 1 / (1 + np.exp(-(row[:2 * width] + back[:2 * width])))
        fresh = np.tanh(row[2 * width:] + gate[:width] * back[2 * width:])
        out[i] = state = fresh + gate[width:] * (state - fresh)
    return out


def both_ways(weights, name: str, x: np.ndarray) -> np.ndarray:
    ahead = recur(weights, name, x)
    behind = recur(weights, name, x[::-1], suffix='_reverse')[::-1]
    return np.concatenate([ahead, behind], 1)
