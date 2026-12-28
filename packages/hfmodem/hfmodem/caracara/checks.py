# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The parity checks of FreeDV's text channel, read from the overs in assets/.

Each over sends a message of four blocks. A check joins a parity bit, the one before it and at most
three message bits, and it holds in every block of every over.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from hfmodem.core.ldpc import AccumulatorCode
from hfmodem.core.recordings import flac, kept

from . import text
from .receiver import Receiver

RECORDINGS = Path(__file__).with_name('assets')
_DIGEST = '76fe9af4a2b46a692ee38e30c4eb6f84f92cfe69584363202e3c74be793d1483'


def load(weights) -> list[list[int]]:
    """The message bits in each check, from the first parity bit to the last."""
    return kept('caracara/checks.json', _verified, lambda: _read_overs(weights, RECORDINGS))


def code(weights) -> AccumulatorCode:
    return AccumulatorCode(text.MESSAGE, load(weights))


def _verified(checks) -> list[list[int]]:
    if sha256(repr(checks).encode()).hexdigest() != _DIGEST:
        raise ValueError("FreeDV's text channel could not be read from the recordings")
    return checks


def _read_overs(weights, folder: Path) -> list[list[int]]:
    receiver = Receiver(weights)
    blocks = []
    for path in sorted(folder.glob('*.flac')):
        try:
            blocks.append(_blocks(receiver, path.read_bytes()))
        except ValueError as exc:
            raise ValueError(f'{path.name}: {exc}') from exc
    return _solve(np.concatenate(blocks or [np.zeros((0, text.BLOCK), np.uint8)]))


def _blocks(receiver: Receiver, data: bytes) -> np.ndarray:
    """The coded bits of an over's four blocks."""
    rate, samples = flac(data)
    overs = receiver.text_bits(samples / 128.)
    period = text.BLOCKS * text.BLOCK
    if rate == 8000 and len(overs) == 1 and len(overs[0]) >= period:
        for start in range(text.BLOCK):
            at = start + np.arange(period).reshape(text.BLOCKS, text.BLOCK)
            coded = (np.bincount(np.arange(len(overs[0])) % period, overs[0], period)[at % period] < 0)[:, text._ORDER]
            places = [part and part[:2] for part in map(text._read, coded[:, :text.MESSAGE])]
            if None not in places and sorted(places) == [(i, i == text.BLOCKS - 1) for i in range(text.BLOCKS)]:
                return coded.astype(np.uint8)
    raise ValueError('the over cannot be read')


def _solve(blocks: np.ndarray) -> list[list[int]]:
    seen = [int.from_bytes(np.packbits(column).tobytes()) for column in blocks.T]
    sums = {}
    for size in (1, 2, 3):
        for bits in combinations(range(text._SPARE), size):
            total = 0
            for bit in bits:
                total ^= seen[bit]
            sums.setdefault(total, []).append(list(bits))
    checks = []
    for i in range(text.MESSAGE, text.BLOCK):
        fitting = sums.get(seen[i] ^ (seen[i - 1] if i > text.MESSAGE else 0), [])
        if len(fitting) != 1:
            raise ValueError(f'the recordings do not determine check {i - text.MESSAGE}')
        checks += fitting
    return checks
