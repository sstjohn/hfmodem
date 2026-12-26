# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Convolutional coding, soft Viterbi and puncturing."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os

import numpy as np

try:
    from . import _dsp
except ImportError:
    _dsp = None


@dataclass(frozen=True)
class ConvCode:
    """Rate-1/2 feed-forward convolutional code with explicit generators."""
    constraint_length: int
    generators: tuple[int, int]

    @property
    def n_states(self) -> int:
        return 1 << (self.constraint_length - 1)

    def _taps(self) -> tuple[np.ndarray, np.ndarray]:
        K = self.constraint_length
        out = []
        for g in self.generators:
            out.append(np.array([(g >> (K - 1 - i)) & 1 for i in range(K)],
                                dtype=np.uint8))
        return out[0], out[1]

    def encode(self, bits: np.ndarray, terminate: bool = True) -> np.ndarray:
        """Encode, MSB-first, optionally flushing the register with K-1 zeros."""
        K = self.constraint_length
        g0, g1 = self._taps()
        bits = np.asarray(bits, dtype=np.uint8)
        if terminate:
            bits = np.concatenate([bits, np.zeros(K - 1, dtype=np.uint8)])
        # shift register, newest bit first
        reg = np.zeros(K, dtype=np.uint8)
        out = np.empty(bits.size * 2, dtype=np.uint8)
        for i, b in enumerate(bits):
            reg[1:] = reg[:-1]
            reg[0] = b
            out[2 * i] = np.bitwise_xor.reduce(reg & g0)
            out[2 * i + 1] = np.bitwise_xor.reduce(reg & g1)
        return out


@lru_cache(maxsize=None)
def _trellis(code: ConvCode) -> tuple[np.ndarray, ...]:
    """Branch amplitudes and predecessors for `code` -- a pure function of the code.

    State convention (must match encode()): the state holds the K-1 PREVIOUS input
    bits, with bit 0 = most recent. Feeding input b therefore yields
        next = ((state << 1) | b) & mask
    and so, going backwards, the input that produced a given state is simply
    `state & 1` -- which is what makes viterbi_decode's traceback unambiguous.

    Cached because the timing search calls the decoder once per candidate symbol
    position and this was rebuilt every time -- 512 ufunc reduces per call at K=9,
    which cost more than the trellis sweep it was setting up for.
    """
    K = code.constraint_length
    g0, g1 = code._taps()
    states = np.arange(code.n_states)
    out = np.zeros((code.n_states, 2, 2), dtype=np.int8)
    for s in range(code.n_states):
        for b in (0, 1):
            reg = np.empty(K, dtype=np.uint8)
            reg[0] = b                                  # newest bit
            for i in range(1, K):
                reg[i] = (s >> (i - 1)) & 1             # older bits
            out[s, b, 0] = np.bitwise_xor.reduce(reg & g0)
            out[s, b, 1] = np.bitwise_xor.reduce(reg & g1)

    # +1 for coded bit 0, -1 for coded bit 1: the branch metric is a correlation,
    # which we MAXIMISE. Passing 0.0 for a punctured bit contributes nothing --
    # exactly the "exactly intermediate value" the spec asks for.
    amp = np.where(out == 0, 1.0, -1.0)

    # For every next-state, its two predecessors and the input bit that got there.
    b_of = (states & 1).astype(np.int64)
    pred0 = (states >> 1).astype(np.int64)
    pred1 = pred0 | (1 << (K - 2))
    return (amp[pred0, b_of, 0], amp[pred0, b_of, 1],
            amp[pred1, b_of, 0], amp[pred1, b_of, 1], pred0, pred1)


@lru_cache(maxsize=None)
def _branch_index(code: ConvCode) -> np.ndarray:
    """Which of the four signed sums each branch takes, branch-0 states then branch-1."""
    a0_0, a0_1, a1_0, a1_1 = _trellis(code)[:4]
    return np.concatenate([2 * (a0_0 < 0) + (a0_1 < 0), 2 * (a1_0 < 0) + (a1_1 < 0)])


@lru_cache(maxsize=None)
def _branch_pairs(code: ConvCode) -> np.ndarray:
    """`_branch_index` as the native decoder reads it: one row a predecessor."""
    return np.ascontiguousarray(_branch_index(code).reshape(-1, 2), dtype=np.uint8)


_SIGN0 = np.array([1.0, 1.0, -1.0, -1.0])
_SIGN1 = np.array([1.0, -1.0, 1.0, -1.0])


def _select_unless_greater(c0: np.ndarray, c1: np.ndarray, out: np.ndarray) -> None:
    np.copyto(out, np.where(c1 > c0, c1, c0))


def viterbi_decode(soft: np.ndarray, code: ConvCode, terminated: bool = True,
                   pinned: bool = False) -> np.ndarray:
    """Soft Viterbi: positive values mean zero; zero values are erasures.

    Terminated removes K-1 tail bits. Pinned fixes both boundary states
    at zero; otherwise both boundaries are free. Ties keep predecessor 0, and a
    free end takes the first state of the best metric.
    """
    K = code.constraint_length
    n_states = code.n_states
    half = n_states >> 1
    soft = np.asarray(soft, dtype=np.float64)
    if soft.size % 2:
        raise ValueError("expected an even number of coded soft values")
    n_steps = soft.size // 2
    bounded = np.abs(soft).sum() < 1e300
    if (bounded and 3 <= K <= 9 and hasattr(_dsp, 'viterbi')
            and os.environ.get('HFMODEM_NATIVE') != '0'):
        bits = np.empty(n_steps, np.uint8)
        _dsp.viterbi(np.ascontiguousarray(soft.reshape(-1)), _branch_pairs(code), pinned, bits)
        return bits[:n_steps - (K - 1)] if terminated else bits

    # Every branch metric is one of four signed sums per step, formed exactly as
    # amplitude * r0 + amplitude * r1, then laid out as cand[t, p, j, b]: the
    # branch into state 2j+b from its predecessor p*half + j. The step loop adds
    # the metrics in place and keeps every candidate, so the decisions come from
    # one comparison after it.
    r0, r1 = soft[0::2].reshape(-1, 1), soft[1::2].reshape(-1, 1)
    sums = _SIGN0 * r0 + _SIGN1 * r1
    # The gather lays its index axis outermost in memory; the step loop wants
    # each step's candidates contiguous.
    cand = np.ascontiguousarray(sums[:, _branch_index(code)]).reshape(n_steps, 2, half, 2)

    metric = np.zeros(n_states)
    if pinned:
        metric[1:] = -1e12
    # While every metric stays finite, the larger candidate is the one
    # `cand1 > cand0` picks, up to the sign of a zero, which no later sum or
    # comparison can see. NaN or overflow needs the comparison itself.
    select = np.maximum if bounded else _select_unless_greater
    by_pred, by_state = metric.reshape(2, half, 1), metric.reshape(half, 2)
    for c, c0, c1 in zip(cand, cand[:, 0], cand[:, 1]):
        np.add(by_pred, c, out=c)
        select(c0, c1, out=by_state)
    decisions = (cand[:, 1] > cand[:, 0]).tobytes()

    state = 0 if pinned else int(np.argmax(metric))
    shift = K - 2
    bits = bytearray(n_steps)
    for t in range(n_steps - 1, -1, -1):
        bits[t] = state & 1          # the input bit is the low bit of the state
        state = state >> 1 | decisions[t * n_states + state] << shift
    bits = np.frombuffer(bits, dtype=np.uint8)
    if terminated:
        bits = bits[: n_steps - (K - 1)]
    return bits


@dataclass(frozen=True)
class Puncture:
    """A puncture pattern over the rate-1/2 output stream.

    `mask` is a 2 x period array of 0/1; 1 = transmit, 0 = delete, row 0 for the
    G0 output and row 1 for G1, with the period counted in trellis steps. Rate 1/2
    is the all-ones mask, which makes the stage a no-op rather than a branch at
    every caller that does not puncture.
    """
    mask: tuple[tuple[int, ...], ...]

    @property
    def period(self) -> int:
        return len(self.mask[0])

    @property
    def rate(self) -> tuple[int, int]:
        kept = sum(sum(row) for row in self.mask)
        return (self.period, kept)

    def apply(self, coded: np.ndarray) -> np.ndarray:
        m = np.array(self.mask, dtype=bool)          # shape (2, period)
        pairs = coded.reshape(-1, 2).T               # shape (2, n)
        n = pairs.shape[1]
        keep = np.tile(m, (1, int(np.ceil(n / self.period))))[:, :n]
        return pairs.T[keep.T]                       # column-major, time-ordered

    def depuncture(self, soft: np.ndarray, n_pairs: int) -> np.ndarray:
        """Reinsert punctured positions as 0.0 (the neutral value)."""
        m = np.array(self.mask, dtype=bool)
        keep = np.tile(m, (1, int(np.ceil(n_pairs / self.period))))[:, :n_pairs]
        full = np.zeros((2, n_pairs), dtype=np.float64)
        full.T[keep.T] = soft
        return full.T.ravel()
