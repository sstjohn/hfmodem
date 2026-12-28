# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Reed-Solomon over GF(256), for the byte-wide codes that ARDOP, FX.25 and IL2P send.

The field is built on x^8+x^4+x^3+x^2+1 with α = 2. A code is named by its number of
check bytes ``r`` and by the power of its first root: its generator has the roots
α^first … α^(first+r-1). A short block is a full one whose unused positions are zero
and never sent, so a correction that lands there disowns the whole decode.

`correct` reads a block as a polynomial with ``block[i]`` the coefficient of x^i. One
that was sent highest power first is read back to front, as `correct_sent` does.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

FIELD_POLY = 0x11D
ORDER = 255                     # nonzero field elements, and the full code length

EXP = [0] * (2 * ORDER)        # doubled so a sum of two logs never needs reducing
LOG = [0] * 256
_x = 1
for _i in range(ORDER):
    EXP[_i] = EXP[_i + ORDER] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= FIELD_POLY
del _x, _i
_EXP_NP, _LOG_NP = np.array(EXP, np.uint8), np.array(LOG, np.intp)


def _mul(a: int, b: int) -> int:
    return EXP[LOG[a] + LOG[b]] if a and b else 0


def _div(a: int, b: int) -> int:
    return EXP[LOG[a] + ORDER - LOG[b]] if a else 0


@lru_cache(maxsize=None)
def generator(r: int, first: int = 1) -> tuple[int, ...]:
    """g(x) = (x - α^first)…(x - α^(first+r-1)), highest power first; monic."""
    g = [1]
    for j in range(first, first + r):
        root = EXP[j]
        g = [hi ^ _mul(lo, root) for hi, lo in zip(g + [0], [0] + g)]
    return tuple(g)


def parity(data: bytes, r: int, first: int = 1) -> bytes:
    """The check bytes that follow ``data`` where the highest power is sent first."""
    if r <= 0 or len(data) + r > ORDER:
        raise ValueError(f"invalid RS parameters: d={len(data)}, r={r}")
    taps = generator(r, first)[1:]
    register = [0] * r
    for byte in data:
        lead = byte ^ register[0]
        register = [held ^ _mul(lead, tap) for held, tap in zip(register[1:] + [0], taps)]
    return bytes(register)


@lru_cache(maxsize=None)
def _root_powers(r: int, n: int, first: int) -> np.ndarray:
    """The log of (α^j)^i for the r roots from ``first`` and the powers i = 0 … n - 1."""
    return np.outer(np.arange(first, first + r), np.arange(n)) % ORDER


def _syndromes(block: bytes, r: int, first: int) -> list[int]:
    symbols = np.frombuffer(bytes(block), np.uint8)
    at = np.flatnonzero(symbols)
    terms = _EXP_NP[_root_powers(r, len(symbols), first)[:, at] + _LOG_NP[symbols[at]]]
    return np.bitwise_xor.reduce(terms, axis=1).tolist()


def _locator(synd: list[int]) -> tuple[list[int], int]:
    """Berlekamp-Massey: the shortest connection polynomial Λ (constant term
    first, Λ0 = 1) that generates ``synd``, and its length L."""
    lam, last = [1], [1]
    length, gap, last_delta = 0, 1, 1
    for k, s in enumerate(synd):
        delta = s
        for i in range(1, min(length, len(lam) - 1) + 1):
            delta ^= _mul(lam[i], synd[k - i])
        if not delta:
            gap += 1
            continue
        scale = _div(delta, last_delta)
        grown = lam + [0] * max(0, len(last) + gap - len(lam))
        for i, c in enumerate(last):
            grown[i + gap] ^= _mul(scale, c)
        if 2 * length <= k:
            last, last_delta = lam, delta
            length, gap = k + 1 - length, 1
        else:
            gap += 1
        lam = grown
    return lam, length


def _poly_at(coeffs: list[int], x: int) -> int:
    """Evaluate a constant-term-first polynomial at x."""
    acc = 0
    for c in reversed(coeffs):
        acc = _mul(acc, x) ^ c
    return acc


def _error_positions(lam: list[int]) -> list[int]:
    """The positions p with Λ(α^-p) = 0, over the full code length."""
    powers = [i for i, c in enumerate(lam) if c]
    logs = _LOG_NP[[lam[i] for i in powers]]
    terms = _EXP_NP[(logs[:, None] - np.outer(powers, np.arange(ORDER))) % ORDER]
    return np.flatnonzero(np.bitwise_xor.reduce(terms, axis=0) == 0).tolist()


def correct(block: bytes, r: int, first: int = 1) -> tuple[bytes, bool, int]:
    """Correct up to ``r // 2`` byte errors: the whole block, whether it is a codeword
    now, and how many bytes were changed.

    An unusable locator gives the block back as it came. A correction that reaches into
    the shortening is applied where it can be, and refused.
    """
    n = len(block)
    synd = _syndromes(block, r, first)
    if not any(synd):
        return bytes(block), True, 0
    lam, length = _locator(synd)
    if length > r // 2:
        return bytes(block), False, 0
    positions = _error_positions(lam)
    if len(positions) != length:
        return bytes(block), False, 0

    # Forney: e = X^(1-first) Ω(X⁻¹) / Λ'(X⁻¹) with Ω = S·Λ mod x^r. In characteristic 2
    # the formal derivative keeps only the odd-power terms.
    omega = [0] * r
    for i, s in enumerate(synd):
        for j, c in enumerate(lam[:r - i]):
            omega[i + j] ^= _mul(s, c)
    dlam = [c if i % 2 else 0 for i, c in enumerate(lam)][1:]

    fixed = bytearray(block)
    phantom, changed = False, 0
    for p in positions:
        inv = EXP[ORDER - p]
        value = _mul(_div(_poly_at(omega, inv), _poly_at(dlam, inv)), EXP[p * (1 - first) % ORDER])
        if not value:
            continue
        if p < n:
            fixed[p] ^= value
            changed += 1
        else:
            phantom = True
    return bytes(fixed), not phantom, changed


def correct_sent(block: bytes, r: int, first: int = 1) -> tuple[bytes, int] | None:
    """The data of a block sent highest power first, and the bytes changed; None where
    it is past the code's reach."""
    fixed, ok, changed = correct(block[::-1], r, first)
    return (fixed[:r - 1:-1], changed) if ok else None
