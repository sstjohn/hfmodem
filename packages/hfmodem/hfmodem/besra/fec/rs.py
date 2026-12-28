# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The Reed-Solomon code on every ARDOP carrier block.

ARDOP fixes the code and its byte order; everything else here is ours. The field
is GF(256) built on x^8+x^4+x^3+x^2+1 (0x11D) with α = 2, and the code is the
length-255 one whose generator has the roots α^1 … α^r. A block is ``d`` data
bytes then ``r`` parity bytes, ``n = d + r`` of them, correcting up to ``r // 2``
byte errors.

Read the block as a polynomial whose coefficient of x^i is ``block[i]``: it is a
codeword exactly when it vanishes at all r roots. That one statement fixes the
wire layout, so it is the whole encoder: with ``D(x)`` the data and ``g(x)`` the
generator, ``x^255 ≡ 1 (mod g)`` makes

    P(x) = D(x) · x^(255 - d)  mod g(x)

the parity whose coefficients, constant term first, follow the data. The
positions ``n … 254`` that a short block leaves unused are the shortening: always
zero, never sent.

`core.reedsolomon` decodes it. A locator longer than ``r // 2``, or one with
fewer roots than its degree, means the block is past the code's reach.
So does a correction that lands in the shortening: that position is known to be
zero, so a decoder that wants to change it has found the wrong codeword.
"""

from __future__ import annotations

from ...core.reedsolomon import EXP, LOG, ORDER, correct, generator


def rs_parity(data: bytes, r: int) -> bytes:
    """The ``r`` parity bytes ARDOP sends after ``data``."""
    d = len(data)
    if r <= 0 or r % 2 or d + r > ORDER:
        raise ValueError(f"invalid RS parameters: d={d}, r={r}")
    taps = [(j, LOG[c]) for j, c in enumerate(generator(r)) if j and c]
    # D(x)·x^(255-d) highest power first is the data reversed, then zeros; divide
    # by g in place and the last r slots are the remainder.
    work = list(reversed(data)) + [0] * (ORDER - d)
    for i in range(ORDER - r):
        if work[i]:
            lead = LOG[work[i]]
            for j, tap in taps:
                work[i + j] ^= EXP[tap + lead]
    return bytes(reversed(work[ORDER - r:]))


def rs_correct(block: bytes, r: int) -> tuple[bytes, bool]:
    """Correct up to ``r // 2`` byte errors in ``data ‖ parity``.

    Returns ``(data, ok)``. ``ok`` is True when the block is, or was corrected
    to, a codeword. When the locator is unusable the received data comes back
    unchanged; when the only correction on offer reaches into the shortening the
    data comes back with that correction applied and ``ok`` False, since the
    decode was found and then disowned rather than never found.
    """
    n = len(block)
    if r <= 0 or r % 2 or not r <= n <= ORDER:
        raise ValueError(f"invalid RS parameters: len={n}, r={r}")
    d = n - r
    fixed, ok, _ = correct(block, r)
    return fixed[:d], ok
