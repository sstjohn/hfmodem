# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station numbers, circular convolutional code and 15-chirp identification."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from hfmodem.core.fec import ConvCode, viterbi_decode

from .. import station

FIRST = 262177560
LAST = FIRST + 38 ** 4
GRID = LAST + 38 ** 4
_ALPHABET = ' 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/'
_CODE = ConvCode(7, (0o133, 0o171))
_ORDER = np.arange(80) * 27 % 80
_I = np.arange(16)
MARK = 7 * _I // 2 + 1
DATA = np.delete(np.arange(56), MARK)
MARKERS = np.exp(-1j * np.pi * _I ** 2 / 16 + .5j * np.pi * np.arange(3)[:, None] * _I)


def numbers(call):
    try:
        return [station.pack_call(call)]
    except ValueError:
        if not 1 <= len(call) <= 8 or ' ' in call:
            raise ValueError('expected a callsign of up to eight characters') from None
    digits = [_ALPHABET.index(c) for c in call.upper().ljust(8)]
    return [base + sum(n * 38 ** (3 - j) for j, n in enumerate(part))
            for base, part in [(FIRST, digits[:4]), (LAST, digits[4:])]]


def kind(n):
    return 0 if n < LAST else 1 if n < GRID else 2


def unpack(n):
    if n < FIRST:
        return station.unpack_call(n)
    if n >= GRID:
        return station.unpack_grid(n - GRID) if n < GRID + 32400 else None
    n -= LAST if n >= LAST else FIRST
    part = ''
    for _ in range(4):
        n, i = divmod(n, 38)
        part = _ALPHABET[i] + part
    return part


def word(n):
    remainder = n << 12
    for i in reversed(range(28)):
        if remainder & (1 << (12 + i)):
            remainder ^= 0x180f << i
    return n << 12 | (remainder ^ 0x5a3)


def checked(bits):
    n = bits >> 12
    if bits == word(n) and unpack(n):
        return n
    return None


def encode(n):
    bits = np.unpackbits(np.frombuffer(word(n).to_bytes(5, 'big'), np.uint8))
    signs = np.empty(80)
    signs[_ORDER] = 1. - 2 * _CODE.encode(np.r_[bits[-6:], bits], terminate=False)[12:]
    row = np.empty(56, complex)
    row[MARK] = MARKERS[kind(n)]
    row[DATA] = (signs[::2] + 1j * signs[1::2]) / np.sqrt(2)
    return row


def decode(row):
    x = row[DATA]
    soft = np.column_stack((x.real, x.imag)).ravel()[_ORDER]
    bits = viterbi_decode(np.tile(soft, 3), _CODE, terminated=False)[40:80]
    return checked(int.from_bytes(np.packbits(bits).tobytes(), 'big'))


# Products by powers of x modulo x^4 + x + 1.
_MUL = np.empty((15, 16), int)
_MUL[0] = _I
for _i in range(1, 15):
    _a = _MUL[_i - 1] << 1
    _MUL[_i] = _a ^ (0x13 * (_a >> 4))
_LOG = np.argsort(_MUL[:, 1])  # indices for field elements 1..15
_POWERS = np.outer(np.arange(15), np.arange(10)) % 15
_CHIRPS = np.exp(-1j * np.pi * (np.arange(32) - 2 * _I[:, None]) ** 2 / 32)


def shifts(n):
    digits = (word(n) >> (4 * np.arange(10))) & 15
    return np.bitwise_xor.reduce(_MUL[_POWERS, digits], axis=1)


def burst(n):
    return _CHIRPS[shifts(n)].ravel()


def _interpolate(indices, values):
    # Ten evaluations determine the coefficients by elimination in GF(16).
    matrix = np.column_stack((_MUL[_POWERS[indices], 1], values[indices]))
    for j in range(10):
        k = j + np.flatnonzero(matrix[j:, j])[0]
        matrix[[k, j]] = matrix[[j, k]]
        pivot = _MUL[-_LOG[matrix[j, j] - 1], matrix[j]]
        rows = np.flatnonzero(matrix[:, j])
        matrix[rows] ^= _MUL[_LOG[matrix[rows, j] - 1, None], pivot]
        matrix[j] = pivot
    return int(matrix[:, -1] @ (1 << (4 * np.arange(10))))


def _correlate(samples):
    rows = samples.reshape(-1, 32)
    power = abs(rows @ _CHIRPS.conj().T) ** 2
    best = power.argmax(1)
    score = power.max(1).sum() / (32 * np.vdot(rows, rows).real + 1e-30)
    return score, best, power


def starts_burst(samples):
    return _correlate(samples[:96])[0] > .27


def read_burst(samples):
    score, best, power = _correlate(samples)
    if score < .26:
        return None
    ranked = np.sort(power, axis=1)
    order = np.argsort(ranked[:, -2] - ranked[:, -1])
    # Start with the most reliable ten. With twelve choices this also
    # corrects any two hard errors, even if both peaks look convincing.
    for drop in combinations(range(11, -1, -1), 2):
        n = checked(_interpolate(np.delete(order[:12], drop), best))
        if n is not None and np.count_nonzero(shifts(n) == best) >= 10:
            return n
    return None


class Station:
    """Combine repeated frames by marker kind, keeping long calls in two parts."""
    def __init__(self):
        self.call = self.grid = None
        self._halves = {}
        self._soft = np.zeros((3, 56), complex)
        self._known = {}

    def accept(self, n):
        if n is None:
            return
        self._known[kind(n)] = encode(n)
        if n < FIRST:
            self.call = unpack(n)
        elif n >= GRID:
            self.grid = unpack(n)
        else:
            self._halves[kind(n)] = unpack(n)
            if len(self._halves) == 2:
                self.call = (self._halves[0] + self._halves[1]).rstrip()

    def matches(self, frame):
        x = frame.values.T.ravel()
        power = np.vdot(x, x).real + 1e-30
        return any(abs(np.vdot(row, x)) ** 2 > .2 * 56 * power for row in self._known.values())

    def identify(self, frame, expected):
        if self.matches(frame):
            return True
        x = frame.values.T.ravel()
        marks = x[MARK]
        fits = MARKERS.conj() @ marks
        strength = abs(fits) ** 2 / (16 * np.vdot(marks, marks).real + 1e-30)
        for k in np.argsort(-strength):
            if strength[k] < (.08 if expected else .38):
                break
            # Estimate residual phase on the marker alone. Weak copies then
            # contribute less to the sum even when their pilot fit is poor.
            row = x * fits[k].conj()
            self._soft[k] += row
            for candidate in (row, self._soft[k]):
                n = decode(candidate)
                if n is None or kind(n) != k:
                    continue
                match = np.vdot(encode(n), candidate).real
                energy = np.vdot(candidate, candidate).real
                threshold = .34 if strength[k] > .32 else .49
                if match > 0 and match ** 2 > threshold * 56 * energy:
                    self.accept(n)
                    return True
        return strength.max() > (.38 if expected else .59)
