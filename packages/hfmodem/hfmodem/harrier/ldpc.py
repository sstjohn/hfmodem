# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Low-density parity-check codes: encoding and two soft decoders.

Soft values are log-likelihood ratios, positive for a one.

The columns of FT8's (174,91) code are parity.dat from the companion files of Franke,
Somerville and Taylor, "The FT4 and FT8 Communication Protocols", QEX, July/August
2020, which place them in the public domain. generator.dat there is the same code
solved for its parity bits, as `Code.generator` is here.

The checks of JS8's (174,87) code were measured from JS8 transmissions: they are the
only relations of seven bits or fewer that hold in every frame received. The last bit of a
frame is always zero, so a transmission cannot show which checks cover it. Here it is a
known zero and not part of the code.

The checks of OHFD's (432,144) code were measured from OHFD transmissions in the same way:
they are the only relations of five bits or fewer that hold in every frame received.
"""
from __future__ import annotations

from functools import cached_property

import numpy as np

#: The bits of FT8's code and of JS8's.
N = 174

#: For each bit of the codeword, the three checks that cover it, counted from 1.
_FT8 = """
    16,45,73 25,51,62 33,58,78 1,44,45 2,7,61 3,6,54 4,35,48 5,13,21 8,56,79 9,64,69 10,19,66
    11,36,60 12,37,58 14,32,43 15,63,80 17,28,77 18,74,83 22,53,81 23,30,34 24,31,40 26,41,76
    27,57,70 29,49,65 3,38,78 5,39,82 46,50,73 51,52,74 55,71,72 44,67,72 43,68,78 1,32,59
    2,6,71 4,16,54 7,65,67 8,30,42 9,22,31 10,18,76 11,23,82 12,28,61 13,52,79 14,50,51 15,81,83
    17,29,60 19,33,64 20,26,73 21,34,40 24,27,77 25,55,58 35,53,66 36,48,68 37,46,75 38,45,47
    39,57,69 41,56,62 20,49,53 46,52,63 45,70,75 27,35,80 1,15,30 2,68,80 3,36,51 4,28,51
    5,31,56 6,20,37 7,40,82 8,60,69 9,10,49 11,44,57 12,39,59 13,24,55 14,21,65 16,71,78
    17,30,76 18,25,80 19,61,83 22,38,77 23,41,50 7,26,58 29,32,81 33,40,73 18,34,48 13,42,64
    5,26,43 47,69,72 54,55,70 45,62,68 10,63,67 14,66,72 22,60,74 35,39,79 1,46,64 1,24,66
    2,5,70 3,31,65 4,49,58 1,4,5 6,60,67 7,32,75 8,48,82 9,35,41 10,39,62 11,14,61 12,71,74
    13,23,78 11,35,55 15,16,79 7,9,16 17,54,63 18,50,57 19,30,47 20,64,80 21,28,69 22,25,43
    13,22,37 2,47,51 23,54,74 26,34,72 27,36,37 21,36,63 29,40,44 19,26,57 3,46,82 14,15,58
    33,52,53 30,43,52 6,9,52 27,33,65 25,69,73 38,55,83 20,39,77 18,29,56 32,48,71 42,51,59
    28,44,79 34,60,62 31,45,61 46,68,77 6,24,76 8,10,78 40,41,70 17,50,53 42,66,68 4,22,72
    36,64,81 13,29,47 2,8,81 56,67,73 5,38,50 12,38,64 59,72,80 3,26,79 45,76,81 1,65,74 7,18,77
    11,56,59 14,39,54 16,37,66 10,28,55 15,60,70 17,25,82 20,30,31 12,67,68 23,75,80 27,32,62
    24,69,75 19,21,71 34,53,61 35,46,47 33,59,76 40,43,83 41,42,63 49,75,83 20,44,48 42,49,57
"""

#: JS8's checks, each the bits it covers in the order they are sent: 0 to 86 are parity, and
#: 87 to 172 the message without its last bit.
_JS8 = """
    14,57,87,111,120,163 10,51,65,87,118,147 11,55,83,87,138 0,29,59,88,117,146
    24,50,78,88,121,157 10,47,80,88,145,168 1,30,60,89,118,146 12,41,72,89,128,155
    8,53,83,89,140,168 2,31,61,90,119,147 15,49,81,90,128,157 22,45,63,90,143,172
    3,32,62,91,120,148 20,35,63,91,129,158 28,46,79,91,145,171 1,33,63,92,121,149
    8,49,58,92,127,163 25,54,70,92,141,166 4,32,64,93,122,147 24,39,84,93,123,158
    27,48,58,93,136 5,33,65,94,123,150 9,32,59,94,127,155 23,56,67,94,136,141 6,34,66,95,119,151
    17,44,59,95,131,160 26,55,64,95,132,159 17,48,73,96,114,166 7,35,67,96,124,152
    12,40,71,96,125,156 8,36,68,97,125,151 16,43,75,97,129,155 26,46,85,97,133,152
    9,37,69,98,126,153 13,38,73,98,129,157 28,52,66,98,141,172 27,30,85,99,116,170
    23,34,76,99,121,161 10,38,70,99,125,154 11,39,60,100,127,144 6,54,82,100,130,167
    2,53,69,100,139,169 7,36,64,101,128,169 14,42,74,101,130,158 11,37,76,101,133,162
    15,42,70,102,117,159 9,45,68,102,135,164 1,56,62,102,137,156 27,51,69,103,131,143
    18,46,77,103,134,146 5,31,86,103,144,168 0,31,76,104,135,163 4,52,80,104,139
    25,36,79,104,143,150 19,47,72,105,122,162 26,33,73,105,130,164 23,49,77,105,142,148
    2,47,62,106,123,166 21,43,74,106,132,154,171 20,40,78,106,136,164 13,40,86,107,116,148,169
    0,35,81,107,126 21,41,65,107,137,151 13,56,57,108,119,165 17,41,79,108,138,153
    4,43,77,108,140 22,48,80,109,134,165 21,53,84,109,135,160 6,29,71,109,142,150
    7,51,82,110,117,165 5,50,66,110,133,154 12,55,61,110,145,170 25,37,78,111,134,170
    19,44,75,111,139,156 16,30,81,112,120,160 20,52,83,112,137,167 22,34,74,112,144,152
    3,58,71,113,118,162,172 15,44,86,113,124,171 18,38,84,113,138,149 14,29,85,114,122,149
    3,50,75,114,126,167 16,54,61,115,124,153 28,42,60,115,131,161 24,57,68,115,142
    19,39,67,116,140,159 18,45,72,82,132,161
"""

#: The checks of OHFD in blocks of eight: for each row of blocks, block column and shift.
_OHFD = """
    0.0 9.6 26.6 44.6 51.6, 0.0 13.7 21.1 32.3 34.3, 0.0 15.4 38.2 49.1 52.1,
    0.0 31.2 33.7 35.6 36.7, 1.0 2.5 11.6 39.4 51.1, 1.0 5.2 8.4 25.5 33.4,
    1.0 6.1 16.2 22.2 34.5, 1.0 29.0 36.5 44.1 46.2, 2.0 6.4 19.7 43.5 47.7,
    2.0 7.5 24.7 34.2 40.2, 2.0 9.0 16.1 38.7 50.6, 3.0 4.3 12.2 25.1 48.7,
    3.0 10.2 16.7 28.1 49.5, 3.0 11.4 26.3 30.7 37.1, 3.0 14.7 23.2 24.6 41.4,
    4.0 6.7 27.4 30.1 38.0, 4.0 9.1 10.6 41.2 52.4, 4.0 24.6 31.3 32.4 53.6,
    5.0 7.0 19.6 28.5 42.7, 5.0 10.2 13.2 30.4 39.1, 5.0 11.4 12.5 32.2 40.1,
    6.0 8.4 37.3 45.7 48.7, 7.0 8.2 35.2 39.0 43.0, 7.0 18.0 33.4 45.0 46.0,
    8.0 11.6 17.4 21.4 29.0, 9.0 12.6 17.5 35.2 49.7, 10.0 15.5 23.5 27.0 31.7,
    12.0 13.4 23.0 36.2 47.5, 13.0 20.6 48.4 50.0 53.7, 14.0 15.0 28.0 45.3 51.7,
    14.0 18.5 19.3 20.0 21.3, 14.0 27.4 42.6 43.0 46.0, 15.0 16.1 17.6 18.7 41.6,
    17.0 22.5 42.5 44.3 50.5, 20.0 25.1 26.1 29.6 40.3, 22.0 37.1 47.4 52.3 53.4
"""

# Each check's bits, padded to seven with bit N, which is always a certain zero.
_WIDTH = 7


def _solved(h: np.ndarray) -> np.ndarray:
    """The matrix giving each parity bit, the last ones, as a sum of the message bits."""
    checks, n = h.shape
    a = np.hstack([h[:, n - checks:], h[:, :n - checks]])
    for col in range(checks):
        pivot = col + int(np.argmax(a[col:, col]))
        a[[col, pivot]] = a[[pivot, col]]
        others = a[:, col].astype(bool)
        others[col] = False
        a[others] ^= a[col]
    return a[:, checks:]


def _words(parity: np.ndarray) -> np.ndarray:
    """The codeword of each message bit alone."""
    return np.hstack([np.eye(parity.shape[1], dtype=np.uint8), parity.T])


class Linear:
    """The sums of `k` independent codewords, the rows of `words`."""
    words: np.ndarray

    def __init__(self, words: np.ndarray) -> None:
        self.words = words
        self.k, self.n = words.shape

    def encode(self, bits: np.ndarray) -> np.ndarray:
        return (np.asarray(bits, dtype=np.int64) @ self.words % 2).astype(np.uint8)

    @cached_property
    def _rows(self) -> np.ndarray:
        return np.packbits(np.pad(self.words, ((0, 0), (0, -self.n % 64))), axis=1)

    def _independent(self, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The first `k` independent bits in `order`, and the generator that is the identity on them."""
        rows = self._rows.copy()
        words = rows.view(np.uint64)
        chosen, row = np.empty(self.k, dtype=np.int64), 0
        for bit in order:
            held = (rows[:, bit >> 3] >> (7 - (bit & 7)) & 1).astype(bool)
            below = held[row:]
            pivot = row + int(below.argmax())
            if not held[pivot]:
                continue
            if pivot != row:
                words[[row, pivot]] = words[[pivot, row]]
                held[pivot] = held[row]
            held[row] = False
            words[held] ^= words[row]
            chosen[row] = bit
            row += 1
            if row == self.k:
                break
        return chosen, np.unpackbits(rows, axis=1)[:, :self.n]

    def ordered(self, llr: np.ndarray, deep: int = 0) -> tuple[np.ndarray, float]:
        """Ordered-statistics decoding: the nearest codeword found, and how far off it is.

        Tries every change of up to two of the most reliable independent bits, and
        of three where one is among the `deep` least reliable of them. The distance is
        the share of the total soft weight that the codeword contradicts.
        """
        llr = np.asarray(llr, dtype=np.float32)
        weight = np.abs(llr)
        chosen, rows = self._independent(np.argsort(-weight, kind="stable"))
        base = ((llr[chosen] > 0) @ rows.astype(np.int64) % 2).astype(np.uint8)
        agree = np.where(base, llr, -llr)
        signs = 1 - 2 * rows.astype(np.float32)

        # Changing rows i and j multiplies each term of the correlation by both rows' signs,
        # so one matrix product scores every pair, and its diagonal is no change at all.
        pairs = (signs * agree) @ signs.T
        best, flips = float(agree.sum()), ()
        singles = signs @ agree
        if singles.max() > best:
            best, flips = float(singles.max()), (int(singles.argmax()),)
        if pairs.max() > best:
            best, flips = float(pairs.max()), divmod(int(pairs.argmax()), self.k)
        for third in range(self.k - deep, self.k):
            triples = (signs * (agree * signs[third])) @ signs.T
            if triples.max() > best:
                best, flips = float(triples.max()), (third, *divmod(int(triples.argmax()), self.k))
        word = base
        for flip in flips:
            word = word ^ rows[flip]
        return word, float((1 - best / max(float(weight.sum()), 1e-9)) / 2)


class Code(Linear):
    """A code of `k` message bits and then their parity bits.

    `bit_checks` gives the three checks that cover each bit.
    """

    def __init__(self, k: int, bit_checks: np.ndarray) -> None:
        self.k, self.n, self.bit_checks = k, len(bit_checks), bit_checks
        self.checks = self.n - k
        self.check_bits = np.full((self.checks, _WIDTH), self.n)
        self._edge = np.empty((self.n, 3), dtype=np.int64)
        fill = np.zeros(self.checks, dtype=np.int64)
        for bit, checks in enumerate(self.bit_checks):
            for j, check in enumerate(checks):
                self.check_bits[check, fill[check]] = bit
                self._edge[bit, j] = check * _WIDTH + fill[check]
                fill[check] += 1

    @cached_property
    def generator(self) -> np.ndarray:
        """The matrix giving each parity bit as a sum of message bits."""
        h = np.zeros((self.checks, self.n), dtype=np.uint8)
        h[self.bit_checks, np.arange(self.n)[:, None]] = 1
        return _solved(h)

    def encode(self, bits: np.ndarray) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.uint8)
        return np.concatenate([bits, self.generator @ bits % 2]).astype(np.uint8)

    def valid(self, words: np.ndarray) -> np.ndarray:
        """Which rows of hard decisions are codewords."""
        padded = np.concatenate([words, np.zeros((len(words), 1), dtype=words.dtype)], axis=1)
        return ~np.bitwise_xor.reduce(padded[:, self.check_bits], axis=2).any(axis=1)

    def propagate(self, llr: np.ndarray, iterations: int = 25) -> tuple[np.ndarray, np.ndarray]:
        """Belief propagation over rows of soft words: hard decisions, and which converged."""
        llr = np.asarray(llr, dtype=np.float32)
        out = (llr > 0).astype(np.uint8)
        done = self.valid(out)
        live = np.flatnonzero(~done)
        channel = np.concatenate([llr, np.full((len(llr), 1), -40, dtype=np.float32)], axis=1)
        back = np.zeros((len(live), self.checks, _WIDTH), dtype=np.float32)
        total = channel[live]
        for _ in range(iterations):
            if not live.size:
                break
            t = np.tanh(np.clip(back - total[:, self.check_bits], -18, 18) / 2)
            left, right = np.ones_like(t), np.ones_like(t)
            np.multiply.accumulate(t[..., :-1], axis=2, out=left[..., 1:])
            np.multiply.accumulate(t[..., :0:-1], axis=2, out=right[..., -2::-1])
            back = -2 * np.arctanh(np.clip(left * right, -0.9999998, 0.9999998))
            total = channel[live]
            total[:, :self.n] += back.reshape(len(live), -1)[:, self._edge].sum(axis=2)
            hard = (total[:, :self.n] > 0).astype(np.uint8)
            good = self.valid(hard)
            out[live[good]] = hard[good]
            done[live[good]] = True
            live, back, total = live[~good], back[~good], total[~good]
        return out, done

    @cached_property
    def words(self) -> np.ndarray:
        return _words(self.generator)


class KnownZero:
    """A code with one more message bit, the last, which is always sent as zero."""

    def __init__(self, code: Code) -> None:
        self.code, self.k = code, code.k + 1

    def _without(self, words: np.ndarray) -> np.ndarray:
        return np.delete(words, self.code.k, axis=-1)

    def _with(self, words: np.ndarray) -> np.ndarray:
        return np.insert(words, self.code.k, 0, axis=-1)

    def encode(self, bits: np.ndarray) -> np.ndarray:
        if bits[-1]:
            raise ValueError("the last message bit must be zero")
        return self._with(self.code.encode(bits[:-1]))

    def valid(self, words: np.ndarray) -> np.ndarray:
        return self.code.valid(self._without(words)) & (words[:, self.code.k] == 0)

    def propagate(self, llr: np.ndarray, iterations: int = 25) -> tuple[np.ndarray, np.ndarray]:
        words, done = self.code.propagate(self._without(llr), iterations)
        return self._with(words), done

    def ordered(self, llr: np.ndarray, deep: int = 0) -> tuple[np.ndarray, float]:
        word, distance = self.code.ordered(self._without(llr), deep)
        return self._with(word), distance


def _by_bit(columns: str) -> np.ndarray:
    return np.array([[int(c) - 1 for c in t.split(",")] for t in columns.split()])


def _by_check(checks: str, parity: int) -> np.ndarray:
    """The checks of each bit, from the bits of each check with the parity sent first."""
    covers = [(int(bit), n) for n, bits in enumerate(checks.split()) for bit in bits.split(",")]
    order = sorted(covers, key=lambda c: (c[0] < parity, c))
    return np.array([n for _, n in order]).reshape(-1, 3)


def _by_block(checks: str, size: int) -> np.ndarray:
    """The checks, from the block column and the shift of each circulant."""
    rows = [[tuple(map(int, c.split("."))) for c in row.split()] for row in checks.split(",")]
    h = np.zeros((len(rows), size, 1 + max(max(row)[0] for row in rows), size), dtype=np.uint8)
    turn = np.arange(size)
    for n, row in enumerate(rows):
        for column, shift in row:
            h[n, turn, column, (turn + shift) % size] = 1
    return h.reshape(len(rows) * size, -1)


FT8 = Code(91, _by_bit(_FT8))
JS8 = KnownZero(Code(86, _by_check(_JS8, 87)))
OHFD = Linear(_words(_solved(_by_block(_OHFD, 8))))
