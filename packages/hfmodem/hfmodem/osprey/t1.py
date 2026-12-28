# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recover the MFSK accumulator code from complete, unseeded frames."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from hfmodem.core.recordings import flac, kept

from .coding import cyclic
from .frames import check
from .sequences import CLOSE, OPEN, gray, permutation
from .tables import groups

RECORDINGS = Path(__file__).resolve().parent / "assets/t1"
BUILT = Path(__file__).with_name("T1.json")
DIGEST = "961fed48c08b26512745755757b42d4f08dc1666f0bfe5ab9e491abfe7136d43"


def samples(data):
    rate, pcm = flac(data)
    if rate != 4000 or len(pcm) != 328*160:
        raise ValueError("expected a 4 kHz MFSK recording")
    return pcm.reshape(328, 160)


def frame(pcm):
    # The 32 tones occupy odd half-bins in descending frequency order.
    amplitude = abs(np.fft.rfft(pcm[:, 16:144], 256)[:, 127:63:-2])
    top = np.partition(amplitude, -2, axis=1)[:, -2:]
    if np.any(top[:, 1] <= 4*top[:, 0]):
        raise ValueError("ambiguous MFSK tone")
    tones = amplitude.argmax(axis=1)
    if not np.array_equal(tones[:4], OPEN) or not np.array_equal(tones[-4:], CLOSE):
        raise ValueError("invalid MFSK opening or closing tones")
    labels = gray(32)[(tones[4:-4] - 13*np.arange(320)) % 32]
    bits = np.empty(1600, np.uint8)
    bits[permutation(1600)] = np.unpackbits(labels.astype(np.uint8)[:, None], axis=1)[:, -5:].ravel()
    info, parity = bits[:800], bits[800:]
    if check(np.packbits(info).tobytes()):
        raise ValueError("MFSK frame check failed")
    return info, parity ^ np.r_[np.uint8(0), parity[:-1]]


def solve(frames):
    # Column 16*t + g represents address (6*t + side) % 800 in group g.
    # Both sides have the same coefficients. Keep their RHS in the low two bits.
    # At check 6*(t+49) + side, bit j selects column block t+49-j.
    coeffs = []
    for info, _ in frames:
        columns = info.reshape(16, 50)[:, ::-1].T
        coeffs.append(int.from_bytes(np.packbits(columns, bitorder="little"), "little"))
    checks = np.array([c for _, c in frames])
    rhs = (checks[:, ::2] + 2*checks[:, 1::2]).T.tolist()
    mask = (1 << 6400) - 1
    pivots = [0]*6400
    for t in range(400):
        shift = 16*t
        for coeff, pair in zip(coeffs, rhs[3*(t+49) % 400], strict=True):
            rotated = ((coeff << shift) & mask) | (coeff >> (6400-shift))
            row = (rotated << 2) | pair
            while row > 3:
                col = row.bit_length()-3
                if not pivots[col]:
                    pivots[col] = row
                    break
                row ^= pivots[col]
            else:
                if row:
                    raise ValueError("inconsistent MFSK parity checks")

    # The frame check leaves the all-ones vector in the kernel.
    rank = 6400 - pivots.count(0)
    if rank != 6399:
        raise ValueError(f"recordings do not determine T1 (rank {rank}, need 6399)")
    rows = [[] for _ in range(16)]
    for side in (0, 1):
        solution = 1 << side
        for bit, row in enumerate(pivots, 2):
            if (row & solution).bit_count() & 1:
                solution |= 1 << bit
        solution >>= 2
        if solution.bit_count() > 3200:
            solution ^= mask
        for i in range(6400):
            if solution >> i & 1:
                rows[i % 16].append((6*(i//16) + side) % 800)
    return [sorted(row) for row in rows]


def verified(data):
    rows = groups(data, 800)
    lines = "\n".join(" ".join(map(str, row)) for row in cyclic(1600, 800, rows))
    if sha256(lines.encode()).hexdigest() != DIGEST:
        raise ValueError("MFSK T1 digest mismatch")
    return rows


def recover(folder):
    files = sorted(folder.glob("*.flac"))
    if len(files) != 18:
        raise ValueError(f"expected 18 MFSK recordings, found {len(files)} in {folder}")
    frames = []
    for path in files:
        try:
            frames.append(frame(samples(path.read_bytes())))
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return verified(solve(frames))


def load():
    if BUILT.is_file():
        return verified(json.loads(BUILT.read_bytes()))

    return kept("osprey/T1.json", verified, lambda: recover(RECORDINGS))


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(recover(RECORDINGS)), encoding="ascii")
