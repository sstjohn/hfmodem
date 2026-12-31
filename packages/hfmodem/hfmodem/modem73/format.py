# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Fixed frame geometry and packet size selection."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Mode:
    key: str
    size: int
    n: int
    rows: int
    width: int  # ROBUST carriers, MFSK label bits or OFDM label bits
    copies: int = 1
    skip: int = 0

    @property
    def samples(self):
        if self.key.startswith("R"):
            return 960 * (self.rows + 5) + 256
        if self.key.startswith("M"):
            return 1536 * 138
        return 6560 * (4 + self.rows) - (4640 if self.key == "O144" else 0)


def _catalogue():
    rows = (173, 345, 685, 685, 1369, 89, 177, 349, 345, 689, 257, 129, 22)
    orders = (13, 14, 14, 13, 14, 12, 13, 13, 12, 13, 14, 13, 10)
    for i, (length, order) in enumerate(zip(rows, orders)):
        size = 32 if i == 12 else 172 if i in (5, 6, 7, 8, 9, 11) else 512
        n = 1 << order
        yield Mode(f"R{i}", size, n, length, 8 if i in (3, 4, 8, 9) else 32,
                   2 if i in (2, 7) else 1, n // 4 if i in (10, 11) else 0)
    for i, size in enumerate((21, 29, 37, 57)):
        yield Mode(f"M{i}", size, 0, 128, min(5, i + 3))
    yield Mode("O144", 32, 512, 1, 2)
    for mod, (short, rows, scale) in enumerate(((2048, 8, 2), (2048, 4, 4),
                                                 (8192, 11, 2), (4096, 4, 4))):
        for flag, factor in ((0, 1), (1, scale), (129, 2 * scale)):
            n = short * factor
            for rate, capacity in enumerate((128, 171, 192, 213, 64, 128, 64)):
                copies = 2 if rate >= 5 else 1
                key = f"O{16 * mod + 2 * rate + flag}"
                yield Mode(key, capacity * (n // 2048), n, rows * factor * copies, mod + 1, copies)


MODES = {m.key: m for m in _catalogue()}


def choices(key, auto=True, long=False):
    mode = MODES[key]
    if not auto or key == "R12" or key.startswith("M"):
        return (mode,)
    if key.startswith("R"):
        base = (0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 10, 10)[int(key[1:])]
        short = 11 if base == 10 else base + 5
        keys = ([] if mode.width == 8 else ["R12"]) + [f"R{short}", f"R{base}"]
    else:
        base = int(key[1:]) & 126
        keys = (["O144"] if base == 16 else []) + [f"O{base}", f"O{base+1}"]
        if long and mode.copies == 1:
            keys.append(f"O{base+129}")
    return tuple(MODES[k] for k in keys)
