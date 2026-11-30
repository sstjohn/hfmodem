# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Independent scalar reference for the ``xara-keygen-v1`` bank flavor, written
from its prose description alone. Plain Python integers, no shared code with
the production expander, so agreement between the two is evidence of both."""

M64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
RECORD_SLOTS = 17
PHASE_SHAPES = {"psk": (13, 471), "ofdm": (128, 469)}


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & M64
    return h


def part_seed(part: str, name: str) -> int:
    return fnv1a64(f"xara-keying/1/{part}/{name}".encode("ascii"))


class SplitMix64:
    def __init__(self, seed: int):
        self.seed = seed & M64
        self.i = 0

    def next(self) -> int:
        self.i += 1
        z = (self.seed + self.i * GAMMA) & M64
        z ^= z >> 30
        z = (z * 0xBF58476D1CE4E5B9) & M64
        z ^= z >> 27
        z = (z * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)

    def draw(self, m: int) -> int:
        return (self.next() * m) >> 64


def permutation(n, stream) -> list[int]:
    seen, order = set(), []
    while len(order) < n:
        v = stream.draw(n)
        if v not in seen:
            seen.add(v)
            order.append(v)
    return order


def _distinct_rows(layout, stream, pick) -> list[list[int]]:
    rows = []
    for c in range(layout.carriers):
        row = []
        while len(row) < layout.markers:
            v = pick(c)
            if v not in row:
                row.append(v)
        rows.append(row)
    return rows


def placement(layout, stream) -> dict:
    kind = layout.kind
    if kind == "fsk":
        step, first, span = layout.step, layout.first, layout.span
        m = span // step + 1 if step > 1 else span
        bases = []
        for i in range(layout.symbols - 1):
            bump = 1 if step > 1 and i % 2 == 0 else 0
            bases.append(first + bump + step * stream.draw(m))
        return {
            "hop_bases": bases,
            "reference_classes": [stream.draw(8) for _ in range(24)],
        }
    if kind in ("psk", "ofdm"):
        return {"marker_rows": _distinct_rows(
            layout, stream, lambda c: 5 + stream.draw(layout.symbols - 8))}
    if kind == "qam":
        blocks = (layout.symbols - 3) // 8
        return {"marker_rows": _distinct_rows(
            layout, stream,
            lambda c: 3 + (layout.first + c) % 2 + 8 * stream.draw(blocks))}
    raise ValueError(f"unknown record kind {kind!r}")


def tables(name, bw, layouts) -> list:
    stream = SplitMix64(part_seed(f"tables-{bw}", name))
    out = []
    for layout in list(layouts)[:RECORD_SLOTS]:
        chan = permutation(layout.n, stream)
        turbo = permutation(layout.k, stream)
        out.append((chan, turbo, placement(layout, stream)))
    return out


def phase(name, part) -> list[list[int]]:
    rows, cols = PHASE_SHAPES[part]
    stream = SplitMix64(part_seed(part, name))
    return [[stream.draw(129) for _ in range(cols)] for _ in range(rows)]


def seed_offset(name) -> int:
    return 1024 + SplitMix64(part_seed("seed-offset", name)).draw(31000)
