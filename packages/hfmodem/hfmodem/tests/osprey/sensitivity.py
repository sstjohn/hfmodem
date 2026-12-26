# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Small repeatable channel sweep. Run as a module."""
import numpy as np

from .lab import WAVES, channel


def sweep(name, start):
    wave = WAVES[name]
    rng = np.random.default_rng(285)
    cases = []
    for i in range(3):
        data = rng.bytes(wave.payload)
        samples = wave.modulate(data, 12345)
        cases.append((data, samples, 1 if i % 2 else -1))
    for db in range(start, 31, 2):
        results = []
        for i, (data, samples, sign) in enumerate(cases):
            x = channel(samples, db, np.random.default_rng(130+i), 50*sign, -150*sign)
            y = wave.receive(x, 12345)
            results.append(bool(y and y.payload == data))
        if all(results):
            return db


if __name__ == "__main__":
    for name, wave in WAVES.items():
        low = {2: -16, 4: -2, 5: -18, 6: 12}[wave.mode.w]
        print(name, low, sweep(name, low), flush=True)
