# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline PACE acquisition and channel measurements. Use single-threaded workers."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time

import numpy as np

from hfmodem.caracara.pace.live import Listener
from hfmodem.caracara.pace.waveform import FRAME, RATE

from .pace_channels import over


def trial(args):
    db, delay, spread, seed = args
    draw = np.random.default_rng(270 + seed)
    tune = draw.uniform(-105, 105)
    ppm = draw.uniform(-60, 60)
    lead = int(draw.integers(4000, 12000))
    x, ideal = over(88 + seed, db, delay, spread, tune=tune, lead=lead, ppm=ppm, count=200)
    rx = Listener()
    found = []
    read = np.nan
    start = process_time()
    for at in range(0, len(x), FRAME):
        found.extend(rx.feed(x[at:at + FRAME]))
        if rx.call == 'W9SSJ' and np.isnan(read):
            read = (at + FRAME - lead) / RATE
    found.extend(rx.finish())
    cpu = (process_time() - start) * 1000 * RATE / len(x)
    errors = []
    lock = np.nan
    ended = False
    for part in found:
        rows = []
        for frame in part.frames:
            pos = (frame.sample / (1 + ppm * 1e-6) - lead) / FRAME - 4
            i = round(pos)
            if 0 <= i < len(ideal):
                rows.append((abs(pos - i), abs(frame.offset - tune)))
                errors.append(np.mean(abs(frame.values - ideal[i]) ** 2))
        if rows and np.all(np.median(rows, axis=0) < [.08, 4]):
            if np.isnan(lock):
                lock = part.locked - lead / RATE
            ended |= part.ended and abs(part.end * RATE - lead - (6 + len(ideal)) * FRAME) < FRAME / 2
    correct = any(part.call == 'W9SSJ' for part in found)
    wrong = sum(part.call not in (None, 'W9SSJ') for part in found)
    return lock, correct, read, sum(errors), len(errors), ended, wrong, cpu, len(found)


def median(x):
    return round(np.nanmedian(x), 2) if np.isfinite(x).any() else '-'


def measure(trials=16):
    print('ms Hz dB found lock_s IDs read_s RMSE frames ends wrong CPU_ms/s overs')
    with ProcessPoolExecutor(4) as pool:
        for delay, spread in [(0, 0), (.5, .1), (1, .5), (2, 1), (2, 3)]:
            for db in ([0, -5, -8, -10] if not delay else [0, -3, -5, -8]):
                jobs = [(db, delay, spread, i) for i in range(trials)]
                lock, calls, read, error, frames, ends, wrong, cost, parts = np.array(list(pool.map(trial, jobs))).T
                rms = np.sqrt(error.sum() / frames.sum()) if frames.any() else np.nan
                print(delay, spread, db, np.isfinite(lock).sum(), median(lock), int(calls.sum()),
                      median(read), round(rms, 3), int(frames.sum()), int(ends.sum()), int(wrong.sum()),
                      round(cost.mean(), 2), int(parts.sum()), flush=True)


if __name__ == '__main__':
    measure()
