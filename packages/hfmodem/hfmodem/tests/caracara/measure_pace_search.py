# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline PACE selectivity, CPU and occupied bandwidth. Optional 8 kHz .npy recording."""
from concurrent.futures import ProcessPoolExecutor
import sys
from time import process_time

import numpy as np
from scipy.signal import hilbert, welch

from hfmodem.caracara.pace.live import Listener
from hfmodem.caracara.pace.waveform import RATE, cells, modulate

from .measure_mondrian import signals


def pace(seconds):
    rng = np.random.default_rng(913)
    values = np.exp(2j * np.pi * rng.random((round(seconds / .12) * 4, 14)))
    return modulate(cells(values, 'W9SSJ'))


def check(samples, factory=Listener):
    rx = factory()
    locked = False
    found = []
    start = process_time()
    for at in range(0, len(samples), 480):
        found.extend(rx.feed(samples[at:at + 480]))
        locked |= rx.sounding
    found.extend(rx.finish())
    seconds = process_time() - start
    calls = sum(bool(getattr(over, 'call', None) or getattr(over, 'text', None)) for over in found)
    return int(locked or bool(found)), len(found), calls, seconds, len(samples) / RATE


def report(name, results):
    locks, overs, calls, seconds, duration = np.sum(results, axis=0)
    return name, int(locks), int(overs), int(calls), round(seconds * 1000 / duration, 2)


def cross(index):
    waves, listeners = signals()
    waves.append(pace(12))
    listeners.append(Listener)
    names = ['RADE', 'NORA', 'Mondrian', 'PACE']
    rows = []
    for i, wave in enumerate(waves):
        if index != 3 and i != 3:
            continue
        runs = [check(wave[at:], listeners[index]) for at in np.linspace(0, RATE * 6, 40, dtype=int)]
        rows.append(report(names[index] + ' on ' + names[i], runs))
    return rows


def background(path):
    results = []
    if path:
        results.append(report('PACE on recording', [check(np.load(path))]))
    rng = np.random.default_rng(171)
    rx = Listener()
    parts = []
    start = process_time()
    for _ in range(3600):
        parts.extend(rx.feed(rng.normal(size=RATE)))
    parts.extend(rx.finish())
    results.append(report('PACE on 3600 s noise', [(len(parts), len(parts), sum(bool(p.call) for p in parts),
                                                  process_time() - start, 3600)]))
    return results


def measure(path=None):
    start = process_time()
    x = pace(60)
    print('TX ms/s', round((process_time() - start) * 1000 * RATE / len(x), 2))
    envelope = abs(hilbert(x)) ** 2
    print('99.9% and max dB', np.round(10 * np.log10(np.quantile(envelope, [.999, 1]) / envelope.mean()), 3))
    hz, power = welch(x, RATE, nperseg=RATE)
    edges = hz[np.searchsorted(power.cumsum(), np.array([.005, .995]) * power.sum())]
    print('99% edges Hz', edges, 'outside 1200-1800', power[abs(hz - 1500) > 300].sum() / power.sum())
    with ProcessPoolExecutor(4) as pool:
        noise = pool.submit(background, path)
        print('listener on signal, joins locked, overs, calls, CPU ms/s')
        for group in pool.map(cross, [3, 0, 1, 2]):
            for row in group:
                print(*row, flush=True)
        for row in noise.result():
            print(*row)


if __name__ == '__main__':
    measure(*sys.argv[1:])
