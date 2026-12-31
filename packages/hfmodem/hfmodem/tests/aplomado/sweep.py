# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Frame successes in white noise and the three mid-latitude Watterson channels."""
from time import process_time, perf_counter

import numpy as np
from scipy.signal import hilbert, resample_poly

from hfmodem.aplomado import wave
from hfmodem.aplomado.receiver import Receiver
from hfmodem.sabir.sim.watterson import Watterson

RATE = 9600
TRIALS = 8
LEVEL = dict(G0=-10, N0=-7, N1=-5, N1H=-1, N2=1, N3=5, N2H=4, N4=7, N5=12,
             G1=-2, G1H=1, G2=4, G3=10, G4=14, G5=17, G6=21, G7=24)


def samples(gear, levels, seed):
    rng = np.random.default_rng(9310 + seed)
    payload = rng.bytes(32)
    x = wave.burst('N0CALL', gear, 0, seed, payload, hz=rng.uniform(1300, 1700))
    analytic = hilbert(resample_poly(x, 1, 5))
    start = int(rng.integers(1, RATE//2))
    # Reuse each fading trace and noise realization at all levels. The
    # Watterson paths have unit total power on average, before fading.
    noise = rng.normal(size=start + len(analytic))
    noise *= analytic.real.std() * np.sqrt(RATE/(2*2800))
    for i, profile in enumerate((None, 'good', 'moderate', 'poor')):
        y = analytic if not profile else Watterson(profile, RATE, rng)(analytic)
        signal = np.pad(y.real, (start, 0))
        for j, db in enumerate(levels):
            yield i, j, signal + noise * 10**(-db/20), payload


def curve(gear, levels, trials):
    counts = np.zeros((4, len(levels)), int)
    for seed in range(trials):
        for i, j, x, payload in samples(gear, levels, seed):
            heard = Receiver(RATE).feed(x)
            counts[i, j] += any(h.payload == payload for h in heard)
    return counts


def processor():
    rng = np.random.default_rng(348)
    for gear in (None, 'G2', 'N1', 'G7', 'N5'):
        if gear:
            payload = rng.bytes(240)
            x = wave.burst('N0CALL', gear, 0, 7, payload)
            x = x + rng.normal(size=len(x)) * x.std() * .08
        else:
            x = rng.normal(size=480000)
        rx = Receiver()
        repeats = max(2, round(960000/len(x)))
        started = process_time()
        for _ in range(repeats):
            heard = []
            for at in range(0, len(x), 2400):
                heard.extend(rx.feed(x[at:at+2400]))
            assert [h.payload for h in heard] == ([payload] if gear else [])
        print(gear or 'idle', round((process_time()-started)*48000/(repeats*len(x)), 4))


if __name__ == '__main__':
    started = perf_counter()
    processor()
    print(f'Gear, dB in 2800 Hz, successes of {TRIALS} in white, good, moderate and poor')
    for gear, centre in LEVEL.items():
        levels = [centre-5, centre-2, centre+1, centre+6]
        results = curve(gear, levels, TRIALS)
        print(gear, levels, *results.tolist(), flush=True)
    print(round(perf_counter()-started, 2), 'seconds')
