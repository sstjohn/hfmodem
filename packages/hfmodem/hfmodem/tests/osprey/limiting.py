# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Compare OFDM decode thresholds with an unlimited sum of carriers."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from hfmodem.osprey.modem import filtered
from hfmodem.osprey.sequences import bookend, points
from .lab import WAVES


def linear(wave, raw, seed):
    m = wave.mode
    cells = np.concatenate((bookend(m), wave.labels(raw, seed), bookend(m, True)))
    rows = np.empty((m.blocks+2, m.rows, m.carriers), complex)
    rows[:, 0] = wave.pilots
    rows[:, 1:] = points(m.w)[cells].reshape(rows[:, 1:].shape)
    bins = np.arange(m.carriers)+24-m.carriers//2
    time = np.arange(128-m.period, 128)/128
    angle = np.pi/4 if m.carriers >= 36 else 0
    samples = (rows @ np.exp(2j*np.pi*np.outer(bins, time)+1j*angle)).real
    low, high = ((84, 2856) if m.carriers == 44 else (285, 2650)
                 if m.carriers > 9 else (1080, 1920))
    return np.concatenate([filtered(part.ravel(), low, high)
                           for part in (samples[0], samples[1:-1], samples[-1])])


def threshold(wave, raw, seed, samples, noise):
    signal = samples/np.sqrt(np.mean(samples**2, dtype=float))
    lo, hi = -16., 32.
    while hi-lo > .1:
        db = (hi+lo)/2
        hit = wave.receive(signal+noise*10**(-db/20), seed)
        if hit and hit.payload == raw and hit.seed == seed:
            hi = db
        else:
            lo = db
    if hi == 32 or lo == -16:
        raise ValueError("decode threshold outside sweep")
    return hi


def compare(case, trials=24):
    name, pattern = case
    wave = WAVES[name]
    rng = np.random.default_rng(2718)
    results = []
    for i in range(trials):
        seed = 12345+i
        raw = rng.bytes(wave.payload) if pattern == "random" else bytes.fromhex(pattern)*wave.payload
        noise = rng.normal(0, np.sqrt(4/3), wave.mode.samples)
        original = linear(wave, raw, seed)
        sent = wave.modulate(raw, seed)
        crest = 20*np.log10(np.max(abs(sent))/np.sqrt(np.mean(sent**2)))
        results.append((threshold(wave, raw, seed, original, noise),
                        threshold(wave, raw, seed, sent, noise), crest))
    old, new, crest = np.array(results).T
    delta = new-old
    error = delta.std(ddof=1)/np.sqrt(trials)
    return old.mean(), new.mean(), delta.mean(), error, crest.min(), crest.max()


if __name__ == "__main__":
    failures = []
    print("mode payload linear_dB limited_dB change_dB paired_SE crest_min crest_max")
    names = [name for name, wave in WAVES.items() if wave.mode.blocks]
    cases = list(product(names, ("random", "00", "FF", "AA", "55")))
    with ProcessPoolExecutor(2) as pool:
        for case, result in zip(cases, pool.map(compare, cases), strict=True):
            print(*case, *(f"{v:.3f}" for v in result), flush=True)
            _, _, loss, _, low, high = result
            if loss > .5 or low < 5.3 or (case[1] == "random" and high > 8.8):
                failures.append(case)
    if failures:
        raise SystemExit(f"Outside limits: {failures}")
