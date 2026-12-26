# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Median of three two-dB searches, one control and one data word per burst."""
from hfmodem.goshawk.station_runtime import modulate
from .test_receive import MODES, channel, trial, matches


def threshold(tx, seed):
    wave = modulate(tx)
    lo, hi = -12, 15
    while hi-lo > 1:
        mid = (lo+hi)//2
        samples = channel(wave, 2*mid, seed, 100 if seed % 2 else -100, 80 if seed % 3 else -80)
        if matches(tx, samples):
            hi = mid
        else:
            lo = mid
    return 2*hi


if __name__ == '__main__':
    for rec, m in sorted(MODES.items()):
        results = sorted(threshold(trial(m), i) for i in (1, 2, 3))
        print(rec, m.band, m.index, *results, flush=True)
