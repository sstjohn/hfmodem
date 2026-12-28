# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Paired offline measurements for the tables in 22-BURST.md."""
import argparse
from unittest.mock import patch

import numpy as np

from hfmodem.besra.burst import waveform, wire
from hfmodem.besra.burst.formats import BODY, format_at, format_ids
from hfmodem.besra.burst.receiver import BurstReceiver
from .test_burst import fast_fading
from .test_burst_edges import spans
from .test_burst_frames import a_frame, read
from .test_burst_wide import transfer


def square(samples, fmt):
    return samples


def spectrum():
    print('Hz format total-before density-before total-after density-after')
    for width in (500, 1000, 2000, 2400):
        for fid in format_ids(width):
            fmt = format_at(fid, width)
            if fmt.tone or (width < 2000 and 25 <= fid <= 31):
                continue
            n = 1 if fmt.control or fmt.long_word else min(6, fmt.group)
            row = []
            for edges in (square, waveform.transitions):
                rng = np.random.default_rng(14)
                with patch.object(waveform, 'transitions', edges):
                    row.extend(spans([a_frame(fid, width, n, s, rng)[1] for s in range(300, 308)]))
            print(width, fid, *row, flush=True)


def threshold(fmt, seed, fade, edges):
    rng = np.random.default_rng(seed)
    session = int(rng.integers(1, 65536))
    with patch.object(waveform, 'transitions', edges):
        _, samples = a_frame(fmt.id, fmt.width, 3, session, rng)
    noise = rng.normal(size=len(samples) + 9600)
    samples = samples / np.std(samples)
    if fade:
        samples = fast_fading(samples, fade, rng)
    signal = np.pad(samples, (2400, 7200))
    lo, hi = -5., 35.
    for _ in range(10):
        mid = (lo + hi) / 2
        audio = signal + noise * np.sqrt(BODY / (2 * fmt.carriers) * 10 ** (-mid / 10))
        events = read(BurstReceiver(fmt.width, session, formats={fmt.id}), audio)
        good = sum(w.body is not None for what, _, words in events if what == 'words' for w in words)
        if good >= 2:
            hi = mid
        else:
            lo = mid
    return hi if hi < 35 else np.nan


def levels():
    print('spread Hz format before after change misses-before misses-after')
    for fade in (0., .6, .15):
        for width in (500, 1000, 2000, 2400):
            formats = [5, 13, *range(25, 32)] if width >= 2000 else [5, 13]
            for fid in formats:
                if fade == .15 and fid not in (13, 31):
                    continue
                fmt = format_at(fid, width)
                pairs = np.array([[threshold(fmt, seed, fade, edges)
                                   for edges in (square, waveform.transitions)] for seed in range(77, 83)])
                misses = np.isnan(pairs)
                both = pairs[~misses.any(axis=1)]
                means = both.mean(axis=0) if both.size else np.full(2, np.nan)
                print(fade, width, fid, *means.round(3), *np.diff(means).round(3),
                      *misses.sum(axis=0), flush=True)


def rates():
    print('spread-at-call spread-on-data Hz wide seconds bytes/s (format, emission Hz)')
    for fade, data in [(0., 0.), (.5, .5), (0., .5)]:
        for width in (2000, 2400):
            for wide in (False, True):
                with patch.object(wire.secrets, 'token_bytes', np.random.default_rng(5).bytes):
                    elapsed, sent = transfer(width, wide=(wide, wide), fade=fade, after_open=data,
                                             size=18000, verb='burst_connect')
                print(fade, data, width, wide, round(elapsed, 1), round(18000 / elapsed), sent, flush=True)


if __name__ == '__main__':
    measures = dict(spectrum=spectrum, levels=levels, rates=rates)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measure', choices=measures)
    measures[parser.parse_args().measure]()
