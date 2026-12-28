# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Measure Ion's noise and two-path-fading thresholds."""
import json
import time

import numpy as np
from scipy.signal import butter, hilbert, sosfilt

from hfmodem.kahu import draft
from hfmodem.kahu.receiver import Receiver
from hfmodem.kahu.transmit import Burst, wave

_BANDPASS = butter(6, (300, 2700), btype='bandpass', fs=draft.RATE, output='sos')


def frame(size, seed):
    data = bytearray(np.random.default_rng(seed).bytes(size))
    data[-4:] = draft.crc32(data[:-4]).to_bytes(4, 'little')
    return bytes(data)


def frequency_shift(samples, hz):
    when = np.arange(len(samples))
    return (hilbert(samples) * np.exp(2j * np.pi * hz * when / draft.RATE)).real


def two_path(samples):
    delayed = np.pad(hilbert(samples), (48, 0))[:len(samples)]
    delayed *= np.exp(2j * np.pi * np.arange(len(samples)) / draft.RATE)
    faded = samples + .5 * delayed.real
    return faded * np.sqrt(np.mean(samples ** 2) / np.mean(faded ** 2))


def trial(level, snr_db, seed, fading=False):
    rng = np.random.default_rng(seed)
    payload = frame(draft.LEVELS[level].frame_bytes, seed)
    user = level if level < 5 else level - 3
    signal = wave(Burst(level, user, None, (payload,))).astype(float)
    if fading:
        signal = two_path(signal)
    signal = frequency_shift(signal, rng.uniform(-50, 50))

    first = int(rng.integers(draft.RATE, 3 * draft.RATE + 1))
    total = first + len(signal) + draft.RATE
    noise = sosfilt(_BANDPASS, rng.normal(size=total))
    noise *= np.sqrt(np.mean(signal ** 2) / np.mean(noise ** 2) / 10 ** (snr_db / 10))
    received = noise
    received[first:first + len(signal)] += signal

    receiver = Receiver()
    reports = []
    longest = 0.
    for at in range(0, len(received), 4800):
        started = time.perf_counter()
        reports.extend(receiver.feed(received[at:at + 4800]))
        longest = max(longest, time.perf_counter() - started)
    good = any(not heard.partial and heard.frames == (payload,) for heard in reports)
    return good, longest


def threshold(level, fading):
    entry = draft.LEVELS[level].entry_snr_db
    result = None
    for margin in np.arange(0, 8.5, .5):
        result = measure(level, entry + margin, fading)
        if result['decoded'] >= 18:
            break
    return result


def measure(level, snr_db, fading=False):
    trials = [trial(level, snr_db, 10000 * int(fading) + 100 * level + seed, fading)
              for seed in range(20)]
    return {
        'snr_db': snr_db,
        'margin_db': snr_db - draft.LEVELS[level].entry_snr_db,
        'decoded': sum(ok for ok, _ in trials),
        'max_piece_s': max(elapsed for _, elapsed in trials),
    }


if __name__ == '__main__':
    print(json.dumps({
        name: [threshold(level, fading) for level in (
            range(5) if fading else range(len(draft.LEVELS)))]
        for name, fading in (('noise', False), ('fading', True))
    }, indent=2))
