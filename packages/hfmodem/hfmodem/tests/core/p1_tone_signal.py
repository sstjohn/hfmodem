# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The 16 s P1 span, its float64 reference sums and the error statistics the
native tone-bank bounds were frozen from. `perf/p1_tone_measure.py` reports with these."""

import numpy as np

from hfmodem.shrike import p1rx, pactor1


def signal_span(seed=7104):
    rng = np.random.default_rng(seed)
    audio = rng.normal(0, .025, 16 * 48000)
    for cycle, offset in enumerate(range(137, audio.size - 48000, 60000)):
        burst = pactor1.packet_signal(b'JOB7', baud=(100, 200)[cycle % 2],
                                     amp=.4, lead_s=0, tail_s=0)
        audio[offset:offset + burst.size] += burst
    return np.clip(audio, -1, 1).astype(np.float32)


def reference_sums(audio, sps, frequencies, start):
    rows = []
    for frequency in frequencies:
        num, den = float(frequency).as_integer_ratio()
        phase = np.exp(-2j * np.pi * ((start * num) % (48000 * den) / (48000 * den)))
        rows.append(p1rx._sliding_bin(audio.astype(np.float64), sps, frequency) * phase)
    return np.asarray(rows)


def error_stats(actual, reference):
    actual = actual.astype(np.complex128)
    difference = np.abs(actual - reference)
    amplitude = np.abs(reference)
    # Relative/phase/gain are undefined at cancellation; report the population.
    mask = amplitude >= .1
    ratio = actual[mask] / reference[mask]
    return dict(abs=float(difference.max()), rms=float(np.sqrt(np.mean(difference**2))),
                relative=float((difference[mask] / amplitude[mask]).max()),
                phase_rad=float(np.abs(np.angle(ratio)).max()),
                gain=float(np.abs(np.abs(ratio) - 1).max()),
                ratio_count=int(mask.sum()), total=int(amplitude.size))
