# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Dense sampled output on the reviewed P3 scan cut, before compact storage.

Keep the parent's indexed gather and tabulated carrier phase here: the older
sampler identity test's reference does more work and would inflate timing gains.
"""
import numpy as np

from hfmodem.shrike import rx, rxfront, spec


def sampled_baseband(audio, tones, idx):
    taps = rxfront._matched_filter()
    m = taps.size
    lo, hi = int(idx.min()), int(idx.max())
    b0, b1 = max(0, lo - m + 1), min(len(audio), hi + 1)
    pad = np.zeros(m - 1, audio.dtype)
    rows = idx - b0
    tones = tuple(tones)
    win = np.concatenate([pad, audio[b0:b1], pad])[
        rows[:, None] + np.arange(m, dtype=rows.dtype)]
    values = win @ rxfront._sampled_kernels(tones)
    values = values[:, :len(tones)] + 1j * values[:, len(tones):]
    period = rxfront.FS / spec.TONE_SPACING_HZ
    tabulated = period == int(period)
    if tabulated:
        phase_idx = (idx.astype(np.intp, copy=False) - m + 1) % int(period)
    out = {}
    for rank, cn in enumerate(tones):
        z = np.zeros(len(audio) + m - 1, complex)
        if tabulated:
            phase = rx._carrier_turn(cn, rxfront.FS)[phase_idx]
        else:
            phase = rx.carrier(cn, rxfront.FS, lo - m + 1, hi - lo + 1)[idx - lo]
        z[idx] = values[:, rank] * phase
        out[cn] = z
    return out
