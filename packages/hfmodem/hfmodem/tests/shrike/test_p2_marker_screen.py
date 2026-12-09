# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The PACTOR-2 marker search, cheaper and finding exactly what it found.

As the PACTOR-1 marker veto it was 38 % of a PACTOR-1-only hold loop. The
correlator now screens each arrangement on squared magnitudes before scoring
it, and is held here to the unscreened correlator, hit for hit and score for
score.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import p2rx, pactor2

FS = 48000
FIXTURES = Path(__file__).with_name("fixtures")
MARKED = ["k4msu-1126-robust-cs1.wav", "ve3kpg-1127-robust-cs2.wav",
          "k4mck-0925-kiwi-robust-p3.wav", "hb9ak-055246-p2-cycle-14s.wav"]
P1 = ["ve3kpg-0926-1228-answers.wav"]
# Development-tree crops that stay unpublished, as for the September tests that recorded them.
LOCAL = [pytest.param(name, marks=pytest.mark.skipif(not (FIXTURES / name).exists(),
                                                     reason=f"{name} is not in this tree"))
         for name in ("pending-turn-hold31-0914.wav", "ws8eoc-0913-repeat-cycles.wav")]


def _audio(name: str) -> np.ndarray:
    return np.asarray(wav.read(FIXTURES / name, FS), np.float32)


def _unscreened(z: np.ndarray, threshold: float):
    """The correlator as it was: every arrangement and sense scored outright."""
    codes = pactor2.marker_codewords()
    ph = np.angle(z)
    u = np.exp(1j * ((ph[8:] - ph[:-8] + np.pi) % (2 * np.pi) - np.pi))
    n = pactor2.MARKER_CHIPS
    lead = int(round(p2rx.MARKER_STAGGER * p2rx.ACQ_RATE / p2rx.SYMBOL_RATE))
    span = 8 * (n - 1) + lead
    idx = np.arange(span, len(u))
    ceiling = 2 * n * np.sqrt(2.0)

    def taps(shift, b):
        return np.stack([u[span - shift - 8 * t: len(u) - shift - 8 * t, b]
                         for t in range(n)], axis=1)

    hits = []
    for b in range(24):
        for swapped in (False, True):
            late_bin, lead_bin = p2rx.lane_tones(b, swapped)
            lead_taps, late_taps = taps(lead, lead_bin), taps(0, late_bin)
            for sense in (1, -1):
                a = lead_taps if sense > 0 else np.conj(lead_taps)
                c = late_taps if sense > 0 else np.conj(late_taps)
                s = np.abs(a @ codes[0].T + c @ codes[1].T) / ceiling
                for p, k in zip(*np.nonzero(s > threshold)):
                    hits.append((float((idx[p] + 8) / p2rx.ACQ_RATE), b, int(k),
                                 sense, float(s[p, k]), swapped))
    hits.sort(key=lambda h: -h[4])
    kept = []
    for h in hits:
        if all(abs(h[0] - g[0]) > 4 / p2rx.SYMBOL_RATE for g in kept):
            kept.append(h)
    return sorted(kept)


@pytest.mark.parametrize("name", MARKED + P1 + LOCAL)
def test_the_screen_keeps_every_hit_and_score(name):
    z = p2rx.bin_phasors(_audio(name), FS)
    for threshold in (0.80, 0.90):
        assert p2rx.markers_from_phasors(z, threshold) == _unscreened(z, threshold)
