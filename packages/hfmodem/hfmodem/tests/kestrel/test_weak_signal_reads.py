# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Frames read near the noise: the BW500 base level against a carrier phase held
across cells, and the tone levels placed by every band at once."""

import numpy as np
import pytest

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.rx import differential, varahf500 as rx500
from hfmodem.kestrel.tx import varahf500_tx as tx500
from hfmodem.kestrel.tx.varahf2300_tx import VB6Rnd

FS = 48000


def _in_noise(samples, snr_db, seed):
    """``snr_db`` is the burst's power over the noise in 3 kHz."""
    sigma = np.sqrt(np.mean(samples ** 2) / 10 ** (snr_db / 10) * (FS / 2) / 3000)
    padded = np.concatenate([np.zeros(12000), samples, np.zeros(12000)])
    return padded + np.random.default_rng(seed).normal(0, sigma, len(padded))


def _read(width, level, snr_db, seeds):
    read = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        if level == 4:
            payload = rng.integers(0, 256, rx500.FRAME_PAYLOAD, dtype=np.uint8).tobytes()
            body = payload + b"\x95"
            samples = tx500.synth_burst([tx500.build_frame(payload, 0x95)], onset=0, level=4)
        else:
            body = rng.integers(0, 256, phy.FRAME_BYTES[width][level] - 2, dtype=np.uint8).tobytes()
            samples = phy.render_level([body], width, level, VB6Rnd(seed))
        result = phy.decode_level(_in_noise(samples, snr_db, 100 + seed), width, level,
                                  expect_pair=False)
        read += result is not None and tuple(result.frames) == (body,)
    return read


@pytest.mark.parametrize("width, level, snr_db", [
    ("500", 4, -11.0), ("500", 6, -5.5), ("2300", 5, -5.0), ("2300", 7, -2.5)])
def test_a_frame_near_the_noise_is_read(width, level, snr_db):
    assert _read(width, level, snr_db, range(8)) >= 6


def _cells(rng, count, turn, noise):
    bits = rng.integers(0, 2, count)
    carrier = np.exp(1j * (0.7 + turn * np.arange(count)))
    return bits, (1 - 2 * bits) * carrier + noise * (rng.normal(size=count) + 1j * rng.normal(size=count))


@pytest.mark.parametrize("turn", [0.0, 0.05, -0.3])
def test_held_cells_agree_with_what_was_keyed(turn):
    bits, cells = _cells(np.random.default_rng(1), 393, turn, 0.4)
    held = differential.held_bpsk(cells)
    agree = differential.same_sign(held[1:], held[:-1])
    assert np.mean((agree < 0) == (bits[1:] != bits[:-1])) > 0.97
    # A calibrated ratio is right about as often as it claims.
    claimed = np.mean(1 / (1 + np.exp(-np.abs(agree))))
    assert np.mean((agree < 0) == (bits[1:] != bits[:-1])) == pytest.approx(claimed, abs=0.03)


def test_cells_with_no_held_phase_are_left_to_their_increments():
    rng = np.random.default_rng(2)
    cells = np.exp(2j * np.pi * rng.random(393))
    assert differential.held_bpsk(cells) is None
