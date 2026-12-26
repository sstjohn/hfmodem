# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Differential PSK across fades, dropouts and narrowband interference."""

import numpy as np
import pytest

from hfmodem.kestrel.rx import differential, varaofdm, varatone
from hfmodem.kestrel.tx import varaofdm_tx
from hfmodem.kestrel.tx.varahf2300_tx import VB6Rnd
from hfmodem.tests.kestrel.test_varaofdm import _frames
from hfmodem.tests.kestrel.test_varatone import _burst


def _fade(samples, seed):
    seconds = np.arange(len(samples)) / 48000
    gain = 1 + .87 * np.cos(np.pi * seconds)
    noise = np.random.default_rng(seed).normal(0, .32 * np.std(samples), len(samples))
    return samples * gain + noise


def test_tone_steps_retain_their_phase_through_a_fade():
    key = (500, 6)
    payload, samples = _burst(key, seed=0)
    result = varatone.decode_burst(_fade(samples, 0), *key)
    assert result.payload == payload
    assert result.quality.snr_db == pytest.approx(16.5, abs=1.5)


@pytest.mark.parametrize("level", [7, 10])
def test_ofdm_steps_retain_their_phase_through_a_fade(level):
    key = (500, level)
    (frame,) = _frames(key, seed=2)
    samples = varaofdm_tx.render(frame, *key, VB6Rnd(3))
    result = varaofdm.decode_burst(_fade(samples, 2), *key)
    assert result.frames == (frame,)
    assert result.quality.snr_db == pytest.approx(16.5, abs=1.5)


@pytest.mark.parametrize("key, seconds", [((500, 8), 1), ((500, 11), .5), ((2300, 12), .5)])
def test_ofdm_reads_through_a_noise_only_interval(key, seconds):
    (frame,) = _frames(key, seed=0)
    samples = varaofdm_tx.render(frame, *key, VB6Rnd(3))
    rng = np.random.default_rng(13)
    noise = rng.normal(0, np.sqrt(8 / 100), len(samples))  # 20 dB in 3 kHz
    length = int(seconds * varaofdm.FS)
    start = rng.integers(8000, len(samples) - length - 6000)
    samples /= samples.std()
    samples[start:start + length] = 0
    result = varaofdm.decode_burst(samples + noise, *key)
    assert result.frames == (frame,)
    assert result.quality.raw_errors > 0


def test_ofdm_erases_the_same_symbol_across_staggered_repeats():
    r = varaofdm.ROWS[500, 9]
    kind, fill = r.layout
    z = np.full(r.coded // r.bpc, r.lut[0])
    erased = fill[80, kind[80] == varaofdm.DATA]
    z[erased] *= .01
    llr, _, _ = varaofdm._llr(z, r)
    assert np.array_equal(np.where(~llr.reshape(-1, r.bpc).any(axis=1))[0], erased)


@pytest.mark.parametrize("radius, found", [(2., True), (2.01, False)])
def test_ofdm_location_uses_distance_to_the_lattice(radius, found):
    r = varaofdm.ROWS[500, 10]
    z = np.full(r.coded // r.bpc, radius * r.lut[0])
    _, _, snr = varaofdm._llr(z, r)
    assert bool(snr >= 3) == found


def test_ofdm_zero_steps_have_no_bit_weight():
    r = varaofdm.ROWS[500, 10]
    with np.errstate(all="raise"):
        llr, _, _ = varaofdm._llr(np.zeros(r.coded // r.bpc, complex), r)
        result = varaofdm.decode_burst(np.zeros(4 * varaofdm.FS), r.bw)
    assert np.all(llr == 0)
    assert not result.ok


@pytest.mark.parametrize("level, hz, db, snr, quality", [
    (9, 1500, -10, 16, 15.7),
    (10, 1507, -3, 34, 13.7),
])
def test_ofdm_counts_a_hit_carrier_without_losing_the_others(level, hz, db, snr, quality):
    key = (500, level)
    (frame,) = _frames(key, seed=0)
    samples = varaofdm_tx.render(frame, *key, VB6Rnd(3))
    samples /= samples.std()
    t = np.arange(len(samples)) / varaofdm.FS
    noise = np.random.default_rng(13).normal(0, np.sqrt(8 / 10 ** (snr / 10)), len(t))
    hit = np.sqrt(2) * 10 ** (db / 20) * np.cos(2 * np.pi * hz * t)
    result = varaofdm.decode_burst(samples + noise + hit, *key)
    assert result.frames == (frame,)
    assert result.quality.raw_errors > 0
    assert result.quality.snr_db == pytest.approx(quality, abs=1)


def test_weak_steps_above_the_noise_keep_their_weight():
    r = varaofdm.ROWS[500, 10]
    kind, _ = r.layout
    rows = np.nonzero(kind.T == varaofdm.DATA)[1]
    gain = 1 + .95 * np.cos(2 * np.pi * rows / 148)
    z = r.lut[0] * gain
    llr, _, _ = varaofdm._llr(z, r)
    assert np.all(llr.reshape(-1, r.bpc)[gain < .1] > 0)


def test_crc_match_must_fit_the_received_bits_of_its_own_frame(monkeypatch):
    r = varaofdm.ROWS[500, 9]
    frames = _frames((r.bw, r.level), seed=17, n=2)
    decoded = iter(frames)
    monkeypatch.setattr(varaofdm, "decode_frame", lambda *_: next(decoded))

    def points(frame, wrong):
        bits = varaofdm.onair(frame, r)
        bits[:wrong] ^= 1
        return r.lut[bits.reshape(-1, 2) @ [2, 1]], 1.

    verdicts = []
    result = varaofdm._read([points(frames[0], 1162), points(frames[1], 240)], r, 0., verdicts)
    assert result.frames == (frames[1],)
    assert [v for v, _ in verdicts] == [False, True]
    assert [o.body for o in result.observations] == [None, frames[1][:-2]]
    assert result.quality.raw_errors == 240
    assert result.quality.raw_bits == 2 * r.coded


def test_between_bin_interference_allows_the_next_wide_level():
    key = (2300, 10)
    (frame,) = _frames(key, seed=7)
    samples = varaofdm_tx.render(frame, *key, VB6Rnd(3))
    t = np.arange(len(samples)) / varaofdm.FS
    noise = np.random.default_rng(1).normal(0, np.sqrt(8 / 10 ** 1.6), len(t))
    hit = np.sqrt(.2) * np.cos(2 * np.pi * 1610 * t)
    result = varaofdm.decode_burst(samples / samples.std() + noise + hit, *key)
    assert result.frames == (frame,)
    assert result.quality.snr_db >= 13


@pytest.mark.parametrize("bins, total", [((0, 1), 1.), ((9, 10), 1.), ((0, 10), 8.5)])
def test_only_adjacent_carrier_errors_share_the_cap(bins, total):
    sent = np.ones((11, 32), complex)
    steps = sent.copy()
    steps[list(bins)] = -1
    assert differential.phase_error(steps, sent, carriers=11) == pytest.approx(total / 11)


@pytest.mark.parametrize("event", ["head", "tail", "click", "short_click", "static"])
def test_ofdm_reads_the_quieter_part_of_a_burst(event):
    key = (500, 10)
    (frame,) = _frames(key, seed=6)
    samples = varaofdm_tx.render(frame, *key, VB6Rnd(3))
    rng = np.random.default_rng(5)
    sigma = np.sqrt(8 / 100)
    y = samples / samples.std() + rng.normal(0, sigma, len(samples))
    if event == "head":
        y[:24000] *= 10
    elif event == "tail":
        y[-24000:] *= 10
    else:
        length = {"click": 960, "short_click": 240, "static": 24000}[event]
        strength = sigma * 10 ** (25 / 20) if event == "static" else 10 ** (30 / 20)
        y[60000:60000 + length] += rng.normal(0, strength, length)
    assert varaofdm.decode_burst(y, *key).frames == (frame,)
