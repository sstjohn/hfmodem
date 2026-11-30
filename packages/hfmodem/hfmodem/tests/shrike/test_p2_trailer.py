# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A PACTOR-2 burst keys one pulse past its field, as stock does.

The reference pulse, eight marker chips and the 72 (or 320) data cells are 81
(or 329) pulses. Every stock burst on tape keys one more on BOTH lanes at full
amplitude, and the carrier is gone a pulse later. Read per lane through the
transmit pulse's own matched filter, on the burst's own pulse grid, so the
count does not depend on a threshold drawn across a skirt.
"""
from pathlib import Path
import json

from hfmodem.tests.float_reference import fingerprint, assert_fingerprint

# WHY: shared 1e-9 policy exceeds libm/SIMD noise and detects a changed trailer.

import numpy as np
import pytest

from hfmodem.shrike import p2rx, p3acquire, pactor2, session
from hfmodem.tests.kestrel import corpora

FS = 48000
L = round(FS / pactor2.SYMBOL_RATE)
HALF = L // 2
PULSE = pactor2.tx_pulse(FS)
H = PULSE.size // 2
K4MCK = Path(__file__).parent / "fixtures" / "k4mck-0925-kiwi-robust-p3.wav"
K4MCK_SLOT = FS * 5 // 4
K4MCK_CALL = bytes.fromhex("0f0f2a3ab44512320f8f87c7c3e31958eb")
HB9AK = corpora.RF_CORPUS / "p2hunt" / "hb9ak_055156_c1500.wav"


def _pulses(x, ref, tone, n):
    """Matched-filter phasor at each of `n` pulse instants from `ref`."""
    c = ref + L * np.arange(n)
    t = c[:, None] + np.arange(-H, H + 1)
    return (x[t] * PULSE * np.exp(-2j * np.pi * tone * t / FS)).sum(1)


def _lanes(swapped, tones=pactor2.NOMINAL_TONES_HZ):
    """(tone, offset) of the leading lane, then the lagging one."""
    lo, hi = tones
    return ((hi, 0), (lo, HALF)) if swapped else ((lo, 0), (hi, HALF))


def _field_pulses(path):
    return pactor2.MARKER_SYMBOLS + path.n_symbols


def _ours(field, path, swapped, k=None):
    """Our burst on silence, and the sample its reference pulse sits at."""
    w = pactor2.data_burst(field, path, swapped=swapped, k=k, fs=FS)
    pad = 10 * L
    x = np.zeros(pad + w.size + 10 * L + PULSE.size)
    x[pad:pad + w.size] = w
    return x, pad + pactor2.pulse_lead(FS)


@pytest.fixture(scope="module")
def marker_lag():
    """Samples from where acquisition reports a marker to the reference pulse."""
    path = pactor2.PATHS[1]
    x, ref = _ours(bytes(path.crc_bytes), path, False)
    t = max(p2rx.find_markers(x, FS, 0.8), key=lambda m: m[4])[0]
    return round(t * FS) - ref


def _align(x, guess, field, path, k, swapped, tones):
    """Stock's reference pulse and sense, fitted against our own render of the field.

    Returns (ref, conj, rotation per lane): the alignment at which stock's field
    differentials agree best with ours, over the field only."""
    ours, oref = _ours(field, path, swapped, k)
    n = _field_pulses(path)
    want = []
    for tone, off in _lanes(swapped):
        z = _pulses(ours, oref + off, tone, n)
        want.append(z[1:] * np.conj(z[:-1]))
    best = None
    for dr in range(-HALF, HALF + 1, 6):
        for conj in (False, True):
            rots, score = [], 0.0
            for (tone, off), (stone, _), d0 in zip(_lanes(swapped), _lanes(swapped, tones), want):
                z = _pulses(x, guess + dr + off, stone, n)
                d = z[1:] * np.conj(z[:-1])
                d = np.conj(d) if conj else d
                s = np.sum(d / (np.abs(d) + 1e-30) * np.conj(d0) / np.abs(d0))
                rots.append(np.angle(s))
                score += abs(s) / d0.size
            if best is None or score > best[0]:
                best = (score, guess + dr, conj, rots)
    return best


def _tail(x, ref, swapped, conj, rots, path, tones):
    """Per lane: amplitude of the last field pulse, the next and the one after,
    over the field's median; and the step into the pulse after the field, derotated."""
    n = _field_pulses(path)
    out = []
    for (tone, off), rot in zip(_lanes(swapped, tones), rots):
        z = _pulses(x, ref + off, tone, n + 2)
        a = np.abs(z) / np.median(np.abs(z[:n]))
        d = z[n] * np.conj(z[n - 1])
        d = np.conj(d) if conj else d
        out.append((a[n - 1:].round(2), np.angle(d * np.exp(-1j * rot))))
    return out


def _stock_bursts():
    """(name, audio, ref guess, field, path, k, swapped, tones) per stock burst."""
    k4 = p3acquire.compensate(session.load_wav(str(K4MCK), FS), 82.0)
    seg = k4[2 * K4MCK_SLOT - 2400:2 * K4MCK_SLOT + 45000]
    t, _b, k, _s, _sc, sw = max(p2rx.find_markers(seg, FS, 0.8), key=lambda m: m[4])
    yield ("K4MCK slot 2", k4, 2 * K4MCK_SLOT - 2400 + round(t * FS), K4MCK_CALL,
           pactor2.PATHS[1], k, sw, pactor2.NOMINAL_TONES_HZ)
    if not HB9AK.exists():
        return
    audio, fs = p2rx._read_wav_mono(str(HB9AK))
    assert fs == FS
    grid, bin_pair, arms = p2rx.burst_grid(audio, fs)
    centre = 1200 + 25 * bin_pair
    arm = dict(zip(grid, arms))
    for t, field in p2rx.decode_bursts(audio, fs):
        path = pactor2.PATHS[2]
        yield (f"HB9AK {t:.2f}s", audio, round(t * fs), field, path,
               pactor2.marker_index(2, False, field[-3] & 1), arm[t], (centre - 100, centre + 100))


@pytest.fixture(scope="module")
def stock(marker_lag):
    rows = []
    for name, x, t_n, field, path, k, sw, tones in _stock_bursts():
        score, ref, conj, rots = _align(x, t_n - marker_lag, field, path, k, sw, tones)
        rows.append((name, field, path, k, sw, _tail(x, ref, sw, conj, rots, path, tones)))
    return rows


def _ours_tail(field, path, k, swapped):
    x, ref = _ours(field, path, swapped, k)
    rots = [0.0, 0.0]
    return _tail(x, ref, swapped, False, rots, path, pactor2.NOMINAL_TONES_HZ)


def test_stock_keys_one_pulse_past_the_field(stock):
    """The measurement itself, so a fault in it cannot pass the pins below.
    K4MCK's leading lane reads 0.37 a pulse after the trailer: that is the
    Kiwi path, and the trailer itself stands at 1.55."""
    assert len(stock) >= (10 if HB9AK.exists() else 1)
    for name, *_rest, tail in stock:
        for amp, _step in tail:
            assert amp[1] > 0.6 and amp[2] < 0.5, (name, amp)


def test_our_bursts_key_what_stock_keys(stock):
    """Same field, same marker, same arrangement: the same pulse past the field,
    at the same step from the last field pulse, on each lane."""
    for name, field, path, k, sw, tail in stock:
        for lane, ((amp, step), (our_amp, our_step)) in enumerate(
                zip(tail, _ours_tail(field, path, k, sw))):
            assert our_amp[1] > 0.9 and our_amp[2] < 0.05, (name, lane, our_amp)
            miss = np.degrees(np.angle(np.exp(1j * (our_step - step))))
            assert abs(miss) < 30, (name, lane, np.degrees(step) % 360,
                                    np.degrees(our_step) % 360)


def test_k4mck_k9_opening_keys_82_pulses_on_its_upper_lane(marker_lag):
    """Slot 1, K4MCK's own fieldless k9..k0 opening (`pactor2.k9_opening`), upper lane strong."""
    k4 = p3acquire.compensate(session.load_wav(str(K4MCK), FS), 82.0)
    seg = k4[K4MCK_SLOT - 2400:K4MCK_SLOT + 45000]
    t, _b, k, _s, _sc, sw = max(p2rx.find_markers(seg, FS, 0.8), key=lambda m: m[4])
    assert (k, sw) == (9, False)
    ref0 = K4MCK_SLOT - 2400 + round(t * FS) - marker_lag
    tone, off = _lanes(sw)[1]
    n = _field_pulses(pactor2.PATHS[1])
    best = max(range(-HALF, HALF + 1, 6), key=lambda dr: np.median(
        np.abs(_pulses(k4, ref0 + dr + off, tone, n))))
    a = np.abs(_pulses(k4, ref0 + best + off, tone, n + 2))
    a /= np.median(a[:n])
    assert a[n] > 0.6 and a[n + 1] < 0.3, a[n - 2:].round(2)


@pytest.mark.parametrize("path", pactor2.PATHS + pactor2.PATHS_LONG, ids=lambda p: p.name)
@pytest.mark.parametrize("swapped", (False, True))
def test_every_burst_keys_one_pulse_past_its_field(path, swapped):
    field = pactor2.build_field(np.random.default_rng(path.n_buf).bytes(path.crc_bytes - 2), path)
    x, ref = _ours(field, path, swapped)
    n = _field_pulses(path)
    for tone, off in _lanes(swapped):
        a = np.abs(_pulses(x, ref + off, tone, n + 2))
        a /= np.median(a[:n])
        assert np.all(a[:n + 1] > 0.9) and a[n + 1] < 0.05, (tone, a[n - 2:].round(2))


@pytest.mark.parametrize("path", pactor2.PATHS[:3] + pactor2.PATHS_LONG[:3],
                         ids=lambda p: p.name)
@pytest.mark.parametrize("swapped", (False, True))
def test_our_receiver_reads_our_bursts_crc_and_all(path, swapped):
    """Speed levels 1-3 at both lengths, through the shipped single-cycle path,
    which reads the geometry off the marker and accepts only on the CRC. Level 4
    is not validated even on our own front end (`pactor2.data_burst`). Four
    fields per arm, three to pass: acquisition alone loses about one noiseless
    burst in sixteen to a neighbouring bin (`test_p2.test_data_burst_stagger_and_swap`)."""
    pad = np.zeros(FS // 2)
    exact = 0
    for seed in range(4):
        field = pactor2.build_field(np.random.default_rng(seed).bytes(path.crc_bytes - 2), path)
        got = p2rx.decode_expected_burst(np.concatenate(
            [pad, pactor2.data_burst(field, path, swapped=swapped, fs=FS), pad]), FS)
        exact += got is not None and got[1] == path and got[2] == field
    assert exact >= 3, f"{path.name} swapped={swapped}: {exact} of 4"


K9_REFERENCES = Path(__file__).with_name('k9_opening_references.json')


@pytest.mark.parametrize('swapped', [False, True])
def test_k9_opening_keeps_its_own_trailer(swapped):
    """The fieldless countdown keeps its own trailer within numerical tolerance."""
    references = json.loads(K9_REFERENCES.read_text())
    assert_fingerprint(pactor2.k9_opening(swapped=swapped), references[str(swapped)])


def test_k9_opening_reference_rejects_changed_block():
    audio = pactor2.k9_opening()
    reference = fingerprint(audio)
    start = max(0, int(np.argmax(np.abs(audio))) - 24)
    audio[start:start + 48] *= 1.001
    with pytest.raises(AssertionError):
        assert_fingerprint(audio, reference)
