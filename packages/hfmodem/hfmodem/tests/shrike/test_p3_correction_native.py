# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Keep the whole-window Hilbert definition while compacting its carrier mix."""
import sys
import threading
import time

import numpy as np
import pytest
from scipy.fft import irfft, next_fast_len, rfft

from hfmodem.shrike import p3_native
from hfmodem.shrike import p3acquire, rxfront
from hfmodem.tests.native import dsp


def reference(audio, hz):
    if not hz:
        return audio
    x = np.asarray(audio, dtype=float)
    n = next_fast_len(len(x))
    spectrum = rfft(x, n, workers=1)
    spectrum[0] = 0
    if n % 2 == 0:
        spectrum[-1] = 0
    q = irfft(spectrum * -1j, n, workers=1)[:len(x)]
    c = p3acquire._carrier(hz, len(x))
    return x * c.real - q * c.imag


@pytest.mark.parametrize('n', [1, 7, 1023, 1024, 1025, 45974, 166217])
@pytest.mark.parametrize('hz', [-75., -11.7, 27.9])
def test_correction_all_samples(n, hz):
    assert hasattr(dsp(), 'p3_mix_correction'), 'correction mixer is not built'
    audio = np.random.default_rng(n).normal(size=n)
    before = audio.copy()
    actual = p3acquire.compensate(audio, hz)
    assert actual.shape == audio.shape and actual.dtype == np.float64
    np.testing.assert_allclose(actual, reference(audio, hz), atol=2e-12, rtol=2e-11)
    np.testing.assert_array_equal(audio, before)


def test_mix_uses_short_tables_reused_across_window_lengths(monkeypatch):
    dsp()
    p3_native._correction_turn.cache_clear()
    old_exp, lengths = np.exp, []
    def exp(x, *a, **kw):
        lengths.append(x.size)
        return old_exp(x, *a, **kw)
    monkeypatch.setattr(np, 'exp', exp)
    monkeypatch.setattr(p3acquire, '_carrier', lambda *a: pytest.fail('full carrier allocated'))
    for n in (166217, 166697, 166217):
        out = p3acquire.compensate(np.ones(n), -11.7)
        assert len(out) == n
    assert lengths == [1024, 163, 163, 163]
    assert p3_native._correction_turn.cache_info().maxsize == 32


@pytest.mark.parametrize('kind', ['disabled', 'missing', 'strided', 'float32'])
def test_correction_fallback_and_no_stale_audio(kind, monkeypatch):
    audio = np.random.default_rng(99).normal(size=4096)
    if kind == 'disabled':
        monkeypatch.setenv('HFMODEM_NATIVE', '0')
    elif kind == 'missing':
        monkeypatch.setattr(p3_native, '_dsp', None)
    elif kind == 'strided':
        audio = audio[::2]
    else:
        audio = audio.astype(np.float32)
    for hz in (-11.7, 27.9, -11.7):
        np.testing.assert_allclose(p3acquire.compensate(audio, hz), reference(audio, hz),
                                   atol=2e-12, rtol=2e-11)
        audio[100] += .5
    assert p3acquire.compensate(audio, 0) is audio


def test_recorded_packets_and_trials_match_reference(monkeypatch):
    from hfmodem.shrike import p3rx
    from hfmodem.tests.shrike.test_p3_long_prekey_1107 import ROWS, recorded
    decode = p3rx.decode_at
    calls = []
    def counted(*a, **kw):
        header = kw.get('header')
        calls.append((a[1:], None if header is None else
                      (header.at, header.vh, header.carrier_swapped, header.long_cycle)))
        return decode(*a, **kw)
    monkeypatch.setattr(p3rx, 'decode_at', counted)
    for row in ROWS:
        if row['sl'] != 1:
            continue
        audio = recorded(row)
        at = row['row0'] - row['start']
        actual = rxfront.SyncedRx().sl1_packet_at(p3acquire.compensate(audio, row['offset_hz']), at, long_cycle=True)
        first = calls[:]
        calls.clear()
        expected = rxfront.SyncedRx().sl1_packet_at(reference(audio, row['offset_hz']), at, long_cycle=True)
        assert actual is not None and expected is not None
        assert (actual.packet, actual.start, actual.cycle_long, actual.carrier_swapped, actual.information) == (
            expected.packet, expected.start, expected.cycle_long, expected.carrier_swapped, expected.information)
        assert calls == first
        calls.clear()


def test_mix_buffer_contract_and_output_reuse():
    native = dsp()
    assert hasattr(native, 'p3_mix_correction'), 'correction mixer is not built'
    x, q = np.arange(7.), np.arange(7.) * .1
    turn, blocks = np.exp(-.1j * np.arange(4)), np.exp(-.4j * np.arange(2))
    out = np.empty(7)
    def call(x=x, q=q, turn=turn, blocks=blocks, out=out):
        native.p3_mix_correction(x, q, turn, blocks, out)
    for _ in range(2):
        call()
        carrier = np.outer(blocks, turn).ravel()[:7]
        np.testing.assert_allclose(out, x * carrier.real - q * carrier.imag, atol=2e-12, rtol=2e-11)
    for kw in ({'q': q[:-1]}, {'turn': turn[:0]}, {'blocks': blocks[:1]},
               {'out': out[:-1]}, {'out': x}, {'out': q},
               {'out': turn.view(float)[:7]}, {'x': x[::-1]}, {'x': x.astype(np.float32)}):
        with pytest.raises(ValueError):
            call(**kw)
    out.flags.writeable = False
    with pytest.raises(ValueError):
        call()


def test_mix_releases_gil():
    native = dsp()
    assert hasattr(native, 'p3_mix_correction'), 'correction mixer is not built'
    ready, stop, progress = threading.Event(), threading.Event(), [0]
    checking = [False]
    def worker():
        ready.set()
        while not stop.is_set():
            progress[0] += 1
            # Return the GIL promptly instead of occupying the 1 s timeslice.
            if checking[0]:
                return
    x = np.ones(4_000_000)
    q, out = np.ones_like(x), np.empty_like(x)
    turn, blocks = np.ones(1024, complex), np.ones((len(x) + 1023) // 1024, complex)
    thread = threading.Thread(target=worker)
    interval = sys.getswitchinterval()
    try:
        # Set this before starting the waiter: an existing GIL wait may still
        # time out at the old interval and falsely satisfy the progress check.
        sys.setswitchinterval(1.)
        thread.start()
        ready.wait()
        started = time.perf_counter()
        before = progress[0]
        checking[0] = True
        # Allow repeated scheduling opportunities for a short native call.
        while progress[0] == before and time.perf_counter() - started < .25:
            native.p3_mix_correction(x, q, turn, blocks, out)
        elapsed = time.perf_counter() - started
        assert progress[0] > before, 'worker made no progress during native calls'
        # Progress after the interpreter's normal GIL switch cannot pass.
        assert elapsed < .5, f'GIL-release proof took {elapsed:.3f} s'
    finally:
        sys.setswitchinterval(interval)
        stop.set()
        thread.join()
