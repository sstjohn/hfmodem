# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import sys
import threading
import time

import numpy as np
import pytest

from hfmodem.shrike import p3frame, p3rx, placement, rx, rxfront, spec
from hfmodem.tests.native import dsp
from hfmodem.tests.shrike.test_header_anchors_identity import _assert_header_lists


def kernels():
    native = dsp()
    assert hasattr(native, 'p3_sampled'), 'K1 is not built'
    assert hasattr(native, 'p3_header_scores'), 'K2 is not built'
    from hfmodem.shrike import p3_native
    return native, p3_native


@pytest.mark.parametrize('level', [1, 2, 6])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('origin', [0, 137, -923])
@pytest.mark.parametrize('long_cycle', [False, True])
@pytest.mark.parametrize('swapped', [False, True])
def test_sampled_every_requested_index(level, dtype, origin, long_cycle, swapped):
    native = dsp()
    assert hasattr(native, 'p3_sampled'), 'K1 is not built'
    from hfmodem.shrike import p3_native
    path = (placement.LONG_PATHS if long_cycle else placement.SPEED_PATHS)[level]
    tones = tuple(spec.CARRIER_SWAP[c] for c in path.tones) if swapped else path.tones
    audio = np.random.default_rng(412).normal(size=5000).astype(dtype)
    m = rxfront._matched_filter().size
    idx = np.array([0, 1, 480, 930, 4999, 5000, 5000 + m - 2, 480])
    expected = p3_native.sampled(audio, tones, idx, origin=origin, backend='python')
    actual = p3_native.sampled(audio, tones, idx, origin=origin, backend='native')
    for cn in tones:
        np.testing.assert_allclose(actual[cn].values, expected[cn].values, atol=2e-12, rtol=2e-11)
        np.testing.assert_array_equal(actual[cn].indices, np.unique(idx))
        assert actual[cn].size == len(audio) + m - 1
        full = rx._baseband(audio * 1., cn, rxfront.FS, rx._pulse(rxfront.SPS))
        full *= rx.carrier(cn, rxfront.FS, origin, 1)[0]
        np.testing.assert_allclose(actual[cn].values, full[np.unique(idx)], atol=2e-12, rtol=2e-11)
        if origin == 0:
            old = rxfront._compact_baseband_python(audio, tones, idx)
            np.testing.assert_allclose(actual[cn].values, old[cn].values, atol=2e-12, rtol=2e-11)


@pytest.mark.parametrize('dense', [False, True])
def test_sampled_python_reference_is_computed_once(dense, monkeypatch):
    _, api = kernels()
    audio = np.random.default_rng(413).normal(size=5000)
    idx = np.array([0, 480, 930, 4999, 5000])
    tones = (5, 12)
    reference = rxfront._compact_baseband_python
    calls = []

    def counted(*args):
        calls.append(1)
        return reference(*args)

    monkeypatch.setattr(rxfront, '_compact_baseband_python', counted)
    bank = api.sampled(audio, tones, idx, backend='native')
    if dense:
        bank = rxfront._dense_baseband(bank)
    first = bank.reference()
    second = bank.reference()
    assert len(calls) == 1
    assert first is second
    expected = reference(audio, tones, idx)
    for cn in tones:
        values = first[cn][idx] if dense else first[cn].values
        np.testing.assert_allclose(values, expected[cn].values, atol=2e-12, rtol=2e-11)


@pytest.mark.parametrize('mode', ['tracked', 'constant', 'variable'])
@pytest.mark.parametrize('zero', [False, True])
@pytest.mark.parametrize('tones', [(5, 12), (17, 12, 5, 0), tuple(range(18))])
def test_scores_before_gating(mode, zero, tones):
    _, api = kernels()
    rng = np.random.default_rng(672)
    values = rng.normal(size=(23, len(tones), 9)) + 1j * rng.normal(size=(23, len(tones), 9))
    values *= np.geomspace(1e-14, 1., 23)[:, None, None]
    if zero:
        values[:] = 0
    combs = [tuple(c for c in comb if c in tones) for comb in p3rx.HEADER_COMBS]
    orders = [p3frame.VH_ORDER, p3frame.VH_ORDER[::-1]]
    native = api.score_samples(values, tones, combs, orders, mode=mode, backend='native')
    reference = api.score_samples(values, tones, combs, orders, mode=mode, backend='python')
    np.testing.assert_allclose(native[0], reference[0], atol=1e-10, rtol=1e-10)
    assert np.max(np.abs(np.angle(np.exp(1j * (native[1] - reference[1]))))) <= 1e-9
    np.testing.assert_array_equal(native[2], reference[2])
    np.testing.assert_array_equal(native[3], reference[3])
    # Pin every score to the existing scalar reader as well as the batched reference.
    for row, samples in enumerate(values):
        diffs = {}
        for c, y in zip(tones, samples):
            d = y[1:] * np.conj(y[:-1])
            diffs[c] = d / (np.abs(d) + 1e-12)
        vh, vf, vr, sw = p3frame.read_variable_header(diffs)
        corrs = p3frame.constant_header_corrs(diffs)
        if mode == 'variable' or (mode == 'tracked' and not corrs):
            fit, rot = max(vf, 0.), vr
        else:
            fit, rot = max((p3frame.constant_header_fit(corrs, comb) for comb in combs),
                           key=lambda item: item[0])
        np.testing.assert_allclose(native[0][row], fit, atol=1e-10, rtol=1e-10)
        assert abs(np.angle(np.exp(1j * (native[1][row] - rot)))) <= 1e-9
        assert native[2][row] == vh
        assert native[3][row] == sw


@pytest.mark.parametrize('level', [1, 2, 3, 6])
@pytest.mark.parametrize('swapped', [False, True])
def test_header_consumers_match_current_python(level, swapped):
    _, api = kernels()
    path = placement.SPEED_PATHS[level]
    audio = np.r_[np.zeros(1920), placement.link_packet(level, b'K1 K2', 0x21, swapped=swapped), np.zeros(2000)]
    Z = {c: rx._baseband(audio, c, rxfront.FS, rx._pulse(rxfront.SPS)) for c in range(18)}
    starts = np.arange(5500, 7000, 120)
    a = api.header_of(Z, starts, path, backend='native')
    b = p3rx._header_of_python(Z, starts, path)
    _assert_header_lists([a], [b])
    for name in ('header_anchors', 'vh_anchors'):
        actual = getattr(api, name)(Z, len(audio), step=137, backend='native')
        expected = getattr(p3rx, '_' + name + '_python')(Z, len(audio), step=137)
        _assert_header_lists(actual, expected)


@pytest.mark.parametrize('kernel', ['p3_sampled', 'p3_header_scores'])
def test_kernel_releases_gil(kernel):
    native = dsp()
    assert hasattr(native, kernel), f'{kernel} is not built'
    ready = threading.Event()
    stop = threading.Event()
    progress = [0]
    checking = [False]
    def worker():
        ready.set()
        while not stop.is_set():
            progress[0] += 1
            # Return the GIL promptly instead of occupying the 1 s timeslice.
            if checking[0]:
                return
    if kernel == 'p3_sampled':
        audio = np.ones(20000)
        idx = np.arange(10000, dtype=np.int64)
        pulse = np.ones(1860)
        carriers = np.ones((960, 2), complex)
        out = np.empty((len(idx), 2), complex)
        call = lambda: native.p3_sampled(audio, idx, pulse, carriers, 0, out)
    else:
        values = np.ones((10000, 18, 9), complex)
        combs = np.ones((1, 18), np.uint8)
        orders = np.array([[5, 12], [12, 5]], np.int64)
        out = np.empty((len(values), 2))
        discrete = np.empty((len(values), 2), np.int64)
        uncertain = np.empty(len(values), np.uint8)
        call = lambda: native.p3_header_scores(values, combs, orders, p3frame.CONSTANT_TEMPLATES,
                                              p3frame.VARIABLE_TEMPLATES, False, out, discrete, uncertain)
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
            call()
        elapsed = time.perf_counter() - started
        assert progress[0] > before, 'worker made no progress during native calls'
        # Progress after the interpreter's normal GIL switch cannot pass.
        assert elapsed < .5, f'GIL-release proof took {elapsed:.3f} s'
    finally:
        sys.setswitchinterval(interval)
        stop.set()
        thread.join()


def test_sampled_buffer_contract_and_output_reuse():
    native, _ = kernels()
    audio = np.arange(24, dtype=float)
    idx = np.array([0, 8, 25], np.int64)
    pulse = np.array([.2, .5, .2])
    carriers = np.ones((4, 2), complex)
    out = np.empty((3, 2), complex)
    native.p3_sampled(audio, idx, pulse, carriers, 0, out)
    expected = out.copy()
    for _ in range(3):
        out[:] = np.nan
        native.p3_sampled(audio, idx, pulse, carriers, 0, out)
        np.testing.assert_array_equal(out, expected)
    cases = [(audio[::2], idx, pulse, carriers, out),
             (audio.astype('>f8'), idx, pulse, carriers, out),
             (audio, idx.astype(np.int32), pulse, carriers, out),
             (audio, idx[::-1].copy(), pulse, carriers, out),
             (audio, np.array([-1, 8, 25]), pulse, carriers, out),
             (audio, np.array([0, 8, 26]), pulse, carriers, out),
             (audio, idx, pulse[:0], carriers, out),
             (audio, idx, pulse, carriers, out[:, :1]),
             (audio, idx, pulse, carriers, carriers[:3]),
             (out.view(float).ravel(), idx, pulse, carriers, out)]
    misaligned = np.ndarray(audio.shape, dtype=float, buffer=bytearray(audio.nbytes + 1), offset=1)
    cases.append((misaligned, idx, pulse, carriers, out))
    for a, i, p, c, o in cases:
        with pytest.raises((ValueError, BufferError)):
            native.p3_sampled(a, i, p, c, 0, o)
    out.flags.writeable = False
    with pytest.raises(ValueError):
        native.p3_sampled(audio, idx, pulse, carriers, 0, out)


def test_header_buffer_contract_and_output_reuse():
    native, _ = kernels()
    v = np.ones((3, 2, 9), complex)
    masks = np.ones((1, 2), np.uint8)
    orders = np.array([[0, 1], [1, 0]], np.int64)
    out = np.empty((3, 2))
    discrete = np.empty((3, 2), np.int64)
    uncertain = np.empty(3, np.uint8)
    def call(values=v, combs=masks, pairs=orders, floats=out, ints=discrete, flags=uncertain):
        native.p3_header_scores(values, combs, pairs, p3frame.CONSTANT_TEMPLATES,
                                p3frame.VARIABLE_TEMPLATES, False, floats, ints, flags)
    call()
    expected = out.copy(), discrete.copy()
    for _ in range(3):
        out[:] = np.nan
        discrete[:] = -1
        call()
        np.testing.assert_array_equal(out, expected[0])
        np.testing.assert_array_equal(discrete, expected[1])
    for kwargs in ({'values': v[:, :, ::2]}, {'values': v.astype(np.complex64)},
                   {'pairs': np.array([[0, 2], [1, 0]])}, {'pairs': orders[:1]},
                   {'combs': masks[:, :1]}, {'floats': out[:2]},
                   {'ints': out.view(np.int64)}, {'floats': v.view(float).reshape(-1)[:6].reshape(3, 2)}):
        with pytest.raises((ValueError, BufferError)):
            call(**kwargs)
    discrete.flags.writeable = False
    with pytest.raises(ValueError):
        call()


def test_missing_disabled_and_unsupported_fall_back(monkeypatch):
    _, api = kernels()
    audio = np.arange(2400, dtype=float)[::2]
    idx = np.array([0, 400, 1000])
    expected = rxfront._compact_baseband_python(audio, (5, 12), idx)
    def forbidden(*args):
        raise AssertionError('unsupported buffer reached native')
    monkeypatch.setattr(api._dsp, 'p3_sampled', forbidden)
    actual = api.sampled(audio, (5, 12), idx)
    for c in expected:
        np.testing.assert_array_equal(actual[c].values, expected[c].values)
    monkeypatch.setattr(api, '_dsp', None)
    assert not api.available('p3_sampled')
    assert not api.available('p3_header_scores')
    with pytest.raises(RuntimeError):
        api.sampled(audio, (5, 12), idx, backend='native')
    monkeypatch.setenv('HFMODEM_NATIVE', '0')
    assert not api.available('p3_header_scores')
    assert api.sampled(audio, (), np.array([], int)) == {}


def test_gate_and_equal_peak_decisions_use_reference(monkeypatch):
    _, api = kernels()
    # An equal pair and a near-equal pair must retain the first Python winner.
    rng = np.random.default_rng(998)
    values = rng.normal(size=(4, 2, 9)) + 1j * rng.normal(size=(4, 2, 9))
    values[1] = values[0]
    values[3] = values[2] * (1 + 1e-14)
    units = (12, 5)
    orders = [units, units[::-1]]
    ref = api.score_samples(values, units, [], orders, mode='variable', backend='python')
    calls = []
    old = api._score_python
    def record(v, *args):
        calls.append(len(v))
        return old(v, *args)
    monkeypatch.setattr(api, '_score_python', record)
    actual = api.score_samples(values, units, [], orders, mode='variable', backend='native')
    assert sum(calls) == 4
    for a, b in zip(actual, ref):
        np.testing.assert_array_equal(a, b)
    def near_gate(v, masks, pairs, const, variable, only, out, discrete, uncertain):
        out[:] = (.9 + 1e-12, .1)
        discrete[:] = 0
        uncertain[:] = 0
    monkeypatch.setattr(api._dsp, 'p3_header_scores', near_gate)
    actual = api.score_samples(values[:1], units, [], orders, mode='variable', backend='native')
    single = old(values[:1], units, [], orders, 'variable')
    for a, b in zip(actual, single):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('mode,gate', [('constant', .8), ('variable', .9)])
@pytest.mark.parametrize('epsilon', [-1e-12, 0., 1e-12])
def test_actual_gate_boundary_matches_python(mode, gate, epsilon):
    _, api = kernels()
    if mode == 'variable':
        units = p3frame.VH_ORDER
        steps = p3frame.VARIABLE_TEMPLATES[7].reshape(8, 2).T
        combs = []
    else:
        units = (0, 17)
        steps = p3frame.CONSTANT_TEMPLATES[:2]
        combs = [units]
    amplitude = np.sqrt((gate + epsilon) * 1e-12 / (1 - gate - epsilon))
    values = amplitude * np.c_[np.ones(2), np.cumprod(steps, axis=1)][None, :, :]
    orders = [units, units[::-1]]
    expected = api.score_samples(values, units, combs, orders, mode=mode, backend='python')
    actual = api.score_samples(values, units, combs, orders, mode=mode, backend='native', gate=gate)
    assert abs(expected[0][0] - gate) < 2e-12
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(actual[0] >= gate, expected[0] >= gate)


def test_nonfinite_header_scores_use_reference():
    _, api = kernels()
    values = np.ones((2, 2, 9), complex)
    values[0, 0, 3] = np.inf
    values[1, 1, 4] = np.nan
    units = (0, 17)
    with np.errstate(invalid='ignore'):
        expected = api.score_samples(values, units, [units], [], mode='constant', backend='python')
        actual = api.score_samples(values, units, [units], [], mode='constant', backend='native')
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)


def test_uncertain_compact_header_references_sampling_too(monkeypatch):
    native, api = kernels()
    audio = np.random.default_rng(184).normal(size=16000)
    starts = range(6000, 6500, 120)
    path = placement.SPEED_PATHS[1]
    idx = np.arange(0, 11000, 120) + rxfront.MATCHED_DELAY_N
    original = api.sampled(audio, path.tones, idx, backend='python')
    expected = p3rx._header_of_python(original, starts, path)
    def uncertain_sampling(audio, idx, pulse, carriers, origin, out):
        out[:] = 0
    monkeypatch.setattr(native, 'p3_sampled', uncertain_sampling)
    bank = api.sampled(audio, path.tones, idx, backend='native')
    actual = api.header_of(bank, starts, path, backend='native')
    _assert_header_lists([actual], [expected])
