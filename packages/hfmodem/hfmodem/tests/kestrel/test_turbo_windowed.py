# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The parallel-window BCJR: it decodes what the whole-trellis recursion decodes, and
an L16 frame fits inside the ARQ turnaround."""
from __future__ import annotations

import time

import numpy as np
import pytest

from hfmodem.kestrel.coding import turbo
from hfmodem.kestrel.rx import tablegen
from hfmodem.tests.timing import within


def _encode(info, perm, coded):
    N = len(info)
    if coded == 2 * N + 12:
        return turbo.encode(info, perm)
    if coded == 3 * N + 12:
        return turbo.encode_r13(info, perm)
    return turbo.encode_punctured(info, perm, coded)


def _decode(Lc, N, perm, coded, iters=8):
    if coded == 2 * N + 12:
        return turbo.decode_from_coded_llr(Lc, N, iters=iters, perm=perm)
    if coded == 3 * N + 12:
        return turbo.decode_r13(Lc, N, perm, iters=iters)
    return turbo.decode_punctured(Lc, N, perm, coded, iters=iters)


@pytest.mark.parametrize("N,coded", sorted({(n2, n1) for _, n1, n2 in tablegen.BW2300}))
def test_noiseless_round_trip(N, coded):
    rng = np.random.default_rng(N)
    perm = rng.permutation(N)
    info = rng.integers(0, 2, N)
    Lc = 8.0 * (1 - 2 * _encode(info, perm, coded))
    assert np.array_equal(_decode(Lc, N, perm, coded, iters=2), info)


def test_windows_decide_as_the_whole_trellis_does(monkeypatch):
    N = 368                                  # BW500 L4: three windows at _WIN = 128
    assert N + 3 > 2 * turbo._WIN
    perm = turbo.interleaver(N)
    rng = np.random.default_rng(11)
    sigma = 0.8
    for _ in range(8):
        info = rng.integers(0, 2, N)
        y = (1 - 2.0 * turbo.encode(info, perm)) + sigma * rng.standard_normal(2 * N + 12)
        Lc = np.clip(2 * y / sigma**2, -8, 8)
        windowed = turbo.decode_from_coded_llr(Lc, N, iters=8)
        with monkeypatch.context() as m:
            m.setattr(turbo, "_WIN", 10**9)
            m.setenv("HFMODEM_NATIVE", "0")
            whole = turbo.decode_from_coded_llr(Lc, N, iters=8)
        assert np.array_equal(whole, info)
        assert np.array_equal(windowed, whole)


@pytest.mark.skipif(not hasattr(turbo._dsp, "log_map"), reason="native log-MAP kernel not built")
@pytest.mark.parametrize("N", [5, 96, 127, 128, 129, 368, 736, 3000])
@pytest.mark.parametrize("scale", [1.0, 6.0, 30.0])
def test_native_kernel_agrees_with_numpy(monkeypatch, N, scale):
    rng = np.random.default_rng(N)
    ls, lp, la = scale * rng.standard_normal((3, N))
    lp[rng.random(N) < 0.5] = np.nan
    tail = scale * rng.standard_normal((2, 3))
    native = turbo._bcjr(ls, lp, la, *tail)
    monkeypatch.setenv("HFMODEM_NATIVE", "0")
    np.testing.assert_allclose(native, turbo._bcjr(ls, lp, la, *tail), rtol=1e-9, atol=1e-9)


@pytest.mark.skipif(not hasattr(turbo._dsp, "log_map"), reason="native log-MAP kernel not built")
def test_native_kernel_keeps_the_sentinel_mask(monkeypatch):
    from .test_turbo_exactness import _LS, _LP, _TAIL_S, _TAIL_P, _EXPECTED_LE4
    assert turbo._bcjr(_LS, _LP, np.zeros(5), _TAIL_S, _TAIL_P)[4] == _EXPECTED_LE4


@pytest.mark.realtime
def test_l16_frame_decodes_inside_the_turnaround():
    N, coded = 26056, 32585
    rng = np.random.default_rng(16)
    perm = rng.permutation(N)
    info = rng.integers(0, 2, N)
    Lc = np.clip(4.0 * (1 - 2 * _encode(info, perm, coded)) + 2.0 * rng.standard_normal(coded),
                 -8, 8)
    best = np.inf
    for _ in range(3):
        t = time.perf_counter()
        bits = _decode(Lc, N, perm, coded)
        best = min(best, time.perf_counter() - t)
    assert np.array_equal(bits, info)
    within(best, "L16 decode with the full 8-iteration schedule", at_most=0.5)
