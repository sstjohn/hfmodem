# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""P1 port regressions: discrete structure exact, numerical output tolerant.

Packed float arrays are decoded by their adapter schema before fingerprinting.
One macOS reference covers all platforms; unavailable NEON arithmetic is
explicitly refused and only the available backend rows are compared.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from hfmodem.tests.native import receive_dsp
from hfmodem.tests.float_reference import fingerprint, assert_fingerprint_values

# WHY: shared 1e-9 policy clears f64 libm/SIMD last bits, not real signal changes.

DIGESTS = Path(__file__).with_name('rx_native_port_digests.json')
SCALAR, NEON = 'p1-f32-scalar-h64-v1', 'p1-f32-neon-h64-v1'
PAIR = [(1400, 1), (1600, 1)]
SKIP = ('allocated_bytes', 'allocation_peak_bytes', 'times', 'transaction_id')
# The first 16 s of each tape, cropped as metadata.json records.
TAPE_DIR = Path(__file__).with_name('fixtures') / 'rx-native-port'
TAPES = {name: TAPE_DIR / f'{name}.wav' for name in ('e08-p1mail', 'r02-wd1o', 'tap-wd1o')}


@pytest.fixture(autouse=True)
def receive_build():
    receive_dsp()


def synthetic(name):
    rng = np.random.default_rng(18100)
    t = np.arange(96000) / 48000
    if name == 'silence':
        return np.zeros(96000, np.float32)
    if name == 'noise':
        return rng.normal(0, .04, 96000).astype(np.float32)
    if name == 'reply':
        f = np.repeat(np.where(rng.integers(0, 2, 35), 1400., 1600.), 480)
        burst = .11 * np.cos(1.2 + 2 * np.pi * np.cumsum(f) / 48000)
        a = np.concatenate([np.zeros(9600), burst, np.zeros(69600)])
        a += .025 * np.cos(2 * np.pi * 2300 * np.arange(len(a)) / 48000)
        return (a + rng.normal(0, .0008, len(a))).astype(np.float32)
    assert name == 'tones'
    return (.3 * np.cos(2 * np.pi * 1400 * t) + .3 * np.cos(2 * np.pi * 1600 * t)
            + rng.normal(0, .01, t.size)).astype(np.float32)


def audio(name):
    if name in TAPES:
        from hfmodem.shrike import rxfront
        path = TAPES[name]
        if not path.is_file():
            pytest.skip(f'missing fixture {path}')
        a = rxfront.load_wav(str(path))
        return np.ascontiguousarray(a[:16 * 48000], np.float32)
    return synthetic(name)


CASES = ('silence', 'noise', 'reply', 'tones', *TAPES)


def reference(value, *, packed=None):
    floats = []

    def canon(v, dtype=None):
        if isinstance(v, dict):
            # Adapter tones use f32 bytes; Hann profiles use f64 bytes.
            float_arrays = ({'sums', 'magnitudes', 'powers'} if 'sums' in v
                            else {'p1', 'wide', 'centres', 'magnitudes'} if 'p1' in v else set())
            array_type = 'f4' if 'sums' in v else 'f8'
            return {str(k): canon(w, array_type if k in float_arrays else None)
                    for k, w in sorted(v.items(), key=lambda kv: str(kv[0]))
                    if k not in SKIP and not str(k).endswith('_ns')}
        if isinstance(v, (list, tuple)):
            return [canon(w, dtype) for w in v]
        if isinstance(v, (bytes, bytearray, memoryview)):
            if dtype:
                x = np.frombuffer(v, dtype=np.dtype(dtype))
                floats.extend(map(float, x))
                return ['float-array', dtype, len(x)]
            return 'b:' + bytes(v).hex()
        if isinstance(v, float):
            floats.append(v)
            return 'float'
        if isinstance(v, (bool, int, str)) or v is None:
            return v
        raise TypeError(f'uncanonical {type(v).__name__}')

    discrete = canon(value, packed)
    return dict(exact=hashlib.sha256(json.dumps(discrete).encode()).hexdigest(),
                signal=fingerprint(floats))


def call(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:  # the refusal itself is part of the contract
        return f'{type(exc).__name__}: {exc}'


def owned(dsp, a, start=0, arithmetic=SCALAR):
    return dsp.RxOwnedBuffer(a, len(a), start, arithmetic)


def rolling(dsp, a, **options):
    scan = call(lambda: dsp.RxP1Rolling(owned(dsp, a), **options))
    if isinstance(scan, str):
        return [scan]
    trace = [request := call(scan.advance)]
    while isinstance(request, dict) and not request.get('done'):
        empty = ({'cs': None} if request.get('kind') in ('control', 'acquire')
                 else {'frames': []})
        trace.append(request := call(lambda: scan.advance(**empty)))
    return trace


def memory(dsp, a, arithmetic):
    """Expected reads over overlapping cycles, each committed, then a stale commit."""
    state = dsp.RxP1Memory()
    trace = []
    for i in range(3):
        t = call(state.propose, owned(dsp, a[i * 24000:(i + 2) * 24000], 0, arithmetic))
        trace.append(t if isinstance(t, str) else t.record())
        if not isinstance(t, str):
            trace += [call(state.commit, t), call(state.commit, t), state.snapshot()]
    softs = [float(x) for x in np.resize(a[:112], 112) * 50]
    for baud, values in ((100, softs), (100, softs[::-1]), (200, softs), (100, softs[:7])):
        t = call(state.propose_add, values, baud)
        trace.append(t if isinstance(t, str) else t.record())
        if not isinstance(t, str):
            trace.append(call(state.commit, t))
    stale = call(state.propose, owned(dsp, a[:48000], 0, arithmetic))
    state.clear()
    trace += [state.snapshot(), None if isinstance(stale, str) else call(state.commit, stale)]
    return trace


def kernels(dsp, a):
    n, k = len(a), len(a) * 3 // 7
    out = {'owned': call(owned(dsp, a).read, 0, n)}
    arithmetics = [SCALAR]
    try:
        dsp.RxP1Tones(0, n, PAIR, NEON)
    except ValueError as exc:
        assert str(exc) == 'NEON unavailable on this target'
    else:
        arithmetics.append(NEON)
    for arithmetic in arithmetics:
        tag = arithmetic.split('-')[2]
        for sps in (480, 240):
            bank = call(dsp.RxP1Tones, 0, n, PAIR, arithmetic)
            if isinstance(bank, str):
                out[f'tones-{tag}-{sps}'] = bank
                continue
            call(bank.push, owned(dsp, a[:k], 0, arithmetic))
            call(bank.push, owned(dsp, a[k:], k, arithmetic))
            out[f'tones-{tag}-{sps}'] = [call(bank.series, 0, n, sps, pad)
                                         for pad in (False, True)]
        out[f'packet-{tag}'] = call(dsp.rx_p1_packet_read, owned(dsp, a, 0, arithmetic))
        head = owned(dsp, a[:min(n, 5 * 48000)], 0, arithmetic)
        out[f'control-{tag}'] = [call(head.cs_control, t0, mode) for t0, mode in (
            (.1, 'session'), (.35, 'anchored'), (.6, 'ordinary'), (1.25, 'recovery'),
            (.1, 'head'), (17., 'session'), (.1, 'other'))]
        out[f'softs-{tag}'] = [call(dsp.rx_p1_packet_softs, owned(dsp, a, 0, arithmetic), baud)
                               for baud in (100, 200, 300)]
        out[f'memory-{tag}'] = memory(dsp, a, arithmetic)
    hann = dsp.RxP1Hann(0, n, 3, SCALAR)
    call(hann.push, owned(dsp, a[:k]))
    call(hann.push, owned(dsp, a[k:], k))
    out['hann'] = [call(hann.profile, 0, n, pad) for pad in (False, True)]
    out['hann-tail'] = call(hann.profile, n - 7000, 7000, True)
    profile = call(dsp.rx_p1_profile, owned(dsp, a))
    out['profile'] = profile
    if isinstance(profile, dict):
        p1, wide, centres = (np.frombuffer(x, np.float64) if isinstance(x, bytes) else x
                             for x in profile['profile'])
        out['runs'] = call(dsp.rx_p1_runs, list(p1)[:16000], list(wide)[:16000],
                           list(centres)[:16000])
    grid = owned(dsp, a[:min(n, 5 * 48000)])
    out['grid'] = [call(grid.cs_grid, [.1, .35, .6, 1.25], .12, 100, PAIR, 1.4, False, True),
                   call(grid.cs_grid, None, .12, 100, PAIR, 1.4, False, True, 4800)]
    out['rolling'] = rolling(dsp, a)
    out['rolling-acquiring'] = rolling(dsp, a, acquiring=True)
    out['rolling-call'] = rolling(dsp, a, mycall='W9SSJ', strict=True)
    out['rolling-linked'] = rolling(dsp, a, linked=True, hop_s=.25)
    rows = np.frombuffer(a.tobytes()[:24 * 37], np.uint8)
    out['crc'] = [call(dsp.rx_p1_crc_rows, rows.tobytes(), 37, 24, v)
                  for v in ('x25', 'kermit', 'ccitt-false', 'other')]
    out['identity'] = [call(dsp.rx_arithmetic_identity, i) for i in (SCALAR, NEON)]
    return {name: reference(v, packed='f4' if name == 'owned' else None)
            for name, v in out.items()}


@pytest.fixture(scope='module')
def expected():
    return json.loads(DIGESTS.read_text())


@pytest.mark.parametrize('case', CASES)
def test_engine_matches_n(case, expected):
    from hfmodem.core import _dsp
    actual = kernels(_dsp, audio(case))
    # NEON is independently pinned when the extension can execute it.
    assert set(expected[case]) - set(actual) <= {
        f'{kind}-neon{sps}' for kind, sps in (
            ('tones', '-240'), ('tones', '-480'), ('packet', ''),
            ('control', ''), ('softs', ''), ('memory', ''))}
    assert set(actual) <= set(expected[case])
    for name, got in actual.items():
        want = expected[case][name]
        assert got['exact'] == want['exact'], (case, name, 'discrete output changed')
        assert_fingerprint_values(got['signal'], want['signal'])


def test_port_reference_rejects_changed_sample_block():
    audio = synthetic('reply')
    expected = reference(audio.tobytes(), packed='f4')
    audio[9600:9648] *= 1.001
    actual = reference(audio.tobytes(), packed='f4')
    assert actual['exact'] == expected['exact']
    with pytest.raises(AssertionError):
        assert_fingerprint_values(actual['signal'], expected['signal'])
