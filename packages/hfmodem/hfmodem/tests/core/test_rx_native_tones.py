# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import platform
from unittest.mock import Mock

import numpy as np
import pytest

from hfmodem.core import rx_native as rx
from hfmodem.shrike import p1rx, pactor1
from hfmodem.tests.core.p1_tone_signal import error_stats, reference_sums as reference, signal_span
from hfmodem.tests.native import receive_dsp


NEON_TARGET = platform.machine().lower() in ('arm64', 'aarch64', 'armv7l')
ARITHMETICS = [rx.DEFAULT_ARITHMETIC_ID, pytest.param('p1-f32-neon-h64-v1',
               marks=pytest.mark.skipif(not NEON_TARGET, reason='NEON target required'))]


# Seed 7101, 16 s, both windows, (-12347, 1400.125, 1600.375).
# Frozen before seeds 7103/7104: B = 2 * calibration maximum + 1e-12.
CALIBRATION = dict(abs=1.508488247470133e-5, rms=2.3344895610812885e-6,
                   relative=6.080747198637513e-6, phase_rad=5.686231574090088e-6,
                   gain=5.519042623025605e-6, magnitude=2.110174209235538e-5,
                   power=.0034886821213149233, margin=2.1063377701580066e-5)
BOUNDS = {key: 2 * value + 1e-12 for key, value in CALIBRATION.items()}
# Full-scale edge fixtures allow 128 f32 unit roundoffs per 480-sample sum.
# This covers two complex components, endpoint subtraction and rebased prefixes.
FULL_SCALE_BOUND = 128 * 2**-24 * 480


@pytest.fixture(autouse=True)
def native():
    receive_dsp()


def bank_for(audio, *, start=0, frequencies=(1400., 1600.), split=None,
             arithmetic_id=rx.DEFAULT_ARITHMETIC_ID):
    bank = rx.tone_bank(audio.size, start=start, mark=frequencies[0], space=frequencies[1],
                        backend=rx.NATIVE_P1, allow_unadmitted=True, arithmetic_id=arithmetic_id)
    split = audio.size if split is None else split
    for offset in range(0, audio.size, split or 1):
        bank.push(audio[offset:offset + split])
    return bank


@pytest.mark.parametrize('sps', [240, 480])
@pytest.mark.parametrize('residue', range(8))
def test_impulse_every_original_start(sps, residue):
    audio = np.zeros(2048, np.float32)
    audio[1000 + residue] = 1
    tones = bank_for(audio, start=-3, split=127).series(sps)
    expected = reference(audio, sps, (1400., 1600.), -3)
    assert np.max(np.abs(tones.sums - expected)) < 2**-22
    assert np.array_equal(np.unique(tones.starts % 8), np.arange(8))
    assert np.array_equal(np.flatnonzero(tones.mark),
                          np.arange(1000 + residue - sps + 1, 1001 + residue))
    assert tones.n == audio.size - sps + 1
    assert tones.metadata['stage'] == 'RX_STAGE:p1.front_end:v1'
    assert tones.metadata['support'] == (-3, audio.size - 3)
    assert tones.metadata['padding'] == (0, 0)
    picks = tones.starts[::31]
    for actual, whole in zip(tones.at(picks), (tones.sums, tones.magnitudes, tones.powers)):
        assert actual.tobytes() == whole[:, ::31].tobytes()


@pytest.mark.parametrize('sps', [240, 480])
@pytest.mark.parametrize('kind', ['zero', 'signed_zero', 'clipped', 'fractional', 'cancellation'])
def test_edge_values(sps, kind):
    t = np.arange(8192) / 48000
    if kind in ('zero', 'signed_zero'):
        audio = np.zeros(t.size, np.float32)
        if kind == 'signed_zero':
            audio[::2] = -0.
    elif kind == 'clipped':
        audio = np.clip(4 * np.cos(2 * np.pi * 1400 * t), -1, 1).astype(np.float32)
    elif kind == 'fractional':
        audio = (.7 * np.cos(2 * np.pi * 1400.125 * t + .71)).astype(np.float32)
    else:
        audio = np.tile(np.array([1, -1], np.float32), t.size // 2)
    frequencies = (1400.125, 1600.375) if kind == 'fractional' else (1400., 1600.)
    tones = bank_for(audio, frequencies=frequencies, start=-4093, split=113).series(sps)
    ref = reference(audio, sps, frequencies, -4093)
    assert np.max(np.abs(tones.sums - ref)) <= FULL_SCALE_BOUND
    assert np.max(np.abs(tones.magnitudes - np.abs(ref))) <= FULL_SCALE_BOUND
    assert np.max(np.abs(tones.powers - np.abs(ref)**2)) <= 2 * sps * FULL_SCALE_BOUND
    assert tones.env.dtype == np.float64
    assert tones.sums.dtype == np.complex64
    assert tones.magnitudes.dtype == tones.powers.dtype == np.float32
    if kind in ('zero', 'signed_zero'):
        assert np.count_nonzero(tones.sums) == np.count_nonzero(tones.env) == 0
        starts = np.arange(8)
        assert not tones.read(starts, sps, 1, False).any()
        assert np.all(tones.read(starts, sps, 1, True) == 255)
    if kind == 'fractional':
        rounded = reference(audio, sps, (1400., 1600.), -4093)
        assert np.max(np.abs(tones.sums - rounded)) > 1


@pytest.mark.parametrize('sps', [240, 480])
@pytest.mark.parametrize('origin', [-4093, 2**48 + 5])
def test_padding_and_absolute_phase(sps, origin):
    audio = np.random.default_rng(7100).uniform(-1, 1, 1200).astype(np.float32)
    frequencies = (1400.125, 1600.375)
    bank = bank_for(audio, start=origin, frequencies=frequencies, split=3)
    tones = bank.series(sps, start=origin - 37, length=1400, pad=True)
    padded = np.pad(audio, (37, 163))
    ref = reference(padded, sps, frequencies, origin - 37)
    assert np.max(np.abs(tones.sums - ref)) <= FULL_SCALE_BOUND
    assert tones.metadata['support'] == (origin - 37, origin + 1363)
    assert tones.metadata['available'] == (origin, origin + 1200)
    assert tones.metadata['padding'] == (37, 163)
    for start in (origin - 1000, origin + 2000):
        assert not bank.series(sps, start=start, length=600, pad=True).sums.any()
    with pytest.raises(ValueError, match='outside prepared support'):
        bank.series(sps, start=origin - 1)


@pytest.mark.parametrize('arithmetic_id', ARITHMETICS)
def test_continuous_16s_splits_overlaps_and_frozen_bounds(arithmetic_id):
    audio = signal_span(7103)
    origin, frequencies = -12347, (1400.125, 1600.375)
    baseline = {}
    for split in (audio.size, 128, 4093, 48001):
        bank = bank_for(audio, start=origin, frequencies=frequencies, split=split,
                        arithmetic_id=arithmetic_id)
        assert bank.allocated_bytes < 16 * 1024 * 1024
        for sps in (240, 480):
            tones = bank.series(sps)
            assert tones.metadata['allocation_peak_bytes'] < 64 * 1024 * 1024
            ref = reference(audio, sps, frequencies, origin)
            stats = error_stats(tones.sums, ref)
            for name in ('abs', 'rms', 'relative', 'phase_rad', 'gain'):
                assert stats[name] <= BOUNDS[name], (name, stats[name], BOUNDS[name])
            mag = np.abs(ref)
            assert np.max(np.abs(tones.magnitudes - mag)) <= BOUNDS['magnitude']
            assert np.max(np.abs(tones.powers - mag**2)) <= BOUNDS['power']
            native_margin = tones.mark.astype(float) - tones.space
            ref_margin = mag[0] - mag[1]
            assert np.max(np.abs(native_margin - ref_margin)) <= BOUNDS['margin']
            outside = np.abs(ref_margin) > BOUNDS['margin']
            assert np.array_equal(native_margin[outside] > 0, ref_margin[outside] > 0)
            sums64 = tones.sums.astype(np.complex128)
            read_margin = np.abs(sums64[0])**2 - np.abs(sums64[1])**2
            ref_power_margin = mag[0]**2 - mag[1]**2
            # |z| <= sps for full-scale input; |delta |z|^2| <= 2*sps*B + B^2.
            power_margin_bound = 4 * sps * BOUNDS['abs'] + 2 * BOUNDS['abs']**2
            assert np.max(np.abs(read_margin - ref_power_margin)) <= power_margin_bound
            outside = np.abs(ref_power_margin) > power_margin_bound
            assert np.array_equal(read_margin[outside] > 0, ref_power_margin[outside] > 0)
            if split == audio.size:
                baseline[sps] = tuple(a.tobytes() for a in (tones.sums, tones.magnitudes, tones.powers))
                if arithmetic_id != rx.DEFAULT_ARITHMETIC_ID and platform.machine().lower() != 'armv7l':
                    scalar = bank_for(audio, start=origin, frequencies=frequencies).series(sps)
                    assert baseline[sps] == tuple(a.tobytes() for a in (
                        scalar.sums, scalar.magnitudes, scalar.powers))
                    del scalar
            else:
                assert baseline[sps] == tuple(a.tobytes() for a in (tones.sums, tones.magnitudes, tones.powers))
            for offset, length in ((1, 48000), (4091, 96000), (671999, 96000)):
                overlap = bank.series(sps, start=origin + offset, length=length)
                for actual, whole in zip((overlap.sums, overlap.magnitudes, overlap.powers),
                                          (tones.sums, tones.magnitudes, tones.powers)):
                    assert actual.tobytes() == whole[:, offset:offset + overlap.n].tobytes()
            reference_tones = p1rx._Tones(audio, sps, *frequencies, native=False)
            starts = np.arange(0, tones.n - 7 * sps, 17, dtype=np.int64)
            for invert in (False, True):
                assert np.array_equal(tones.read(starts, sps, 1, invert),
                                      reference_tones.read(starts, sps, 1, invert))


@pytest.mark.parametrize('baud', [100, 200])
@pytest.mark.parametrize('frequencies', [(1400., 1600.), (1400.125, 1600.375)])
def test_packet_partitions_and_pairs(baud, frequencies):
    audio = pactor1.packet_signal(b'JOB7', baud=baud, amp=.8)
    audio += np.random.default_rng(7110).normal(0, .01, audio.size).astype(np.float32)
    sps, nbytes = 48000 // baud, {100: 12, 200: 24}[baud]
    tones, other = list(rx.tone_pairs(audio, sps, [frequencies, frequencies[::-1]],
                                     backend=rx.NATIVE_P1, allow_unadmitted=True))
    ref = p1rx._Tones(audio, sps, *frequencies)
    starts = np.arange(2396, 2404)
    assert np.array_equal(tones.fits(starts, sps, nbytes * 8), ref.fits(starts, sps, nbytes * 8))
    for invert in (False, True):
        assert np.array_equal(tones.read(starts, sps, nbytes, invert), ref.read(starts, sps, nbytes, invert))
    assert tones.sums[::-1].tobytes() == other.sums.tobytes()


def test_validation_ownership_and_selector(monkeypatch, native):
    blocked = Mock(side_effect=AssertionError('native entry called'))
    monkeypatch.setattr(rx, 'import_module', blocked)
    for backend in ('auto', 'python-reference'):
        with pytest.raises(RuntimeError):
            rx.tone_bank(8, backend=backend, allow_unadmitted=True)
    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError):
        rx.tone_bank(8, backend=rx.NATIVE_P1)
    blocked.assert_not_called()
    monkeypatch.undo()
    audio = np.ones(512, np.float32)
    bank = bank_for(audio)
    before = bank.series(240).sums.tobytes()
    audio[:] = -1
    assert bank.series(240).sums.tobytes() == before
    for kwargs in ({'capacity': 768001}, {'capacity': 8, 'start': 2**63 - 1},
                   {'capacity': 8, 'mark': -1}, {'capacity': 8, 'space': 24001},
                   {'capacity': 8, 'arithmetic_id': 'p1-f32-neon-h32-v1'}):
        with pytest.raises((ValueError, OverflowError)):
            rx.tone_bank(**kwargs, backend=rx.NATIVE_P1, allow_unadmitted=True)
    empty = bank_for(np.empty(0, np.float32)).series(480)
    assert empty.n == 0
    assert bank_for(np.zeros(239, np.float32)).series(240).n == 0
    for args in ([np.nan], [np.inf], [1e20]):
        target = rx.tone_bank(1, backend=rx.NATIVE_P1, allow_unadmitted=True)
        with pytest.raises(ValueError):
            target.push(np.asarray(args, np.float32))
        assert target.support == (0, 0)
    target = rx.tone_bank(10, backend=rx.NATIVE_P1, allow_unadmitted=True)
    with pytest.raises(ValueError):
        target.push(np.zeros(1, np.float32), start=1)
    with pytest.raises(ValueError):
        target.push(np.zeros(11, np.float32))
    for sps in (0, 239, 481):
        with pytest.raises(ValueError):
            bank.series(sps)
    tones = bank.series(240)
    for samples in ([-1], [tones.n], [1.5]):
        with pytest.raises(ValueError):
            tones.at(samples)
    with pytest.raises(ValueError):
        tones.read(np.array([tones.n]), 240, 1, False)


@pytest.mark.parametrize('sps', [240, 480])
def test_streaming_reads_do_not_rebase_the_history(sps):
    audio = np.random.default_rng(7111).normal(0, .2, 16384).astype(np.float32)
    bank = rx.tone_bank(audio.size, start=4091, backend=rx.NATIVE_P1, allow_unadmitted=True)
    saved = []
    for offset in range(0, audio.size, 1024):
        bank.push(audio[offset:offset + 1024])
        series = bank.series(sps)
        saved.append((series.n, series.sums.tobytes()))
    complete = bank.series(sps)
    for n, raw in saved:
        assert raw == complete.sums[:, :n].tobytes()
    starts = np.array([-1, 0, complete.n - 1, complete.n])
    ref = p1rx._Tones(audio, sps, native=False)
    for nbits in (1, 8, 96, 192):
        assert np.array_equal(complete.fits(starts, sps, nbits), ref.fits(starts, sps, nbits))
        assert not complete.fits(np.array([2**63 - 1]), sps, nbits).any()
    assert np.array_equal(complete.read(np.array([0], np.uint64), sps, 1, False),
                          complete.read(np.array([0]), sps, 1, False))


def test_direct_ffi_identity_and_faults_do_not_replay(monkeypatch):
    from hfmodem.core import _dsp

    for frequencies in ([(1400, 0), (1600, 1)], [(-1, 1), (1600, 1)]):
        with pytest.raises(ValueError):
            _dsp.RxP1Tones(0, 10, frequencies)
    native = _dsp.RxP1Tones(0, 10, [(1400, 1), (1600, 1)])
    owned = rx.owned_buffer(np.zeros(10, np.float32), 10, backend=rx.NATIVE_P1,
                            allow_unadmitted=True, arithmetic_id='p1-f32-neon-h64-v1')
    with pytest.raises(ValueError, match='identity mismatch'):
        native.push(owned)
    assert native.end == 0
    bank = bank_for(np.ones(512, np.float32))
    monkeypatch.setattr(p1rx, '_Tones', Mock(side_effect=AssertionError('numerical replay')))
    with pytest.raises(ValueError, match='outside prepared support'):
        bank.series(240, start=-1)
    with pytest.raises(RuntimeError, match='identity mismatch'):
        monkeypatch.setattr(_dsp, 'rx_arithmetic_identity', lambda _: {})
        rx.tone_bank(10, backend=rx.NATIVE_P1, allow_unadmitted=True)


@pytest.mark.parametrize('sps', [240, 480])
@pytest.mark.parametrize('kind', ['zero', 'signed_zero', 'subnormal', 'underflow',
                                 'bound', 'finite_bits', 'packet', 'tie'])
def test_neon_arithmetic_parity(sps, kind):
    if not NEON_TARGET:
        pytest.skip('NEON target required')
    rng = np.random.default_rng(8100)
    audio = rng.uniform(-1, 1, 12319).astype(np.float32)
    frequencies = (1400.125, 1600.375)
    if kind in ('zero', 'signed_zero'):
        audio[:] = 0
        if kind == 'signed_zero':
            audio[::2] = -0.
    elif kind == 'subnormal':
        audio = rng.integers(0, 0x800000, audio.size, np.uint32).view(np.float32)
        audio[::2] *= -1
    elif kind == 'underflow':
        audio *= np.float32(2**-65)
    elif kind == 'bound':
        audio = rng.choice(np.array([1e10, -1e10, np.nextafter(np.float32(1e10),
                           np.float32(0)), 1., -1., 0., -0.], np.float32), audio.size)
    elif kind == 'finite_bits':
        audio = rng.integers(0, 2**32, audio.size, np.uint32).view(np.float32)
        audio = np.nan_to_num(audio, nan=0., posinf=1e10, neginf=-1e10)
        np.clip(audio, -1e10, 1e10, out=audio)
    elif kind == 'packet':
        audio = pactor1.packet_signal(b'JOB8', baud=48000 // sps, amp=.8)
    elif kind == 'tie':
        frequencies = (1400.125, 1400.125)
    origin = -4093
    scalar = bank_for(audio, start=origin, frequencies=frequencies)
    neon = bank_for(audio, start=origin, frequencies=frequencies, split=127,
                    arithmetic_id='p1-f32-neon-h64-v1')
    for offset, length, pad in ((0, audio.size, False), (-13, audio.size + 29, True),
                                (4089, 1000, False)):
        a = scalar.series(sps, start=origin + offset, length=length, pad=pad)
        b = neon.series(sps, start=origin + offset, length=length, pad=pad)
        assert b.metadata['arithmetic_id'] == 'p1-f32-neon-h64-v1'
        arm_flushing = platform.machine().lower() == 'armv7l' and kind in (
            'subnormal', 'underflow', 'finite_bits')
        if not arm_flushing:
            for x, y in zip((a.sums, a.magnitudes, a.powers, a.env),
                            (b.sums, b.magnitudes, b.powers, b.env)):
                assert x.tobytes() == y.tobytes()
            for invert in (False, True):
                starts = np.arange(0, a.n - 7 * sps, 37)
                assert a.read(starts, sps, 1, invert).tobytes() == b.read(starts, sps, 1, invert).tobytes()
        np.testing.assert_array_equal(b.env, b.mark.astype(float) + b.space)
        assert np.isfinite(b.sums).all() and np.isfinite(b.magnitudes).all()
        if kind in ('zero', 'signed_zero', 'tie') and b.n > 7 * sps:
            assert not b.read(np.array([0]), sps, 1, False).any()
    if kind == 'bound':
        neon = rx.tone_bank(1, backend=rx.NATIVE_P1, allow_unadmitted=True,
                            arithmetic_id='p1-f32-neon-h64-v1')
        before = neon.support
        with pytest.raises(ValueError, match='abs <= 1e10'):
            neon.push(np.array([np.nextafter(np.float32(1e10), np.float32(np.inf))]))
        assert neon.support == before


@pytest.mark.skipif(not NEON_TARGET, reason='NEON target required')
def test_neon_subnormal_dc_and_gradual_sqrt():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    audio = np.full(1024, tiny, np.float32)
    a = bank_for(audio, frequencies=(0., 0.)).series(240)
    b = bank_for(audio, frequencies=(0., 0.), arithmetic_id='p1-f32-neon-h64-v1').series(240)
    assert np.all(a.sums.real == 240 * tiny)
    if platform.machine().lower() == 'armv7l':
        assert not b.sums.any()
    else:
        assert a.sums.tobytes() == b.sums.tobytes()
    assert not b.magnitudes.any() and not b.powers.any()
    audio[:] = np.float32(2**-75)
    a = bank_for(audio, frequencies=(0., 0.)).series(240)
    b = bank_for(audio, frequencies=(0., 0.), arithmetic_id='p1-f32-neon-h64-v1').series(240)
    assert np.all((a.powers > 0) & (a.powers < np.finfo(np.float32).tiny))
    if platform.machine().lower() == 'armv7l':
        assert not b.powers.any()
    else:
        assert a.magnitudes.tobytes() == b.magnitudes.tobytes()
        assert np.all(b.magnitudes > 0)


@pytest.mark.skipif(not NEON_TARGET, reason='NEON target required')
def test_neon_direct_ffi_rejects_wrong_identity():
    from hfmodem.core import _dsp

    bank = _dsp.RxP1Tones(0, 8, [(1400, 1), (1600, 1)], 'p1-f32-neon-h64-v1')
    owned = rx.owned_buffer(np.ones(8, np.float32), 8, backend=rx.NATIVE_P1,
                            allow_unadmitted=True)
    with pytest.raises(ValueError, match='identity mismatch'):
        bank.push(owned)
    assert bank.end == 0
