# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from unittest.mock import Mock

import numpy as np
import pytest

from hfmodem.core import rx_native as rx
from hfmodem.shrike import rxfront
from hfmodem.tests.native import receive_dsp


@pytest.fixture(autouse=True)
def receive_build():
    receive_dsp()
# 48-term dot products, 20 rotated blocks and three-term cancellation, plus
# rational sin/cos and reference FFT rounding: 128 eps times frame L1.
BIN_L1_BOUND = 128 * np.finfo(np.float64).eps


def bank_for(audio, *, start=0, split=None, **kwargs):
    bank = rx.hann_bank(len(audio), start=start, backend=rx.NATIVE_P1,
                        allow_unadmitted=True, **kwargs)
    split = len(audio) if split is None else split
    for offset in range(0, len(audio), split):
        bank.push(audio[offset:offset + split])
    return bank


def assert_reference(profile, audio):
    expected = rxfront._cs_profile(audio)
    count = 0 if len(audio) < 3840 else (len(audio) - 961) // 48 + 1
    assert profile.magnitudes.shape == (count, 45)
    assert all(v.shape == (count,) for v in profile.values)
    np.testing.assert_array_equal(profile.values[2], expected[2])
    np.testing.assert_array_equal(profile.frequencies, np.fft.rfftfreq(960, 1 / 48000)[7:52])
    np.testing.assert_array_equal(profile.starts, profile.metadata['support'][0] + np.arange(count) * 48)
    assert profile.metadata['support'][1] - profile.metadata['support'][0] == len(audio)
    assert profile.metadata['stage'] == 'RX_STAGE:p1.front_end:v1'
    assert profile.metadata['subtype'] == 'profile'
    assert profile.metadata['backend'] == rx.NATIVE_P1
    if not count:
        return
    frames = np.lib.stride_tricks.sliding_window_view(audio, 960)[::48][:count]
    magnitudes = np.abs(np.fft.rfft(frames * rxfront._window(960), axis=1))[:, 7:52]
    error = BIN_L1_BOUND * np.abs(frames.astype(np.float64)).sum(axis=1)
    assert np.all(np.abs(profile.magnitudes - magnitudes) <= error[:, None])
    floor = np.median(magnitudes, axis=1) + 1e-12
    assert np.all(floor > error)
    # Median and subset means are 1-Lipschitz in the maximum bin error;
    # propagate that frozen bin bound through division by the median floor.
    for actual, reference in zip(profile.values[:2], expected[:2]):
        bound = (error * (1 + np.abs(reference)) / (floor - error)
                 + 16 * np.finfo(np.float64).eps * np.abs(reference))
        assert np.all(np.abs(actual - reference) <= bound)


@pytest.mark.parametrize('residue', range(48))
def test_all_frame_residues(residue):
    audio = np.random.default_rng(9101).normal(0, .1, 8000).astype(np.float32)
    origin = -12347
    bank = bank_for(audio, start=origin)
    start = origin + residue
    profile = bank.profile(start=start, length=6000)
    assert_reference(profile, audio[residue:residue + 6000])
    assert profile.metadata['available'] == (origin, origin + len(audio))
    assert profile.metadata['padding'] == (0, 0)
    repeated = bank.profile(start=start, length=6000)
    assert repeated.metadata['computed_blocks'] == 0
    assert repeated.magnitudes.tobytes() == profile.magnitudes.tobytes()
    shifted = bank.profile(start=start + 1, length=6000)
    assert shifted.metadata['shared_blocks'] == 0
    assert_reference(shifted, audio[residue + 1:residue + 6001])


@pytest.mark.parametrize('length', [0, 1, 959, 960, 961, 3839, 3840, 3841,
                                    3887, 3888, 3889, 3935, 3936, 3937])
def test_length_edges(length):
    audio = np.random.default_rng(9102).normal(0, .1, max(length, 1)).astype(np.float32)
    bank = bank_for(audio)
    assert_reference(bank.profile(length=length), audio[:length])


@pytest.mark.parametrize('kind', ['silence', 'signed_zero', 'impulse', 'dc', 'clipped',
                                 'fractional', 'tone', 'wide', 'tiny', 'large'])
def test_conditioned_spectra(kind):
    n = 8000
    t = np.arange(n) / 48000
    audio = np.random.default_rng(9103).normal(0, .01, n)
    if kind in ('silence', 'signed_zero', 'impulse'):
        audio[:] = 0
        if kind == 'signed_zero':
            audio[::2] = -0.
        if kind == 'impulse':
            audio[np.arange(48) * 97] = 1
    elif kind == 'dc':
        audio[:] = 1
    elif kind == 'clipped':
        audio = np.sign(np.sin(2 * np.pi * 1400 * t))
    elif kind in ('fractional', 'tone', 'wide'):
        frequency = dict(fractional=1400.125, tone=1400, wide=2100)[kind]
        audio = np.sin(2 * np.pi * frequency * t)
    elif kind == 'tiny':
        audio *= 1e-37
    elif kind == 'large':
        audio *= 1e37
    audio = audio.astype(np.float32)
    assert_reference(bank_for(audio).profile(), audio)


def test_padding_truncation_and_new_support():
    audio = np.random.default_rng(9104).normal(0, .1, 12000).astype(np.float32)
    bank = rx.hann_bank(len(audio), start=-71, generation=19, backend=rx.NATIVE_P1,
                        allow_unadmitted=True)
    bank.push(audio[:6000])
    for offset, length in [(-113, 8000), (0, 5900), (5813, 6000), (-8000, 4000)]:
        begin = -71 + offset
        profile = bank.profile(start=begin, length=length, pad=True)
        padded = np.zeros(length, np.float32)
        lo, hi = max(0, offset), min(6000, offset + length)
        if hi > lo:
            padded[lo - offset:hi - offset] = audio[lo:hi]
        assert_reference(profile, padded)
        assert profile.metadata['padding'] == (min(length, max(0, -offset)),
                                               min(length, max(0, offset + length - 6000)))
    before = bank.profile(start=-71, length=9000, pad=True)
    bank.push(audio[6000:])
    after = bank.profile(start=-71, length=9000)
    assert after.metadata['computed_blocks'] > 0
    assert after.metadata['shared_blocks'] > 0
    assert before.magnitudes.tobytes() != after.magnitudes.tobytes()
    assert_reference(after, audio[:9000])
    bank.reset(start=-71, generation=20)
    replacement = audio[::-1].copy()
    bank.push(replacement)
    reset = bank.profile(length=9000)
    assert reset.metadata['generation_id'] == 20
    assert reset.metadata['shared_blocks'] == 0
    assert_reference(reset, replacement[:9000])


def test_continuous_history_and_overlaps_across_splits():
    audio = np.random.default_rng(9105).normal(0, .1, 16 * 48000).astype(np.float32)
    baseline = None
    overlap_bits = {}
    for split in (len(audio), 128, 4093):
        bank = bank_for(audio, start=-4097, split=split)
        profile = bank.profile()
        assert_reference(profile, audio)
        bits = tuple(v.tobytes() for v in (*profile.values, profile.magnitudes))
        if baseline is None:
            baseline = bits
        else:
            assert bits == baseline
        for offset, length in [(48, 60001), (4093, 120000), (len(audio) - 96001, 96000)]:
            overlap = bank.profile(start=-4097 + offset, length=length)
            assert_reference(overlap, audio[offset:offset + length])
            bits = tuple(v.tobytes() for v in (*overlap.values, overlap.magnitudes))
            if split == len(audio):
                overlap_bits[offset] = bits
            else:
                assert bits == overlap_bits[offset]
            if offset % 48 == 0:
                assert overlap.metadata['computed_blocks'] == 0
                first = offset // 48
                assert overlap.magnitudes.tobytes() == profile.magnitudes[first:first + len(overlap.starts)].tobytes()
        assert bank.allocated_bytes < 48 * 1024 * 1024


def test_selection_identity_and_rejected_reads(monkeypatch):
    load = Mock(side_effect=AssertionError('native import'))
    with monkeypatch.context() as patch:
        patch.setattr(rx, 'import_module', load)
        with pytest.raises(RuntimeError, match='experimental'):
            rx.hann_bank(10, backend=rx.PYTHON_REFERENCE, allow_unadmitted=True)
        with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError, match='experimental'):
            rx.hann_bank(10, backend=rx.NATIVE_P1)
        load.assert_not_called()
    with pytest.raises(ValueError, match='reserved'):
        rx.hann_bank(10, backend=rx.NATIVE_P1, allow_unadmitted=True, arithmetic_id='p1-f32-scalar-h32-v1')
    audio = np.zeros(6000, np.float32)
    bank = bank_for(audio)
    for kwargs in [dict(start=-1), dict(length=6001), dict(length=-1),
                   dict(start=2**63 - 1, length=6000, pad=True), dict(length=768001, pad=True)]:
        with pytest.raises((ValueError, OverflowError)):
            bank.profile(**kwargs)
    for x, start in [(audio[:1], 6001), (audio, 6000), (np.array([np.nan], np.float32), 6000)]:
        with pytest.raises(ValueError):
            bank.push(x, start=start)
        assert bank.support == (0, 6000)
    for identity in rx.ARITHMETIC_IDENTITIES:
        profile = bank_for(audio, arithmetic_id=identity).profile()
        assert profile.metadata['arithmetic_id'] == identity
        assert not profile.magnitudes.any()


def test_direct_ffi_identity_mismatch():
    from hfmodem.core import _dsp

    bank = _dsp.RxP1Hann(0, 6000, 0, 'p1-f32-neon-h64-v1')
    owned = rx.owned_buffer(np.ones(48, np.float32), 48, backend=rx.NATIVE_P1,
                            allow_unadmitted=True)
    with pytest.raises(ValueError, match='identity mismatch'):
        bank.push(owned)
    assert bank.end == 0


def test_hann_is_f64_independent_of_tone_arithmetic():
    audio = np.random.default_rng(9106).normal(0, .1, 6000).astype(np.float32)
    scalar = bank_for(audio).profile()
    neon = bank_for(audio, arithmetic_id='p1-f32-neon-h64-v1').profile()
    assert all(a.tobytes() == b.tobytes() for a, b in zip(scalar.values, neon.values))
    assert scalar.magnitudes.tobytes() == neon.magnitudes.tobytes()


def test_cached_and_unshared_cycles():
    audio = np.random.default_rng(9107).normal(0, .1, 120913).astype(np.float32)
    bank = bank_for(audio)
    first = bank.profile(length=60913)
    assert first.metadata['computed_blocks'] == 1269
    cycle = bank.profile(start=60000, length=60913)
    assert cycle.metadata['computed_blocks'] == 1250
    assert cycle.metadata['shared_blocks'] == 19
    fresh = bank_for(audio).profile(start=60000, length=60913)
    assert cycle.magnitudes.tobytes() == fresh.magnitudes.tobytes()
    assert_reference(cycle, audio[60000:])
