# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Preparation work is bounded by the packet, independently of wall time."""
from dataclasses import replace

import numpy as np
import pytest
import scipy.fft as spfft

from hfmodem.shrike import arq, p3acquire, p3frame, p3rx, placement, rx, rxfront
from hfmodem.tests.shrike.onair_support import _Session
from hfmodem.tests.shrike.p3_read_reference_1201 import sampled_baseband as _reference_sampled_baseband


def test_sl1_never_allocates_a_full_window_output(monkeypatch):
    audio = np.pad(placement.link_packet(1, b'fresh', 0x21), (7200, 4800))
    at = 7200 + (placement.protocol_config().pulse().size - 1) // 2 + p3frame.DATA_OFFSET * rxfront.SPS
    zeros = np.zeros
    allocations = []

    def counted(shape, *a, **kw):
        allocations.append(shape)
        return zeros(shape, *a, **kw)

    monkeypatch.setattr(np, 'zeros', counted)
    ev = rxfront.SyncedRx().sl1_packet_at(audio, at)
    assert ev is not None and ev.packet[1] == 0x21
    assert audio.size + rxfront._matched_filter().size - 1 not in allocations


@pytest.mark.parametrize('pattern', ['head', 'body', 'tail', 'duplicates', 'empty'])
def test_compact_samples_match_full_filter_and_reject_missing_indices(pattern):
    audio = np.random.default_rng(1201).normal(size=12000)
    n = audio.size + rxfront._matched_filter().size - 1
    idx = {'head': [0, 1, 240, 480], 'body': [5000, 5480, 5720],
           'tail': [audio.size - 1, audio.size, n - 1],
           'duplicates': [5000, 1, 5000, 480], 'empty': []}[pattern]
    idx = np.array(idx, dtype=int)
    tones = (12, 5)
    z = rxfront._compact_baseband(audio, tones, idx)
    for c in tones:
        assert z[c].size == n
        assert z[c].values.size == np.unique(idx).size
        np.testing.assert_allclose(z[c][idx], rx._baseband(audio, c, rxfront.FS,
                                   rx._pulse(rxfront.SPS))[idx], atol=2e-12, rtol=2e-11)
        for missing in (-1, 2, n, n + 1):
            with pytest.raises(IndexError, match='sample'):
                z[c][missing]


def _assert_grid_matches_full_filter(plan, bank, audio):
    fs = plan.fs
    for c in range(18):
        expected = rx._baseband(audio, c, fs, rx._pulse(fs // 100))
        idx = np.arange(plan.first, expected.size, plan.step)
        assert bank[c].size == expected.size
        np.testing.assert_allclose(bank[c][idx], expected[idx], atol=2e-12, rtol=2e-11)


def test_corrected_and_nominal_share_the_filter_spectrum(monkeypatch):
    audio = np.random.default_rng(1201).normal(size=48000)
    corrected = p3acquire.compensate(audio, -11.7)
    spectra = []
    fft = p3rx.fft

    def counted_fft(a, *args, **kw):
        assert kw.get('workers') == 1
        spectra.append(a.size)
        return fft(a, *args, **kw)

    p3rx._headed_spectrum.cache_clear()
    monkeypatch.setattr(p3rx, 'fft', counted_fft)
    plan = p3rx.HeadedPreparation(len(audio))
    banks = [plan.baseband(a) for a in (corrected, audio)]
    assert spectra == [rx._pulse(rxfront.SPS).size]
    for a, z in zip((corrected, audio), banks):
        _assert_grid_matches_full_filter(plan, z, a)
    assert not np.array_equal(banks[0][5].values, banks[1][5].values)


def test_prepared_bank_refuses_samples_off_its_grid():
    plan = p3rx.HeadedPreparation(12000)
    tone = plan.baseband(np.ones(12000))[5]
    on = plan.first + 7 * plan.step
    assert tone[on] == tone.values[7]
    for missing in (on - 1, on + 1, plan.first - plan.step, on + tone.size):
        with pytest.raises(IndexError, match='not prepared'):
            tone[missing]


def test_preparation_does_not_cache_a_mutable_source_or_decisions():
    audio = np.zeros(12000)
    plan = p3rx.HeadedPreparation(len(audio))
    first = plan.baseband(audio)
    audio[5000] = 1
    second = plan.baseband(audio)
    assert not np.array_equal(first[5].values, second[5].values)
    with pytest.raises(ValueError):
        plan.baseband(np.zeros(12001))
    with pytest.raises(ValueError):
        plan.baseband(np.zeros(11999))
    with pytest.raises(ValueError, match='sample rate'):
        p3rx.decode_headed(audio, 0, audio.size, fs=12000, preparation=plan)


@pytest.mark.parametrize('swapped', [False, True])
def test_compact_case0_softs_preserve_bits(swapped):
    header = p3frame.PacketHeader(0, 8, 0.0, carrier_swapped=swapped)
    path = p3rx.path_for(1, header)
    audio = np.random.default_rng(1120).normal(size=180000)
    at, delay, sps = 12000, rxfront.MATCHED_DELAY_N, rxfront.SPS
    idx = np.unique(np.add.outer(at + np.arange(-1, path.n_symbols) * sps + delay,
                                path.clock_offsets(sps)).ravel())
    compact = rxfront._compact_baseband(audio, path.tones, idx)
    dense = _reference_sampled_baseband(audio, path.tones, idx)
    kw = dict(delay=delay, path=path, order=header.tones(p3frame.VH_ORDER),
              lead=dict(zip(path.tones, path.clock_offsets(sps))))
    a = rx.case0_softs(compact, at - sps, **kw)
    b = rx.case0_softs(dense, at - sps, **kw)
    np.testing.assert_allclose(a, b, atol=2e-12, rtol=2e-11)
    np.testing.assert_array_equal(a >= 0, b >= 0)
    assert rx.decode_case0_softs(a, path) == rx.decode_case0_softs(b, path)


def test_read_ffts_ignore_ambient_worker_override(monkeypatch):
    workers, convolution_workers = [], []
    for name in ('rfft', 'irfft'):
        original = getattr(p3acquire, name)

        def counted(*a, _original=original, **kw):
            workers.append(kw.get('workers'))
            return _original(*a, **kw)

        monkeypatch.setattr(p3acquire, name, counted)
    convolve = rx.oaconvolve

    def counted_convolution(*a, **kw):
        convolution_workers.append(spfft.get_workers())
        return convolve(*a, **kw)

    monkeypatch.setattr(rx, 'oaconvolve', counted_convolution)
    with spfft.set_workers(2):
        audio = p3acquire.compensate(np.ones(12000), -11.7)
        rx._baseband(audio, 5, rxfront.FS, rx._pulse(rxfront.SPS))
    assert workers == [1, 1]
    assert convolution_workers == [1]


@pytest.mark.parametrize('fs,n', [(48000, 1), (48000, 137), (48000, 1860),
                                  (48000, 45974), (48000, 180000), (12000, 12001), (8000, 9001)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_prepared_filter_keeps_linear_convolution_edges(fs, n, dtype):
    audio = np.random.default_rng(1201).normal(size=n).astype(dtype)
    audio[0], audio[-1] = 1, -1
    plan = p3rx.HeadedPreparation(n, fs=fs)
    _assert_grid_matches_full_filter(plan, plan.baseband(audio), audio)


def test_sl1_work_does_not_grow_with_retained_history(monkeypatch):
    audio = np.random.default_rng(1201).normal(size=48000)
    prepare = rxfront._compact_baseband
    work = []

    def counted(a, tones, idx):
        z = prepare(a, tones, idx)
        assert all(isinstance(t, rxfront._SampledTone) for t in z.values())
        work.append((len(np.unique(idx)) * rxfront._matched_filter().size,
                     sum(t.values.size for t in z.values())))
        return z

    monkeypatch.setattr(rxfront, '_compact_baseband', counted)
    monkeypatch.setattr(p3rx, 'header_of', lambda *a, **kw: None)
    for prefix in (0, 180000):
        work.clear()
        assert rxfront.SyncedRx().sl1_packet_at(np.pad(audio, (prefix, 0)), 7200 + prefix) is None
        assert len(work) == 3  # header and two failed CRC arrangements
        if not prefix:
            first_work = work[:]
        else:
            assert work == first_work


@pytest.mark.parametrize('offset', [0, -11.7])
def test_session_preserves_both_hypotheses_and_memory_ownership(offset, monkeypatch):
    receiver = _Session(role=arq.IRS).rx
    receiver.p3_receive_offset_hz = offset
    audio = np.random.default_rng(1201).normal(size=12000)
    calls, plans, observations, cleared = [], [], [], []
    event = rxfront._packet_event(p3rx.P3Packet(1, 1, b'nominal', 7200, 1))
    monkeypatch.setattr(receiver.sync, 'packet', lambda *a, **kw: None)
    monkeypatch.setattr(receiver, '_p3_changeover_packet', lambda *a, **kw: None)
    monkeypatch.setattr(receiver, '_queue_p3_nominal_carrier', lambda *a: None)
    monkeypatch.setattr(receiver.sync, 'observe', observations.append)
    monkeypatch.setattr(receiver.p3_memory, 'clear', lambda: cleared.append(True))

    def decode(a, memory=None, *, preparation=None):
        calls.append((a, memory))
        plans.append(preparation)
        return event if offset and a is audio else None

    monkeypatch.setattr(rxfront, 'decode_expected_packet', decode)
    result = receiver._read_p3_packet(audio)
    assert len(calls) == (2 if offset else 1)
    assert calls[0][1] is receiver.p3_memory and plans[0] is not None
    if offset:
        assert plans[1] is plans[0]
        assert calls[1][0] is audio and calls[1][1] is None
        assert not np.array_equal(calls[0][0], audio)
        assert result == (event, 'scanned RX 0 Hz')
        assert observations == [event] and cleared == [True]
    else:
        assert result is None and not observations and not cleared
    receiver._read_p3_packet(audio)
    assert plans[-1] is not plans[0]


def test_paired_session_prepares_the_segment_once(monkeypatch):
    receiver = _Session(role=arq.IRS).rx
    receiver.p3_receive_offset_hz = -11.7
    audio = np.random.default_rng(1201).normal(size=12000)
    monkeypatch.setattr(receiver.sync, 'packet', lambda *a, **kw: None)
    monkeypatch.setattr(receiver, '_p3_changeover_packet', lambda *a, **kw: None)
    monkeypatch.setattr(p3rx, 'header_anchors', lambda *a, **kw: [])
    monkeypatch.setattr(p3rx, 'vh_anchors', lambda *a, **kw: [])
    sizes, prepare = [], p3rx.HeadedPreparation

    def counted(size, **kw):
        sizes.append(size)
        return prepare(size, **kw)

    monkeypatch.setattr(p3rx, 'HeadedPreparation', counted)
    assert receiver._read_p3_packet(audio) is None
    assert sizes == [len(audio)]


@pytest.mark.parametrize('swapped', [False, True])
@pytest.mark.parametrize('long_cycle', [False, True])
def test_compact_sl1_matches_parent_packets_trials_and_state(swapped, long_cycle, monkeypatch):
    audio = np.pad(placement.link_packet(1, b'fresh', 0x21,
                                        long_cycle=long_cycle, swapped=swapped), (7200, 4800))
    at = 7200 + (placement.protocol_config().pulse().size - 1) // 2 + p3frame.DATA_OFFSET * rxfront.SPS
    _assert_sl1_parent_parity(audio, at, long_cycle, monkeypatch)


def _assert_sl1_parent_parity(audio, at, long_cycle, monkeypatch):
    decode, trials = p3rx.decode_at, []

    def counted(a, row, sl, **kw):
        trials.append((row, sl))
        return decode(a, row, sl, **kw)

    monkeypatch.setattr(p3rx, 'decode_at', counted)
    actual_rx = rxfront.SyncedRx()
    actual = actual_rx.sl1_packet_at(audio, at, long_cycle=long_cycle)
    actual_trials = trials[:]
    trials.clear()
    monkeypatch.setattr(rxfront, '_compact_baseband', _reference_sampled_baseband)
    parent = rxfront.SyncedRx()
    expected = parent.sl1_packet_at(audio, at, long_cycle=long_cycle)
    assert actual is not None and expected is not None
    if actual is not None:
        assert actual.packet == expected.packet
        assert actual.start == expected.start
        assert actual.carrier_swapped == expected.carrier_swapped
        assert actual.cycle_long == expected.cycle_long
        assert actual.information == expected.information
    assert actual_trials == trials
    for key in ('packet_at', 'packet_level', 'misses', 'tracked'):
        assert getattr(actual_rx, key) == getattr(parent, key)
    if parent.rotation is None:
        assert actual_rx.rotation is None
    else:
        assert actual_rx.rotation == pytest.approx(parent.rotation, abs=1e-10)
    assert vars(actual_rx.memory) == vars(parent.memory)


def test_recorded_weak_and_displaced_headers_match_parent(monkeypatch):
    from hfmodem.tests.shrike.test_p3_long_prekey_1107 import ROWS, recorded
    for row in ROWS:
        if row['sl'] == 1:
            with monkeypatch.context() as patch:
                audio = p3acquire.compensate(recorded(row), row['offset_hz'])
                _assert_sl1_parent_parity(audio, row['row0'] - row['start'], True, patch)


@pytest.mark.parametrize('swapped', [False, True])
def test_prepared_broad_scan_matches_parent_packets_and_memory(swapped):
    audio = np.pad(placement.link_packet(2, b'prepared scan', 0x21, swapped=swapped), (4800, 4800))
    memory, parent_memory = p3rx.FieldMemory(), p3rx.FieldMemory()
    expected, expected_heads = p3rx.decode_headed(audio, 0, len(audio), memory=parent_memory)
    actual, heads = p3rx.decode_headed(audio, 0, len(audio), memory=memory,
                                     preparation=p3rx.HeadedPreparation(len(audio)))
    assert heads == expected_heads and actual.trials == expected.trials
    assert actual.packets and len(actual.packets) == len(expected.packets)
    for a, b in zip(actual.packets, expected.packets):
        assert replace(a, phase_rotation=0) == replace(b, phase_rotation=0)
        assert a.phase_rotation == pytest.approx(b.phase_rotation, abs=1e-10)
    assert vars(memory) == vars(parent_memory)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('sl', [2, 5])
def test_a_bad_sample_costs_no_more_than_itself(sl, bad):
    audio = np.pad(placement.link_packet(sl, b'one bad sample', 0x21), (4800, 4800))
    clean, _ = p3rx.decode_headed(audio, 0, len(audio))
    assert [p.sl for p in clean.packets] == [sl]
    # One before the packet, one where the level is read, one later in the field.
    field = clean.packets[0].start
    audio[1000] = audio[field + rxfront.FS // 5] = audio[len(audio) // 2] = bad
    read, _ = p3rx.decode_headed(audio, 0, len(audio))
    assert [replace(p, phase_rotation=0) for p in read.packets] == [
        replace(p, phase_rotation=0) for p in clean.packets]


def test_prepared_scan_keeps_failed_frame_memory_exactly_once(monkeypatch):
    audio = np.pad(placement.link_packet(2, b'failed copy', 0x21), (4800, 4800))
    monkeypatch.setattr(p3rx, 'decode_at', lambda *a, **kw: None)
    memory, parent_memory = p3rx.FieldMemory(), p3rx.FieldMemory()
    expected, expected_heads = p3rx.decode_headed(audio, 0, len(audio), memory=parent_memory)
    actual, heads = p3rx.decode_headed(audio, 0, len(audio), memory=memory,
                                     preparation=p3rx.HeadedPreparation(len(audio)))
    assert heads == expected_heads == 1
    assert actual.trials == expected.trials and actual.packets == expected.packets == []
    assert memory._key == parent_memory._key
    assert len(memory._copies) == len(parent_memory._copies) == 1
    for off in parent_memory._copies[0]:
        np.testing.assert_allclose(memory._copies[0][off], parent_memory._copies[0][off],
                                   atol=2e-12, rtol=2e-11)


@pytest.mark.parametrize('swapped', [False, True])
def test_compact_incomplete_packet_does_not_change_state(swapped, monkeypatch):
    audio = np.pad(placement.link_packet(1, b'fresh', 0x21, swapped=swapped), (7200, 4800))
    at = 7200 + (placement.protocol_config().pulse().size - 1) // 2 + p3frame.DATA_OFFSET * rxfront.SPS
    span = rxfront._packet_span(rxfront._frame_span(placement.SPEED_PATHS[1]))
    monkeypatch.setattr(rxfront, '_compact_baseband',
                        lambda *a: pytest.fail('incomplete packet sampled'))
    sync = rxfront.SyncedRx()
    assert sync.sl1_packet_at(audio[:at + span - 1], at) is None
    assert sync.packet_at is None and sync.packet_level is None and sync.tracked == 0


def test_compact_header_gathers_both_clocks_at_all_nine_positions():
    audio = np.random.default_rng(1201).normal(size=48000)
    home, sps = placement.SPEED_PATHS[1], rxfront.SPS
    starts = range(7200 - sps, 7200 + sps + 1, sps // 4)
    idx = np.arange(starts.start - p3frame.DATA_OFFSET * sps,
                    starts[-1] + 1, sps // 4) + rxfront.MATCHED_DELAY_N
    idx = np.unique(np.add.outer(idx, home.clock_offsets(sps)).ravel())
    compact = rxfront._compact_baseband(audio, home.tones, idx)
    dense = _reference_sampled_baseband(audio, home.tones, idx)
    for start in starts:
        a = p3rx.header_of(compact, [start], home)
        b = p3rx.header_of(dense, [start], home)
        assert a.at == b.at and a.vh == b.vh and a.carrier_swapped == b.carrier_swapped
        assert a.fit == pytest.approx(b.fit, abs=1e-10, rel=1e-10)
        assert abs(np.angle(np.exp(1j * (a.rot - b.rot)))) <= 1e-9
