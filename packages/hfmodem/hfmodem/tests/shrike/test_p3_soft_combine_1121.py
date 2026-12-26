# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 11-21's six held fields and WS8EOC 11-14 05:42's TX[47] leak."""
from hfmodem.tests.evidence import optional_path as evidence_path
import importlib.util
import json
import os
import re
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import arq, onair, p3frame, p3rx, placement, rx, rxfront
from hfmodem.tests import evidence
from hfmodem.tests.shrike.onair_support import _Session

ROOT = Path(__file__).resolve().parents[5]
EVIDENCE = evidence_path('data/evidence/f732a18f58b0e0c107dce433b6415ed7e324046096593effbd2391c38f728537')
ARMS = {
    '042144': 'onair-20261121T042144874851Z-acb708ee-6b20-4d5a-be8c-e6250346fb17',
    '044431': 'onair-20261121T044431002547Z-032e9331-b1cd-4b75-8fb3-d730a8133876',
    '054208': 'onair-20261114T054208304355Z-d1fcd58a-4e17-48aa-b72f-a9b292c0cd8e',
}
DATA = evidence.OPERATOR_DATA
FS, CYCLE = 48000, 180000
STALLS = [('042144', 217.10, 2, 2), ('042144', 258.35, 2, 3),
          ('042144', 318.35, 4, 0), ('042144', 352.10, 3, 2),
          ('042144', 412.10, 2, 2), ('044431', 362.69, 2, 3)]


def negative_control(monkeypatch):
    """The sized negative control's own search and store, from its evidence script.

    `data/evidence/dd5ace9e018dbd62336cbe039916ad7c817d0e9bc9934f70d67f3ff75544da88/` never ships, so a published tree skips naming the script; a
    development tree promises it, and there its absence fails.
    """
    script = evidence.own_code(EVIDENCE / 'negctl.py')
    if not script.is_file() and not evidence.private_source_tree(evidence.TREE, evidence.RECORD):
        pytest.skip(f'MISSING DISTRIBUTED EVIDENCE: {script} (working/ does not ship)')
    monkeypatch.syspath_prepend(str(script.parent))
    module_spec = importlib.util.spec_from_file_location('combine_negctl', script)
    control = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(control)
    return control


@lru_cache(maxsize=2)
def capture(arm):
    folder = DATA / 'captures' / ARMS[arm]
    meta = folder / 'stream.json'
    if not meta.exists():
        pytest.skip(f'capture absent: {ARMS[arm]} ({meta})')
    segments = json.loads(meta.read_text())['segment_artifacts'].values()
    parts = []
    for segment in sorted(segments, key=lambda s: s['start_stream_sample']):
        path = folder / segment['wav']
        if not path.exists() and not path.with_suffix('.flac').exists():
            pytest.skip(f'capture segment absent: {path}')
        rate, raw = wav._read_one(path)
        assert rate == FS
        raw = raw[:, 0] if raw.ndim > 1 else raw
        parts.append(raw.astype(np.float32) / (32768 if raw.dtype == np.int16 else 1))
    return np.concatenate(parts)


def projection(arm, seconds):
    anchors = [int(s.split(',')[0]) for s in (EVIDENCE / arm / 'anchors.txt').read_text().split()
               if s.endswith('long')]
    # The most recent decoded row before the stall is the live hold's clock.
    before = max(a for a in anchors if a < round((seconds - 1) * FS))
    return before + round((seconds * FS + FS // 4 - before) / CYCLE) * CYCLE


def recorded_tx(arm):
    rows = [json.loads(line)['ev'] for line in (EVIDENCE / arm / 'txev.jsonl').read_text().splitlines()]
    return [(e['ptt_start_sample'], e['audio_end_sample']) for e in rows
            if e.get('outcome') == 'sent' and e.get('ptt_start_sample') is not None
            and e.get('audio_end_sample') is not None]


@lru_cache(maxsize=2)
def recorded_rx_ends(arm):
    log = next((DATA / 'working' / ARMS[arm]).glob('pactor-*.log'), None)
    if log is None:
        pytest.skip(f'arm log absent: {ARMS[arm]}')
    return [int(at) for at in re.findall(r'\[p3 timing\].*?RX end (\d+)', log.read_text())]


def station(row, seq=2, *, level=2, long_cycle=True):
    s = _Session(role=arq.IRS)
    a, r = s.host.arq, s.rx
    a.speed_level = level
    a.cycle_long = long_cycle
    a._rx_seen, a._expected_seq = True, seq
    a.cfg.p3_soft_combine = os.environ.get('P3_COMBINE_RED') != '1'
    r._p3_cycle_n = CYCLE if long_cycle else 60000
    r._p3_row0 = r._p3_delivered_at = row - r._p3_cycle_n
    r._p3_clock_role = arq.IRS
    r._p3_span = rxfront._frame_span((placement.LONG_PATHS if long_cycle
                                    else placement.SPEED_PATHS)[level])
    # The recorded quiet holds retained their projection after losing header lock.
    r.sync.packet_level = None
    r._p3_offset_fixed = True
    return s


def hold(s, audio, row, *, ends=()):
    r = s.rx
    r.new_cycle()
    origin = row - 9000
    stop = row + rxfront._packet_span(r._p3_span) + 2400
    intervals = getattr(s.host.peer, 'p3_tx_intervals', ())
    previous = [end for _, end in intervals if end <= row]
    if previous:
        origin = max(previous)
    for start, end in intervals:
        if start > row:
            stop = min(stop, start)
    closed = [end for end in ends if row < end <= stop]
    if closed:
        stop = max(closed)
    window = audio[origin:stop]
    started = time.perf_counter()
    found = onair._scan_previous_window(r, window, origin, sending=False, flowing=False)
    if not found:
        r.combine_previous(window, origin, started)
    return s.packets


@pytest.mark.parametrize('arm,start,copies,seq', STALLS)
def test_recorded_stall_replays(arm, start, copies, seq):
    audio = capture(arm)
    row = projection(arm, start)
    s = station(row, seq)
    s.host.peer.p3_tx_intervals = recorded_tx(arm)
    s.rx.p3_receive_offset_hz = -32. if arm == '042144' else -17.
    for k in range(copies):
        hold(s, audio, row + k * CYCLE, ends=recorded_rx_ends(arm))
        if k < copies - 1:
            assert not s.packets, f'{arm} {start}: recovered before its confirming copy'
    assert len(s.packets) == 1, f'{arm} {start}: no field delivered after confirming copy {copies}'
    positive = [json.loads(line) for line in (EVIDENCE / 'negctl-1121/positive.jsonl').read_text().splitlines()]
    want = next(p['confirmed'][0]['info'] for p in positive
                if p['arm'].endswith(arm) and p['copies'][-1] == pytest.approx(start + (copies - 1) * 3.75))
    ev = s.packets[0]
    assert ev.combined and ev.packet[1] & 3 == seq
    assert ev.information.hex() == want
    assert s.rx._p3_row0 == row - CYCLE
    assert s.host.arq._expected_seq == (seq + 1) % 4


def test_field_change_under_unchanged_cs():
    audio = capture('044431')
    row = projection('044431', 358.94)
    s = station(row, 3)
    s.rx.p3_receive_offset_hz = -17.
    # 044431: 358.94 repeats 0x22, then 362.69 and 366.44 carry 0x23.
    for k in range(3):
        origin = row + k * CYCLE - 9000
        window = audio[origin:origin + 170000]
        s.rx.combine_previous(window, origin, time.perf_counter())
        if k < 2:
            assert not s.packets
            assert s.rx.p3_combine._copies
    assert [ev.packet[1] for ev in s.packets] == [0x23]


@pytest.mark.parametrize('margin', [False, True])
def test_prekey_keeps_failed_softs_and_only_tries_pinned_pair_with_margin(margin, monkeypatch):
    audio = capture('042144')
    row = projection('042144', 412.10)
    s = station(row)
    s.rx.p3_receive_offset_hz = -32.
    origin = row - 9000
    s.rx.combine_previous(audio[origin:origin + 170000], origin, time.perf_counter())
    assert len(s.rx.p3_combine._copies) == 1
    origin += CYCLE
    row += CYCLE
    window = audio[origin:origin + 170000]
    monkeypatch.setattr(s.rx, '_p3_acquisition_fits', lambda reserve: margin)
    monkeypatch.setattr(onair.time, 'perf_counter', lambda: 0.)
    monkeypatch.setattr(p3rx, 'header_of', lambda *a, **kw: p3frame.PacketHeader(
        0, 10, 0., carrier_swapped=True))
    def combine(_audio, _at, header, pin, cells):
        return s.rx.combine_previous(window, origin, 0., target=row,
                                      header=header, prekey_pin=pin, seed_cells=cells)
    event = s.rx.sync.sl2_packet_at(s.rx._corrected(window), row - origin,
                                   long_cycle=True, combine=combine)
    if margin:
        assert event is not None and event.combined and event.packet[1] == 0x22
        assert s.rx.p3_combine.trials == 1
    else:
        assert event is None and len(s.rx.p3_combine._copies) == 2
        assert set(s.rx.p3_combine._copies[-1].cells) == {(0, False), (0, True)}
        assert not s.rx.p3_combine._copies[-1].complete


def fake_cells(value=1.):
    return {(d, sw): np.array([value + d / 1000, value * sw], np.float32)
            for d in p3rx.STORE_SHIFTS for sw in (False, True)}


def test_deferred_store_fills_prekey_shifts_missing_tail():
    s = station(10000)
    r = s.rx
    r._p3_memory_epoch()
    path = placement.LONG_PATHS[2]
    r.p3_combine.store({(d, sw): None for d in (-60, 0, 60) for sw in (False, True)},
                      path, 1, 10000, complete=False)
    r.combine_previous(np.zeros(180000), 0, time.perf_counter(), target=10000)
    copy, = r.p3_combine._copies
    assert copy.complete and len(copy.cells) == 18
    assert all(c is not None for c in copy.cells.values())


def fill(memory, count=3, path=None):
    path = path or placement.LONG_PATHS[2]
    for k in range(count):
        memory.store(fake_cells(10 ** k), path, k, 10000 + k * CYCLE)
    return path


def test_duplicate_sum_keeps_only_its_newest_copy(monkeypatch):
    s = station(10000, 3)
    path = fill(s.rx.p3_combine)
    field = bytes(path.crc_bytes - 3) + b'\x22\0\0'
    monkeypatch.setattr(placement, 'deinterleave', lambda c, p: c)
    monkeypatch.setattr(rx, 'decode_frame_softs', lambda *a: (field, True))
    assert s.rx.p3_combine.search(path, float('inf'), clock=time.perf_counter) is None
    assert [c.cycle for c in s.rx.p3_combine._copies] == [2]
    assert not s.packets


@pytest.mark.parametrize('seq,gap,requested,changeover,want', [
    (2, 'hold', None, False, 'accept'), (1, 'hold', None, False, 'duplicate'),
    (0, 'accept', None, True, 'reject'), (3, 'hold', 3, True, 'reject'),
    (3, 'accept', None, False, 'reject'), (3, 'accept', 3, False, 'accept'),
    (3, 'accept', None, True, 'accept')])
def test_combined_counter_filter(seq, gap, requested, changeover, want):
    s = station(10000)
    a = s.host.arq
    a.cfg.p3_counter_gap, a._gap_requested = gap, requested
    path = placement.LONG_PATHS[2]
    field = bytes(path.crc_bytes - 3) + bytes([seq | (0x40 if changeover else 0), 0, 0])
    assert s.rx._p3_combined_counter(field, path) == want


@pytest.mark.parametrize('change', ['cs', 'cs3', 'cs4', 'cs5', 'cs6',
                                   'level', 'length', 'role', 'link', 'loss', 'step', 'back'])
def test_epoch_never_sums_across_change(change):
    from hfmodem.tests.shrike.test_p3_reply_placement import irs_grid
    s = station(10000)
    r, a = s.rx, s.host.arq
    grid = irs_grid()
    grid.sessrx = r
    s.host.peer.raster = grid
    r._p3_memory_epoch()
    fill(r.p3_combine)
    if change.startswith('cs'):
        word = {'cs': arq.CS_REQUEST, 'cs3': arq.CS_BREAKIN,
                'cs4': arq.CS_SPEED_UP, 'cs5': arq.CS_NAK,
                'cs6': arq.CS_CYCLE_TOG}[change]
        a.on_cs_emitted(word)
    elif change == 'level':
        a.speed_level = 3
    elif change == 'length':
        a.cycle_long = False
    elif change == 'role':
        a.role = arq.ISS
    elif change == 'link':
        a._link_generation += 1
    elif change == 'loss':
        grid.note_capture_loss(493, at=10000)
    elif change == 'step':
        grid.note_capture_step(168, at=10000)
    else:
        grid._move_indices(-60000)
    r._p3_memory_epoch()
    assert not r.p3_combine._copies and not r.p3_combine._pending


@pytest.mark.parametrize('breakin', [False, True])
def test_single_delivery_and_acquired_changeover_retire_memory(breakin):
    s = station(10000)
    fill(s.rx.p3_combine)
    ev = rxfront.Event(10000 / FS, 'packet', '', protocol='PACTOR-3',
                       packet=(2, 0x22, b'held', True), start=10000,
                       cycle_long=True, breakin=breakin)
    assert s.rx._note_p3_frame(ev, 10000)
    assert not s.rx.p3_combine._copies and not s.rx.p3_combine._pending


def test_combined_delivery_does_not_move_timing_and_repeat_is_not_stored(monkeypatch):
    s = station(10000)
    r, peer = s.rx, s.host.peer
    grid = (r._p3_row0, r._p3_cycle_n, r._p3_span)
    def forbidden(*a, **kw):
        pytest.fail('combined field moved timing')
    peer.raster = SimpleNamespace(note_p3_packet=forbidden)
    peer.timing_trial = SimpleNamespace(packet=forbidden)
    peer.reconcile_p3_cycle = forbidden
    ev = rxfront.Event(10000 / FS, 'packet', '', protocol='PACTOR-3',
                       packet=(2, 0x22, b'held', True), start=10000,
                       cycle_long=True, combined=True)
    fill(r.p3_combine)
    assert r._note_p3_frame(ev, 10000)
    r._deliver_frame(ev)
    assert (r._p3_row0, r._p3_cycle_n, r._p3_span) == grid
    assert len(s.packets) == 1 and not r.p3_combine._copies
    assert not r._note_p3_frame(ev, 10060)
    assert r._p3_combine_slot(10000, 0, 200000) is None


def test_next_physical_repeat_after_recovery_is_an_arq_duplicate(monkeypatch):
    s = station(10000)
    delivered = []
    monkeypatch.setattr(s.host, 'deliver', delivered.append)
    ev = rxfront.Event(10000 / FS, 'packet', '', protocol='PACTOR-3',
                       packet=(2, 0x22, b'held', True), start=10000,
                       cycle_long=True, combined=True)
    assert s.rx._note_p3_frame(ev, 10000)
    s.rx._deliver_frame(ev)
    accepted = s.host.arq._expected_seq
    once = list(delivered)
    assert once == [b'held']
    s.rx.new_cycle()
    single = replace(ev, start=190000, t=190000 / FS, combined=False)
    assert s.rx._note_p3_frame(single, 190000)
    s.rx._deliver_frame(single)
    assert s.host.arq._expected_seq == accepted == 3
    assert delivered == once
    assert s.rx._p3_combine_slot(190000, 0, 400000) is None
    assert not s.rx.p3_combine._copies


def test_recorded_self_tx_never_enters_store_or_delivery():
    audio = capture('054208')
    row = 6365896
    origin = row - 9000
    segment = audio[origin:row + 160000]
    # WS8EOC 11-14 05:42, TX[47], log L998; negctl shard 91 set 77.
    log = next((DATA / 'working' / ARMS['054208']).glob('pactor-*.log'), None)
    if log is None:
        pytest.skip(f'arm log absent: {ARMS["054208"]}')
    lines = log.read_text().splitlines()
    assert any('TX[47]' in line for line in lines)
    events = [json.loads(line[9:]) for line in lines if line.startswith('tx_event ')]
    own = next(e for e in events if e.get('tx_id') == 47 and e.get('outcome') == 'sent')
    tx_start, tx_end = own['ptt_start_sample'], own['audio_end_sample']
    cells, path = rxfront.projected_cells(segment, row - origin, 2, True)
    found = None
    for d in (-240, -180):
        for sw in (False, True):
            field, ok = rx.decode_frame_softs(placement.deinterleave(cells[d, sw], path), path)
            if ok:
                found = p3rx.packet_of(field, path, row + d)
                break
    assert found is not None, 'TX[47] leaked field must decode alone'
    assert found.info.hex().startswith('b78e6bfa2951d965')
    s = station(row, found.status & 3)
    width = rxfront._packet_span(rxfront._frame_span(path))
    assert (min(row + width, tx_end) - max(row, tx_start)) / width >= .97
    s.host.peer.p3_tx_intervals = [(tx_start, tx_end)]
    assert s.rx.combine_previous(segment, origin, time.perf_counter()) is None
    assert not s.rx.p3_combine._copies
    # A held copy one cycle earlier is never summed with it either.
    s.rx._p3_memory_epoch()
    s.rx.p3_combine.store(cells, path, 0, row - CYCLE)
    assert s.rx.combine_previous(segment, origin, time.perf_counter()) is None
    assert [c.cycle for c in s.rx.p3_combine._copies] == [0] and not s.packets


def test_keyed_sample_in_sparse_window_margin_prevents_storage():
    row = 200000
    s = station(row)
    edge = row - p3frame.DATA_OFFSET * rxfront.SPS - 1900
    s.host.peer.p3_tx_intervals = [(edge, edge + 1)]
    assert s.rx.combine_previous(np.zeros(2 * row), 0, time.perf_counter(), target=row) is None
    assert not s.rx.p3_combine._copies


@pytest.mark.parametrize('level', [2, 3])
@pytest.mark.parametrize('confirmation', ['none', 'shift', 'skip', 'unconfirmed'])
def test_live_search_matches_sized_negative_control(level, confirmation, monkeypatch):
    control = negative_control(monkeypatch)
    memory = p3rx.ProjectedMemory()
    path = fill(memory, path=placement.LONG_PATHS[level])
    trace = []
    monkeypatch.setattr(placement, 'deinterleave', lambda c, p: c)
    field = bytes(path.crc_bytes - 3) + b'\x22\0\0'
    def decode(c, p):
        trace.append(c.copy())
        good = confirmation != 'none' and np.allclose(c, [111, 101])
        good |= confirmation == 'shift' and np.allclose(c, [110.82, 101])
        good |= confirmation == 'skip' and np.allclose(c, [101, 101])
        return field, good
    monkeypatch.setattr(rx, 'decode_frame_softs', decode)
    control.evaluate([(c.cells, {}) for c in memory._copies], False, level, lambda _: 'false')
    expected = trace[:]
    trace.clear()
    memory.search(path, float('inf'), clock=time.perf_counter, prekey_pin=True)
    packet = memory.search(path, float('inf'), clock=time.perf_counter)
    assert (packet is not None) == (confirmation in ('shift', 'skip'))
    assert len(trace) == len(expected)
    if confirmation == 'none':
        assert len(trace) == 29
    np.testing.assert_array_equal(trace, expected)


def test_budget_resumes_untried_hypothesis_before_new_pair(monkeypatch):
    memory = p3rx.ProjectedMemory()
    path = fill(memory, 2)
    now, trace = [0.], []
    monkeypatch.setattr(placement, 'deinterleave', lambda c, p: c)
    def decode(c, p):
        trace.append(float(c[0]))
        now[0] += .040
        return b'', False
    monkeypatch.setattr(rx, 'decode_frame_softs', decode)
    assert memory.search(path, .100, clock=lambda: now[0]) is None
    assert memory.cut and memory.trials == 3
    pending = memory._pending[0]
    memory.store(fake_cells(100), path, 2, 10000 + 2 * CYCLE)
    assert memory._pending[0] is pending
    memory.search(path, 2., clock=lambda: now[0])
    memory.search(path, 4., clock=lambda: now[0])
    assert len(trace) == 42


def test_confirmation_finishing_after_budget_waits_for_next_cycle(monkeypatch):
    memory = p3rx.ProjectedMemory()
    path = fill(memory, 2)
    now, calls = [0.], []
    field = bytes(path.crc_bytes - 3) + b'\x22\0\0'
    monkeypatch.setattr(placement, 'deinterleave', lambda c, p: c)
    def decode(c, p):
        now[0] += .040
        calls.append(1)
        return field, True
    monkeypatch.setattr(rx, 'decode_frame_softs', decode)
    assert memory.search(path, .050, clock=lambda: now[0]) is None
    assert memory.cut and memory._pending[0].confirmed
    packet = memory.search(path, 1., clock=lambda: now[0])
    assert packet is not None and packet.combined and len(calls) == 2


@pytest.mark.parametrize('path', [placement.LONG_PATHS[n] for n in (1, 4, 5, 6)]
                         + [placement.SPEED_PATHS[n] for n in (1, 2, 3, 4)])
def test_projected_scope_excludes_uncontrolled_levels(path):
    memory = p3rx.ProjectedMemory()
    fill(memory, 2)
    memory.store(fake_cells(), path, 2, 10000 + 2 * CYCLE)
    assert not memory._copies


def test_four_copy_bound_and_missing_cycle_retires_search():
    memory = p3rx.ProjectedMemory()
    path = fill(memory, 6)
    assert [c.cycle for c in memory._copies] == [2, 3, 4, 5]
    memory.search(path, 0., clock=lambda: 0.)
    assert memory._pending
    memory.store(fake_cells(), path, 7, 10000 + 7 * CYCLE)
    assert [c.cycle for c in memory._copies] == [7]
    assert not memory._pending


@pytest.mark.parametrize('level', [2, 3])
def test_sparse_store_is_the_measured_float32_store(level, monkeypatch):
    control = negative_control(monkeypatch)
    path = placement.LONG_PATHS[level]
    wave = placement.data_packet(b'test' + bytes(path.crc_bytes - 7) + b'\x22', path)
    audio = np.pad(wave, (2400, 2400))
    got, _ = rxfront.projected_cells(audio, 7600, level, True)
    want = control.store(audio, 7600, level)
    assert set(got) == set(want)
    for key, value in got.items():
        assert value.dtype == np.float32
        np.testing.assert_array_equal(value, want[key])
    memory = p3rx.ProjectedMemory()
    for k in range(5):
        memory.store(got, path, k, 7600 + k * CYCLE)
    assert sum(c.nbytes for copy in memory._copies for c in copy.cells.values()) <= 1.3 * 1024**2


@pytest.mark.parametrize('level,snr', [(2, -15.), (3, -10.)])
def test_rendered_weak_pair_recovers_at_each_admitted_level(level, snr):
    path = placement.LONG_PATHS[level]
    rng = np.random.default_rng(1121)
    info = rng.integers(0, 256, path.crc_bytes - 3, dtype=np.uint8).tobytes() + b'\x22'
    s = station(7600, level=level)
    for k in range(2):
        wave = placement.data_packet(info, path, swapped=bool(k))
        audio = np.pad(wave, (2400, 2400))
        sigma = np.sqrt(np.mean(wave**2)) / 10**(snr / 20)
        audio += np.random.default_rng(112100 + k).normal(0, sigma, audio.size)
        cells, _ = rxfront.projected_cells(audio, 7600, level, True)
        assert all(not rx.decode_frame_softs(placement.deinterleave(cells[0, sw], path), path)[1]
                   for sw in (False, True))
        s.rx.combine_previous(audio, k * CYCLE, time.perf_counter(), target=7600 + k * CYCLE)
    assert len(s.packets) == 1 and s.packets[0].information == info


def test_other_cycle_geometry_retires_held_copies_instead_of_raising():
    memory = p3rx.ProjectedMemory()
    path = placement.LONG_PATHS[2]
    long_cells = {key: np.ones(path.n_buf) for key in fake_cells()}
    short_cells = {key: np.ones(placement.SPEED_PATHS[2].n_buf) for key in fake_cells()}
    for k in range(2):
        memory.store(long_cells, path, k, 10000 + k * CYCLE)
    memory.store(short_cells, path, 2, 10000 + 2 * CYCLE, complete=False)
    assert [c.cycle for c in memory._copies] == [2]
    memory.store(long_cells, path, 3, 10000 + 3 * CYCLE)
    assert [c.cycle for c in memory._copies] == [3]
    assert memory.search(path, float('inf'), clock=time.perf_counter) is None


@pytest.mark.parametrize('grid_long', [True, False])
def test_pending_cs6_read_never_enters_the_other_cycles_store(grid_long):
    row = 200000
    s = station(row, long_cycle=grid_long)
    r = s.rx
    r._p3_memory_epoch()
    if grid_long:
        fill(r.p3_combine, 2)
    seed = {(0, sw): np.ones(placement.SPEED_PATHS[2].n_buf) for sw in (False, True)}
    held = [(c.cycle, c.cells) for c in r.p3_combine._copies]
    assert r.combine_previous(np.zeros(2 * row), 0, 0., prekey_pin=True, target=row,
                              seed_cells=seed, long_cycle=not grid_long) is None
    assert [(c.cycle, c.cells) for c in r.p3_combine._copies] == held


def test_short_cycle_is_never_held():
    row = 200000
    s = station(row, long_cycle=False)
    assert s.rx.combine_previous(np.zeros(2 * row), 0, 0., target=row) is None
    assert not s.rx.p3_combine._copies


def test_prekey_sl2_seed_leaves_held_sl3_copies(monkeypatch):
    row = 200000
    s = station(row, level=3)
    r = s.rx
    r._p3_memory_epoch()
    fill(r.p3_combine, 2, path=placement.LONG_PATHS[3])
    monkeypatch.setattr(r, '_p3_acquisition_fits', lambda reserve: True)
    seed = {(0, sw): np.ones(placement.LONG_PATHS[2].n_buf) for sw in (False, True)}
    assert r.combine_previous(np.zeros(2 * row), 0, 0., prekey_pin=True, target=row,
                              seed_cells=seed, long_cycle=True) is None
    assert [c.cycle for c in r.p3_combine._copies] == [0, 1]
    assert r.p3_combine._key == (3, placement.LONG_PATHS[3].n_symbols)


def test_projection_reads_at_the_controls_rotation(monkeypatch):
    row = 200000
    s = station(row)
    s.rx.sync.rotation = 2.
    seen = []
    def spy(audio, at, level, long_cycle, rotation=0.0, **kwargs):
        seen.append(rotation)
        return {}, placement.LONG_PATHS[level]
    monkeypatch.setattr(rxfront, 'projected_cells', spy)
    s.rx.combine_previous(np.zeros(2 * row), 0, 0., target=row)
    assert seen == [0.0]


def test_repeated_cs_keeps_held_copies_and_a_different_cs_retires_them():
    s = station(10000)
    r, a = s.rx, s.host.arq
    a.on_cs_emitted(arq.CS_REQUEST)
    r._p3_memory_epoch()
    fill(r.p3_combine)
    a.on_cs_emitted(arq.CS_REQUEST)
    r._p3_memory_epoch()
    assert len(r.p3_combine._copies) == 3
    a.on_cs_emitted(arq.CS_ACK)
    r._p3_memory_epoch()
    assert not r.p3_combine._copies


def rendered_pair(level, snr, row):
    path = placement.LONG_PATHS[level]
    rng = np.random.default_rng(1121)
    info = rng.integers(0, 256, path.crc_bytes - 3, dtype=np.uint8).tobytes() + b'\x22'
    copies = []
    for k in range(2):
        wave = placement.data_packet(info, path, swapped=bool(k))
        audio = np.pad(wave, (row - 5200, 2400))
        sigma = np.sqrt(np.mean(wave**2)) / 10**(snr / 20)
        copies.append(audio + np.random.default_rng(112100 + k).normal(0, sigma, audio.size))
    return info, path, copies


@pytest.mark.parametrize('delta', [7, 30])
def test_off_grid_anchored_header_combines_as_trunk(delta):
    row = 7600
    info, path, copies = rendered_pair(2, -15., row)
    s = station(row + delta)
    r = s.rx
    got = []
    for k, audio in enumerate(copies):
        cells, _ = rxfront.projected_cells(audio, row, 2, True, shifts=(-60, 0, 60))
        anchored = p3rx.path_for(2, p3frame.PacketHeader(0, 2 | 8, 0., carrier_swapped=bool(k)))
        assert not rx.decode_frame_softs(
            placement.deinterleave(cells[0, bool(k)], anchored), anchored)[1]
        got.append(r.p3_memory.add({d: cells[d, bool(k)] for d in (-60, 0, 60)}, anchored))
    assert got[0] is None
    assert got[1] is not None and bytes(got[1][:path.crc_bytes - 2]) == info
    assert not r.p3_combine._copies


def test_settle_overlap_delivers_single_copy_and_stays_out_of_the_store():
    row = 200000
    path = placement.LONG_PATHS[2]
    info, _, (audio, _) = rendered_pair(2, 10., row)
    span = rxfront._packet_span(rxfront._frame_span(path))
    # PTT up 0.12 s before the peer's packet ends; our audio follows a 0.145 s settle.
    ptt = row + span - round(.12 * FS)
    keyed = [(ptt, ptt + round(.145 * FS) + 3 * FS)]
    origin = row - 9000
    window = audio[origin:row + span + 2400]
    s = station(row)
    s.host.peer.p3_tx_intervals = keyed
    assert onair._scan_previous_window(s.rx, window, origin, sending=False, flowing=False)
    assert len(s.packets) == 1 and not s.packets[0].combined
    assert s.packets[0].information == info
    s = station(row)
    s.host.peer.p3_tx_intervals = keyed
    assert s.rx.combine_previous(window, origin, time.perf_counter()) is None
    assert not s.rx.p3_combine._copies


def test_recorded_prekey_pair_recovers_through_the_live_reader(monkeypatch):
    audio = capture('042144')
    row = projection('042144', 412.10)
    s = station(row)
    r = s.rx
    r.p3_receive_offset_hz = -32.
    s.host.peer.p3_tx_intervals = recorded_tx('042144')
    hold(s, audio, row, ends=recorded_rx_ends('042144'))
    assert len(r.p3_combine._copies) == 1 and not s.packets
    row += CYCLE
    r.new_cycle()
    origin = max(end for _, end in recorded_tx('042144') if end <= row)
    window = audio[origin:row + rxfront._packet_span(r._p3_span) + 2400]
    r._scan_origin, r._tracked_only = origin, True
    r.sync.packet_level = 2
    monkeypatch.setattr(r, '_p3_acquisition_fits', lambda reserve: True)
    monkeypatch.setattr(onair.time, 'perf_counter', lambda: 0.)
    transforms = []
    compensate = onair.p3acquire.compensate
    monkeypatch.setattr(onair.p3acquire, 'compensate',
                        lambda audio, hz: transforms.append(audio.size) or compensate(audio, hz))
    got = r._p3_packet(window)
    assert got is not None
    ev, how = got
    assert how == 'SL2 pre-key' and ev.combined and ev.packet[1] == 0x22
    assert origin + ev.start == row
    # One transform before the key, and its cache entry stands for the SL1 read.
    assert transforms == [window.size]
    assert r._p3_corrected[0][:2] == (window.ctypes.data, window.size)


def test_prekey_projects_nothing_without_a_held_copy(monkeypatch):
    row = 200000
    s = station(row)
    r = s.rx
    monkeypatch.setattr(r, '_p3_acquisition_fits', lambda reserve: True)
    monkeypatch.setattr(rxfront, 'projected_cells',
                        lambda *a, **kw: pytest.fail('pre-key projection with nothing to pair'))
    seed = {(0, sw): np.ones(placement.LONG_PATHS[2].n_buf) for sw in (False, True)}
    assert r.combine_previous(np.zeros(2 * row), 0, 0., prekey_pin=True, target=row,
                              seed_cells=seed, long_cycle=True) is None
    assert not r.p3_combine._copies and not r._p3_prekey_pairs(row)
