# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 12-04: native availability alone does not prove a reader's budget.

The flight loaded the in-place debug adapter, SHA256 b48c5652ae233347d3228cf5a53aa51ce27251226c729700c126e758d46483df.
Its generic sampled FIR runs in that adapter, despite the engine's dev opt-level.
These are recorded long-cycle decision windows, through SessionRx, ARQ and
RadioTx, with only the converter and rig replaced by the existing sample bench.
"""
import time

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import arq, onair, p3_native, placement, rxfront, spec
from hfmodem.tests import evidence
from hfmodem.tests.timing import within
from hfmodem.tests.shrike.onair_support import _CallbackBench, _Rig, _Seam, _Session


CAPTURE = ('onair-20261204T045807147608Z-69cb4c78-d166-42b6-854c-7c7b3b80d559')
FS = onair.FS


def recorded(start, end):
    cap = evidence.OPERATOR_DATA / 'captures' / CAPTURE
    evidence.require_input(cap / 'stream.json')
    return wav.read(cap / 'stream.wav', start=start, stop=end).astype(np.float32)


def station(tmp_path, *, sending, end, key, slot):
    s = _Session(role=arq.ISS if sending else arq.IRS)
    a = s.host.arq
    a._cycle_long = True
    a.cfg.speed_up = 'hold'
    tx = onair.RadioTx(rig=_Rig(), transmit=True, outdir=tmp_path,
                       settle=.04, record_audio=False)
    tx.attach(s.host)
    s.host.peer, tx.sessrx = tx, s.rx
    tx.p3_follow_offset = 'all'
    tx.p3_control_waveform = 'current'
    g = onair._MasterGrid(key - slot * 60000, 60000, 1920,
                          packet_n=46080, cs_n=5760, d_max_n=6240)
    g.protocol, g.sending = spec.Protocol.PACTOR3, sending
    g.regear(True)
    live = _CallbackBench(seconds=0, holdback=916, lat_in=788)
    live.limit = 1 << 40
    live._lat = 1268
    live.tx_latency_n = live.geometry_n = 960
    live.now, live.pos = end + live.lat_in, end
    tx.live = live
    tx.aim(g, slot)
    return s, tx, g, live


def long_packet_reply(tmp_path, audio, *, include_render=False):
    # Hold 20: CS1 for the decoded 36-byte SL1 repeat, before slot 49.
    origin, end, row, key, slot = 2803470, 2967816, 2813526, 2971780, 49
    s, tx, g, live = station(tmp_path, sending=False, end=end, key=key, slot=slot)
    a, r = s.host.arq, s.rx
    a._rx_seen, a._expected_seq, a._p3_rx_sl = True, 2, 1
    r._p3_row0 = r._p3_delivered_at = row - 180000
    r._p3_cycle_n, r._p3_clock_role = 180000, arq.IRS
    r._p3_span = rxfront._frame_span(placement.LONG_PATHS[1])
    r.sync.packet_level = 1
    r.p3_receive_offset_hz, r._p3_offset_convention_hz = -12.4, -12.5
    tx.defer_p3_cs = True
    with onair._receive_gc():
        started = time.perf_counter()
        onair._scan_frame(r, audio, origin, tracked_only=True)
        decoded = time.perf_counter() - started
        live.spend(round(decoded * FS))
        assert tx._pending_p3_cs == arq.CS_ACK
        started = time.perf_counter()
        tx.emit_pending_cs()
        rendered = time.perf_counter() - started
    assert [ev.packet for ev in s.packets] == [
        (1, 0x22, b'th K4MSU (EM56UO)\r[WL2K-5.0-B2FWIHJM', True)]
    assert tx.slots_used == [slot]
    assert tx._p3_emitted_cs == arq.CS_ACK and not tx.refused
    return decoded + rendered if include_render else decoded


@pytest.mark.wall_clock
def test_recorded_long_sl1_decision_fits_its_production_reserve(tmp_path):
    assert p3_native.available('p3_sampled'), 'build the native adapter first'
    audio = recorded(2803470, 2967816)
    long_packet_reply(tmp_path, audio)  # cold process setup is outside the budget
    costs = [long_packet_reply(tmp_path, audio) for _ in range(5)]
    within(max(costs), 'recorded long SL1 decision',
           at_most=onair._SessionRx.P3_SL1_RESERVE_S[True])


def long_repeat(tmp_path, audio):
    # Hold 74: the recorded CS2 repeats seq=2. Its next long packet was
    # prepared after our preceding carrier, as in the production driver.
    origin, end, at, key, slot = 14020088, 14038400, 14027028, 14040590, 233
    s, tx, g, live = station(tmp_path, sending=True, end=end, key=key, slot=slot)
    s.host.peer = _Seam()
    a = s.host.arq
    a._next_seq = 2
    a.on_host_data(bytes(range(256)) * 4)
    a._start_next_packet()
    s.host.peer = tx
    r = s.rx
    r._p3_answer_at = at - 180000
    r.p3_receive_offset_hz, r._p3_offset_convention_hz = -12., -12.5
    pkt = a._inflight
    tx._prerender_p3('long', 1, pkt.payload, pkt.status, g.shift(slot))
    r.new_cycle()
    costs = []
    emit = tx._tx

    def charged(*args, **kwargs):
        costs.append(time.perf_counter() - started)
        live.spend(round(costs[-1] * FS))
        return emit(*args, **kwargs)

    tx._tx = charged
    with onair._receive_gc():
        started = time.perf_counter()
        r.control_signal(audio, origin, at)
    assert [(e.kind, e.cs, e.start) for e in s.events] == [('cs', 1, 6940)]
    assert tx.slots_used == [slot] and not tx.refused
    assert a._inflight is pkt and pkt.status == 0x22
    return costs[0]


@pytest.mark.wall_clock
def test_recorded_control_to_long_render_fits_tracked_reserve(tmp_path):
    assert p3_native.available('p3_sampled'), 'build the native adapter first'
    audio = recorded(14020088, 14038400)
    long_repeat(tmp_path, audio)
    costs = [long_repeat(tmp_path, audio) for _ in range(5)]
    within(max(costs), 'recorded control through long render',
           at_most=onair._SessionRx.P3_TRACKED_RESERVE_S)


@pytest.mark.parametrize('long_cycle', [False, True])
def test_each_unplaceable_slot_is_logged(long_cycle, capsys):
    g = onair._MasterGrid(0, 60000, 1920, packet_n=46080,
                          cs_n=5760, d_max_n=6240)
    g.regear(long_cycle)
    live = _CallbackBench(seconds=30)
    first = 3
    last = first + 2 * g.ticks
    live.now = live.pos = g.boundary(last)
    got = onair._keyable_slot(live, g, first, 1920, listen=False)
    assert got == last + g.ticks
    output = capsys.readouterr().out
    for slot in range(first, got, g.ticks):
        assert f'SLOT {slot} {onair.SLOT_GONE}' in output


def test_multiple_listen_floor_skips_and_carrier_order_are_logged(capsys):
    g = onair._MasterGrid(0, 60000, 1920, packet_n=46080,
                          cs_n=5760, d_max_n=6240)
    live = _CallbackBench(seconds=30)
    # The delivered clock can place slot 1, but the cursor has only 80 ms
    # left there: the listen floor must name it. Slot 2 has the wrong foot.
    live.pos = 60000 - 1920 - 3840
    got = onair._keyable_slot(live, g, 1, 1920, shift=g.shift(3))
    assert got == 3
    output = capsys.readouterr().out
    assert 'slot 1' in output and onair.SHORT_OF_THE_FLOOR in output
    assert 'SLOT 2' in output and 'carrier order' in output


def test_late_render_recovery_does_not_lose_the_following_cycle(tmp_path, capsys):
    # The hold cursor advances before tick. A tick that recovers slot 6 then
    # leaves that cursor pointing at a slot already emitted, not an empty one.
    s, tx, g, live = station(tmp_path, sending=True, end=180000, key=180000, slot=3)
    tx.send_long_packet(1, b'retained field', 0x22)
    assert tx.slots_used == [6] and g.keyed_slot == 6
    assert onair.SLOT_UNRENDERED in capsys.readouterr().out
    next_slot = onair._keyable_slot(live, g, 6, 1920)
    output = capsys.readouterr().out
    assert next_slot == 9
    assert 'SLOT 6 ALREADY KEYED' in output
    assert onair.SLOT_GONE not in output
    tx.aim(g, next_slot)
    tx.send_long_packet(1, b'retained field', 0x22)
    assert tx.slots_used == [6, 9]
    assert live.emissions[1][0] - live.emissions[0][0] == 180000


def test_only_the_emitted_boundary_is_reported_as_already_keyed(capsys):
    g = onair._MasterGrid(0, 60000, 1920, packet_n=46080,
                          cs_n=5760, d_max_n=6240)
    g.regear(True)
    g.keyed_slot = 6
    live = _CallbackBench(seconds=30)
    live.now = live.pos = g.boundary(6) + 160000
    assert onair._keyable_slot(live, g, 3, 1920) == 9
    output = capsys.readouterr().out
    assert f'SLOT 3 {onair.SLOT_GONE}' in output
    assert 'SLOT 6 ALREADY KEYED' in output


def test_a_run_keyed_inside_one_tick_is_reported_keyed_not_gone(capsys):
    # W6IDS 12-07 18:48: five P1 bursts keyed slots 20-24 while the hold cursor
    # still named slot 20; four of them came back as multi-second lost slots.
    g = onair._MasterGrid(0, 60000, 1920, packet_n=46080,
                          cs_n=5760, d_max_n=6240)
    for slot in range(20, 25):
        g.keyed_slot = slot
    live = _CallbackBench(seconds=40)
    live.now = live.pos = g.boundary(24) + 20000
    assert onair._keyable_slot(live, g, 20, 1920) == 25
    output = capsys.readouterr().out
    assert onair.SLOT_GONE not in output
    for slot in range(20, 25):
        assert f'SLOT {slot} ALREADY KEYED' in output
