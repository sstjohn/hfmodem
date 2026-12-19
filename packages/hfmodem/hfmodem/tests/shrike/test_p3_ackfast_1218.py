# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""12-18 own-slot SL4 CRC and bounded ordinary CS4 exchange."""
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pytest

from hfmodem.tests.evidence import require_input
from hfmodem.shrike import arq, onair, p3acquire, rxfront, spec
from hfmodem.tests import evidence
from hfmodem.tests.shrike import test_p3_eff1_1217 as eff1
from hfmodem.tests.shrike.onair_support import _Session
from hfmodem.tests.shrike.test_v27_arq_emission_opportunity import linked, packet

if not Path(__file__).with_name('fixtures').joinpath('p3-ackfast-1218.json').exists():
    pytest.skip('p3-ackfast-1218.json is not in this tree', allow_module_level=True)
FIELDS = json.loads(Path(__file__).with_name('fixtures').joinpath('p3-ackfast-1218.json').read_text())
CAPTURE = Path('data/evidence/913d24388473e7d66c6346efc87d181c94772921bda2dbb4c361a32ea92b0f21')


@lru_cache(maxsize=12)
def recorded(row, end, origin=None):
    origin = row - 10408 if origin is None else origin
    path = next(require_input(CAPTURE).glob('stream*.flac'), None)
    if path is None:
        pytest.skip('needs the 12-18 local RX capture')
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1',
        '-ss', str(origin/onair.FS), '-i', str(path), '-t', str((end-origin)/onair.FS),
        '-f', 'f64le', '-acodec', 'pcm_f64le', '-'], capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, dtype='<f8')
    assert audio.size == end-origin
    return origin, audio


def trial(saved=arq.CS_ACK, seq=1, *, max_try=2):
    a, io = linked(repeat_gear=0)
    a.cfg.p3_max_try = max_try
    packet(a, seq)
    io.pending = None
    a.on_cs_emitted(saved)
    a.on_cs_emitted(arq.CS_SPEED_UP)
    assert a._p3_irs.wire_trial.saved == saved
    return a, io


@pytest.mark.parametrize('opening', [False, True])
def test_only_emitted_ordinary_data_cs4_establishes_wire_trial(opening):
    a, io = linked(repeat_gear=0)
    if opening:
        packet(a)
    io._p3_answering_changeover = opening
    a.on_cs_emitted(arq.CS_SPEED_UP)
    assert a._p3_irs.wire_trial is None


@pytest.mark.parametrize('seq', [0,1])
def test_synchronous_ptc_saves_the_physical_ordinary_word(seq):
    s = _Session(role=arq.IRS)
    a = s.host.arq
    a.cfg.long_cycle, a.cfg.p3_speed_up_after = False, 2
    a._rx_seen, a._expected_seq, a._p3_rx_sl = True, seq, 3
    a.on_rx_packet(3,b'first',seq,True,protocol=spec.Protocol.PACTOR3)
    assert s.host.peer.sent[-1] == ('cs',seq&1)
    assert a._p3_irs.ordinary_word == seq&1
    a.on_rx_packet(3,b'climb',(seq+1)&3,True,protocol=spec.Protocol.PACTOR3)
    assert s.host.peer.sent[-1] == ('cs',arq.CS_SPEED_UP)
    assert a._p3_irs.wire_trial.saved == seq&1


@pytest.mark.parametrize('saved', [arq.CS_ACK, arq.CS_REQUEST])
@pytest.mark.parametrize('seq', [0, 1, 2, 3])
def test_old_crc_repeats_cs4_once_then_retains_backoff(saved, seq):
    a, io = trial(saved, seq)
    progress = a.rx_progress
    for expected in [arq.CS_SPEED_UP, 1-saved, 1-saved, 1-saved]:
        packet(a, seq)
        assert io.pending == expected
        io.emit()
    assert a.rx_progress == progress and a._p3_cs4_failures == 1
    assert a._p3_irs.request is None


@pytest.mark.parametrize('saved', [arq.CS_ACK,arq.CS_REQUEST])
def test_higher_old_counter_crc_cannot_renew_trial_on_repeated_cs4(saved):
    a, io = trial(saved)
    a.cfg.repeat_gear = 1
    wire = a._p3_irs.wire_trial
    a.on_rx_packet(4,b'repeat',1,True,protocol=spec.Protocol.PACTOR3)
    assert a._p3_irs.request is None  # Higher waveform acquired, no new information.
    assert io.pending == arq.CS_SPEED_UP
    io.emit()
    assert a._p3_irs.request is None and a._p3_irs.wire_trial is wire
    assert wire.failures == 1 and wire.origin == 3 and wire.saved == saved
    a.on_rx_packet(4,b'repeat',1,True,protocol=spec.Protocol.PACTOR3)
    assert io.pending == 1-saved
    io.emit()
    for _ in range(3):
        a.on_rx_packet(4,b'repeat',1,True,protocol=spec.Protocol.PACTOR3)
        assert io.pending == 1-saved
        io.emit()


@pytest.mark.parametrize('level', [3,4])
def test_emitted_retry_keeps_the_original_reader_pair_and_expiry(tmp_path,level):
    from hfmodem.tests.shrike.p3_reply_support import receiving,arm_reply,emit_reply
    from hfmodem.tests.shrike.test_p3_keyed_reply import packet as receive
    s, tx, live, grid = receiving(tmp_path)
    a, r = s.host.arq, s.rx
    a.cfg.speed_up, a.cfg.p3_speed_up_after = 'auto', 1
    arm_reply(tx,live,grid,2)
    receive(s,tx,1,sl=3)
    assert emit_reply(tx,live) == arq.CS_SPEED_UP
    original = r._p3_expected_levels, r._p3_expected_since
    assert original[0] == (3,4)
    r._p3_acquisition_cycle += 1
    arm_reply(tx,live,grid,3)
    receive(s,tx,1,sl=level)
    assert emit_reply(tx,live) == arq.CS_SPEED_UP
    assert (r._p3_expected_levels,r._p3_expected_since) == original


@pytest.mark.parametrize('seq', [1,2])
def test_held_cs4_after_a_late_higher_crc_cannot_create_the_next_trial(tmp_path,seq):
    from hfmodem.tests.shrike.p3_reply_support import receiving,arm_reply,emit_reply
    from hfmodem.tests.shrike.test_p3_keyed_reply import packet as receive
    s, tx, live, grid = receiving(tmp_path)
    a, r = s.host.arq, s.rx
    slot = 2
    if seq == 2:
        a.cfg.speed_up = 'hold'
        arm_reply(tx,live,grid,slot)
        receive(s,tx,1,sl=3)
        assert emit_reply(tx,live) == arq.CS_REQUEST
        slot += 1
    a.cfg.speed_up, a.cfg.p3_speed_up_after = 'auto', 1
    arm_reply(tx,live,grid,slot)
    receive(s,tx,seq,sl=3)
    assert emit_reply(tx,live) == arq.CS_SPEED_UP
    wire = a._p3_irs.wire_trial
    original = r._p3_expected_levels,r._p3_expected_since
    r._p3_acquisition_cycle += 1
    arm_reply(tx,live,grid,slot+1)
    receive(s,tx,(seq+1)&3,sl=4)
    assert a._p3_irs.request is None and not wire.reply_emitted
    assert emit_reply(tx,live,late=True) == arq.CS_SPEED_UP
    assert a._p3_irs.request is None and a._p3_irs.wire_trial is wire
    assert (r._p3_expected_levels,r._p3_expected_since) == original
    arm_reply(tx,live,grid,slot+2)
    assert emit_reply(tx,live) == wire.saved and wire.reply_emitted


@pytest.mark.parametrize('saved', [arq.CS_ACK, arq.CS_REQUEST])
@pytest.mark.parametrize('level', [3, 4])
@pytest.mark.parametrize('status', [2, 0x22])
def test_new_trial_information_gets_saved_word(saved, level, status):
    a, io = trial(saved)
    a.on_rx_packet(level, b'fresh', status, True, protocol=spec.Protocol.PACTOR3)
    assert io.pending == saved
    assert a.cycle_request is None
    io.emit()
    a.on_rx_packet(level, b'next', 3, True, protocol=spec.Protocol.PACTOR3)
    # stock reference facts (12-12) 4.6: the same letter twice is a repeat request, so the
    # next counter takes the other word (WS8EOC-40 12-18 17:12:45Z).
    assert io.pending == 1 - saved


def test_many_candidates_spend_one_opportunity_and_skipped_longs_spend_two():
    a, io = trial()
    token = a.begin_receive_opportunity()
    for _ in range(8):
        packet(a)
        assert io.pending == arq.CS_SPEED_UP
    a.qualify_peer(token, a._link_generation, 'current CRC')
    a.settle_peer_presence(elapsed_ticks=1)
    io.emit()
    a.finish_receive_opportunity(token)
    assert a._p3_irs.wire_trial.failures == 1
    a.cycle_long = True
    token = a.begin_receive_opportunity()
    a.qualify_peer(token, a._link_generation, None)
    a.settle_peer_presence(elapsed_ticks=6)
    assert a.p3_trial_response() == arq.CS_REQUEST
    a.finish_receive_opportunity(token)
    assert a._p3_cs4_failures == 1


@pytest.mark.parametrize('saved', [arq.CS_ACK,arq.CS_REQUEST])
@pytest.mark.parametrize('level', [3,4])
def test_current_fresh_crc_repairs_a_settled_trial_before_reject_keys(saved,level):
    a, io = trial(saved)
    token = a.begin_receive_opportunity()
    packet(a)
    a.qualify_peer(token,a._link_generation,'current CRC')
    a.settle_peer_presence(elapsed_ticks=1)
    io.emit()
    a.finish_receive_opportunity(token)
    token = a.begin_receive_opportunity()
    a.qualify_peer(token,a._link_generation,None)
    a.settle_peer_presence(elapsed_ticks=1)
    assert a.p3_trial_response() == 1-saved and a._p3_cs4_failures == 1
    a.on_rx_packet(level,b'current fresh tail',2,True,protocol=spec.Protocol.PACTOR3)
    assert io.pending == saved and a._p3_cs4_failures == 0
    io.emit()
    a.finish_receive_opportunity(token)
    assert a._p3_irs.wire_trial.reply_emitted


@pytest.mark.parametrize('max_try', [1,2])
def test_current_old_level_completion_keeps_the_failed_higher_acquisition(max_try):
    a, io = trial(max_try=max_try)
    token = a.begin_receive_opportunity()
    a.on_rx_packet(4,b'unread higher',2,False,protocol=spec.Protocol.PACTOR3)
    a.qualify_peer(token,a._link_generation,None)
    a.settle_peer_presence(elapsed_ticks=1)
    io.emit()
    a.finish_receive_opportunity(token)
    token = a.begin_receive_opportunity()
    a.qualify_peer(token,a._link_generation,None)
    a.settle_peer_presence(elapsed_ticks=1)
    a.on_rx_packet(3,b'fresh lower',2,True,protocol=spec.Protocol.PACTOR3)
    assert io.pending == arq.CS_ACK
    assert a._p3_cs4_failures == 1 and a._p3_irs.request is None
    io.emit()
    a.finish_receive_opportunity(token)


@pytest.mark.parametrize('saved', [arq.CS_ACK,arq.CS_REQUEST])
def test_later_settled_packet_cannot_erase_an_expired_wire_failure(saved):
    a, io = trial(saved)
    for _ in range(3):
        token = a.begin_receive_opportunity()
        a.qualify_peer(token,a._link_generation,None)
        a.finish_receive_opportunity(token)
    token = a.begin_receive_opportunity()
    a.qualify_peer(token,a._link_generation,None)
    a.settle_peer_presence(elapsed_ticks=1)
    packet(a,2,payload=b'later opportunity')
    assert a._p3_cs4_failures == 1 and io.pending == arq.CS_ACK
    io.emit()
    a.finish_receive_opportunity(token)


def test_flight_sustained_sl2_to_sl3_keeps_saved_cs1_then_cs2():
    a, io = linked(repeat_gear=0)
    a.cfg.p3_speed_up_after = 3  # The flight's explicit cadence (startup line 112).
    a.cycle_long = True
    a._rx_seen, a._expected_seq, a._p3_rx_sl = True, 3, 2
    a.on_cs_emitted(arq.CS_ACK)
    a._clean_run = 2
    words = []
    for row, level in [(16400380,2),(16580500,3),(16940500,3)]:
        field = bytes.fromhex(FIELDS[str(row)])
        a.on_rx_packet(level,field[:-1],field[-1],True,
                       protocol=spec.Protocol.PACTOR3,cycle_long=True)
        words.append(io.pending)
        io.emit()
    assert words == [arq.CS_SPEED_UP,arq.CS_ACK,arq.CS_REQUEST]
    assert a._p3_rx_sl == 3 and a._p3_irs.request is None
    assert a.rx_progress == 3 and not a._p3_cs4_failures


def test_flight_repeated_sl3_seq1_gets_one_cs4_then_cs2():
    a, io = linked(repeat_gear=0)
    a.cfg.p3_speed_up_after = 2
    a.cycle_long = True
    words = []
    for row in (17660500,17840500,18020500,18200500):
        field = bytes.fromhex(FIELDS[str(row)])
        a.on_rx_packet(3,field[:-1],field[-1],True,
                       protocol=spec.Protocol.PACTOR3,cycle_long=True)
        words.append(io.pending)
        io.emit()
    assert words == [arq.CS_ACK,arq.CS_SPEED_UP,arq.CS_SPEED_UP,arq.CS_REQUEST]
    assert a.rx_progress == 2 and a._p3_cs4_failures == 1


def test_sl4_seq3_uses_tx124_slot_with_unchanged_notice(tmp_path, monkeypatch):
    pin = dict(row=17300500, end=17454550, answer=17458457, slot=289,
               status=0x23, sl=4, hz=-12.5, word=arq.CS_REQUEST)
    monkeypatch.setattr(eff1, 'recorded', lambda name, row, end: recorded(row, end))
    constructor = onair._SessionRx
    def receiver(host, *args, **kwargs):
        r = constructor(host, *args, **kwargs)
        if host.arq._rx_seen:
            host.arq._expected_seq = 3
            host.arq.on_cs_emitted(arq.CS_REQUEST)
            host.arq.on_cs_emitted(arq.CS_SPEED_UP)
        return r
    monkeypatch.setattr(onair, '_SessionRx', receiver)
    header_at = rxfront.SyncedRx.wideband_header_at
    def charged_header(sync, *args, **kwargs):
        got = header_at(sync, *args, **kwargs)
        # The shared harness charges 5 ms. Charge the remainder of hold
        # 119's measured 11.08 ms header/correction stage as well.
        onair.time.bench.spend(round(.00608 * onair.FS))
        return got
    monkeypatch.setattr(rxfront.SyncedRx, 'wideband_header_at', charged_header)
    got = eff1.replay(onair, 'ackfast', pin, tmp_path, monkeypatch, opportunity=True)
    assert got['accepted'] and got['packet'][:2] == [4, 0x23]
    assert bytes.fromhex(got['packet'][2]) == bytes.fromhex(FIELDS['17300500'])[:-1]
    assert got['word'] == arq.CS_REQUEST and got['slots'] == [289]
    assert got['audio'] == got['aimed'] == 17458457 and not got['refused']
    assert got['decision'] < 17456981 - round(onair.P3_DECODE_RESERVE_S * onair.FS)
    assert got['reads'] == ['long']
    (tmp_path/'tx124.json').write_text(json.dumps(got,indent=2))
    print('ACKFAST_SLOT',json.dumps({k:got[k] for k in
          ('word','slots','audio','aimed','decision','refused','reads')}))


@pytest.mark.parametrize('row,end,sl,status', [
    (16580500,16734550,3,0x20), (17300500,17454550,4,0x23),
    (17480500,17634550,3,0x23), (17840500,17994550,3,0x21),
    (18020500,18174550,3,0x21), (18200500,18354550,3,0x21)])
def test_recorded_fields_keep_exact_information_and_distinct_rows(row,end,sl,status):
    origin, audio = recorded(row,end)
    window = p3acquire.compensate(audio,-12.5)
    header = rxfront.SyncedRx().wideband_header_at(window,row-origin)
    decoded, _ = onair._p3_decode_header_level(window,header,sl)
    assert decoded is not None and decoded.start + origin == row
    assert decoded.status == status
    assert decoded.payload + bytes([status]) == bytes.fromhex(FIELDS[str(row)])


def test_preparation_reuses_header_and_exact_buffer_but_rejects_new_epoch(monkeypatch):
    s = _Session(role=arq.IRS)
    a, r = s.host.arq, s.rx
    a.cycle_long = True
    origin, audio = recorded(17300500,17454550)
    r._tracked_only, r._scan_origin = True, origin
    r._p3_row0, r._p3_cycle_n = 17120500, 180000
    r._p3_delivered_at = 17120500
    r.sync.packet_level, r.p3_receive_offset_hz = 3, -12.5
    r.note_p3_speedup_emitted(3,4)
    assert r.prepare_p3_long(audio,origin)
    expected = onair._p3_decode_header_level(r._corrected(audio),r._p3_long_prepared[1],4)[0]
    monkeypatch.setattr(r.sync,'wideband_header_at',lambda *a: pytest.fail('header reread'))
    got, owned = r._p3_long_level_read(r._corrected(audio),17300500-origin,4,time.perf_counter())
    assert owned and got[0].packet[2] == expected.payload
    r._p3_acquisition_cycle += 1
    monkeypatch.setattr(r.sync,'wideband_header_at',lambda *a: None)
    r._p3_long_level_read(r._corrected(audio),17300500-origin,4,time.perf_counter())
    assert r._p3_long_prepared is None


def test_preparation_cannot_spend_the_answer_tail_on_a_new_header(monkeypatch):
    s = _Session(role=arq.IRS)
    r = s.rx
    s.host.arq.cycle_long = True
    r._p3_row0, r._p3_cycle_n, r.sync.packet_level = 17120500, 180000, 3
    monkeypatch.setattr(r,'_p3_acquisition_fits',lambda reserve: False)
    monkeypatch.setattr(r,'_corrected',lambda *args: pytest.fail('unadmitted preparation'))
    assert not r.prepare_p3_long(np.zeros(164458),17290092)


def test_same_physical_crc_is_owned_once_and_real_next_sl3_is_observed():
    s = _Session(role=arq.IRS)
    a, r = s.host.arq, s.rx
    a.cycle_long = True
    a._rx_seen, a._expected_seq = True, 3
    r._p3_row0 = r._p3_delivered_at = 17120500
    r._p3_cycle_n, r._p3_clock_role = 180000, arq.IRS
    r.sync.packet_level, r.p3_receive_offset_hz = 3, -12.5
    r.note_p3_speedup_emitted(3,4)
    for row, end in [(17300500,17454550), (17480500,17634550)]:
        origin, audio = recorded(row,end)
        r.new_cycle()
        onair._scan_frame(r,audio,origin,tracked_only=True,p3_row0=row)
        assert r._p3_delivered_at == row
        before = a.rx_progress
        event = s.packets[-1]
        assert not r._note_p3_frame(event,row+rxfront.SPS//4)
        assert a.rx_progress == before
    assert [(e.packet[0],e.packet[1]) for e in s.packets] == [(4,0x23),(3,0x23)]
    assert a._p3_rx_sl == 3


@pytest.mark.wall_clock
def test_prepared_sl4_residual_fits_its_existing_single_attempt_bound(tmp_path):
    origin, audio = recorded(17300500,17454550)
    timings = []
    for _ in range(9):
        s = _Session(role=arq.IRS)
        a, r = s.host.arq, s.rx
        a.cycle_long = True
        r._p3_row0 = r._p3_delivered_at = 17120500
        r._p3_cycle_n, r._p3_clock_role = 180000, arq.IRS
        r.sync.packet_level, r.p3_receive_offset_hz = 3, -12.5
        r.note_p3_speedup_emitted(3,4)
        # Header preparation while only the first 50 ms of body is present.
        r.prepare_p3_long(audio[:17300500-origin+2400],origin)
        start = time.perf_counter()
        assert r.prepare_p3_long(audio,origin)
        prepared = time.perf_counter()
        r._scan_origin = origin
        got, owned = r._p3_long_level_read(r._corrected(audio),17300500-origin,4,start)
        done = time.perf_counter()
        assert got is not None and owned
        assert got[0].packet[2] + b'\x23' == bytes.fromhex(FIELDS['17300500'])
        timings.append(dict(prepare_ms=(prepared-start)*1000,
                            residual_ms=(done-prepared)*1000,
                            total_ms=(done-start)*1000))
        assert done-prepared < r.P3_LONG_FIRST_BODY_S[4]
    (tmp_path/'ackfast-timings.json').write_text(json.dumps(timings,indent=2))
    print('ACKFAST_TIMINGS',json.dumps(timings))
