# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""December 18 ordinary descent, missed-key listening and enqueue regressions."""
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pytest

from hfmodem.shrike import arq, compress, onair, p3rx, placement, rx, rxfront, spec
from hfmodem.tests import evidence
from hfmodem.tests.shrike.p3_arq_support import control
from hfmodem.tests.shrike.test_long_sl1 import MemoryTx
from hfmodem.tests.shrike.test_p3_late_1204 import station
from hfmodem.tests.shrike.test_p3_trial_integrity_1126 import _sender
from hfmodem.tests.shrike.onair_support import _Session

RECORD = 'onair-20261218T061507434941Z-9e6f9ff4-ae20-4735-ac58-a4f6985130ba'
DATA = evidence.OPERATOR_DATA
STREAM = DATA / 'captures' / RECORD / 'stream-l7278-20261218T0615Z-s00000000000000000000.flac'
PINS = json.loads(Path(__file__).with_name('fixtures').joinpath('p3-cs5-1218.json').read_text())
FS = onair.FS


def frame(number):
    row = PINS['frames'][str(number)]
    return row, bytes.fromhex(row['payload_hex'])


def crop(origin, end):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-threads', '1',
        '-ss', str(origin / FS), '-i', str(evidence.require_input(STREAM)), '-t', str((end-origin)/FS),
        '-f', 'f32le', '-acodec', 'pcm_f32le', '-'])
    return np.frombuffer(raw, dtype='<f4').astype(float)


def wire_sender(message, **kwargs):
    host, seam = _sender(b'', **kwargs)
    a = host.arq
    a._inflight = None
    a._next_seq = kwargs['seq']
    a._outbuf = bytearray(message)
    a._buffer_raw = len(message)
    a.payload_ledger.queue(message)
    a._start_next_packet()
    return host, seam


def test_34468_cs5_recuts_actual_outstanding_field_after_refusals_and_silence():
    _, previous = frame(103)
    _, trial = frame(104)
    _, returned = frame(106)
    assert returned == trial[:116]
    message = previous + trial + b'next pending bytes'
    host, seam = wire_sender(message, sl=2, seq=2, long_cycle=True, p3_cs4_parity=False)
    a = host.arq
    control(host, 4)
    control(host, 4)
    assert a.tx_seq == 3 and a._inflight.payload == trial
    control(host, 1)
    assert a._inflight.trial_from is None and a._inflight.payload == trial[:116]
    seam.refuse = True
    control(host, 1)
    a._on_nak(False, answered=False)
    seam.refuse = False
    a._on_nak(False, answered=False)
    a._on_nak(False, answered=False)
    assert a._inflight.delivery_uncertain
    credited = a.tx_acked_bytes
    tx = MemoryTx()
    tx.attach(host)
    host.peer = tx
    control(host, 5)
    assert (a.speed_level, a._inflight.sl, a.tx_seq) == (1, 1, 3)
    assert a._inflight.status == 0x23 and a._inflight.payload == trial[:36]
    assert bytes(a._outbuf) == trial[36:] + b'next pending bytes'
    assert a.tx_acked_bytes == credited == len(previous)
    assert a.p3_tx_request(3) == 1 and a.p3_tx_ack == arq.CS_ACK
    y = np.pad(tx.frames[-1][1], (7000, 7000))
    pulse = rx._pulse(480)
    bank = {c: rx._baseband(y, c, FS, pulse) for c in range(18)}
    packets = [p3rx.decode_at(y, h.at+4320, 1, Z=bank, header=h)
               for h in p3rx.vh_anchors(bank, len(y)) if h.vh == 9]
    packet = next(p for p in packets if p is not None)
    assert packet.status == 0x23 and packet.payload == trial[:36]


def test_20783_cs5_control_after_refused_tx68():
    _, field = frame(71)
    host, seam = wire_sender(field + b'pending', sl=2, seq=2, long_cycle=True)
    a = host.arq
    seam.refuse = True
    control(host, 2)
    seam.refuse = False
    a._on_nak(False, answered=False)
    assert not a._inflight.delivery_uncertain
    control(host, 2)
    control(host, 2)
    control(host, 5)
    assert seam.frames[-1] == (1, 0x22, field[:36])
    assert bytes(a._outbuf) == field[36:] + b'pending'
    control(host, 1)
    assert a.tx_acked_bytes == 36 and a.tx_seq == 3


@pytest.mark.parametrize('sl', [2, 3])
@pytest.mark.parametrize('accepted', [False, True])
@pytest.mark.parametrize('mode', ['0', '1', '2'])
@pytest.mark.parametrize('history', ['timeout', 'unread', 'parity'])
@pytest.mark.parametrize('previous_protocol', [spec.Protocol.PACTOR1, spec.Protocol.PACTOR3])
def test_cs5_lost_ack_delivers_every_original_byte_once(sl, accepted, mode, history, previous_protocol):
    message = b'\x81\x92' + b'The radio link preserves this pending text and its suffix. ' * 7
    host, seam = _sender(message, sl=sl, seq=2, long_cycle=True)
    host.settings['MODE'] = mode
    # Re-emit under the selected coding policy; the peer initially sees just
    # this copy, whose acknowledgement can be lost.
    host.arq._on_nak(False)
    peer = _Session(role=arq.IRS).host
    peer.arq.cfg.speed_up = 'hold'
    peer.arq.cycle_long = True
    peer.arq._expected_seq = 2
    peer.arq._rx_decoder.protocol = previous_protocol

    def receive():
        sl, status, payload = seam.frames[-1]
        peer.arq.on_rx_packet(sl, payload, status, True,
                             protocol=spec.Protocol.PACTOR3, cycle_long=True)

    if accepted:
        receive()
    a = host.arq
    if history == 'timeout':
        a._on_nak(False, answered=False)
    elif history == 'unread':
        a.note_unreadable_answer(answer=True)
    else:
        a.cfg.p3_cs4_parity = True
        control(host, 4)
    control(host, 5)
    assert a._inflight.sl == sl-1 and a.tx_acked_bytes == 0
    receive()
    receive()  # Same lowered counter twice must not charge overlap twice.
    for _ in range(len(message)):
        before = a._inflight
        control(host, a.p3_tx_ack+1)
        if a._buffer_raw == 0:
            break
        assert a._inflight is not before
        receive()
    assert a._buffer_raw == 0
    assert a.tx_acked_bytes == len(compress.transparent(message))
    assert bytes(peer.channel(peer.ptchn).rx) == message


@pytest.mark.parametrize('at,word,prior', [(16004727, 1, 106), (16184727, 5, 106),
                                        (16904787, 5, 111), (17084787, 5, 111)])
def test_missed_keys_keep_reading_each_owned_reply(tmp_path, at, word, prior):
    origin, end = at-3840, at+15360
    s, tx, g, live = station(tmp_path, sending=True, end=end,
                             key=at+17175, slot=280)
    a, r = s.host.arq, s.rx
    a._inflight = arq._Packet(0x23, b'A'*116, 2, sent_sl=2, sent_at_level=1)
    a._sl = a._peer_sl = 2
    # Retain the last actual emission across the recorded refused slots.
    previous, _ = frame(prior)
    g.keyed_slot = previous['slot']
    g._p3_keyed_reply = (g.keyed_slot, previous['audio_start_sample'],
                         previous['audio_end_sample'], 180000)
    g._p3_keyed_owner = (a._link_generation, a._inflight)
    r._p3_answer_at = at-3*180000
    r.p3_receive_offset_hz = -12.5
    # Preserve receive/ARQ delivery while replacing only the transmit seam.
    s.host.peer = tx
    tx.send_long_packet = lambda *args: arq.REFUSED
    audio = crop(origin, end)
    heard, _ = r.control_signal_in(audio, origin, g)
    assert heard is not None and len(s.events) == 1
    assert s.events[0].cs == word-1
    r.control_signal_in(audio, origin, g)
    assert len(s.events) == 1
    r.new_cycle()
    r.control_signal_in(audio, origin, g)
    assert len(s.events) == 1
    assert a.tx_acked_bytes == 0
    assert a._p3_cs5_count == int(word == 5)


def replay_tx68(tmp_path, *, profile=False, prior=67, at=9255897,
                key=9269472, slot=153, callback=False, refuse=False, charge_actual=False, word=None):
    event, field = frame(prior)
    origin, end = event['audio_end_sample'], at+onair.P3_CS_N+rxfront.SPS//2
    s, tx, g, live = station(tmp_path, sending=True, end=end, key=key, slot=slot)
    a, r = s.host.arq, s.rx
    sl, status = event['sl'], event['status']
    a._sl = a._peer_sl = a._established_sl = sl
    a._inflight = arq._Packet(status, field, sl, sent_sl=sl,
                              sent_at_level=2 if prior == 105 else 1,
                              trial_from=2 if prior == 105 else None)
    a._next_seq = (status+1) & 3
    a._buffer_raw = len(field)
    r._p3_answer_at = at-180000
    r.p3_receive_offset_hz = -12.9
    r._p3_offset_convention_hz = -12.5
    g.keyed_slot = event['slot']
    g._p3_keyed_reply = (g.keyed_slot, event['audio_start_sample'],
                         event['audio_end_sample'], 180000)
    g._p3_keyed_owner = (a._link_generation, a._inflight)
    live._lat, live.tx_latency_n, live.geometry_n, live.LAT = 756, 336, 0, 1092
    live.holdback = 128
    tx._prerender_p3('long', sl, field, status, g.shift(slot))
    costs = {}
    stages = []
    for name in ('_p3_link_packet', '_p3_offset', '_keyed_audio', '_refused'):
        method = getattr(tx, name)
        def timed(*args, _method=method, _name=name, **kwargs):
            started = time.perf_counter()
            if _name == '_p3_link_packet' and not live.emissions:
                ident = args[0]
                request = a.p3_tx_request(ident[3])
                assert (ident, placement.CREST_LIMIT_DB, request) in tx._p3_rendered
            result = _method(*args, **kwargs)
            elapsed = (time.perf_counter()-started)*1000
            stages.append((_name, bool(live.emissions), elapsed))
            costs[_name] = costs.get(_name, 0) + elapsed
            return result
        setattr(tx, name, timed)
    audio = crop(origin, end)
    transmit = live.transmit
    enter = tx._tx
    enqueue_started = None
    def charge_enter(*args, **kwargs):
        nonlocal enqueue_started
        live.spend(round((time.perf_counter()-started)*FS) if charge_actual else 96)
        enqueue_started = time.perf_counter()
        return enter(*args, **kwargs)
    tx._tx = charge_enter
    def enqueue(*args, **kwargs):
        costs['decode_to_enqueue_ms'] = (time.perf_counter()-started)*1000
        live.spend(round((time.perf_counter()-enqueue_started)*FS) if charge_actual else 48)
        if callback:
            live.spend(128)
        aim = kwargs['at']
        short = live.samples + live.key_notice - aim
        if refuse or short > 0:
            raise onair._MissedTxSlot(max(128, short))
        return transmit(*args, **kwargs)
    live.transmit = enqueue
    started = time.perf_counter()
    bracket = r._p3_reply_bracket(g, origin, end)
    onair._read_ahead(r, g, audio, origin)
    costs['total_ms'] = (time.perf_counter()-started)*1000
    assert s.events and s.events[0].cs == (word if word is not None else arq.CS_REQUEST if status & 1 == 0 else arq.CS_ACK), (bracket, costs)
    if refuse:
        assert not tx.slots_used and not live.emissions and tx.refused
        assert a._inflight.sent_at_level == 1
        return costs
    assert tx.slots_used == [slot] and not tx.refused
    assert live.emissions[0][0] == key
    assert live.keyed_at <= key-round(.040*FS)
    if profile:
        print('TX68_PROFILE', json.dumps({'prior': prior, 'slot': slot, 'totals': costs, 'stages': stages}, sort_keys=True))
    return costs


@pytest.mark.parametrize('prior,at,key,slot', [
    (67, 9255897, 9269472, 153),
    (70, 9795897, 9809472, 162),
    (105, 15644727, 15658238, 259)])
def test_tx68_replay_enqueues_original_owned_slot(tmp_path, prior, at, key, slot):
    replay_tx68(tmp_path, profile=True, prior=prior, at=at, key=key, slot=slot,
                callback=True)


@pytest.mark.parametrize('prior,at,key,slot,word', [
    (106, 15824847, 15838238, 262, arq.CS_ACK),
    (106, 16004727, 16018238, 265, arq.CS_ACK),
    (111, 16724727, 16738238, 277, arq.CS_NAK),
    (111, 16904787, 16918238, 280, arq.CS_NAK)])
def test_final_enqueue_refusal_never_counts_as_an_emission(tmp_path, prior, at, key, slot, word):
    replay_tx68(tmp_path, refuse=True, prior=prior, at=at, key=key, slot=slot, word=word)


@pytest.mark.wall_clock
@pytest.mark.parametrize('prior,at,key,slot', [
    (67, 9255897, 9269472, 153),
    (70, 9795897, 9809472, 162),
    (105, 15644727, 15658238, 259)])
def test_tx68_measured_control_to_enqueue_fits_tracked_reserve(tmp_path, prior, at, key, slot):
    from hfmodem.tests.timing import within
    arguments = dict(prior=prior, at=at, key=key, slot=slot, charge_actual=True)
    replay_tx68(tmp_path, **arguments)
    costs = [replay_tx68(tmp_path, callback=True, profile=True, **arguments)
             for _ in range(5)]
    within(max(c['decode_to_enqueue_ms'] for c in costs) / 1000, 'TX68 control to enqueue',
           at_most=onair._SessionRx.P3_TRACKED_RESERVE_S)


@pytest.mark.parametrize('invalid', ['counter', 'generation', 'never-keyed'])
def test_projected_reply_requires_emitted_counter_and_link_owner(tmp_path, invalid):
    at = 16184727
    previous, field = frame(106)
    s, tx, g, live = station(tmp_path, sending=True, end=at+15000,
                             key=at+17000, slot=268)
    a = s.host.arq
    packet = arq._Packet(0x23, field, 2, sent_sl=2, sent_at_level=1)
    a._inflight = packet
    g.keyed_slot = previous['slot']
    g._p3_keyed_reply = (g.keyed_slot, previous['audio_start_sample'],
                         previous['audio_end_sample'], 180000)
    g._p3_keyed_owner = (a._link_generation, packet)
    s.rx._p3_answer_at = at-3*180000
    if invalid == 'counter':
        a._inflight = arq._Packet(0x20, b'unsent', 2)
    elif invalid == 'generation':
        a._link_generation += 1
    else:
        g._p3_keyed_owner = None
    assert s.rx._p3_reply_bracket(g, at-3840, at+15000) is None
