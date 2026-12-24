# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""ISS-only pins for established stock SCS descent and ACK behaviour.

The 1217 stock-ISS receives contain trial returns and changeovers, no IRS CS5.
Their independently read VH bits must not be used to invent an expected CS5.
"""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from hfmodem.tests.evidence import FLIGHT_RECORDS
from hfmodem.shrike import arq, compress, p3acquire, p3rx, placement, rx
from hfmodem.tests.shrike.p3_arq_support import control
from hfmodem.tests.shrike.test_long_sl1 import linked
from hfmodem.tests.shrike.test_p3_trial_integrity_1126 import _sender

if not Path(__file__).with_name('fixtures').joinpath('p3-desc-1217.json').exists():
    pytest.skip('p3-desc-1217.json is not in this tree', allow_module_level=True)
PINS = json.loads(Path(__file__).with_name('fixtures').joinpath('p3-desc-1217.json').read_text())
FLIGHTS = Path(os.environ.get('HFMODEM_P3_DESC_FLIGHTS',
    FLIGHT_RECORDS / 'flights-1217b'))


def recorded_header(case, row, sl):
    d = FLIGHTS / case['flight']
    paths = list(d.glob('*stream*.flac')) + list(d.glob('.*stream*.wav'))
    if not paths:
        pytest.skip(f'needs 12-17 receive flight: {d}')
    origin = row - 7000
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1',
        '-ss', str(origin / 48000), '-i', str(paths[0]), '-t', '3.6',
        '-f', 'f32le', '-acodec', 'pcm_f32le', '-'], capture_output=True, check=True).stdout
    y = p3acquire.compensate(np.frombuffer(raw, dtype='<f4').astype(float), -12.5)
    pulse = rx._pulse(480)
    bank = {c: rx._baseband(y, c, 48000, pulse) for c in range(18)}
    h = p3rx.header_of(bank, range(6880, 7121, 24), placement.LONG_PATHS[sl])
    assert h is not None
    return h, p3rx.decode_at(y, h.at + 4320, sl, Z=bank, header=h)


@pytest.mark.parametrize('case', PINS['gateway_trials'], ids=lambda c: f"{c['flight'][15:22]}-{c['low_row']}")
def test_stock_gateway_trial_headers_and_actual_answers(case):
    high, _ = recorded_header(case, case['high_row'], case['high_sl'])
    lower, packet = recorded_header(case, case['low_row'], case['low_sl'])
    after, next_packet = recorded_header(case, case['next_row'], case['low_sl'])
    assert (high.vh, lower.vh, after.vh) == (case['high_vh'], case['low_vh'], case['next_vh'])
    assert next_packet is not None and next_packet.status == case['next_status']
    if case['status'] is None:
        # The first SL3 return was unread and drew held CS1; next copy at
        # the same level/request finally decoded c3, rather than advancing.
        assert (packet is None or packet.status == 0x23)
        assert lower.vh & 1 == 1 and case['cs'] == 1
        return
    assert packet is not None and packet.status == case['status']
    host, _ = _sender(b'pending' * 20, sl=case['low_sl'], seq=packet.seq, long_cycle=True)
    assert host.arq.p3_tx_request(packet.seq) == lower.vh & 1
    control(host, case['cs'])
    assert host.arq.tx_seq == next_packet.seq


@pytest.mark.parametrize('case', PINS['stalls'], ids=lambda c: c['flight'][15:22])
def test_exact_recorded_stall_words_acknowledge_only_lower_prefix(case):
    field = bytes.fromhex(case['field_hex'])
    payload, status = field[:-3], field[-3]
    assert status == 0x23
    host, seam = _sender(b'', sl=case['sl'], seq=3, long_cycle=True)
    a = host.arq
    a._inflight.payload, a._inflight.status = payload, status
    a._buffer_raw = len(payload)
    original = compress.Supervisor().feed(payload)
    assert compress.transparent(original) == payload
    assert original[:36] == payload[:36]
    a.payload_ledger.queue(payload, original=original)
    seam.frames[:] = [(case['sl'], status, payload)]
    first_cs5 = False
    for row in case['controls']:
        control(host, row['cs'])
        first_cs5 |= row['cs'] == 5
        if not first_cs5:
            assert a.speed_level == case['sl'] and a.tx_seq == 3 and a.tx_acked_bytes == 0
    assert a.speed_level == 1 and a.tx_seq == 0
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == 36
    assert a._inflight.payload + bytes(a._outbuf) == payload[36:]


@pytest.mark.parametrize('case', PINS['stalls'], ids=lambda c: c['flight'][15:22])
def test_recorded_cs5_and_post_descent_cs1_are_the_physical_words(case):
    d = FLIGHTS / case['flight']
    paths = list(d.glob('*stream*.flac')) + list(d.glob('.*stream*.wav'))
    if not paths:
        pytest.skip(f'needs 12-17 send flight: {d}')
    first = next(i for i, row in enumerate(case['controls']) if row['cs'] == 5)
    rows = [case['controls'][first],
            next(row for row in case['controls'][first + 1:] if row['cs'] == 1)]
    for row in rows:
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1',
            '-ss', str(row['approx_sample'] / 48000 - .08), '-i', str(paths[0]),
            '-t', '0.4', '-f', 'f32le', '-acodec', 'pcm_f32le', '-'],
            capture_output=True, check=True).stdout
        found = p3acquire.control_signal(np.frombuffer(raw, dtype='<f4').astype(float),
                                        offsets=(-20., -10., 0., 10., 20.))
        assert found is not None and found.event.cs + 1 == row['cs']


@pytest.mark.parametrize('seq', range(4))
@pytest.mark.parametrize('long_cycle', [False, True])
@pytest.mark.parametrize('lower_sl', [1, 2])
def test_cs5_restarts_vh_and_ack_phase_without_changing_counter(seq, long_cycle, lower_sl):
    host, tx = linked(sl=lower_sl + 1, long=long_cycle)
    a = host.arq
    a.on_host_data(b'A' * 350)
    a._next_seq = seq
    host.tick(elapsed_ticks=3 if long_cycle else 1, cycle_ticks=3 if long_cycle else 1)
    # Seed both render caches with the old phase at the lower geometry.
    capacity = (placement.LONG_PATHS if long_cycle else placement.SPEED_PATHS)[lower_sl].crc_bytes - 3
    request = int(lower_sl == 1 and long_cycle)
    ident = ('long' if long_cycle else 'pkt', lower_sl, b'A' * capacity, seq, False)
    old = tx._p3_link_packet(ident)
    control(host, 5)
    assert a.speed_level == lower_sl and a.tx_seq == seq and a.tx_acked_bytes == 0
    assert a.p3_tx_request(seq) == request and a.p3_tx_ack == 0
    assert (tx._p3_link_packet(ident) is old) == (seq % 2 == request)
    _, pcm = tx.frames[-1]
    y = np.pad(pcm, (7000, 7000))
    pulse = rx._pulse(480)
    bank = {c: rx._baseband(y, c, 48000, pulse) for c in range(18)}
    heads = [h for h in p3rx.vh_anchors(bank, len(y))
             if h.vh == (8 * long_cycle + 2 * (lower_sl - 1) + request)]
    packets = [p3rx.decode_at(y, h.at + 4320, lower_sl, Z=bank, header=h) for h in heads]
    packet = next(p for p in packets if p is not None)
    assert packet.status & 3 == seq and packet.sl == lower_sl
    assert packet.payload == b'A' * capacity
    control(host, 2)  # Q is a repeat in restarted phase, even on odd counter.
    assert a.tx_seq == seq and a.tx_acked_bytes == 0
    control(host, 1)
    assert a.tx_seq == (seq + 1) % 4
    assert a.tx_acked_bytes == capacity
    assert a.p3_tx_request(a.tx_seq) == request ^ 1
    assert a.p3_tx_ack == 1
    control(host, 2)
    assert a.tx_acked_bytes == 2 * capacity and a.p3_tx_ack == 0
    control(host, 1)
    assert a.tx_acked_bytes == 3 * capacity


@pytest.mark.parametrize('peer,level,old_repeats,cs5_count', [
    ('WS8EOC-152316', 3, 8, 7), ('K4MSU-152729', 2, 4, 1)])
def test_recorded_seq3_stalls_wait_for_cs5_then_accept_cs1(peer, level, old_repeats, cs5_count):
    # P3SEND2-1217: W4 276B, K8 116B, both status 0x23. Recorded CS1/CS5
    # words are replay inputs, not proof of acceptance of counterfactual PCM.
    message = b'A' * 276 + b'B' * 160
    host, seam = _sender(message, sl=level, seq=3, long_cycle=True)
    a = host.arq
    for _ in range(old_repeats):
        control(host, 1)
        assert a.speed_level == level and a.tx_seq == 3 and a.tx_acked_bytes == 0
    for i in range(cs5_count):
        control(host, 5)
        assert a.speed_level == max(1, level - 1 - i // 5) and a.tx_seq == 3
        assert a.p3_tx_request(3) == int(a.speed_level == 1)
        assert a.p3_tx_ack == 0 and a.tx_acked_bytes == 0
    assert seam.frames[-1][1] == 0x23 and seam.frames[-1][2] == message[:36]
    assert a._inflight.payload + bytes(a._outbuf) == message
    control(host, 2)
    assert a.tx_seq == 3 and a.tx_acked_bytes == 0
    control(host, 1)
    assert a.tx_seq == 0 and a.tx_acked_bytes == 36
    assert a._inflight.payload + bytes(a._outbuf) == message[36:]
    control(host, 2)
    assert a.tx_seq == 1 and a.tx_acked_bytes == 72


@pytest.mark.parametrize('seq', range(4))
def test_trial_return_preserves_established_phase(seq):
    host, _ = _sender(b'pending', sl=2, seq=seq, trial_from=1)
    a = host.arq
    for _ in range(a.p3_max_try):
        control(host, 2 if seq % 2 == 0 else 1)
    assert a.speed_level == 1 and a.tx_seq == seq
    assert a.p3_tx_request(seq) == seq & 1
    control(host, 1 if seq % 2 == 0 else 2)
    assert a.tx_acked_bytes == 5
    assert a._inflight.payload + bytes(a._outbuf) == b'ng'
    control(host, 2 if seq % 2 == 0 else 1)
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == len(b'pending')


@pytest.mark.parametrize('seq', range(4))
@pytest.mark.parametrize('long_cycle', [False, True])
def test_cs5_at_floor_restarts_ack_but_keeps_header(seq, long_cycle):
    host, _ = _sender(b'A' * 100, sl=1, seq=seq, long_cycle=long_cycle)
    a = host.arq
    for _ in range(11):
        control(host, 5)
        assert a.speed_level == 1 and a.tx_seq == seq
        assert a.p3_tx_request(seq) == seq & 1 and a.p3_tx_ack == 0
    control(host, 2)
    assert a.tx_acked_bytes == 0
    control(host, 1)
    assert a.tx_seq == (seq + 1) % 4
    assert a.tx_acked_bytes == (36 if long_cycle else 5)


@pytest.mark.parametrize('gear_hold', [False, True])
@pytest.mark.parametrize('seq', range(4))
def test_cs5_episode_descends_on_first_sixth_eleventh_and_ack_clears_it(seq, gear_hold):
    host, seam = _sender(b'A' * 800, sl=6, seq=seq, long_cycle=True)
    host.p3_tx_gear_hold = gear_hold
    a = host.arq
    for number in range(1, 12):
        control(host, 5)
        expected = 5 - (number - 1) // 5
        assert a.speed_level == expected and a.tx_seq == seq
        assert a.p3_tx_request(seq) == 0 and a.p3_tx_ack == 0
        assert seam.frames[-1][1] & 3 == seq
        assert a.tx_acked_bytes == 0
    control(host, 1)
    assert a.tx_seq == (seq + 1) % 4 and a.tx_acked_bytes == 276
    assert a.p3_tx_request(a.tx_seq) == 1 and a.p3_tx_ack == 1
    # Acknowledgement cleared the episode: the very next CS5 reduces again,
    # and restarts both phases even though this counter's request was 1.
    control(host, 5)
    assert a.speed_level == 2 and a.tx_seq == (seq + 1) % 4
    assert a.p3_tx_request(a.tx_seq) == 0 and a.p3_tx_ack == 0
    control(host, 2)
    assert a.tx_acked_bytes == 276
    control(host, 1)
    assert a.tx_seq == (seq + 2) % 4 and a.tx_acked_bytes == 392


def test_new_transmit_turn_and_link_restore_initial_phase():
    host, _ = _sender(b'pending', sl=2, seq=3)
    a = host.arq
    control(host, 5)
    assert a.p3_tx_request(3) == 0
    a._take_link()
    assert a.p3_tx_request(3) == 1
    assert a._p3_ack_next is None and a._p3_cs5_count == 0
    a._p3_tx_phase = 1
    a._enter_connected()
    assert a.p3_tx_request(3) == 1
    assert a._p3_ack_next is None and a._p3_cs5_count == 0


@pytest.mark.parametrize('sl', [2, 3, 4, 5, 6])
def test_established_repeats_do_not_invent_a_speed_down(sl):
    host, _ = _sender(b'pending', sl=sl, seq=3)
    for _ in range(12):
        control(host, 1)
        assert host.arq.speed_level == sl and host.arq.tx_seq == 3
    control(host, 5)
    assert host.arq.speed_level == sl - 1 and host.arq.tx_seq == 3


def test_lower_same_phase_render_cache_is_separate_from_counter_parity():
    host, tx = linked(sl=2)
    tx.p3_follow_offset = 'all'
    tx.sessrx = type('Offset', (), {'p3_transmit_offset_hz': 8.0})()
    ident = ('pkt', 1, b'abc', 3, False)
    first = tx._p3_offset(tx._p3_link_packet(ident), control=False, ident=ident)
    host.arq._p3_tx_phase = 1
    second = tx._p3_offset(tx._p3_link_packet(ident), control=False, ident=ident)
    assert not np.array_equal(first, second)
    assert len(first) == len(second)


def test_terminal_marker_uses_its_explicit_header_after_an_odd_descent():
    from hfmodem.shrike import rxfront, spec
    host, _ = _sender(b'pending', sl=2, seq=3)
    a = host.arq
    control(host, 5)
    assert a.p3_tx_request(3) == 0
    a._terminal_confirm_pending = True
    a._terminal_confirm_seq = 1
    assert host._counter_logical_cs(rxfront.Event(0, 'cs', '',
        protocol=spec.Protocol.PACTOR3, cs=1)) == arq.CS_ACK


def test_refused_lower_render_cannot_acknowledge_an_unemitted_phase():
    host, seam = _sender(b'A' * 176, sl=3, seq=3, long_cycle=True)
    a = host.arq
    seam.refuse = True
    control(host, 5)
    assert a.p3_tx_request(3) == 0 and a.p3_tx_ack == 1
    control(host, 1)
    assert a.tx_seq == 3 and a.tx_acked_bytes == 0
    seam.refuse = False
    control(host, 1)
    assert a.p3_tx_ack == 0 and a.tx_acked_bytes == 0
    control(host, 1)
    assert a.tx_seq == 0 and a.tx_acked_bytes == 116


@pytest.mark.parametrize('long_cycle', [False, True])
def test_iss_traffic_labels_use_the_emitted_ack_history(long_cycle):
    from hfmodem.shrike.traffic import TrafficLog
    host, _ = _sender(b'pending', sl=2, seq=3, long_cycle=long_cycle)
    control(host, 5)
    assert host.arq.p3_tx_request(3) == int(long_cycle)
    assert TrafficLog.control_meaning('RX', 0, host.arq) == 'ACK seq=3'
    assert TrafficLog.control_meaning('RX', 1, host.arq) == 'REPEAT seq=3'


def test_ordinary_qrt_descent_uses_the_restarted_phase():
    from hfmodem.shrike import spec
    host, _ = linked(sl=2)
    a = host.arq
    a.on_host_disconnect()
    a._next_seq = 3
    host.tick()
    assert a._inflight.status & spec.STATUS_QRT
    control(host, 5)
    assert a.tx_seq == 3 and a.p3_tx_ack == 0
    control(host, 1)
    assert a.goodbye_acked


def test_odd_long_field_keys_vh10_then_vh9_across_two_cs5_descents():
    host, tx = linked(sl=3, long=True)
    a = host.arq
    a.on_host_data(b'A' * 350)
    a._next_seq = 3
    host.tick(elapsed_ticks=3, cycle_ticks=3)
    for copies, sl, vh in [(1, 2, 10), (5, 1, 9)]:
        for _ in range(copies):
            control(host, 5)
        y = np.pad(tx.frames[-1][1], (7000, 7000))
        pulse = rx._pulse(480)
        bank = {c: rx._baseband(y, c, 48000, pulse) for c in range(18)}
        heads = [h for h in p3rx.vh_anchors(bank, len(y)) if h.vh == vh]
        packets = [p3rx.decode_at(y, h.at + 4320, sl, Z=bank, header=h) for h in heads]
        packet = next(p for p in packets if p is not None)
        assert packet.status == 0x23 and packet.sl == sl
    control(host, 1)
    assert a.tx_seq == 0 and a.tx_acked_bytes == 36
