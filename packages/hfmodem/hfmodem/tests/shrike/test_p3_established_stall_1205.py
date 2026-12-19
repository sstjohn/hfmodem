# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Established P3 stall: recorded order, qualified replies, and byte integrity.

Class B correction P3-DESC-1217: six-repeat descent was an untaped local
recovery. Stock MAXDown belongs to the IRS; only CS5 lowers an established
data packet. A CS5 descent restarts the request/ACK phase at zero (facts §5.5,
awaiting ordinary-descent tape). Byte-integrity assertions stay exact.
"""
import json
from pathlib import Path

import pytest

from hfmodem.shrike import arq, spec
from hfmodem.tests import evidence
from hfmodem.tests.shrike.p3_arq_support import control
from hfmodem.tests.shrike.test_p3_trial_integrity_1126 import _sender

FIXTURE = Path(__file__).with_name('fixtures') / 'p3-established-stall-1205.json'
CASES = json.loads(evidence.require_input(FIXTURE, allow_module_level=True).read_text())


def recorded_sender(case):
    prior, _, final = case['events'][:3]
    host, seam = _sender(b'', sl=3, seq=prior['seq'], long_cycle=True, trial_from=2)
    a = host.arq
    prefix, tail = bytes.fromhex(prior['payload_hex']), bytes.fromhex(final['payload_hex'])
    a._inflight.status = prior['status']
    a._inflight.payload = prefix
    a._outbuf = bytearray(tail)
    a._buffer_raw = len(prefix) + len(tail)
    a.payload_ledger.queue(prefix + tail)
    seam.frames[:] = [(3, prior['status'], prefix)]
    return host, seam


def replay(case, receive=None):
    """Replay the emitted trial, its ACK, repeats, then unanswered emissions.

    receive optionally re-decodes the retained RX window. TX rows locate the
    counterfactual emission; they do not claim a remote answer to that new PCM.
    """
    host, seam = recorded_sender(case)
    a = host.arq
    drops = []
    previous = case['events'][0]
    pending_drop = None
    for event in case['events'][1:]:
        if event['kind'] == 'cs':
            old = a.speed_level
            if receive is None:
                control(host, event['cs'])
            else:
                host.on_rx_event(receive(case, event))
            if a.speed_level < old:
                pending_drop = dict(reply_sample=event['sample'],
                                    reply_line=event['line'], from_sl=old,
                                    to_sl=a.speed_level)
        elif event['outcome'] == 'sent':
            if previous['kind'] == 'tx':
                a._on_nak(False, answered=False)
            if pending_drop is not None:
                pending_drop.update(tx_id=event['tx_id'], tx_sample=event['sample'],
                                    emitted_sl=seam.frames[-1][0],
                                    pending_field=len(a._inflight.payload),
                                    queued_suffix=len(a._outbuf))
                drops.append(pending_drop)
                pending_drop = None
        previous = event
    return host, seam, drops


@pytest.mark.parametrize('case', CASES, ids=lambda c: c['peer'])
def test_recorded_established_tail_waits_for_peer_speed_down(case):
    host, seam, drops = replay(case)
    a = host.arq
    tail = bytes.fromhex(case['events'][2]['payload_hex'])
    assert all(f[0] == 3 for f in seam.frames)
    assert drops == []
    assert a._inflight.payload + bytes(a._outbuf) == tail
    assert a._buffer_raw == len(tail)
    assert a.tx_acked_bytes == case['events'][0]['length']
    assert a.payload_ledger.wire_pending == len(tail)
    assert a.tx_seq == case['events'][2]['seq'] and a.cycle_long
    assert a.state == arq.State.CONNECTED and a.role == arq.ISS and not a._qrt_pending


@pytest.mark.parametrize('seq', [0, 1, 2, 3])
@pytest.mark.parametrize('threshold', [1, 6, 9])
def test_both_parities_ignore_legacy_threshold_until_peer_cs5(seq, threshold):
    host, seam = _sender(b'pending payload', sl=3, seq=seq,
                         p3_established_stall_repeats=threshold)
    for _ in range(threshold - 1):
        control(host, 2 if seq % 2 == 0 else 1)
        assert seam.frames[-1][0] == 3
    control(host, 2 if seq % 2 == 0 else 1)
    assert seam.frames[-1][0] == 3
    control(host, 5)
    assert seam.frames[-1] == (2, seam.frames[0][1], b'pending payload')
    assert host.arq.tx_seq == seq and host.arq.tx_acked_bytes == 0
    assert host.arq._inflight.stall_repeats == 0


@pytest.mark.parametrize('bad', [0, -1, True, 1.5, '6'])
def test_threshold_must_be_a_positive_integer(bad):
    with pytest.raises(ValueError, match='p3_established_stall_repeats'):
        arq.ArqConfig(p3_established_stall_repeats=bad)


@pytest.mark.parametrize('excluded', ['p2', 'entry', 'breakin', 'uninvited', 'qrt', 'irs'])
def test_only_ordinary_p3_iss_packets_spend_stall_budget(excluded):
    host, _ = _sender(b'pending', sl=3, seq=1)
    a = host.arq
    if excluded == 'p2':
        host.protocol = spec.Protocol.PACTOR2
    elif excluded == 'irs':
        a.role = arq.IRS
    elif excluded == 'qrt':
        a._inflight.status |= spec.STATUS_QRT
    else:
        setattr(a._inflight, excluded, True)
    for _ in range(8):
        control(host, 1)
    assert a.speed_level == 3 and a._inflight.stall_repeats == 0


def test_refused_transmissions_do_not_supply_repeat_credit():
    host, seam = _sender(b'pending', sl=3, seq=1)
    a = host.arq
    seam.refuse = True
    control(host, 1)  # Answers the original actual emission.
    assert a._inflight.stall_repeats == 1
    for _ in range(12):
        control(host, 1)
    assert a.speed_level == 3 and a._inflight.stall_repeats == 1
    seam.refuse = False
    control(host, 1)  # Reopens emission; it does not answer an emitted copy.
    assert a._inflight.stall_repeats == 1
    for _ in range(5):
        control(host, 1)
    assert a.speed_level == 3
    control(host, 5)
    assert a.speed_level == 2


def test_ack_and_cs5_start_a_fresh_budget():
    host, _ = _sender(b'x' * 160, sl=4, seq=1)
    a = host.arq
    for _ in range(5):
        control(host, 1)
    control(host, 2)
    assert a.tx_seq == 2 and a._inflight.stall_repeats == 0
    for _ in range(5):
        control(host, 2)
    control(host, 5)
    assert a.speed_level == 3 and a._inflight.stall_repeats == 0
    for _ in range(5):
        control(host, 2)
    assert a.speed_level == 3
    control(host, 2)
    assert a.speed_level == 3
    control(host, 5)
    # P3-DESC-1217: CS1/CS2 repeats preserve the CS5 episode; only its
    # sixth request reduces again. Acknowledgement clearing is pinned in
    # test_p3_desc_1217.py independently of this diagnostic repeat budget.
    assert a.speed_level == 3
    for _ in range(4):
        control(host, 5)
    assert a.speed_level == 2


@pytest.mark.parametrize('uncertainty', ['silence', 'unread'])
@pytest.mark.parametrize('size,emitted', [(100, 2), (176, 3)])
def test_delivery_uncertainty_never_recuts_same_counter(uncertainty, size, emitted):
    message = b'x' * size
    host, seam = _sender(message, sl=3, seq=1, long_cycle=True)
    a = host.arq
    if uncertainty == 'silence':
        a._on_nak(False, answered=False)
    else:
        a.note_unreadable_answer(answer=True)
    assert a._inflight.delivery_uncertain and a._inflight.stall_repeats == 0
    for _ in range(6):
        control(host, 1)
    control(host, 5)
    # Class B P3-CS5-1218: CS5 physically re-cuts; silence alone does not.
    lower = message[:116]
    assert a.speed_level == 2 and seam.frames[-1] == (2, 1, lower)
    assert bytes(a._outbuf) == message[116:] and a._buffer_raw == size and a.tx_acked_bytes == 0
    # Class B P3-CS5-1218: CS1 credits only the emitted prefix. Paired lost-ACK
    # receiver pins cover both hidden histories and suppress suffix overlap.
    control(host, 1)
    assert a.tx_acked_bytes == len(lower) and a.payload_ledger.confirmed == len(lower)
    if size > 116:
        assert seam.frames[-1][2] == message[116:]
    else:
        assert not a._outbuf


def test_cs4_and_cs6_holds_are_not_qualified_requests():
    host, _ = _sender(b'pending', sl=3, seq=0, p3_cs4_parity=True)
    for _ in range(2):
        control(host, 4)
    assert host.arq._inflight.stall_repeats == 0
    host, _ = _sender(b'pending' * 30, sl=3, seq=1)
    control(host, 6)
    for _ in range(3):
        control(host, 6)
    assert host.arq._inflight.stall_repeats == 0


def test_cs3_remains_breakin_after_five_repeats():
    host, _ = _sender(b'pending', sl=3, seq=1)
    for _ in range(5):
        control(host, 1)
    control(host, 3)
    assert host.arq.role == arq.IRS and host.arq.state == arq.State.CONNECTED
    assert host.arq.tx_acked_bytes == len(b'pending') and not host.arq._qrt_pending


def test_safe_recut_settles_only_emitted_prefix_then_suffix_once():
    message = b'A' * 116 + b'B' * 60
    host, seam = _sender(message, sl=3, seq=1, long_cycle=True)
    a = host.arq
    for _ in range(6):
        control(host, 1)
    control(host, 5)
    assert seam.frames[-1] == (2, 1, message[:116])
    assert bytes(a._outbuf) == message[116:]
    assert a.payload_ledger.confirmed == 0 and a._buffer_raw == 176
    control(host, 1)
    assert a.tx_seq == 2 and seam.frames[-1][2] == message[116:]
    assert a.payload_ledger.confirmed == a.tx_acked_bytes == 116
    control(host, 2)
    assert a.payload_ledger.confirmed == a.tx_acked_bytes == 176
    assert a._buffer_raw == 0


def test_first_refused_established_packet_has_no_qualified_replies():
    host, seam = _sender(b'pending', sl=3, seq=1)
    a = host.arq
    a._inflight.sent_sl = None
    a._inflight.sent_at_level = 0
    seam.frames.clear()
    seam.refuse = True
    a._sent(arq.REFUSED)
    for _ in range(8):
        control(host, 1)
    assert not seam.frames and a.speed_level == 3
    assert a._inflight.stall_repeats == 0


@pytest.mark.parametrize('long_cycle,capacity', [(False, 23), (True, 116)])
def test_established_stall_emits_decodable_lower_speed_frame(long_cycle, capacity):
    import numpy as np
    from hfmodem.shrike import p3rx
    from hfmodem.tests.shrike.test_long_sl1 import linked

    message = b'A' * 176
    host, tx = linked(sl=3, long=long_cycle)
    a = host.arq
    a.on_host_data(message)
    ticks = 3 if long_cycle else 1
    host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)
    counter = a.tx_seq
    for _ in range(6):
        a.on_rx_cs(arq.CS_REQUEST)
    a.on_rx_cs(arq.CS_NAK)
    assert a.speed_level == 2 and a.tx_seq == counter
    assert len(a._inflight.payload) == capacity
    assert a._inflight.payload + bytes(a._outbuf) == message
    assert a.tx_acked_bytes == 0 and a._buffer_raw == 176
    _, pcm = tx.frames[-1]
    packets = p3rx.decode_p3_packets(np.pad(pcm, (14400, 14400))).packets
    assert len(packets) == 1
    packet = packets[0]
    assert packet.sl == 2 and packet.long_cycle == long_cycle
    assert packet.status == a._inflight.status
    assert packet.payload == message[:capacity]
