# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Answered entry stays P3; recorded CS5 starts the ordinary transmit turn."""
from pathlib import Path
import wave

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p3acquire, pactor1, rxfront, spec
from hfmodem.shrike.ptc import ROBUST_GRANT
from hfmodem.tests.evidence import require_input
from hfmodem.tests.shrike.p3_arq_support import cs_event, grant, granted, linked, repeat
from hfmodem.tests.shrike.test_no_p3_fallback import entered
from hfmodem.tests.shrike.test_robust_connected_on_ack_1212 import _setup, _link


CLIPS = Path(__file__).with_name('fixtures') / 'p3-hold-1218'


def recorded_cs5(copy):
    # VE3KPG 06:22:53Z: RX CS5 at 12.29 and 13.54 s, both zero errors.
    with wave.open(str(require_input(CLIPS / f'cs5-{copy}.wav'))) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (48000, 1, 2)
        assert wav.getnframes() == 28800
        samples = np.frombuffer(wav.readframes(28800), dtype='<i2').astype(float) / 32768
    decoded = p3acquire.control_signal(samples)
    assert decoded is not None and decoded.event.cs == arq.CS_NAK
    return decoded.event


@pytest.mark.parametrize('no_fallback', [False, True])
@pytest.mark.parametrize('payload', [b'', b'held application text'])
def test_ve3kpg_recorded_cs5_ends_entry_and_starts_data_or_idle(no_fallback, payload):
    host, tx, _ = entered(enabled=no_fallback, payload=payload)
    a = host.arq
    entry, credit = a._inflight, host.sent_total
    assert entry.seq == 2 and entry.sent_at_level == 1
    mark = len(tx.emissions)
    host.on_rx_event(recorded_cs5(1))
    assert a._p3_entry_confirmed and not a.entry_pending and not a.upgrade_unanswered
    assert a.state is arq.State.CONNECTED and a.role == arq.ISS
    host.tick()
    first = a._inflight
    assert not first.entry and first.sl == 5 and first.seq == 3
    assert a.p3_tx_ack == arq.CS_REQUEST
    assert first.payload == payload
    assert host.sent_total == credit  # Entry completion credits no application bytes.
    host.on_rx_event(recorded_cs5(2))
    host.tick()
    assert a._inflight is first and first.sent_at_level == 2
    assert host.protocol is spec.Protocol.PACTOR3
    assert [row[1] for row in tx.emissions[mark:]] == ['packet', 'packet']
    assert all(row[0] is spec.Protocol.PACTOR3 for row in tx.emissions[mark:])
    assert not host.fail_down_entry()
    assert not host.prepare_p1_entry_goodbye(local=True)
    a.on_host_disconnect()
    host.tick()
    assert all(row[0] is spec.Protocol.PACTOR3 for row in tx.emissions[mark:])


@pytest.mark.parametrize('cs', range(5))
@pytest.mark.parametrize('shared', [False, True])
def test_every_p3_control_confirms_entry_without_a_fallback_escape(cs, shared):
    host, tx = granted()
    a = host.arq
    mark = len(tx.packets)
    if shared:
        a.on_rx_cs(cs)
    else:
        host.on_rx_event(cs_event(cs, spec.Protocol.PACTOR3))
    assert a._p3_entry_confirmed and not a.entry_pending and not a.upgrade_unanswered
    assert host.fail_down_entry() is False
    assert host.fall_back('repeat limit', rule_out=False) is False
    host._follow_peer(spec.Protocol.PACTOR1, breakin=True)
    host._follow_peer(spec.Protocol.PACTOR2, breakin=True)
    assert host.protocol is spec.Protocol.PACTOR3
    for protocol in (spec.Protocol.PACTOR1, spec.Protocol.PACTOR2):
        host.on_rx_event(cs_event(pactor1.CS_CHANGEOVER, protocol))
        host.tick()
    assert all(protocol is spec.Protocol.PACTOR3 for protocol, _ in tx.packets[mark:])


@pytest.mark.parametrize('cs', range(5))
def test_shared_arq_confirms_without_a_station_protocol_property(cs):
    a, _ = linked(role=arq.ISS, long_cycle=False)
    a.entry_pending = True
    a._unanswered_upgrade = 0
    a.on_host_data(b'held bytes')
    a._start_next_packet()
    assert a._inflight.entry and a._inflight.sent_at_level == 1
    a.on_rx_cs(cs)
    assert a._p3_entry_confirmed and not a.entry_pending and not a.upgrade_unanswered


@pytest.mark.parametrize('cs', range(5))
def test_station_bridge_announces_once_on_any_p3_control(cs):
    host = _setup()
    assert host.take_bridge_grant() and not _link(host)
    host.on_rx_event(cs_event(cs, spec.Protocol.PACTOR3))
    assert host.arq._p3_entry_confirmed and not host.arq.entry_pending
    assert _link(host) == [f'({host.ptchn}) CONNECTED to KA3ZAI']
    host.on_rx_event(cs_event(cs, spec.Protocol.PACTOR3))
    assert _link(host) == [f'({host.ptchn}) CONNECTED to KA3ZAI']
    assert host.fail_down_entry() is False


def test_ws8eoc_0613_grants_leave_copy_four_pending_without_delivery_credit():
    # 06:13:12Z TX12--14: no P3 answer, 0x59A at 14.88, 16.13, 17.38 s.
    # The standing grant still requests entry; it cannot authorize P1 data.
    # Gateway mail arms fly --no-p3-fallback, which keeps entering past three.
    host, tx = granted()
    host.no_p3_fallback = True
    a = host.arq
    entry, queued, credit = a._inflight, bytes(a._outbuf), host.sent_total
    for at in (14.88, 16.13, 17.38):
        event = grant()
        host.on_rx_event(onair.replace(event, t=at))
        host.tick()
    assert len(tx.p3) == 4 and a._inflight is entry and entry.sent_at_level == 4
    assert a.entry_pending and not a._p3_entry_confirmed
    assert bytes(a._outbuf) == queued and host.sent_total == credit
    assert a.state is arq.State.CONNECTED and not a.terminal_pending


def test_fourth_entry_can_complete_after_three_repeated_grants():
    host, tx = granted()
    host.no_p3_fallback = True
    for _ in range(3):
        repeat(host)
    assert len(tx.p3) == 4
    # WS8EOC 12-07 05:12Z: TX17 was copy four; the answer at 21.03 s
    # includes a CRC-valid RMS changeover, not just an inferred CS3 head.
    with wave.open(str(require_input(CLIPS / 'fourth-entry-answer.wav'))) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (48000, 1, 2)
        assert wav.getnframes() == 52800
        samples = np.frombuffer(wav.readframes(52800), dtype='<i2').astype(float) / 32768
    rx = onair._SessionRx(host, tag='FOURTH ENTRY')
    rx.new_cycle()
    assert rx.control_signal(samples, 1000800, 1009472) == arq.CS_BREAKIN
    assert not host.arq.entry_pending and host.arq._p3_entry_confirmed
    assert host.arq.role == arq.IRS
    assert bytes(host.channel(host.ptchn).rx) == b'RMS'


@pytest.mark.parametrize('bridge', [False, True])
def test_no_p3_fallback_also_blocks_explicit_unconfirmed_entry_faildown(bridge):
    host = _setup() if bridge else granted()[0]
    if bridge:
        assert host.take_bridge_grant()
    host.no_p3_fallback = True
    entry = host.arq._inflight
    assert host.fail_down_entry() is False
    assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
    assert host.arq._inflight is entry and not host.arq._p3_entry_confirmed


def test_p2_bridge_packet_cannot_bypass_the_established_p3_hold():
    host, _ = granted()
    host.on_rx_event(cs_event(arq.CS_NAK, spec.Protocol.PACTOR3))
    a = host.arq
    packet, role, credit = a._inflight, a.role, host.sent_total
    host._grant_word = ROBUST_GRANT
    host.on_rx_event(rxfront.Event(.1, 'packet', 'lower bridge repeat',
                                  protocol=spec.Protocol.PACTOR2,
                                  packet=(1, 0, b'wrong mode', True)))
    assert host.protocol is spec.Protocol.PACTOR3
    assert a._inflight is packet and a.role == role and host.sent_total == credit
    assert not bytes(host.channel(host.ptchn).rx)


def test_unknown_control_cannot_establish_p3():
    host, _ = granted()
    host.on_rx_event(cs_event(99, spec.Protocol.PACTOR3))
    assert not host.arq._p3_entry_confirmed and host.arq.entry_pending


def test_cs5_repeats_and_later_descent_never_reenter_the_entry_budget():
    host, tx, mark = entered(enabled=False, payload=b'held text')
    host.on_rx_event(recorded_cs5(1))
    for _ in range(20):
        host.tick()
        host.on_rx_event(cs_event(arq.CS_NAK, spec.Protocol.PACTOR3))
        assert host.protocol is spec.Protocol.PACTOR3
        assert host.arq._p3_entry_confirmed and not host.arq.entry_pending
        assert host.arq.state is arq.State.CONNECTED and not host.arq.terminal_pending
    assert all(row[0] is spec.Protocol.PACTOR3 for row in tx.emissions[mark:])
    assert not any(row[1] == 'entry' for row in tx.emissions[mark + 1:])
