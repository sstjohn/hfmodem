# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Legacy receive work ends only when entry has actually been answered."""
from unittest.mock import Mock

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p2rx, pactor2, spec
from hfmodem.tests.shrike.p3_arq_support import calling_station, cs_event, granted
from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
from hfmodem.tests.shrike.test_p2session import _burst, _window

FS = onair.FS
AUDIO = np.zeros(FS, np.float32)


def spy(monkeypatch, obj, name):
    wrapped = Mock(wraps=getattr(obj, name))
    monkeypatch.setattr(obj, name, wrapped)
    return wrapped


def hold(rx, audio=AUDIO):
    rx.new_cycle()
    rx.bridge(audio)
    rx.flush()
    onair._scan_frame(rx, audio, 0, upgrade=True)


def readers(monkeypatch, rx):
    return {name: spy(monkeypatch, obj, name) for obj, name in (
        (p2rx, 'markers_from_phasors'), (p2rx, 'decode_expected_burst'),
        (rx, '_p2_packet'), (rx, 'upgrade_scan'))}


def acknowledged(word=arq.CS_ACK):
    host, _ = granted()
    host.on_rx_event(cs_event(word, spec.Protocol.PACTOR3))
    assert host.arq._p3_entry_confirmed
    assert not host.arq.entry_pending and not host.uninvited_entry
    assert not host.arq.upgrade_unanswered
    return host


@pytest.mark.parametrize('word', [arq.CS_ACK, arq.CS_REQUEST], ids=['ack', 'repeat'])
@pytest.mark.parametrize('recovery_budget', [False, True])
def test_established_p3_hold_does_no_legacy_work(monkeypatch, recovery_budget, word):
    # Any decoded P3 control after our entry establishes P3, a repeat request too.
    rx = onair._SessionRx(acknowledged(word))
    rx._p3_recovery = recovery_budget
    calls = readers(monkeypatch, rx)
    hold(rx)
    assert {name: call.call_count for name, call in calls.items()} == dict.fromkeys(calls, 0)


@pytest.mark.parametrize('window', ['grant', 'entry', 'uninvited', 'fallback',
                                    'disconnect', 'new-contact'])
def test_pending_and_fallback_windows_keep_legacy_readers(monkeypatch, window):
    host = acknowledged()
    if window == 'grant':
        host, _ = calling_station()
    elif window == 'entry':
        host.arq.entry_pending = True
    elif window == 'uninvited':
        host._uninvited_entry = True
    elif window == 'fallback':
        # Established P3 has no fall-back; an unanswered entry still does.
        host, _ = granted()
        host.fall_back('test fallback', rule_out=False)
        assert host.protocol == spec.Protocol.PACTOR1
    elif window == 'disconnect':
        host.arq.on_host_abort()
    else:
        host.arq._enter_connected()
        assert not host.arq._p3_entry_confirmed
    rx = onair._SessionRx(host)
    calls = readers(monkeypatch, rx)
    hold(rx)
    assert calls['markers_from_phasors'].call_count > 0
    assert calls['upgrade_scan'].call_count == 1
    if window != 'disconnect':
        assert calls['_p2_packet'].call_count == 1
        assert calls['decode_expected_burst'].call_count == 1


def test_same_receiver_resumes_after_fallback_and_cuts_after_reentry(monkeypatch):
    host, _ = granted()
    rx = onair._SessionRx(host)
    calls = readers(monkeypatch, rx)
    hold(rx)
    assert all(call.call_count > 0 for call in calls.values())
    host.fall_back('test fallback', rule_out=False)
    assert host.protocol == spec.Protocol.PACTOR1
    for call in calls.values():
        call.reset_mock()
    hold(rx)
    assert all(call.call_count > 0 for call in calls.values())
    host.protocol = spec.Protocol.PACTOR3
    host.arq.entry_pending = True
    for call in calls.values():
        call.reset_mock()
    hold(rx)
    assert all(call.call_count > 0 for call in calls.values())
    host._entry_answered()
    for call in calls.values():
        call.reset_mock()
    hold(rx)
    assert all(call.call_count == 0 for call in calls.values())


def test_direct_upgrade_scan_also_keeps_established_p3_out_of_p2(monkeypatch):
    rx = onair._SessionRx(acknowledged())
    decode = spy(monkeypatch, rx, '_p2_packet')
    rx.upgrade_scan(AUDIO)
    assert decode.call_count == 0


def test_retry_exhaustion_reopens_p2_decode_and_holds_established_p3(monkeypatch):
    host = acknowledged()
    rx = onair._SessionRx(host)
    assert not rx._legacy_receive_enabled()
    a = host.arq
    a._inflight = arq._Packet(1, b'data', 1, retries=a.cfg.max_retries)
    a._peer_asked_for_channel = True
    a._on_nak(False, answered=False)
    assert a._recovering and a.role == arq.IRS
    assert a._p3_entry_confirmed and host.protocol == spec.Protocol.PACTOR3
    burst, _ = _burst()
    rx.upgrade_scan(_window(burst).astype(np.float32))
    assert rx.count == 1
    # The peer's P2 packet is read, and cannot move a link whose entry P3 answered.
    assert host.protocol == spec.Protocol.PACTOR3 and a._recovering
    assert not bytes(host.channel(host.ptchn).rx)


@pytest.mark.parametrize('window', ['unconfirmed-turn', 'repeat-stint',
                                    'unread-handback', 'resumed-unread', 'reclaim',
                                    'mail-wait'])
def test_changeover_recovery_windows_keep_legacy_readers(monkeypatch, window):
    host = acknowledged()
    rx = onair._SessionRx(host)
    assert not rx._legacy_receive_enabled()
    a = host.arq
    a._inflight = arq._Packet(0, b'data', 1, breakin=True)
    if window == 'repeat-stint':
        a._resume_peer_stint()
        assert a._turn_ack_owed
    elif window in ('unread-handback', 'resumed-unread'):
        a._inflight.repeats = int(window == 'resumed-unread')
        a._resume_unread_turn(3)
        if window == 'resumed-unread':
            assert a._resumed_unread and a._handback_changeover is None
        else:
            assert a._handback_changeover is not None and not a._resumed_unread
        a.on_cs_emitted(arq.CS_ACK)
        assert a._turn_ack_owed
    elif window == 'mail-wait':
        a._inflight.breakin = False
        a._mail_cs4_candidate = a._inflight
        a.on_rx_cs(arq.CS_SPEED_UP)
        assert a._mail_cs4_wait == 0
    elif window == 'reclaim':
        a._inflight = None
        a.role = arq.IRS
        for _ in range(arq.RECLAIM_CODEWORDS):
            a.on_rx_cs(arq.CS_REQUEST)
        assert a._reclaiming
    else:
        assert a.unconfirmed_breakin
    calls = readers(monkeypatch, rx)
    hold(rx)
    assert all(call.call_count > 0 for call in calls.values())


def test_p4_data_owner_detaches_legacy_session_and_restores_it(monkeypatch):
    from hfmodem.shrike import p4breakintx

    audio = np.zeros(3 * FS, np.float32)
    at = round(.923 * FS)
    body = p4breakintx.changeover_packet(b'hello', 0)
    audio[at:at + len(body)] = body
    stream = Stream(audio)
    tx = Tx(stream)
    host, _ = calling_station()
    host.peer = tx
    rx = tx.sessrx = onair._SessionRx(host)
    tx.p4_link_options.p4_link_timeout = 2.1
    calls = readers(monkeypatch, rx)
    p3 = spy(monkeypatch, rx, '_p3_packet')
    take = stream.take_until
    owners = []

    def receive(end):
        owners.append(tx.sessrx)
        return take(end)

    monkeypatch.setattr(stream, 'take_until', receive)
    onair._run_p4_link(tx, stream, onair._MasterGrid(
        0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    assert owners and all(owner is None for owner in owners)
    assert any(row.get('word') == 'X27' for row in tx.p4_probe.emissions)
    assert all(call.call_count == 0 for call in (*calls.values(), p3))
    assert tx.sessrx is rx
