# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 40 m, 2026-11-26 20:34Z, arm 9752a10c: a granted turn stays ours.

The empty peer changeover and its repeat are at log:781-790; its ordinary
SL1 counter-1 0x41 grant and pre-key repeat at :823-835. TX[43]-[45] keyed
the same CS3-headed counter-zero field, 012f57006637 (:842-876). Nothing
answered; at :894 we handed the turn back to the station that granted it.
"""
import re

import pytest

from hfmodem.shrike import arq, spec
from hfmodem.tests import evidence
from hfmodem.tests.shrike.test_p3_presence_progress_1003 import opportunity

P3 = spec.Protocol.PACTOR3
OUTBOUND = b"\x01/W9SSJ "
OPENING = (1, b"\x01/W", 0x00, True)


class Wire(arq.ArqIO):
    protocol = P3

    def __init__(self):
        self.frames, self.controls, self.delivered, self.lines = [], [], [], []
        self.refuse = False

    def send_packet(self, sl, payload, status, breakin=False):
        if self.refuse:
            return arq.REFUSED
        self.frames.append((sl, bytes(payload), status, breakin))
        return len(payload)

    def send_cs(self, word):
        self.controls.append(word)

    def deliver(self, payload):
        self.delivered.append(payload)

    def log(self, line):
        self.lines.append(line)


def receiving(**cfg):
    io = Wire()
    a = arq.PactorArq(io, arq.ArqConfig(p3_breakin_tries=3, max_retries=8, **cfg))
    a.role = arq.IRS
    a._enter_connected()
    a.breakin_bytes_override = 3
    return a, io


def packet(a, payload, status, *, breakin=False, crc=True):
    a.on_rx_packet(1, payload, status, crc, breakin=breakin,
                   protocol=P3, cycle_long=False)


@pytest.fixture
def tape():
    directory = evidence.optional_path('data/evidence/dd5ace9e018dbd62336cbe039916ad7c817d0e9bc9934f70d67f3ff75544da88')
    pattern = 'onair-*/pactor-*--9752a10c-*.log'
    logs = sorted(directory.glob(pattern))
    if not logs:
        evidence.require_input(directory / pattern)
    lines = logs[0].read_text(errors='replace').splitlines()
    packets, openings, quiet = [], [], []
    for n, line in enumerate(lines, 1):
        if not 781 <= n <= 897:
            continue
        if m := re.search(
                r'\[traffic\] RX P3 (CHANGEOVER|SL1 DATA) .*seq=(\d) '
                r'type=0 status=0x([0-9a-f]+).*\[CRC-VALID\]', line):
            payload = re.search(r'\[traffic\] RX payload \d+B hex=([0-9a-f]*) ', lines[n])
            assert payload is not None
            status = int(m[3], 16)
            assert status & spec.STATUS_SEQ == int(m[2])
            packets.append((bytes.fromhex(payload[1]), status, m[1] == 'CHANGEOVER'))
        if '[traffic] TX field (data+fill+status+CRC, before FEC)' in line:
            openings.append(bytes.fromhex(line.split('hex=')[1]))
        if m := re.search(r'presence opportunity=(3[3-5]) .*qualified=False '
                          r'source=unsupported unsupported=(\d)', line):
            quiet.append((int(m[1]), int(m[2])))
    assert packets == [(b'', 0, True)] * 2 + [(b'FS Y\r', 0x41, False)] * 2
    assert openings == [bytes.fromhex('012f57006637')] * 3
    assert quiet == [(33, 1), (34, 2), (35, 3)]
    assert not any('[traffic] RX P3 CS' in line for line in lines[822:897])
    return packets, quiet


def granted(tape, *, host_pending=False):
    a, io = receiving()
    packets, quiet = tape
    for payload, status, breakin in packets[:2]:
        packet(a, payload, status, breakin=breakin)
    a.on_cycle()
    a.on_host_data(OUTBOUND)
    if host_pending:
        a.on_host_breakin()
    for payload, status, breakin in packets[2:]:
        packet(a, payload, status, breakin=breakin)
    assert a.role == arq.IRS and a._breakin_armed
    io.controls.clear()
    opportunity(a, source='current CRC')
    assert io.frames == [OPENING]
    return a, io, quiet


@pytest.mark.parametrize('host_pending', [False, True])
def test_9752a10c_grant_keeps_keying_the_opening(tape, host_pending):
    a, io, quiet = granted(tape, host_pending=host_pending)
    for _ in quiet:
        opportunity(a)
    assert a.role == arq.ISS and a.unconfirmed_breakin
    assert a._peer_wants_us_sending
    assert io.frames == [OPENING] * 4
    assert not io.controls and a._handbacks == 0
    assert io.delivered == [b'FS Y\r']
    assert not any('resume the peer\'s turn' in line for line in io.lines)


def test_opening_retries_credit_no_bytes(tape):
    a, io, quiet = granted(tape)
    for _ in range(len(quiet) + 2):
        assert a.tx_acked_bytes == a.payload_ledger.confirmed == 0
        assert a._inflight is not None and a._inflight.seq == 0
        assert a._inflight.payload + bytes(a._outbuf) == OUTBOUND
        assert all(frame == OPENING for frame in io.frames)
        opportunity(a)


def test_peer_cs1_after_retries_acknowledges_only_the_opening(tape):
    a, io, quiet = granted(tape)
    for _ in quiet:
        opportunity(a)
    assert a.tx_acked_bytes == 0
    a.on_rx_cs(arq.CS_ACK)
    assert a.role == arq.ISS and not a.unconfirmed_breakin
    assert not a._peer_wants_us_sending
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == 3
    a.on_cycle()
    assert io.frames[-1] == (1, b'9SSJ ', 0x01, False)
    assert a._inflight.seq == 1
    assert a.tx_acked_bytes == 3 and not io.controls


def test_a_repeat_request_does_not_revoke_the_granted_opening(tape):
    a, io, quiet = granted(tape)
    for _ in quiet:
        opportunity(a)
    a.on_rx_cs(arq.CS_REQUEST)
    a.on_cycle()
    for _ in quiet:
        opportunity(a)
    assert a.role == arq.ISS and a.unconfirmed_breakin
    assert a._peer_wants_us_sending and a._handbacks == 0
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == 0
    assert all(frame == OPENING for frame in io.frames)
    assert not io.controls


@pytest.mark.parametrize('driver_owned', [False, True])
def test_granted_silence_ends_at_the_link_retry_limit_without_credit(driver_owned):
    a, io = receiving()
    a.on_host_data(OUTBOUND)
    packet(a, b'FS Y\r', 0x41)
    a.on_cycle()
    cycle = opportunity if driver_owned else lambda a: a.on_cycle()
    for _ in range(a.cfg.max_retries + 1):
        cycle(a)
        assert a.role == arq.ISS and a._handbacks == 0
        assert a.tx_acked_bytes == a.payload_ledger.confirmed == 0
    assert a._qrt_pending and not a._peer_wants_us_sending
    assert a.transfer_unconfirmed['field'] + a.transfer_unconfirmed['suffix'] == OUTBOUND
    assert not io.controls
    assert any('max retries' in line and '-> QRT' in line for line in io.lines)


def test_a_refused_take_can_lose_its_grant_before_the_turn_opens():
    a, io = receiving()
    a.on_host_data(OUTBOUND)
    packet(a, b'FS Y\r', 0x41)
    io.refuse = True
    a.on_cycle()
    assert a.role == arq.IRS and a._peer_wants_us_sending
    packet(a, b'next', 0x02)
    assert not a._peer_wants_us_sending


@pytest.mark.parametrize('ending', [
    'peer_takeover', 'peer_opening_before_take', 'disconnect', 'give_up', 'reset',
])
def test_grant_does_not_outlive_its_turn(ending):
    a, io = receiving()
    a.on_host_data(OUTBOUND)
    packet(a, b'FS Y\r', 0x41)
    if ending == 'peer_opening_before_take':
        assert a.role == arq.IRS and a._peer_wants_us_sending
        packet(a, b'', 0x00, breakin=True)
        assert not a._peer_wants_us_sending
        return
    a.on_cycle()
    assert a._peer_wants_us_sending
    if ending == 'peer_takeover':
        a.on_rx_cs(arq.CS_BREAKIN)
        assert a.role == arq.IRS
    elif ending == 'disconnect':
        a.on_host_disconnect()
    elif ending == 'give_up':
        a._give_up('retry budget')
    else:
        a.on_host_abort()
        a._enter_connected()
    assert not a._peer_wants_us_sending


@pytest.mark.parametrize('status,breakin,crc', [
    (0x41, False, False), (0xc1, False, True), (0x40, True, True),
    (0x01, False, True),
])
@pytest.mark.parametrize('role', [arq.IRS, arq.ISS])
def test_only_a_valid_ordinary_non_qrt_packet_can_grant(role, status, breakin, crc):
    a, io = receiving()
    # A pending final ACK keeps teardown from masking a wrongly latched QRT.
    io.defer_rx_close = lambda: True
    if role == arq.ISS:
        a.on_host_data(OUTBOUND)
        packet(a, b'', 0x41)
        a.on_cycle()
        assert a.role == arq.ISS and a.unconfirmed_breakin
    packet(a, b'FS Y\r', status, breakin=breakin, crc=crc)
    assert not a._peer_wants_us_sending


@pytest.mark.parametrize('driver_owned', [False, True])
def test_late_empty_grant_keeps_the_three_opening_handback(driver_owned):
    a, io = receiving()
    a.on_host_data(OUTBOUND)
    packet(a, b'', 0x41)
    a.on_cycle()
    assert a.role == arq.ISS and a.unconfirmed_breakin
    assert io.frames == [OPENING]
    packet(a, b'', 0x41)
    assert not a._peer_wants_us_sending
    cycle = opportunity if driver_owned else lambda a: a.on_cycle()
    for _ in range(a.cfg.p3_breakin_tries - 1):
        cycle(a)
    assert io.frames == [OPENING] * 3
    cycle(a)
    assert a.role == arq.IRS and a._handbacks == 1
    assert io.frames == [OPENING] * 3 and io.controls == [arq.CS_ACK]
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == 0
    assert bytes(a._outbuf) == OUTBOUND
    assert not a._qrt_pending


def test_late_data_grant_keeps_the_unacknowledged_opening():
    a, io = receiving()
    a.on_host_data(OUTBOUND)
    packet(a, b'', 0x41)
    a.on_cycle()
    assert a.role == arq.ISS and not a._peer_wants_us_sending
    packet(a, b'FS Y\r', 0x41)
    assert a._peer_wants_us_sending
    for _ in range(a.cfg.p3_breakin_tries):
        a.on_cycle()
    assert a.role == arq.ISS and a.unconfirmed_breakin
    assert io.frames == [OPENING] * 4 and not io.controls
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == 0


@pytest.mark.parametrize('role', [arq.IRS, arq.ISS])
@pytest.mark.parametrize('ending', ['disconnect', 'give_up'])
def test_a_late_grant_cannot_relatch_after_qrt(role, ending):
    a, _ = receiving()
    a.on_host_data(OUTBOUND)
    packet(a, b'FS Y\r', 0x41)
    if role == arq.ISS:
        a.on_cycle()
    assert a.role == role and a._peer_wants_us_sending
    if ending == 'disconnect':
        a.on_host_disconnect()
    else:
        a._give_up('retry budget')
    assert a._qrt_pending and not a._peer_wants_us_sending
    for payload in (b'', b'FS Y\r'):
        packet(a, payload, 0x41)
        assert a._qrt_pending and not a._peer_wants_us_sending


def test_a_late_grant_cannot_relatch_after_the_qrt_keys():
    a, io = receiving()
    a.on_host_disconnect()
    a.on_cycle()
    assert a.role == arq.ISS and a._qrt_keyed is not None
    assert io.frames[-1][2] & spec.STATUS_QRT
    for payload in (b'', b'FS Y\r'):
        packet(a, payload, 0x41)
        assert a._qrt_pending and not a._peer_wants_us_sending


@pytest.mark.parametrize('grant_path', ['peer_cs3', 'late_data_grant'])
@pytest.mark.parametrize('driver_owned', [False, True])
def test_prior_iss_packet_cannot_yield_a_granted_opening(grant_path, driver_owned):
    a, io = receiving()
    if grant_path == 'peer_cs3':
        a.role = arq.ISS
        a.on_cycle()
        packet(a, b'peer', 0x01)
        assert a._peer_asked_for_channel
        a.on_rx_cs(arq.CS_BREAKIN)
        assert a.role == arq.IRS
        assert not a._peer_asked_for_channel
        a.on_host_data(OUTBOUND)
        packet(a, b'FS Y\r', 0x41)
        a.on_cycle()
    else:
        a.on_host_data(OUTBOUND)
        a.on_host_breakin()
        packet(a, b'peer', 0x01)
        a.on_cycle()
        packet(a, b'next', 0x02)
        assert a._peer_asked_for_channel
        packet(a, b'FS Y\r', 0x42)
    assert a.role == arq.ISS and a.unconfirmed_breakin
    assert not a._peer_asked_for_channel
    io.controls.clear()
    cycle = opportunity if driver_owned else lambda a: a.on_cycle()
    for _ in range(a.cfg.max_retries + 1):
        cycle(a)
    assert a._qrt_pending and a.role == arq.ISS
    assert not a._peer_asked_for_channel and a._handbacks == 0
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == 0
    assert a.transfer_unconfirmed['field'] + a.transfer_unconfirmed['suffix'] == OUTBOUND
    assert not io.controls
    assert any('max retries' in line and '-> QRT' in line for line in io.lines)


@pytest.mark.parametrize('reply', ['silence', 'req'])
def test_host_breakin_empty_request_keeps_parent_budget_and_handback(reply):
    a, io = receiving()
    a.on_host_data(OUTBOUND)
    a.on_host_breakin()
    packet(a, b'peer', 0x01)
    a.on_cycle()
    assert a.role == arq.ISS and a.unconfirmed_breakin
    packet(a, b'', 0x41)
    assert a._peer_wants_us_sending
    if reply == 'req':
        a.on_rx_cs(arq.CS_REQUEST)
        a.on_cycle()
        for _ in range(a.cfg.p3_breakin_tries):
            opportunity(a)
        assert not a._peer_wants_us_sending
        assert a.role == arq.IRS and a._handbacks == 1
        assert io.controls == [arq.CS_ACK]
        assert bytes(a._outbuf) == OUTBOUND and not a._qrt_pending
    else:
        for _ in range(a.cfg.max_retries + 1):
            opportunity(a)
        assert a.role == arq.ISS and a.unconfirmed_breakin
        assert not a._qrt_pending and a._handbacks == 0
        assert all(frame == OPENING for frame in io.frames)
        for _ in range(arq.P3_CRC_WAIT_TICKS - a._p3_crc_wait_ticks):
            opportunity(a)
        assert a._qrt_pending and not io.controls
        assert a.transfer_unconfirmed['field'] + a.transfer_unconfirmed['suffix'] == OUTBOUND
    assert a.tx_acked_bytes == a.payload_ledger.confirmed == 0


def test_mode1_partial_physical_field_does_not_request_long_cycles():
    from hfmodem.shrike.ptc import PtcHost

    host = PtcHost()
    host.protocol = P3
    host._store('MODE', '1')
    a = host.arq
    a.role = arq.ISS
    a._enter_connected()
    a.on_host_data(b'     ')
    preview = a.next_packet()
    assert preview[:2] == (1, b'     ')
    _, status, field = host.coded_packet(*preview)
    assert field.consumed == 5 and field.bits == 10
    assert field.bits < 8 * a._payload_bytes()
    assert not status & spec.STATUS_LONG_CYCLE


@pytest.mark.parametrize('queued', [b'12345', b'123456', b'12345' + b'x' * 36, b'12345' + b'x' * 37])
def test_p2_full_sl1_field_sets_bit5_only_past_one_long_field(queued):
    a, io = receiving()
    io.protocol = spec.Protocol.PACTOR2
    a.ladder = arq.P2_LADDER
    a.role = arq.ISS
    a.on_host_data(queued)
    a.on_cycle()
    assert io.frames[-1][:2] == (1, b'12345')
    assert bool(io.frames[-1][2] & spec.STATUS_LONG_CYCLE) == (len(queued) - 5 > 36)
