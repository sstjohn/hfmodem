# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recorded WS8EOC 25 -> 23 byte tail, eight CS6s, then CS3 + FF.

The gateway broke in with FF only after our first new counter; the tail is
released to it after `arq.P3_CS6_TAIL_ECHOES` echoed CS6s.

Only the final FQ acknowledgement below is synthetic. The fixture preserves
the capture's bytes and integer positions; no RF or delivery claim is inferred.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from hfmodem.shrike import arq, compress, rxfront, spec
from hfmodem.shrike.ledger import PayloadLedger
from hfmodem.shrike.ptc import PtcHost
from hfmodem.winlink.client import MailClient
from hfmodem.winlink.message import compose
from hfmodem.winlink.session import B2FSession
from hfmodem.tests import evidence
from hfmodem.tests.shrike.test_p3_cs6_recovery_1203 import Wire
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle
from hfmodem.tests.shrike.p3_arq_support import control, sender


TRACE = json.loads(evidence.require_input(
    Path(__file__).parent / 'fixtures/p3-tail-ff-1205.json',
    allow_module_level=True).read_text())
FIELD = bytes.fromhex(TRACE['field_hex'])
ORIGINAL = bytes.fromhex(TRACE['host_hex'])


class DecodingPeer:
    """Counter suppression followed by the peer's persistent stream decoders."""
    def __init__(self):
        self.last = None
        self.decoder = compress.Decoder()
        self.supervisor = compress.Supervisor()
        self.delivered = bytearray()

    def receive(self, frame):
        _, _, status, data = frame
        seq = status & spec.STATUS_SEQ
        if seq != self.last:
            chars = self.decoder.feed(data, (status >> 2) & 7, spec.Protocol.PACTOR3)
            self.delivered.extend(self.supervisor.feed(chars))
            self.last = seq

    def changeover(self):
        """Its own break-in restarts the counter, as ours does."""
        self.last = None


def scene(original=ORIGINAL):
    wire = Wire()
    host = PtcHost(peer=wire, mycall='W9SSJ')
    a = host.arq
    a.role, a.dxcall = arq.ISS, 'WS8EOC'
    a._enter_connected()
    host.protocol = spec.Protocol.PACTOR3
    a.cfg.long_cycle = a.cycle_long = True
    a._sl = a._peer_sl = a._established_sl = 2
    a.on_host_data(original)
    a._next_seq = 3
    a._start_next_packet()
    assert wire.frames == [(True, 2, 3, compress.transparent(original))]
    # The two recorded CS1 repeat requests preceding the CS6 at L1058.
    for _ in range(2):
        cycle(host, 1)
    return host, wire


@pytest.mark.parametrize('separate_head', [False, True])
@pytest.mark.parametrize('original', [ORIGINAL, *(
    b'A' * 22 + bytes((byte,)) + b'Z' for byte in (0x1c, 0x1d, 0x1e))])
@pytest.mark.parametrize('accepted_long', [False, True])
@pytest.mark.parametrize('silent_slots', [0, 29])
@pytest.mark.parametrize('stall_requests', [0, 6])
def test_recorded_tail_waits_for_ff_which_confirms_it_and_sends_fq(
        separate_head, original, accepted_long, silent_slots, stall_requests):
    host, wire = scene(original)
    a = host.arq
    a.cfg.host_error_limit = 30
    field = compress.transparent(original)
    keep = 23 if original == ORIGINAL else 22
    peer = DecodingPeer()
    if accepted_long:
        peer.receive(wire.frames[0])
    message = compose('W9SSJ', 'WS8EOC', 'tail regression', b'body\r\n',
                      mid='P3TAILFF1205', date=datetime(2026, 12, 5, tzinfo=timezone.utc))
    session = B2FSession('W9SSJ', target='WS8EOC', outbox=[message])
    session.start()
    # Seed the real parser at the post-body peer turn; no outstanding proposal.
    session.feed(b'[WL2K-5.0-B2FWIHJM$]\rCMS>\r')
    assert session.feed(b'FS Y\r')  # synthetic body prepared; seed its final field above
    assert session.sent_mids == [message.mid]
    host.app = MailClient(session, a.on_host_data)
    cs6 = [e for e in TRACE['events'] if e['kind'] == 'control' and e['cs'] == 6]
    cycle(host, 6)
    assert wire.frames[-1] == (False, 2, 3, field[:keep])
    peer.receive(wire.frames[-1])
    # Class B P3-DESC-1217: synthetic repeats break the echo run, but cannot
    # invent an established-level descent without the IRS's CS5. All exact
    # original-byte, FF, FQ and uncertainty assertions below still apply.
    for _ in range(stall_requests):
        cycle(host, 1)
        peer.receive(wire.frames[-1])
        assert a._inflight.payload == field and not a._outbuf
        assert a.tx_acked_bytes == host.sent_total == 0
        assert not a.terminal_pending
    copy = (False, 2, 3, field[:keep])
    assert wire.frames[-1] == copy
    for n in range(1, len(cs6)):
        cycle(host, 6)
        assert a.state == arq.State.CONNECTED and not a.terminal_pending
        if n < arq.P3_CS6_TAIL_ECHOES:
            assert wire.frames[-1] == copy
            assert a._inflight.payload == field
        else:
            # Echoed twice: the next counter goes out idle, the tail retained.
            long, _, status, data = wire.frames[-1]
            assert (long, status & 3, data) == (False, 0, b'')
            assert a.transfer_unconfirmed['field'] == field
        peer.receive(wire.frames[-1])
        assert not a._outbuf
        assert a.tx_acked_bytes == host.sent_total == 0
    assert len(wire.frames[3:]) == 8 + stall_requests
    before_silence = len(wire.frames)
    for _ in range(silent_slots):
        host.tick()
    if silent_slots:
        assert a._host_air_errors == a._inflight.retries == silent_slots
        assert len(wire.frames) - before_silence == silent_slots
        assert a.state == arq.State.CONNECTED and not a.terminal_pending
    peer.changeover()
    if separate_head:
        control(host, 3)
        assert a.transfer_unconfirmed['field'] == field
        assert a.payload_ledger.unconfirmed == original
        assert a.tx_acked_bytes == host.sent_total == 0
    host.on_rx_event(rxfront.Event(
        TRACE['events'][-1]['start_sample'] / TRACE['sample_rate'],
        'packet', 'recorded-ff', protocol=spec.Protocol.PACTOR3,
        breakin=True, packet=(1, 0, b'FF\r', True), cycle_long=False))
    assert session.remote_ff and session.our_fq and session.done
    assert a.state == arq.State.CONNECTED and a.role == arq.IRS
    assert not a.terminal_pending
    assert bytes(a._outbuf) == b'FQ\r'
    # FF answers the whole body, whichever copy of the tail carried its end.
    assert a.transfer_unconfirmed is None and a.unconfirmed_transfers == []
    assert a.payload_ledger.unconfirmed == b'FQ\r'
    assert a.tx_acked_bytes == len(field) and host.sent_total == len(original)
    # A repeated decoded changeover must neither deliver FF nor queue FQ twice.
    host.on_rx_event(rxfront.Event(
        0, 'packet', 'repeated-ff', protocol=spec.Protocol.PACTOR3,
        breakin=True, packet=(1, 0, b'FF\r', True), cycle_long=False))
    assert bytes(a._outbuf) == b'FQ\r' and host.rcvd_total == 3
    # The application takes a normal turn and the peer confirms only its FQ.
    host.app_turns()
    a.on_rx_packet(1, b'', spec.STATUS_CHANGEOVER | 1, True,
                   protocol=spec.Protocol.PACTOR3, cycle_long=False)
    for _ in range(4):
        host.tick()
        if a.role == arq.ISS and a._inflight is not None:
            break
    assert a.role == arq.ISS
    assert a._inflight.payload == b'FQ\r'
    before_fq = bytes(peer.delivered)
    assert before_fq == (original if accepted_long else original[:22])
    peer.receive(wire.frames[-1])
    assert bytes(peer.delivered) == before_fq + b'FQ\r'
    assert peer.supervisor.blocks == []
    control(host, 1 + a._inflight.seq % 2)
    assert host.sent_total == len(original) + 3
    assert a.payload_ledger.reached == a.payload_ledger.in_order == host.sent_total
    assert a.tx_acked_bytes == len(field) + 3
    assert a.payload_ledger.unconfirmed == b''
    assert a.state == arq.State.CONNECTED
    assert all(not status & spec.STATUS_QRT for _, _, status, _ in wire.frames)
    # The mail client's normal disconnect follows the peer-decoded FQ and ACK.
    before_qrt = len(wire.frames)
    a.on_host_disconnect()
    for _ in range(4):
        host.tick()
        if any(status & spec.STATUS_QRT for _, _, status, _ in wire.frames):
            break
    assert any(status & spec.STATUS_QRT
               for _, _, status, _ in wire.frames[before_qrt:])
    assert bytes(peer.delivered) == before_fq + b'FQ\r'
    assert a.terminal_pending
    a.on_host_abort()
    assert a.transfer_unconfirmed is None
    line = host.channel(host.ptchn).link[-1]
    assert 'DISCONNECTED fm WS8EOC' in str(line)


def test_only_a_reply_to_our_mail_confirms_the_tail():
    host, wire = scene()
    a = host.arq
    message = compose('W9SSJ', 'WS8EOC', 'tail regression', b'body\r\n',
                      mid='P3TAILFF1205', date=datetime(2026, 12, 5, tzinfo=timezone.utc))
    session = B2FSession('W9SSJ', target='WS8EOC', outbox=[message])
    session.start()
    session.feed(b'[WL2K-5.0-B2FWIHJM$]\rCMS>\r')
    session.feed(b'FS Y\r')
    host.app = MailClient(session, a.on_host_data)
    cycle(host, 6)
    control(host, 3)
    for line in (b';comment\r', b'*** Error check failed on receiving B2 message\r'):
        host.deliver(line)
        assert a.transfer_unconfirmed['field'] == FIELD
        assert host.sent_total == a.tx_acked_bytes == 0


def test_a_bare_fq_leaves_the_tail_unconfirmed():
    """The same frames and answers fit a peer that took the long copy and one that took the short."""
    host, wire = scene()
    a = host.arq
    message = compose('W9SSJ', 'WS8EOC', 'tail regression', b'body\r\n',
                      mid='P3TAILFF1205', date=datetime(2026, 12, 5, tzinfo=timezone.utc))
    session = B2FSession('W9SSJ', target='WS8EOC', outbox=[message])
    session.start()
    session.feed(b'[WL2K-5.0-B2FWIHJM$]\rCMS>\r')
    session.feed(b'FS Y\r')
    session.link_confirmed = lambda: a.payload_ledger.reached
    long, short = DecodingPeer(), DecodingPeer()
    long.receive(wire.frames[0])
    host.app = MailClient(session, a.on_host_data)
    cycle(host, 6)
    for peer in long, short:
        peer.receive(wire.frames[-1])
    assert bytes(long.delivered) == ORIGINAL != bytes(short.delivered)
    control(host, 3)
    host.deliver(b'FQ\r')
    assert session.done and not session.proposals[0].confirmed
    assert a.transfer_unconfirmed['field'] == FIELD and host.sent_total == 0
    before = len(wire.frames)
    a.on_host_disconnect()
    for _ in range(8):
        host.tick()
    assert any(status & spec.STATUS_QRT for _, _, status, _ in wire.frames[before:])


def test_a_record_with_unsent_bytes_behind_the_tail_stands():
    host, wire = scene()
    a = host.arq
    cycle(host, 6)
    assert a.on_host_data(b'behind')
    control(host, 3)
    assert a.transfer_unconfirmed['suffix'] == b'behind'
    a.confirm_retained()
    assert a.transfer_unconfirmed['field'] == FIELD
    assert a.payload_ledger.unconfirmed == ORIGINAL + b'behind'
    assert host.sent_total == 0


@pytest.mark.parametrize('limit', [None, 30, 255])
def test_tail_refusal_exhaustion_ends_link_on_ordinary_budget(limit, monkeypatch):
    host, wire = scene()
    a = host.arq
    a.cfg.host_error_limit = limit
    cycle(host, 6)
    calls = []

    def refuse(*args, **kwargs):
        calls.append(args)
        return arq.REFUSED

    monkeypatch.setattr(wire, 'send_packet', refuse)
    # The first refused placement follows one unanswered actual emission.
    for _ in range(a.cfg.max_retries + 1):
        host.tick()
        assert not a.terminal_pending and a.state == arq.State.CONNECTED
    host.tick()
    assert len(calls) == a.cfg.max_retries + 1
    assert a._refused_cycles == a.cfg.max_retries + 1
    assert a._host_air_errors == (1 if limit == 30 else 0)
    assert a.terminal_pending
    assert a.payload_ledger.unconfirmed == ORIGINAL
    for _ in range(11):
        host.tick()
        assert a.state != arq.State.DISCONNECTED
    host.tick()
    assert a.state == arq.State.DISCONNECTED
    assert a.transfer_unconfirmed['field'] == FIELD
    assert a.transfer_unconfirmed['host_unconfirmed'] == ORIGINAL
    assert a.tx_acked_bytes == host.sent_total == 0


def test_safe_boundary_includes_a_previously_split_escape_continuation():
    ledger = PayloadLedger()
    original = b'\x1c' + b'A' * 21 + b'\x1eZ'
    ledger.queue(compress.transparent(original), original)
    assert ledger.settle(1) == b''  # prior field ended with SB
    assert ledger.boundary_before(1) == 1  # SIC completes that character
    assert ledger.boundary_before(23) == 22  # next SB would remain open
    assert ledger.boundary_before(24) == 24
    assert ledger.boundary_before(25) == 25


@pytest.mark.parametrize('limit,charged,closed_at', [(None, 9, 14), (30, 30, 31)])
def test_silent_tail_ends_link_on_base_maxerror_count(limit, charged, closed_at):
    host, wire = scene()
    a = host.arq
    a.cfg.host_error_limit = limit
    cycle(host, 6)
    before = len(wire.frames)
    for _ in range(charged - 1):
        host.tick()
        assert a.state == arq.State.CONNECTED and not a.terminal_pending
    assert a._inflight.retries == charged - 1
    assert len(wire.frames) - before == charged - 1
    # Same threshold as ordinary ISS in bf5e7d86f: max_retries + 1 or MAXError.
    host.tick()
    assert a.state == arq.State.DISCONNECTING and a.terminal_pending
    assert a.payload_ledger.unconfirmed == ORIGINAL and a.tx_acked_bytes == 0
    assert wire.frames[-1][2] & spec.STATUS_QRT
    for _ in range(closed_at - charged - 1):
        host.tick()
        assert a.state == arq.State.DISCONNECTING
    host.tick()
    assert a.state == arq.State.DISCONNECTED
    assert a.transfer_unconfirmed['field'] == FIELD
    assert a.transfer_unconfirmed['host_unconfirmed'] == ORIGINAL
    assert a.tx_acked_bytes == host.sent_total == 0


def test_tail_maxerror_255_keeps_air_timeout_disabled():
    host, wire = scene()
    a = host.arq
    a.cfg.host_error_limit = 255
    cycle(host, 6)
    before = len(wire.frames)
    for _ in range(100):
        host.tick()
    assert a._inflight.retries == 100
    assert len(wire.frames) - before == 100
    assert a.state == arq.State.CONNECTED and not a.terminal_pending
    assert a.payload_ledger.unconfirmed == ORIGINAL and a.tx_acked_bytes == 0


def test_capture_bytes_and_order_are_exact():
    assert len(FIELD) == 25 and len(ORIGINAL) == 24
    assert compress.transparent(ORIGINAL) == FIELD
    assert hashlib.sha256(FIELD).hexdigest() == TRACE['retained']['sha256']
    events = TRACE['events']
    assert [e['cs'] for e in events if e['kind'] == 'control'] == [6] * 8 + [3]
    assert [e['slot'] for e in events if e['kind'] == 'tx'] == list(range(100, 108))
    assert events[-1]['information_hex'] == '46460d00'
    assert events[-3]['end_sample'] == 6521123 < events[-1]['start_sample'] == 6526788


def test_held_originals_cannot_be_credited_by_later_write_including_escapes():
    ledger = PayloadLedger()
    for original in (b'first\x1c\x1e', b'second\x7d'):
        ledger.queue(compress.transparent(original), original)
        ledger.hold()
    assert ledger.confirmed == 0 and ledger.wire_pending == 0
    ledger.queue(b'FQ\r', b'FQ\r')
    with pytest.raises(ValueError):
        ledger.settle(4)
    assert ledger.settle(3) == b'FQ\r'
    assert ledger.in_order == 0 and ledger.confirmed == 3
    assert ledger.unconfirmed == b'first\x1c\x1esecond\x7d'
    assert ledger.pending == len(ledger.unconfirmed)
    ledger.retire()
    assert ledger.pending == 0 and ledger.unconfirmed == b''
    assert ledger.confirmed == 3


@pytest.mark.parametrize('keyed', [False, True])
def test_explicit_abort_keeps_unconfirmed_reply_behind_parked_tail(keyed):
    host, wire = scene()
    a = host.arq
    cycle(host, 6)
    control(host, 3)
    assert a.on_host_data(b'FQ\r')
    if keyed:
        a._take_link()
        a._start_next_packet(breakin=True)
        assert a._inflight.payload == b'FQ\r'
    a.on_host_abort()
    assert a.transfer_unconfirmed['field'] == FIELD
    assert a.transfer_unconfirmed['suffix'] == b'FQ\r'
    assert a.transfer_unconfirmed['host_unconfirmed'] == ORIGINAL + b'FQ\r'
    assert host.sent_total == 0


def test_recorded_short_sl2_confirmation_loop_is_not_cs6_tail_recovery():
    row = TRACE['short_sl2']
    field = bytes.fromhex(row['field_hex'])
    # Recorded first field, with a synthetic queued suffix to preserve backlog
    # behind the SL3 field the turn now opens on.
    backlog = b'queued application bytes' * 3
    host, wire = sender(False, payload=b';FW' + field + backlog)
    host.p3_mail_active = True
    a = host.arq
    a.cfg.long_cycle = True
    a.cycle_long = False
    a.cfg.p3_cs4_parity = False
    assert [e['cs'] for e in row['controls']] == [4] * 6 + [1]
    for i, event in enumerate(row['controls']):
        cycle(host, event['cs'])
        assert a._inflight.cs6_tail_from is None
        assert a.transfer_unconfirmed is None and not a.terminal_pending
        assert a.tx_acked_bytes == 3
        if i < 6:
            assert a._inflight.sl == 3 and a._inflight.payload == (field + backlog)[:59]
            assert a._inflight.status == row['status']
        else:
            assert a._inflight.sl == 2 and a._inflight.payload == field
            assert wire.frames[-1][2] == field
        assert a._inflight.payload + bytes(a._outbuf) == field + backlog
    assert any('mail repeated CS4' in line for line in host.log_lines)
    assert any('return to SL2' in line for line in host.log_lines)
