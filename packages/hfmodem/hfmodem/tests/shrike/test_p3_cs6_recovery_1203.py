# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""CS6 tail recovery against a peer that only suppresses the last counter.

KB5LZK 20261203T054551Z: arm.log:740..930 has five SL3 long seq=3
transmissions (172 B), four CS1 repeats, then seven CS6s. Also exercise the
requested five-repeat variant. K4MSU 20261203T051106Z:893..1050 is the
171 B control: four CS1s, CS5, CS6, CS1, CS6, CS1.

The receiver deliberately has no hfmodem-specific re-cut compensation: an
SCS peer must not need that extension to avoid duplicate host delivery.
"""
import pytest

from hfmodem.shrike import arq, placement, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.p3_arq_support import Seam, control
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle


TAIL = (bytes(range(32, 127)) * 2)[:172]


class Wire(Seam):
    def __init__(self):
        super().__init__()
        self.frames = []
        self.refuse = False

    def send_packet(self, sl, payload, status, breakin=False):
        return self.emit(sl, payload, status, False)

    def send_long_packet(self, sl, payload, status):
        return self.emit(sl, payload, status, True)

    def emit(self, sl, payload, status, long):
        if self.refuse:
            return arq.REFUSED
        paths = placement.LONG_PATHS if long else placement.SPEED_PATHS
        data = bytes(payload[:paths[sl].crc_bytes - 3])
        self.frames.append((long, sl, status, data))
        return len(data)


class Peer:
    """Ordinary last-counter suppression; no inferred suffix credit."""
    def __init__(self, accepted=b''):
        self.last = 3 if accepted else 2
        self.delivered = bytearray(accepted)

    def receive(self, frame):
        _, _, status, data = frame
        seq = status & spec.STATUS_SEQ
        if seq != self.last:
            self.delivered.extend(data)
            self.last = seq
        return 1 + self.last % 2


def sender(payload=TAIL, *, queued=b'', restore=False):
    wire = Wire()
    host = PtcHost(peer=wire, mycall='W9SSJ')
    a = host.arq
    a.role, a.dxcall = arq.ISS, 'KB5LZK'
    a._enter_connected()
    host.protocol = spec.Protocol.PACTOR3
    a.cfg.p3_cs6_restore = restore
    a.cfg.long_cycle = a.cycle_long = True
    a._sl = a._peer_sl = a._established_sl = 3
    a.on_host_data(payload)
    a._next_seq = 3
    a._start_next_packet()
    a.on_host_data(queued)
    assert wire.frames[0] == (True, 3, 3, payload)
    return host, wire


def repeats(host, n=5):
    for _ in range(n):
        cycle(host, 1)
    assert host.arq.tx_acked_bytes == 0


def waiting(host, field, suffix=b''):
    """Ambiguity preserves bytes and the link, never starts an implicit QRT."""
    a = host.arq
    assert a.state == arq.State.CONNECTED and not a.terminal_pending
    assert a.tx_acked_bytes == host.sent_total == 0
    if a.role == arq.IRS:
        assert a.transfer_unconfirmed['field'] == field
        assert a.transfer_unconfirmed['suffix'] == suffix
        assert a._inflight is None and not a._outbuf
    else:
        assert a._inflight.payload == field
        assert bytes(a._outbuf) == suffix


@pytest.mark.parametrize('accepted', [False, True], ids=['tail-missed', 'tail-accepted'])
@pytest.mark.parametrize('requests', [4, 5], ids=['recorded-four-requests', 'five-requests'])
def test_tail_cs6_echoes_release_to_an_idle_without_credit(accepted, requests):
    host, wire = sender()
    a = host.arq
    repeats(host, requests)
    # The final long retry may have arrived before the first CS6, even though
    # the earlier copies drew explicit requests. Local PCM cannot decide it,
    # and the echoes release the counter either way.
    peer = Peer(TAIL if accepted else b'')
    for _ in range(arq.P3_CS6_TAIL_ECHOES):
        cycle(host, 6)
        long, sl, status, data = wire.frames[-1]
        assert (long, sl, status & 3, data) == (False, 3, 3, TAIL[:59])
        peer.receive(wire.frames[-1])
        assert a.tx_acked_bytes == host.sent_total == 0
    cycle(host, 6)
    long, sl, status, data = wire.frames[-1]
    assert (long, status & 3, data) == (False, 0, b'')
    assert a.state == arq.State.CONNECTED and not a.terminal_pending
    assert a.transfer_unconfirmed['field'] == TAIL
    # Still outstanding to the host: nothing has confirmed it.
    assert host._txbuf == a._buffer_raw == len(TAIL)
    # Later writes wait for the peer's turn, never spliced after a hole.
    a.on_host_data(b'next write')
    for _ in range(3):
        cycle(host, peer.receive(wire.frames[-1]))
        assert wire.frames[-1][3] == b''
        assert a.tx_acked_bytes == host.sent_total == 0
    assert bytes(peer.delivered) == (TAIL if accepted else TAIL[:59])
    assert host._txbuf > len(TAIL)
    control(host, 3)
    waiting(host, TAIL, b'next write')
    assert host._txbuf == 0


@pytest.mark.parametrize('accepted', [False, True], ids=['tail-missed', 'tail-accepted'])
def test_short_prefix_ack_cannot_confirm_or_requeue_omitted_tail(accepted):
    host, wire = sender()
    repeats(host)
    peer = Peer(TAIL if accepted else b'')
    cycle(host, 6)
    assert wire.frames[-1][3] == TAIL[:59]
    ack = peer.receive(wire.frames[-1])
    assert ack == 2  # identical reply from both possible histories
    cycle(host, ack)
    waiting(host, TAIL)
    assert not host.arq._outbuf
    assert bytes(peer.delivered) == (TAIL if accepted else TAIL[:59])


@pytest.mark.parametrize('accepted', [False, True])
def test_complete_tail_fitting_new_length_can_be_confirmed_once(accepted):
    tail = TAIL[:59]
    host, wire = sender(tail)
    repeats(host)
    peer = Peer(tail if accepted else b'')
    cycle(host, 6)
    assert wire.frames[-1] == (False, 3, 3, tail)
    cycle(host, peer.receive(wire.frames[-1]))
    assert not host.arq.terminal_pending
    assert host.arq.tx_acked_bytes == host.sent_total == len(tail)
    assert bytes(peer.delivered) == tail


def test_k4msu_051106_cs5_control_retains_fifo_and_distinct_ack_progress():
    tail = TAIL[:171]
    host, wire = sender(tail)
    peer = Peer()
    repeats(host, 4)
    cycle(host, 5)
    assert wire.frames[-1] == (True, 2, 3, tail[:116])
    peer.receive(wire.frames[-1])
    for cs in (6, 1, 6, 1):
        cycle(host, cs)
        peer.receive(wire.frames[-1])
    # Class B P3-ISSDOWN-1218: a stock IRS answers the packet after its CS6
    # with CS1, so each recorded CS1 acknowledges (the CS6 on c1 shows c0
    # read). The recorded CS1 on c3 that follows (arm.log:1068) repeats it.
    assert host.arq.tx_acked_bytes == host.sent_total == len(tail)
    assert host.arq.tx_seq == 3
    cycle(host, 1)
    assert host.arq.tx_seq == 3 and wire.frames[-1] == wire.frames[-2]
    assert bytes(peer.delivered) == tail
    assert not host.arq.terminal_pending


def test_recutting_then_requeuing_suffix_duplicates_with_identical_acks():
    """Negative control: an ACK is not evidence of which cut was delivered."""
    missed, accepted = Peer(), Peer(TAIL)
    prefix = (False, 3, 3, TAIL[:59])
    suffix = (False, 3, 0, TAIL[59:118])
    assert missed.receive(prefix) == accepted.receive(prefix) == 2
    assert missed.receive(suffix) == accepted.receive(suffix) == 1
    assert bytes(missed.delivered) == TAIL[:118]
    assert bytes(accepted.delivered) == TAIL + TAIL[59:118]


@pytest.mark.parametrize('answer', [2, 3, 4])
def test_ack_breakin_or_speedup_after_short_copy_preserves_original(answer):
    host, wire = sender()
    repeats(host)
    cycle(host, 6)
    control(host, answer)
    waiting(host, TAIL)
    if answer == 3:
        assert host.arq.role == arq.IRS


@pytest.mark.parametrize('restore', [False, True])
@pytest.mark.parametrize('answers', [(6, 1, 6, 1, 6, 1), (1, 5, 6, 1, 5, 6)])
def test_mixed_requests_and_host_policy_do_not_close_unconfirmed_tail(restore, answers):
    host, wire = sender(restore=restore)
    a = host.arq
    a.cfg.host_error_limit = 255
    a.cfg.p3_repeat_bound = False
    repeats(host)
    cycle(host, 6)
    start = len(wire.frames)
    for answer in answers:
        cycle(host, answer)
        waiting(host, TAIL)
    assert all(not long and status & 3 == 3 and TAIL.startswith(data)
               for long, _, status, data in wire.frames[start:]
               if not status & spec.STATUS_QRT)


def test_new_host_bytes_stay_behind_original_tail_until_peer_turn():
    host, wire = sender()
    repeats(host)
    cycle(host, 6)
    host.arq.on_host_data(b'new host bytes')
    cycle(host, 2)
    a = host.arq
    waiting(host, TAIL, b'new host bytes')
    control(host, 3)
    waiting(host, TAIL, b'new host bytes')
    assert a.transfer_unconfirmed['field'] == TAIL
    assert a.transfer_unconfirmed['suffix'] == b'new host bytes'
    a.on_host_abort()
    assert a.state == arq.State.DISCONNECTED
    assert a.transfer_unconfirmed['host_unconfirmed'] == TAIL + b'new host bytes'
    assert a.transfer_unconfirmed['host_confirmed'] == a.tx_acked_bytes == 0


@pytest.mark.parametrize('kind', ['refused', 'unmeasured'])
def test_no_confirmation_without_measured_recovery_emission(kind, monkeypatch):
    host, wire = sender(TAIL[:59])
    repeats(host)
    if kind == 'refused':
        wire.refuse = True
    else:
        monkeypatch.setattr(wire, 'send_packet', lambda *args, **kwargs: None)
    cycle(host, 6)
    control(host, 2)
    waiting(host, TAIL[:59])


def test_later_downshift_cannot_confirm_tail_that_previously_fit():
    host, wire = sender(TAIL[:59])
    repeats(host)
    cycle(host, 6)
    cycle(host, 5)
    assert wire.frames[-1] == (False, 2, 3, TAIL[:23])
    cycle(host, 2)
    waiting(host, TAIL[:59])
    assert host.arq._inflight.cs6_tail_from == 3


@pytest.mark.parametrize('refuse', [False, True])
def test_silence_and_refusals_preserve_tail_and_peer_reply_path(refuse):
    host, wire = sender()
    repeats(host)
    wire.refuse = refuse
    cycle(host, 6)
    for _ in range(arq.P3_CS6_UNSETTLED_REPEATS):
        host.tick()
    waiting(host, TAIL)


@pytest.mark.parametrize('size', [59, 172])
def test_unconfirmed_recovery_cannot_be_requeued_with_new_host_bytes(size):
    host, wire = sender(TAIL[:size])
    repeats(host)
    cycle(host, 6)
    host.arq.on_host_data(b'next write')
    host.arq.requeue_inflight()
    waiting(host, TAIL[:size], b'next write')


def test_fresh_cs6_without_repeat_history_still_acknowledges_and_advances():
    host, wire = sender()
    cycle(host, 6)
    assert host.arq.tx_acked_bytes == host.sent_total == len(TAIL)
    assert wire.frames[-1][:3] == (False, 3, 24)
    assert wire.frames[-1][3] == b''


def test_abort_preserves_full_tail_and_host_ledger():
    host, wire = sender()
    repeats(host)
    cycle(host, 6)
    host.arq.on_host_abort()
    retained = host.arq.transfer_unconfirmed
    assert retained['field'] == retained['host_unconfirmed'] == TAIL
    assert retained['host_confirmed'] == host.sent_total == 0


def test_cs5_cannot_make_repeated_cs6_a_confirmation():
    host, wire = sender(TAIL[:5])
    repeats(host)
    for answer in (6, 5, 6):
        cycle(host, answer)
        assert not host.arq.cycle_long
        assert host.arq.tx_acked_bytes == 0
        assert wire.frames[-1][2:] == (3, TAIL[:5])


def test_unmeasured_repeat_invalidates_prior_full_copy_credit(monkeypatch):
    host, wire = sender(TAIL[:59])
    repeats(host)
    cycle(host, 6)
    monkeypatch.setattr(wire, 'send_packet', lambda *args, **kwargs: None)
    cycle(host, 6)
    control(host, 2)
    waiting(host, TAIL[:59])
