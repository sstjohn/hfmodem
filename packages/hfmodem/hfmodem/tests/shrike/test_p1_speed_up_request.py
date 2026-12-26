# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""PACTOR-1 speed requests at the packet and keyed-control boundaries."""

from itertools import combinations

import pytest

from hfmodem.shrike import pactor1, ptc, rxfront, spec
from hfmodem.shrike.arq import ISS, REFUSED, UNKEYED
from hfmodem.shrike.completion import Completion
from hfmodem.tests.shrike.test_p1_speed_down import Peer, _cs, _packet, irs_at_200, iss_at_200

CS1, CS2, CS4 = pactor1.CS_ACK_A, pactor1.CS_ACK_B, pactor1.CS_SPEED
LONG = b"ABCDEFGHIJKLMNOPQRST"


def _receiver():
    peer = Peer()
    host = ptc.PtcHost(peer=peer, mycall="W9SSJ")
    host.arq.on_host_listen(True)
    host.arq.on_rx_connect("K1ABC", "W9SSJ")
    peer.cs.clear()
    data = bytearray()
    host.deliver = data.extend
    return host, peer, data


def _read(host, seq, payload, baud=100, **kwargs):
    _packet(host, seq % 4, payload, baud=baud, **kwargs)
    host.arq.on_cycle()


def _request(c):
    host, peer, data = _receiver()
    for i, field in enumerate((b"a", b"b", b"c")):
        _read(host, c - 2 + i, field)
    assert peer.cs == [c & 1, 1 - (c & 1), CS4]
    assert host.p1_baud == 100 and not host.p1_reject_pending
    assert data == b"abc"
    peer.cs.clear()
    return host, peer, data


@pytest.mark.parametrize("c", range(4))
def test_missed_request_then_success(c):
    host, peer, data = _request(c)
    _read(host, c, b"c")
    host.arq.on_cycle()
    _read(host, c + 1, LONG, 200)
    _read(host, c + 1, LONG, 200)
    _read(host, c + 2, b"next", 200)
    following = 1 - (c & 1)
    assert peer.cs == [CS4, CS4, following, following, c & 1]
    assert data == b"abc" + LONG + b"next"
    assert host.p1_baud == 200 and host.arq.payload_bytes_override == 20


@pytest.mark.parametrize("c", range(4))
def test_success_without_retries(c):
    host, peer, data = _request(c)
    _read(host, c + 1, LONG, 200)
    _read(host, c + 2, b"next", 200)
    assert peer.cs == [1 - (c & 1), c & 1]
    assert data == b"abc" + LONG + b"next"


def test_a_late_copy_under_the_reject_does_not_keep_it():
    host, peer, data = _request(3)
    _read(host, 0, LONG, 200)
    _read(host, 0, b"", 200, ok=False)
    host.on_rx_event(rxfront.Event(0, "packet", "", protocol=spec.Protocol.PACTOR1,
                                   baud=200, packet=(0, 0, LONG, True)), p1_late=True)
    host.arq.on_cycle()
    assert host.p1_reject_pending
    _read(host, 0, LONG, 200)
    assert peer.cs[-1] == CS1 and not host.p1_reject_pending
    assert data == b"abc" + LONG


@pytest.mark.parametrize("c", range(4))
def test_a_refused_trial_acknowledgement_still_lets_the_reject_go(c):
    host, peer, data = _request(c)
    send = peer.send_p1_cs
    peer.send_p1_cs = lambda word: REFUSED
    _read(host, c + 1, LONG, 200)
    peer.send_p1_cs = send
    for _ in range(2):
        _read(host, c + 1, b"", 200, ok=False)
    following = 1 - (c & 1)
    assert peer.cs == [following, CS4] and host.p1_reject_pending
    _read(host, c + 1, LONG, 200)
    assert peer.cs[-1] == following and not host.p1_reject_pending
    assert data == b"abc" + LONG


def test_repeat_of_the_trial_packet_releases_the_reject():
    host, peer, data = _request(3)
    _read(host, 0, LONG, 200)
    _read(host, 0, b"", 200, ok=False)
    assert peer.cs == [CS1, CS4] and host.p1_reject_pending
    _read(host, 0, LONG, 200)
    assert peer.cs[-1] == CS1 and not host.p1_reject_pending
    _read(host, 1, b"next", 200)
    assert peer.cs[-1] == CS2 and data == b"abc" + LONG + b"next"


@pytest.mark.parametrize("c", range(4))
@pytest.mark.parametrize("late", [False, True])
def test_refusal_keeps_the_counter_for_the_short_copy(c, late):
    host, peer, data = _request(c)
    _read(host, c + 1, b"", 200, ok=False)
    host.arq.on_cycle()
    assert peer.cs == [CS4, c & 1] and not host.p1_reject_pending
    if late:
        event = rxfront.Event(0, "packet", "", protocol=spec.Protocol.PACTOR1,
                              baud=200, packet=(0, (c + 1) % 4, LONG, True))
        host.on_rx_event(event, p1_late=True)
        assert host.arq.rx_seq == c and host.p1_baud == 100
        assert data == b"abc" + LONG and peer.cs == [CS4, c & 1]
        _read(host, c + 1, b"", ok=False)
        assert peer.cs.pop() == c & 1 and not host.p1_reject_pending
    peer.cs.clear()
    _read(host, c + 1, LONG[:8])
    assert data == b"abc" + (LONG if late else LONG[:8])
    _read(host, c + 1, LONG[:8])
    _read(host, c + 2, LONG[8:16])
    _read(host, c + 3, LONG[16:] + b"next")
    following = 1 - (c & 1)
    assert peer.cs == [following, following, c & 1, following]
    assert data == b"abc" + LONG + b"next"


@pytest.mark.parametrize("c", range(4))
def test_ignored_request_counts_the_new_slow_packet(c):
    host, peer, data = _request(c)
    for i in range(1, 7):
        _read(host, c + i, bytes([64 + i]))
    assert peer.cs == [(c + i) & 1 for i in range(1, 6)] + [CS4]
    assert data == b"abcABCDEF"


def test_qrt_replacing_the_requested_packet_ends_the_request():
    host, peer, data = _request(3)
    goodbye = rxfront.Event(0, "packet", "", protocol=spec.Protocol.PACTOR1,
                            baud=100, packet=(0, spec.STATUS_QRT | 3,
                                              pactor1.qrt_field("W9SSJ", 100), True))
    send = peer.send_p1_cs
    peer.send_p1_cs = lambda word: REFUSED
    host.on_rx_event(goodbye)
    peer.send_p1_cs = send
    host.on_rx_event(goodbye)
    assert peer.cs == [CS2] and data == b"abc"


def test_refused_hold_and_decline_do_not_spend_a_try():
    host, peer, data = _request(2)
    send = peer.send_p1_cs
    for expected in (CS4, CS1):
        peer.send_p1_cs = lambda word: REFUSED
        host.arq.on_cycle()
        peer.send_p1_cs = send
        host.arq.on_cycle()
        assert peer.cs == [expected]
        peer.cs.clear()
    _read(host, 3, b"next")
    assert peer.cs == [CS2] and data == b"abcnext"


def test_backoff_caps_and_a_fast_read_restores_the_normal_wait():
    host, peer, data = _request(3)
    c = 3
    for wait in (6, 12, 24, 24):
        host.arq.on_cycle()
        host.arq.on_cycle()
        assert peer.cs == [CS4, c & 1]
        peer.cs.clear()
        for i in range(1, wait + 1):
            _read(host, c + i, b"x")
        assert peer.cs == [(c + i) & 1 for i in range(1, wait)] + [CS4]
        peer.cs.clear()
        c += wait
    _read(host, c + 1, LONG, 200)
    for i in range(2, 5):
        _read(host, c + i, b"y")
    assert peer.cs == [CS1, CS2, CS1, CS4]
    assert data == b"abc" + b"x" * 66 + LONG + b"yyy"


@pytest.mark.parametrize("gap", ["crc", "silence"])
def test_unread_restarts_the_run_and_a_repeat_adds_nothing(gap):
    host, peer, data = _receiver()
    host.arq.cfg.speed_up_after = 2
    _read(host, 1, b"a")
    if gap == "crc":
        _packet(host, 2, baud=100, ok=False)
    host.arq.on_cycle()
    _read(host, 2, b"b")
    _read(host, 2, b"b")
    _read(host, 3, b"c")
    assert peer.cs == [CS2, CS2, CS1, CS1, CS4] and data == b"abc"


@pytest.mark.parametrize("reason", ["hold", "fast", "qrt", "closing", "breakin", "robust",
                                    "p2", "p3", "p4"])
def test_other_answers_take_precedence(reason):
    host, peer, data = _receiver()
    _read(host, 1, b"a")
    _read(host, 2, b"b")
    expected = [CS2]
    bits = 0
    if reason == "hold":
        host.arq.cfg.speed_up = "hold"
    elif reason == "breakin":
        host.arq.on_host_breakin()
        expected = []
    elif reason == "closing":
        host.arq.on_host_disconnect()
        expected = []
    elif reason == "robust":
        host.robust_answering = True
        host.peer.send_robust_answer = lambda: peer.cs.append("robust")
        expected = ["robust"]
    elif reason in ("p2", "p3", "p4"):
        host.grant_pactor2 = True
        host.p4_callee = True
        bits, word = {"p2": (1, pactor1.CS_6A9), "p3": (3, pactor1.CS_59A),
                      "p4": (2, CS1)}[reason]
        expected = [word]
    if reason == "qrt":
        host.on_rx_event(rxfront.Event(0, "packet", "", protocol=spec.Protocol.PACTOR1,
                         baud=100, packet=(0, spec.STATUS_QRT | 3,
                                           pactor1.qrt_field("W9SSJ", 100), True)))
    else:
        _read(host, 3, b"c", 200 if reason == "fast" else 100, bits45=bits)
    if reason in ("closing", "breakin"):
        assert host.arq.role == ISS and peer.frames[-1][:3] == (0, 100, "BK")
    if reason in ("p2", "p3", "p4"):
        assert host.awaiting_granted_entry()
    assert peer.cs == [CS2, CS1] + expected
    assert data == (b"ab" if reason == "qrt" else b"abc")


@pytest.mark.parametrize("stage", ["ask", "hold", "decline", "accept"])
@pytest.mark.parametrize("result", [REFUSED, UNKEYED, None])
def test_only_keyed_words_change_speed_state(stage, result):
    host, peer, data = _receiver()
    _read(host, 1, b"a")
    _read(host, 2, b"b")
    if stage != "ask":
        _read(host, 3, b"c")
    if stage == "decline":
        host.arq.on_cycle()
    before = host.arq.p1_receive.speed
    pending = Completion()
    planned = []

    def send(word):
        planned.append(word)
        return pending

    peer.send_p1_cs = send
    if stage == "ask":
        _read(host, 3, b"c")
    elif stage == "accept":
        _read(host, 0, LONG, 200)
    else:
        host.arq.on_cycle()
    assert planned == [dict(ask=CS4, hold=CS4, decline=CS2, accept=CS1)[stage]]
    assert host.arq.p1_receive.speed == before
    pending.resolve(result)
    pending.check()
    assert (host.arq.p1_receive.speed == before) == (result is not None)
    assert not host.p1_reject_pending
    assert data == b"abc" + (LONG if stage == "accept" else b"")


def test_connected_reader_follows_both_rates():
    host, peer, data = _request(3)
    for seq, baud, field in ((0, 200, LONG), (1, 100, b"abcdefgh")):
        signal = pactor1.packet_signal(field, baud, packet_count=seq)
        assert host.p1_baud != baud
        event = rxfront.decode_expected_p1_packet(signal)
        assert event.baud == baud
        host.on_rx_event(event)
        host.arq.on_cycle()
        assert host.p1_baud == baud
    assert peer.cs == [CS1, CS2] and data == b"abc" + LONG + b"abcdefgh"


def _exchange(c, losses):
    sender, tx = iss_at_200()
    receiver, rx = irs_at_200()
    data = bytearray()
    receiver.deliver = data.extend
    message = bytes(range(65, 125)) * 3
    stream = tx.frames[-1][2] + message
    sender.arq.on_host_data(message)
    # Reject c-2 to reseed CS1 at each of the four possible counters.
    for _ in range((c + 1) % 4):
        seq, baud, field = tx.frames[-1]
        _read(receiver, seq, field, baud)
        sender.on_rx_event(_cs(rx.cs[-1]))
        sender.arq.on_cycle()
    rx.cs.clear()
    for slot in range(40):
        seq, baud, field = tx.frames[-1]
        if (slot, "packet") not in losses:
            _packet(receiver, seq, field, baud=baud, ok=slot != 0 and (slot, "crc") not in losses)
        receiver.arq.on_cycle()
        assert len(rx.cs) == slot + 1
        if slot == 3 and not losses:
            assert (seq, baud, rx.cs[-1]) == (c, 100, CS4)
        if slot == 4 and not losses:
            assert (seq, baud, len(field), rx.cs[-1]) == ((c + 1) % 4, 200, 20, CS2)
        before = len(tx.frames)
        if (slot, "control") not in losses:
            sender.on_rx_event(_cs(rx.cs[-1]))
        sender.arq.on_cycle()
        assert len(tx.frames) == before + 1, (losses, slot)
        assert stream.startswith(data), (losses, slot, tx.frames, rx.cs)
        if not tx.frames[-1][2] and not sender.arq._outbuf:
            break
    assert data == stream and baud == 200, (losses, tx.frames, rx.cs)
    assert sender.arq.tx_acked_bytes == len(stream)


@pytest.mark.parametrize("c", range(4))
@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_two_hosts_deliver_every_byte_through_losses(c, count):
    # Eight data slots and their controls, including the request and both retries.
    # Three losses are kept to the slots around the first 200 baud packet.
    slots = range(3, 8) if count == 3 else range(1, 9)
    events = [(slot, kind) for slot in slots for kind in ("packet", "crc", "control")]
    for losses in combinations(events, count):
        if any((slot, "crc") in losses for slot, kind in losses if kind == "packet"):
            continue
        _exchange(c, losses)
