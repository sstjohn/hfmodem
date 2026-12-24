# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Every byte of an ARDOP stream reaches the host once, however its payloads are repeated."""

from __future__ import annotations

import random

import pytest

from hfmodem.besra.arq import session as S
from hfmodem.winlink import B2FSession, MailClient, compose

from . import test_arq_robustness as lossy
from .test_arq_session import Pair

STREAM = random.Random(615).randbytes(1024)
RUN = b"=" * 1024
SHORT, LONG = 0x48, 0x40            # 16 and 64 bytes a frame


class Peer:
    """The sending end by hand: each `send` is one readable frame, by position in a stream."""

    def __init__(self, stream: bytes = STREAM) -> None:
        self.stream = stream
        self.pair = Pair()
        self.pair.connect()
        self.irs, self.host = self.pair.responder, self.pair.obs_b.received

    def answer(self, ft: int, payload: bytes = b"", ok: bool = True, **kw) -> int | None:
        self.pair.relay.log.clear()
        self.irs.on_receive(ft, payload, self.irs._session, ok, **kw)
        self.pair.relay.q.clear()
        return self.pair.relay.log[0][1] if self.pair.relay.log else None

    def send(self, ft: int, start: int, end: int) -> None:
        assert S._is_dataack(self.answer(ft, self.stream[start:end]))

    def garble(self, ft: int) -> None:
        """A frame of which only the header is read."""
        assert S._is_datanak(self.answer(ft, ok=False, header_only=True))

    def turn_round(self) -> None:
        """This end takes the link, says nothing, and gives it back."""
        self.irs._begin_break()
        self.answer(S.DATAACK_MAX)
        self.answer(S.BREAK)


@pytest.mark.parametrize("bit", [0, 1], ids=["same bit", "changed bit"])
@pytest.mark.parametrize("first, mode, start, end", [
    (SHORT, 0x42, 0, 16), (LONG, SHORT, 0, 16), (SHORT, LONG, 0, 64),
    (SHORT, 0x42, 16, 32), (LONG, SHORT, 64, 80), (SHORT, LONG, 16, 80),
], ids=[f"{what}, {size}" for what in ("repeat", "new")
        for size in ("same size", "shorter", "longer")])
def test_a_payload_in_another_mode_is_placed_by_its_bytes(bit, first, mode, start, end):
    peer = Peer()
    peer.send(first, 0, 16 if first == SHORT else 64)
    peer.garble(first)
    peer.send(mode + bit, start, end)
    after = LONG + (not bit)
    peer.send(after, end, end + 64)
    assert bytes(peer.host) == STREAM[:end + 64]


@pytest.mark.parametrize("frames, total", [
    pytest.param([(LONG, 0, 20), (LONG, 0, 60), (LONG + 1, 60, 80)], 80, id="grown in one mode"),
    pytest.param([(LONG, 0, 64), (SHORT, 0, 16), (SHORT + 1, 16, 32), (SHORT, 32, 48),
                  (SHORT + 1, 48, 64), (SHORT, 64, 80)], 80, id="cut into four"),
    pytest.param([(LONG, 0, 64), (SHORT, 0, 16), (LONG, 0, 64), (LONG + 1, 64, 90)], 90,
                 id="shorter, then the first copy again"),
    pytest.param([(LONG, 0, 64), (0x42, 0, 16), (SHORT, 0, 9), (LONG + 1, 9, 73)], 73,
                 id="shorter twice, then past the overlap"),
    pytest.param([(LONG, 0, 64), (LONG,), (SHORT + 1, 0, 16), (SHORT, 16, 32), (LONG + 1, 32, 96)], 96,
                 id="cut with the bit changed"),
    pytest.param([(LONG, 0, 64), (SHORT, 0, 16), (SHORT, 16, 32), (LONG, 32, 96)], 96,
                 id="cut with the bit never changing"),
])
def test_an_overlap_is_remembered_across_repeats(frames, total):
    peer = Peer()
    for ft, *span in frames:
        peer.send(ft, *span) if span else peer.garble(ft)
    assert bytes(peer.host) == STREAM[:total]


@pytest.mark.parametrize("frames, total", [
    pytest.param([(LONG, 0, 64), (LONG + 1, 64, 128), (LONG, 128, 192)], 192, id="one mode"),
    pytest.param([(LONG, 0, 64), (SHORT + 1, 64, 80), (LONG, 80, 144)], 144, id="mode changes"),
    pytest.param([(LONG, 0, 64), (SHORT, 0, 16), (SHORT + 1, 16, 32)], 64, id="repeat cut short"),
])
def test_a_run_of_one_character_follows_the_bit(frames, total):
    peer = Peer(RUN)
    for frame in frames:
        peer.send(*frame)
    assert bytes(peer.host) == RUN[:total]


def test_equal_lines_on_alternate_bits_are_all_delivered():
    peer = Peer()
    for ft in (LONG, LONG + 1, LONG):
        peer.send(ft, 0, 40)
    assert bytes(peer.host) == STREAM[:40] * 3


def test_equal_text_after_an_idle_is_new():
    peer = Peer()
    peer.send(LONG, 0, 40)
    peer.answer(S.IDLE)
    peer.answer(S.IDLE)
    peer.send(LONG, 0, 40)
    assert bytes(peer.host) == STREAM[:40] * 2


@pytest.mark.parametrize("ft", [LONG, LONG + 1, 0x50])
def test_an_unsettled_payload_repeated_after_a_reversal_is_delivered_once(ft):
    peer = Peer()
    peer.send(LONG, 0, 64)
    peer.turn_round()
    peer.send(ft, 0, 64)
    peer.send(LONG + (not ft & 1), 64, 128)
    assert bytes(peer.host) == STREAM[:128]


def test_a_reply_that_begins_like_the_one_before_the_turn_is_whole():
    peer = Peer()
    peer.send(LONG, 0, 40)
    peer.irs.queue_data(b"over to you")
    assert peer.answer(S.IDLE) == S.BREAK
    for control in (S.DATAACK_MAX, S.DATAACK_MAX, S.BREAK):
        peer.answer(control)
    peer.send(LONG + 1, 0, 60)
    assert bytes(peer.host) == STREAM[:40] + STREAM[:60]


@pytest.mark.parametrize("bandwidth", [500, 2000])
@pytest.mark.parametrize("size", [16, 32, 64, 128, 256])
def test_equal_records_on_a_clean_link_all_arrive_up_the_ladder(size, bandwidth):
    record = random.Random(size).randbytes(size).hex().encode()[:size - 1] + b"\n"
    pair = lossy.Pair(bandwidth=bandwidth, timeout_s=300.)
    pair.connect()
    pair.caller.queue_data(record * (4096 // size))
    pair.run(120.0)
    modes = {ft | 1 for who, ft in pair.relay.log if S._is_data(ft)}
    assert len(modes) > 2
    assert bytes(pair.obs_b.received) == record * (4096 // size)


@pytest.mark.parametrize("unread", [0, 2])
def test_a_chat_line_sent_twice_arrives_twice(unread):
    line = b"Did you get my last message Bob?\r\n"
    peer = Peer(line)
    peer.send(0x50, 0, len(line))
    for _ in range(unread):
        assert S._is_datanak(peer.answer(0x51, ok=False))
    peer.send(LONG + 1, 0, len(line))
    assert bytes(peer.host) == line * 2


def test_an_overlap_is_remembered_across_a_reversal():
    peer = Peer()
    peer.send(LONG, 0, 64)
    peer.irs.request_break()
    peer.send(SHORT, 0, 16)
    assert peer.answer(SHORT + 1, STREAM[16:32]) == S.BREAK
    peer.answer(S.DATAACK_MAX)
    peer.answer(S.BREAK)
    peer.send(SHORT, 16, 32)
    peer.send(LONG + 1, 32, 96)
    assert bytes(peer.host) == STREAM[:96]


def test_a_new_link_starts_a_new_stream():
    peer = Peer()
    peer.send(LONG, 0, 64)
    peer.irs.abort()
    peer.pair.caller.abort()
    peer.pair.connect()
    peer.send(LONG, 0, 64)
    assert bytes(peer.host) == STREAM[:64] * 2


def test_an_unreadable_repeat_in_another_mode_is_not_acknowledged():
    """It may carry bytes the first copy did not."""
    peer = Peer()
    peer.send(SHORT, 0, 16)
    assert S._is_datanak(peer.answer(LONG, ok=False))
    peer.irs.request_break()
    assert S._is_datanak(peer.answer(LONG, ok=False))
    peer.send(LONG, 0, 64)
    assert bytes(peer.host) == STREAM[:64]


def test_the_sender_keeps_its_bit_through_mode_changes_and_advances_it_on_an_ack():
    pair = Pair()
    pair.connect()
    iss = pair.caller
    iss._rung = 2
    iss.queue_data(STREAM)
    bits = [iss._last_data_type & 1]
    for reply in (S.DATANAK_MIN, S.DATANAK_MIN, S.DATAACK_MIN):
        iss.on_receive(reply, b"", iss._session, True)
        bits.append(iss._last_data_type & 1)
    assert iss._rung == 0
    assert bits == [0, 0, 0, 1]


@pytest.mark.parametrize("sender", ["W9SSJ", "K7ABC"])
def test_a_message_survives_lost_acks_and_mode_drops_byte_for_byte(sender):
    body = random.Random(92).randbytes(3000).hex().encode()
    message = compose(sender, "SMTP:op@example.net", "compressed block", body)
    pair = lossy.Pair()
    clients = []
    for call, far, arq, obs in (("W9SSJ", "K7ABC", pair.caller, pair.obs_a),
                                ("K7ABC", "W9SSJ", pair.responder, pair.obs_b)):
        mail = B2FSession(call, role="calling" if call == "W9SSJ" else "answering",
                          target=far, outbox=[message] if call == sender else [])
        client = MailClient(mail, arq.queue_data)
        obs.data_received = lambda kind, blob, client=client: client.on_link_data(blob)
        clients.append(client)

    # Every third data frame loses its ACK, and its repeat is heard only as a header.
    sent, drops = [0], []
    owed = {"ack": False, "guess": False}

    def guess(seq, who, ft):
        if who != sender or not S._is_data(ft):
            return None
        if owed["guess"]:
            owed["guess"] = False
            drops.append(ft)
            return ft
        sent[0] += 1
        owed["ack"] = sent[0] % 3 == 0
        return None

    def drop(seq, who, ft):
        if who != sender and S._is_dataack(ft) and owed["ack"]:
            owed["ack"], owed["guess"] = False, True
            return True
        return False

    pair.relay.guess, pair.relay.drop = guess, drop
    pair.connect()
    for client in clients:
        client.link_up()
    for _ in range(600):
        pair.run(5.0)
        if all(client.done for client in clients):
            break
    assert all(c.done and not c.session.failure for c in clients), \
        [c.session.failure for c in clients]
    received = clients[sender == "W9SSJ"].session.inbox
    assert [m.render() for m in received] == [message.render()]
    assert len(drops) > 10 and len({ft | 1 for ft in drops}) > 1
