# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One turn's packets count on from 0, and a receiver knows a repeat by number.

VE3KPG-80 12-20 05:33Z held its granting V27 through eight 0x20 bodies numbered
like the 0x40 body before them (243.0-258.9)."""
import pytest

from hfmodem.shrike import p4frame
from hfmodem.shrike.p4credit import ReceiptContext
from hfmodem.shrike.p4host import P4Host
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import State, announced
from hfmodem.tests.shrike.test_p4_body_credit_turns_1222 import LINE, Link, packet
from hfmodem.tests.shrike.test_p4turn import FS, machine, word

TEXT = bytes(range(48, 123)) * 3


class Receiver:
    """Takes a packet unless it is numbered like the last one it took."""

    def __init__(self, turn):
        self.turn, self.reference, self.held = turn, 3, 'V27'
        self.taken, self.dropped, self.short = [], [], None

    def hear(self, p):
        if p.kind == Kind.SHORT:
            new, self.short = p.value != self.short, p.value
        else:
            new, self.short = p.status & 3 != self.reference, None
            self.reference = p.status & 3
            (self.taken if new else self.dropped).append(p)
        if new:
            self.held = ('U27' if p.kind == Kind.SHORT and announced(p.value) is not None else
                         'X27' if self.held == 'V27' else 'V27')
        return self.held

    def exchange(self, slots, until=lambda p: False):
        turn = self.turn
        for _ in range(slots):
            p = turn.last
            cycle, answer = (3.75, 3.425) if p.kind in (Kind.LONG, Kind.CHIRP) else (1.25, .925)
            onset, due = p.stream_sample + round(answer*FS), p.stream_sample + round(cycle*FS)
            turn.observe(word(self.hear(p), onset, extent=.245, responds_to=p.stream_sample),
                         now=onset + round(.25*FS))
            if turn.state == State.DOWN:
                return
            if turn.decide(due - turn.lead) is None:
                turn.silence(due - turn.lead)
            if until(turn.keyed()):
                return


def sender(**kwargs):
    turn, queue = machine(**{**dict(data='body', breakin='stock', answer_offset=.925,
                                    long_answer_offset=3.425), **kwargs})
    turn._opening = turn._opening_source = False
    return turn, queue


def closing(p):
    return p.state == State.ISS_CLOSE


@pytest.mark.parametrize('size', [5, 31, 60, 100, 140, 180])
def test_a_close_straight_after_data_is_taken(size):
    turn, queue = sender(managed_application=True)
    queue.on_host_data(TEXT[:size])
    turn._begin_data_turn(FS)
    turn.keyed()
    peer = Receiver(turn)
    peer.exchange(40, until=lambda p: queue.tx_acked_bytes == size)
    turn.finish_application(turn.last.stream_sample + round(FS))
    peer.exchange(8)
    assert b''.join(p.payload for p in peer.taken) == TEXT[:size]
    assert not [p for p in peer.dropped if closing(p)]
    assert closing(peer.taken[-1]) and peer.taken[-1].status & 0x60 == 0x20
    assert turn.state == State.DOWN and turn.reason == 'close acknowledged'


@pytest.mark.parametrize('size', [5, 60, 100, 140])
@pytest.mark.parametrize('data', ['body', 'long'])
def test_text_behind_an_empty_offer_is_taken(size, data):
    turn, queue = sender(data=data, managed_application=True)
    queue.on_host_data(TEXT[:size])
    turn._begin_data_turn(FS)
    turn.keyed()
    peer = Receiver(turn)
    peer.exchange(40, until=lambda p: p.state == State.ISS_HOLD)
    turn._body(turn.last.stream_sample + round(1.25*FS), 0x40, State.ISS_HANDBACK)
    turn.keyed()
    queue.on_host_data(LINE)
    peer.exchange(12, until=lambda p: not turn._bytes_waiting() and not turn.outbox.inflight)
    assert LINE in [p.payload for p in peer.taken]
    assert not [p for p in peer.dropped if p.payload == LINE]


@pytest.mark.parametrize('offered', [False, True])
def test_a_word_held_over_text_in_our_turn_does_not_take_it(offered):
    turn, queue = sender(managed_application=True)
    queue.on_host_data(TEXT[:5])
    turn._begin_data_turn(FS)
    turn.keyed()
    peer = Receiver(turn)
    peer.exchange(40, until=lambda p: p.state == State.ISS_HOLD)
    if offered:
        turn._body(turn.last.stream_sample + round(1.25*FS), 0x40, State.ISS_HANDBACK)
        turn.keyed()
    queue.on_host_data(LINE)
    peer.exchange(12, until=lambda p: p.payload == LINE)
    held = peer.held
    peer.hear = lambda p: held
    peer.exchange(2)
    assert queue.tx_acked_bytes == 5
    del peer.hear
    peer.exchange(12, until=lambda p: queue.tx_acked_bytes == 5 + len(LINE))
    assert [p.payload for p in peer.taken].count(LINE) == 1


@pytest.mark.parametrize('last', range(4))
def test_data_answering_an_empty_request_is_not_numbered_like_our_last_packet(last):
    turn, queue = sender()
    turn.counter, turn.state = last, State.ISS_HOLD
    turn._idle(FS)
    turn.keyed()
    queue.on_host_data(LINE)
    turn._begin_data_turn(turn.last.stream_sample + round(1.25*FS), State.ISS_DATA_ACK)
    p = turn.keyed()
    # Nothing of ours is known to be taken, so the peer may still drop 3.
    assert (p.kind, p.payload, p.status & 3) == (Kind.BODY, LINE, 0 if last == 2 else (last + 1) % 4)


@pytest.mark.parametrize('last', range(4))
def test_data_behind_a_peers_packet_begins_a_turn_at_0(last):
    """WS8EOC-40 12-15 15:29Z 28.7: our 0x40 request, its Y27 + body, our c0
    data body, X27."""
    turn, queue = sender()
    turn.counter, turn.state = last, State.ISS_HOLD
    turn._idle(FS)
    turn.keyed()
    onset = turn.last.stream_sample + round(.925*FS)
    turn.observe(packet(Kind.BODY, onset, b'', 0x40), now=onset + round(.85*FS))
    queue.on_host_data(LINE)
    turn._begin_data_turn(turn.last.stream_sample + round(2.5*FS), State.ISS_DATA_ACK)
    assert turn.keyed().status & 3 == 0


def unanswered(count, taken=1):
    """One packet the peer took, then `count` it never answered."""
    turn, queue = sender()
    turn.state = State.ISS_HOLD
    for i in range(count + 1):
        turn.counter = (taken + i) % 4
        turn._idle(FS + i*round(1.25*FS))
        turn.keyed()
        if not i:
            turn._took_number(turn.last)
    return turn, queue, turn.last.stream_sample + round(1.25*FS)


@pytest.mark.parametrize('taken', range(4))
@pytest.mark.parametrize('heard', range(5))
@pytest.mark.parametrize('count', [1, 2, 3, 4])
def test_a_close_after_unanswered_packets_is_new_to_the_peer(count, heard, taken):
    """Whichever of them the peer took last, one of two closes in a row is new."""
    turn, _, at = unanswered(count, taken)
    reference = (taken + min(heard, count)) % 4
    turn._body(at, 0x20, State.ISS_CLOSE)
    first = turn.keyed()
    turn._repeat()
    second = turn.keyed()
    assert {first.status & 0x60, second.status & 0x60} == {0x20}
    numbers = [first.status & 3, second.status & 3]
    if count < 3:
        assert numbers[0] == numbers[1] != reference
    else:
        assert numbers[0] != numbers[1]


@pytest.mark.parametrize('count,free', [(1, True), (2, True), (3, False), (4, False)])
def test_text_waits_for_a_free_number_behind_unanswered_packets(count, free):
    turn, queue, at = unanswered(count)
    last = turn.last
    queue.on_host_data(LINE)
    turn._begin_data_turn(at)
    p = turn.keyed()
    if free:
        assert (p.payload, p.status & 3) == (LINE, (last.status + 1) % 4)
        return
    assert (p.kind, p.status, p.payload, p.repeat) == (last.kind, last.status, b'', True)
    turn._took_number(p)
    turn._begin_data_turn(at + round(1.25*FS))
    p = turn.keyed()
    assert (p.payload, p.status & 3) == (LINE, (last.status + 1) % 4)


@pytest.mark.parametrize('name', ['V27', 'Z27'])
def test_an_answer_that_takes_nothing_frees_the_number(name):
    """WS8EOC-40 12-10 stood on V27 over an offer and every idle packet behind
    it; the offer goes out again each 20 s."""
    turn, _ = sender()
    turn._heard, turn.state = 'V27', State.ISS_HOLD
    numbers = []
    for i in range(6):
        turn._idle(FS + i*round(1.25*FS))
        turn.counter = turn._next_number() if i else 0
        turn._idle(FS + i*round(1.25*FS))
        p = turn.keyed()
        numbers.append(p.status & 3)
        onset = p.stream_sample + round(.925*FS)
        turn.observe(word(name, onset, extent=.245, responds_to=p.stream_sample),
                     now=onset + round(.25*FS))
    assert numbers == [0, 1, 2, 0, 1, 2]


def test_a_turn_begins_at_0():
    turn, queue = sender()
    turn.counter = 2
    queue.on_host_data(LINE)
    turn._begin_data_turn(FS)
    assert turn.keyed().status & 3 == 0


@pytest.mark.parametrize('took,delivered', [(True, LINE + LINE), (False, LINE)])
def test_an_equal_line_is_new_once_the_peer_took_a_packet_of_ours(took, delivered):
    link = Link()
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.reply(Kind.BODY, LINE, 0, 'X27')
    link.turn._heard = 'V27'
    link.key(Kind.NORMAL, status=0x41, state=State.ISS_HOLD)
    link.word('X27' if took else 'V27')
    link.key(Kind.NORMAL, status=0x42, state=State.ISS_HOLD)
    link.reply(Kind.BODY, LINE, 0)
    assert link.delivered == delivered


def counted(host, data, status):
    frame = p4frame.decode_field(p4frame.encode_field(
        data.ljust(40, b'\x1e'), p4frame.Status.from_byte(status)), data_bytes=40)
    return host.accept(frame, counted=True, receipt_context=ReceiptContext(None, Kind.NORMAL))


@pytest.mark.parametrize('requesting,again', [(True, None), (False, LINE)])
def test_a_request_leaves_the_peers_numbering_alone(requesting, again):
    host = P4Host()
    host.begin_epoch(1)
    assert counted(host, LINE, 1) == LINE
    host.end_epoch(1, 'local acquisition', preserve_source=True, requesting=requesting)
    assert counted(host, LINE, 1) == again
    assert counted(host, b'next\r', 2) == b'next\r'


@pytest.mark.parametrize('slot,credited', [(0, True), (1, True), (2, True), (.5, False)])
def test_a_request_body_read_in_a_later_slot_takes_the_packet_its_head_answered(slot, credited):
    turn, queue = sender(managed_application=True)
    queue.on_host_data(LINE)
    turn._begin_data_turn(FS)
    sent = turn.keyed()
    onset = sent.stream_sample + round(.925*FS)
    turn.observe(word('Y27', onset, extent=.80, responds_to=sent.stream_sample),
                 now=onset + round(.25*FS))
    assert turn._request_loan is not None and not queue.tx_acked_bytes
    at = onset + round(slot*1.25*FS)
    turn.observe(packet(Kind.BODY, at, b'', 0x40), now=at + round(.85*FS))
    assert queue.tx_acked_bytes == (len(LINE) if credited else 0)
