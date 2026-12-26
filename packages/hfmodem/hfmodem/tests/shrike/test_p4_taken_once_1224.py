# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace

import pytest

from hfmodem.shrike.arq import State
from hfmodem.shrike.p4turn import Kind, State as TurnState
from hfmodem.tests.shrike.test_p4_self_pair_1215 import P4Pair
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack, short


class OfferPair(P4Pair):
    def __init__(self, sender, losses=0, both=False, *, copies=0):
        self.sender, self.peer = sender, 1 - sender
        self.losses, self.both, self.copies = losses, both, copies
        self.offer = None
        self.bursts = []
        super().__init__(block=4800)

    def record(self, side, ack):
        super().record(side, ack)
        if not ack.transmissions or self.stations[side].p4 is None:
            return
        p = self.stations[side].p4._next
        if self.offer is None:
            if side != self.sender or not p.final or not p.payload:
                return
            self.offer = p
        if self.copies:
            drop = len(self.bursts) < 2 * self.copies and (side == self.sender or self.both)
        else:
            drop = p is not self.offer and self.losses and (side == self.peer or self.both)
            if drop:
                self.losses -= 1
        if drop:
            self.transmissions[side].pop()
        self.bursts.append((side, p))

    def step(self):
        super().step()
        for i, station in enumerate(self.stations):
            received = self.received[1-i]
            assert station.flow().confirmed_original <= len(received)
            assert self.sources[i].startswith(received)

    def send(self, size, *, repeated=False, queue_at=0):
        self.command(0, 'connect', self.stations[1].ptc.mycall)
        self.until(lambda: all(s.ptc.arq.state == State.CONNECTED and s.p4 for s in self.stations))
        if size > 40:
            if self.sender == 1:
                self.until(lambda: (0, 'P4 ROBUST SHORT v13/A') in self.labels)
        elif self.sender == 0:
            # Body mode follows the granted request with a normal at c1.
            turn = self.stations[0].p4
            turn._payload_kind, turn._payload_ladder = Kind.BODY, ()
        else:
            size += 31
        text = b'A' * size if repeated else bytes(33 + i % 90 for i in range(size))
        self.command(self.sender, 'data', text)
        self.until(lambda: self.offer is not None)
        assert self.offer.status & 0x60 == 0x40
        if queue_at:
            self.until(lambda: len(self.bursts) > queue_at)
        else:
            assert self.sample < self.offer.stream_sample
        self.command(self.peer, 'data', b'return text')

    def finish(self):
        self.until(lambda: all(s.flow().confirmed_original == len(self.sources[i])
                               for i, s in enumerate(self.stations)), seconds=100)
        self.command(self.sender, 'close')
        self.check_close(self.sender)

    def check_close(self, closer):
        self.until(lambda: all(s.ptc.arq.state == State.DISCONNECTED for s in self.stations))
        assert self.stations[closer].ptc.arq.goodbye_acked
        assert self.stations[1-closer].p4.reason == 'peer closed'
        assert self.received == self.sources[::-1]
        for i, station in enumerate(self.stations):
            assert station.flow().confirmed_original == len(self.sources[i])


@pytest.mark.parametrize('sender', [0, 1], ids=['caller', 'callee'])
@pytest.mark.parametrize('both', [False, True], ids=['receiver', 'both'])
@pytest.mark.parametrize('losses', range(1, 13))
@pytest.mark.parametrize('size', [3, 23, 200], ids=['short', 'normal', 'long'])
def test_fade_from_request(sender, both, losses, size):
    pair = OfferPair(sender, losses, both)
    pair.send(size)
    assert pair.offer.kind == (Kind.LONG if size > 40 else Kind.NORMAL)
    if size <= 40:
        assert (pair.offer.status, len(pair.offer.payload)) == (0x41, size)
    pair.finish()
    side, request = pair.bursts[1]
    assert (side, request.kind, request.status, request.payload) == (pair.peer, Kind.BODY, 0x40, b'')
    assert not pair.losses
    through = losses if both else 2 * losses - 1
    for side, p in pair.bursts[1:1 + through]:
        if side == sender:
            assert (p.kind, p.level, p.status, p.payload) == (
                pair.offer.kind, pair.offer.level, pair.offer.status, pair.offer.payload)
        else:
            assert (p.kind, p.status, p.payload) == (Kind.BODY, 0x40, b'')


@pytest.mark.parametrize('sender', [0, 1], ids=['caller', 'callee'])
@pytest.mark.parametrize('both', [False, True], ids=['copies', 'both'])
@pytest.mark.parametrize('when', ['before', 'during', 'after'])
@pytest.mark.parametrize('size', [3, 23, 200], ids=['short', 'normal', 'long'])
def test_all_copies_lost(sender, both, when, size):
    copies = 6 if both else 3
    pair = OfferPair(sender, both=both, copies=copies)
    pair.send(size, queue_at={'before': 0, 'during': 2, 'after': 2 * copies}[when])
    pair.until(lambda: len(pair.bursts) > 2 * copies)
    missed = pair.bursts[:2 * copies]
    assert [side for side, _ in missed] == [sender, pair.peer] * copies
    held = missed[1][1].word
    assert held in ('V27', 'X27', 'T27', 'U27')
    assert all((p.kind, p.word) == (Kind.WORD, held) for _, p in missed[1::2])
    if size <= 40:
        assert [p.header for _, p in missed[::2]] == ['A'] + ['B'] * (copies - 1)
    assert all((p.kind, p.level, p.status, p.payload) == (
        pair.offer.kind, pair.offer.level, pair.offer.status, pair.offer.payload)
        for _, p in missed[::2])
    pair.finish()


@pytest.mark.parametrize('sender', [0, 1], ids=['caller', 'callee'])
@pytest.mark.parametrize('both', [False, True], ids=['copies', 'both'])
def test_finished_peer_asks_after_three_lost_copies(sender, both):
    pair = OfferPair(sender, both=both, copies=3)
    pair.send(23)
    pair.until(lambda: len(pair.bursts) > 6)
    recovered = pair.bursts[6][1]
    if both:
        assert (recovered.kind, recovered.header, recovered.payload) == (
            Kind.NORMAL, 'B', pair.offer.payload)
    else:
        assert (recovered.kind, recovered.value) == (Kind.SHORT, 8)
    peer = pair.stations[pair.peer].p4
    assert peer.outbox.queued
    peer.finish_application(pair.sample)
    pair.until(lambda: len(pair.bursts) > 7)
    side, request = pair.bursts[7]
    assert (side, request.kind, request.status) == (pair.peer, Kind.BODY, 0x40)
    pair.check_close(pair.peer)


@pytest.mark.parametrize('size', [200, 1200])
@pytest.mark.parametrize('both, losses', [(True, 5), *((False, n) for n in range(3, 10))])
def test_called_station_final_normal_before_reply(size, both, losses):
    pair = OfferPair(1, losses, both)
    pair.block = 480
    caller, callee = pair.stations
    pair.command(0, 'connect', callee.ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.until(lambda: any(s.p4 for s in pair.stations))
    text = bytes(65 + i % 26 for i in range(size))
    for i in range(0, size, 256):
        pair.command(1, 'data', text[i:i+256])
    pair.until(lambda: pair.received[0] == text, seconds=120)
    assert (pair.offer.kind, pair.offer.payload) == (Kind.NORMAL, text[-9:])
    pair.until(lambda: not pair.losses and callee.flow().confirmed_original == size)
    assert all((p.kind, p.status, p.payload) == (Kind.BODY, 0x40, b'')
               for side, p in pair.bursts if side == 0)
    reply = b'reply text ' * 5
    pair.command(0, 'data', reply)
    pair.until(lambda: caller.flow().confirmed_original == len(reply), seconds=90)
    assert pair.received == [text, reply]
    assert all(s.ptc.arq.state == State.CONNECTED for s in pair.stations)


def test_lost_normal_matches_opening_body_prefix():
    pair = OfferPair(1, copies=3)
    pair.send(23, repeated=True)
    pair.finish()


@pytest.mark.parametrize('idle', ['v13', 'placed-v13', 'normal'])
@pytest.mark.parametrize('unread', [False, True])
@pytest.mark.parametrize('finished', [False, True])
def test_queued_reply_waits_for_a_read(idle, unread, finished):
    turn, queue = machine(role='irs', data='long', managed_application=True, breakin='stock')
    at = 10 * FS
    first = ack_frame(at, b'', 0) if idle == 'normal' else short(at, 13)
    if idle == 'placed-v13':
        first = replace(first, observation=replace(first.observation, placed=True, header='A'))
    held = propose_ack(turn, first)
    assert held.kind == Kind.WORD
    turn.keyed()
    queue.on_host_data(b'return text')
    if finished:
        turn.finish_application(at + FS)
    cycle = round(1.25 * FS)
    if idle == 'normal':
        turn.next_offer_at = held.stream_sample + cycle
    for i in (1, 2):
        due = held.stream_sample + i * cycle
        if unread:
            packet = ack_frame(at + i * cycle, b'missing', 0x41, header='A' if i == 1 else 'B')
            obs = replace(packet.observation, frame=None, duration_s=.805, placed=True)
            turn.observe(replace(packet, observation=obs), now=obs.stream_sample)
        turn.reschedule_breakin(due - turn.lead)
        if turn.decide(due - turn.lead) is None:
            turn.silence(due - turn.lead, answer_due=due)
        reply = turn.keyed()
        assert (reply.kind, reply.word, reply.stream_sample) == (
            Kind.WORD, 'Z27' if unread and i == 2 else held.word, due)
    request = propose_ack(turn, ack_frame(at + 3 * cycle, b'missing', 0x41, header='B'))
    assert (request.kind, request.status, request.state) == (Kind.BODY, 0x40, TurnState.IRS_BREAKIN)
