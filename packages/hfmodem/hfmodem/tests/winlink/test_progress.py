# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The byte counts a screen and the mail limit read, message by message."""
from concurrent.futures import Future
import threading

import pytest

from hfmodem.winlink import B2FSession, MailClient, MailMeter, compose, summarize


class Wire:
    """Two mail clients joined by queues, with our bytes acknowledged a few at a time."""

    def __init__(self, outbox=(), held=(), inbox_store=None):
        self.confirmed, self.ours, self.theirs = 0, bytearray(), bytearray()
        self.session = B2FSession('W9SSJ', target='N0CALL', outbox=list(outbox), inbox_store=inbox_store)
        self.client = MailClient(self.session, self.ours.extend)
        self.peer = MailClient(B2FSession('N0CALL', role='answering', target='W9SSJ',
                                          outbox=list(held)), self.theirs.extend)
        self.meter = MailMeter(self.client, lambda: self.confirmed)
        self.client.link_up()
        self.peer.link_up()

    def to_body(self):
        for _ in range(4):  # greeting, login and FF, proposal, FS
            self.step(4096)
        assert self.theirs.startswith(b'\x01') and self.theirs[-2] == 4

    def step(self, size=40):
        if self.theirs:
            blob = bytes(self.theirs[:size])
            del self.theirs[:size]
            self.client.on_link_data(blob)
        elif self.ours:
            blob = bytes(self.ours[:size])
            del self.ours[:size]
            self.confirmed += len(blob)
            self.peer.on_link_data(blob)
        else:
            self.session.wait_saved()
            self.peer.session.wait_saved()
            self.client.poll()
            self.peer.poll()
        return self.meter.read()


def run(wire):
    seen = []
    while not wire.client.traffic.done and len(seen) < 500:
        seen.append(wire.step())
    assert wire.client.traffic.done
    return seen


def test_each_message_rises_to_its_own_size_in_order():
    first = compose('W9SSJ', 'N0CALL', 'one', bytes(range(256)) * 2, mid='OWN000000001')
    second = compose('W9SSJ', 'N0CALL', 'two', bytes(range(255, -1, -1)) * 2, mid='OWN000000002')
    seen = run(Wire(outbox=[first, second]))
    assert [m.state for m in seen[0].outgoing] == ['waiting', 'waiting']
    assert [m.state for m in seen[-1].outgoing] == ['delivered', 'delivered']
    for i in range(2):
        counts = [p.outgoing[i].confirmed for p in seen]
        assert counts == sorted(counts) and len(set(counts)) > 5
        assert counts[-1] == seen[-1].outgoing[i].size
    assert not any(p.outgoing[1].confirmed for p in seen
                   if p.outgoing[0].confirmed < p.outgoing[0].size)
    assert all(p.queued >= 0 for p in seen) and max(p.queued for p in seen) > 500


def test_a_message_is_sent_only_once_the_other_station_goes_on_after_it():
    wire = Wire(outbox=[compose('W9SSJ', 'N0CALL', 'one', bytes(range(256)) * 2, mid='OWN000000001')])
    said = lambda: [line for line in wire.session.log_lines if line.startswith('OWN000000001: ')]
    taking = 'OWN000000001: accepted by N0CALL, sending it (FS +)'
    while not said():
        wire.step()
    while wire.ours:
        assert said() == [taking]
        wire.step()
    # A link that ends here has carried the whole body, and nobody has confirmed it.
    assert said() == [taking] and wire.meter.read().outgoing[0].state != 'delivered'
    run(wire)
    first, last = said()
    assert first == taking and last.startswith('OWN000000001: sent, N0CALL confirms it (F')


@pytest.mark.parametrize('turn', ['FF', 'FC', 'FQ'])
@pytest.mark.parametrize('count', ['complete', 'open', 'late', 'none', 'raising'])
def test_turn_after_the_body(turn, count):
    msg = compose('W9SSJ', 'N0CALL', 'one', b'hello', mid='OWN000000001')
    wire = Wire(outbox=[msg])
    client, session = wire.client, wire.session
    wire.step(4096)
    client.on_link_data(b'FS +\r')
    offer, = session.proposals
    first, last = offer.span
    assert client.answered == 1 and last == len(wire.ours)

    def read():
        if count == 'raising':
            raise RuntimeError
        return wire.confirmed

    session.link_confirmed = None if count == 'none' else read
    wire.confirmed = last if count == 'complete' else last - 1
    client.on_link_data(b'FC EM OTHER 1 1 0\r' if turn == 'FC' else (turn + '\r').encode())
    taken = turn == 'FF' or count == 'complete' or (turn == 'FC' and count == 'none')
    assert offer.confirmed is taken
    assert client.answered == 1 + (taken or turn != 'FQ')
    expected = [f'{msg.mid}: accepted by N0CALL, sending it (FS +)']
    if not taken:
        action = 'ended the exchange' if turn == 'FQ' else 'went on'
        why = ('ended the exchange without confirming it' if count in ('none', 'raising')
               else f'{action} with {last - first - 1} of {last - first} bytes confirmed')
        expected.append(f'{msg.mid}: N0CALL {why}')
    if count == 'late':
        wire.confirmed = last
        taken = True
    client.wait_saved()
    assert offer.confirmed is taken
    assert (wire.meter.read().outgoing[0].state == 'delivered') is taken
    assert client.answered == 1 + (taken or turn != 'FQ')
    if taken:
        expected.append(f'{msg.mid}: sent, N0CALL confirms it ({turn})')
        wire.confirmed = 0
    report = summarize(session)
    assert offer.confirmed is taken
    assert [line for line in session.log_lines if line.startswith(msg.mid)] == expected
    action = 'closed' if turn == 'FQ' else 'went on'
    assert (f'the far end {action} before every byte of it was confirmed' in report) is not taken


def test_a_late_count_covers_only_bodies_whose_last_byte_it_reaches():
    wire = Wire(outbox=[compose('W9SSJ', 'N0CALL', 'one', b'hello', mid=f'OWN{i:09}') for i in range(2)])
    wire.session.link_confirmed = lambda: wire.confirmed
    wire.step(4096)
    wire.client.on_link_data(b'FS ++\r')
    one, two = wire.session.proposals
    wire.confirmed = one.span[1] - 1
    wire.client.on_link_data(b'FQ\r')
    wire.confirmed += 1
    summarize(wire.session)
    assert one.confirmed and not two.confirmed and wire.client.answered == 3


def test_ff_before_the_last_body_does_not_count_for_it():
    wire = Wire(outbox=[compose('W9SSJ', 'N0CALL', 'one', b'hello', mid=f'OWN{i:09}') for i in range(6)])
    wire.step(4096)
    wire.client.on_link_data(b'FS +++++\rFF\rFS +\r')
    last = wire.session.proposals[-1]
    wire.session.link_confirmed = lambda: last.span[1]
    report = summarize(wire.session)
    assert report.count('far end FF received') == 5
    assert 'the far end took no turn after it' in report.split(f'prepared {last.mid} — ')[1]
    assert not last.confirmed


def test_a_message_of_theirs_counts_up_to_the_proposed_size():
    held = compose('N0CALL', 'W9SSJ', 'back', bytes(range(256)) * 2, mid='OWN000000003')
    wire = Wire(held=[held])
    counts = [p.incoming[0].received for p in run(wire) if p.incoming]
    assert counts == sorted(counts) and len(set(counts)) > 5
    assert counts[-1] == wire.meter.read().incoming[0].size


def test_the_last_save_can_finish_without_another_delivery():
    wire = Wire(held=[compose('N0CALL', 'W9SSJ', 'back', b'hello')])
    save = Future()
    wire.session.inbox_store.save = lambda msg, blob: save
    wire.to_body()
    assert wire.step(4096).incoming[0].state == 'saving'
    save.set_result(None)
    wire.client.wait_saved()
    assert wire.meter.read().incoming[0].state == 'saved'
    assert not wire.session.inbox and wire.session._saves


def test_reading_waits_for_no_lock():
    wire = Wire()
    read = []
    with wire.client._lock:
        reader = threading.Thread(target=lambda: read.append(wire.meter.read()), daemon=True)
        reader.start()
        reader.join(5)
    assert read
