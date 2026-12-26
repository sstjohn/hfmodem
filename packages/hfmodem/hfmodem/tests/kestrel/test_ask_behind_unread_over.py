# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A station that wants the turn while the other's next DATA over is due.

The sender takes a turn-request behind its over as that over's acknowledgement
[see vara_arq._ask_for_turn]. Two chat stations on 2026-12-23: the caller's host
closed while the answerer had an over to go, the ask went out as that over
began, the over was not read, and the repeated ask retired its ten bytes.

Every burst here is generated. Nothing opens a device or keys a radio.
"""
import numpy as np
import pytest

from hfmodem.tests.contact.test_kestrel_pair import Channel

from .test_answerer_greets_first import pair

FS = 48000
TEXT = b''.join(b'%03d ' % n for n in range(1, 400))
#: Shorter than any DATA over, longer than any other burst but the connect request.
OVER_S = 2.5


class UnreadOver(Channel):
    """Lets the receiver act in the turnaround where the sender's over ``n`` is about to begin,
    then wipes that over up to the end of what the receiver keyed, or all of it."""

    def __init__(self, n, act, wipe='all'):
        super().__init__(None, 65536)
        self.n, self.act, self.wipe = n, act, wipe
        self.sender = None
        self.overs = 0
        self.keyed_behind = []

    def step(self):
        if self.air and self.sender is not None:
            index, start, samples = self.air[0]
            if index == self.sender and len(samples) > OVER_S * FS:
                self.overs += 1
                if self.overs == self.n:
                    self.air.popleft()
                    self._unread(1 - index, start, samples)
                    return
        super().step()

    def _unread(self, receiver, start, samples):
        peer = self.peers[receiver]
        self.active = receiver
        before = len(self.air)
        peer.runtime.transport.receiving = False
        self.act(peer)
        self.active = receiver
        peer.runtime.step(0)
        ours = [(at, len(x)) for index, at, x in self.air if index == receiver]
        self.keyed_behind = list(self.air)[before:]
        for burst in self.keyed_behind:
            # The sender was keyed: it heard none of it.
            self.air.remove(burst)
        clear = max((at + n / FS for at, n in ours), default=start)
        left = samples[max(0, int((clear - start) * FS)):] if self.wipe == 'head' else samples[:0]
        # What is heard of the over has no beginning; a wiped one is quiet.
        rest = left if len(left) else np.zeros(max(0, int((start - self.times[receiver]) * FS) + len(samples)))
        transport = peer.runtime.transport
        transport.receiving = bool(len(left))
        first = self.sample(start) + len(samples) - len(rest)
        for at in range(0, len(rest), 1024):
            block = rest[at:at + 1024]
            self.active = receiver
            self.advance(first + at + len(block))
            transport.input_clock = self.through
            peer.modem.station.on_rx_stream(block, sample_start=first + at)
            peer.tick(0)
            peer.runtime.step(0)
        transport.receiving = False


def close(peer):
    peer.command('DISCONNECT')


def write(peer):
    peer.write(b'typed meanwhile\r')


def meet(monkeypatch, bw, chat, sends, channel, text, handover=False):
    """The link up, and `text` handed to the station that sends it, from a turn of its own or one handed to it."""
    channel, caller, callee = pair(monkeypatch, bw, lambda host, line: None, channel)
    if chat:
        for peer in caller, callee:
            peer.command('CHAT ON')
    channel.until(lambda: callee.connected_at and caller.connected_at, 'link')
    sender, receiver = (callee, caller) if sends == 'answerer' else (caller, callee)
    if handover:
        receiver.write(b'hello there\r')
        channel.until(lambda: receiver.modem.station._tx_pending is not None, 'the first line')
    channel.sender = sender.index
    sender.write(text)
    return sender, receiver


CASES = [(bw, chat, sends, case) for bw in ('500', '2300', '2750') for chat in (True, False)
         for sends in ('answerer', 'caller') for case in ('second', 'only', 'handed-over')
         if bw == '500' or chat and case != 'handed-over']


@pytest.mark.parametrize('bw, chat, sends, case', CASES,
                         ids=[f"{bw}-{'chat' if chat else 'plain'}-{sends}-{case}" for bw, chat, sends, case in CASES])
def test_a_close_never_has_an_unread_over_taken_as_read(monkeypatch, bw, chat, sends, case):
    channel = UnreadOver(2 if case == 'second' else 1, close, 'all' if chat else 'head')
    text = TEXT[:600 if bw == '500' else 1500] if case == 'second' else TEXT[:10]
    sender, receiver = meet(monkeypatch, bw, chat, sends, channel, text, case == 'handed-over')

    def both_closed():
        assert sender.modem.confirmed_total <= len(receiver.received), '\n'.join(channel.trace)
        return sender.closed and receiver.closed

    channel.until(both_closed, 'the close', seconds=150)
    assert channel.overs >= channel.n
    assert bytes(receiver.received) == text[:len(receiver.received)]


@pytest.mark.parametrize('sends', ['answerer', 'caller'])
def test_text_typed_as_an_over_begins_costs_neither_side_any(monkeypatch, sends):
    channel = UnreadOver(2, write, 'head')
    text = TEXT[:600]
    sender, receiver = meet(monkeypatch, '500', True, sends, channel, text)
    channel.until(lambda: sender.settled() and receiver.settled() and len(sender.received) >= 16, 'both texts')
    assert bytes(receiver.received) == text and bytes(sender.received) == b'typed meanwhile\r'


class Unreadable(Channel):
    """From `since` on, `sender` is gone, or everything it keys is heard as noise of the same length and level."""
    def __init__(self, gone):
        super().__init__(None, 65536)
        self.gone, self.sender, self.since, self.heard = gone, None, None, 0
        self.noise = np.random.default_rng(1223)

    def receive(self, start, samples):
        # Either station can key during step(), before the channel delivers the burst.
        if self.since is not None:
            if self.active == self.sender or self.gone:
                self.advance(max(self.through, start + len(samples)))
                return
            self.heard += 1
            level = np.sqrt(np.mean(samples ** 2))
            samples = self.noise.normal(0, level, len(samples))
        super().receive(start, samples)


@pytest.mark.parametrize('gone', [True, False], ids=['gone', 'unreadable'])
@pytest.mark.parametrize('bw, chat, sends', [(bw, chat, sends) for bw in ('500', '2300', '2750')
                                             for chat in (True, False) for sends in ('answerer', 'caller')])
def test_a_close_ends_in_bounded_time_without_the_other_station(monkeypatch, bw, chat, sends, gone):
    channel = Unreadable(gone)
    text = TEXT[:600 if bw == '500' else 1500]
    sender, receiver = meet(monkeypatch, bw, chat, sends, channel, text)
    channel.until(lambda: len(receiver.received) > 0, 'the first over')
    channel.sender, channel.since = sender.index, channel.now
    close(receiver)
    channel.until(lambda: receiver.closed, 'the close', seconds=40)
    assert sender.modem.confirmed_total <= len(receiver.received)


@pytest.mark.parametrize('sends', ['answerer', 'caller'])
def test_an_abort_ends_a_close_that_waits_at_once(monkeypatch, sends):
    channel = Unreadable(False)
    sender, receiver = meet(monkeypatch, '500', True, sends, channel, TEXT[:600])
    channel.until(lambda: len(receiver.received) > 0, 'the first over')
    channel.sender, channel.since = sender.index, channel.now
    close(receiver)
    assert not receiver.closed
    asked = channel.now
    receiver.command('ABORT')
    receiver.tick(0)
    assert receiver.closed and channel.now - asked < 1


class ArrivingOver(Channel):
    """The receiver acts at the fraction `after` of the sender's over `n`, which it otherwise reads."""
    def __init__(self, n, act, after):
        super().__init__(None, 65536)
        self.n, self.act, self.after = n, act, after
        self.sender, self.overs = None, 0

    def step(self):
        if self.air and self.air[0][0] == self.sender and len(self.air[0][2]) > OVER_S * FS:
            self.overs += 1
            if self.overs == self.n:
                station = self.peers[1 - self.sender].modem.station
                hear, seen = station.on_rx_stream, [0]
                at = self.after * len(self.air[0][2])

                def on_rx_stream(samples, **where):
                    before, seen[0] = seen[0], seen[0] + len(samples)
                    if before < at <= seen[0]:
                        peer = self.peers[1 - self.sender]
                        peer.runtime.transport.receiving = True
                        self.act(peer)
                        peer.runtime.transport.receiving = False
                    return hear(samples, **where)
                station.on_rx_stream = on_rx_stream
                try:
                    super().step()
                finally:
                    del station.on_rx_stream
                return
        super().step()


@pytest.mark.parametrize('after', [.2, .5, .9])
@pytest.mark.parametrize('sends', ['answerer', 'caller'])
@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
def test_a_close_while_an_over_arrives_lets_it_be_read(monkeypatch, bw, sends, after):
    channel = ArrivingOver(2, close, after)
    text = TEXT[:600 if bw == '500' else 1500]
    sender, receiver = meet(monkeypatch, bw, True, sends, channel, text)
    credited = []

    def both_closed():
        credited.append(sender.modem.confirmed_total <= len(receiver.received))
        return sender.closed and receiver.closed

    channel.until(both_closed, 'the close', seconds=150)
    assert all(credited) and channel.overs >= 2
    assert bytes(receiver.received) == text[:len(receiver.received)]
