# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The answering station speaks first: it writes its greeting the moment its
host reports CONNECTED, as a Winlink gateway does and as the station listener's
mail answer does.

Two production stacks on the pair channel of ``test_kestrel_pair``, each behind
a plain VARA host application rather than the chat client. At BW2300 the 512-byte
greeting stalled at its first over: our caller answered it with the 32-symbol
frame 60/(1 + 62*step) it keys at a callee's first over, and the answerer read
that frame unasked only at BW500, so it queried an answered over until the link
closed.
"""
from collections import deque
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from hfmodem.kestrel.host.audio_runtime import AudioHostRuntime
from hfmodem.kestrel.host.server import HostSession
from hfmodem.kestrel.vara import vara_arq as arq
from hfmodem.tests.contact.test_kestrel_pair import Channel, Stream, Transport
from hfmodem.winlink import B2FSession, MailClient, compose

CALLER, CALLEE = 'N0CALL', 'N1CALL-10'
GATEWAY_GREETING = b'[WL2K-5.0-B2FWIHJM$]\r;PQ: 23753528\rCMS via N1CALL >\r'
BINARY = bytes(range(256)) * 2


class PairChannel(Channel):
    """The pair channel, by default with one more rule: a station hears nothing
    it was sent while it was itself keyed. Without the rule every burst is
    delivered in turn, so a peer's repeat keyed under our over reaches us after
    it."""

    def __init__(self, half_duplex=True):
        super().__init__(None, 65536)
        self.half_duplex = half_duplex
        self.keyed = ([], [])
        self.trace = deque()

    def step(self):
        if self.half_duplex and self.air:
            sender, start, samples = self.air[0]
            end = start + len(samples) / 48000
            if any(on < end and start < off for on, off in self.keyed[1 - sender]):
                self.air.popleft()
                return
        super().step()


class KeyedTransport(Transport):
    def tx(self, samples):
        start = self.channel.clock()
        self.channel.keyed[self.index].append((start, start + len(samples) / 48000))
        super().tx(samples)


class Host:
    """A VARA host application on one end of the channel: it reads the command
    and data sockets at every step and answers through ``on_line``."""

    def __init__(self, channel, call, bw, on_line=lambda host, line: None):
        self.call, self.channel, self.index = call, channel, len(channel.peers)
        channel.active = self.index
        self.runtime = AudioHostRuntime(KeyedTransport(channel, self.index), clock=channel.clock)
        self.modem = self.runtime.modem_factory()
        self.command_socket, self.data_socket = Stream(), Stream()
        self.host = HostSession(Stream(self.command_socket.pending.extend),
                                Stream(self.data_socket.pending.extend), self.modem)
        self.modem.start(self.host)
        # The pair channel steps a peer through its session and client.
        self.session = self.client = self
        self.said, self.received, self.written, self.written_at = [], bytearray(), bytearray(), []
        self.connected_at = self.on_data = None
        self.on_line = on_line
        channel.peers.append(self)
        for command in (f'MYCALL {call}', f'BW{bw}'):
            self.command(command)

    def command(self, text):
        self.channel.active = self.index
        self.host._dispatch(text)
        self.modem.poll()

    def write(self, data):
        self.channel.active = self.index
        self.written_at.append((self.channel.now, len(self.received)))
        self.written += data
        self.modem.transmit(data)

    def tick(self, _):
        lines = bytes(self.command_socket.pending)
        self.command_socket.pending.clear()
        for line in filter(None, lines.decode('ascii').split('\r')):
            self.said.append(line)
            if line.startswith('CONNECTED'):
                self.connected_at = self.channel.now
            self.on_line(self, line)
        data = bytes(self.data_socket.pending)
        self.data_socket.pending.clear()
        self.received += data
        if data and self.on_data:
            self.on_data(data)

    @property
    def closed(self):
        return 'DISCONNECTED' in self.said

    def settled(self):
        return (self.modem.station.pending_bytes == 0 and self.modem.discarded_total == 0
                and self.modem.accepted_total == self.modem.confirmed_total)


def pair(monkeypatch, bw, answer, channel=None):
    channel = channel or PairChannel()
    monkeypatch.setattr(arq, 'time', SimpleNamespace(monotonic=channel.clock))
    callee = Host(channel, CALLEE, bw, answer)
    caller = Host(channel, CALLER, bw)
    callee.command('LISTEN ON')
    caller.command(f'CONNECT {CALLER} {CALLEE}')
    return channel, caller, callee


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('greeting', [GATEWAY_GREETING, BINARY], ids=['gateway', 'binary512'])
def test_a_greeting_written_at_connected_is_delivered_before_the_callers_reply(monkeypatch, bw, greeting):
    def answer(host, line):
        if line.startswith('CONNECTED'):
            host.write(greeting)

    channel, caller, callee = pair(monkeypatch, bw, answer)
    channel.until(lambda: len(caller.received) >= len(greeting), 'greeting')
    assert bytes(caller.received) == greeting
    assert f'CONNECTED {CALLER} {CALLEE} {bw}' in callee.said
    assert callee.written_at == [(callee.connected_at, 0)]
    reply = BINARY[::-1]
    caller.write(reply)
    channel.until(lambda: len(callee.received) >= len(reply), 'reply')
    caller.command('DISCONNECT')
    channel.until(lambda: caller.closed and callee.closed, 'close')
    assert bytes(caller.received) == greeting and bytes(callee.received) == reply
    assert caller.settled() and callee.settled()


def _message(sender, recipient, mid, seed):
    body = bytes(range(256)) + bytes((seed * i) % 251 for i in range(400))
    return compose(sender, recipient, 'answerer first', body, mid=mid,
                   date=datetime(2026, 12, 17, tzinfo=timezone.utc))


def exchange_mail(monkeypatch, bw, channel=None):
    outgoing = _message(CALLER, CALLEE, 'CALLERMAIL01', 7)
    incoming = _message(CALLEE, CALLER, 'ANSWERMAIL01', 11)
    calling = B2FSession(CALLER, role='calling', target=CALLEE, client_sid='Pat-1.0.0',
                         outbox=[outgoing])
    answering = B2FSession(CALLEE, role='answering', target=CALLER, client_sid='LOCAL-7.3',
                           outbox=[incoming])
    clients = {}

    def answer(host, line):
        if line.startswith('CONNECTED'):
            clients['answering'] = client = MailClient(answering, host.write)
            host.on_data = client.on_link_data
            client.link_up()

    channel, caller, callee = pair(monkeypatch, bw, answer, channel)
    clients['calling'] = client = MailClient(calling, caller.write)
    caller.on_data = client.on_link_data
    client.link_up()
    assert not caller.written_at

    def closed():
        if ('answering' in clients and clients['answering'].done and callee.settled()
                and 'DISCONNECT' not in clients):
            clients['DISCONNECT'] = callee.command('DISCONNECT')
        return caller.closed and callee.closed

    channel.until(closed, 'mail exchange', seconds=600)
    assert callee.written_at[0] == (callee.connected_at, 0)
    assert caller.written_at[0][1] > 0
    assert calling.done and answering.done and not calling.failure and not answering.failure
    assert [m.render() for m in calling.inbox] == [incoming.render()]
    assert [m.render() for m in answering.inbox] == [outgoing.render()]
    assert calling.sent_mids == [outgoing.mid] and answering.sent_mids == [incoming.mid]
    assert caller.settled() and callee.settled()
    assert bytes(callee.received) == bytes(caller.written)
    assert bytes(caller.received) == bytes(callee.written)
    return channel


@pytest.mark.parametrize('bw', ['500', '2300'])
def test_a_pat_shaped_caller_exchanges_mail_with_the_answering_station(monkeypatch, bw):
    """Pat's B2F caller sends nothing until the answerer's SID and prompt. The
    answerer closes once its session is done and its modem has drained, as the
    station listener's mail answer does."""
    exchange_mail(monkeypatch, bw)


def test_a_grant_repeated_under_our_over_is_not_its_answer(monkeypatch):
    """The pair channel without the half-duplex rule delivers the answerer's
    repeated grant, keyed while our first over after it was on the air, behind
    that over. Credited as its answer, it slipped every later answer by one
    over, and a 20-byte final over the answerer never read was counted
    delivered."""
    channel = exchange_mail(monkeypatch, '2300', PairChannel(half_duplex=False))
    assert any('not its answer' in line for line in channel.trace)
