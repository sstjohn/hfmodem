# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two current chat stacks through rendered audio, without radio hardware.

The host sockets are deterministic in-memory byte streams; neither application
messages nor modem replies are invented. The stations share a sample clock.
Each hears the peer only outside its own keyed intervals, in 1024-sample
blocks and as bracketed audio. AudioHostRuntime supplies the retry cadence.
"""
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.mailroom.chat import ChatRows
from hfmodem.contact import vchat as v
from hfmodem.contact.bbs import HostCatalog
from hfmodem.kestrel.host.server import HostSession
from hfmodem.kestrel.host.audio_runtime import AudioHostRuntime
from hfmodem.kestrel.vara import vara_arq as arq


@pytest.mark.parametrize('snr,wire', [(125., '<R+99>'), (-125., '<R-99>'), (12.4, '<R+12>')])
def test_opening_report_fits_observed_two_digit_field(snr, wire):
    from hfmodem.tests.contact.test_vchat import Desk

    desk = Desk()
    desk.hear(f'SN {snr}', 'CONNECTED W9SSJ N1CALL 500')
    desk.flow.opening()
    assert desk.texts[-1] == f'{len("de W9SSJ " + wire)} de W9SSJ {wire}'
    assert desk.host.client.snr == snr


class Stream:
    def __init__(self, send=lambda data: None, chunk=65536):
        self.sendall = send
        self.pending = bytearray()
        self.chunk = chunk

    def recv(self, size):
        n = min(size, self.chunk, len(self.pending))
        result = bytes(self.pending[:n])
        del self.pending[:n]
        return result

    def close(self):
        pass


class Channel:
    def __init__(self, snr, chunk, lose_request=False):
        self.times = [1000., 1000.]
        self.through = 0
        self.listening = False
        self.active = 0
        self.snr, self.chunk = snr, chunk
        self.rng = np.random.default_rng(1025)
        self.air = deque()
        self.peers = []
        self.trace = deque(maxlen=300)
        self.lose_request = lose_request
        self.dropped = 0

    def clock(self):
        if self.listening:
            return self.epoch + self.through / 48000
        return self.times[self.active]

    @property
    def now(self):
        return max(self.times)

    # Both inputs use the same sample numbers, including time spent keyed.
    epoch = 999.5

    def sample(self, at):
        return round((at - self.epoch) * 48000)

    def advance(self, end):
        self.through = end
        for i, clock in enumerate(self.times):
            self.times[i] = max(clock, self.epoch + end / 48000)

    def receive(self, start, samples):
        receiver = self.peers[self.active]
        transport = receiver.runtime.transport
        station = receiver.modem.station
        transport.receiving = False
        end = start + len(samples)
        at = max(self.through, start - 24000)
        # A queued burst can end inside this one. Resume at its actual end.
        while at < end:
            stop = end + 12000
            if self.air:
                _, on, keyed = self.air[0]
                on = self.sample(on)
                if on <= at:
                    if on + len(keyed) > end:
                        break
                    at = max(at, on + len(keyed))
                    self.air.popleft()
                    continue
                stop = min(stop, on)
            part = samples[max(0, at - start):stop - start]
            block = np.pad(part, (max(0, start - at), max(0, stop - end)))
            if self.snr is not None:
                power = np.mean(samples ** 2) / 10 ** (self.snr / 10)
                block += self.rng.normal(0, np.sqrt(power), len(block))
            first = at
            for offset in range(0, len(block), 1024):
                chunk = block[offset:offset + 1024]
                self.advance(at + len(chunk))
                transport.input_clock = self.through
                self.listening = True
                station.on_rx_stream(chunk, sample_start=at)
                at = self.through
                if self.air and self.sample(self.air[0][1]) <= at:
                    break
            station.on_rx_audio(block[:at - first], sample_start=first)
            station.on_rx_stream(np.empty(0), flush=True)
            self.listening = False
        self.advance(max(self.through, end))

    def step(self):
        for index, peer in enumerate(self.peers):
            self.active = index
            peer.session.tick(0)
            while peer.client.command_socket.pending or peer.client.data_socket.pending:
                peer.session.tick(0)
            peer.runtime.transport.receiving = bool(self.air)
            peer.runtime.step(0)
        if self.air:
            sender, start, samples = self.air.popleft()
            if self.lose_request and sender == 0 and not self.dropped:
                assert self.peers[sender].modem.station.connect_request_pending
                self.dropped += 1
                self.advance(self.sample(start) + len(samples))
                return
            self.active = 1 - sender
            self.receive(self.sample(start), samples)
        else:
            start = self.sample(self.now)
            self.advance(start + 4800)
            for index, peer in enumerate(self.peers):
                self.active = index
                peer.runtime.transport.input_clock = self.through
                peer.modem.station.on_rx_stream(np.zeros(4800), sample_start=start)

    def until(self, predicate, label, seconds=240):
        deadline = self.now + seconds
        for _ in range(10000):
            if predicate():
                return
            if self.now >= deadline:
                break
            self.step()
        state = [(p.call, p.modem.station.state, p.modem.station.turn,
                  p.modem.station.pending_bytes, p.said[-3:]) for p in self.peers]
        pytest.fail(f'{label} timed out at {self.now:.1f}: {state}\n' + '\n'.join(self.trace))


class Transport(arq.VaraIO):
    # Every station transport indexes its input on one continuous clock that
    # survives the modem replacing its station; the shared receive context
    # classifies frames on that clock.
    receiving = False
    input_clock = 0

    def __init__(self, channel, index):
        self.channel, self.index = channel, index

    def tx(self, samples):
        self.channel.listening = False
        start = self.channel.times[self.index]
        air = self.channel.air
        pos = next((i for i, (_, on, _) in enumerate(air) if on > start), len(air))
        air.insert(pos, (self.index, start, np.asarray(samples, float).copy()))
        self.channel.times[self.index] += len(samples) / 48000

    def log(self, text):
        self.channel.trace.append(f'{self.index}: {text}')

    def next_rx_burst(self, timeout, hs):
        return None


class Peer:
    def __init__(self, channel, call, bw, directory, catalog, **session_options):
        self.call = call
        self.channel, self.index = channel, len(channel.peers)
        channel.active = self.index
        self.runtime = AudioHostRuntime(Transport(channel, len(channel.peers)), clock=channel.clock)
        self.modem = self.runtime.modem_factory()
        command, data = Stream(chunk=channel.chunk), Stream(chunk=channel.chunk)
        host = HostSession(Stream(command.pending.extend), Stream(data.pending.extend), self.modem)
        self.modem.start(host)

        def dispatch(blob):
            for line in blob.decode('ascii').split('\r'):
                if line:
                    host._dispatch(line)
            self.modem.poll()

        command.sendall = dispatch
        data.sendall = self.modem.transmit

        def ready(streams, timeout):
            waiting = [s for s in streams if s.pending]
            if not waiting:
                channel.times[self.index] += timeout
            return waiting

        self.client = v.Client(command, data, clock=channel.clock,
                               ready=ready)
        self.client.initialize(call, bw)
        self.flow = v.Flow(self.client, lambda hz: None)
        self.mailbox = ChatRows(directory)
        self.said, self.events, self.notices = [], [], []
        self.session = v.Session(self.client, self.flow, say=self.said.append,
                                 mailbox=self.mailbox, bandwidth=bw, bbs_catalog=catalog,
                                 emit=lambda kind, **detail: self.notices.append((kind, detail)),
                                 line_state=lambda: False, **session_options)

        def event(item):
            self.events.append(item)
            self.session.handle(item)

        self.client.event = event
        self.session.monitor()
        channel.peers.append(self)

    def command(self, text):
        self.channel.active = self.index
        return self.session.command(text)


@pytest.mark.parametrize('snr', [None, 12.])
def test_one_station_answers_callers_of_three_widths_one_after_the_other(tmp_path, monkeypatch, snr):
    channel = Channel(snr, 65536)
    monkeypatch.setattr(arq, 'time', SimpleNamespace(monotonic=channel.clock))
    callers, identified = [], []

    def station(call, bw):
        peer = Peer(channel, call, bw, tmp_path / call, HostCatalog())

        def keyer(bandwidth, after_peer):
            identified.append((call, bandwidth))
            return v.Identification(True, peer.client.transmission_count)

        peer.session.keyer = keyer
        return peer

    def caller(call, bw):
        channel.peers.clear()
        callers.append(station(call, bw))
        channel.peers.append(b)
        callers[-1].command('/call N1CALL')
        return callers[-1]

    channel.peers.append(None)
    b = station('N1CALL', 2750)
    try:
        for call, bw in (('N0CALL', 500), ('N2CALL', 2750), ('N3CALL', 2300), ('N4CALL', 500)):
            a = caller(call, bw)
            channel.until(lambda: all(p.client.connected and p.session.steps is None for p in (a, b)),
                          f'{bw} Hz connect')
            assert [p.modem.station.bw for p in (a, b)] == [str(bw)] * 2
            assert [p.session.contact['bandwidth_hz'] for p in (a, b)] == [bw] * 2
            assert b.client.bandwidth == 2750 and b.client.width == bw
            assert any(line.strip('\a') == f'connected {call}' + (f' at {bw} Hz' if bw != 2750 else '')
                       + '; Enter sends, /bye ends' for line in b.said), b.said
            for sender, receiver, text in ((a, b, f'Hello at {bw}'), (b, a, f'Hearing you at {bw}')):
                sender.command(text)
                channel.until(lambda: any(text in line for line in receiver.said), f'text at {bw} Hz')
            a.command('/bye')
            channel.until(lambda: all(not p.client.connected and p.session.contact is None
                                      and p.session.steps is None for p in (a, b)), 'disconnect')
            assert b.modem.station.state == arq.VaraState.LISTENING and b.modem.station.bw == '2750'
            assert set(identified) == {(call, bw), ('N1CALL', bw)}
            identified.clear()
            b.said.clear()
        channel.active = 1
        b.session.bandwidth = 500
        b.client.answer_max = 500
        b.session.monitor()
        assert b.modem.bandwidth == '500' and b.modem.station.any_width
        caller('N5CALL', 2300)
        channel.until(lambda: any('not answered' in line for line in b.said), 'the notice')
        assert [line for line in b.said if 'not answered' in line] == [
            'a station called N1CALL at 2300 Hz; not answered: the limit here is 500 Hz']
        assert b.modem.station.state == arq.VaraState.LISTENING and not b.client.connected
    finally:
        for peer in (*callers, b):
            peer.session.parking.store.close()


@pytest.mark.parametrize('bw', [500, 2300, 2750])
@pytest.mark.parametrize('snr,chunk,lose_request', [
    pytest.param(None, 65536, False, id='clean'),
    pytest.param(12., 1, False, id='noise-fragmented'),
    pytest.param(20., 37, True, id='lost-request'),
])
def test_two_chats_bbs_vmail_and_disconnect(tmp_path, monkeypatch, bw, snr, chunk, lose_request):
    channel = Channel(snr, chunk, lose_request)
    monkeypatch.setattr(arq, 'time', SimpleNamespace(monotonic=channel.clock))
    public = tmp_path / 'public'
    public.mkdir()
    (public / 'hello.txt').write_text('A file from the other Kestrel.\n')
    catalog = HostCatalog()
    catalog.enable(public)
    try:
        a = Peer(channel, 'N0CALL', bw, tmp_path / 'a', HostCatalog())
        b = Peer(channel, 'N1CALL', bw, tmp_path / 'b', catalog)
        b.command('/cq 11')
        channel.until(lambda: b.flow.state == v.State.WAITING and not channel.air, 'CQ slot wait')
        a.command('/call N1CALL 11')
        channel.until(lambda: all(p.client.connected and p.session.steps is None
                                  for p in (a, b)), 'connect')
        assert a.flow.dial == b.flow.dial == v.slot_frequency(a.flow.band, 11)
        for sender, receiver, text in [(a, b, 'Hello from N0CALL'), (b, a, 'Hello from N1CALL')]:
            sender.command(text)
            channel.until(lambda: any(text in line for line in receiver.said), f'chat delivery from {sender.call}')
            assert sum(text in line for line in receiver.said) == 1
        a.command('/bbs list')
        channel.until(lambda: any('hello.txt' in line for line in a.said), 'BBS list')
        assert [entry.name for entry in a.session.files.entries] == ['hello.txt']
        for sender, receiver in [(a, b), (b, a)]:
            sender.command('/vmail send Pair test')
            sender.command('A message through two real modem state machines.')
            sender.command('.')
            channel.until(lambda: any(e['direction'] == 'in' for e in receiver.mailbox.entries())
                          and not sender.session._vmail_sent, 'VMail and acknowledgement')
            incoming = [receiver.mailbox.read(i) for i, entry in enumerate(receiver.mailbox.entries(), 1)
                        if entry['direction'] == 'in']
            assert len(incoming) == 1
            assert (incoming[0]['from'], incoming[0]['to'], incoming[0]['subject'], incoming[0]['body']) == (
                sender.call, receiver.call, 'Pair test', 'A message through two real modem state machines.')
        (b if chunk == 1 else a).command('/bye')
        channel.until(lambda: all(not p.client.connected and p.session.contact is None
                                  and p.session.steps is None for p in (a, b)), 'disconnect')
        assert all(p.modem.station.pending_bytes == 0 for p in (a, b))
        assert all(p.modem.discarded_total == 0 for p in (a, b))
        assert all(p.modem.accepted_total == p.modem.confirmed_total for p in (a, b))
        assert not any(e.kind == 'command' and e.raw == 'ABORT' for p in (a, b) for e in p.events), '\n'.join(
            [f'{p.call}: {line}' for p in (a, b) for line in p.said[-12:]] + list(channel.trace))
        assert not [(p.call, detail) for p in (a, b) for kind, detail in p.notices if kind == 'error']
        assert not any(e.kind == 'framing_error' for p in (a, b) for e in p.events)
        assert channel.dropped == int(lose_request)
    finally:
        catalog.close()


@pytest.mark.parametrize('caller,callee,bw', [
    ('N0CALL', 'N0CALL-1', 500), ('N0CALL', 'N0CALL-1', 2300), ('N0CALL-1', 'N0CALL', 2300),
    ('N0CALL-1', 'N0CALL', 500),
    ('XN0CALL', 'N0CALL', 500), ('XN0CALL', 'N0CALL', 2300),
])
def test_two_calls_of_one_station_chat_on_an_agreed_dial(tmp_path, monkeypatch, caller, callee, bw):
    channel = Channel(None, 65536)
    monkeypatch.setattr(arq, 'time', SimpleNamespace(monotonic=channel.clock))
    monkeypatch.setitem(v.CALLING_HZ, 20, 14_074_500)
    a = Peer(channel, callee, bw, tmp_path / 'a', HostCatalog())
    b = Peer(channel, caller, bw, tmp_path / 'b', HostCatalog())
    b.command(f'/call {callee} cf')
    channel.until(lambda: all(p.client.connected and p.session.steps is None for p in (a, b)), 'connect')
    assert a.flow.dial == b.flow.dial == 14_074_500
    assert a.session.peer == caller
    assert b.session.peer == callee
    for sender, receiver, text in [(b, a, f'de {caller} portable'), (a, b, f'de {callee} home, copy'),
                                   (b, a, 'ok 73'), (a, b, 'tu, signals fine here, nice to work our own link')]:
        sender.command(text)
        channel.until(lambda: any(text in line for line in receiver.said), f'chat delivery from {sender.call}')
    b.command('/bye')
    channel.until(lambda: all(not p.client.connected and p.session.contact is None
                              and p.session.steps is None for p in (a, b)), 'disconnect')
    assert all(p.modem.station.pending_bytes == 0 for p in (a, b))
    assert not [(p.call, detail) for p in (a, b) for kind, detail in p.notices if kind == 'error']


@pytest.mark.parametrize('call', ['X-N0CALL', 'X/N0CALL'])
def test_a_prefix_set_off_by_a_mark_is_refused_before_any_call(tmp_path, call):
    """The connect frame packs letters, digits and an SSID."""
    with pytest.raises(v.Unsupported, match=f'MYCALL {call}'):
        Peer(Channel(None, 65536), call, 500, tmp_path, HostCatalog())


@pytest.mark.parametrize('offset,length', [(4800, 9600), (0, 9600), (1200, 2000), (9600, 1000)])
def test_overlap_is_muted_on_both_receive_paths(offset, length):
    channel = Channel(None, 65536)
    streams, brackets = [{}, {}], [{}, {}]

    def peer(index):
        transport = Transport(channel, index)

        def record(dest, samples, sample_start):
            if len(samples):
                dest[index].update((sample_start + j, value) for j, value in enumerate(samples) if value)

        def stream(samples, sample_start=None, flush=False):
            if len(samples):
                assert channel.sample(channel.clock()) == sample_start + len(samples)
            record(streams, samples, sample_start)

        def bracket(samples, sample_start):
            record(brackets, samples, sample_start)

        station = SimpleNamespace(on_rx_stream=stream, on_rx_audio=bracket)
        return SimpleNamespace(runtime=SimpleNamespace(transport=transport, step=lambda _: None),
                               modem=SimpleNamespace(station=station),
                               session=SimpleNamespace(tick=lambda _: None),
                               client=SimpleNamespace(command_socket=Stream(), data_socket=Stream()))

    channel.peers = [peer(0), peer(1)]
    channel.peers[0].runtime.transport.tx(np.ones(9600))
    channel.active = 1
    channel.times[1] += offset / 48000
    channel.peers[1].runtime.transport.tx(np.full(length, 2.))
    while channel.air:
        channel.step()
    assert brackets == streams
    first = channel.sample(1000.)
    a = set(range(first, first + 9600))
    b = set(range(first + offset, first + offset + length))
    assert streams[1] == dict.fromkeys(a - b, 1.)
    assert streams[0] == dict.fromkeys(b - a, 2.)
