# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The payload cipher seam, over links simulated at every PACTOR level.

The provider here shifts each byte by its place in the field and by everything
the packet's form says. It hides nothing; it shows any field whose two stations
do not see the same bytes in the same form."""
import dataclasses
import threading
import time
import types

import pytest

from hfmodem.shrike import cipher as CIPHER, compress, monitor, pactor1, rxfront, spec
from hfmodem.shrike.arq import IRS, ISS, REFUSED, State
from hfmodem.shrike.ledger import PayloadLedger
from hfmodem.shrike.p4host import OpenedFrame, P4Host
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.ptc import PtcHost
from hfmodem.shrike.spec import Protocol, status_byte
from hfmodem.tests.shrike.test_staged_runtime import Pair

LOOKUP = CIPHER.provider
EVERY = bytes(range(256))


def shifted(data, form, sign=1):
    key = sum(int(v) * n for v, n in zip(form[:5], (1, 11, 23, 41, 3))) + 85
    return bytes(b + sign * (key + 7 * i) & 0xff for i, b in enumerate(data))


class Shift:
    """With `exchange`, each station must read the other's K block first."""

    def __init__(self, provider, link):
        self.provider, self.link = provider, link
        self.mode = None if provider.exchange else 'shift'
        self.asked = False
        if provider.exchange and not link.local_is_caller:
            self.mode = ''

    def request(self):
        self.asked = self.provider.exchange
        return compress.supervisor_block('K1' + self.provider.padding) if self.asked else b''

    def record(self, code, params):
        if code != 'K' or not self.provider.exchange:
            return b'', None
        if self.link.local_is_caller:
            return b'', self._agree
        self.mode = None
        return compress.supervisor_block('K2' + self.provider.padding), None

    def _agree(self):
        self.provider.called()
        self.mode = 'shift'

    def turned(self):
        if self.mode is None and not self.link.local_is_caller:
            self.mode = 'shift'

    def progress(self):
        if self.mode is None and self.link.local_is_caller:
            self.mode = ''

    def seal(self, field, form):
        self.provider.fail(self.link, form)
        self.provider.sealed.append((field, form))
        if self.mode != 'shift':
            self.provider.plain.append(field)
        out = (field if self.mode != 'shift' or form.empty and field in (
            spec.filled(b'', len(field), 0), spec.field_fill(len(field))) else shifted(field, form))
        self.provider.made.add((out, form[:5]))
        return out

    def open(self, field, form):
        self.provider.fail(self.link, form, opening=True)
        self.provider.read.append((field, form))
        if self.mode != 'shift':
            return field
        if field in (spec.filled(b'', len(field), 0), spec.field_fill(len(field))):
            return b''
        return shifted(field, form, -1)


class Provider:
    def __init__(self, *, clear=False, must=False, exchange=False, ceiling=4, padding=''):
        self.clear, self.must, self.exchange, self.level = clear, must, exchange, ceiling
        self.padding = padding             # makes each K block longer
        self.opened, self.threads = [], set()
        self.sealed, self.plain, self.read, self.made = [], [], [], set()
        self.fail = lambda link, form, opening=False: None
        self.gate = threading.Event()
        self.gate.set()

    def called(self):
        self.threads.add(threading.current_thread().name)
        self.gate.wait(10)

    def ceiling(self, link):
        return self.level

    def required(self, link):
        return self.must

    def open(self, link):
        self.called()
        self.opened.append(link)
        if isinstance(self.clear, Exception):
            raise self.clear
        return None if self.clear else Shift(self, link)


@pytest.fixture
def provider(monkeypatch):
    installed = Provider()
    monkeypatch.setattr(CIPHER, 'provider', lambda: installed)
    return installed


def allow(*hosts):
    for host in hosts:
        host.use_cipher('all')


def paced(pair):
    """Simulated time runs many times faster than the provider's thread."""
    step = pair.step

    def wait():
        while any(s.ptc.arq.cipher is not None and s.ptc.arq.cipher.working for s in pair.stations):
            time.sleep(.001)
        step()
    pair.step = wait


def linked(pair, *, encrypted=True):
    if encrypted:
        allow(*(s.ptc for s in pair.stations))
    paced(pair)
    pair.command(0, 'connect', pair.stations[1].ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    return pair


def check_air(provider):
    """Every packet that was read had been sealed, in the form it was read in."""
    assert provider.read
    assert not [form for field, form in provider.read if (field, form[:5]) not in provider.made]


def exchange(pair, first, second, *, seconds=240):
    a, b = pair.stations
    pair.command(0, 'data', first)
    pair.until(lambda: bytes(pair.received[1]) == first
               and a.flow().confirmed_original == len(first), seconds=seconds)
    pair.command(1, 'data', second)
    pair.command(0, 'over')
    pair.until(lambda: bytes(pair.received[0]) == second
               and b.flow().confirmed_original == len(second), seconds=seconds)


def closed(pair):
    pair.command(1, 'close')
    pair.until(lambda: all(s.ptc.arq.state in (State.DISCONNECTED, State.LISTENING)
                           for s in pair.stations), seconds=180)


def lookup(monkeypatch, entries):
    LOOKUP.cache_clear()
    monkeypatch.setattr(CIPHER, 'entry_points', lambda group: entries(group))
    try:
        return LOOKUP(), LOOKUP()
    finally:
        LOOKUP.cache_clear()


def test_lookup_loads_the_registered_provider_once(monkeypatch):
    sentinel, scans = object(), []

    def entries(group):
        scans.append(group)
        return [types.SimpleNamespace(name='shift', load=lambda: sentinel)]
    assert lookup(monkeypatch, entries) == (sentinel, sentinel)
    assert scans == ['hfmodem.pactor.cipher']


def test_a_provider_that_fails_to_load_lets_no_link_go_out_in_the_clear(monkeypatch, caplog):
    def load():
        raise ImportError('secret')
    broken = lookup(monkeypatch, lambda group: [types.SimpleNamespace(name='shift', load=load)])[0]
    monkeypatch.setattr(CIPHER, 'provider', lambda: broken)
    why = "the payload cipher 'shift' could not be loaded (ImportError)"
    assert why in caplog.text and 'secret' not in caplog.text
    host = PtcHost(mycall='W9SSJ')
    allow(host)
    with pytest.raises(ValueError) as refused:
        host.arq.on_host_connect('W9SSJ', 'W1AW')
    assert str(refused.value) == why and host.arq.state == State.DISCONNECTED
    host, _ = called_host(broken)
    host.arq.on_host_data(b'never in the clear')
    packet(host, 1, b'1w9ssj\r')
    served(host, lambda: host.arq._qrt_pending)
    assert any(why in line for line in host.log_lines) and not host.arq._outbuf


def test_the_provider_loads_when_the_station_starts(monkeypatch):
    looked = []
    monkeypatch.setattr(CIPHER, 'provider', lambda: looked.append(1) or Provider())
    host, _ = called_host(None)
    assert looked == [1]
    packet(host, 1, b'1w9ssj\r')
    served(host, lambda: host.arq.cipher.settled)
    assert looked == [1]


# -- links in simulated audio ---------------------------------------------

def test_p1_carries_every_byte_both_ways_and_closes(provider):
    pair = linked(Pair())
    exchange(pair, b'forward' + EVERY, b'reverse' + EVERY[::-1])
    closed(pair)
    check_air(provider)
    assert all(s.ptc.protocol == Protocol.PACTOR1 for s in pair.stations)
    assert provider.opened == [CIPHER.LinkContext('W9SSJ', 'W1AW', True),
                               CIPHER.LinkContext('', 'W1AW', False)]
    for station, call in zip(pair.stations, ('W1AW', 'W9SSJ')):
        assert any(f'ENCRYPTION: link with {call} is encrypted (shift)' in line for line in station.ptc.log_lines)


def test_p1_repeats_and_recuts_are_read(provider):
    pair = linked(Pair())
    text = b'the packet that fades is sent again ' * 6
    pair.command(0, 'data', text)
    for start in (4, 14):
        pair.until(lambda: len(pair.received[1]) > start)
        for muted in (1, 0):
            pair.muted = {muted}
            until = pair.sample + 5 * 48000
            pair.until(lambda: pair.sample >= until)
        pair.muted = set()
    pair.until(lambda: bytes(pair.received[1]) == text, seconds=240)


def test_a_repeat_is_bit_identical_and_a_recut_is_a_new_field(provider):
    host = PtcHost(mycall='W9SSJ')
    allow(host)
    host.dial_cipher('W9SSJ', 'W1AW')
    served(host, lambda: host.arq.cipher.poll() == 'shift')
    text, status = b'the same text twice over', status_byte(1)
    host.protocol, host.p1_baud = Protocol.PACTOR1, 200
    first = host.coded_packet(0, text, status)
    assert first == host.coded_packet(0, text, status)
    assert len(first[0]) == 20 and first[2].consumed == 20
    host.p1_baud = 100
    again = host.coded_packet(0, text, status)
    assert len(again[0]) == 8 and again[0] != first[0][:8] and again[2].consumed == 8
    host.peer = types.SimpleNamespace(send_long_packet=None)
    host.protocol = Protocol.PACTOR3
    short, long = (host.coded_packet(3, text, status, long=cut)[0] for cut in (False, True))
    assert (len(short), len(long)) == (59, 276) and short != long[:59]


def test_p3_carries_every_byte_through_speed_changes_and_turnovers(provider):
    pair = linked(Pair(level=3, delay=0))
    exchange(pair, EVERY * 8, EVERY[::-1] * 4)
    closed(pair)
    check_air(provider)
    speeds = {dict(event[3])['speed_level'] for _, _, event in pair.trace
              if event[:2] == ('tx-detail', 'waveform')
              and dict(event[3])['packet_kind'] == 'DATA'}
    assert len(speeds) >= 2


def test_p4_carries_every_byte_both_ways(provider, monkeypatch):
    from hfmodem.tests.shrike import test_p4_self_pair_1215 as p4
    # The pair's own ledger expects the text itself on the air.
    monkeypatch.setattr(p4, 'check_pair', lambda pair: None)
    pair = linked(p4.InteropP4Pair())
    exchange(pair, EVERY * 2, EVERY[::-1])
    check_air(provider)
    assert all(s.ptc.protocol == Protocol.PACTOR4 for s in pair.stations)


def test_p4_reaches_its_text_after_a_fade_at_the_opening(provider, monkeypatch):
    from hfmodem.tests.shrike import test_p4_self_pair_1215 as p4
    monkeypatch.setattr(p4, 'check_pair', lambda pair: None)
    pair = linked(p4.InteropP4Pair())
    text = EVERY[:110]
    pair.command(0, 'data', text)
    pair.until(lambda: all(s.ptc.protocol == Protocol.PACTOR4 for s in pair.stations))
    for muted, seconds in ((set(), 1), ({0, 1}, 1.3)):
        pair.muted, until = muted, pair.sample + round(seconds * 48000)
        pair.until(lambda: pair.sample >= until)
    pair.muted = set()
    pair.until(lambda: bytes(pair.received[1]) == text, seconds=240)


def test_p2_carries_every_byte_both_ways(provider, monkeypatch):
    from hfmodem.tests.shrike import test_p2qso as p2
    connect = PtcHost.__init__

    def allowed(self, *args, **kwargs):
        connect(self, *args, **kwargs)
        allow(self)
    monkeypatch.setattr(PtcHost, '__init__', allowed)
    link = p2._linked()
    link.b.offer_pactor2 = True
    for host in (link.a, link.b):
        host.settings['MYLEVEL'] = '2'

    def carry(host, peer, text):
        host.arq.on_host_data(text)
        served(host, lambda: host.arq._outbuf)
        host.arq.on_host_breakin()
        for _ in range(80):
            link.exchange(1)
            time.sleep(.01)
            if p2.rx_of(peer).endswith(text):
                return
        raise AssertionError(p2.rx_of(peer))
    carry(link.b, link.a, EVERY * 2)
    assert link.a.protocol is link.b.protocol is Protocol.PACTOR2
    carry(link.a, link.b, EVERY[::-1])
    check_air(provider)


@pytest.mark.parametrize('level', [1, 3])
def test_nothing_changes_on_the_air_unless_the_station_allows_it(monkeypatch, level):
    def air(provider, allowed):
        monkeypatch.setattr(CIPHER, 'provider', lambda: provider)
        pair = Pair(level=level, delay=0 if level == 3 else 720)
        if not allowed:
            for s in pair.stations:
                s.ptc.use_cipher('none')
        linked(pair, encrypted=allowed)
        exchange(pair, EVERY, b'reply')
        return [[(t.start_sample, t.end_sample, t.pcm.tobytes()) for t in sent]
                for sent in pair.transmissions]
    idle = Provider()
    plain = air(None, False)
    assert air(idle, False) == plain and idle.opened == []
    assert air(None, True) == plain


@pytest.mark.parametrize('sender', [0, 1])
def test_text_waits_until_both_stations_have_agreed(provider, sender):
    provider.exchange = True
    pair = linked(Pair())
    text = b'held until both have spoken'
    pair.command(sender, 'data', text)
    if sender:
        pair.until(lambda: all(s.ptc.arq.cipher.settled for s in pair.stations))
        pair.command(0, 'over')
    pair.until(lambda: bytes(pair.received[1 - sender]) == text, seconds=240)
    assert all(any('is encrypted (shift)' in line for line in s.ptc.log_lines) for s in pair.stations)
    assert provider.plain and not any(b'held' in field for field in provider.plain)


def test_the_callers_line_is_read_on_through_an_early_grant(provider):
    host, _ = called_host(provider)
    packet(host, 1, b'1w9')
    host.protocol = Protocol.PACTOR3
    host.deliver(b'ssj\rtext')
    assert host.arq.dxcall == 'W9SSJ' and bytes(host.channel(host.ptchn).rx) == b'text'


def test_a_peer_without_the_method_is_worked_in_the_clear(provider):
    provider.exchange = True
    pair = Pair()
    allow(pair.stations[0].ptc)
    linked(pair, encrypted=False)
    pair.command(1, 'data', b'a greeting')
    pair.until(lambda: bytes(pair.received[0]) == b'a greeting', seconds=240)
    pair.until(lambda: any('is in the clear' in line for line in pair.stations[0].ptc.log_lines))
    pair.command(0, 'data', b'an answer')
    pair.command(1, 'over')
    pair.until(lambda: bytes(pair.received[1]) == b'an answer', seconds=240)


def test_the_link_stays_at_the_providers_ceiling(provider):
    provider.level = 2
    host = PtcHost(mycall='W9SSJ')
    host._store('MYLEVEL', '4')
    allow(host)
    host.p4_after_first_ack = True
    assert host.allows_protocol(Protocol.PACTOR4) and host.cipher_ceiling('W9SSJ', 'W1AW') == 2
    host.dial_cipher('W9SSJ', 'W1AW')
    assert host.allows_protocol(Protocol.PACTOR2) and not host.allows_protocol(Protocol.PACTOR3)
    assert not host.p4_after_first_ack
    host, _ = called_host(provider)
    packet(host, 1, b'1w9ssj\r')
    served(host, lambda: host.arq.cipher.settled)
    assert ('ENCRYPTION: this link stays at PACTOR-2 or below, the levels the payload cipher serves'
            in host.log_lines)


@pytest.mark.parametrize('protocol', [Protocol.PACTOR2, Protocol.PACTOR3])
def test_an_empty_three_byte_turn_cannot_be_taken_for_text(provider, protocol):
    host = PtcHost(mycall='W9SSJ')
    allow(host)
    host.dial_cipher('W9SSJ', 'W1AW')
    served(host, lambda: host.arq.cipher.poll() == 'shift')
    host.protocol, host.arq.speed_level = protocol, 1
    host.arq.role, host.peer = ISS, types.SimpleNamespace(send_p2_breakin=None)
    field, status, _ = host.coded_packet(1, b'', status_byte(0), breakin=True)
    assert field == spec.TEMPLATE[:3] and status & spec.STATUS_TYPE
    field, status, _ = host.coded_packet(1, b'RMS', status_byte(0), breakin=True)
    assert len(field) == 3 and field != b'RMS' and not status & spec.STATUS_TYPE


def test_an_empty_pactor_1_field_has_the_fill_its_status_names(provider):
    host = PtcHost(mycall='W9SSJ')
    allow(host)
    host.dial_cipher('W9SSJ', 'W1AW')
    served(host, lambda: host.arq.cipher.poll() == 'shift')
    coded = status_byte(1) | int(spec.DataType.PMC_ENGLISH) << 2
    for breakin, n in ((False, 8), (True, 7)):
        field, status, _ = host.coded_packet(0, b'', coded, breakin=breakin)
        assert field == b'\x1e' * n and not status & spec.STATUS_TYPE


def packets_of(monkeypatch):
    """The fields of every data packet each station keys, by callsign."""
    sent, send = {}, PtcHost.send_packet

    def record(self, sl, payload, status, *args, **kwargs):
        sent.setdefault(self.mycall, []).append(bytes(payload))
        return send(self, sl, payload, status, *args, **kwargs)
    monkeypatch.setattr(PtcHost, 'send_packet', record)
    return sent


EARLY = b'typed before the caller is known'


def typed_early(monkeypatch, *, level=1):
    """An answering station whose host writes before the callsign line arrives."""
    sent = packets_of(monkeypatch)
    pair = Pair(level=level, delay=0 if level == 3 else 720)
    allow(*(s.ptc for s in pair.stations))
    paced(pair)
    pair.command(0, 'connect', 'W1AW')
    called = pair.stations[1].ptc
    pair.until(lambda: called.arq.state == State.CONNECTED)
    assert not called._link_up
    called._admit_terminal(EARLY)
    return pair, called, sent


@pytest.mark.parametrize('level', [1, 3])
@pytest.mark.parametrize('mode', ['shift', ''])
def test_text_typed_before_the_caller_is_known_waits_for_the_mode(
        provider, monkeypatch, level, mode):
    provider.clear = not mode
    pair, called, sent = typed_early(monkeypatch, level=level)
    clear = bytes(called.arq._outbuf)
    pair.until(lambda: called._link_up)
    pair.command(0, 'over')
    pair.until(lambda: any(sent.get('W1AW', [])))
    pair.until(lambda: bytes(pair.received[0]) == EARLY, seconds=240)
    assert any(form.empty is False for _, form in provider.sealed) == bool(mode)
    assert not clear


def test_text_typed_before_the_caller_is_known_is_reported_when_the_link_ends(
        provider, monkeypatch):
    pair, called, sent = typed_early(monkeypatch)
    called.arq.on_host_abort()
    assert f'{len(EARLY)} bytes waiting for the link\'s encryption were not sent' in called.log_lines
    assert not any(sent.get('W1AW', []))


def test_closing_does_not_wait_for_a_caller_that_never_names_itself(provider):
    host, _ = called_host(provider)
    host.arq.on_host_data(EARLY)
    host.arq.on_host_disconnect()
    assert host.arq._qrt_pending and not host.arq._outbuf


def test_a_second_link_starts_with_its_own_cipher(provider):
    host, _ = called_host(provider)
    packet(host, 1, b'1w9ssj\r')
    served(host, lambda: host.arq.cipher.settled)
    first = host.arq.cipher
    host.arq.on_host_abort()
    host._channels.clear()
    host.arq.on_rx_connect('', 'W1AW')
    assert host.arq.state == State.CONNECTED and not host.arq.cipher.settled
    host._admit_terminal(EARLY)
    host.service_host_output()
    assert not host.arq._outbuf and host.arq.cipher not in (None, first)


def test_text_refused_while_an_entry_closes_is_not_queued_in_the_clear(provider):
    host, _ = called_host(provider)
    host.arq._entry_p1_close = True
    assert not host.arq.on_host_data(EARLY) and not host.arq._outbuf


class Wire:
    def __init__(self):
        self.sent = []

    def __getattr__(self, name):
        if name.startswith('__') or not name.startswith('send_') and name not in ('pump', 'cycle'):
            raise AttributeError(name)
        return lambda *a, **kw: self.sent.append(name) if name.startswith('send_') else None

    def p3_slot_keyed(self):
        return None


def test_a_block_that_begins_below_pactor_4_ends_there():
    host = answering_host()
    blocks, text = [], []
    host.supervisor = lambda code, params: blocks.append((code, params))
    host.deliver = text.append
    field = compress.supervisor_block('K' + 'x' * 30) + b'w9ssj\r'
    host.arq._hand_up(field[:20])
    P4Host(host)._feed(field[20:])
    assert blocks == [('K', b'x' * 30)] and b''.join(text) == b'w9ssj\r'


# -- nothing goes out that was not sealed ----------------------------------

class Transmitter(Wire):
    """A radio that takes every packet and keeps what it was given."""
    cycle_long = False

    def __getattr__(self, name):
        if not name.startswith('send_'):
            return super().__getattr__(name)
        return lambda *a, **kw: self.sent.append((name, a, kw))


def calling_host():
    host = PtcHost(mycall='W9SSJ')
    host.arq.on_host_connect('W9SSJ', 'W1AW')
    host.arq.state, host.arq.role = State.CONNECTED, ISS
    host._link_established('W1AW')
    return host


def answering_host():
    host = called_host(None)[0]
    host.arq.role = ISS
    return host


def robust_host():
    host = called_host(None)[0]
    host.settings['MYLEVEL'] = '3'
    host.take_robust_callsign(2, status_byte(1), b'\x1ew9ssj\r')
    host._grant_word = None
    host.arq.role = ISS
    return host


def uncalled_host():
    """A link that came up without its cipher being opened."""
    host = calling_host()
    host.arq.cipher = None
    return host


@pytest.mark.parametrize('breakin', [False, True])
@pytest.mark.parametrize('protocol,long', [
    (Protocol.PACTOR1, False), (Protocol.PACTOR2, False), (Protocol.PACTOR2, True),
    (Protocol.PACTOR3, False), (Protocol.PACTOR3, True)])
@pytest.mark.parametrize('start', [calling_host, answering_host, robust_host, uncalled_host])
def test_a_packet_that_was_not_sealed_is_withheld_and_ends_the_link(
        provider, monkeypatch, start, protocol, long, breakin):
    provider.must = True
    use = PtcHost.__init__
    monkeypatch.setattr(PtcHost, '__init__', lambda self, *a, **k: (use(self, *a, **k), allow(self))[0])
    host = start()
    if host.arq.cipher is not None:
        served(host, lambda: not host.arq.cipher.working)
    host.protocol, host.arq.cycle_long, host.arq.entry_pending = protocol, long, False
    host.peer = Transmitter()
    level = 0 if protocol is Protocol.PACTOR1 else 1
    if start is not uncalled_host:
        assert host.send_packet(level, b'text', status_byte(1), breakin=breakin) != REFUSED
        (_, args, _), = host.peer.sent
        assert any(isinstance(a, CIPHER.Sealed) and b'text' not in a for a in args)
        # This station's own console gets the text that fitted, and that it was encrypted.
        text, _, _, encrypted = host.peer.carries
        assert text and b'text'.startswith(text) and encrypted
        host.peer.carries = None
        host.peer.sent.clear()
        monkeypatch.setattr(host, 'coded_packet',
                            lambda sl, text, status, **kw: (text, status, None))
    assert host.send_packet(level, b'text', status_byte(2), breakin=breakin) == REFUSED
    assert not host.peer.sent and getattr(host.peer, 'carries', None) is None
    served(host, lambda: host._cipher_ended)
    assert any(line.endswith('a packet was not encrypted') for line in host.log_lines)
    assert host.arq._qrt_pending or host.arq.state != State.CONNECTED


def test_a_pactor_4_waveform_that_was_not_sealed_is_withheld(provider):
    from hfmodem.shrike import p4waveforms
    host = PtcHost(mycall='W9SSJ')
    allow(host)
    host.arq.on_host_connect('W9SSJ', 'W1AW')
    served(host, lambda: not host.arq.cipher.working)
    text = p4waveforms.cache_key(Kind.BODY, payload=b'text')
    empty = p4waveforms.cache_key(Kind.BODY, status=0x40)
    word = p4waveforms.cache_key(Kind.WORD, word='X27')
    ahead = p4waveforms.Waveforms('stock')
    for key in (text, empty):
        p4waveforms.render(ahead, key, 48000)
    ahead[word] = 'word'
    assert p4waveforms.audio_for(ahead, word, 48000, host) == 'word'
    ahead.bind(host.arq)
    assert set(ahead) == {word}
    for key in (text, empty):
        assert p4waveforms.audio_for(ahead, key, 48000, host) is not None
    assert len(provider.sealed) == 2 and host.arq.cipher.error is None
    unbound = p4waveforms.Waveforms('stock')
    assert p4waveforms.audio_for(unbound, text, 48000, host) is None
    served(host, lambda: any('a packet was not encrypted' in line for line in host.log_lines))


@pytest.mark.parametrize('hosted', [False, True])
def test_the_live_pactor_4_link_keys_only_sealed_fields(provider, monkeypatch, hosted):
    import numpy as np
    from hfmodem.shrike import onair, p4breakintx, p4chirp, p4longtx, p4robustlongtx, p4shorttx
    from hfmodem.shrike.p4host import packet_form
    from hfmodem.shrike.p4robusttx import robust_word
    from hfmodem.shrike.p4turn import P4Turn, State as P4State
    from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx
    provider.must = True
    fields, waves = {}, []
    for module, name in ((p4breakintx, 'changeover_packet'), (p4chirp, 'entry_packet'),
                         (p4longtx, 'long_packet'), (p4robustlongtx, 'robust_long'),
                         (p4shorttx, 'short_packet')):
        def rendered(field, *a, _make=getattr(module, name), **kw):
            wave = _make(field, *a, **kw)
            fields[id(wave)] = bytes(field)
            waves.append(wave)
            return wave
        monkeypatch.setattr(module, name, rendered)
    stream = Stream(np.zeros(10 * FS, np.float32))
    # Answers to the body, v13, the announcing v60 and the long.
    for onset, word in ((2.175, "V27"), (3.425, "X27"), (4.675, "U27"), (8.425, "X27")):
        at = round(onset * FS)
        wave = robust_word(word)
        stream.audio[at:at + len(wave)] = wave
    tx = Tx(stream)
    tx.settle = .037
    options = tx.p4_link_options
    options.p4_data, options.p4_link_timeout, options.p4_hosted = 'long', 9, hosted
    host = tx.p4_link_host = PtcHost(mycall='W9SSJ')
    allow(host)
    host.arq.on_host_connect('W9SSJ', 'W1AW')
    host.arq.state, host.arq.role = State.CONNECTED, ISS
    host._link_established('W1AW')
    served(host, lambda: host.arq.cipher.settled)
    host.arq._inflight = None
    host.arq._outbuf.clear()
    text = b'A' * 31 + b'B' * 38
    host.arq.on_host_data(text)

    def seed(m, *args, **kwargs):
        m._begin_data_turn(round(1.25 * FS), P4State.ISS_DATA_ACK)
    monkeypatch.setattr(P4Turn, 'seed_opening', seed)
    keyed, emit = [], tx._tx

    def sent(wave, label):
        if id(wave) in fields:
            keyed.append(fields[id(wave)])
        emit(wave, label)
    tx._tx = sent
    onair._run_p4_link(tx, stream, onair._MasterGrid(0, 60000, 0, packet_n=36000,
                                                     cs_n=12000, d_max_n=4800))
    made = {field for field, _ in provider.made}
    assert keyed and all(field in made for field in keyed)
    assert not any(b'AAAA' in field or b'BBBB' in field for field in keyed)
    packets = [e for e in tx.p4_probe.emissions if e.get('payload')]
    for packet, field in zip(packets, keyed, strict=True):
        form = packet_form(packet['kind'], len(field), packet['status'])
        assert shifted(field, form, -1).startswith(bytes.fromhex(packet['payload']))
    assert any(e['kind'] in (Kind.BODY, Kind.NORMAL) for e in packets)
    assert any(e['kind'] == Kind.LONG and e['payload'] == text.hex() for e in packets)
    assert host.arq.tx_acked_bytes == len(text)


@pytest.mark.parametrize('flags', [
    {}, {'breakin': True}, {'status': spec.STATUS_CHANGEOVER},
    {'breakin': True, 'status': spec.STATUS_CHANGEOVER}, {'status': 0x08}, {'seq': 2}])
@pytest.mark.parametrize('level', ['1', '2', '3', '4'])
@pytest.mark.parametrize('acked', [False, True])
def test_a_pactor_1_field_is_sealed_with_the_status_that_goes_out(
        provider, monkeypatch, tmp_path, level, flags, acked):
    from hfmodem.shrike import onair
    host = PtcHost(mycall='W9SSJ')
    allow(host)
    host._store('MYLEVEL', level)
    host.pactor2_only = level == '2'
    host.arq.on_host_connect('W9SSJ', 'W1AW')
    host.arq.state, host.arq.role = State.CONNECTED, ISS
    served(host, lambda: not host.arq.cipher.working)
    host.arq.acked = int(acked)
    tx = onair.RadioTx(transmit=False, outdir=tmp_path)
    tx.host, host.peer = host, tx
    tx.p1_status_bits45 = {'1': 0, '2': 1}.get(level, 3)
    tx._tx, tx._place_breakin = lambda *a, **kw: None, lambda: ''
    crc, wire = pactor1.coding.crc16, []
    monkeypatch.setattr(pactor1.coding, 'crc16', lambda data, *a: wire.append(data) or crc(data, *a))
    host.send_packet(0, b'text', status_byte(flags.get('seq', 1)) | flags.get('status', 0),
                     breakin=flags.get('breakin', False))
    (field, form), = provider.sealed
    assert wire[-1] == shifted(field, form) + bytes([form.status])


@pytest.mark.parametrize('opening', [False, True])
@pytest.mark.parametrize('level', [1, 3, 4])
def test_a_failure_ends_the_link_and_sends_nothing_more_in_the_clear(
        provider, monkeypatch, level, opening):
    if level == 4:
        from hfmodem.tests.shrike import test_p4_self_pair_1215 as p4
        monkeypatch.setattr(p4, 'check_pair', lambda pair: None)
        pair = linked(p4.InteropP4Pair())
    else:
        pair = linked(Pair(level=level, delay=0 if level == 3 else 720))
    text = b'\x1c\x1d\x1ea' * 300
    pair.command(0, 'data', text)
    pair.until(lambda: len(pair.received[1]) > 60
               and (level != 3 or pair.stations[1].ptc.arq.cycle_long), seconds=240)

    def fail(link, form, opening=False, receiving=opening):
        if opening == receiving != link.local_is_caller:
            raise ValueError('the key is gone')
    provider.fail = fail
    pair.until(lambda: all(s.ptc.arq.state in (State.DISCONNECTED, State.LISTENING)
                           for s in pair.stations), seconds=120)
    assert any(line.endswith('the key is gone') for line in pair.stations[opening].ptc.log_lines)
    assert text.startswith(bytes(pair.received[1])) and len(pair.received[1]) < len(text)
    held = [field for field, form in provider.read if (field, form[:5]) not in provider.made]
    assert all(not spec.field_payload(field) for field in held)


def test_a_sent_packet_is_repeated_after_the_provider_fails(provider):
    cipher = CIPHER.LinkCipher(provider, CIPHER.LinkContext('W9SSJ', 'W1AW', True))
    while cipher.working:
        time.sleep(.001)
    form = CIPHER.Field(3, 2, False, False, 1)
    sent = cipher.seal(b'sent before', form)

    def fail(*a, **kw):
        raise ValueError('the key is gone')
    provider.fail = fail
    assert cipher.seal(b'sent before', form) == sent and cipher.error == 'the key is gone'
    assert cipher.seal(b'never sent.', form) is None
    assert cipher.seal(b'sent before', form._replace(status=2)) is None
    assert cipher.seal(b'\x1e' * 5, form._replace(empty=True)) == b'\x1e' * 5


@pytest.mark.parametrize('level', [1, 3, 4])
def test_a_packet_that_cannot_be_read_is_not_confirmed(provider, monkeypatch, level):
    if level == 4:
        from hfmodem.tests.shrike import test_p4_self_pair_1215 as p4
        monkeypatch.setattr(p4, 'check_pair', lambda pair: None)
        pair = linked(p4.InteropP4Pair())
    else:
        pair = linked(Pair(level=level, delay=0 if level == 3 else 720))
    pair.command(0, 'data', EVERY * 8)
    pair.until(lambda: len(pair.received[1]) > 60, seconds=240)

    def fail(link, form, opening=False):
        if opening and not link.local_is_caller:
            raise ValueError('not for this key')
    provider.fail = fail
    pair.until(lambda: all(s.ptc.arq.state in (State.DISCONNECTED, State.LISTENING)
                           for s in pair.stations), seconds=120)
    assert any(line.endswith('not for this key') for line in pair.stations[1].ptc.log_lines)
    if level == 4:
        # Below PACTOR-4 the goodbye's CS3 acknowledges the packet it answers.
        assert pair.stations[0].flow().confirmed_original <= len(pair.received[1])
    asked = pair.stations[0].ptc.log_lines
    assert level != 1 or any('rx CS REQ' in line for line in asked)


def test_a_packet_above_the_ceiling_is_neither_opened_nor_confirmed(provider):
    cipher = CIPHER.LinkCipher(provider, CIPHER.LinkContext('W9SSJ', 'W1AW', True), ceiling=2)
    while cipher.working:
        time.sleep(.001)
    assert cipher.open(b'field', CIPHER.Field(3, 1, False, False, 1)) is None
    assert not provider.read and cipher.error is None
    assert cipher.open(b'field', CIPHER.Field(2, 1, False, False, 1)) is not None


def test_a_call_in_the_clear_reads_the_callers_line_as_without_a_cipher(provider):
    provider.clear = True
    host, _ = called_host(provider)
    packet(host, 1, b'1w9ss\xe9\r', sealed=False)
    assert host.arq.dxcall and host.arq.cipher is None or host.arq.cipher.error is None


def test_a_robust_call_into_pactor_1_is_sealed_from_its_callsign_packet(provider, monkeypatch, tmp_path):
    from hfmodem.shrike import onair
    from hfmodem.tests.shrike.test_robust_answer_0923 import _air
    monkeypatch.setattr(onair.config, 'answer_cipher_modes', lambda protocol: 'all')
    keyed, send = [], onair.RadioTx.send_p1_packet
    monkeypatch.setattr(onair.RadioTx, 'send_p1_packet', lambda tx, payload, *a, **k:
                        keyed.append(bytes(payload)) or send(tx, payload, *a, **k))
    _air(tmp_path, '--after-robust', 'p1', '--message', 'said after the call')
    field, form = provider.sealed[0]
    assert field.startswith(b'W9SSJ\r') and keyed[0] == shifted(field, form)
    assert not any(b'said' in field for field in keyed)


# -- time -----------------------------------------------------------------

def called_host(provider, modes='all'):
    host = PtcHost(mycall='W1AW')
    host.use_cipher(modes)
    keyed = []
    host.send_cs = lambda cs: keyed.append(cs)
    host.arq.on_host_listen(True)
    host.arq.dxcall, host.arq.mycall = '', 'W1AW'
    host.arq.role, host.arq.answering = IRS, True
    host.arq._enter_connected()
    return host, keyed


def packet(host, seq, text, *, sealed=True):
    """The peer's packet as the decoders hand it over, once the link is open."""
    cipher = host.arq.cipher
    if cipher is not None:
        served(host, lambda: not cipher.working)
    for at in range(0, len(wire := compress.transparent(text)), 20):
        ev = heard(0, seq + at // 20, wire[at:at + 20], sealed=sealed and shifts(host))
        host.on_rx_event(ev)
    host.arq._rx_this_cycle = False         # its slot is over


def shifts(host):
    return getattr(getattr(host.arq.cipher, '_method', None), 'mode', '') == 'shift'


def heard(t, seq, wire, *, breakin=False, sealed=True):
    """A 200 Bd PACTOR-1 packet, or a changeover, holding `wire`."""
    status = status_byte(seq % 4)
    form = CIPHER.Field(1, 2, False, breakin, status)
    field = spec.filled(wire, (pactor1.BREAKIN_FIELD if breakin else pactor1.DATA_FIELD)[200], status)
    field = shifted(field, form) if sealed and wire else field
    return rxfront.Event(t, 'packet', '', protocol=Protocol.PACTOR1, breakin=breakin, baud=200,
                         packet=(0, status, pactor1.packet_payload(field, status), True), field=field)


def served(host, done, seconds=5):
    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        host.service_cipher()
        time.sleep(.005)
    assert done(), host.log_lines


def test_an_answer_is_keyed_while_the_provider_works(provider):
    provider.exchange = True
    host = PtcHost(mycall='W9SSJ')
    allow(host)
    host.arq.on_host_connect('W9SSJ', 'W1AW')
    served(host, lambda: not host.arq.cipher.working)
    host.arq.cipher.request()
    provider.gate.clear()
    before = time.monotonic()
    host.supervisor('K', b'2')
    assert time.monotonic() - before < 1 and host.arq.cipher.working
    provider.gate.set()
    served(host, lambda: host.arq.cipher.poll() == 'shift')
    assert provider.threads == {'pactor-cipher'}


def test_every_byte_value_survives_a_sealed_p1_field(provider):
    """The field's own bytes include fill and escapes, which text coding never sees."""
    host, _ = called_host(provider)
    packet(host, 1, b'1w9ssj\r')
    served(host, lambda: host.arq.cipher.settled)
    packet(host, 2, EVERY)
    assert bytes(host.channel(host.ptchn).rx) == EVERY


# -- the operator's side --------------------------------------------------

@pytest.mark.parametrize('clear,must,why', [
    (ValueError('the key file is not readable'), False, 'the key file is not readable'),
    (RuntimeError('secret'), False, 'the payload cipher failed (RuntimeError)'),
    (True, True, 'encryption is required, and the link is in the clear')])
def test_a_provider_that_refuses_ends_the_link_with_its_message(provider, clear, must, why):
    provider.clear, provider.must = clear, must
    host, _ = called_host(provider)
    host.arq.on_host_data(b'never in the clear')
    packet(host, 1, b'1w9ssj\r')
    served(host, lambda: host.arq._qrt_pending)
    assert any('ending the link with ' in line and line.endswith(why) for line in host.log_lines)
    assert not host.arq._outbuf and not any('secret' in line for line in host.log_lines)


@pytest.mark.parametrize('fault,why', [
    (None, 'encryption is required, but answer_cipher_modes is "none"'),
    (ValueError('the key file is not readable'), 'the key file is not readable')])
@pytest.mark.parametrize('calling', [True, False])
def test_no_link_goes_out_in_the_clear_where_encryption_may_be_required(
        provider, fault, why, calling):
    def required(link):
        if fault:
            raise fault
        return True
    provider.required = required
    if calling:
        host = PtcHost(mycall='W9SSJ')
        host.use_cipher('none')
        with pytest.raises(ValueError) as refused:
            host.arq.on_host_connect('W9SSJ', 'W1AW')
        assert str(refused.value) == why and host.arq.state == State.DISCONNECTED
    else:
        host, _ = called_host(provider, 'none')
        host.arq.on_host_data(b'never in the clear')
        packet(host, 1, b'1w9ssj\r')
        served(host, lambda: host.arq._qrt_pending)
        assert any(line.endswith(why) for line in host.log_lines)
    assert not host.arq._outbuf and provider.opened == []


def test_a_slow_provider_does_not_hold_the_call(provider):
    provider.gate.clear()
    host = PtcHost(mycall='W9SSJ')
    allow(host)
    before = time.monotonic()
    host.arq.on_host_connect('W9SSJ', 'W1AW')
    host.service_cipher()
    assert time.monotonic() - before < 1 and host.arq.state == State.CONNECTING
    provider.gate.set()
    served(host, lambda: host.arq.cipher.poll() == 'shift')
    assert provider.threads == {'pactor-cipher'}


def test_a_provider_that_hangs_ends_the_link_and_not_the_modem(provider, monkeypatch):
    provider.gate.clear()
    host, _ = called_host(provider)
    monkeypatch.setattr(CIPHER, 'STALL_S', .2)
    host.arq.on_host_data(b'waiting')
    served(host, lambda: host.arq._qrt_pending)
    assert any('does not answer' in line for line in host.log_lines)
    assert "7 bytes waiting for the link's encryption were not sent" in host.log_lines
    provider.gate.set()


def test_closing_early_counts_the_text_that_was_not_sent(provider):
    provider.gate.clear()
    host, _ = called_host(provider)
    host.arq.on_host_data(b'waiting')
    host.arq.on_host_abort()
    provider.gate.set()
    assert "7 bytes waiting for the link's encryption were not sent" in host.log_lines


def test_an_unencrypted_link_says_so_before_any_text(provider):
    provider.clear = True
    pair = linked(Pair())
    said = [line for line in pair.stations[0].ptc.log_lines if CIPHER.NOTICE in line]
    assert said == ['ENCRYPTION: link with W1AW is in the clear']
    exchange(pair, b'in the clear', b'as agreed')


def test_a_caller_with_another_key_ends_the_link_and_shows_no_noise(provider):
    host, keyed = called_host(provider)
    packet(host, 1, b'1w9ssj\r', sealed=False)
    served(host, lambda: host.arq._qrt_pending)
    assert any('the first packet names no caller' in line for line in host.log_lines)
    assert not host.channel(host.ptchn).rx
    assert not host.arq.on_host_data(b'never in the clear')
    assert not host.arq._outbuf


def test_clearing_the_buffer_clears_waiting_text(provider):
    host, _ = called_host(provider)
    host.arq.on_host_data(b'z' * 200)
    host.arq.clear_unsent()
    assert host.arq.payload_ledger.pending == 0 and not host.arq.payload_ledger.waiting


def test_a_peers_packet_is_opened_once(provider):
    host, _ = called_host(provider)
    packet(host, 1, b'1w9ssj\r')
    served(host, lambda: host.arq.cipher.settled)
    seen = len(provider.read)
    for _ in range(3):
        packet(host, 2, b'once')
    assert len(provider.read) == seen + 1 and bytes(host.channel(host.ptchn).rx) == b'once'


def p4_body(text, *, source_mode=0):
    from hfmodem.shrike.p4frame import Frame, Status
    from hfmodem.shrike.p4observation import Observation, Registered, RegisteredObservation
    status = Status(0, source_mode)
    return RegisteredObservation(Observation(Kind.BODY, 48000, 0, 100000, 100000, .81, 0., 1.,
        frame=Frame(text, status, 0)), Registered.NEW)


def test_a_p4_packet_read_into_an_armed_slot_is_opened_once(provider):
    from hfmodem.shrike.p4host import packet_form
    from hfmodem.shrike.p4turn import P4Turn
    cipher = CIPHER.LinkCipher(provider, CIPHER.LinkContext('W9SSJ', 'W1AW', True))
    while cipher.working:
        time.sleep(.001)
    arq = types.SimpleNamespace(cipher=cipher, _outbuf=bytearray())
    turn = types.SimpleNamespace(outbox=types.SimpleNamespace(arq=arq, inflight=b''), adapter=P4Host(), _emissions={},
        _takes_loan=lambda reg: False, state=types.SimpleNamespace(name='IRS_ANSWER'), _slot_decision=types.SimpleNamespace(
            slot=5, observations=[], proposal=None))
    turn._opened = types.MethodType(P4Turn._opened, turn)
    plain = b'a body in an armed slot'.ljust(31, b'\x1e')
    kind = p4_body(b'').observation.kind
    reg = p4_body(shifted(plain, packet_form(kind, 31, 0)))
    P4Turn.replace(turn, 5, [(reg, 6)], now=9, publishable=lambda: True)
    (staged, _), = turn._slot_decision.observations
    assert staged.observation.frame.data == plain and isinstance(staged.observation.frame, OpenedFrame)
    assert turn._opened(staged) is staged and len(provider.read) == 1
    empty = turn._opened(p4_body(spec.field_fill(31), source_mode=6)).observation.frame
    assert empty.data == b'\x1e' * 31 and not empty.status.source_mode


def setting_up(provider, *, calling):
    """A link's cipher that has the peer's half of the setup and has sent its own."""
    provider.exchange = True
    cipher = CIPHER.LinkCipher(provider, CIPHER.LinkContext('W9SSJ', 'W1AW', calling))
    settled_down(cipher)
    if calling:
        cipher.request()
        cipher.seal(b'K1', CIPHER.Field(4, 5, False, True, 0))
    return cipher


def settled_down(cipher):
    while cipher.working:
        time.sleep(.001)


@pytest.mark.parametrize('protocol', [Protocol.PACTOR1, Protocol.PACTOR2])
@pytest.mark.parametrize('setup', [True, False])
def test_a_repeated_request_retries_the_same_changeover(provider, protocol, setup):
    from hfmodem.tests.shrike.test_changeover_request import _receiving
    air, arq = _receiving()
    if setup:
        arq.cipher = setting_up(provider, calling=True)
        arq.on_host_supervisor(b'answer')
    else:
        arq.on_host_data(b'answer')
    field = compress.supervisor_block('K2') if setup else b''
    for _ in range(2):
        arq.on_rx_packet(0 if protocol == Protocol.PACTOR1 else 1, field, 0x41, True,
                         protocol=protocol)
        arq.on_cycle()
        assert arq.unconfirmed_breakin and arq.tx_acked_bytes == 0
    assert len(air.packets) >= 2 and air.packets[-1] == air.packets[-2]


def test_a_p4_offer_repeats_after_the_setup_body_is_acknowledged(provider):
    from hfmodem.shrike.p4observation import Registered
    from hfmodem.tests.shrike.test_p4turn import FS, machine, word
    turn, arq = machine(data='long', breakin='stock', managed_application=True)
    cipher = arq.cipher = setting_up(provider, calling=False)
    reply = cipher.record('K', b'1')
    arq.on_host_supervisor(reply)
    turn._begin_data_turn(0)
    assert turn.keyed().payload == reply
    at = round(.92 * FS)
    early = word('X27', at, partial=True, responds_to=0)
    turn.observe(early, now=at + round(.21 * FS))
    slot = round(1.25 * FS)
    turn.decide(slot - turn.lead)
    offer = turn.keyed()
    assert (offer.kind, offer.status, offer.payload) == (Kind.NORMAL, 0x41, b'')
    turn.decide(slot)
    assert arq.tx_acked_bytes == 0
    turn.observe(word('X27', at, outcome=Registered.CONFIRMED, replaced=early.observation,
                      answered=slot, responds_to=0), now=slot + 1)
    assert arq.tx_acked_bytes == len(reply)
    again = turn.decide(2 * slot - turn.lead)
    assert (again.kind, again.status, again.payload) == (Kind.NORMAL, 0x41, b'')


@pytest.mark.parametrize('head_first', [True, False])
@pytest.mark.parametrize('text', [b'text', b''])
def test_a_request_that_answers_the_setup_takes_the_turn(provider, head_first, text):
    """The word a request begins with is read first, and our packet is held until
    the request's body acknowledges it."""
    from hfmodem.shrike.p4host import packet_form
    from hfmodem.shrike.p4turn import State as P4State
    from hfmodem.tests.shrike.test_p4turn import FS, body, machine, word
    turn, arq = machine(breakin='stock')
    heard = []
    turn.adapter = P4Host(types.SimpleNamespace(deliver=heard.append, supervisor=lambda *a: None))
    cipher = arq.cipher = setting_up(provider, calling=False)
    cipher.up = True
    arq.on_host_supervisor(cipher.record('K', b'1'))
    turn._data(0, P4State.ISS_DATA_ACK, Kind.BODY)
    turn.keyed()
    field = turn.outbox.inflight.ljust(31, b'\x1e')
    assert cipher.seal(field, packet_form(Kind.BODY, 31, 0)) == field and cipher.poll() is None
    at = round(.92 * FS)
    if head_first:
        turn.observe(word('Y27', at, extent=.8, responds_to=0))
        turn.decide(at + round(.92 * FS) - turn.lead)
        assert turn.outbox.held and not arq.tx_acked_bytes
    plain = text.ljust(31, b'\x1e')
    sealed = shifted(plain, packet_form(Kind.BODY, 31, 0x40)) if text else plain
    request = body(at, sealed, 0x40)
    turn.observe(dataclasses.replace(request, responds_to=0), now=at + FS)
    assert cipher.poll() == 'shift' and not arq._outbuf
    assert b''.join(heard) == text


@pytest.mark.parametrize('pactor, first, again', [(1, 20, 8), (2, 32, 5), (3, 23, 5), (4, 31, 22)])
def test_a_setup_block_cut_again_after_the_agreement_is_read_in_the_clear(provider, pactor, first, again):
    cipher = setting_up(provider, calling=True)
    said = compress.supervisor_block('K2' + 'x' * (first - 4))
    form = CIPHER.Field(pactor, 2, False, True, 0)
    assert cipher.open(said, form, turned=True) == said
    cipher.record('K', b'2')
    settled_down(cipher)
    assert cipher.poll() == 'shift'
    recut = form._replace(speed=1, turn=False)
    for start in range(0, first, again):
        field = said[start:start + again].ljust(again, b'\x1e')
        assert cipher.open(field, recut) == field
    assert cipher.open(shifted(b'the text', recut), recut) == b'the text'


def test_waiting_text_is_counted_once():
    ledger = PayloadLedger()
    ledger.accept(EVERY)
    assert ledger.unconfirmed == EVERY and ledger.pending == 256
    ledger.queue(compress.transparent(EVERY), ledger.waiting.popleft(), waited=True)
    assert ledger.unconfirmed == EVERY
    assert ledger.settle(ledger.wire_pending) == EVERY and ledger.pending == 0


# -- the monitor ----------------------------------------------------------

def watched(*events, sealed=True):
    text = monitor._Text()
    call = rxfront.Event(0, 'connect', '', connect=types.SimpleNamespace(callsign='W1AW'))
    return [line.split(maxsplit=1)[1] for ev in (call, heard(2.5, 1, b'1w9ssj\r', sealed=sealed), *events)
            for line in text.lines(ev) if line.strip() != 'TEXT     [8-bit ASCII]']


def test_the_monitor_reads_both_directions_and_past_a_missed_packet(provider):
    lines = watched(heard(3.75, 2, b'first words '), heard(5, 2, b'first words '),
                    heard(7.5, 0, b'and more'), heard(8.4, 0, b'reply', breakin=True))
    assert [line.split('] ', 1)[-1] for line in lines[-3:]] == ['first words ', 'and more', 'reply']
    assert provider.opened == [CIPHER.LinkContext('', 'W1AW', False, True)]


def test_the_monitor_shows_a_clear_link_as_received(provider):
    lines = watched(heard(3.75, 2, b'plain text', sealed=False), sealed=False)
    assert lines[-1].endswith('plain text') and not provider.opened


def test_the_monitor_says_that_no_key_fits(provider, monkeypatch):
    monkeypatch.setattr(Shift, 'open', lambda self, field, form: bytes(b ^ 0xaa for b in field))
    assert any(monitor.NO_KEY in line for line in watched())


def test_the_monitor_shows_no_exception_text(provider):
    provider.clear = RuntimeError('secret')
    text = ' '.join(watched(heard(3.75, 2, b'other ')))
    assert 'the payload cipher failed (RuntimeError)' in text and 'secret' not in text
