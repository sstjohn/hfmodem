# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import tempfile

import pytest

from hfmodem.mailroom.chat import ChatRows
from hfmodem.contact import vchat as v
from hfmodem.kestrel.host.protocol import VERSION_STRING
from hfmodem.tests.evidence import RECORD, require_input

SESSIONS = RECORD / 'operator-data' / 'working' / 'vara-chat' / 'sessions'


def utc(record):
    return datetime.fromisoformat(record['utc']).timestamp()

P0_FIXTURE = Path(__file__).parent / 'fixtures' / 'varac-p0.json'
P0 = json.loads(P0_FIXTURE.read_text(encoding='utf-8')) if P0_FIXTURE.exists() else {}
P1 = {row['message_index']: row for row in
      json.loads((Path(__file__).parent / 'fixtures' / 'varac-p1.json').read_text(encoding='utf-8'))}
#: Session 021's VMail, R04 slot -2, 1551.868–1561.077 s: 196 counted
#: characters, 197 UTF-8 bytes, with the closing '>' in the count.
VMAIL_021 = P1[126]['content'] + '>'


def vmail_arrives(desk, content=VMAIL_021):
    desk.host.data.incoming.append(v.frame_message(content))
    desk.tick()


class Socket:
    def __init__(self, respond=lambda value: None):
        self.incoming = deque()
        self.sent = []
        self.closed = False
        self.respond = respond

    def sendall(self, data):
        assert not self.closed
        self.sent.append(data)
        self.respond(data)

    def recv(self, size):
        return self.incoming.popleft()

    def close(self):
        self.closed = True


class Host:
    def __init__(self, *, replies=None, kiss=False):
        self.now = 0
        self.events = []
        self.replies = replies or {}
        self.command = Socket(self.respond)
        self.data = Socket()
        # A KISS frame keys as a CQFRAME does, with no reply of its own.
        self.kiss = Socket(lambda data: self.lines(*CQ_DONE[1:])) if kiss else None
        self.client = v.Client(self.command, self.data, self.kiss, clock=lambda: self.now, ready=self.ready,
                               event=self.events.append)
        self.client.mycall = 'W9SSJ'
        self.client.bandwidth = 500

    def respond(self, data):
        command = data.decode().rstrip('\r')
        defaults = {'VERSION': ['VERSION 4.9.0'],
                    'CLEANTXBUFFER': ['CLEANTXBUFFER BUFFEREMPTY']}
        if self.replies.get('VERSION') == [VERSION_STRING]:
            defaults['CANCELFRAME'] = ['FRAME CANCELLED']
        supported = command.split()[0] in (
            'LISTEN', 'PUBLIC', 'CWID', 'COMPRESSION', 'MYCALL', 'BW500', 'BW2300',
            'BW2750', 'BW500MAX2750', 'BW2300MAX2750', 'BW2750MAX2750', 'BW2750MAX500', 'BW500MAX500',
            'CHAT', 'CQFRAME', 'CONNECT', 'DISCONNECT', 'ABORT')
        response = self.replies.get(command, defaults.get(command, ['OK'] if supported else ['WRONG']))
        if callable(response):
            response = response()
        self.lines(*response)

    def lines(self, *lines):
        if lines:
            self.command.incoming.append(('\r'.join(lines) + '\r').encode())

    def ready(self, sockets, timeout):
        self.now += timeout
        return [stream for stream in sockets if stream.incoming]

    @property
    def sent(self):
        return [line.decode().rstrip('\r') for line in self.command.sent]


class TestCodec:
    __test__ = False
    source = 'synthetic test codec; not a public on-air encoding'

    def offset_hz(self, slot):
        return {1: -750, 2: 1500}[slot]

    def cq_command(self, call, slot, bandwidth):
        return f'CQFRAME {call} test-slot-{slot}'


@pytest.mark.parametrize('name,tag', [(name, tag) for name, tag in v.TAGS.items() if not tag.emit])
def test_literal_tags_round_trip(name, tag):
    parser = v.TextParser()
    parts = []
    for char in 'hello ' + tag.wire + ' world':
        parts += parser.feed(char)
    parts += parser.feed('', final=True)
    assert ''.join(part.raw for part in parts) == 'hello ' + tag.wire + ' world'
    assert [part.tag for part in parts if part.tag] == ['S' if name.startswith('S:') else name]
    if tag.emit:
        assert v.emit_tag(name) == tag.wire
    else:
        with pytest.raises(ValueError) as rejected:
            v.emit_tag(name)
        assert str(rejected.value) == f'Cannot send CHAT tag {name!r} in this form'


def test_unknown_and_incomplete_tags_are_never_dropped():
    raw = 'José <UNKNOWN:a>b</UNKNOWN> <NAME>Saul <incomplete'
    parser = v.TextParser()
    parts = parser.feed(raw) + parser.feed('', final=True)
    assert ''.join(part.raw for part in parts) == raw
    assert [part.tag for part in parts if part.tag] == ['NAME']
    with pytest.raises(ValueError):
        v.emit_tag('UNKNOWN')


def test_unavailable_sn_clears_the_previous_stations_report():
    desk = Desk(500)
    desk.hear('SN 9.4', 'CQFRAME W9SSJ 500')
    desk.hear('SN --', 'CQFRAME K5CG 500')
    assert desk.host.client.snr is None
    assert 'SN   -- ' in desk.legacy_said[-1]


def test_fragmented_utf8_and_tags_survive_both_ports():
    host = Host()
    raw = 'José <NAME>Saul <FUTURE:x> <unfinished'
    host.command.incoming.extend([b'SN -', b'9.3\rBITRATE (1)  18 bps RX\r'])
    host.data.incoming.extend(bytes([byte]) for byte in v.frame_message(raw))
    while host.data.incoming or host.command.incoming:
        host.client.poll()
    host.client.close()
    assert host.client.snr == -9.3
    assert host.client.bitrate == 'BITRATE (1)  18 bps RX'
    assert ''.join(e.raw for e in host.events if e.kind in ('text', 'tag')) == raw


@pytest.mark.parametrize('path', P0)
def test_p0_host_lines_replay_verbatim(path):
    require_input(P0_FIXTURE)
    host = Host()
    raw = [row['text'] for row in P0[path] if row['kind'] == 'cmd_rx']
    payload = ('\r'.join(raw) + '\r').encode()
    host.command.incoming.extend(payload[i:i + 37] for i in range(0, len(payload), 37))
    while host.command.incoming:
        host.client.poll()
    assert [e.raw for e in host.events if e.kind == 'host'] == raw


def p0_reply(path, command, who):
    require_input(P0_FIXTURE)
    rows = P0[path]
    at = next(i for i, r in enumerate(rows) if r['kind'] == 'cmd_tx'
              and r['who'] == who and r['text'] == command)
    result = []
    for row in rows[at + 1:]:
        if row['who'] != who:
            continue
        if row['kind'] == 'cmd_tx':
            break
        result.append(row['text'])
    return result


def test_cq_command_waits_for_recorded_completion_and_keeps_notifications():
    command = 'CQFRAME W9SSJ 500'
    reply = p0_reply('item4/20261018-135808-chat.jsonl', command, 'A')
    assert 'PENDING' in reply and 'CANCELPENDING' in reply
    host = Host(replies={command: reply})
    host.client.finish(host.client.cq_steps(command))
    assert not host.client.pending
    assert not host.client.ptt
    assert [e.raw for e in host.events if e.kind == 'host'] == reply


@pytest.mark.parametrize('reply', ['CLEANTXBUFFER BUFFEREMPTY', 'CLEANTXBUFFER FAILED ', 'CLEANTXBUFFER OK'])
def test_clean_buffer_exact_recorded_replies(reply):
    require_input(P0_FIXTURE)
    assert any(row['text'] == reply for rows in P0.values() for row in rows)
    host = Host(replies={'CLEANTXBUFFER': ['IAMALIVE', reply]})
    assert host.client.clean_buffer() == reply[len('CLEANTXBUFFER '):]


def test_optional_commands_work_on_older_kestrel():
    host = Host(replies={'LISTEN CQ': ['WRONG'], 'CLEANTXBUFFER': ['WRONG']})
    host.client.listen()
    assert host.sent == ['LISTEN CQ', 'LISTEN ON']
    with pytest.raises(v.Unsupported):
        host.client.clean_buffer()


@pytest.mark.parametrize('reply, reason', [(['WRONG'], 'answered WRONG'), (['OK'], 'never keyed'),
                                           (['OK', 'BUSY ON'], 'stayed busy')])
def test_cq_rejection_or_noop_is_not_transmission(reply, reason):
    host = Host(replies={'CQFRAME W9SSJ 500': reply})
    with pytest.raises(v.Unsupported, match=reason):
        host.client.finish(host.client.cq_steps('CQFRAME W9SSJ 500', timeout=.5))


@pytest.mark.parametrize('version', ['VERSION 4.9.0', VERSION_STRING])
def test_cq_dropped_on_a_busy_channel_is_sent_again_once_it_clears(version):
    # 20261023T032225838464Z: OK while BUSY ON, then BUSY OFF 1.8 s later and no key.
    keyed = ['OK', 'PENDING', 'PTT ON', 'PTT OFF', 'CANCELPENDING']
    replies = iter([['OK', 'BUSY OFF'], keyed])
    host = Host(replies={'VERSION': [version], 'CQFRAME W9SSJ-1 500': lambda: next(replies)})
    host.client.initialize('W9SSJ')
    host.command.sent.clear()
    host.client.finish(host.client.cq_steps('CQFRAME W9SSJ-1 500'))
    assert host.sent == (['CQFRAME W9SSJ-1 500', 'CANCELFRAME', 'CQFRAME W9SSJ-1 500']
                         if version == VERSION_STRING else ['CQFRAME W9SSJ-1 500'] * 2)
    assert host.now >= v.CLEAR_S
    assert not host.client.ptt
    assert [e for e in host.events if e.kind == 'held'] == [v.Event('held', 'CQ')]


def scripted(host, script):
    """Deliver each (seconds, line) of `script` once the fake clock reaches it."""
    ready = host.ready
    def deliver(sockets, timeout):
        while script and script[0][0] <= host.now:
            host.lines(script.pop(0)[1])
        return ready(sockets, timeout)
    host.client.ready = deliver


def test_a_cq_dropped_as_busy_is_not_sent_into_the_20_m_flicker():
    # 16:01:32-52Z on 20 m: BUSY toggled every 0.2-0.7 s and the CQ went to the host 12 times.
    rows = [json.loads(line) for line in require_input(
        SESSIONS / '20261023T155947666857Z' / 'host.jsonl').read_text(encoding='utf-8').splitlines()]
    sent = next(i for i, r in enumerate(rows) if r['utc'] == '2026-10-23T16:01:32.425+00:00'
                and r['raw'] == 'CQFRAME W9SSJ-3 500')
    start = utc(rows[sent])
    script = [(utc(r) - start, r['raw']) for r in rows[sent:]
              if r['raw'] in ('BUSY ON', 'BUSY OFF') and utc(r) - start <= 20]
    assert sum(r['raw'] == 'CQFRAME W9SSJ-3 500' for r in rows[sent:sent + 80]) == 12
    host = Host()
    host.client.busy = True
    scripted(host, script)
    with pytest.raises(v.Unsupported, match='stayed busy'):
        host.client.finish(host.client.cq_steps('CQFRAME W9SSJ-3 500'))
    assert host.sent == ['CQFRAME W9SSJ-3 500']
    assert [e for e in host.events if e.kind == 'held'] == [v.Event('held', 'CQ')]


@pytest.mark.parametrize('version', ['VERSION 4.9.0', VERSION_STRING])
def test_a_cq_dropped_as_busy_goes_once_the_host_reports_clear_long_enough(version):
    host = Host(replies={'VERSION': [version],
                         'CQFRAME W9SSJ-3 500': lambda: ['OK'] if len(host.sent) == 1 else CQ_DONE})
    host.client.initialize('W9SSJ')
    host.command.sent.clear()
    host.client.busy = True
    scripted(host, [(1, 'BUSY OFF'), (3, 'BUSY ON'), (4, 'BUSY OFF')])
    host.client.finish(host.client.cq_steps('CQFRAME W9SSJ-3 500'))
    assert host.sent == (['CQFRAME W9SSJ-3 500', 'CANCELFRAME', 'CQFRAME W9SSJ-3 500']
                         if version == VERSION_STRING else ['CQFRAME W9SSJ-3 500'] * 2)
    assert 4 + v.CLEAR_S <= host.now < 4 + v.CLEAR_S + 1


def test_initialization_leaves_the_host_not_listening_and_reporting_cqs():
    host = Host(replies={'VERSION': ['VERSION test-host']})
    host.client.initialize('w9ssj')
    assert host.sent == ['LISTEN OFF', 'PUBLIC ON', 'CWID OFF', 'COMPRESSION TEXT',
                         'CHAT ON', 'LISTEN OFF', 'MYCALL W9SSJ', 'BW500MAX2750', 'VERSION']
    host.lines('CQFRAME N9TEST-15 500')
    host.client.poll()
    assert host.events[-1] == v.Event('host', 'CQFRAME N9TEST-15 500')
    with pytest.raises(v.HostError):
        host.client.send_text('no')
    assert not host.data.sent


@pytest.mark.parametrize('bw', v.BANDWIDTHS)
def test_initialization_sets_the_session_bandwidth(bw):
    host = Host(replies={'VERSION': ['VERSION test-host']})
    host.client.initialize('w9ssj', bw)
    assert f'BW{bw}MAX2750' in host.sent and host.client.bandwidth == bw


@pytest.mark.parametrize('bw', v.BANDWIDTHS)
def test_a_host_without_the_upper_limit_is_set_to_the_one_width(bw):
    host = Host(replies={'VERSION': ['VERSION test-host'], f'BW{bw}MAX2750': ['WRONG']})
    host.client.initialize('w9ssj', bw)
    assert [line for line in host.sent if line.startswith('BW')] == [f'BW{bw}MAX2750', f'BW{bw}']
    assert host.client.bandwidth == bw


@pytest.mark.parametrize('limit,expected', [(500, 500), (1200, 500), (2000, 500), (2300, 2300),
                                            (2400, 2300), (2450, 2300), (2750, 2750)])
def test_answer_limit_keeps_the_call_width(limit, expected):
    from hfmodem.core.config import Listener
    station = automatic_station()
    station.listener = Listener(answer_bw=limit)
    host = Host(replies={'VERSION': ['VERSION test-host'], 'BW2750MAX2300': ['OK']})
    host.client.initialize('w9ssj', 2750, cfg=station, dial=7_102_000)
    assert f'BW2750MAX{expected}' in host.sent
    host.client.answer_on(7_103_000)
    assert host.client.answer_max == 500
    host.client.answer_on(7_102_000)
    assert host.client.answer_max == expected and host.client.bandwidth == 2750


def test_answer_limit_also_caps_calls_on_a_single_width_host():
    from hfmodem.core.config import Listener
    station = automatic_station()
    station.listener = Listener(answer_bw=2300)
    host = Host(replies={'BW2750MAX2300': ['WRONG']})
    host.client.initialize('w9ssj', 2750, cfg=station, dial=7_102_000)
    assert [s for s in host.sent if s.startswith('BW')] == ['BW2750MAX2300', 'BW2300']
    assert host.client.bandwidth == 2300


def automatic_station():
    from types import SimpleNamespace
    from hfmodem.core.regulatory import Control, profile
    return SimpleNamespace(profile=profile('part97', licence='extra'), control=Control('automatic'),
                           declared_power_w=None)


@pytest.mark.parametrize('initial', [7_102_000, 7_103_000])
def test_single_width_host_observes_the_segment_limit_and_restores_the_call_width(initial):
    from hfmodem.kestrel.host.server import HostSession
    from hfmodem.kestrel.host.vara_modem import VaraHostModem
    from hfmodem.tests.kestrel.test_any_width import WidthIO, request, stream

    host, modem, warnings = Host(), VaraHostModem(WidthIO()), []
    modem.answers_any_width = False
    session = HostSession(Socket(host.command.incoming.append), Socket(), modem)
    modem.start(session)
    host.command.respond = lambda data: session._dispatch(data.decode().rstrip('\r'))
    client = host.client
    client.initialize('W9SSJ', 2300, cfg=automatic_station(), dial=initial, warn=warnings.append)
    client.listen()
    flow = v.Flow(client, lambda hz: None, band=40)
    flow.tuned(7_103_000)
    modem.poll()
    assert [s for s in host.sent if s.startswith('BW')][-2:] == ['BW2300MAX500', 'BW500']
    assert warnings == ['VARA calls and answers at 500 Hz here under the band rules.']
    assert (client.bandwidth, client.width, client.answer_max) == (500, 500, 500)
    assert modem.bandwidth == session.bandwidth == '500'
    assert stream(modem.station, request('2300')) is None
    assert stream(modem.station, request('500')) is not None
    client.request('ABORT')
    modem.poll()
    flow.tuned(7_102_000)
    modem.poll()
    assert host.sent[-2:] == ['BW2300MAX2750', 'BW2300']
    assert client.width == client.bandwidth == 2300
    assert modem.bandwidth == session.bandwidth == '2300'


def test_single_width_monitor_keeps_the_selected_call_width_until_answering_another_cq():
    desk = Desk(bw=2300, BW2300MAX500=['WRONG'], BW500MAX500=['WRONG'])
    client = desk.host.client
    client.answer_max = 500
    client._warn = desk.said.append
    client.set_bandwidth(2300)
    desk.session.monitor()
    assert client.bandwidth == 500 and desk.sent.count('BW500') == 1
    assert any('monitoring 14105.000 kHz at 500 Hz' in line for line in desk.said)
    desk.hear('CQFRAME K7ABC 500')
    desk.session.command('/answer 1')
    desk.drive(until=lambda: 'CONNECT W9SSJ K7ABC' in desk.sent)
    assert desk.sent[-3:] == ['BW500', 'LISTEN OFF', 'CONNECT W9SSJ K7ABC']


def test_rejected_single_width_does_not_announce_a_setting():
    warnings = []
    with pytest.raises(v.Unsupported, match='BW500'):
        v.vara_width(lambda command: 'WRONG', 2300, 500, warnings.append)
    assert warnings == []


def test_default_chat_answers_every_width_on_one_dial():
    from hfmodem.kestrel.host.server import HostSession
    from hfmodem.kestrel.host.vara_modem import VaraHostModem
    from hfmodem.tests.kestrel.test_any_width import VF, WIDTHS, WidthIO, request, stream

    host, modem = Host(), VaraHostModem(WidthIO())
    session = HostSession(Socket(host.command.incoming.append), Socket(), modem)
    modem.start(session)
    host.command.respond = lambda data: session._dispatch(data.decode().rstrip('\r'))
    client = host.client
    client.initialize('W9SSJ')
    client.listen()
    modem.poll()
    for bw in WIDTHS:
        assert stream(modem.station, request(bw)) is not None
        assert modem.station._take_link_setup(VF.link_setup_frame(
            'K7ABC', bw=bw, high_speed=False, compression='OFF'))
        while host.command.incoming:
            client.poll(0)
        assert client.connected and client.width == int(bw) and client.bandwidth == 500
        client.request('ABORT')
        modem.poll()
        while host.command.incoming:
            client.poll(0)
        assert not client.connected and client.width == 500


def test_the_width_of_a_link_is_the_callers_and_ends_with_it():
    desk = Desk()
    desk.host.client.bandwidth = desk.session.bandwidth = 2300
    desk.hear('CONNECTED N9TEST W9SSJ 500')
    assert (desk.host.client.width, desk.host.client.bandwidth) == (500, 2300)
    assert desk.session.contact['bandwidth_hz'] == 500
    assert any('connected N9TEST at 500 Hz' in line for line in desk.said)
    desk.hear('DISCONNECTED')
    assert desk.host.client.width == 2300


def test_a_caller_above_the_limit_is_said_once_for_its_repeats():
    desk = Desk(bw=2750)
    desk.host.client.answer_max = 500
    for _ in range(4):
        desk.hear('UNANSWERED W9SSJ 2300')
    said = 'a station called W9SSJ at 2300 Hz; not answered: the limit here is 500 Hz'
    assert desk.said.count(said) == 1
    desk.host.now += v.TOO_WIDE_S
    desk.hear('UNANSWERED W9SSJ 2300')
    assert desk.said.count(said) == 2


def test_chat_answer_limit_tracks_initial_dial_slot_and_connected_retune():
    host, warnings = Host(), []
    client = host.client
    client.initialize('W9SSJ', 2750, cfg=automatic_station(), dial=7_103_000, warn=warnings.append)
    assert 'BW2750MAX500' in host.sent and 'Calls stay at 2750 Hz' in warnings[-1]
    flow = v.Flow(client, lambda hz: None, band=40)
    flow.tune(7_102_000)
    assert host.sent[-1] == 'BW2750MAX2750'
    client._line('CONNECTED K7ABC W9SSJ 2300')
    flow.received_tuned(7_103_000)
    assert host.sent[-1] == 'BW2750MAX500'
    assert (client.bandwidth, client.width, client.answer_max) == (2750, 2300, 500)


def single_width_host(dial):
    host = Host(replies={'BW2300MAX2750': ['WRONG'], 'BW2300MAX500': ['WRONG']})
    def width():
        return ['WRONG'] if host.client.connected else ['OK']
    host.replies.update(BW500=width, BW2300=width)
    warnings = []
    host.client.initialize('W9SSJ', 2300, cfg=automatic_station(), dial=dial, warn=warnings.append)
    warnings.clear()
    return host, warnings


@pytest.mark.parametrize('origin,target,limit,width', [
    (7_102_000, 7_103_000, 500, 500),
    (7_103_000, 7_102_000, 2750, 2300),
])
def test_connected_width_refusal_waits_for_an_explicit_width_setting(origin, target, limit, width):
    host, warnings = single_width_host(origin)
    client = host.client
    flow = v.Flow(client, lambda hz: None, band=40)
    flow.tuned(origin)
    initial = client.bandwidth
    host.lines(f'CONNECTED K7ABC W9SSJ {initial}')
    client.poll()
    flow.received_tuned(target)
    commands = [f'BW2300MAX{limit}', f'BW{width}']
    assert host.sent[-2:] == commands
    assert flow.dial == target and host.events[-1] == v.Event('tune', str(target))
    assert (client.answer_max, client.bandwidth, client.width) == (limit, initial, initial)
    assert not warnings
    before = len(host.sent)
    host.lines('PTT ON', 'DISCONNECTED')
    client.poll()
    assert len(host.sent) == before
    host.lines('PTT OFF')
    client.poll()
    client.poll()
    assert len(host.sent) == before
    client.set_bandwidth(2300)
    assert host.sent[before:] == commands
    assert client.width == client.bandwidth == width
    assert (client.requested_bandwidth or client.bandwidth) == 2300
    assert len(warnings) == int(width == 500)


def test_idle_width_refusal_is_an_error():
    host, warnings = single_width_host(7_102_000)
    host.replies['BW500'] = ['WRONG']
    with pytest.raises(v.Unsupported, match='BW500'):
        host.client.answer_on(7_103_000)
    assert host.client.bandwidth == 2300 and not warnings


def test_disconnect_waits_for_its_reply_without_retrying_the_width():
    host, warnings = single_width_host(7_102_000)
    client = host.client
    host.lines('CONNECTED K7ABC W9SSJ 2300')
    client.poll()
    client.answer_on(7_103_000)
    def disconnect():
        host.lines('DISCONNECTED')
        return ['OK']
    host.replies['DISCONNECT'] = disconnect
    client.disconnect()
    assert host.sent[-1] == 'DISCONNECT'
    assert client.bandwidth == 2300 and not warnings
    client.set_bandwidth(2300)
    assert host.sent[-3:] == ['DISCONNECT', 'BW2300MAX500', 'BW500']
    assert client.bandwidth == 500 and len(warnings) == 1
    assert not host.command.incoming


@pytest.mark.parametrize('accept_first', [False, True])
def test_received_qsy_completes_across_a_width_refusal(accept_first):
    from hfmodem.contact.wire_profile import VaraWireProfile
    host, _ = single_width_host(7_103_000)
    client, tunes = host.client, []
    def retune(target, generation):
        tunes.append(target)
        if not accept_first:
            host.data.incoming.append(v.frame_message('<TL>'))
        yield from ()
    flow = v.Flow(client, tunes.append, band=40, received_retune_steps=retune,
                  wire_profile=VaraWireProfile(accept_before_move=accept_first))
    flow.tuned(7_103_000)
    assert client.bandwidth == 500
    def reply(data):
        if data == v.frame_message('<QSYR>'):
            host.lines('BUFFER 0')
        if data == v.frame_message('<TL>' if accept_first else '<QSYR>'):
            host.data.incoming.append(v.frame_message('de K7ABC <R+01>'))
    host.data.respond = reply
    host.lines('CONNECTED K7ABC W9SSJ 500', 'SN 2')
    host.data.incoming.append(v.frame_message('<QF:7102000>'))
    client.poll()
    request, after, generation, origin = flow.receive()
    flow.answer_qsy(request, after=after, generation=generation, origin=origin)
    assert tunes == [7_102_000] and flow.dial == tunes[0]
    assert client.connected and flow.state is v.State.CONNECTED
    assert client.width == client.bandwidth == 500 and client.answer_max == 2750
    assert host.sent[-2:] == ['BW2300MAX2750', 'BW2300']
    assert host.data.sent[0] == v.frame_message('<QSYR>')
    assert host.data.sent[-1] == v.frame_message('de W9SSJ <R+02>')
    host.lines('DISCONNECTED')
    client.poll()
    assert client.bandwidth == 500
    client.set_bandwidth(2300)
    assert client.bandwidth == 2300


def test_initialization_refuses_a_width_vchat_does_not_use():
    host = Host()
    with pytest.raises(ValueError):
        host.client.initialize('W9SSJ', 1000)
    assert not host.sent


def test_connect_text_and_called_station_disconnect():
    reply = p0_reply('item7/20261018-140023-chat.jsonl', 'DISCONNECT', 'B')
    assert 'DISCONNECTED' in reply
    host = Host(replies={'CONNECT W9SSJ N9TEST': ['OK', 'SN 20.5', 'CONNECTED W9SSJ N9TEST 500'],
                         'DISCONNECT': reply})
    host.client.finish(host.client.connect_steps('n9test'))
    host.client.send_text('café\n')
    host.client.send_tag('DISC')
    assert host.data.sent == [b'5 caf\xc3\xa9\n', b'6 <DISC>']
    host.client.disconnect()
    assert not host.client.connected


def test_timeout_closes_streams_to_prevent_reply_desynchronization():
    host = Host(replies={'BW500': []})
    with pytest.raises(TimeoutError):
        host.client.request('BW500', timeout=.2)
    assert host.command.closed and host.data.closed


def test_second_port_open_failure_closes_first():
    command = Socket()
    def connect(address, **kwargs):
        if address[1] == 8300:
            return command
        raise OSError('data unavailable')
    with pytest.raises(OSError):
        v.Client.open(connect=connect)
    assert command.closed


def test_eof_flushes_pending_text_and_closes_both_ports():
    host = Host()
    host.data.incoming.extend([b'7 <future', b''])
    host.client.poll()
    with pytest.raises(v.HostError, match='closed'):
        host.client.poll()
    assert host.command.closed and host.data.closed
    assert host.events[-1].raw == '<future'


def flow_host(answer=False):
    host = Host(replies={'CQFRAME W9SSJ test-slot-1':
                        ['OK', 'PENDING', 'PTT ON', 'PTT OFF', 'CANCELPENDING'],
                        'LISTEN CQ': ['OK', 'CONNECTED N9TEST W9SSJ 500'] if answer else ['OK']})
    tunes = []
    flow = v.Flow(host.client, tunes.append, codec=TestCodec())
    return host, tunes, flow


@pytest.mark.parametrize('answer', [True, False])
def test_slot_sniff_two_cqs_qsy_wait_and_return(answer):
    host, tunes, flow = flow_host(answer)
    assert host.client.finish(flow.cq_steps(1, sniff_seconds=.3, wait_seconds=.5)) is answer
    assert tunes == [14_104_250, 14_105_000, 14_104_250] + ([] if answer else [14_105_000])
    assert host.sent.count('CQFRAME W9SSJ test-slot-1') == 2
    assert flow.state == (v.State.CONNECTED if answer else v.State.RETURNED)
    order = [(e.kind, e.raw) for e in host.events if e.kind in ('tune', 'command')]
    assert order.index(('tune', '14104250')) < order.index(('command', 'CQFRAME W9SSJ test-slot-1'))
    assert order.index(('command', 'LISTEN CQ')) > order.index(('command', 'CQFRAME W9SSJ test-slot-1'))


def test_cqs_start_one_vchat_period_apart_on_the_calling_frequency():
    host, tunes, flow = flow_host()
    starts = []
    def frame():
        starts.append(host.now)
        host.now += 5.62
        return ['OK', 'PENDING', 'PTT ON', 'PTT OFF', 'CANCELPENDING']
    host.replies['CQFRAME W9SSJ test-slot-1'] = frame
    assert not host.client.finish(flow.cq_steps(1, sniff_seconds=.3, wait_seconds=.5))
    assert len(starts) == v.CQ_FRAMES == 2
    assert v.CQ_PERIOD_S <= starts[1] - starts[0] < v.CQ_PERIOD_S + .2
    assert [e.raw for e in host.events if e.kind == 'cq'] == ['1/2', '2/2']
    said = [e.raw for e in host.events]
    assert not any(e.kind == 'tune' for e in host.events[said.index('1/2'):said.index('2/2')])


def test_busy_slot_does_not_call():
    host, tunes, flow = flow_host()
    flow.occupied = lambda: True
    assert not host.client.finish(flow.cq_steps(1, sniff_seconds=.2))
    assert tunes[-1] == 14_105_000
    assert not any(command.startswith('CQFRAME') for command in host.sent)


def test_missing_slot_evidence_refuses_before_tuning_or_host_commands():
    host, tunes, flow = flow_host()
    flow.codec = None
    with pytest.raises(v.EvidenceMissing):
        host.client.finish(flow.cq_steps(1))
    with pytest.raises(v.EvidenceMissing):
        host.client.finish(flow.call_steps('N9TEST', slot=1))
    assert not tunes and not host.sent


def test_qsy_failure_never_calls():
    host, tunes, flow = flow_host()
    def fail(dial):
        raise OSError('tuner unavailable')
    flow.tuner = fail
    with pytest.raises(OSError):
        host.client.finish(flow.cq_steps(1))
    assert flow.state == v.State.FAILED
    assert not any(command.startswith('CQFRAME') for command in host.sent)


@pytest.mark.parametrize('flag', ['ptt', 'pending', 'connected'])
def test_no_retune_during_link_or_keying(flag):
    host, tunes, flow = flow_host()
    setattr(host.client, flag, True)
    with pytest.raises(v.HostError, match='Cannot QSY'):
        flow.tune(14_105_000)
    assert not tunes


def test_call_with_known_slot_tunes_before_connect():
    host, tunes, flow = flow_host()
    host.replies['CONNECT W9SSJ N9TEST'] = ['OK', 'CONNECTED W9SSJ N9TEST 500']
    host.client.finish(flow.call_steps('N9TEST', slot=2))
    assert tunes == [14_106_500]
    assert flow.state == v.State.CONNECTED


@pytest.mark.parametrize('bw', v.BANDWIDTHS)
def test_cq_at_each_bandwidth_advertises_it_and_waits_on_the_same_slot(bw):
    command = f'CQFRAME W9SSJ-2 {bw}'
    host = Host(replies={'VERSION': ['VERSION test-host'],
                         command: ['OK', 'PENDING', 'PTT ON', 'PTT OFF', 'CANCELPENDING'],
                         'LISTEN CQ': ['OK', f'CONNECTED KK6SVV W9SSJ {bw}']})
    host.client.initialize('W9SSJ', bw)
    tunes = []
    assert host.client.finish(v.Flow(host.client, tunes.append).cq_steps(2, sniff_seconds=.2, wait_seconds=.5))
    assert tunes == [14_103_500, 14_105_000, 14_103_500]
    assert host.sent.count(command) == 2
    assert host.sent.index(f'BW{bw}MAX2750') < host.sent.index(command) < host.sent.index('LISTEN CQ')
    assert not any(line.startswith('BW') for line in host.sent[host.sent.index(command):])


@pytest.mark.parametrize('bw', v.BANDWIDTHS)
def test_call_at_each_bandwidth_connects_on_the_slot(bw):
    host = Host(replies={'VERSION': ['VERSION test-host'],
                         'CONNECT W9SSJ K7QB': ['OK', f'CONNECTED W9SSJ K7QB {bw}']})
    host.client.initialize('W9SSJ', bw)
    tunes = []
    host.client.finish(v.Flow(host.client, tunes.append).call_steps('K7QB', slot=12))
    assert tunes == [14_106_500]
    assert host.sent.index(f'BW{bw}MAX2750') < host.sent.index('CONNECT W9SSJ K7QB')


def test_wait_timeout_during_pending_link_does_not_qsy():
    host, tunes, flow = flow_host()
    host.replies['LISTEN CQ'] = ['OK', 'PENDING']
    with pytest.raises(v.HostError, match='staying on the slot'):
        host.client.finish(flow.cq_steps(1, sniff_seconds=.2, wait_seconds=.2))
    assert tunes[-1] == 14_104_250


def test_failed_cq_never_moves_to_slot():
    host, tunes, flow = flow_host()
    host.replies['CQFRAME W9SSJ test-slot-1'] = ['OK']
    with pytest.raises(v.Unsupported):
        host.client.finish(flow.cq_steps(1, sniff_seconds=.2))
    assert tunes == [14_104_250, 14_105_000]
    assert flow.state == v.State.FAILED


def test_sniff_uses_fresh_busy_state_and_keeps_transient_occupancy():
    host = Host()
    flow = v.Flow(host.client, lambda hz: host.lines('BUSY OFF'))
    assert host.client.finish(flow.sniff_steps(14_104_250, .3))
    flow.tuner = lambda hz: host.lines('BUSY ON', 'BUSY OFF')
    assert not host.client.finish(flow.sniff_steps(14_104_250, .3))
    flow.tuner = lambda hz: None
    assert host.client.finish(flow.sniff_steps(14_104_250, .3))


def test_quiet_sniff_waits_full_window_after_tuning():
    host = Host()
    tuned_at = []
    def tune(dial):
        host.now += 2
        tuned_at.append(host.now)
    flow = v.Flow(host.client, tune)
    def ready(sockets, timeout):
        if tuned_at:
            assert flow.state == v.State.SNIFFING
            assert host.client.busy is None
        return host.ready(sockets, timeout)
    host.client.ready = ready
    assert host.client.finish(flow.sniff_steps(14_104_250, 5))
    assert host.now == pytest.approx(tuned_at[0] + 5)


@pytest.mark.parametrize('reports', [('BUSY ON',), ('BUSY ON', 'BUSY OFF')])
@pytest.mark.parametrize('arrival', ['early', 'late', 'during-tune'])
def test_busy_report_in_sniff_window_prevents_cq(reports, arrival):
    host, tunes, flow = flow_host()
    def tune(dial):
        tunes.append(dial)
        if arrival == 'during-tune':
            for report in reports:
                host.client._line(report)
    flow.tuner = tune
    reported = False
    def ready(sockets, timeout):
        nonlocal reported
        if flow.state == v.State.SNIFFING and not reported:
            if arrival == 'early' or (arrival == 'late' and host.now + timeout >= .6):
                host.lines(*reports)
                reported = True
        return host.ready(sockets, timeout)
    host.client.ready = ready
    assert not host.client.finish(flow.cq_steps(1, sniff_seconds=.5))
    assert tunes == [14_104_250, 14_105_000]
    assert not any(command.startswith('CQFRAME') for command in host.sent)


@pytest.mark.parametrize('stale', ['processed', 'queued', 'after-listen-off'])
def test_pre_tune_busy_report_does_not_prevent_cq(stale):
    host, tunes, flow = flow_host(answer=True)
    if stale == 'processed':
        host.client._line('BUSY ON')
    elif stale == 'queued':
        host.lines('BUSY ON')
    else:
        def listen_off():
            host.lines('OK')
            host.lines('BUSY ON')
            return []
        host.replies['LISTEN OFF'] = listen_off
    assert host.client.finish(flow.cq_steps(1, sniff_seconds=.3, wait_seconds=.5))
    assert host.sent.count('CQFRAME W9SSJ test-slot-1') == 2
    assert tunes == [14_104_250, 14_105_000, 14_104_250]


def test_old_kestrel_called_station_disconnect_refusal_is_immediate():
    host = Host(replies={'DISCONNECT': ['OK', 'WRONG DISCONNECT: called-station close is not implemented']})
    host.client.connected = True
    with pytest.raises(v.Unsupported, match='called-station'):
        host.client.disconnect()
    assert host.now < 1


def test_cq_completion_without_pending_is_not_success():
    host = Host(replies={'CQFRAME W9SSJ 500': ['OK', 'CANCELPENDING']})
    with pytest.raises(v.Unsupported):
        host.client.finish(host.client.cq_steps('CQFRAME W9SSJ 500'))


# -- the attended session ---------------------------------------------------------

CQ_DONE = ['OK', 'PENDING', 'PTT ON', 'PTT OFF', 'CANCELPENDING']


class Desk:
    """A session on the fake host: its screen, its events and its keying line."""

    def __init__(self, bw=500, mailbox=None, kiss=False, loc=None, mycall=None, session_options=None,
                 **replies):
        self.host = Host(replies={'VERSION': ['VERSION 4.9.0'],
                                  'DISCONNECT': ['OK', 'DISCONNECTED'], **replies}, kiss=kiss)
        self.host.data.respond = lambda data: self.host.lines('BUFFER 0')
        self.host.client.initialize(mycall or self.host.client.mycall, bw)
        self.tunes, self.said, self.events, self.armed, self.ids = [], [], [], [], []
        self.line = False
        self.flow = v.Flow(self.host.client, self.tunes.append, profile={'LOC': loc} if loc else None)
        def retune(target, generation):
            self.flow.tuner(target)
            yield from ()
        self.flow.received_retune_steps = retune
        self.flow.dial = 14_105_000
        from hfmodem.core.config import HeldMail
        self.mailbox = ChatRows(mailbox or tempfile.mkdtemp(), held=HeldMail(calls=['anyone'], max_age_days=3650))
        self.session = v.Session(self.host.client, self.flow, say=self.said.append, mailbox=self.mailbox,
                                 emit=lambda kind, **record: self.events.append(dict(kind=kind, **record)),
                                 arm=self.armed.append, line_state=lambda: self.line,
                                 bandwidth=bw, wait_seconds=.5, identify=self.identify,
                                 **(session_options or {}))
        def event(item):
            self.host.events.append(item)
            self.session.handle(item)
        self.host.client.event = event
        self.session.monitor()

    def identify(self, bandwidth, after_peer):
        self.ids.append(dict(bw=bandwidth, after_peer=after_peer, dial=self.flow.dial,
                             ptt=self.host.client.ptt, sent=len(self.sent)))
        return v.Identification(self.line is False, self.host.client.transmission_count)

    def hear(self, *lines):
        self.host.lines(*lines)
        self.tick()

    def receive(self, text):
        self.host.data.incoming.append(v.frame_message(text))
        self.tick()

    def tick(self):
        """A real poll reads every byte waiting; the fake hands one chunk per recv."""
        self.session.tick()
        while self.host.command.incoming or self.host.data.incoming:
            self.session.tick()

    def drive(self, until=lambda: False):
        """Tick while a flow runs, or until the condition holds."""
        while self.session.steps is not None and not until():
            self.session.tick()

    def do(self, line):
        """One operator line, then the flow it started runs to its end."""
        going = self.session.command(line)
        self.drive()
        return going

    @property
    def legacy_said(self):
        # Older transcript assertions retain their exact pre-status lines.
        # New state/data notices have dedicated actual-loop snapshot tests.
        return [line for line in self.said if not line.startswith(('Operation: ', 'Data: '))]

    @property
    def sent(self):
        return self.host.sent

    @property
    def texts(self):
        return [blob.decode() for blob in self.host.data.sent]

    def kinds(self, kind):
        return [record for record in self.events if record['kind'] == kind]


def retuned_desk(origin, target, *, home=None):
    from hfmodem.contact.chat_channels import Channel
    desk = Desk(2300, BW2300MAX500=['WRONG'], BW2300MAX2750=['WRONG'])
    home = home or target
    desk.flow._channel = Channel('home', 'vara', 40, home, home, 'vchat')
    client = desk.host.client
    client._station_config = automatic_station()
    client._warn = desk.said.append
    desk.flow.tuned(origin)
    desk.hear(f'CONNECTED K7ABC W9SSJ {client.bandwidth}')
    desk.host.replies.update(BW500=['WRONG'], BW2300=['WRONG'])
    desk.flow.received_tuned(target)
    assert client.bandwidth == (2300 if origin == 7_102_000 else 500)
    return desk


@pytest.mark.parametrize('origin,target,width', [
    (7_102_000, 7_103_000, 500),
    (7_103_000, 7_102_000, 2300),
])
@pytest.mark.parametrize('end', ['/stop', '/bye', 'peer'])
def test_retuned_width_waits_for_close(origin, target, width, end):
    desk = retuned_desk(origin, target)
    if end == '/stop':
        desk.host.replies.update(DISCONNECT=['OK'], ABORT=['DISCONNECTED', 'OK'])
    contacts = []
    def accept():
        contacts.append(desk.session.contact)
        return ['OK']
    desk.host.replies[f'BW{width}'] = accept
    before = len(desk.sent)
    if end == 'peer':
        desk.receive('73<DISC>')
        desk.hear('DISCONNECTED')
    else:
        desk.do(end)
    desk.tick()
    assert desk.session.steps is None and desk.flow.state is v.State.MONITORING
    assert desk.host.client.listening and desk.host.client.bandwidth == width
    assert contacts == [None]
    assert desk.sent[before:].count(f'BW{width}') == 1
    assert desk.sent[-2:] == [f'BW{width}', 'LISTEN CQ']


def test_retuned_width_uses_the_calling_dial_limit_on_return():
    desk = retuned_desk(7_102_000, 7_103_000, home=7_102_000)
    before = len(desk.sent)
    desk.hear('DISCONNECTED')
    assert desk.flow.dial == 7_102_000 and desk.host.client.answer_max == 2750
    assert [s for s in desk.sent[before:] if s.startswith('BW')] == ['BW2300MAX2750', 'BW2300']
    assert desk.flow.state is v.State.MONITORING and desk.host.client.listening


@pytest.mark.parametrize('retry', ['monitor', 'call'])
def test_retuned_width_refused_once_while_idle(retry):
    desk = retuned_desk(7_102_000, 7_103_000)
    client = desk.host.client
    before = len(desk.sent)
    desk.hear('DISCONNECTED')
    desk.tick()
    assert desk.flow.state is v.State.MONITORING and client.listening
    assert client.bandwidth == 2300 and client.answer_max == 500
    assert desk.sent[before:].count('BW500') == 1
    assert len([s for s in desk.said if 'rejected BW500' in s and '2300 Hz' in s]) == 1
    desk.host.replies['BW500'] = ['OK']
    if retry == 'monitor':
        desk.hear('CONNECTED K7ABC W9SSJ 2300')
        desk.hear('DISCONNECTED')
        assert client.listening and desk.sent[-1] == 'LISTEN CQ'
    else:
        desk.session.command('/call K7ABC cf')
        desk.drive(until=lambda: 'CONNECT W9SSJ K7ABC' in desk.sent)
        assert desk.sent[-1] == 'CONNECT W9SSJ K7ABC'
    assert client.bandwidth == 500
    assert desk.sent[before:].count('BW500') == 2


@pytest.mark.parametrize('command', ['/beacon now', '/beacon force', '/beacon 10'])
def test_beacon_width_refusal_restores_listening(command):
    desk = retuned_desk(7_102_000, 7_103_000)
    desk.hear('DISCONNECTED')
    repeating = command == '/beacon 10'
    if not repeating:
        replies = iter(['WRONG', 'OK'])
        desk.host.replies['BW500'] = lambda: [next(replies)]
    before = len(desk.said)
    desk.do(command)
    desk.host.now += v.BEACON_CLEAR_S + 1
    for _ in range(20):
        desk.tick()
    assert desk.host.client.listening and desk.armed[-1]
    assert desk.session.intent is None and desk.flow.state is v.State.MONITORING
    assert not desk.session.beacon_pending and not desk.kinds('beacon')
    assert sum('rejected BW500' in s for s in desk.said[before:]) == 1
    if repeating:
        due = desk.session._beacon_due
        assert 590 < due - desk.host.now <= 600
        desk.host.now = due
        for _ in range(20):
            desk.tick()
        assert sum('rejected BW500' in s for s in desk.said[before:]) == 2
        assert desk.host.client.listening and desk.session._beacon_due > due
    else:
        assert desk.host.client.bandwidth == 500


@pytest.mark.parametrize('arrival', ['PENDING', 'CONNECTED N2AAA W9SSJ 500'])
@pytest.mark.parametrize('command', [None, '/beacon force', '/call K7ABC cf', '/cq'])
def test_width_retry_yields_to_caller_during_listen_off(arrival, command):
    desk = retuned_desk(7_102_000, 7_103_000)
    if command:
        desk.hear('DISCONNECTED')
    desk.host.replies['BW500'] = ['OK']
    desk.host.replies['LISTEN OFF'] = [arrival, 'OK']
    before = len(desk.sent)
    if command:
        desk.session.command(command)
        desk.tick()
    else:
        desk.hear('DISCONNECTED')
    client = desk.host.client
    assert client.listening and client.bandwidth == 2300
    assert not any(s.startswith(('BW', 'CONNECT ', 'CQFRAME')) for s in desk.sent[before:])
    assert not any('Bandwidth changes need' in s for s in desk.said)
    desk.host.replies['LISTEN OFF'] = ['OK']
    if arrival == 'PENDING':
        assert client.pending
        desk.hear('CANCELPENDING')
    else:
        assert desk.session.contact['peer'] == 'N2AAA' and desk.session.contact['how'] == 'incoming'
        assert desk.flow.state is v.State.CONNECTED
        desk.hear('DISCONNECTED')
    desk.tick()
    assert desk.session.contact is None and desk.flow.state is v.State.MONITORING
    assert client.listening and client.bandwidth == 500
    assert desk.sent[before:].count('BW500') == 1


def test_pending_broadcast_confirmation_explains_blocked_commands():
    from hfmodem.tests.contact.test_broadcast_client import desk, start, wire
    d = desk()
    start(d)
    d.do('/stop')
    d.do('/all off')
    assert d.session.broadcast._retune_command == '/all off'
    before = d.sent[:], d.texts[:], d.tunes[:], d.armed[:], wire(d)
    # Include commands handled by _local as well as ordinary dispatch. None may
    # replace the pending decision, write bytes, retune, or give an idle refusal.
    for command in ('/beacon now', '/stop', '/bye', '/auto on', '/follow 2', '/band 40',
                    '/all slot 12', '/all hello', '/cq 1', '/call K1ABC cf', '/qsy 2',
                    '/bbs list', '/vmail collect K1ABC', 'hello', ''):
        said = len(d.said)
        assert d.session.command(command)
        assert d.said[said:] == [
            'Frames may still go out after the move: /all yes moves, /all no stays here']
        assert d.session.broadcast._retune_command == '/all off'
        assert d.session.broadcast.possibly_outstanding == 1
        assert d.session.steps is None and not d.session.broadcast.active
        assert d.session.broadcast.selected == d.flow.dial == 14105750
        assert (d.sent, d.texts, d.tunes, d.armed, wire(d)) == before
    d.do('/all no')
    assert d.session.broadcast._retune_command is None
    assert d.session.broadcast.possibly_outstanding == 1 and d.flow.dial == 14105750
    d.do('/stop')
    assert d.said[-1] == 'nothing to stop'


def test_pending_broadcast_confirmation_allows_reads_resolution_and_exit():
    from hfmodem.tests.contact.test_broadcast_client import desk, start
    for resolution in ('/all yes', '/all no', '/all clear', '/quit'):
        d = desk()
        start(d)
        d.do('/stop')
        d.do('/all off')
        before = d.sent[:], d.texts[:], d.tunes[:], d.armed[:]
        for command in ('/status', '/all status', '/help', '/help all', '/all help',
                        '/heard', '/slots', '/vmail pending', '/email status'):
            said = len(d.said)
            assert d.session.command(command)
            assert len(d.said) > said
            assert not any('confirmation pending' in line for line in d.said[said:])
            assert d.session.broadcast._retune_command == '/all off'
            assert d.session.broadcast.possibly_outstanding == 1
            assert (d.sent, d.texts, d.tunes, d.armed) == before
        assert d.do(resolution) is (resolution != '/quit')
        if resolution == '/all yes':
            assert d.session.broadcast._retune_command is None
            assert d.session.broadcast.possibly_outstanding == 0
            assert d.flow.state is v.State.MONITORING and d.flow.dial == 14105000
            assert d.session.broadcast.selected is None
        else:
            assert (d.sent, d.texts, d.tunes, d.armed) == before
            assert d.flow.dial == d.session.broadcast.selected == 14105750
            assert d.session.broadcast.possibly_outstanding == int(resolution != '/all clear')
            assert d.session.broadcast._retune_command == ('/all off' if resolution == '/quit' else None)


def test_answer_a_heard_cq_from_monitoring_to_monitoring(monkeypatch):
    monkeypatch.setattr(v.time, "time", lambda: 1700000000)
    desk = Desk(**{'CONNECT W9SSJ N0TEST': ['OK', 'CONNECTED W9SSJ N0TEST 500']})
    assert desk.sent[-1] == 'LISTEN CQ' and desk.armed == [True]
    desk.hear('SN -4.1', 'CQFRAME K4ABC-3 500')
    desk.hear('SN 6.0', 'CQFRAME N0TEST-12 500')
    assert desk.do('/answer 2')
    desk.receive('de N0TEST <R+03> <S:VE>\r\nGood evening')
    assert desk.do('hello from Chicago')
    desk.hear('BUFFER 40', 'BUFFER 0')
    assert desk.do('/bye')
    desk.tick()
    assert [line for line in desk.said if not line.startswith(('Operation: ', 'Data: '))] == [
        'monitoring 14105.000 kHz at 500 Hz, auto-answer on',
        '  1  K4ABC    slot 3   14102.750 kHz   500 Hz  SN  -4.1  2023-11-14 22:13:20Z',
        '  2  N0TEST   slot 12  14106.500 kHz   500 Hz  SN  +6.0  2023-11-14 22:13:20Z',
        'answering N0TEST on slot 12 (14106.500 kHz) at 500 Hz',
        'connecting N0TEST on 14106.500 kHz at 500 Hz',
        'connected N0TEST; Enter sends, /bye ends',
        'N0TEST: CHAT station',
        'N0TEST: de N0TEST <R+03> <S:VE>\n        Good evening',
        'N0TEST advertises: VMail, email',
        'N0TEST disconnected; keying line reads LOW',
        'monitoring 14105.000 kHz at 500 Hz, auto-answer on',
    ]
    assert desk.tunes == [14_106_500, 14_105_000]
    assert desk.texts == ['15 de W9SSJ <R+06>', '19 hello from Chicago\n', '8 73<DISC>']
    assert desk.sent[desk.sent.index('CONNECT W9SSJ N0TEST') - 1] == 'LISTEN OFF'
    assert desk.sent[-3:] == ['DISCONNECT', 'LISTEN OFF', 'LISTEN CQ']
    assert [line for line in desk.sent if line.startswith('BW')] == ['BW500MAX2750']
    assert desk.armed == [True, True, True]
    opened, contact = desk.kinds('contact')
    assert opened['ended_utc'] is None and opened['started_utc'] == contact['started_utc']
    assert contact['peer'] == 'N0TEST' and contact['how'] == 'answer' and contact['n'] == 1
    assert contact['dial_hz'] == 14_106_500 and contact['line'] == 'keying line reads LOW'
    assert contact['ended_utc'] is not None
    assert [record['kind'] for record in desk.events] == [
        'state', 'heard', 'heard', 'state', 'link', 'contact', 'state', 'tx_record', 'tx', 'rx', 'tag', 'tag',
        'tx_record', 'tx', 'tx_record', 'tx',
        'link', 'contact', 'state', 'state']
    assert desk.kinds('heard')[1] == dict(kind='heard', n=2, call='N0TEST', slot=12, beacon=False, band_m=20,
                                          dial_hz=14_106_500, bandwidth_hz=500, sn=6.0,
                                          rf_source="cq", rx_frequency_hz=14_106_500,
                                          received_unix=1700000000, report='CQFRAME N0TEST-12 500')
    assert [record['state'] for record in desk.kinds('state')] == [
        'monitoring', 'connecting', 'connected', 'returned-to-calling-frequency', 'monitoring']


@pytest.mark.parametrize('bw', v.BANDWIDTHS)
def test_answer_follows_the_cqs_bandwidth_and_returns_to_the_sessions(bw, monkeypatch):
    monkeypatch.setattr(v.time, "time", lambda: 1700000000)
    desk = Desk(**{'CONNECT W9SSJ K7QB': ['OK', f'CONNECTED W9SSJ K7QB {bw}']})
    desk.hear('SN 11.0', f'CQFRAME K7QB-2 {bw}')
    assert desk.legacy_said[-1] == f'  1  K7QB     slot 2   14103.500 kHz  {bw:>4} Hz  SN +11.0  2023-11-14 22:13:20Z'
    desk.do('/answer 1')
    assert f'answering K7QB on slot 2 (14103.500 kHz) at {bw} Hz' in desk.said
    widths = [line for line in desk.sent if line.startswith('BW')]
    assert widths == ['BW500MAX2750'] + ([f'BW{bw}MAX2750'] if bw != 500 else [])
    if bw != 500:
        assert desk.sent.index(f'BW{bw}MAX2750') < desk.sent.index('CONNECT W9SSJ K7QB')
    assert desk.host.client.bandwidth == bw
    desk.do('/bye')
    desk.tick()
    assert desk.host.client.bandwidth == 500
    assert [line for line in desk.sent if line.startswith('BW')] == widths + (['BW500MAX2750'] if bw != 500 else [])
    assert desk.sent[-1] == 'LISTEN CQ' and desk.tunes == [14_103_500, 14_105_000]


@pytest.mark.parametrize('bw', v.BANDWIDTHS)
def test_cq_at_the_sessions_bandwidth_then_chat_then_monitoring(bw):
    linked = []
    desk = Desk(bw, **{f'CQFRAME W9SSJ-1 {bw}': CQ_DONE,
                       'LISTEN CQ': lambda: ['OK', f'CONNECTED KK6SVV W9SSJ {bw}'] if linked else ['OK']})
    linked.append(True)
    desk.host.lines('SN 9.4')
    desk.do('/cq 1')
    assert desk.sent.count(f'CQFRAME W9SSJ-1 {bw}') == 2
    assert desk.tunes == [14_104_250, 14_105_000, 14_104_250]
    assert [line for line in desk.said[1:] if not line.startswith(('Operation: ', 'Data: '))] == [
        f'sniffing slot 1 (14104.250 kHz) for {v.SNIFF_S} s',
        f'calling CQ 1/2 on 14105.000 kHz, slot 1 at {bw} Hz',
        f'calling CQ 2/2 on 14105.000 kHz, slot 1 at {bw} Hz',
        f'waiting on slot 1 (14104.250 kHz) at {bw} Hz for 0.5 s',
        '\aconnected KK6SVV; Enter sends, /bye ends']
    assert desk.texts == ['15 de W9SSJ <R+09>']
    opened, = desk.kinds('contact')
    assert opened['ended_utc'] is None and desk.session.contact['how'] == 'cq'
    linked.clear()
    desk.hear('DISCONNECTED')
    assert desk.legacy_said[-2:] == ['KK6SVV disconnected; keying line reads LOW',
                              f'monitoring 14105.000 kHz at {bw} Hz, auto-answer on']
    assert desk.tunes[-1] == 14_105_000 and desk.kinds('contact')[-1]['how'] == 'cq'


def test_unanswered_cq_returns_to_monitoring_and_says_so():
    desk = Desk(**{'CQFRAME W9SSJ-14 500': CQ_DONE})
    desk.do('/cq 14')
    assert desk.legacy_said[-2:] == ['no answer on slot 14', 'monitoring 14105.000 kHz at 500 Hz, auto-answer on']
    assert desk.tunes == [14_108_000, 14_105_000, 14_108_000, 14_105_000]
    assert desk.sent[-1] == 'LISTEN CQ' and desk.session.contact is None


def test_busy_slot_sends_no_cq_and_picks_the_next_free_slot_by_default():
    desk = Desk()
    desk.hear('SN 1.0', 'CQFRAME K7QB-1 500')
    desk.flow.occupied = lambda: True
    desk.do('/cq')
    assert 'slot 2: no CQ heard on it in the last 15 min' in desk.said
    assert desk.legacy_said[-2:] == ['slot 2 is busy; no CQ sent', 'monitoring 14105.000 kHz at 500 Hz, auto-answer on']
    assert not any(line.startswith('CQFRAME') for line in desk.sent)


@pytest.mark.parametrize('mine,peer', [('W9SSJ', 'W9SSJ-1'), ('W9SSJ-1', 'W9SSJ'),
                                       ('X-W9SSJ', 'W9SSJ')])
@pytest.mark.parametrize('incoming', [False, True])
def test_connected_peer_keeps_its_full_call(mine, peer, incoming):
    desk = Desk()
    desk.host.client.mycall = mine
    caller, called = (peer, mine) if incoming else (mine, peer)
    desk.hear(f'CONNECTED {caller} {called} 500')
    assert desk.session.peer == peer


@pytest.mark.parametrize('bw,heard', [(500, 2300), (2300, 2750), (2750, 500)])
def test_call_keeps_the_session_bandwidth_even_after_a_cq(bw, heard):
    desk = Desk(bw, **{'CONNECT W9SSJ WE3MAY': ['OK', f'CONNECTED W9SSJ WE3MAY {bw}'],
                       'CONNECT W9SSJ K7QB': ['OK', f'CONNECTED W9SSJ K7QB {bw}']})
    desk.hear('SN 2.0', f'CQFRAME WE3MAY-12 {heard}')
    desk.do('/call we3may 12')
    assert desk.sent[-2:] == ['LISTEN OFF', 'CONNECT W9SSJ WE3MAY']
    assert desk.session.contact['bandwidth_hz'] == bw
    assert desk.tunes == [14_106_500] and desk.texts == ['15 de W9SSJ <R+02>']
    desk.hear('DISCONNECTED')
    desk.do('/call K7QB cf')
    assert desk.sent[-2:] == ['LISTEN OFF', 'CONNECT W9SSJ K7QB']
    assert [line for line in desk.sent if line.startswith('BW')] == [f'BW{bw}MAX2750']
    assert desk.tunes == [14_106_500, 14_105_000]
    assert desk.texts == ['15 de W9SSJ <R+02>']
    assert desk.legacy_said[-1] == 'connected K7QB; Enter sends, /bye ends'


def test_an_incoming_connect_is_a_contact_on_the_calling_frequency():
    desk = Desk()
    desk.hear('SN 7.7', 'CONNECTED N0BBS W9SSJ 500')
    assert desk.legacy_said[-1] == '\aconnected N0BBS; Enter sends, /bye ends'
    assert desk.texts == ['3 <Q>'] and desk.tunes == []
    desk.line = True
    desk.hear('DISCONNECTED')
    assert desk.legacy_said[-1] == 'N0BBS disconnected; keying line reads HIGH; check the transmitter'
    assert desk.flow.state is v.State.CONNECTED, 'physical HIGH must defer return to monitoring'
    _, contact = desk.kinds('contact')
    assert contact['how'] == 'incoming' and contact['dial_hz'] == 14_105_000
    assert contact['line'] == 'keying line reads HIGH; check the transmitter'
    desk.line = False
    desk.tick()
    assert desk.flow.state is v.State.MONITORING


@pytest.mark.parametrize('state, offered', [('waiting', False), ('closing', True)])
def test_a_contact_that_could_not_recover_names_the_report_command(state, offered):
    desk = Desk()
    desk.hear('CONNECTED N0TEST W9SSJ 500')
    desk.session.diagnostic('link_recovery', state=state, text='no valid retry accepted')
    desk.hear('DISCONNECTED')
    assert any('/report' in line for line in desk.said) is offered


def test_auto_off_stops_answering_but_keeps_the_heard_list():
    desk = Desk()
    desk.do('/auto off')
    assert desk.sent[-1] == 'LISTEN OFF' and desk.armed == [True, False]
    assert desk.legacy_said[-1] == 'monitoring 14105.000 kHz at 500 Hz, auto-answer off (/auto on to answer)'
    desk.hear('SN 3.0', 'CQFRAME K7QB-2 500')
    assert len(desk.session.heard) == 1
    desk.do('/auto on')
    assert desk.sent[-1] == 'LISTEN CQ' and desk.armed == [True, False, True]


def test_beacons_and_suffixless_cqs_are_listed_and_answered_on_the_calling_frequency(monkeypatch):
    monkeypatch.setattr(v.time, "time", lambda: 1700000000)
    desk = Desk(**{'CONNECT W9SSJ AE5JO': ['OK', 'CONNECTED W9SSJ AE5JO 2750']})
    desk.hear('SN 2.0', 'CQFRAME AE5JO-9 2750')
    desk.hear('SN 0.5', 'CQFRAME N8IK 2300')
    assert desk.legacy_said[-2:] == ['  1  AE5JO    beacon   14105.000 kHz  2750 Hz  SN  +2.0  2023-11-14 22:13:20Z',
                              '  2  N8IK     no slot  14105.000 kHz  2300 Hz  SN  +0.5  2023-11-14 22:13:20Z']
    desk.session.command('/answer 1')
    desk.host.data.incoming.append(v.frame_message('<AWQ>'))
    desk.drive(until=lambda: '25 <QSYF>000014104250</QSYF>' in desk.texts)
    assert 'answering AE5JO on the calling frequency at 2750 Hz' in desk.said
    assert desk.tunes == [] and desk.texts == ['25 <QSYF>000014104250</QSYF>']
    assert desk.sent[-3:] == ['BW2750MAX2750', 'LISTEN OFF', 'CONNECT W9SSJ AE5JO']


def test_heard_list_keeps_numbers_and_ages_and_rejects_a_stale_answer(monkeypatch):
    monkeypatch.setattr(v.time, 'time', lambda: 1792972799)
    desk = Desk(**{'CONNECT W9SSJ K7QB': ['OK', 'CONNECTED W9SSJ K7QB 500']})
    desk.hear('SN 1.0', 'CQFRAME K7QB-2 500')
    assert desk.legacy_said[-1].endswith('2026-10-25 23:59:59Z')
    desk.host.now += 95
    monkeypatch.setattr(v.time, 'time', lambda: 1792972894)
    desk.hear('CQFRAME WX2DX-4 500')
    assert desk.legacy_said[-1].endswith('2026-10-26 00:01:34Z')
    assert desk.kinds('heard')[-1]['received_unix'] == 1792972894
    desk.do('/heard')
    assert desk.legacy_said[-2:] == ['  1  K7QB     slot 2   14103.500 kHz   500 Hz  SN  +1.0  1 min',
                              '  2  WX2DX    slot 4   14102.000 kHz   500 Hz  SN  +1.0  now']
    desk.host.now += v.HEARD_STALE_S
    desk.do('/answer 1')
    assert 'heard observation is stale' in desk.legacy_said[-1]
    assert not desk.texts
    assert not any(line.startswith('CONNECT ') for line in desk.sent)


def test_errors_are_said_and_a_failed_call_returns_to_monitoring():
    desk = Desk(**{'CONNECT W9SSJ K7QB': ['OK', 'DISCONNECTED']})
    desk.do('/answer 1')
    desk.do('/bogus')
    desk.do('/heard')
    assert desk.legacy_said[1:] == ['error: nothing heard yet',
                             'No command /bogus. /help lists them.',
                             'nothing heard yet']
    desk.do('/call K7QB')
    desk.tick()
    assert desk.legacy_said[-2:] == ['error: Connection attempt ended without a link',
                              'monitoring 14105.000 kHz at 500 Hz, auto-answer on']
    assert desk.kinds('error') == [dict(kind='error', text='nothing heard yet'),
                                   dict(kind='error', text='Connection attempt ended without a link')]
    assert [record['state'] for record in desk.kinds('state')][-3:] == ['connecting', 'failed', 'monitoring']
    assert desk.sent[-1] == 'LISTEN CQ' and desk.host.client.answer_max == 2750


def test_a_call_our_own_capture_ended_says_so_and_the_next_does_not():
    fault = 'VARA link ended by a capture fault (VARA station capture ended: no callbacks)'
    desk = Desk(**{'CONNECT W9SSJ K7QB': ['OK', fault, 'DISCONNECTED']})
    desk.do('/call K7QB')
    desk.tick()
    said = [record['text'] for record in desk.kinds('error')]
    assert said == ['Connection attempt ended by a local capture fault: '
                    'VARA station capture ended: no callbacks']
    desk.host.replies['CONNECT W9SSJ K7QB'] = ['OK', 'DISCONNECTED']
    desk.do('/call K7QB')
    desk.tick()
    assert desk.kinds('error')[-1]['text'] == 'Connection attempt ended without a link'


def test_a_tune_failure_parks_the_session_until_auto_on():
    desk = Desk(**{'CONNECT W9SSJ K7QB': ['OK', 'CONNECTED W9SSJ K7QB 500']})
    desk.hear('SN 1.0', 'CQFRAME K7QB-2 500')
    desk.do('/answer 1')
    def refuse(hz):
        raise v.HostError('QSY did not take')
    desk.flow.tuner = refuse
    desk.hear('DISCONNECTED')
    assert desk.legacy_said[-1] == 'error: QSY did not take; not monitoring. /auto on tries again'
    desk.tick()
    assert desk.legacy_said[-1] == 'error: QSY did not take; not monitoring. /auto on tries again'
    desk.flow.tuner = desk.tunes.append
    desk.do('/auto on')
    assert desk.legacy_said[-1] == 'monitoring 14105.000 kHz at 500 Hz, auto-answer on'


def test_a_link_up_refuses_a_second_call_and_quit_closes_without_more_text():
    desk = Desk(**{'CONNECT W9SSJ K7QB': ['OK', 'CONNECTED W9SSJ K7QB 500']})
    desk.do('/call K7QB 2')
    desk.do('/cq 1')
    assert desk.legacy_said[-1] == 'error: linked with K7QB; /bye first'
    assert desk.do('/tag NAME Saul') and desk.texts[-1] == '11 <NAME:Saul>'
    assert not desk.do('/quit')
    desk.session.quit()
    assert desk.texts[-1] == '11 <NAME:Saul>'
    assert not desk.host.client.connected


def test_free_slot_skips_slots_heard_recently():
    desk = Desk()
    for n, slot in enumerate((1, 2, 3, 4, 5, 11), 1):
        desk.hear(f'CQFRAME K{n}AB-{slot} 500')
    assert desk.session.free_slot() == 12
    desk.host.now += v.HEARD_STALE_S + 1
    assert desk.session.free_slot() == 1


@pytest.mark.parametrize('seconds,said', [(0, 'now'), (42, '42 s'), (150, '2 min'), (4000, '1 h 6 min')])
def test_ages_read_plainly(seconds, said):
    assert v.age(seconds) == said


# -- the terminal stays live through a flow ------------------------------------------

FRAME = 'CQFRAME W9SSJ-1 500'


def keyed_frame():
    """A CQ frame whose end the test delivers itself, with `desk.hear('PTT OFF', 'CANCELPENDING')`."""
    return ['OK', 'PENDING', 'PTT ON']


def test_enter_during_the_sniff_cancels_before_any_cq():
    desk = Desk(**{FRAME: CQ_DONE})
    desk.session.command('/cq 1')
    assert desk.flow.state == v.State.SNIFFING and desk.session.steps is not None
    assert desk.session.command('')
    desk.drive()
    assert desk.legacy_said[1:] == [f'sniffing slot 1 (14104.250 kHz) for {v.SNIFF_S} s', 'stopping',
                             'CQ on slot 1 stopped', 'monitoring 14105.000 kHz at 500 Hz, auto-answer on']
    assert FRAME not in desk.sent and desk.tunes == [14_104_250, 14_105_000]
    assert desk.sent[-1] == 'LISTEN CQ' and desk.session.steps is None


def test_stop_during_cq_2_of_2_lets_the_frame_end_then_returns():
    desk = Desk(**{FRAME: keyed_frame})
    desk.session.command('/cq 1')
    desk.drive(until=lambda: desk.sent.count(FRAME) == 1)
    desk.hear('PTT OFF', 'CANCELPENDING')
    desk.drive(until=lambda: desk.sent.count(FRAME) == 2)
    assert desk.host.client.ptt and desk.legacy_said[-1] == 'calling CQ 2/2 on 14105.000 kHz, slot 1 at 500 Hz'
    desk.session.command('/stop')
    assert desk.legacy_said[-1] == 'stopping after this frame'
    for _ in range(20):
        desk.session.tick()
    assert desk.host.client.ptt and desk.session.steps is not None, 'a keyed frame is never cut'
    assert desk.legacy_said[-1] == 'stopping after this frame' and desk.tunes == [14_104_250, 14_105_000]
    desk.hear('PTT OFF', 'CANCELPENDING')
    desk.drive()
    assert desk.legacy_said[-2:] == ['CQ on slot 1 stopped', 'monitoring 14105.000 kHz at 500 Hz, auto-answer on']
    assert desk.tunes == [14_104_250, 14_105_000, 14_105_000], 'never moved to the slot'
    assert desk.sent.count('LISTEN CQ') == 2 and desk.sent[-1] == 'LISTEN CQ'


def test_a_cq_heard_during_the_slot_wait_is_listed_and_stop_returns(monkeypatch):
    monkeypatch.setattr(v.time, "time", lambda: 1700000000)
    desk = Desk(**{FRAME: CQ_DONE})
    desk.session.command('/cq 1')
    desk.drive(until=lambda: desk.flow.state == v.State.WAITING)
    assert desk.legacy_said[-1] == 'waiting on slot 1 (14104.250 kHz) at 500 Hz for 0.5 s'
    desk.hear('SN 2.0', 'CQFRAME K7QB-2 500')
    assert desk.legacy_said[-1] == '  1  K7QB     slot 2   14103.500 kHz   500 Hz  SN  +2.0  2023-11-14 22:13:20Z'
    assert desk.flow.state == v.State.WAITING and desk.session.steps is not None
    desk.session.command('/stop')
    desk.drive()
    assert desk.legacy_said[-3:] == ['stopping', 'CQ on slot 1 stopped', 'monitoring 14105.000 kHz at 500 Hz, auto-answer on']
    assert desk.tunes[-1] == 14_105_000 and desk.host.now < 1 + v.SNIFF_S + 2 * v.CQ_PERIOD_S


def test_an_incoming_connect_during_the_slot_wait_is_taken():
    desk = Desk(**{FRAME: CQ_DONE})
    desk.session.command('/cq 1')
    desk.drive(until=lambda: desk.flow.state == v.State.WAITING)
    desk.hear('SN 4.0', 'CONNECTED WX2DX W9SSJ 500')
    desk.drive()
    assert desk.legacy_said[-1] == '\aconnected WX2DX; Enter sends, /bye ends'
    assert desk.texts == ['15 de W9SSJ <R+04>'] and desk.session.contact['how'] == 'cq'
    assert desk.do('hello') and desk.texts[-1] == '6 hello\n'


def test_quit_during_a_cq_aborts_without_another_frame_or_retune():
    desk = Desk(**{FRAME: keyed_frame})
    desk.session.command('/cq 1')
    desk.drive(until=lambda: desk.sent.count(FRAME) == 1)
    tunes = desk.tunes[:]
    assert not desk.session.command('/quit')
    desk.host.lines('PTT OFF', 'CANCELPENDING')
    desk.session.quit()
    assert desk.session.steps is None and desk.tunes[-1] == 14_105_000
    assert desk.sent.count(FRAME) == 1 and desk.tunes == tunes
    assert desk.sent[-5:] == ['LISTEN OFF', 'CLEANTXBUFFER', 'DISCONNECT', 'VERSION', 'ABORT']


def test_stop_during_a_connect_attempt_aborts_and_returns():
    desk = Desk(**{'CONNECT W9SSJ K7QB': ['OK', 'PTT ON']})
    desk.hear('SN 1.0', 'CQFRAME K7QB-2 500')
    desk.session.command('/answer 1')
    desk.drive(until=lambda: desk.flow.state == v.State.CONNECTING)
    desk.hear('SN 3.0', 'CQFRAME WX2DX-4 500')
    assert desk.legacy_said[-1].startswith('  2  WX2DX')
    desk.session.command('/stop')
    assert desk.legacy_said[-1] == 'stopping after this frame'
    desk.drive(until=lambda: 'ABORT' in desk.sent)
    assert desk.session.steps is not None and desk.host.client.ptt
    desk.hear('PTT OFF')
    desk.drive()
    assert desk.legacy_said[-2:] == ['call to K7QB stopped', 'monitoring 14105.000 kHz at 500 Hz, auto-answer on']
    assert desk.tunes == [14_103_500, 14_105_000] and desk.session.contact is None
    assert desk.sent[-1] == 'LISTEN CQ' and desk.host.client.answer_max == 2750


def test_a_second_flow_waits_for_stop():
    desk = Desk(**{FRAME: CQ_DONE})
    desk.session.command('/cq 1')
    desk.session.command('/call K7QB')
    assert desk.legacy_said[-1] == 'error: cq is in progress; /stop first'
    assert desk.flow.state == v.State.SNIFFING
    desk.drive()
    assert desk.legacy_said[-1] == 'monitoring 14105.000 kHz at 500 Hz, auto-answer on'


def test_a_cq_cancelled_in_the_sniff_returns_without_calling():
    host, tunes, flow = flow_host()
    steps = flow.cq_steps(1, sniff_seconds=.3, wait_seconds=.5)
    next(steps)
    flow.cancel()
    assert host.client.finish(steps) is False and flow.state == v.State.RETURNED
    assert tunes == [14_104_250, 14_105_000] and not any(s.startswith('CQFRAME') for s in host.sent)


# -- a live contact survives what goes wrong around it -------------------------------

def answered(**kwargs):
    desk = Desk(**{'CONNECT W9SSJ N0TEST': ['OK', 'CONNECTED W9SSJ N0TEST 500']}, **kwargs)
    desk.hear('SN 6.0', 'CQFRAME N0TEST-12 500')
    desk.do('/answer 1')
    return desk


@pytest.mark.parametrize('request_,said', [
    ('<Q:-99999>', 'error: QSY must select one of the ten 750 Hz slots'),
    ('<Q:5>', 'error: QSY must select one of the ten 750 Hz slots')])
def test_a_peer_qsy_that_cannot_run_is_reported_and_the_contact_stays(request_, said):
    desk = answered()
    desk.receive(request_)
    assert desk.legacy_said[-1] == said and desk.kinds('error')[-1]['text'] == said[len('error: '):]
    assert desk.session.contact is not None and desk.host.client.connected
    assert desk.do('still here') and desk.texts[-1] == '11 still here\n'
    desk.hear('DISCONNECTED')
    assert desk.kinds('contact')[-1]['ended_utc'] is not None
    assert desk.legacy_said[-1] == 'monitoring 14105.000 kHz at 500 Hz, auto-answer on'


def test_a_peer_qsy_that_times_out_is_reported_and_the_contact_stays():
    desk = Desk()
    desk.hear('SN 7.7', 'CONNECTED N0BBS W9SSJ 500')
    desk.receive('<Q:75>')
    desk.drive()
    assert desk.legacy_said[-1] == 'error: peer application response timed out'
    assert desk.session.contact is not None and desk.tunes == [14_105_750]


def test_a_peer_q0_is_a_stay_answered_with_qsyr_on_the_calling_frequency():
    desk = Desk()
    desk.hear('SN 7.7', 'CONNECTED N0BBS W9SSJ 500')
    desk.receive('<Q:0>')
    assert 'N0BBS asked to stay on 14105.000 kHz; no QSY' in desk.legacy_said
    assert desk.texts[-1].endswith('<QSYR>')
    desk.receive('<TL>')
    desk.receive('de N0BBS <R+03>')
    desk.drive()
    assert desk.texts[-1].startswith('15 de W9SSJ <R')
    assert desk.flow.state is v.State.CONNECTED and desk.session.contact is not None
    assert desk.tunes == [] and desk.flow.dial == 14_105_000
    assert not [line for line in desk.legacy_said if line.startswith('error:')]


def test_a_contact_is_recorded_when_it_opens_and_when_quit_ends_it():
    desk = answered()
    opened, = desk.kinds('contact')
    assert opened['peer'] == 'N0TEST' and opened['ended_utc'] is None
    assert desk.session.command('/quit') is False
    desk.session.quit()
    assert 'DISCONNECT' in desk.sent and desk.session.contact is None
    _, closed = desk.kinds('contact')
    assert closed['n'] == opened['n'] and closed['ended_utc'] is not None
    assert desk.kinds('link')[-1] == dict(kind='link', event='disconnected', peer='N0TEST')


def test_a_link_lost_with_the_key_down_ends_now_and_returns_when_the_key_lifts():
    desk = answered()
    desk.hear('PTT ON', 'DISCONNECTED')
    assert desk.session.contact is None and desk.kinds('contact')[-1]['ended_utc'] is not None
    assert desk.tunes == [14_106_500], 'no QSY with the key down'
    desk.hear('PTT OFF')
    assert desk.flow.state == v.State.MONITORING and desk.sent[-1] == 'LISTEN CQ'
    assert desk.tunes == [14_106_500, 14_105_000]
    assert not any('not monitoring' in line for line in desk.said)


def test_stop_during_connected_opening_closes_without_sending_greeting():
    desk = Desk(**{'CONNECT W9SSJ N0TEST': ['OK', 'CONNECTED W9SSJ N0TEST 500']})
    desk.hear('CQFRAME N0TEST-12 500')
    desk.session.command('/answer 1')
    desk.drive(until=lambda: desk.host.client.connected)
    assert desk.session.steps is not None
    desk.session.command('/stop')
    assert any('dropping the link and any unsent text' in line for line in desk.said)
    desk.hear('SN 4.0')
    desk.drive()
    assert desk.texts == []
    assert not desk.host.client.connected


# -- /cq repeat ----------------------------------------------------------------------

GAP = 'no answer on slot 1; monitoring 14105.000 kHz for 0.5 s, then CQ'


def test_cq_repeat_calls_again_after_each_gap_and_lists_what_it_hears_there():
    desk = Desk(**{FRAME: CQ_DONE})
    assert desk.session.command('/cq 1 repeat')
    desk.drive(until=lambda: desk.said[-1].startswith(f'{GAP} 2 ('))
    gap_starts = desk.host.now
    desk.hear('SN 2.0', 'CQFRAME K7QB-2 500')
    assert desk.legacy_said[-1].startswith('  1  K7QB     slot 2')
    desk.drive(until=lambda: desk.sent.count(FRAME) == 6)
    assert desk.host.now - gap_starts >= desk.session.wait_seconds
    assert [line for line in desk.said if 'repeating' in line] == [
        f'CQ {n} on slot 1 (repeating; /stop ends)' for n in (1, 2, 3)]
    assert [sum(line.startswith(f'{GAP} {n} (') for line in desk.said) for n in (2, 3)] == [1, 1]
    assert desk.tunes[:4] == [14_104_250, 14_105_000, 14_104_250, 14_105_000]
    assert desk.sent.count('LISTEN CQ') >= 3 and desk.session.steps is not None


def test_cq_repeat_listens_on_the_calling_frequency_as_long_as_on_the_slot():
    desk = Desk(**{FRAME: CQ_DONE})
    desk.session.wait_seconds = v.SLOT_WAIT_S
    desk.session.command('/cq 1 repeat')
    desk.drive(until=lambda: 'then CQ 2' in desk.said[-1])
    gap_starts = desk.host.now
    assert desk.legacy_said[-1] == ('no answer on slot 1; monitoring 14105.000 kHz for 120 s, then CQ 2 '
                             '(listening on the calling frequency 47% of each cycle)')
    desk.drive(until=lambda: desk.sent.count(FRAME) == 3)
    assert desk.host.now - gap_starts >= v.SLOT_WAIT_S


def test_cq_repeat_stops_during_the_gap_without_another_cq():
    desk = Desk(**{FRAME: CQ_DONE})
    desk.session.command('/cq 1 repeat')
    desk.drive(until=lambda: desk.said[-1].startswith(f'{GAP} 2 ('))
    desk.session.command('')
    desk.drive()
    assert desk.legacy_said[-3:] == ['stopping', 'repeating CQ stopped before CQ 2',
                              'monitoring 14105.000 kHz at 500 Hz, auto-answer on']
    assert desk.sent.count(FRAME) == 2 and desk.tunes[-1] == 14_105_000


def test_cq_repeat_stopped_mid_frame_lets_the_frame_end_and_calls_no_more():
    desk = Desk(**{FRAME: keyed_frame})
    desk.session.command('/cq 1 repeat')
    desk.drive(until=lambda: desk.sent.count(FRAME) == 1)
    desk.session.command('/stop')
    assert desk.legacy_said[-1] == 'stopping after this frame'
    for _ in range(20):
        desk.session.tick()
    assert desk.host.client.ptt and desk.session.steps is not None, 'a keyed frame is never cut'
    desk.hear('PTT OFF', 'CANCELPENDING')
    desk.drive()
    assert desk.legacy_said[-2:] == ['repeating CQ stopped after CQ 1', 'monitoring 14105.000 kHz at 500 Hz, auto-answer on']
    assert desk.sent.count(FRAME) == 1 and desk.tunes == [14_104_250, 14_105_000, 14_105_000]


def test_a_connect_during_the_gap_ends_cq_repeat_as_a_contact():
    desk = Desk(**{FRAME: CQ_DONE})
    desk.session.command('/cq 1 repeat')
    desk.drive(until=lambda: desk.said[-1].startswith(f'{GAP} 2 ('))
    desk.hear('SN 4.0', 'CONNECTED WX2DX W9SSJ 500')
    desk.drive()
    assert desk.legacy_said[-1] == '\aconnected WX2DX; Enter sends, /bye ends'
    assert desk.session.steps is None and desk.session.contact['how'] == 'cq'
    assert desk.texts == ['3 <Q>'] and desk.sent.count(FRAME) == 2


def test_a_connect_on_the_slot_ends_cq_repeat():
    desk = Desk(**{FRAME: CQ_DONE})
    desk.session.command('/cq 1 repeat')
    desk.drive(until=lambda: desk.sent.count(FRAME) == 4 and desk.flow.state == v.State.WAITING)
    desk.hear('SN 4.0', 'CONNECTED WX2DX W9SSJ 500')
    desk.drive()
    assert desk.texts == ['15 de W9SSJ <R+04>'] and desk.session.contact['how'] == 'cq'
    assert desk.sent.count(FRAME) == 4 and desk.flow.state == v.State.CONNECTED


def test_cq_repeat_moves_off_a_busy_slot_to_the_next_quiet_one():
    slot2 = 'CQFRAME W9SSJ-2 500'
    desk = Desk(**{FRAME: CQ_DONE, slot2: CQ_DONE})
    desk.flow.occupied = lambda: desk.flow.dial == 14_104_250
    desk.session.command('/cq 1 repeat')
    desk.drive(until=lambda: desk.sent.count(slot2) == 2)
    assert desk.legacy_said[1:5] == ['CQ 1 on slot 1 (repeating; /stop ends)',
                              f'sniffing slot 1 (14104.250 kHz) for {v.SNIFF_S} s',
                              'slot 1 is busy; moving to slot 2',
                              'CQ 1 on slot 2 (repeating; /stop ends)']
    assert FRAME not in desk.sent and desk.session.slot == 2


def test_answer_during_cq_repeat_ends_the_loop_and_answers():
    desk = Desk(**{FRAME: CQ_DONE, 'CONNECT W9SSJ K7QB': ['OK', 'CONNECTED W9SSJ K7QB 500']})
    desk.session.command('/cq 1 repeat')
    desk.drive(until=lambda: desk.said[-1].startswith(f'{GAP} 2 ('))
    desk.hear('SN 2.0', 'CQFRAME K7QB-2 500')
    desk.session.command('/answer 1')
    assert 'repeating CQ stopped before CQ 2' in desk.said and not desk.session.repeat
    desk.drive(until=lambda: desk.flow.state == v.State.CONNECTED)
    assert desk.session.contact['how'] == 'answer' and desk.sent.count(FRAME) == 2


def test_free_slot_searches_onward_from_a_busy_slot():
    desk = Desk()
    assert desk.session.free_slot(after=1) == 2
    assert desk.session.free_slot(after=15) == 1
    desk.hear('SN 1.0', 'CQFRAME K7QB-2 500')
    assert desk.session.free_slot(after=1) == 3


def test_a_hyphenated_call_initializes_and_calls_cq_with_its_slot_suffix():
    from hfmodem.contact.vchat import DEFAULT_CODEC, base_call, callsign
    assert callsign('x-w9ssj') == 'X-W9SSJ'
    assert DEFAULT_CODEC.cq_command('X-W9SSJ', 1) == 'CQFRAME X-W9SSJ-1 500'
    assert DEFAULT_CODEC.decode('X-W9SSJ-3') == ('X-W9SSJ', 3)
    assert base_call('X-W9SSJ-12') == 'X-W9SSJ'


# -- incoming attempts -----------------------------------------------------------------

def test_an_answered_caller_whose_link_never_came_up_is_shown_and_logged():
    # 20261023T042123057106Z, 11:13Z on 40 m: two brackets, no caller or TX bitrate
    # recorded. Their timing alone cannot distinguish failed calls from failed TX.
    rows = [json.loads(line) for line in require_input(
        SESSIONS / '20261023T042123057106Z' / 'host.jsonl').read_text(encoding='utf-8').splitlines()]
    window = [r for r in rows if '2026-10-23T11:13:10' <= r['utc'] < '2026-10-23T11:14:28']
    desk = Desk()
    start = utc(window[0])
    for r in window:
        desk.host.now = utc(r) - start
        desk.hear(r['raw'])
    assert sum('the host keyed briefly without a link (failed call or failed transmission)'
               in line for line in desk.said) == 2
    assert len(desk.kinds('pending_unknown')) == 2 and not desk.kinds('attempt')


def test_an_attempt_names_the_caller_the_host_read():
    desk = Desk()
    desk.session.caller = lambda: 'KA8CPF'
    desk.hear('PENDING', 'PTT ON', 'PTT OFF', 'CANCELPENDING')
    assert desk.legacy_said[-1] == '\aKA8CPF called you, but the call was only partly read'
    assert desk.kinds('attempt')[-1]['caller'] == 'KA8CPF'


def test_an_attempt_keeps_a_caller_read_before_cancelpending():
    desk = Desk()
    read = [None]
    desk.session.caller = lambda: read[0]
    desk.hear('PENDING', 'PTT ON')
    started = desk.host.client._pending_bracket['at']
    read[0] = 'KA8CPF'
    desk.tick()
    read[0] = None
    desk.host.now = started + 30
    desk.hear('PTT OFF', 'CANCELPENDING')
    assert desk.legacy_said[-1] == '\aKA8CPF called you, but the call was only partly read'
    attempt, = desk.kinds('attempt')
    assert (attempt['caller'], attempt['called'], attempt['bandwidth_hz'], attempt['seconds']) == (
        'KA8CPF', 'W9SSJ', 500, 30.1)
    assert not desk.kinds('pending_unknown')


def test_our_own_cq_and_a_completed_link_are_not_attempts():
    desk = Desk(**{FRAME: CQ_DONE})
    desk.do('/cq 1')
    desk.hear('PENDING', 'PTT ON', 'PTT OFF', 'SN 4.0', 'CONNECTED WX2DX W9SSJ 500')
    assert not desk.kinds('attempt')
    assert not any('called you' in line for line in desk.said)
    assert not desk.kinds('pending_unknown')


@pytest.mark.parametrize('kind', ['cq', 'beacon'])
def test_a_bracket_the_console_keyed_is_host_tx_without_a_bitrate_report(kind):
    host = Host(kiss=kind == 'beacon', replies={'CQFRAME W9SSJ-1 500': CQ_DONE})
    c = host.client
    c._text(v.frame_message('earlier'))
    generation = c.link_generation
    steps = (c.cq_steps('CQFRAME W9SSJ-1 500') if kind == 'cq' else
             c.beacon_steps('20AEN54FLW9SSJ'))
    c.finish(steps)
    assert c.link_generation == generation
    assert list(c.messages) == [(1, 'earlier')]
    assert not any(e.kind in ('pending_unknown', 'pending_attempt') for e in host.events)


BEACON = 'CQFRAME W9SSJ-9 500'


def wait(desk, seconds):
    end = desk.host.now + seconds
    while desk.host.now < end:
        desk.tick()
    desk.drive()


def test_a_beacon_goes_out_once_clear_and_again_each_interval_after_the_last():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon')
    assert desk.legacy_said[-1] == (f'beacon every 15 min on 14105.000 kHz, each once it has been clear '
                             f'{v.BEACON_CLEAR_S} s while monitoring')
    wait(desk, v.BEACON_CLEAR_S - .5)
    assert BEACON not in desk.sent
    wait(desk, 1)
    assert desk.sent[-3:] == ['LISTEN OFF', BEACON, 'LISTEN CQ']
    assert desk.legacy_said[-1] == 'beacon sent; next in 15 min' and desk.armed[-2:] == [True, True]
    first = desk.host.now
    wait(desk, 15 * 60 - 1)
    assert desk.sent.count(BEACON) == 1
    wait(desk, 2)
    assert desk.sent.count(BEACON) == 2 and desk.host.now - first >= 15 * 60
    assert len(desk.kinds('beacon')) == 2
    desk.do('/beacon 30')
    assert desk.sent.count(BEACON) == 2
    wait(desk, 30 * 60 + 1)
    assert desk.legacy_said[-1] == 'beacon sent; next in 30 min'
    desk.do('/beacon min 5')
    desk.do('/beacon 5')
    assert desk.session.beacon == 5


def test_a_beacon_waits_for_a_clear_calling_frequency_and_resends_a_busy_drop():
    replies = iter([['OK', 'BUSY OFF'], CQ_DONE])
    desk = Desk(**{BEACON: lambda: next(replies)})
    desk.hear('BUSY ON')
    desk.do('/beacon')
    wait(desk, 60)
    assert BEACON not in desk.sent
    desk.hear('BUSY OFF')
    wait(desk, 3)
    desk.hear('BUSY ON', 'BUSY OFF')
    wait(desk, v.BEACON_CLEAR_S - 1)
    assert BEACON not in desk.sent
    wait(desk, v.BEACON_CLEAR_S + 2)
    assert desk.sent.count(BEACON) == 2 and desk.legacy_said[-1] == 'beacon sent; next in 15 min'
    assert desk.legacy_said.count('beacon held: channel busy') == 1
    assert 'CANCELFRAME' not in desk.sent


def test_no_beacon_while_linked_or_calling_and_it_resumes_after():
    desk = Desk(**{BEACON: CQ_DONE, 'CQFRAME W9SSJ-1 500': CQ_DONE})
    desk.do('/beacon')
    desk.hear('CONNECTED N0BBS W9SSJ 500')
    wait(desk, 60)
    assert BEACON not in desk.sent
    desk.hear('DISCONNECTED')
    desk.session.wait_seconds = 30
    desk.do('/cq 1')
    assert BEACON not in desk.sent
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert desk.sent[-2:] == [BEACON, 'LISTEN CQ']


def test_beacon_off_sends_no_more():
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon')
    wait(desk, v.BEACON_CLEAR_S + 1)
    desk.do('/beacon off')
    assert desk.legacy_said[-1] == 'beacon off'
    wait(desk, 60 * 60)
    assert desk.sent.count(BEACON) == 1
    desk.do('/auto off')
    assert desk.legacy_said[-1] == 'monitoring 14105.000 kHz at 500 Hz, auto-answer off (/auto on to answer)'


def test_a_connect_after_a_beacon_is_taken_on_the_calling_frequency():
    # AE5JO-9's beacon drew KG5WM's connect on the CF 55 s later (P1 R07).
    desk = Desk(**{BEACON: CQ_DONE})
    desk.do('/beacon')
    desk.do('/auto on')
    assert desk.legacy_said[-1] == 'monitoring 14105.000 kHz at 500 Hz, auto-answer on, beacon every 15 min'
    wait(desk, v.BEACON_CLEAR_S + 55)
    assert desk.sent.count(BEACON) == 1 and desk.sent[-1] == 'LISTEN CQ'
    desk.hear('CONNECTED KG5WM W9SSJ 500')
    assert desk.legacy_said[-1] == '\aconnected KG5WM; Enter sends, /bye ends'
    assert desk.texts == ['3 <Q>'] and desk.tunes == []
    assert desk.session.contact['how'] == 'incoming'


# -- away and VMail ------------------------------------------------------------------

def test_away_greets_a_caller_keeps_receiving_until_absolute_deadline(tmp_path):
    desk = Desk(mailbox=tmp_path)
    assert desk.do('/away Gone to the shed')
    assert desk.legacy_said[-1] == ('away: a caller gets <AWAY> and "Gone to the shed", may leave VMails, and is '
                             'closed at 5 min from connection; /away turns auto-answer on; /back returns')
    desk.hear('SN -5.0', 'CONNECTED KB6CIO W9SSJ 500')
    assert desk.texts == ['5 <AWQ>'] and desk.tunes == []
    desk.receive('de KB6CIO <R-05>')
    assert desk.texts[1:] == ['24 <AWAY>\r\nGone to the shed'] and desk.tunes == []
    assert desk.legacy_said[-1] == 'away greeting sent to KB6CIO'
    vmail_arrives(desk)
    desk.drive()
    body = VMAIL_021[VMAIL_021.index('<MSG:') + 5:-1]
    assert desk.texts[2:] == ['5 <SMR>']
    assert desk.host.client.connected
    desk.host.now = desk.session._linked_at + v.AWAY_LINK_S
    desk.tick()
    desk.drive()
    assert desk.texts[2:] == ['5 <SMR>', '8 73<DISC>']
    assert desk.sent[-2:] == ['DISCONNECT', 'LISTEN CQ'] and desk.tunes == []
    assert desk.legacy_said[-3:] == [
        'away link at 5 min; closing',
        'KB6CIO disconnected; keying line reads LOW',
        'monitoring 14105.000 kHz at 500 Hz, auto-answer on']
    assert not any(line.startswith('error') for line in desk.said)
    assert desk.kinds('vmail') == [dict(kind='vmail', direction='in', peer='KB6CIO',
                                        id=desk.mailbox.entries()[0]['id'], subject='RE: Exploring New Paths - 2')]
    assert desk.do('/back') and desk.legacy_said[-1] == 'back; 1 new VMail'
    assert desk.do('/vmail')
    assert desk.legacy_said[-1].startswith('  1  2') and desk.legacy_said[-1].endswith('Z  from KB6CIO    RE: Exploring New Paths - 2')
    assert desk.do('/vmail 1')
    assert desk.legacy_said[-3].startswith('VMail 1 from KB6CIO to W9SSJ, 2')
    assert desk.legacy_said[-3].endswith(', 14105.000 kHz')
    assert desk.legacy_said[-2] == 'subject: RE: Exploring New Paths - 2'
    shown = desk.legacy_said[-1].split('\n')
    assert len(shown) == len(body.replace('\r\n', '\n').split('\n'))
    assert shown[0] == '  KL7QR» Hello Ale,' and shown[-1] == '  '
    record = ChatRows(tmp_path).read(1)
    assert not (tmp_path / 'index.jsonl').exists()
    assert record == {'id': record['id'], 'utc': record['utc'], 'direction': 'in', 'from': 'KB6CIO', 'to': 'W9SSJ',
                      'via': 'KB6CIO', 'subject': 'RE: Exploring New Paths - 2', 'body': body,
                      'dial_hz': 14_105_000, 'snr': -5.0}
    assert record['id'].endswith('-KB6CIO') and record['utc'].endswith('+00:00')


def test_a_vmail_during_a_chat_is_stored_and_acknowledged_and_the_link_stays(tmp_path):
    desk = answered(mailbox=tmp_path)
    vmail_arrives(desk)
    assert desk.texts[-1] == '5 <SMR>' and desk.host.client.connected and desk.session.steps is None
    assert desk.legacy_said[-1].startswith('VMail 1 from N0TEST: RE: Exploring New Paths - 2')
    assert not any('<SM>' in line for line in desk.said), 'the VMail is shown as mail, not as chat'
    assert desk.do('got it') and desk.texts[-1] == '7 got it\n'
    assert desk.session.new_vmails == 0 and len(desk.mailbox.entries()) == 1


def test_vmail_send_composes_to_a_line_of_dot_and_the_peers_smr_confirms(tmp_path):
    desk = answered(mailbox=tmp_path)
    assert desk.do('/vmail send RE: Exploring New Paths - 2')
    assert desk.legacy_said[-1] == ('VMail to N0TEST, subject "RE: Exploring New Paths - 2": type the body; a line of only '
                             '. sends it, /status and /help preserve it; other /commands drop it')
    for line in ('Hello Alex,', '', 'See you on 20 m.', '.'):
        assert desk.do(line)
    assert desk.texts[-1] == v.frame_message(
        '<SM><SBJ:RE: Exploring New Paths - 2><MSG:Hello Alex,\r\n\r\nSee you on 20 m.>').decode()
    assert desk.legacy_said[-1] == 'VMail queued for N0TEST'
    desk.receive('<SMR>')
    assert desk.legacy_said[-2:] == ['N0TEST: <SMR>', 'N0TEST acknowledged the VMail']
    desk.receive('<SMR>')
    assert desk.legacy_said[-1] == 'N0TEST: <SMR>'
    entry, = desk.mailbox.entries()
    assert (entry['direction'], entry['from'], entry['to']) == ('out', 'W9SSJ', 'N0TEST')
    assert desk.do('/vmail') and desk.legacy_said[-1].endswith('Z  to N0TEST      RE: Exploring New Paths - 2')
    assert desk.kinds('vmail')[0]['direction'] == 'out'


def test_a_command_while_composing_drops_the_vmail_and_a_vmail_needs_a_link(tmp_path):
    desk = answered(mailbox=tmp_path)
    assert desk.do('/vmail send Hi') and desk.do('a line') and desk.do('/bogus')
    assert desk.legacy_said[-2] == 'VMail dropped' and desk.legacy_said[-1].startswith('No command ')
    assert desk.session.compose is None
    assert desk.do('.') and desk.texts[-1] == '2 .\n'
    assert desk.do('/vmail send a>b') and desk.legacy_said[-1].startswith('error: A VMail needs a one-line subject')
    assert desk.do('/vmail 1') and desk.legacy_said[-1] == 'error: no VMails yet'
    assert desk.do('/bye')
    assert desk.do('/vmail send Hi')
    assert desk.legacy_said[-1] == 'error: usage: /vmail park CALL SUBJECT (or send CALL SUBJECT while unlinked)'


def test_a_long_vmail_is_refused_before_custody_or_transmission(tmp_path):
    desk = answered(mailbox=tmp_path)
    desk.do('/vmail send Long')
    desk.do('x' * v.VMAIL_MAX)
    desk.do('.')
    assert '500-character admission limit' in desk.legacy_said[-1]
    assert not any('<SM>' in text for text in desk.texts)
    assert not desk.session.parking.store.records


def test_an_away_link_without_a_vmail_closes_at_five_minutes(tmp_path):
    desk = Desk(mailbox=tmp_path)
    desk.do('/away')
    desk.flow.dial = v.slot_frequency(20, 3)
    desk.hear('SN 1.0', 'CONNECTED N0BBS W9SSJ 500')
    assert desk.texts == [f'{len(v.DEFAULT_AWAY) + 8} <AWAY>\r\n{v.DEFAULT_AWAY}']
    desk.receive('hello?')
    assert desk.legacy_said[-1] == 'N0BBS: hello?'
    desk.host.now += v.AWAY_LINK_S - 1
    desk.tick()
    assert desk.host.client.connected and len(desk.texts) == 1
    desk.host.now += 1
    desk.tick()
    desk.drive()
    assert 'away link at 5 min; closing' in desk.said and desk.texts[-1] == '8 73<DISC>'
    assert 'DISCONNECT' in desk.sent and desk.sent[-1] == 'LISTEN CQ'
    assert desk.do('/back') and desk.legacy_said[-1] == 'back; 0 new VMails'


def test_away_turns_auto_answer_on_and_an_outgoing_call_ends_it(tmp_path):
    desk = Desk(mailbox=tmp_path, **{'CONNECT W9SSJ K7QB': ['OK', 'CONNECTED W9SSJ K7QB 500']})
    desk.do('/auto off')
    desk.do('/away')
    assert desk.sent[-1] == 'LISTEN CQ' and desk.session.auto and desk.armed[-1] is True
    assert desk.kinds('away')[-1] == dict(kind='away', on=True, text=v.DEFAULT_AWAY)
    desk.hear('SN 1.0', 'CQFRAME K7QB-2 500')
    desk.do('/answer 1')
    assert desk.session.away is None and 'back; 0 new VMails' in desk.said
    assert desk.texts == ['15 de W9SSJ <R+01>'], 'an answered CQ opens as usual, with no <AWAY>'
    assert desk.do('/away a<b>') and desk.legacy_said[-1].startswith('error: an away message is one line')


@pytest.mark.parametrize('back_first', [False, True])
def test_returning_from_away_does_not_prompt_the_callee_to_invite(back_first):
    desk = Desk(**{'CONNECT W9SSJ KG9B': ['OK', 'CONNECTED W9SSJ KG9B 500']})
    desk.do('/away')
    if back_first:
        desk.do('/back')
    desk.do('/call KG9B cf')
    assert desk.session.away is None
    assert desk.texts == [], 'the caller must not prompt a reciprocal QSY invitation'
    assert not desk.tunes


def test_a_beacon_keeps_away_on(tmp_path):
    desk = Desk(mailbox=tmp_path, **{BEACON: CQ_DONE})
    desk.do('/away')
    desk.do('/beacon')
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert desk.sent.count(BEACON) == 1 and desk.session.away == v.DEFAULT_AWAY


def test_a_caller_who_hangs_up_after_the_acknowledgement_leaves_no_error(tmp_path):
    desk = Desk(mailbox=tmp_path)
    desk.do('/away')
    desk.hear('SN -5.0', 'CONNECTED KB6CIO W9SSJ 500')
    desk.host.data.respond = lambda data: desk.host.lines('DISCONNECTED' if b'<SMR>' in data else 'BUFFER 0')
    vmail_arrives(desk)
    desk.drive()
    assert desk.texts[1:] == ['5 <SMR>'] and 'DISCONNECT' not in desk.sent
    assert not any(line.startswith('error') for line in desk.said)
    assert desk.legacy_said[-1] == 'monitoring 14105.000 kHz at 500 Hz, auto-answer on'
    assert desk.session.new_vmails == 1


# -- the advanced beacon over the KISS port -------------------------------------------

KISS_BEACON = v.kiss.encode(b'20AEN63BCW9SSJ      ', v.BEACON_KISS)


def kiss_arrives(desk, text):
    desk.host.kiss.incoming.append(v.kiss.encode(text.encode(), v.BEACON_KISS))
    desk.tick()


def test_an_advanced_beacon_is_heard_with_its_locator_and_answered_on_the_calling_frequency(monkeypatch):
    monkeypatch.setattr(v.time, "time", lambda: 1700000000)
    desk = Desk(kiss=True, **{'CONNECT W9SSJ KG9B': ['OK', 'CONNECTED W9SSJ KG9B 500']})
    desk.hear('SN 12.3')
    kiss_arrives(desk, '20OEN54FLKG9B       ')
    assert desk.legacy_said[-1] == '  1  KG9B     beacon   14105.000 kHz   500 Hz  SN +12.3  2023-11-14 22:13:20Z  EN54FL VMail email AI BBS'
    assert desk.kinds('heard')[-1] == dict(kind='heard', n=1, call='KG9B', slot=None, beacon=True, band_m=20, dial_hz=14_105_000,
                                           bandwidth_hz=500, sn=12.3, grid='EN54FL', status='20O',
                                           rf_source='beacon', rx_frequency_hz=14_106_500,
                                           received_unix=1700000000, report='20OEN54FLKG9B       ')
    kiss_arrives(desk, 'P,=`0F')
    assert len(desk.session.heard) == 1
    desk.session.command('/answer 1')
    desk.host.data.incoming.append(v.frame_message('<AWQ>'))
    desk.drive(until=lambda: '25 <QSYF>000014104250</QSYF>' in desk.texts)
    assert 'answering KG9B on the calling frequency at 500 Hz' in desk.said
    assert desk.texts == ['25 <QSYF>000014104250</QSYF>']
    assert desk.sent[-2:] == ['LISTEN OFF', 'CONNECT W9SSJ KG9B'] and desk.tunes == []


def test_an_advanced_beacon_with_a_lowercase_subsquare_is_heard(monkeypatch):
    monkeypatch.setattr(v.time, "time", lambda: 1700000000)
    desk = Desk(kiss=True)
    desk.hear('SN 4.0')
    kiss_arrives(desk, '20OFN35flVA2OPS      ')
    heard = desk.kinds('heard')[-1]
    assert (heard['call'], heard['grid'], heard['beacon']) == ('VA2OPS', 'FN35FL', True)


def test_a_beacon_goes_out_as_the_kiss_frame_when_the_host_and_profile_allow():
    desk = Desk(kiss=True, loc='EN63bc')
    desk.do('/beacon')
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert desk.host.kiss.sent == [KISS_BEACON] and BEACON not in desk.sent
    assert desk.sent[-2:] == ['LISTEN OFF', 'LISTEN CQ']
    assert desk.legacy_said[-1] == 'beacon sent; next in 15 min'
    assert desk.kinds('beacon')[-1]['text'] == '20AEN63BCW9SSJ'
    desk.do('/away')
    wait(desk, 15 * 60 + 1)
    assert desk.host.kiss.sent[-1] == v.kiss.encode(b'20AEN63BCW9SSJ      ', v.BEACON_KISS)


@pytest.mark.parametrize('kiss,loc', [(False, 'EN63bc'), (True, None), (True, 'nowhere')])
def test_without_a_kiss_port_or_a_locator_the_beacon_is_the_standard_cqframe(kiss, loc):
    desk = Desk(kiss=kiss, loc=loc, **{BEACON: CQ_DONE})
    desk.do('/beacon')
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert desk.sent.count(BEACON) == 1 and desk.kinds('beacon')[-1]['text'] == 'W9SSJ-9'
    if kiss:
        assert desk.host.kiss.sent == []


def test_a_kiss_beacon_dropped_as_busy_is_sent_again_once_clear():
    desk = Desk(kiss=True, loc='EN63BC')
    keyed = iter([lambda: desk.host.lines('BUSY OFF'), lambda: desk.host.lines(*CQ_DONE[1:])])
    desk.host.kiss.respond = lambda data: next(keyed)()
    desk.hear('BUSY ON')
    desk.do('/beacon')
    wait(desk, 60)
    assert desk.host.kiss.sent == []
    desk.hear('BUSY OFF')
    wait(desk, 3)
    desk.hear('BUSY ON', 'BUSY OFF')
    wait(desk, v.BEACON_CLEAR_S - 1)
    assert desk.host.kiss.sent == []
    wait(desk, v.BEACON_CLEAR_S + 2)
    assert len(desk.host.kiss.sent) == 2 and desk.legacy_said[-1] == 'beacon sent; next in 15 min'
    assert 'CANCELFRAME' not in desk.sent


def test_the_client_opens_the_kiss_port_only_when_given_one():
    opened = []

    def connect(address, timeout):
        opened.append(address[1])
        return Socket()
    v.Client.open(command_port=1, data_port=2, kiss_port=3, connect=connect).close()
    assert opened == [1, 2, 3]
    client = v.Client.open(command_port=1, data_port=2, connect=connect)
    assert client.kiss_socket is None and opened[-2:] == [1, 2]
    client.close()
    with pytest.raises(v.Unsupported, match='no KISS port'):
        client.finish(client.beacon_steps('20OEN63BCW9SSJ'))


def test_a_beacon_status_letter_reads_as_the_services_it_announces():
    assert [v.services(s) for s in ('20A', '20C', '20G', '20K', '20O')] == [
        'VMail', 'VMail email', 'VMail email AI', 'VMail email BBS', 'VMail email AI BBS']


def test_the_beacon_letter_follows_the_services_we_announce():
    assert [v.status_letter(s) for s in (None, 'V', 'VE', 'VEB', 'VEAB', 'B')] == ['A', 'A', 'C', 'K', 'O', 'H']


@pytest.mark.parametrize('announced,heard', [('V', '20AEN61EQWK9I'), ('VEB', '20KDM33UQKL7QR'), ('VEAB', '20OEN54FLKG9B')])
def test_our_vara_beacon_letter_is_stocks_for_the_same_services(announced, heard):
    assert v.status_letter(announced) == heard[2]


# -- the closing CW ID -----------------------------------------------------------------

def test_a_contact_we_close_identifies_once_on_its_slot_before_returning():
    desk = answered()
    desk.hear('PTT ON', 'PTT OFF')
    assert desk.ids == []
    desk.do('/bye')
    desk.tick()
    assert desk.ids == [dict(bw=500, after_peer=False, dial=14_106_500, ptt=False,
                             sent=desk.sent.index('DISCONNECT') + 1)]
    assert desk.tunes == [14_106_500, 14_105_000] and desk.legacy_said[-1].startswith('monitoring')
    desk.tick()
    assert len(desk.ids) == 1


@pytest.mark.parametrize('bw', v.BANDWIDTHS)
def test_a_contact_the_peer_closes_identifies_after_the_peers_ident_at_its_width(bw):
    desk = Desk(**{'CONNECT W9SSJ K7QB': ['OK', f'CONNECTED W9SSJ K7QB {bw}']})
    desk.hear('SN 11.0', f'CQFRAME K7QB-2 {bw}')
    desk.do('/answer 1')
    desk.hear('PTT ON', 'PTT OFF', 'DISCONNECTED')
    assert [(i['bw'], i['after_peer'], i['dial']) for i in desk.ids] == [(bw, True, 14_103_500)]
    assert 'DISCONNECT' not in desk.sent and desk.host.client.bandwidth == 500


@pytest.mark.parametrize('pending', [False, True])
def test_an_expected_callback_carries_the_held_id(pending):
    desk = Desk()
    desk.hear('CONNECTED K7QB W9SSJ 500', 'PTT ON', 'PTT OFF')
    desk.session.awaited = lambda: 'K7QB'
    desk.hear('DISCONNECTED')
    assert desk.session.contact is None and desk.session.owed and not desk.ids
    if pending:
        desk.hear('PENDING', 'PTT ON', 'PTT OFF')
    desk.hear('CONNECTED K7QB-2 W9SSJ 500')
    assert desk.session.contact['peer'] == 'K7QB-2' and desk.session.contact['how'] == 'incoming'
    assert 'ABORT' not in desk.sent and desk.session.owed and not desk.ids
    desk.session.awaited = lambda: None
    desk.receive('back again')
    assert any('back again' in line for line in desk.said)
    desk.hear('DISCONNECTED')
    assert len(desk.ids) == 1 and not desk.session.owed


@pytest.mark.parametrize('blocked, expected', [
    ('auto off', False), ('quiet', False), ('quiet', True),
    ('transmit refusal', False), ('transmit refusal', True)])
def test_a_held_id_respects_answer_settings(monkeypatch, blocked, expected):
    desk = Desk()
    session = desk.session
    desk.hear('CONNECTED K7QB W9SSJ 500', 'PTT ON', 'PTT OFF')
    session.id_free = lambda: False
    session.awaited = lambda: 'K7QB' if expected else None
    desk.hear('DISCONNECTED')
    assert session._closing and session.owed
    if blocked == 'quiet':
        monkeypatch.setattr(v.quiet, 'on', lambda: True)
    elif blocked == 'auto off':
        session.auto = False
    else:
        session.transmit_refusal = 'parked'
    for line in ('PENDING', 'CONNECTED K7QB W9SSJ 500'):
        before = len(desk.sent)
        session.client._line(line)
        assert desk.sent[before:] == ['LISTEN OFF', 'ABORT']
        assert session.contact is None and session.owed and not desk.ids


def test_a_modem_change_can_proceed_while_only_the_closing_id_waits():
    desk = Desk()
    desk.hear('CONNECTED K7QB W9SSJ 500', 'PTT ON', 'PTT OFF')
    session = desk.session
    session.id_free = lambda: False
    desk.hear('DISCONNECTED')
    assert session._closing and session.owed and not desk.ids
    assert not session.client.connected and session.steps is None
    assert session.can_change_modem


def test_a_modem_change_waits_while_the_link_is_closing():
    session = answered().session
    assert session.client.connected and session.can_change_modem
    session._closing = True
    assert not session.can_change_modem


def test_a_held_id_does_not_admit_a_different_caller_while_closing():
    desk = Desk()
    desk.hear('CONNECTED K7QB W9SSJ 500', 'PTT ON', 'PTT OFF')
    desk.session.awaited = lambda: 'K7QB'
    desk.hear('DISCONNECTED')
    desk.hear('PENDING', 'CONNECTED N0TEST W9SSJ 500')
    assert 'ABORT' in desk.sent and desk.session.contact is None and desk.session.owed


def test_a_link_lost_with_the_key_down_identifies_when_the_key_lifts():
    desk = answered()
    desk.hear('PTT ON', 'DISCONNECTED')
    assert desk.ids == []
    desk.hear('PTT OFF')
    assert [(i['after_peer'], i['ptt']) for i in desk.ids] == [(True, False)]


def test_unanswered_cq_and_busy_slot_do_not_identify_under_ten_minutes():
    desk = Desk(**{'CQFRAME W9SSJ-14 500': CQ_DONE})
    desk.do('/cq 14')
    assert desk.legacy_said[-2] == 'no answer on slot 14'
    assert not desk.ids
    desk.flow.occupied = lambda: True
    desk.do('/cq 1')
    assert desk.legacy_said[-2] == 'slot 1 is busy; no CQ sent' and not desk.ids


def test_cq_repeat_does_not_identify_after_short_unanswered_cycles():
    desk = Desk(**{FRAME: CQ_DONE})
    desk.session.command('/cq 1 repeat')
    desk.drive(until=lambda: desk.sent.count(FRAME) == 6)
    assert not desk.ids
    desk.session.command('/stop')
    desk.drive()
    assert not desk.ids and desk.legacy_said[-1].startswith('monitoring')


@pytest.mark.parametrize('reply', [['OK', 'PTT ON', 'PTT OFF', 'DISCONNECTED'], ['OK', 'PTT ON']])
def test_a_failed_or_stopped_call_does_not_owe_an_end_id(reply):
    desk = Desk(**{'CONNECT W9SSJ K7QB': reply})
    desk.session.command('/call K7QB 2')
    if 'DISCONNECTED' not in reply:
        desk.drive(until=lambda: desk.flow.state == v.State.CONNECTING)
        desk.session.command('/stop')
        desk.drive(until=lambda: 'ABORT' in desk.sent)
        desk.hear('PTT OFF')
    desk.drive()
    desk.tick()
    assert not desk.ids
    assert desk.legacy_said[-1].startswith('monitoring')


def test_quit_identifies_only_when_something_went_out_since_the_last_id():
    desk = Desk()
    desk.session.quit()
    assert desk.ids == []
    desk = answered()
    desk.hear('PTT ON', 'PTT OFF')
    assert not desk.do('/quit')
    desk.session.quit()
    assert len(desk.ids) == 1 and 'DISCONNECT' in desk.sent
    assert not any('send W9SSJ by hand' in line for line in desk.said)


def test_quit_reports_unsent_ident_when_the_close_fails():
    desk = answered()
    desk.host.replies['DISCONNECT'] = ['WRONG']
    desk.host.replies['ABORT'] = ['WRONG']
    desk.hear('PTT ON', 'PTT OFF')
    with pytest.raises(v.HostError, match='ABORT'):
        desk.session.quit()
    assert desk.ids == [] and 'ABORT' in desk.sent
    assert sum('send W9SSJ by hand' in line for line in desk.said) == 1


def test_operator_close_cancels_scheduled_beacons_before_identification():
    desk = answered()
    desk.session.set_beacon(15)
    desk.hear('PTT ON', 'PTT OFF')
    desk.do('/bye')
    desk.tick()
    assert len(desk.ids) == 1
    assert desk.session.beacon is None and not desk.session._beacon_now
    before = list(desk.sent)
    desk.host.now += 120
    desk.tick()
    assert desk.sent == before and desk.sent[-1] == 'LISTEN CQ'


def test_ident_unkey_failure_never_returns_to_monitoring():
    desk = answered()
    def identify(bw, after_peer):
        desk.line = True
    desk.session.keyer = identify
    desk.hear('PTT ON', 'PTT OFF')
    with pytest.raises(v.HostError, match='HIGH after identification'):
        desk.do('/bye')
    assert desk.sent[-1] == 'DISCONNECT'
    assert desk.session._closing and desk.session._close_failed is not None


def test_queued_kiss_without_a_port_names_kestrel():
    from hfmodem.kestrel.broadcast import encode_ui
    from hfmodem.kestrel.ui import UIFrame
    host = Host()
    frame = UIFrame.from_ax25(encode_ui('W9SSJ', 'ALL', b'hello'), command=1)
    with pytest.raises(v.Unsupported) as refused:
        next(host.client.queued_kiss_steps(frame))
    assert str(refused.value) == 'the VARA host has no KISS port; for Kestrel, set kiss_port under [protocols.vara] in station.toml'


@pytest.mark.parametrize('count', [1, 3, 9])
def test_queued_kiss_waits_for_one_complete_matching_bracket_without_resending(count):
    from hfmodem.ax25 import kiss
    from hfmodem.kestrel.broadcast import encode_ui
    from hfmodem.kestrel.ui import UIFrame
    host = Host(kiss=True)
    host.kiss.respond = lambda _: None
    raw = encode_ui('W9SSJ', 'ALL', b'hello everyone')
    frame = UIFrame.from_ax25(raw, command=1)
    steps = host.client.queued_kiss_steps(frame)
    next(steps)
    assert host.kiss.sent == [kiss.encode(raw, 1)]
    host.lines('BUSY ON', 'BUSY OFF', 'PENDING', 'PTT ON', 'REGISTERED',
               *(['BITRATE (2) 41 bps TX'] * count))
    host.client.poll()
    next(steps)
    host.lines('PTT OFF', 'CANCELPENDING', 'BUSY OFF')
    host.client.poll()
    if count == 1:
        with pytest.raises(StopIteration):
            next(steps)
    else:
        next(steps)
        host.now += 10000
        next(steps)
        host.lines('PENDING', 'PTT ON', 'BITRATE (2) 41 bps TX', 'PTT OFF', 'CANCELPENDING')
        host.client.poll()
        with pytest.raises(StopIteration):
            next(steps)
    assert len(host.kiss.sent) == 1


@pytest.mark.parametrize('stage', ['before-write', 'waiting', 'matching-bracket'])
def test_queued_kiss_checks_cancel_on_every_step(stage):
    from hfmodem.kestrel.broadcast import encode_ui
    from hfmodem.kestrel.ui import UIFrame
    host = Host(kiss=True)
    host.kiss.respond = lambda _: None
    stop = [stage == 'before-write']
    steps = host.client.queued_kiss_steps(
        UIFrame.from_ax25(encode_ui('W9SSJ', 'ALL', b'hello everyone'), command=1),
        cancelled=lambda: stop[0])
    if stage != 'before-write':
        next(steps)
        if stage == 'matching-bracket':
            host.lines('PENDING', 'PTT ON', 'BITRATE (2) 41 bps TX', 'PTT OFF', 'CANCELPENDING')
            host.client.poll()
        stop[0] = True
    with pytest.raises(InterruptedError):
        next(steps)
    assert len(host.kiss.sent) == int(stage != 'before-write')
    assert 'ABORT' not in host.sent


@pytest.mark.parametrize('ending', ['host', 'call', 'CANCELPENDING', 'DISCONNECTED'])
def test_pending_bracket_holds_complete_and_partial_link_messages_until_classified(ending):
    host = Host()
    c = host.client
    c._text(v.frame_message('earlier'))
    c._text(b'5 he')
    before = list(c.messages)
    generation = c.link_generation
    c._line('PENDING')
    c._text((b'' if ending == 'call' else b'llo') + v.frame_message('during'))
    c._line('PTT ON')
    c._line('REGISTERED')
    c._line('PTT OFF')
    assert c.link_generation == generation and list(c.messages) == before
    if ending == 'host':
        c._line('BITRATE (4) 88 bps TX')
        assert c.link_generation == generation
        assert [text for _, text in c.messages] == ['earlier', 'hello', 'during']
        c._line('CANCELPENDING')
        assert c.link_generation == generation
    else:
        c._line('CONNECTED W9SSJ K1ABC 500' if ending == 'call' else ending)
        assert c.link_generation == generation + 1
        assert [text for _, text in c.messages] == (['during'] if ending == 'call' else [])
        assert not c._messages.pending and not c._held_text
    assert bool([e for e in host.events if e.kind == 'pending_unknown']) == (
        ending in ('CANCELPENDING', 'DISCONNECTED'))


def test_a_bracket_started_before_the_write_is_not_matching_evidence():
    from hfmodem.kestrel.broadcast import encode_ui
    from hfmodem.kestrel.ui import UIFrame
    host = Host(kiss=True)
    host.kiss.respond = lambda _: None
    host.client._line('PENDING')
    steps = host.client.queued_kiss_steps(
        UIFrame.from_ax25(encode_ui('W9SSJ', 'ALL', b'hello everyone'), command=1))
    next(steps)
    for line in ('PTT ON', 'BITRATE (2) 41 bps TX', 'PTT OFF', 'CANCELPENDING'):
        host.client._line(line)
    next(steps)
    steps.close()


def test_client_open_remembers_the_kiss_endpoint_for_a_failed_write():
    from hfmodem.kestrel.broadcast import encode_ui
    from hfmodem.kestrel.ui import UIFrame
    sockets = [Socket() for _ in range(4)]
    calls = []
    def connect(address, timeout):
        calls.append((address, timeout))
        return sockets[len(calls) - 1]
    c = v.Client.open('localhost', 8300, 8301, 8110, connect=connect)
    def partial(_):
        raise OSError('partial write')
    sockets[2].sendall = partial
    frame = UIFrame.from_ax25(encode_ui('W9SSJ', 'ALL', b'hello everyone'), command=1)
    with pytest.raises(OSError, match='partial write'):
        next(c.queued_kiss_steps(frame))
    assert sockets[2].closed and c.kiss_socket is None
    steps = c.queued_kiss_steps(frame)
    next(steps)
    assert c.kiss_socket is sockets[3] and len(sockets[3].sent) == 1
    assert calls == [(('localhost', port), 5) for port in (8300, 8301, 8110, 8110)]
    steps.close()
    c.close()


@pytest.mark.parametrize('level,bps', [(1, 18), (2, 41), (4, 88)])
@pytest.mark.parametrize('spaces', [' ', '  '], ids=['single-space', 'double-space'])
def test_tx_bitrate_classifies_a_shared_hosts_bracket(level, bps, spaces):
    host = Host()
    c = host.client
    c._text(v.frame_message('earlier'))
    generation = c.link_generation
    c._line('PENDING')
    c._text(v.frame_message('during'))
    c._line(f'BITRATE ({level}){spaces}{bps} bps TX')
    c._line('CANCELPENDING')
    assert c.link_generation == generation
    assert [text for _, text in c.messages] == ['earlier', 'during']
    assert c._kiss_brackets[-1][2] == 1
    assert not any(e.kind in ('pending_unknown', 'pending_attempt') for e in host.events)


@pytest.mark.parametrize('bitrate', ['BITRATE (1) 18 bps RX', 'BITRATE (3) 77 bps TX',
                                    'BITRATE (1)  18 bps RX', 'BITRATE (1) noise TX',
                                    'BITRATE (1)  18 bps TX trailing'])
def test_registered_and_other_bitrate_lines_do_not_classify_a_pending_bracket(bitrate):
    host = Host()
    c = host.client
    generation = c.link_generation
    for line in ('PENDING', 'PTT ON', 'REGISTERED', bitrate, 'PTT OFF'):
        c._line(line)
    assert c.link_generation == generation and c._pending_bracket['kind'] is None
    c._line('CANCELPENDING')
    assert c.link_generation == generation + 1 and not c._kiss_brackets
    assert any(e.kind == 'pending_unknown' for e in host.events)


def test_a_call_with_a_width_of_its_own_gives_the_channels_width_back():
    desk = Desk()
    desk.session.call('K7QB', bandwidth=2300)
    desk.drive(lambda: any(line.startswith('CONNECT ') for line in desk.sent))
    assert desk.sent.index('BW2300MAX2750') < next(i for i, line in enumerate(desk.sent) if line.startswith('CONNECT '))
    assert desk.session.client.bandwidth == 2300 and desk.session.bandwidth == 500
    desk.hear('DISCONNECTED')
    desk.drive(lambda: desk.session.client.bandwidth == 500)
    assert desk.sent.index('BW500MAX2750', desk.sent.index('BW2300MAX2750'))


def test_a_session_beside_a_contact_in_another_mode_leaves_the_dial_until_it_ends():
    desk = Desk()
    desk.flow.dial, desk.tunes[:] = 14_104_250, []
    desk.session.contact_elsewhere = lambda: 'VARA'
    with pytest.raises(v.Unlent, match='VARA has the contact'):
        desk.session.monitor()
    desk.session._await_rig('VARA has the contact')
    desk.tick()
    desk.tick()
    assert desk.tunes == [] and desk.flow.dial == 14_104_250
    assert [line for line in desk.said if line.startswith('back to ')] == [
        'back to 14105.000 kHz once the rig is free: VARA has the contact']
    desk.session.contact_elsewhere = lambda: None
    desk.tick()
    assert desk.tunes == [14_105_000] and desk.flow.state is v.State.MONITORING


@pytest.mark.parametrize('callback', ['agreed', 'unexpected', 'another station', 'later', 'outgoing'])
def test_only_the_next_agreed_incoming_contact_can_send_a_draft(callback):
    d = answered()
    s = d.session
    d.do('/vmail send weather')
    d.do('rain')
    d.hear('DISCONNECTED')
    d.hear('PENDING', 'CANCELPENDING')
    if callback == 'later':
        d.hear('CONNECTED N0TEST W9SSJ 500', 'DISCONNECTED')
    peer = 'K1ABC' if callback == 'another station' else 'N0TEST'
    if callback != 'unexpected':
        s.awaited = lambda: peer
    d.hear('CONNECTED W9SSJ N0TEST 500' if callback == 'outgoing' else f'CONNECTED {peer} W9SSJ 500')
    assert s.contact is not None
    before = list(d.texts)
    d.do('.')
    if callback == 'agreed':
        assert '<MSG:rain>' in d.texts[-1]
    else:
        assert d.texts == before and 'earlier contact' in d.said[-1]


@pytest.mark.parametrize('blocked', [None, 'other', 'expired', 'quiet', 'refused', 'busy'])
@pytest.mark.parametrize('held', [False, True])
def test_auto_off_takes_only_the_awaited_callback(monkeypatch, blocked, held):
    desk = Desk()
    s = desk.session
    waiting = 'K7QB'
    s.awaited = lambda: waiting
    if held:
        desk.hear('CONNECTED K7QB W9SSJ 500', 'PTT ON', 'PTT OFF', 'DISCONNECTED')
        assert s._closing and s.owed
    s.auto = False
    if blocked == 'quiet':
        monkeypatch.setattr(v.quiet, 'on', lambda: True)
    elif blocked == 'refused':
        s.transmit_refusal = 'parked'
    elif blocked == 'busy':
        s.contact_elsewhere = lambda: 'ARDOP'
    desk.hear('PENDING')
    if blocked == 'expired':
        waiting = None
    peer = 'N0TEST' if blocked == 'other' else 'K7QB-2'
    desk.hear(f'CONNECTED {peer} W9SSJ 500')
    assert not s.auto
    if blocked:
        assert s.contact is None
    else:
        assert s.contact and s.peer == peer and 'ABORT' not in desk.sent
        waiting = None
        desk.hear('DISCONNECTED')
        assert len(desk.ids) == int(held) and not s.owed
        desk.hear('CONNECTED K7QB W9SSJ 500')
        assert s.contact is None
