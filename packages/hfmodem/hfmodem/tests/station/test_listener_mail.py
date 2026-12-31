# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from concurrent.futures import Future
from dataclasses import replace
from datetime import datetime, timezone
import random
import threading
import time

import pytest

from hfmodem.contact.pchat import PtcLink
from hfmodem.core.config import HeldMail as Rules
from hfmodem.station.listener import MODES, TYPED, VARA_HOSTS, Service
from hfmodem.station.listener_chat import Bridge
from hfmodem.station.listener_mail import MailAnswer
from hfmodem.tests.station.test_listener import listener as listener
from hfmodem.tests.station.test_listener_dispatch import connect
from hfmodem.winlink import B2FSession, MailClient, compose
from hfmodem.winlink.held import HeldMail
from hfmodem.winlink.lzhuf import compress
from hfmodem.winlink.message import Attachment

#: The modes a message can cross in.
CARRY_MAIL = tuple(mode for mode in MODES if mode not in TYPED)
COUNTED = ('vara', 'ardop', 'pactor', 'sabir')


@pytest.fixture
def mail(listener, tmp_path):
    received, prepared = [], []
    outgoing = compose('W9SSJ', 'K1ABC', 'reply', 'back to the caller', mid='REPLY0000001')

    def prepare(peer):
        prepared.append(peer)
        return [outgoing], received.append

    client = MailAnswer(listener, client_sid='LOCAL-7.3', prepare=prepare, directory=tmp_path)
    client.received, client.prepared, client.outgoing = received, prepared, outgoing
    yield client
    client.close()


@pytest.mark.parametrize('mode', MODES)
def test_pat_shaped_caller_waits_for_sid_then_exchanges_both_ways(listener, mail, mode, tmp_path):
    to_caller = []
    listener.hosts[mode] = replace(listener.hosts[mode], write=to_caller.append)
    message = compose('K1ABC', 'W9SSJ', 'hello', 'from the caller', mid='HELLO0000001')
    calling = B2FSession('K1ABC', target='W9SSJ-10', outbox=[message])
    caller = MailClient(calling, lambda data: listener.events[mode].append(('data', data)))
    caller.link_up()
    assert not listener.events[mode]
    link = connect(listener, mode, 'W9SSJ-10')
    assert to_caller[0].startswith(b'[LOCAL-7.3-B2FHM$]\r')
    assert to_caller[0].split(b'\r') == [b'[LOCAL-7.3-B2FHM$]', b';FW: W9SSJ-10 W9SSJ',
                                        b'; K1ABC DE W9SSJ-10>', b'']
    limit = time.monotonic() + 30
    while time.monotonic() < limit:
        while to_caller:
            caller.on_link_data(to_caller.pop(0))
        listener.poll()
        if calling.done and mail.received:
            break
    answering, = mail.received
    assert calling.done and answering.done
    assert not calling.failure and not answering.failure
    assert answering.role == 'answering' and answering.client_sid == 'LOCAL-7.3'
    assert [m.render() for m in calling.inbox] == [mail.outgoing.render()]
    assert [m.render() for m in answering.inbox] == [message.render()]
    assert (tmp_path / f'{message.mid}.b2f').read_bytes() == message.render()
    assert mail.prepared == ['K1ABC']
    assert listener.commands[mode][-1] == ('D' if mode == 'pactor' else 'DISCONNECT')
    assert link.service == 'mail'


def test_a_js8_caller_is_greeted_without_the_mail_lines(listener, mail):
    to_caller = []
    listener.hosts['js8'] = replace(listener.hosts['js8'], write=to_caller.append)
    listener.register(Service('chat', lambda link: None))
    connect(listener, 'js8')
    listener.receive('js8', 'idle', None)
    assert to_caller == [b'W9SSJ chat. Type a line.\rW9SSJ>\r']


@pytest.mark.parametrize('mode', CARRY_MAIL)
@pytest.mark.parametrize('board', [False, True])
def test_a_mail_program_that_calls_the_plain_call_exchanges_after_the_greeting(listener, mail, mode, board):
    """The greeting is for everyone, and a mail program reads its own part of it."""
    to_caller, others = [], []
    listener.hosts[mode] = replace(listener.hosts[mode], write=to_caller.append)
    for name in ('chat', 'bbs')[:1 + board]:
        listener.register(Service(name, others.append))
    message = compose('K1ABC', 'W9SSJ', 'hello', 'from the caller', mid='HELLO0000001')
    calling = B2FSession('K1ABC', target='W9SSJ', outbox=[message])
    caller = MailClient(calling, lambda data: listener.events[mode].append(('data', data)))
    caller.link_up()
    link = connect(listener, mode)
    assert not to_caller
    listener.receive(mode, 'idle', None)
    assert to_caller[0].split(b'\r') == [b'[LOCAL-7.3-B2FHM$]', b';FW: W9SSJ',
        b'W9SSJ BBS. Type H for help.' if board else b'W9SSJ chat. Type a line.', b'W9SSJ>', b'']
    assert others == [link]
    assert not mail.prepared
    limit = time.monotonic() + 30
    while time.monotonic() < limit:
        while to_caller:
            caller.on_link_data(to_caller.pop(0))
        listener.poll()
        if calling.done and mail.received:
            break
    answering, = mail.received
    assert calling.done and answering.done and not calling.failure and not answering.failure
    assert [m.render() for m in calling.inbox] == [mail.outgoing.render()]
    assert [m.render() for m in answering.inbox] == [message.render()]
    assert mail.prepared == ['K1ABC'], 'the greeting and the exchange are one session'
    assert link.service == 'mail'


@pytest.mark.parametrize('mode', MODES)
def test_the_plain_call_still_reaches_chat(listener, mail, mode):
    bridge = Bridge(mode, 'W9SSJ')
    listener.register(Service('chat', bridge.connected, bridge.released))
    link = connect(listener, mode)
    listener.receive(mode, 'data', b'5 <AWQ>')
    assert bridge.link is link and not mail.exchanges and not mail.prepared
    assert b'CONNECTED K1ABC W9SSJ' in bridge.command.incoming


def test_a_typed_line_leaves_mail_and_ends_no_link(listener, mail):
    listener.hosts['vara'] = replace(listener.hosts['vara'], write=lambda data: None)
    bridge = Bridge('vara', 'W9SSJ')
    listener.register(Service('chat', bridge.connected, bridge.released))
    link = connect(listener, 'vara', 'W9SSJ-10')
    listener.events['vara'].append(('data', b'is anyone there\r'))
    listener.poll()
    assert bridge.link is link and not mail.exchanges and not link.closed
    session, = mail.received
    assert not session.done
    assert listener.commands['vara'][-1] != 'DISCONNECT'
    listener.events['vara'].append(('data', b';FW: K1ABC\r[PEER-1-B2FHM$]\rFQ\r'))
    listener.poll()
    assert bridge.link is None and b'DISCONNECTED' in bridge.command.incoming
    assert mail.received[-1].done and mail.received[-1].remote_sid == '[PEER-1-B2FHM$]'


def test_disconnect_saves_incomplete_exchange_once(listener, mail):
    listener.hosts['vara'] = replace(listener.hosts['vara'], write=lambda data: None)
    connect(listener, 'vara', 'W9SSJ-10')
    listener.events['vara'].append(('line', 'DISCONNECTED'))
    listener.poll()
    listener.poll()
    session, = mail.received
    assert not session.done


def test_close_waits_for_the_ptc_payload_queue(listener, mail):
    drained = [False]
    listener.hosts['pactor'] = replace(listener.hosts['pactor'], write=lambda data: None,
                                      drained=lambda: drained[0])
    connect(listener, 'pactor', 'W9SSJ-10')
    listener.events['pactor'].append(('data', b'[PEER-1-B2F$]\rFQ\r'))
    listener.poll()
    assert not mail.received and listener.commands['pactor'][-1] != 'D'
    drained[0] = True
    listener.poll()
    session, = mail.received
    assert session.done and listener.commands['pactor'][-1] == 'D'


def test_a_mode_that_starts_late_answers_mail_too(listener, mail):
    host = replace(listener.hosts['vara'], write=lambda data: None)
    listener.drop('vara')
    listener.add('vara', host)
    assert listener.commands['vara'][-2:] == ['MYCALL W9SSJ W9SSJ-10', 'LISTEN ON']
    assert connect(listener, 'vara', 'W9SSJ-10').service == 'mail'


@pytest.mark.parametrize('mode', MODES)
def test_a_broken_receive_clears_the_hosts_queue_before_it_disconnects(listener, mail, mode):
    listener.hosts[mode] = replace(listener.hosts[mode], write=lambda data: None,
                                   clear=lambda: listener.commands[mode].append('cleared'))
    connect(listener, mode, 'W9SSJ-10')
    listener.events[mode].append(('data', b'[PEER-1-B2F$]\rFC EM 9O97ZIN2BCAF 12497 4669 0\rF> 01\r1751 '))
    listener.poll()
    session, = mail.received
    assert session.receive_failed
    assert listener.commands[mode][-2:] == ['cleared', 'D' if mode == 'pactor' else 'DISCONNECT']


@pytest.mark.parametrize('mode', CARRY_MAIL)
def test_a_message_left_in_one_mode_is_collected_in_another(listener, tmp_path, mode):
    """Left on the mail SSID, and collected on the plain call after the common greeting."""
    listener.register(Service('chat', lambda link: None))
    held = HeldMail(tmp_path / 'held', Rules(calls=['K1ABC']), 'W9SSJ')
    screen = []
    mail = MailAnswer(listener, client_sid='LOCAL-1', directory=tmp_path, held=held, say=screen.append,
                      prepare=lambda peer: ([], lambda session: None))
    message = compose('N0CALL', 'K1ABC', 'by way of W9SSJ', 'left here', mid='BYWAY0000001')

    def call(mode, caller, outbox=(), called='W9SSJ-10'):
        to_caller = []
        listener.hosts[mode] = replace(listener.hosts[mode], write=to_caller.append)
        session = B2FSession(caller, target=called, outbox=list(outbox))
        client = MailClient(session, lambda data: listener.events[mode].append(('data', data)))
        listener.events[mode] += ([('line', f'CONNECTED {caller} {called} 500')] if mode in VARA_HOSTS or mode == 'sabir' else
                                  [('line', f'TARGET {called}'), ('line', f'CONNECTED {caller} 500')]
                                  if mode == 'ardop' else [('line', f'(4) CONNECTED to {caller} via {called}')])
        if called == 'W9SSJ':
            listener.events[mode].append(('idle', None))
        limit = time.monotonic() + 30
        while mode in mail.exchanges or not session.done:
            assert time.monotonic() < limit
            listener.poll()
            while to_caller:
                client.on_link_data(to_caller.pop(0))
        listener.events[mode].append(('line', '(4) DISCONNECTED fm X' if mode == 'pactor' else 'DISCONNECTED'))
        listener.poll()
        assert not session.failure
        return session

    try:
        left = call(mode, 'N0CALL', [message])
        assert left.proposals[0].confirmed
        other = CARRY_MAIL[(CARRY_MAIL.index(mode) + 1) % len(CARRY_MAIL)]
        assert [m.render() for m in call(other, 'K1ABC-3', called='W9SSJ').inbox] == [message.render()]
        assert not call(mode, 'K1ABC').inbox
    finally:
        mail.close()
    assert [w.partition(' W9SSJ')[0] for w in listener.warnings if message.mid in w] == [
        f'held mail: {message.mid} for K1ABC from N0CALL, brought by N0CALL: by way of',
        f'held mail: {message.mid} for K1ABC delivered to K1ABC-3']
    assert sum('received "' in line for line in screen) == sum('sent "' in line for line in screen) == 1


@pytest.mark.parametrize('sizes', [[70_000], [20_000] * 4])
def test_more_mail_than_the_host_queues_is_fed_to_it_as_it_drains(listener, tmp_path, sizes):
    held = HeldMail(tmp_path / 'held', Rules(calls=['K1ABC']), 'W9SSJ')
    mail = MailAnswer(listener, client_sid='LOCAL-1', directory=tmp_path, held=held,
                      prepare=lambda peer: ([], lambda session: None))
    for i, size in enumerate(sizes):
        message = compose('N0CALL', 'K1ABC', 'big', 'x', mid=f'BIG{i:09d}',
                          attachments=[Attachment('a.bin', random.Random(i).randbytes(size))])
        held.take(message, compress(message.render()), 'N0CALL')
    ptc = PtcLink(None, 'W9SSJ')
    ptc.connected = True
    listener.hosts['pactor'] = replace(listener.hosts['pactor'], write=ptc.write, room=lambda: ptc.room,
                                       drained=lambda: not ptc.outbox, clear=ptc.outbox.clear)
    caller = B2FSession('K1ABC', target='W9SSJ-10')
    client = MailClient(caller, lambda data: listener.events['pactor'].append(('data', data)))
    connect(listener, 'pactor', 'W9SSJ-10')
    limit = time.monotonic() + 60
    while mail.exchanges:
        assert time.monotonic() < limit
        listener.poll()
        sent = bytes(ptc.outbox[:4096])
        del ptc.outbox[:4096]
        client.on_link_data(sent)
    assert not caller.failure and len(caller.inbox) == len(sizes)
    mail.close()


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('where', ['prepare', 'write', 'finish'])
def test_an_error_in_one_exchange_ends_that_contact_only(listener, tmp_path, mode, where):
    broken = [True]

    def fault(name, value=None):
        if broken[0] and name == where:
            raise RuntimeError('no such luck')
        return value
    mail = MailAnswer(listener, client_sid='LOCAL-1', directory=tmp_path,
                      prepare=lambda peer: fault('prepare', ([], lambda session: fault('finish'))))
    listener.hosts[mode] = replace(listener.hosts[mode], write=lambda data: fault('write'))

    def call():
        connect(listener, mode, 'W9SSJ-10')
        listener.events[mode].append(('data', b'[PEER-1-B2F$]\rFQ\r'))
        listener.poll()
        assert not mail.exchanges
        assert listener.commands[mode][-1] == ('D' if mode == 'pactor' else 'DISCONNECT')
        listener.events[mode].append(('line', '(4) DISCONNECTED fm X' if mode == 'pactor' else 'DISCONNECTED'))
        listener.poll()
    call()
    assert any("mail with K1ABC failed: RuntimeError('no such luck')" in w for w in listener.warnings)
    broken[0] = False
    listener.warnings.clear()
    call()
    assert not any('failed' in w for w in listener.warnings)
    mail.close()


def test_a_failed_save_leaves_a_caller_who_wants_the_bbs_on_the_link(listener, tmp_path):
    def finish(session):
        raise OSError('no space left')
    mail = MailAnswer(listener, client_sid='LOCAL-1', directory=tmp_path, prepare=lambda peer: ([], finish))
    listener.hosts['vara'] = replace(listener.hosts['vara'], write=lambda data: None)
    board = []
    listener.register(Service('bbs', board.append))
    link = connect(listener, 'vara', 'W9SSJ-10')
    listener.events['vara'].append(('data', b'help\r'))
    listener.poll()
    assert board == [link] and not link.closed and listener.commands['vara'][-1] != 'DISCONNECT'
    assert any('no space left' in w for w in listener.warnings)
    mail.close()


class Call:
    """A link that can acknowledge any prefix of the station's writes."""

    def __init__(self, listener, mode, *, greeted=False, counted=True):
        self.listener, self.mode = listener, mode
        self.now = self.keyed = 0
        self.ack = 8100
        self.writes = []
        listener.clock = lambda: self.now
        host = replace(listener.hosts[mode], write=self.writes.append)
        if counted:
            host = replace(host, confirmed=lambda: self.ack, in_flight=lambda: self.keyed)
        listener.hosts[mode] = host
        if greeted:
            listener.register(Service('chat', lambda link: None))
            connect(listener, mode)
            listener.receive(mode, 'idle', None)
        else:
            connect(listener, mode, 'W9SSJ-10')

    def take(self, *, slowly=False):
        data = self.writes.pop(0)
        if slowly and data.startswith(b'\x01'):
            for _ in data[:-1]:
                self.ack += 1
                self.listener.poll()
            self.ack += 1
        else:
            self.ack += len(data)
        return data

    def give(self, data):
        self.listener.events[self.mode].append(('data', data))
        self.listener.poll()

    def accept(self, answer=b'+'):
        greeting = self.take()
        self.give(b'[PEER-1-B2F$]\rFF\r')
        offer = self.take()
        self.give(b'FS ' + answer + b'\r')
        return len(greeting) + len(offer)

    def drop(self):
        line = '(4) LINK FAILURE with K1ABC' if self.mode == 'pactor' else 'DISCONNECTED'
        self.listener.events[self.mode].append(('line', line))
        self.listener.poll()
        self.listener.poll()

    @property
    def lines(self):
        prefix = self.mode.upper() + ': '
        return [line[len(prefix):] for line in self.listener.warnings if line.startswith(prefix)]


DATE = datetime(2026, 12, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize('mode', [*COUNTED, 'ion', 'ohf2800', 'modem73'])
def test_screen_both_ways(listener, mail, mode, capsys):
    outgoing = compose('W9SSJ', 'K1ABC', 'Net report', 'ready', date=DATE, mid='REPORT000001')
    incoming = compose('K1ABC', 'W9SSJ', 'Reply one', 'received', date=DATE, mid='REPLY0000001')
    mail.prepare = lambda peer: ([outgoing], mail.received.append)
    call = Call(listener, mode)
    peer = B2FSession('K1ABC', client_sid='PEER-1', target='W9SSJ-10', outbox=[incoming])

    def send(data):
        if data.startswith(b'\x01'):
            for byte in data:
                call.give(bytes([byte]))
        else:
            call.give(data)

    caller = MailClient(peer, send)
    caller.link_up()
    for _ in range(20):
        if call.writes:
            caller.on_link_data(call.take(slowly=True))
        if not mail.exchanges and peer.done:
            break
        if mail.exchanges:
            mail.exchanges[mode][1].session.wait_saved()
        listener.poll()
    assert peer.done and mail.received[0].done
    assert peer.inbox[0].render() == outgoing.render()
    assert mail.received[0].inbox[0].render() == incoming.render()
    assert 'mail stream:' not in capsys.readouterr().out
    assert call.lines == [
        'K1ABC connected for mail',
        'Waiting for 1 of 1 "REPLY0000001": 125 bytes',
        'Receiving 1 of 1 "Reply one": 1/125 bytes received, 0%',
        'Receiving 1 of 1 "Reply one": 33/125 bytes received, 26%',
        'Receiving 1 of 1 "Reply one": 65/125 bytes received, 52%',
        'Receiving 1 of 1 "Reply one": 97/125 bytes received, 77%',
        'Offering 1 message, 124 bytes: 35 bytes of the offer to confirm',
        'K1ABC accepted "Net report" (REPORT000001)',
        'Sending 1 of 1 "Net report": 1/143 bytes confirmed, 0%',
        'Sending 1 of 1 "Net report": 37/143 bytes confirmed, 25%',
        'Sending 1 of 1 "Net report": 73/143 bytes confirmed, 51%',
        'Sending 1 of 1 "Net report": 109/143 bytes confirmed, 76%',
        'K1ABC confirms "Net report" (REPORT000001)',
        '246 bytes sent, 233 received',
        'sent "Net report" (REPORT000001), 143 bytes',
        'received "Reply one" (REPLY0000001), 125 bytes',
        'K1ABC: closed normally',
    ]


@pytest.mark.parametrize('damaged', [False, True])
def test_a_message_counts_as_received_once_it_is_checked_and_saved(listener, mail, damaged):
    mail.prepare = lambda peer: ([], mail.received.append)
    call = Call(listener, 'vara')
    peer = B2FSession('K1ABC', client_sid='PEER-1', target='W9SSJ-10', outbox=[
        compose('K1ABC', 'W9SSJ', 'Reply one', 'received', date=DATE, mid='A\x1bB\x07')])
    body = peer.feed(call.take())
    while not body.startswith(b'\x01'):
        call.give(body)
        body = peer.feed(call.take())
    call.give(body[:-1] + bytes([body[-1] ^ damaged]))
    if mail.exchanges:
        mail.exchanges['vara'][1].session.wait_saved()
        call.drop()
    result = 'not received "Reply one" ({}): it was damaged on the way' if damaged else 'received "Reply one" ({}), 120 bytes'
    assert result.format(r'A\x1bB\x07') in call.lines
    assert not any(c in line for c in '\x1b\x07' for line in listener.warnings)


def test_control_codes_in_a_callsign_are_escaped(listener, mail):
    listener.hosts['vara'] = replace(listener.hosts['vara'], write=lambda data: None)
    listener.receive('vara', 'line', 'CONNECTED K1\x1bABC W9SSJ-10 500')
    listener.receive('vara', 'line', 'DISCONNECTED')
    listener.poll()
    assert r'VARA: K1\x1bABC connected for mail' in listener.warnings
    assert not any('\x1b' in line for line in listener.warnings)


@pytest.mark.parametrize('mode', COUNTED)
@pytest.mark.parametrize('greeted', [False, True])
def test_lost_link_keeps_only_this_calls_acknowledgements(listener, mail, mode, greeted):
    call = Call(listener, mode, greeted=greeted)
    start = call.accept()
    size = len(call.writes[0])
    call.keyed = 40
    listener.poll()
    call.now = 10
    call.keyed = 0
    call.ack += 40
    listener.poll()
    call.ack = 0
    call.drop()
    assert call.lines[-5:] == [
        f'Sending 1 of 1 "reply": 0/{size} bytes confirmed, 0%',
        f'Sending 1 of 1 "reply": 40/{size} bytes confirmed, {4000 // size}%, 32 bit/s, {(size - 40) / 4:.0f} s left',
        f'{start + 40} bytes sent, 22 received',
        f'stays in the outbox "reply" (REPLY0000001): accepted, 40 of {size} bytes confirmed',
        'K1ABC: the link was lost',
    ]
    assert not mail.received[0].proposals[0].confirmed


def test_screen_without_modem_counts(listener, mail):
    call = Call(listener, 'vara', counted=False)
    queued = call.accept() + len(call.writes[0])
    call.drop()
    assert call.lines == [
        'K1ABC connected for mail',
        f'Offering 1 message, {len(compress(mail.outgoing.render()))} bytes: waiting for K1ABC to answer',
        'K1ABC accepted "reply" (REPLY0000001)',
        f'{queued} bytes queued, 22 received',
        'stays in the outbox "reply" (REPLY0000001): accepted, but the other station did not confirm the message',
        'K1ABC: the link was lost',
    ]


def test_two_messages_accepted_and_confirmed_together(listener, mail):
    second = compose('W9SSJ', 'K1ABC', 'Weather', 'clear', date=DATE, mid='WEATHER00001')
    mail.prepare = lambda peer: ([mail.outgoing, second], mail.received.append)
    call = Call(listener, 'pactor')
    call.accept(b'++')
    bodies = call.take()
    for _ in range(10):
        listener.poll()
    assert not any('K1ABC confirms' in line for line in call.lines)
    call.give(b'FQ\r')
    assert [line for line in call.lines if line.startswith('K1ABC ')] == [
        'K1ABC connected for mail',
        'K1ABC accepted "reply" (REPLY0000001)',
        'K1ABC accepted "Weather" (WEATHER00001)',
        'K1ABC confirms "reply" (REPLY0000001)',
        'K1ABC confirms "Weather" (WEATHER00001)',
    ]
    first = bodies.index(b'\x01\x0aWeather')
    assert call.lines[-3:] == [
        f'sent "reply" (REPLY0000001), {first} bytes',
        f'sent "Weather" (WEATHER00001), {len(bodies) - first} bytes',
        'K1ABC: closed normally',
    ]


def test_screen_on_a_slow_link(listener, mail):
    message = compose('W9SSJ', 'K1ABC', 'Weather', random.Random(12).randbytes(3000), date=DATE, mid='WEATHER00001')
    mail.prepare = lambda peer: ([message], mail.received.append)
    call = Call(listener, 'ardop')
    call.accept()
    assert len(call.writes[0]) == 3245
    for i in range(3001):
        call.ack += 1
        call.now = i / 10
        mail.poll()
    count = len(call.lines)
    for _ in range(500):
        call.now += 1
        mail.poll()
    assert len(call.lines) == count
    call.drop()
    assert len(call.lines) <= 14
    assert [int(line.split(': ')[1].split('/')[0]) for line in call.lines if line.startswith('Sending')] == [
        1, 601, 1201, 1801, 2401, 3001]


@pytest.mark.parametrize('mode', COUNTED)
@pytest.mark.parametrize('counted,short', [(True, 0), (True, 10), (False, 0)], ids=['whole', 'open', 'uncounted'])
def test_a_close_after_the_body(listener, mail, mode, counted, short):
    call = Call(listener, mode, counted=counted)
    call.accept()
    size = len(call.take())
    call.ack -= short
    call.give(b'FQ\r')
    call.now += 2
    listener.poll()
    session, = mail.received
    taken = counted and not short
    assert session.proposals[0].confirmed is taken
    assert call.lines[-2] == (
        f'sent "reply" (REPLY0000001), {size} bytes' if taken else
        f'stays in the outbox "reply" (REPLY0000001): accepted, {size - short} of {size} bytes confirmed' if counted else
        'stays in the outbox "reply" (REPLY0000001): accepted, and K1ABC ended the exchange without confirming it')


@pytest.mark.parametrize('mode', COUNTED)
def test_a_count_completes_just_after_their_close(listener, mail, mode):
    call = Call(listener, mode)
    call.accept()
    size = len(call.take())
    call.ack -= 10
    call.give(b'FQ\r')
    call.ack += 10
    listener.poll()
    session, = mail.received
    assert session.proposals[0].confirmed
    assert call.lines[-2] == f'sent "reply" (REPLY0000001), {size} bytes'


def test_held_mail_is_delivered_when_the_screen_says_sent(listener, tmp_path):
    held = HeldMail(tmp_path / 'held', Rules(calls=['K1ABC']), 'W9SSJ')
    mail = MailAnswer(listener, client_sid='LOCAL-1', directory=tmp_path, held=held,
                      prepare=lambda peer: ([], lambda session: None))
    message = compose('N0CALL', 'K1ABC', 'byway', 'left here', date=DATE, mid='BYWAY0000001')
    held.take(message, compress(message.render()), 'N0CALL')
    call = Call(listener, 'vara')
    link, client, *_ = mail.exchanges['vara']
    call.accept()
    call.take()
    call.ack -= 10
    theirs = compose('K1ABC', 'W9SSJ', 'Hello', 'text', date=DATE, mid='THEIRS000001')
    peer = B2FSession('K1ABC', target='W9SSJ-10', outbox=[theirs])
    peer.start()
    offer = peer.feed(b'[LOCAL-1-B2FHM$]\r; K1ABC DE W9SSJ-10>\r')
    call.give(offer[offer.index(b'FC '):])
    save = client.session.inbox_store.save

    def slowly(msg, blob):
        done = Future()

        def finish():
            time.sleep(.2)
            call.ack += 10
            saved = save(msg, blob)
            done.set_result(saved.result() if isinstance(saved, Future) else saved)
        threading.Thread(target=finish).start()
        return done

    client.session.inbox_store.save = slowly
    call.give(peer.feed(call.take()))
    assert not client.session.proposals[0].confirmed and not client.session.saves_finished
    mail.released(link)
    assert any(line.startswith('sent "byway" (BYWAY0000001)') for line in call.lines)
    assert [row['state'] for row in held.listing(('held', 'delivered'))] == ['delivered']
    mail.close()


def test_a_slow_save_ends_as_received(listener, mail, monkeypatch):
    monkeypatch.setattr('hfmodem.winlink.client.SAVE_WAIT_S', .01)
    mail.prepare = lambda peer: ([], mail.received.append)
    call = Call(listener, 'vara')
    message = compose('K1ABC', 'W9SSJ', 'Hello', 'text', date=DATE, mid='THEIRS000001')
    peer = B2FSession('K1ABC', client_sid='PEER-1', target='W9SSJ-10', outbox=[message])
    link, client, *_ = mail.exchanges['vara']
    save = client.session.inbox_store.save

    def slowly(msg, blob):
        done = Future()

        def finish():
            time.sleep(.3)
            saved = save(msg, blob)
            done.set_result(saved.result() if isinstance(saved, Future) else saved)
        threading.Thread(target=finish).start()
        return done

    client.session.inbox_store.save = slowly
    body = peer.feed(call.take())
    while not body.startswith(b'\x01'):
        call.give(body)
        body = peer.feed(call.take())
    call.give(body)
    assert not client.session.saves_finished
    mail.released(link)
    assert any(line.startswith('received "Hello" (THEIRS000001)') for line in call.lines)


@pytest.mark.parametrize('where', ['screen', 'confirmed', 'in_flight', 'changes'])
def test_a_display_error_does_not_stop_mail(listener, mail, where, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError('display failed')

    if where == 'screen':
        mail.say = broken
    elif where == 'changes':
        monkeypatch.setattr('hfmodem.winlink.screen.MailScreen.changes', broken)
    else:
        listener.hosts['vara'] = replace(listener.hosts['vara'], **{where: broken})
    call = Call(listener, 'vara', counted=False)
    call.accept()
    assert call.take()
    call.give(b'FF\r')
    session, = mail.received
    assert session.done and not session.failure and session.proposals[0].confirmed
    assert listener.commands['vara'][-1] == 'DISCONNECT'


def test_peer_lock_lasts_through_settlement(listener, mail, tmp_path):
    from hfmodem.bbs.store import OwnerLock, OwnershipError
    listener.mail_lock = lambda call: OwnerLock(tmp_path / f'{call}.lock')
    listener.hosts['vara'] = replace(listener.hosts['vara'], write=lambda data: None)
    connect(listener, 'vara', 'W9SSJ-10')
    with pytest.raises(OwnershipError):
        listener.mail_lock('K1ABC')
    listener.events['vara'].append(('line', 'DISCONNECTED'))
    listener.poll()
    with listener.mail_lock('K1ABC'):
        assert len(mail.received) == 1


def test_ohf2800_greets_mail_and_chat_on_separate_streams(listener, mail):
    from .test_ohf2800 import Lane, run

    a, b = Lane('K1ABC', 2800), Lane('W9SSJ', 2800)
    b.modem.set_chat(True)
    a.modem.connect('K1ABC', 'W9SSJ')
    run(a, b, lambda: a.modem.connected)
    mode = 'ohf2800'
    listener.hosts[mode] = replace(listener.hosts[mode], write=b.modem.transmit,
                                   mail_banner=b.modem.mail_banner, routed=b.modem.routed)
    listener.register(Service('bbs', lambda link: None))
    link = connect(listener, mode)
    listener.receive(mode, 'idle', None)
    assert link.greeted
    run(a, b, lambda: not b.runtime.session.link.outbox.ready())
    assert a.host.data == b'[LOCAL-7.3-B2FHM$]\r;FW: W9SSJ\r; K1ABC DE W9SSJ>\r'
    assert any('Type H for help' in text for way, text in a.host.told('told') if way == 'chat')
    a.modem.transmit(b'[PEER-1-B2F$]\rFF\r')
    run(a, b, lambda: b.host.data)
    listener.events[mode].append(('data', bytes(b.host.data)))
    listener.poll()
    assert link.service == 'mail'
    run(a, b, lambda: b'FC ' in a.host.data)
