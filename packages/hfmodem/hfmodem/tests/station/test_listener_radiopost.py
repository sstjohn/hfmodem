# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RadioPost answered beside chat, over every mode the listener serves."""
from dataclasses import replace

import pytest

from hfmodem.radiopost import wire
from hfmodem.radiopost.errors import Code
from hfmodem.radiopost.session import SILENCE_S, Answerer, Caller
from hfmodem.station import listener_radiopost
from hfmodem.station.listener import MODES, Service
from hfmodem.station.listener_radiopost import RadioPostAnswer
from hfmodem.tests.radiopost.vectors import message, station
from hfmodem.tests.station.test_listener import listener as listener
from hfmodem.tests.station.test_listener_dispatch import connect

NOW = 1794249600
CALL = 'W9SSJ-5'


@pytest.fixture
def service(listener, tmp_path, monkeypatch):
    monkeypatch.setattr(listener_radiopost, 'Answerer', lambda *args, **kwargs: Answerer(
        *args, clock=lambda: NOW, monotonic=lambda: service.now, **kwargs))
    store = station(tmp_path, 'ana', now=NOW, outgoing=('ana-to-facundo',))
    ended = []
    service = RadioPostAnswer(listener, store, finished=lambda link, session: ended.append(session))
    service.now, service.ended = 0., ended
    yield service
    service.close()


@pytest.fixture
def caller(tmp_path):
    return Caller(station(tmp_path, 'facundo', now=NOW, outgoing=('facundo-direct',)), CALL,
                  clock=lambda: NOW)


@pytest.mark.parametrize('mode', MODES)
def test_a_caller_exchanges_mail_and_hangs_up(listener, service, caller, mode):
    written = []
    listener.hosts[mode] = replace(listener.hosts[mode], write=written.append)
    link = connect(listener, mode, CALL)
    assert link.service == 'radiopost' and not written
    out = caller.start()
    for _ in range(10):
        listener.events[mode] += [('data', out[:100]), ('data', out[100:])]
        listener.poll()
        out = b''.join(caller.feed(data) for data in written)
        written.clear()
    assert caller.done and not caller.failure and caller.received == [message('ana-to-facundo')]
    # The called station leaves the hanging up to the caller.
    assert not any(line.startswith('D') for line in listener.commands[mode])
    listener.receive(mode, 'line', 'DISCONNECTED' if mode != 'pactor' else '(4) DISCONNECTED fm K1ABC')
    listener.poll()
    session, = service.ended
    assert listener.warnings[-1].endswith("K1ABC: closed normally")
    assert not session.failure and session.received == [message('facundo-direct')]


@pytest.mark.parametrize('listener', [500], indirect=True)
def test_gateway_reports_what_it_answers_on_a_wide_channel(listener, service, monkeypatch):
    from types import SimpleNamespace
    from hfmodem.contact.chat_roam import builtin
    listener.enter(builtin('pchat20'))
    service.call = CALL
    updates = []
    with monkeypatch.context() as patch:
        patch.setattr(service, 'maintenance', SimpleNamespace(update=lambda state, rows: updates.extend(rows)))
        service._status()
    widths = {row['modem']: row['bandwidth_hz'] for row in updates}
    assert widths['pactor'] == widths['vara-hf'] == widths['sabir'] == 500
    assert 'ion' not in widths


def test_a_silent_caller_is_let_go_only_when_nothing_is_going_out(listener, service, caller):
    listener.hosts['vara'] = replace(listener.hosts['vara'], write=lambda data: None)
    connect(listener, 'vara', CALL)
    listener.receive('vara', 'data', caller.start())
    listener.receive('vara', 'line', 'BUFFER 900')
    service.now = 5 * SILENCE_S
    listener.poll()
    assert 'DISCONNECT' not in listener.commands['vara']
    listener.receive('vara', 'line', 'BUFFER 0')
    service.now += SILENCE_S + 1
    listener.poll()
    assert listener.commands['vara'][-1] == 'DISCONNECT'
    assert service.ended[0].failure == 'timeout'


@pytest.mark.parametrize('mode', MODES)
def test_the_plain_call_knows_a_radiopost_caller(listener, service, caller, mode):
    chat = []
    listener.register(Service('chat', chat.append))
    listener.hosts[mode] = replace(listener.hosts[mode], write=lambda data: None)
    link = connect(listener, mode)
    hello = caller.start()
    listener.receive(mode, 'data', hello[:3])
    assert link.service is None
    listener.receive(mode, 'data', hello[3:])
    assert link.service == 'radiopost' and mode in service.exchanges and not chat


def test_mail_that_quotes_another_service_stays_here(listener, service, caller):
    mail = []
    listener.register(Service('mail', mail.append))
    listener.hosts['vara'] = replace(listener.hosts['vara'], write=lambda data: None)
    link = connect(listener, 'vara', CALL)
    listener.receive('vara', 'data', caller.start() + b'\r[RMS Express-1.7-B2FHM$]\r')
    assert link.service == 'radiopost' and not mail


@pytest.mark.parametrize('greeted', [False, True])
def test_a_link_that_chat_already_has_moves_here(listener, service, caller, greeted):
    chat = []
    listener.register(Service('chat', chat.append))
    listener.hosts['vara'] = replace(listener.hosts['vara'], write=lambda data: None)
    link = connect(listener, 'vara')
    if greeted:
        listener.receive('vara', 'idle', None)
    else:
        listener.route(link, 'chat')
    assert link.service == 'chat'
    hello = caller.start()
    for part in (hello[:1], hello[1:2], hello[2:]):
        assert link.service == 'chat' and not link.data
        listener.receive('vara', 'data', part)
    assert link.service == 'radiopost' and bytes(link.data) == hello


@pytest.mark.parametrize('sent', [0, 1, 2])
def test_late_hello_withdraws_the_unsent_greeting(listener, service, caller, sent):
    listener.register(Service('chat', lambda link: None))
    queue = bytearray()
    listener.hosts['ardop'] = replace(listener.hosts['ardop'], write=queue.extend, clear=queue.clear)
    link = connect(listener, 'ardop')
    listener.clock = lambda: link.deadline
    listener.poll()
    assert link.greeted and queue.startswith(b'W9SSJ ')
    prefix = bytes(queue[:sent])
    del queue[:sent]
    listener.events['ardop'].append(('data', caller.start()))
    listener.poll()
    size = int.from_bytes(queue[:2], 'big')
    assert wire.decode(bytes(queue[2:2 + size]))[0] == wire.Pdu.WELCOME
    reply = caller.feed(prefix + queue)
    if sent:
        kind, error = wire.decode(reply[2:])
        assert kind == wire.Pdu.ERROR and error.code == Code.TOO_LARGE and caller.done
        assert not caller.received and caller.store.queued() and service.store.queued()
    else:
        queue.clear()
        listener.events['ardop'].append(('data', reply))
        listener.poll()
        caller.feed(queue)
        assert caller.done and not caller.failure and caller.received and caller.sent


def test_partial_hello_holds_the_greeting_at_the_deadline(listener, service, caller):
    listener.register(Service('chat', lambda link: None))
    written = []
    listener.hosts['ardop'] = replace(listener.hosts['ardop'], write=written.append)
    link = connect(listener, 'ardop')
    listener.clock = lambda: link.deadline
    hello = caller.start()
    listener.events['ardop'] += [('data', hello[:2]), ('idle', None)]
    listener.poll()
    assert not written and not link.greeted
    listener.receive('ardop', 'data', hello[2:])
    assert link.service == 'radiopost'


def test_gateway_on_an_ssid_refuses_hello_on_the_plain_call(listener, tmp_path):
    from types import SimpleNamespace
    from hfmodem.rpoffice.answering import GatewaySession
    from hfmodem.tests.radiopost.test_gateway import vector_store
    spool = vector_store(tmp_path, 'N1CALL-10', NOW)
    listener.mycall = 'N1CALL'
    listener.table = {'N1CALL': 'sense', 'N1CALL-10': 'radiopost'}
    listener.register(Service('chat', lambda link: None))
    written = []
    listener.hosts['ardop'] = replace(listener.hosts['ardop'], write=written.append)
    gateway = SimpleNamespace(store=spool)
    service = RadioPostAnswer(listener, spool, gateway=lambda call: GatewaySession(gateway, call))
    try:
        caller = Caller(station(tmp_path, 'facundo', now=NOW), 'N1CALL', clock=lambda: NOW)
        connect(listener, 'ardop', 'N1CALL')
        listener.events['ardop'].append(('data', caller.start()))
        listener.poll()
        service.worker.submit(lambda: None).result(timeout=5)
        listener.poll()
        kind, error = wire.decode(b''.join(written)[2:])
        assert kind == wire.Pdu.ERROR and error.code == Code.NOT_AUTHORIZED and error.fatal
        assert 'DISCONNECT' not in listener.commands['ardop']
    finally:
        service.close()
        spool.close()


def test_a_callsign_radiopost_cannot_write_is_said_at_the_start(listener, tmp_path):
    listener.mycall = 'X-W9SSJ'
    with pytest.raises(ValueError, match='not a callsign'):
        RadioPostAnswer(listener, station(tmp_path, 'ana', now=NOW))
    assert 'radiopost' not in listener.services


@pytest.mark.parametrize('first', [b'5 <AWQ>', b'[RMS Express-1.7-B2FHM$]\r'])
def test_the_wrong_protocol_is_told_so(listener, service, first):
    written = []
    listener.hosts['ardop'] = replace(listener.hosts['ardop'], write=written.append)
    connect(listener, 'ardop', CALL)
    listener.receive('ardop', 'data', first)
    listener.poll()
    assert wire.decode(written[0][2:])[0] == wire.Pdu.ERROR
