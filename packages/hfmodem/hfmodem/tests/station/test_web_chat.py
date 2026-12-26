# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The browser chat between a chat session's port and a station console, over loopback."""
from http.client import HTTPConnection
import json
import socket
import sys
import threading
import time

import pytest

from hfmodem.core import claim
from hfmodem.station import chat_port, web_chat
from hfmodem.station.chat_port import ChatPort
from hfmodem.station.lan import WAITING
from hfmodem.station.service import Service

LINKED = dict(linked=True, peer='N1TEST', mode='pactor', dial_hz=14_117_500, pending=True)


def until(check, seconds=10):
    deadline = time.monotonic() + seconds
    while not (found := check()):
        assert time.monotonic() < deadline, 'nothing arrived'
        time.sleep(.02)
    return found


@pytest.fixture
def port():
    port = ChatPort(mycall='N0TST', session='/a/sessions/one')
    yield port
    port.close()


@pytest.fixture
def console(tmp_path):
    path = tmp_path / 'station.toml'
    path.write_text('')
    service = Service(path, port=0)
    service.bind()
    service.web = web_chat.WebChat(service, sessions=tmp_path / 'sessions')
    service.mount(web_chat.PREFIX, service.web.handle)
    service.mount('/', lambda request: request.reply(200, {'page': 'logbook'}))
    yield service
    service.close()


def ask(service, method, path, body=None, *, address='127.0.0.1', cookie=True, **headers):
    connection = HTTPConnection(address, service.port, timeout=5)
    if cookie:
        headers['Cookie'] = service.web.cookie().split(';')[0]
    if body is not None:
        headers.setdefault('Content-Type', 'application/json')
        body = json.dumps(body)
    connection.request(method, path, body, headers)
    response = connection.getresponse()
    return response.status, response


def said_by(ident, line, peer=None, session='one', contact=0, stops=0):
    return dict(id=ident, line=line, session=session, peer=peer, contact=contact, stops=stops)


def send(service, *line, **contact):
    return ask(service, 'POST', '/messages/send', said_by(*line, **contact))[0]


def said(service, kind):
    return [record for _, record in list(service.web._log) if record['kind'] == kind]


def test_a_line_from_a_browser_reaches_the_chat_once_and_is_answered(console, port):
    port.publish('line', text='before the console looked')
    until(lambda: said(console, 'line'))
    assert send(console, 'a', 'hello') == 202
    assert until(port.next_line) == ('a', 'hello')
    until(lambda: said(console, 'taken'))
    assert send(console, 'a', 'hello') == 202
    until(lambda: len(said(console, 'taken')) == 2)
    assert port.next_line() is None


def test_a_line_reaches_only_the_contact_it_was_written_in(console, port):
    port.link('connected', 'N1TEST', 'pactor')
    port.state(LINKED)
    until(lambda: console.web.state)
    first = console.web.state['contact']
    assert send(console, 'waiting', 'for you alone', peer='N1TEST', contact=first) == 202
    until(lambda: port.waiting)
    port.link('disconnected', 'N1TEST', 'pactor')
    port.link('connected', 'N2TEST', 'pactor')
    port.state(dict(LINKED, peer='N2TEST'))
    second = port.contact
    assert send(console, 'idle', '/cq') == 202
    assert send(console, 'old', 'hello', peer='N2TEST', contact=second, session='zero') == 202
    assert send(console, 'right', 'hello', peer='N2TEST', contact=second) == 202
    until(lambda: port._lines.qsize() == 4)
    assert port.next_line() == ('right', 'hello') and port.next_line() is None
    port.state(dict(error='no answer'))
    send(console, 'blind', 'hello', peer='N2TEST', contact=second)
    until(lambda: port.waiting)
    assert port.next_line() is None
    port.link('connected', 'N1TEST', 'pactor')
    port.state(LINKED)
    assert send(console, 'late', 'for you too', peer='N1TEST', contact=first) == 202
    until(lambda: port.waiting)
    assert port.next_line() is None
    refused = until(lambda: len(said(console, 'refused')) == 5 and said(console, 'refused'))
    assert {r['id']: (r['line'], r['why']) for r in refused} == {
        'waiting': ('for you alone', 'it was written for N1TEST, and N2TEST is connected now'),
        'idle': ('/cq', 'it was written before N2TEST connected'),
        'old': ('hello', 'it was written for an earlier chat'),
        'blind': ('hello', 'the chat cannot tell who is connected'),
        'late': ('for you too', 'the contact with N1TEST it was written in has ended')}


def test_a_stop_goes_before_everything_waiting_and_everything_written_before_it(console, port):
    until(lambda: console.web.chat)
    for n in range(66):
        assert send(console, str(n), 'x' * 4000) == 202
    until(lambda: len(said(console, 'refused')) == 2)
    assert send(console, 'stop', '/stop') == 202
    until(lambda: port._pending_stops)
    assert until(port.next_line) == ('stop', '/stop')
    assert port.next_line() is None
    until(lambda: len(said(console, 'refused')) == 66)
    send(console, 'overtaken', '/cq')
    assert until(lambda: len(said(console, 'refused')) == 67 and said(console, 'refused'))[-1]['id'] == 'overtaken'
    assert said(console, 'stopped')[-1]['stops'] == 1
    send(console, 'after', '73', stops=1)
    assert until(port.next_line) == ('after', '73')
    port.stopped()  # As one typed at the terminal is.
    send(console, 'typed', '/cq', stops=1)
    until(lambda: len(said(console, 'refused')) == 68)
    assert not port.waiting


def test_a_line_brings_no_control_characters_or_broken_text(console, port):
    until(lambda: console.web.chat)
    send(console, 'a', '\x1b]52;c;ZXZpbA==\x07\x1b[2J h\ti \ud83d\x9b\N{GRINNING FACE}')
    assert until(port.next_line) == ('a', ']52;c;ZXZpbA==[2J h i \N{GRINNING FACE}')
    send(console, 'b', '\x1b\ud83d ')
    until(lambda: said(console, 'refused'))
    assert not port.waiting
    assert ask(console, 'POST', '/messages/send', said_by('\ud83d', 'hello'))[0] == 400
    port.publish('line', text='heard \udcff')
    assert until(lambda: said(console, 'line'))[0]['text'] == 'heard ?'


def test_the_status_line_reaches_a_page_as_it_is_now_and_is_not_kept(console, port):
    status = dict(text=['N1TEST on 7104.250', 'our turn'], air='quiet', heard_at=1, heard_db=24, behind=None)
    port.air(dict(status, air='receiving'))
    until(lambda: console.web.air)
    port.air(status)
    until(lambda: console.web.air['status'] == status)
    assert not said(console, 'air')
    _, stream = ask(console, 'GET', '/messages/live')
    shown = until(lambda: (line := stream.readline().decode()).startswith('data: ') and '"air"' in line and line)
    assert json.loads(shown[6:]) == dict(kind='air', status=status)
    port.close()
    until(lambda: console.web.air is None)


def test_the_stream_resumes_where_the_page_left_it(console, port):
    port.publish('line', text='one')
    until(lambda: said(console, 'line'))

    def read(last=None):
        status, stream = ask(console, 'GET', '/messages/live', **({'Last-Event-ID': last} if last else {}))
        assert status == 200
        events, ident = [], last
        while True:
            line = stream.readline().decode().rstrip()
            if line.startswith('id: '):
                ident = line[4:]
            elif line.startswith('data: '):
                events.append(json.loads(line[6:]))
                if events[-1]['kind'] == 'now':
                    return [e.get('text', e['kind']) for e in events], ident

    first, ident = read()
    assert first == ['reset', 'chat', 'one', 'now']
    port.publish('line', text='two')
    until(lambda: len(said(console, 'line')) == 2)
    assert read(ident)[0] == ['two', 'now']
    assert read('another-3')[0] == ['reset', 'chat', 'one', 'two', 'now']


def test_a_console_that_starts_late_shows_the_contact_in_progress(port, console):
    port.state(LINKED)
    until(lambda: console.snapshot()['links'])
    assert console.snapshot()['links'] == [
        dict(peer='N1TEST', mode='pactor', service='chat', dial_hz=14_117_500)]
    port.close()
    until(lambda: said(console, 'gone'))
    assert console.snapshot()['links'] == []
    status, response = ask(console, 'POST', '/messages/send', said_by('b', 'hi'))
    assert status == 409 and json.load(response) == {'error': 'no chat is running'}


@pytest.mark.parametrize('method, path', [('GET', '/messages/live'), ('GET', '/messages/setup'), ('GET', '/messages/past'),
                                          ('POST', '/messages/send'), ('POST', '/messages/start')])
def test_every_chat_request_needs_the_key(console, method, path):
    assert ask(console, method, path, {} if method == 'POST' else None, cookie=False)[0] == 403
    assert ask(console, method, path, {} if method == 'POST' else None, cookie=False,
               Cookie=f'hfmodem-{console.port}=guess')[0] == 403


def test_another_site_cannot_drive_the_chat(console):
    body = said_by('a', '/quit')
    assert ask(console, 'POST', '/messages/send', body, Origin='http://elsewhere.example')[0] == 403
    assert ask(console, 'POST', '/messages/send', body, Host='elsewhere.example')[0] == 403
    assert ask(console, 'POST', '/messages/send', body, **{'Content-Type': 'text/plain'})[0] == 415


def test_the_loopback_page_is_given_the_key_and_keeps_it_across_a_restart(console):
    status, response = ask(console, 'GET', '/', cookie=False)
    cookie = response.getheader('Set-Cookie')
    assert response.getheader('X-Frame-Options') == 'SAMEORIGIN'
    assert status == 200 and 'HttpOnly' in cookie and 'SameSite=Strict' in cookie
    assert web_chat.key() == console.web.key
    if sys.platform != 'win32':
        assert (claim.state_dir() / 'web.key').stat().st_mode & 0o777 == 0o600


@pytest.fixture
def lan(console):
    """The home-network listener, on a second loopback name so the test opens no real network."""
    from hfmodem.station import service
    made = service.ThreadingHTTPServer

    class Local(made):
        def __init__(self, address, handler):
            super().__init__(('127.0.0.1', 0), handler)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(service, 'ThreadingHTTPServer', Local)
        console.open_lan('192.168.77.7')
    console.lan_port = console._lan_http.server_port
    return console


def over_lan(service, method, path, body=None, cookie=None, host=None, **headers):
    connection = HTTPConnection('127.0.0.1', service.lan_port, timeout=5)
    headers['Host'] = host or f'192.168.77.7:{service.port}'
    if cookie:
        headers['Cookie'] = cookie
    if body is not None:
        headers['Content-Type'] = 'application/json'
        body = json.dumps(body)
    connection.request(method, path, body, headers)
    return connection.getresponse()


@pytest.mark.parametrize('method, path, status', [
    ('GET', '/state', 401), ('GET', '/events', 401), ('POST', '/commands', 401), ('GET', '/api/log', 401),
    ('GET', '/messages/live', 401), ('POST', '/messages/send', 401), ('POST', '/messages/start', 401)])
def test_nothing_on_the_home_network_is_served_without_the_key(lan, method, path, status):
    answer = over_lan(lan, method, path, {} if method == 'POST' else None)
    assert answer.status == status and lan.web.key not in answer.read().decode()


def test_the_home_network_page_asks_for_the_key_and_never_gives_it(lan):
    page = over_lan(lan, 'GET', '/')
    assert page.getheader('Set-Cookie') is None
    text = page.read().decode()
    assert 'logbook' not in text and lan.web.key not in text
    assert over_lan(lan, 'POST', '/login', {'key': 'guess'}).status == 403
    assert over_lan(lan, 'POST', '/login', {'key': lan.web.key}, Origin='http://elsewhere.example').status == 403
    granted = over_lan(lan, 'POST', '/login', {'key': lan.web.key})
    cookie = granted.getheader('Set-Cookie').split(';')[0]
    assert json.load(over_lan(lan, 'GET', '/', cookie=cookie)) == {'page': 'logbook'}
    assert over_lan(lan, 'GET', '/', cookie=cookie, host=f'rebound.example:{lan.port}').status == 403


def test_connections_without_the_key_take_no_threads_and_do_not_shut_out_one_with_it(lan):
    cookie = lan.web.cookie().split(';')[0]
    before = threading.active_count()
    slow = [socket.create_connection(('127.0.0.1', lan.lan_port), 5) for _ in range(3 * WAITING)]
    for connection in slow:
        try:
            connection.sendall(b'GET /state HTTP/1.1\r\nCookie: ')
        except OSError:
            pass  # Turned away already.
    assert over_lan(lan, 'GET', '/state').status == 401
    assert over_lan(lan, 'GET', '/state', cookie=cookie).status == 200
    assert threading.active_count() <= before + 2 and len(lan._lan_http._waiting) <= WAITING
    until(lambda: not lan._lan_http._waiting)
    for connection in slow:
        connection.close()


def test_a_request_that_arrives_in_pieces_is_answered_whole(lan):
    host = f'Host: 192.168.77.7:{lan.port}\r\n'.encode()
    body = json.dumps({'key': lan.web.key}).encode()
    login = (b'POST /login HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\n' % len(body)
             + host + b'\r\n' + body)
    sent = json.dumps(said_by('a', 'x' * 4000)).encode()
    line = (b'POST /messages/send HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\nCookie: %s\r\n'
            % (len(sent), lan.web.cookie().split(';')[0].encode()) + host + b'\r\n' + sent)
    for request, status in ((login, b'200'), (line, b'409'), (b'GET / HTTP/1.1\r\nContent-Length: x\r\n\r\n', b'')):
        with socket.create_connection(('127.0.0.1', lan.lan_port), 5) as connection:
            for piece in (request[:20], request[20:-5], request[-5:]):
                connection.sendall(piece)
                time.sleep(.1)
            assert connection.recv(100)[9:12] == status


def test_a_browser_starts_a_chat_with_no_terminal(console, tmp_path):
    out = tmp_path / 'argv.json'
    script = ('import json,os,sys; json.dump([sys.argv[1:], os.environ["HFMODEM_CHAT_HEADLESS"], sys.stdin.read()], '
              f'open({str(out)!r}, "w")); sys.exit("the radio did not answer")')
    console.web.command = [sys.executable, '-c', script]
    assert ask(console, 'POST', '/messages/start', {'band': 40, 'mode': 'pactor', 'dial_hz': None})[0] == 202
    failed = until(lambda: said(console, 'line'))
    assert json.loads(out.read_text()) == [['--band', '40', '--channel', 'pchat40'], '1', '']
    assert failed[0]['text'].endswith('the radio did not answer') and said(console, 'gone')
    assert ask(console, 'POST', '/messages/start', {'band': '40; x', 'mode': 'vara'})[0] == 400


def test_past_conversations_come_from_the_session_records(console, tmp_path):
    session = tmp_path / 'sessions' / '20261001T010203Z'
    session.mkdir(parents=True)
    rows = [dict(kind='link', event='connected', peer='N1TEST', mode='pactor'),
            dict(kind='contact', dial_hz=14_117_500), dict(kind='rx', text='hello there\r\n'), dict(kind='tx', text='<QSYF>000007104250</QSYF>'),
            dict(kind='tx', text='hi'), dict(kind='link', event='disconnected', peer='N1TEST')]
    (session / 'events.jsonl').write_text(''.join(
        json.dumps(dict(utc=f'2026-10-01T01:02:0{n}+00:00', **row)) + '\n' for n, row in enumerate(rows)) + '{"kind": "rx", tor')
    listed, = json.load(ask(console, 'GET', '/messages/past')[1])
    assert (listed['peer'], listed['mode'], listed['dial_hz'], listed['lines']) == ('N1TEST', 'pactor', 14_117_500, 2)
    talk = json.load(ask(console, 'GET', f'/messages/past?id={listed["id"]}')[1])
    assert [(t['ours'], t['text']) for t in talk['text']] == [(False, 'hello there'), (True, 'hi')]
    assert ask(console, 'GET', '/messages/past?id=../../x.0')[0] == 400


def test_a_reader_that_stops_reading_never_holds_up_the_chat(port):
    stalled = socket.create_connection(('127.0.0.1', json.loads(chat_port.announcement().read_text())['port']))
    stalled.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    stalled.sendall(json.dumps({'token': port.token, 'after': 0}).encode() + b'\n')
    text = 'x' * 2000
    slowest = 0
    for _ in range(3 * chat_port.KEPT):
        began = time.thread_time()
        port.publish('line', text=text)
        slowest = max(slowest, time.thread_time() - began)
    assert slowest < .02
    assert len(port._log) == chat_port.KEPT
    until(lambda: port._slots._value == chat_port.FOLLOWERS, 20)
    stalled.close()


def test_a_flood_of_lines_waits_outside_the_chat(port):
    flood = socket.create_connection(('127.0.0.1', json.loads(chat_port.announcement().read_text())['port']))
    flood.settimeout(.5)
    with flood, pytest.raises(OSError):
        flood.sendall(json.dumps({'token': port.token}).encode() + b'\n')
        for n in range(1_000_000):
            flood.sendall(json.dumps(said_by(str(n), 'x' * 20_000)).encode() + b'\n')
    assert port._lines.qsize() <= 64


def test_the_port_wants_its_token(port):
    with socket.create_connection(('127.0.0.1', json.loads(chat_port.announcement().read_text())['port']), 5) as guess:
        guess.sendall(b'{"token": "guess"}\n')
        assert guess.recv(1) == b''
