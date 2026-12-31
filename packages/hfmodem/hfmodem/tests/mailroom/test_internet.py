# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import closing, suppress
from dataclasses import replace
from email.message import EmailMessage
from email.policy import SMTP
import smtplib
import socketserver
import ssl
import threading
from types import SimpleNamespace

import pytest

from hfmodem import cli
from hfmodem.core import config
from hfmodem.mailroom import exchange, internet
from hfmodem.mailroom.address import parse
from hfmodem.mailroom.room import Draft, target
from hfmodem.tests.radiopost.test_gateway import certificate
from consolelib import mail, operator

SECRET = 'only-for-this-test'
FRIEND = parse('Jo+camp@example.test')


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        state = self.server.state
        self.request.settimeout(4)
        if self.server.protocol == 'smtp' and state.upgrade:
            with self.request.makefile('rb') as plain:
                self.request.sendall(b'220 localhost\r\n')
                if not plain.readline().upper().startswith(b'EHLO '):
                    return
                self.request.sendall(b'250-localhost\r\n250 STARTTLS\r\n')
                if plain.readline().strip().upper() != b'STARTTLS':
                    return
                self.request.sendall(b'220 upgrade\r\n')
        with suppress(OSError), state.tls.wrap_socket(self.request, server_side=True) as conn, conn.makefile('rb') as stream:
            if self.server.protocol == 'smtp':
                self.smtp(state, stream, conn.sendall)
            else:
                self.imap(state, stream, conn.sendall)

    def smtp(self, state, stream, send):
        if state.drop == 'greeting':
            return
        if not state.upgrade:
            send(b'220 localhost\r\n')
        for line in stream:
            verb = line.split()[0].decode().upper()
            state.smtp.append(verb)
            if state.drop == verb:
                return
            if verb == 'EHLO':
                send(b'250-localhost\r\n250 AUTH PLAIN\r\n')
            elif verb == 'AUTH':
                send(b'535 ' + SECRET.encode() + b'\r\n' if state.refuse else b'235 welcome\r\n')
            elif verb == 'MAIL':
                state.senders.append(line)
                send(b'250 OK\r\n')
            elif verb == 'RCPT':
                state.targets.append(line)
                send(b'550 no\r\n' if state.reject else b'250 OK\r\n')
            elif verb == 'DATA':
                send(b'354 continue\r\n')
                body = []
                for part in stream:
                    if part == b'.\r\n':
                        break
                    body.append(part[1:] if part.startswith(b'..') else part)
                else:
                    return
                state.sent.append(b''.join(body))
                if state.drop == 'final':
                    return
                send(b'250 accepted\r\n')
            else:
                return

    def imap(self, state, stream, send):
        if state.drop == 'hello':
            return
        send(b'* OK test\r\n')
        for line in stream:
            tag, verb, *args = line.decode().split()
            if verb == 'UID':
                verb, *args = args
            if verb == 'FETCH':
                verb = 'peek' if 'BODY.PEEK[]' in line.decode() else 'size'
            state.imap.append(verb)
            if state.drop == verb:
                return
            if verb == 'CAPABILITY':
                send(b'* CAPABILITY IMAP4rev1\r\n')
            elif verb == 'LOGIN':
                if state.refuse:
                    send(f'{tag} NO {SECRET}\r\n'.encode())
                    continue
            elif verb == 'EXAMINE':
                send(f'* {len(state.inbox)} EXISTS\r\n* OK [UIDVALIDITY {state.validity}] valid\r\n'.encode())
            elif verb == 'SEARCH':
                uids = ' '.join(str(n) for n in sorted(state.inbox) for _ in range(2))
                send(f'* SEARCH {uids}\r\n'.encode())
            elif verb in ('size', 'peek'):
                uid = int(args[0])
                raw = state.inbox[uid]
                if verb == 'size':
                    year = '2019' if uid in state.old else '2030'
                    length = len(raw) if raw else internet.MAX_EMAIL + 1
                    send(f'* 1 FETCH (UID {uid} INTERNALDATE " 2-Apr-{year} 00:00:00 +0000" RFC822.SIZE {length})\r\n'.encode())
                else:
                    send(f'* 1 FETCH (BODY[] {{{len(raw)}}}\r\n'.encode())
                    if state.drop == 'literal':
                        send(raw[:4])
                        return
                    send(raw + f' UID {uid})\r\n'.encode())
            elif verb == 'LOGOUT':
                send(b'* BYE ending\r\n')
            else:
                return
            send(f'{tag} OK done\r\n'.encode())


@pytest.fixture
def servers(tmp_path, monkeypatch):
    path = tmp_path / 'station.toml'
    monkeypatch.setenv('HFMODEM_STATION', str(path))
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('MYCALL', 'N0TEST')
    monkeypatch.setenv('HFMODEM_CONSOLE_DIRECT', '1')
    path.write_text('schema = 1\n[station]\nmycall = "N0TEST"\ncontrol = "local"\nregulatory = "part97"\nlicence = "extra"\nmail_dir = "outgoing"\n')
    chain, key = certificate(tmp_path)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(chain, key)
    monkeypatch.setenv('SSL_CERT_FILE', str(chain))
    monkeypatch.setenv('TEST_MAIL_SECRET', SECRET)
    state = SimpleNamespace(tls=tls, upgrade=False, drop='', refuse=False, reject=False, smtp=[], imap=[], senders=[],
                            targets=[], sent=[], validity=9, inbox={}, old=set())
    services = []
    for protocol in ('smtp', 'imap'):
        server = socketserver.TCPServer(('127.0.0.1', 0), Handler)
        server.state, server.protocol = state, protocol
        worker = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        services.append((server, worker))
        setattr(state, protocol + '_port', server.server_address[1])
    with operator.station_file().open('a') as station:
        station.write(f"""
[mail]
email_via = ["internet"]
[mail.internet]
address = "Operator@example.test"
smtp_host = "127.0.0.1"
smtp_port = {state.smtp_port}
imap_host = "127.0.0.1"
imap_port = {state.imap_port}
password_env = "TEST_MAIL_SECRET"
display_name = "Camp"
""")
    try:
        yield state
    finally:
        for server, worker in services:
            server.shutdown()
            server.server_close()
            worker.join()


def queue(room, body='Hello\n.\nbye', files=()):
    mail.enqueue(room, mail.destinations(room, [FRIEND]), {}, 'Rain', body, files, [])
    return room.outbox()[0]


def letter(mid='one', parent=None, *, auto=False, files=False, html=False):
    msg = EmailMessage(policy=SMTP)
    msg['From'] = 'Jo <Jo+camp@example.test>'
    msg['To'] = 'Other@example.test, Operator@example.test'
    msg['Message-ID'] = f'<{mid}@example.test>'
    if parent:
        msg['In-Reply-To'] = parent
    if auto:
        msg['Auto-Submitted'] = 'auto-replied'
    msg['Subject'] = 'Re: Rain'
    if not html:
        msg.set_content('Ready!')
    msg.add_alternative('<p>Fire</p><script>hidden</script>', subtype='html')
    if files:
        msg.add_attachment(b'abc', maintype='application', subtype='octet-stream', filename='../report.txt')
    return msg.as_bytes()


def test_check_and_exchange(servers, capsys, monkeypatch, tmp_path):
    with closing(mail.room()) as room:
        row = queue(room)
    servers.inbox = {1: letter('old'), 2: letter(parent=row['native'], files=True), 3: b'', 4: letter('html', html=True)}
    servers.old.add(1)
    with monkeypatch.context() as patch:
        patch.delenv('TEST_MAIL_SECRET')
        assert cli.main(['mail', 'internet', '--dry-run']) == 0
        assert cli.main(['mail', 'call', '1', '--dry-run']) == 0
    assert not servers.smtp and not servers.imap
    assert cli.main(['mail', 'internet', '--check']) == 0
    assert not servers.sent and 'SEARCH' not in servers.imap
    assert cli.main(['mail', 'call', '1', '--yes']) == 0
    assert [line.split(b':', 1)[1] for line in servers.senders] == [b'<Operator@example.test>\r\n']
    assert [line.split(b':', 1)[1] for line in servers.targets] == [b'<Jo+camp@example.test>\r\n']
    assert servers.sent == [row['raw']]
    assert servers.imap.count('peek') == 2
    with closing(mail.room()) as room:
        assert room.outbox()[0]['state'] == 'taken'
        html, reply = room.inbox()
        assert reply['state'] == 'unread' and reply['thread'] == reply['answers'] == row['id']
        assert mail._contents(html)[0].strip() == 'Fire'
        assert mail._contents(reply)[0].strip() == 'Ready!'
        room.mail = replace(room.mail, email_via=['wl', 'internet'])
        assert mail.destinations(room, [FRIEND]) == {FRIEND: 'wl'}
        dest = mail.destinations(room, [FRIEND], reply)
        assert dest == {FRIEND: 'internet'}
        mail.enqueue(room, dest, {}, 'Thanks', 'OK', [], [], parent=reply)
        back = room.outbox()[0]
        assert target(back) == FRIEND
        assert internet.parse(back['raw'])['In-Reply-To'] == '<one@example.test>'
    monkeypatch.delenv('PAGER', raising=False)
    assert cli.main(['mail', 'read', str(reply['id'])]) == 0
    shown = capsys.readouterr().out
    assert 'Outbox copy 1' in shown and 'report.txt' in shown and SECRET not in shown
    assert cli.main(['mail', 'save', str(reply['id']), str(tmp_path)]) == 0
    assert (tmp_path / 'report.txt').read_bytes() == b'abc'
    assert cli.main(['mail', 'internet']) == 0
    assert servers.imap.count('peek') == 2
    servers.validity += 1
    servers.inbox = {1: letter('old'), 2: letter('new'), 3: letter(), 4: letter('html', html=True)}
    assert cli.main(['mail', 'internet']) == 0
    with closing(mail.room()) as room:
        assert len(room.inbox()) == 3
    assert cli.main(['mail', 'internet', '--older']) == 0
    with closing(mail.room()) as room:
        assert len(room.inbox()) == 4
    assert len(servers.sent) == 2
    assert set(servers.imap) == {'CAPABILITY', 'LOGIN', 'EXAMINE', 'SEARCH', 'size', 'peek', 'LOGOUT'}
    assert SECRET not in str(capsys.readouterr())


@pytest.mark.parametrize('stage', ['greeting', 'EHLO', 'AUTH', 'MAIL', 'RCPT', 'DATA', 'final'])
def test_disconnect_submission(servers, stage):
    servers.drop = stage
    with closing(mail.room()) as room:
        row = queue(room)
        assert exchange.run(room) == 1
        failed = room.copy(row['copy_id'])
        if stage == 'final':
            assert mail.standing(room, failed) == 'May have been sent'
            assert not room.retry(failed['copy_id'])
        else:
            assert failed['state'] == 'waiting'
    servers.drop = ''
    assert cli.main(['mail', 'internet']) == 0
    assert servers.sent == [row['raw']]


@pytest.mark.parametrize('stage', ['hello', 'CAPABILITY', 'LOGIN', 'EXAMINE', 'SEARCH', 'size', 'peek', 'literal'])
def test_disconnect_collection(servers, stage):
    servers.inbox[9] = letter()
    servers.drop = stage
    assert cli.main(['mail', 'internet']) == 1
    servers.drop = ''
    assert cli.main(['mail', 'internet']) == 0
    with closing(mail.room()) as room:
        assert len(room.inbox()) == 1


def test_refusal_and_tls(servers, capsys, monkeypatch):
    servers.refuse = True
    with closing(mail.room()) as room:
        queue(room)
        assert exchange.run(room) == 1
        assert room.outbox()[0]['state'] == 'waiting'
        log = str(capsys.readouterr())
        assert SECRET not in log and 'SMTP login failed' in log and 'IMAP login failed' in log
        servers.refuse = False
        servers.reject = True
        assert exchange.run(room) == 1
        assert room.outbox()[0]['state'] == 'refused'
        monkeypatch.delenv('SSL_CERT_FILE')
        assert exchange.run(room, check=True) == 1
        log = str(capsys.readouterr())
        assert 'SMTP TLS failed' in log and 'IMAP TLS failed' in log
    assert not servers.sent


def test_setup_and_password_file(servers, tmp_path):
    path = operator.station_file()
    station = path.read_text()
    with pytest.raises(config.ConfigError, match='mail.internet'):
        config.Mail(email_via=['internet'])
    for bad in ('password = "invalid"', 'smtp_host = "bad host"', 'username = "bad\\nline"',
                'password_env = "bad name"', 'imap_port = true', 'address = "bad@a,b"'):
        field = bad.split()[0]
        text = '\n'.join(line for line in station.splitlines() if not line.startswith(field + ' ='))
        path.write_text(text + '\n' + bad)
        with pytest.raises(config.ConfigError, match='mail.internet') as error:
            config.load(path)
        assert 'invalid' not in str(error.value)
    path.write_text(station.replace('password_env = "TEST_MAIL_SECRET"', 'password_file = "test-secret"'))
    account = config.load(path).mail.internet
    with pytest.raises(ValueError, match='unavailable'):
        exchange.password(account)
    (tmp_path / 'test-secret').write_text(SECRET + '\n')
    assert exchange.password(account) == SECRET
    with pytest.raises(config.ConfigError):
        replace(account, password_env='TEST_MAIL_SECRET')


def test_offline_uses_one_service(servers):
    with closing(mail.room()) as room:
        room.mail = replace(room.mail, email_via=['internet', 'wl'])
        queued = queue(room)
        large = queue(room, 'x' * 9000)
        attached = queue(room, files=[('map', 'text/plain', b'abc')])
        servers.drop = 'RCPT'
        assert exchange.run(room) == 1
        assert room.copy(large['copy_id'])['form'] == room.copy(attached['copy_id'])['form'] == 'internet'
        small = room.copy(queued['copy_id'])
        assert small['form'] == 'wl' and 'Queued for wl' in small['why']
        assert target(small) == FRIEND and 'Hello' in mail._contents(small)[0]
        servers.drop = ''
        assert exchange.run(room) == 0
        assert len(servers.sent) == 2 and queued['raw'] not in servers.sent
        assert room.copy(queued['copy_id'])['state'] == 'waiting'


def test_recover_after_dot_and_keep_reply_on_internet(servers):
    with closing(mail.room()) as room:
        row = queue(room)
        with room._change():
            room._claim([row], radio=None)
        room._progress(row['copy_id'], 'internet', row['size'])
    with closing(mail.room()) as room:
        assert room.outbox()[0]['state'] == 'unconfirmed'
        internet.receive(room, letter(), room._now())
        parent, = room.inbox()
        room.mail = replace(room.mail, email_via=['internet', 'wl'])
        mail.enqueue(room, {FRIEND: 'internet'}, {}, 'Re', 'Yes', [], [], parent=parent)
        servers.drop = 'MAIL'
        assert exchange.run(room) == 1
        assert {r['form'] for r in room.outbox()} == {'internet'}
        assert not servers.sent
        servers.drop = ''
        assert exchange.run(room) == 0
        assert len(servers.sent) == 1 and row['raw'] not in servers.sent


def test_carried_mail(servers):
    with closing(mail.room()) as room:
        source = parse('bbs:K1XYZ')
        draft = Draft('text', 'board1', b'Hello\nBcc: stranger@example.test', source, 'callsign',
                      'Trip', room._now(), (FRIEND,))
        assert not room.file(draft, door='bbs').ok
        allowed = replace(room.mail, carry={'from': ['board'], 'to': ['email']})
        room.mail = allowed
        assert not room.file(replace(draft, subject='Trip\nBcc: stranger@example.test'), door='bbs').ok
        assert not room.file(replace(draft, to=(parse('bad,Jo@example.test'),)), door='bbs').ok
        assert room.file(draft, door='bbs').ok
        room.mail = replace(allowed, carry={})
        assert exchange.run(room) == 1 and not servers.sent
        room.mail = allowed
        assert exchange.run(room) == 0
        data, = servers.sent
        msg = internet.parse(data)
        assert str(msg['From']) == 'Camp <Operator@example.test>'
        assert not msg['Bcc'] and str(msg['To']) == 'Jo+camp@example.test' and len(servers.targets) == 1
        assert msg.get_content().startswith('From bbs:K1XYZ by way of N0TEST. Callsign not verified.')
        parent = str(msg['Message-ID'])
        servers.inbox = {1: letter('auto', parent, auto=True), 2: letter('reply', parent),
                         3: letter('file', parent, files=True),
                         4: letter('wrong', parent).replace(b'Jo+camp', b'other')}
        assert exchange.run(room) == 0
        assert len([r for r in room.inbox() if r['form'] == 'internet']) == 3
        assert len(servers.sent) == 1
        back, = [r for r in room.outbox() if r['reference'] and target(r) == source]
        assert 'Ready!' in mail._contents(back)[0]
        assert exchange.run(room) == 0 and len(servers.sent) == 1


def test_submission_requires_starttls(servers, monkeypatch):
    servers.upgrade = True
    connect = smtplib.SMTP._get_socket

    def loopback(client, host, port, timeout):
        assert host == '127.0.0.1' and port == 587
        return connect(client, host, servers.smtp_port, timeout)

    monkeypatch.setattr(smtplib.SMTP, '_get_socket', loopback)
    with closing(mail.room()) as room:
        room.mail = replace(room.mail, internet=replace(room.mail.internet, smtp_port=587))
        row = queue(room)
        assert exchange.run(room) == 0
        assert servers.sent == [row['raw']]
        servers.upgrade = False
        servers.smtp.clear()
        queue(room)
        assert exchange.run(room) == 1
        assert 'AUTH' not in servers.smtp and len(servers.sent) == 1


def test_plan_changes_before_claim_and_preserves_attempt(servers):
    from hfmodem.mailroom import evidence
    with closing(mail.room()) as room:
        mail.enqueue(room, {FRIEND: 'internet'}, {}, 'News', 'Hi', [], [])
        assert not room._rows('SELECT * FROM rendering')
        first, = room.outbox()
        assert first['form'] == 'internet'
        room.mail = replace(room.mail, email_via=['wl', 'internet'])
        second, = room.outbox()
        assert second['copy_id'] == first['copy_id'] and target(second) == FRIEND
        assert second['form'] == 'wl'
        assert not room._claim([first])
        item, = room._claim([second])
        room.settle(item.copy_id, 'taken', kind='gateway')
        saved, = room.attempts(item.copy_id)
        assert (saved['proof'], saved['delivery'], saved['sent_as']) == ('operator', 'gateway', 'N0TEST@winlink.org')
        assert evidence.summary(room, room.copy(item.copy_id))[1] == 'Accepted by gateway'


@pytest.mark.parametrize('radio_first', [True, False])
def test_same_office_id_both_doors(servers, radio_first):
    from hfmodem.radiopost.message import Message
    with closing(mail.room()) as room:
        room.mail = replace(room.mail, internet=replace(room.mail.internet, address='operator@example.test'))
        msg = Message.compose('jo@example.test', ['operator@example.test'], 'Rain', 'News')
        raw = letter(msg.id).replace(b'Jo+camp', b'jo')
        if radio_first:
            room.receive(msg.content_id, msg.air(), None)
            assert not internet.receive(room, raw, room._now())
        else:
            assert internet.receive(room, raw, room._now())
            room.receive(msg.content_id, msg.air(), None)
        assert len(room.inbox()) == 1 and room.received_air(msg.content_id) == msg.air()
        assert len(room.headers()) == 1
        assert room.inbox()[0]['form'] == ('rp' if radio_first else 'internet')


def test_relay_requires_own_server_and_matching_domain(servers):
    with closing(mail.room()) as room:
        room.mail = replace(room.mail, internet=replace(room.mail.internet, authserv_id='mx.test'),
                            country='US', carry={'from': ['wl:W1ABC'], 'to': ['email']})
        from hfmodem.mailroom.room import winlink
        from hfmodem.winlink.message import compose
        source = parse('wl:W1ABC')
        assert room.file(winlink(compose(source.name, 'Jo+camp@example.test', 'News', 'Hi')), door='wl').ok
        sent, = room.outbox()
        assert internet.parse(sent['raw'])['Auto-Submitted'] == 'auto-generated'
        for n, result in enumerate(['other; dmarc=pass header.from=example.test',
                                    'mx.test; dmarc=pass header.from=other.test',
                                    'mx.test; dmarc=fail header.from=example.test',
                                    'mx.test; dmarc=pass header.from=example.test']):
            raw = f'Authentication-Results: {result}\r\n'.encode() + letter(str(n), sent['native'])
            assert internet.receive(room, raw, room._now())
        assert len(room.inbox()) == 3
        back, = [r for r in room.outbox() if target(r) == source]
        assert back['proof'] == 'dmarc'
