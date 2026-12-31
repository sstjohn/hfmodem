# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import http.client
import json
import secrets
import smtplib
import sqlite3
import threading

import pytest

from hfmodem.radiopost.identity import DeviceKey, statement
from hfmodem.radiopost.message import Message
from hfmodem.radiopost.store import Store
from hfmodem.rpoffice import accounts, held, inbound, mail, network, transport
from hfmodem.rpoffice.common import DAY, MAX_AIR, dump, encode, verify_jws
from hfmodem.rpoffice.server import Server
from .test_office import API, NOW, api, enroll, gateway, login, office as office_fixture
from .test_office_network import pair

office = office_fixture
USER = 'k1abc@example.org'
PEER = 'hill.example'


@pytest.fixture
def client(office, tmp_path):
    store = Store(tmp_path / 'client', clock=office.clock)
    store.token = enroll(office, store, 'K1ABC')
    yield store
    store.close()


@pytest.fixture
def gw(office, tmp_path):
    store = Store(tmp_path / 'operator', clock=office.clock)
    token = gateway(office, enroll(office, store, 'W2XYZ'))
    store.close()
    return token


def proof(client, messages=()):
    signed = statement(USER, 'K1ABC', 'W2XYZ-1', [m.content_id for m in messages],
                       nonce=secrets.token_bytes(8), time=NOW)
    return dict(statement=encode(signed), signature=encode(client.device.sign_statement(signed)),
                credential=encode(client.credential.raw), started=NOW, gateway_session='0123456789abcdef')


def letter(n=0, date=NOW):
    return Message.compose('a@b.example', [USER], f'Mail {n}', 'Hello', date=date)


def test_public_limits(office, gw):
    large = dict(messages=[], padding='a' * 65536)
    for path in ('/enroll', '/auth/token', '/relayed'):
        api(office, path, large, 'invalid', 413)
    api(office, '/relayed', large, gw)
    api(office, '/enroll', dict(grant=encode(bytes(8193)), device=encode(bytes(32)), signature=''), status=413)
    nonce = api(office, '/auth/challenge', {})['nonce']
    api(office, '/auth/token', dict(credential=encode(bytes(4097)), nonce=nonce, signature=''), status=413)


def test_upload_refused_before_read(office):
    with Server(office, port=0) as server:
        thread = threading.Thread(target=server.handle_request)
        thread.start()
        conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=2)
        try:
            conn.request('POST', '/rp/v1/enroll', headers={'Content-Length': '1000000'})
            response = conn.getresponse()
            assert response.status == 413 and int(response.headers['Retry-After']) > 0
        finally:
            conn.close()
            thread.join(3)


def test_pending_limits(office, monkeypatch):
    def apply(key, n, status):
        addr = f'a{n}@example.org'
        sig = key.sign(f'RadioPost-api-apply-v1\0{addr}\nK1ABC\n{API}'.encode())
        api(office, '/applications', dict(address=addr, operator='K1ABC', name='Alex', contact='a@b.example',
                                         device=encode(key.public), signature=encode(sig)), status=status)

    monkeypatch.setattr(accounts, 'MAX_PENDING', 4, raising=False)
    key = DeviceKey(secrets.token_bytes(32))
    for i in range(3):
        apply(key, i, 202)
    apply(key, 3, 429)
    apply(DeviceKey(secrets.token_bytes(32)), 4, 202)
    apply(DeviceKey(secrets.token_bytes(32)), 5, 429)


def test_waiting_and_poll_use_filed_headers(office, client, gw, monkeypatch):
    api(office, '/settings', dict(usual_gateways=['W2XYZ-1']), client.token, 204, 'PUT')
    with office.transaction() as tx:
        mail.deliver(tx, USER, letter())
    monkeypatch.setattr(mail, 'open_air', lambda _: pytest.fail('inflated waiting mail'))
    with office.transaction() as tx:
        assert mail.waiting(tx, USER)[0]['id'] == letter().id
    assert api(office, '/copies', token=gw)['items'][0]['subject'] == 'Mail 0'


def test_radio_expansion(office, client, gw):
    msg = Message.compose(USER, [USER], 'Long', 'x' * (MAX_AIR * 4), date=NOW)
    session = api(office, '/sessions', proof(client, [msg]), gw, 201)['session']
    result = api(office, f'/sessions/{session}/messages', dict(messages=[dict(id=msg.id, air=encode(msg.air()))]), gw)
    assert result['results'][0]['name'] == 'too-large'


def test_gateway_owner(office, client, tmp_path):
    pair(office, tmp_path)
    key = DeviceKey(secrets.token_bytes(32))

    def register(station):
        sig = key.sign(b'RadioPost-api-gateway-v1\0' + (station + API).encode())
        api(office, '/gateways', dict(record=dict(operator='K1ABC', callsign=station),
                                       device=encode(key.public), signature=encode(sig)), client.token, 403)
    register('N0ABC-2')
    with office.transaction() as tx:
        peer = json.loads(tx.one('select data from peers')[0])
        peer['gateways'] = [dict(callsign='K1ABC-1')]
        tx.sql('update peers set data=?', dump(peer))
    register('K1ABC-1')


def test_key_overlap(office, client):
    with office.transaction() as tx:
        old = tx.key().public
        tx.rotate()
    info = verify_jws(api(office, '/info'), [old])
    assert len(info['keys']) == 2
    for delta in (21599, 21600):
        office.clock = lambda: NOW + delta
        with office.transaction() as tx:
            kid = info['keys'][int(delta == 21600)]['kid']
            assert tx.config['kid'] == kid
            tx.issue(USER, 'K1ABC', client.device.public, 3)
            assert tx.one('select kid from credentials order by serial desc')[0] == kid
            assert (tx.key().public == old) == (delta < 21600)


@pytest.mark.parametrize('entry', ['"Smith, John"', '"a b"@example.org', 'b@münchen.de', 'b@x_y.com'])
def test_skip_bad_recipients(office, client, entry):
    raw = f'From: {USER}\r\nTo: {USER}\r\nCc: {entry}, valid@example.org\r\n\r\nHi'.encode()
    with office.transaction() as tx:
        msg, _ = inbound.convert(tx, inbound.parse(raw), MAX_AIR)
        assert msg.recipients == [USER, 'valid@example.org']


def test_expanded_email(office, client):
    raw = f'From: {USER}\r\nTo: {USER}\r\n\r\n'.encode() + (b'\xff' * 990 + b'\r\n') * 5800
    with office.transaction() as tx:
        assert inbound.receive(tx, raw, USER, [USER], login=USER) == inbound.LARGE
        assert not mail.waiting(tx, USER)


def test_bad_date_does_not_block_other_copies(office, client, tmp_path):
    other = pair(office, tmp_path)
    with office.transaction() as tx:
        tx.config['holder'] = PEER
        tx.save()
        held.choice(tx, USER, dict(on=True))
        mail.deliver(tx, USER, letter(date=2**50))
        mail.deliver(tx, USER, letter(1))
    with other.transaction() as tx:
        tx.config['room_mb'] = 50
        body = held.ask(tx, 'example.org')
    assert api(office, '/held-copies/fetch', body)['copies'][USER]


@pytest.mark.parametrize('field', ['pickups', 'local_pickups'])
def test_old_pickup(office, client, gw, field):
    office.clock = lambda: NOW + 1
    with office.transaction() as tx:
        mail.deliver(tx, USER, letter())
    report = dict(proof(client), **{field: [1 if field == 'pickups' else letter().id]})
    api(office, '/reports', dict(sessions=[report]), gw)
    with office.transaction() as tx:
        assert mail.waiting(tx, USER)


def test_cursor_ahead(office, client, gw):
    api(office, '/settings', dict(usual_gateways=['W2XYZ-1']), client.token, 204, 'PUT')
    with office.transaction() as tx:
        mail.deliver(tx, USER, letter())
    assert api(office, '/copies?after=c_99', token=gw)['items'][0]['id'] == letter().id


def test_preflight_without_write_lock(office, client, gw, monkeypatch):
    def check():
        with sqlite3.connect(office.file, timeout=0) as db:
            db.execute('begin immediate')

    verify, unpack = accounts.verifies, mail.radio_message

    def verify_outside(*args):
        check()
        return verify(*args)

    def unpack_outside(air):
        check()
        return unpack(air)

    monkeypatch.setattr(accounts, 'verifies', verify_outside)
    monkeypatch.setattr(mail, 'radio_message', unpack_outside)
    login(office, client.device, encode(client.credential.raw))
    msg = Message.compose(USER, [USER], 'Subject', 'Hello', date=NOW)
    session = api(office, '/sessions', proof(client, [msg]), gw, 201)['session']
    result = api(office, f'/sessions/{session}/messages', dict(messages=[dict(id=msg.id, air=encode(msg.air()))]), gw)
    assert result['results'][0]['status'] == 'accepted'


def test_peer_body_requires_a_valid_signature(office, tmp_path):
    from hfmodem.rpoffice.api import request
    from hfmodem.rpoffice.common import digest, jws

    other = pair(office, tmp_path)
    raw = dump(dict(messages=[], extra='x' * 65536)).encode()
    with other.transaction() as tx:
        auth = 'RadioPost-JWS ' + jws(tx.key(), dict(sha256=digest(raw).hex(), time=NOW))
    for body, header, status in [(raw, auth, 200), (raw, auth + '!', 413), (raw + b' ', auth, 422)]:
        assert request(office, 'POST', '/rp/v1/relayed', body, header)[0] == status


def test_connection_limit_and_upload_deadline(office, monkeypatch):
    from hfmodem.rpoffice import server

    monkeypatch.setattr(server, 'CONNECTIONS', 1)
    monkeypatch.setattr(server, 'UPLOAD_SECONDS', 1)
    with Server(office, port=0) as listener:
        thread = threading.Thread(target=listener.serve_forever)
        thread.start()
        slow, next_one = [http.client.HTTPConnection('127.0.0.1', listener.server_port, timeout=3) for _ in range(2)]
        try:
            slow.request('POST', '/rp/v1/enroll', headers={'Content-Length': '100', 'Content-Type': 'application/json'})
            next_one.request('GET', '/rp/v1/info')
            response = next_one.getresponse()
            assert response.status == 429 and response.headers['Retry-After']
            assert slow.getresponse().status == 400
        finally:
            slow.close()
            next_one.close()
            listener.shutdown()
            thread.join()


def test_notice_case(office, client):
    def refuse(*args):
        raise smtplib.SMTPRecipientsRefused({'a@b.example': (550, b'Unknown')})

    with office.transaction() as tx:
        msg = Message.compose(USER, ['a@b.example'], 'Question', 'Where?')
        mail.send(tx, Message.from_fields(msg.fields | {2: USER.upper()}))
    transport.flush(office, 1, refuse)
    with office.transaction() as tx:
        assert not tx.room.one('select 1 from outgoing')
        assert mail.waiting(tx, USER)[0]['subject'] == 'Not delivered: Question'


def test_peer_refusal_and_retry(office, client, monkeypatch):
    def reply(url, raw, headers):
        batch = json.loads(raw)['messages']
        if len(batch) == 50:
            return 200, dump(dict(results=[dict(id=first.id, status='refused', code=17)])).encode()
        assert [item['air'] for item in batch] == [encode(msg.air())]
        return 200, dump(dict(results=[dict(id=msg.id, status='refused', code=13)])).encode()

    with office.transaction() as tx:
        for n in range(51):
            msg = Message.compose(USER, ['a@hill.example'], f'Mail {n}', 'Hello')
            mail.send(tx, msg, dict(path=[]))
            if not n:
                first = msg
    monkeypatch.setattr(network, 'https', reply)
    network.send_peer(office, PEER, API)
    network.send_peer(office, PEER, API)
    with office.transaction() as tx:
        assert len(mail.waiting(tx, USER)) == 1
        retry = tx.room.one('select retry from outgoing where id=?', first.id)[0]
        assert retry > NOW
    office.clock = lambda: retry
    network.send_peer(office, PEER, API)
    with office.transaction() as tx:
        assert tx.room.one('select retry from outgoing where id=?', first.id)[0] - retry > retry - NOW
    office.clock = lambda: NOW + 8 * DAY
    network.send_peer(office, PEER, API)
    with office.transaction() as tx:
        assert not tx.room.one('select 1 from outgoing')
        assert len(mail.waiting(tx, USER)) == 51


def test_worker_recovers(office, monkeypatch, caplog):
    with office.transaction() as tx:
        network.configure(tx, dict(resolver='https://r.example', peers={PEER: {}}))
    calls = []

    def refresh(*args):
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError('busy')

    class Stop:
        passes = 0

        def is_set(self):
            return self.passes == 2

        def wait(self, seconds):
            self.passes += 1
            if self.passes == 1:
                with office.transaction() as tx:
                    assert network.health(tx)['last_good_pass'] is None

    monkeypatch.setattr(network, 'refresh', refresh)
    network.worker(office, Stop(), None)
    with office.transaction() as tx:
        assert network.health(tx)['last_good_pass'] == NOW
    assert len(calls) == 2 and 'OperationalError' in caplog.text


def test_failed_notice_leaves_queue(office, client, monkeypatch, caplog):
    with office.transaction() as tx:
        mail.send(tx, Message.compose(USER, ['a@b.example'], 'Question', 'Where?'))

    def refuse(*args):
        raise smtplib.SMTPDataError(550, b'Unknown')

    def unavailable(*args):
        raise ValueError('No notice')

    monkeypatch.setattr(inbound, 'bounce', unavailable)
    transport.flush(office, 1, refuse)
    with office.transaction() as tx:
        assert not tx.room.one('select 1 from outgoing')
    assert 'delivery notice' in caplog.text


def test_preflight_detects_revocation(office, client, monkeypatch):
    verify = accounts.authorize

    def revoke_after_check(*args):
        cred = verify(*args)
        with office.transaction() as tx:
            tx.revoke('serial=?', cred.serial)
        return cred

    monkeypatch.setattr(accounts, 'authorize', revoke_after_check)
    api(office, '/settings', dict(attach_bytes=100), client.token, 429, 'PUT')
    with office.transaction() as tx:
        assert tx.account(USER)['settings'] == '{}'


def test_challenge_limit_expires(office):
    with office.transaction() as tx:
        tx.db.executemany('insert into nonces values(?,?)', [(i.to_bytes(32), NOW + 1) for i in range(4096)])
    api(office, '/auth/challenge', {}, status=429)
    office.clock = lambda: NOW + 1
    api(office, '/auth/challenge', {})


def test_rotate_prints_takeover_time(office, capsys):
    from consolelib.radiopost import run
    assert run(['office', 'rotate', str(office.root)]) == 0
    assert 'New key signs from ' in capsys.readouterr().out
