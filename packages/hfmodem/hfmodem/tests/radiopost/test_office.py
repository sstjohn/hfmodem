# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import closing
import http.client
import json
import secrets
import threading

import pytest

from hfmodem.radiopost import signing, wire
from hfmodem.radiopost.identity import DeviceKey, statement
from hfmodem.radiopost.message import Message, id_bytes, id_text
from hfmodem.radiopost.session import Caller
from hfmodem.radiopost.store import Store
from hfmodem.radiopost.wire import Pdu
from hfmodem.rpoffice import accounts
from hfmodem.rpoffice.api import request
from hfmodem.rpoffice.common import decode, dump, encode, verify_jws
from hfmodem.rpoffice.server import Server
from hfmodem.rpoffice.store import Office
from .vectors import load

API = 'https://example.org/rp/v1'
NOW = 1794494400


@pytest.fixture
def office(tmp_path):
    return Office.setup(tmp_path / 'office', 'example.org', 'W2XYZ', clock=lambda: NOW)


def api(office, path, body=None, token='', status=200, method=None):
    raw = dump(body).encode() if body is not None else b''
    method = method or ('POST' if body is not None else 'GET')
    got, data = request(office, method, '/rp/v1' + path, raw, 'Bearer ' + token)
    if got != status:
        pytest.fail(f'{method} {path} gave {got} instead of {status}')
    return data


def login(office, key, credential, status=200):
    nonce = api(office, '/auth/challenge', {})['nonce']
    sig = key.sign(b'RadioPost-api-login-v1\0' + decode(nonce) + API.encode())
    return api(office, '/auth/token', dict(credential=credential, nonce=nonce, signature=encode(sig)), status=status)


def enroll(office, client, call):
    addr = call.lower() + '@example.org'
    with office.transaction() as tx:
        code = accounts.make_code(tx, dict(address=addr, operator=call, operates=True))['code']
    sig = client.device.sign(b'RadioPost-api-enroll-v1\0' + (code + API).encode())
    body = dict(address=addr, operator=call, code=code, device=encode(client.device.public), signature=encode(sig))
    api(office, '/enroll', dict(body, operator='K3BAD'), status=403)
    raw = api(office, '/enroll', body)['credential']
    api(office, '/enroll', body, status=403)
    client.keep_credential(decode(raw))
    return login(office, client.device, raw)['token']


def gateway(office, token):
    key = DeviceKey(secrets.token_bytes(32))
    sig = key.sign(b'RadioPost-api-gateway-v1\0W2XYZ-1' + API.encode())
    record = dict(operator='W2XYZ', callsign='W2XYZ-1', channels=[],
                  copies=dict(days=7, users=5, max_air_bytes=16384))
    cred = api(office, '/gateways', dict(record=record, device=encode(key.public), signature=encode(sig)),
               token, 201)['credential']
    return login(office, key, cred)['token']


def frames(raw):
    stream = wire.Frames()
    stream.feed(raw)
    while data := stream.next():
        yield wire.decode(data)


def exchange(office, token, client):
    caller = Caller(client, 'W2XYZ-1', direct=False, clock=office.clock)
    (kind, hello), = frames(caller.start())
    assert kind == Pdu.HELLO
    signed = statement(hello.address, hello.operator, hello.gateway, [r[0] for r in hello.offers],
                       nonce=hello.nonce, time=hello.time)
    sid = secrets.token_bytes(8)
    body = dict(statement=encode(signed), signature=encode(hello.signature), credential=encode(hello.credential),
                started=hello.time, gateway_session=sid.hex())
    opened = api(office, '/sessions', body, token, 201)
    assert api(office, '/sessions', body, token, 422)['name'] == 'time-skew'
    path = '/sessions/' + opened['session']
    waiting = [[r['serial'], id_bytes(r['id']), r['from'], r['subject'], r['size'], r['priority'], 0]
               for r in opened['waiting']]
    answer = wire.encode(Pdu.WELCOME, version=1, status=wire.READY, session=sid, online=True, cached=False,
                         time=hello.time, more=0, waiting=waiting, decline=[],
                         accept=[[id_bytes(i['id']), i['offset']] for i in opened['accept']])
    for serial, mid, *_ in waiting:
        air = decode(api(office, f'{path}/messages/{serial}', token=token)['air'])
        answer += wire.encode(Pdu.MSG, serial=serial, id=mid, total=len(air), offset=0, data=air)
    for kind, pdu in frames(caller.feed(answer + wire.encode(Pdu.DONE))):
        if kind == Pdu.MSG:
            sent = dict(id=id_text(pdu.id), air=encode(pdu.data))
            result = api(office, path + '/messages', dict(messages=[sent, sent]), token)
            assert [r['status'] for r in result['results']] == ['accepted', 'duplicate']
            caller.feed(wire.encode(Pdu.RECEIPT, complete=[pdu.id]))
        if kind == Pdu.RECEIPT and pdu.complete:
            serials = [r[0] for r in waiting if r[1] in pdu.complete]
            api(office, path + '/pickups', dict(serials=serials + [999]), token, 404)
            api(office, path + '/pickups', dict(serials=serials), token, 204)
    assert caller.done and not caller.failure
    api(office, path, token=token, method='DELETE', status=204)
    return caller


def test_life(office, tmp_path):
    a, b = (Store(tmp_path / n, clock=office.clock) for n in ('a', 'b'))
    admin = enroll(office, a, 'W2XYZ')
    user = enroll(office, b, 'K1ABC')
    gw = gateway(office, admin)
    api(office, '/settings', dict(usual_gateways=['W2XYZ-1']), user, 204, 'PUT')
    msg = Message.compose(a.credential.address, [b.credential.address], 'Hello', 'Checking in.')
    a.queue(msg)
    assert exchange(office, gw, a).sent == [msg]
    copies = api(office, '/copies', token=gw)
    assert copies['items'][0]['id'] == msg.id
    api(office, '/copies/ack', dict(cursor=copies['cursor']), gw, 204)
    assert exchange(office, gw, b).received == [msg]
    assert api(office, '/copies', token=gw)['items'] == [dict(kind='drop', address=b.credential.address, serial=1)]
    assert not exchange(office, gw, b).waiting
    api(office, '/credentials', {}, user)
    assert len(api(office, '/office/revoke', dict(device=encode(b.device.public)), admin)['revoked']) == 2
    api(office, '/settings', token=user, status=401)
    assert login(office, b.device, encode(b.credential.raw), 422)['name'] == 'credential-revoked'
    a.close()
    b.close()


def test_signed_gateway_mail(office, tmp_path):
    with closing(Store(tmp_path / 'user', clock=office.clock)) as user, \
            closing(Store(tmp_path / 'admin', clock=office.clock)) as admin:
        enroll(office, user, 'K1ABC')
        gw = gateway(office, enroll(office, admin, 'W2XYZ'))
        personal = DeviceKey(secrets.token_bytes(32))
        msg = signing.sign(Message.compose(user.credential.address, [admin.credential.address],
                                           'Net', 'At noon.'), personal)
        user.queue(msg)
        assert exchange(office, gw, user).sent == [msg]
        received, = exchange(office, gw, admin).received
        assert received == msg
        assert signing.status(received, {(msg.sender, personal.public): 0}).startswith('Signed by')


def test_rotation(office, tmp_path):
    client = Store(tmp_path / 'client')
    token = enroll(office, client, 'K1ABC')
    with office.transaction() as tx:
        tx.rotate(tx.config['kid'])
    api(office, '/settings', token=token, status=422)
    token = login(office, client.device, encode(client.credential.raw))
    assert token['renew_only']
    api(office, '/settings', token=token['token'], status=422)
    new = api(office, '/credentials', {}, token['token'])['credential']
    office.clock = lambda: NOW + 91 * 86400
    assert login(office, client.device, new)['renew_only']
    office.clock = lambda: NOW + 121 * 86400
    assert login(office, client.device, new, 422)['name'] == 'credential-expired'
    client.close()


def test_http(office):
    with pytest.raises(ValueError):
        Server(office, '0.0.0.0', 0)
    with Server(office, port=0) as server:
        thread = threading.Thread(target=server.handle_request)
        thread.start()
        client = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
        client.request('GET', '/rp/v1/info')
        response = client.getresponse()
        assert response.status == 200 and response.headers['Content-Type'] == 'application/jose'
        with office.transaction() as tx:
            assert verify_jws(response.read().decode(), [tx.key().public])['domains'] == [tx.domain]
        client.close()
        thread.join(5)


def test_templates(office):
    for template in load('forms')['templates']:
        path = '/forms/' + template['fingerprint_hex']
        assert decode(api(office, path)['template']).hex() == template['canonical_hex']


def test_operator_cli(tmp_path, capsys):
    from consolelib.radiopost import run
    def invoke(operation, *args):
        return run(['office', operation, str(tmp_path / 'office'), *args])

    for command in (['setup', 'example.org', 'W2XYZ'], ['dns'], ['rotate']):
        assert invoke(*command) == 0
        assert '_radiopost.example.org.' in capsys.readouterr().out
    invoke('code', 'k1abc@example.org', 'K1ABC')
    assert len(capsys.readouterr().out.strip()) == 9
    invoke('status')
    assert json.loads(capsys.readouterr().out)['codes'] == 1
    invoke('accounts')
    assert json.loads(capsys.readouterr().out)['accounts'][0]['address'] == 'k1abc@example.org'


def test_https(office, tmp_path):
    from datetime import datetime, timedelta, timezone
    from ipaddress import ip_address
    import ssl
    from cryptography import x509
    from cryptography.hazmat.primitives.asymmetric import ed25519
    from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat

    key = ed25519.Ed25519PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, 'localhost')])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(1).not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(hours=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip_address('127.0.0.1'))]), critical=False)
            .sign(key, None))
    pem, private = tmp_path / 'cert.pem', tmp_path / 'local.key'
    pem.write_bytes(cert.public_bytes(Encoding.PEM))
    private.touch(mode=0o600)
    private.write_bytes(key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    with Server(office, port=0, cert=pem, key=private) as server:
        context = ssl.create_default_context(cafile=str(pem))
        client = http.client.HTTPSConnection('127.0.0.1', server.server_port, timeout=5, context=context)
        server.timeout = 5
        thread = threading.Thread(target=server.handle_request)
        thread.start()
        client.request('POST', '/rp/v1/auth/challenge')
        response = client.getresponse()
        assert response.status == 200
        assert len(decode(json.loads(response.read())['nonce'])) == 32
        client.close()
        thread.join(5)
