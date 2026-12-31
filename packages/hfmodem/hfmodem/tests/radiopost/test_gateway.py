# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from datetime import datetime, timedelta, timezone
import ipaddress
import os
import ssl
import threading
from types import SimpleNamespace

import pytest

from hfmodem.radiopost import wire
from hfmodem.radiopost.errors import Code, RadioPostError
from hfmodem.radiopost.identity import Credential, DeviceKey, OfficeKey
from hfmodem.radiopost.message import Message, id_text
from hfmodem.radiopost.session import Caller
from hfmodem.radiopost.store import Store
from hfmodem.radiopost.wire import Pdu
from hfmodem.rpoffice.answering import GatewaySession, listing
from hfmodem.rpoffice.common import encode
from hfmodem.rpoffice.gateway import Gateway, register
from hfmodem.rpoffice.server import Server
from hfmodem.rpoffice.spool import Spool
from hfmodem.rpoffice.store import Office
from hfmodem.tests.station.test_listener import listener as listener
from . import test_office as office_api
from .vectors import CREDENTIALS, drawing, load, office_keys, seed


def certificate(path):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, 'localhost')])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(1).not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]), False)
            .sign(key, hashes.SHA256()))
    pem = serialization.Encoding.PEM
    private = path / 'key.pem'
    private.touch(mode=0o600)
    private.write_bytes(key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    chain = path / 'chain.pem'
    chain.write_bytes(cert.public_bytes(pem))
    return chain, private


@pytest.fixture
def network(tmp_path, monkeypatch):
    chain, private = certificate(tmp_path)
    env = SimpleNamespace(now=office_api.NOW, context=ssl.create_default_context(cafile=str(chain)))
    env.clock = lambda: env.now
    with Server(None, port=0, cert=chain, key=private) as server:
        url = f'https://127.0.0.1:{server.server_port}/rp/v1'
        monkeypatch.setattr(office_api, 'API', url)
        server.office = env.office = Office.setup(tmp_path / 'office', 'example.org', 'W2XYZ', url, clock=env.clock)
        thread = threading.Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        try:
            env.a, env.b = (Store(tmp_path / n, clock=env.clock) for n in ('a', 'b'))
            env.admin = office_api.enroll(env.office, env.a, 'W2XYZ')
            env.user = office_api.enroll(env.office, env.b, 'K1ABC')
            env.path = tmp_path / 'gateway.db'
            env.store = Spool(env.path, clock=env.clock)
            env.gateway = register(env.store, env.a, url, 'W2XYZ', 'US', context=env.context)
            for account in (env.a, env.b):
                for key in env.store.offices.keys['example.org'].values():
                    account.trust('example.org', key)
            yield env
        finally:
            server.shutdown()
            thread.join()
            for name in ('a', 'b', 'store'):
                if account := getattr(env, name, None):
                    account.close()


def restart(env):
    env.store.close()
    env.store = Spool(env.path, clock=env.clock)
    env.gateway = Gateway(env.store, context=env.context)


def test_registration(network):
    env = network
    env.gateway.refresh()
    old = env.store.credential
    env.gateway.channels(env.a, [dict(modem='ardop', mode='USB', dial_hz=7101000, bandwidth_hz=500)])
    restart(env)
    assert env.store.credential == old
    if os.name != 'nt':
        assert env.path.stat().st_mode & 0o077 == 0
    assert not env.gateway.poll()
    env.gateway.ask('PUT', 'status', dict(state='listening'))
    env.now = old.expires - 60
    env.gateway.poll()
    assert env.store.credential.expires > old.expires
    with pytest.raises(RadioPostError) as exc:
        Gateway(env.store).poll()
    assert exc.value.code == Code.POST_OFFICE_UNREACHABLE


def pair(env, who, **kwargs):
    caller = Caller(who, 'W2XYZ', direct=False, clock=env.clock, **kwargs)
    answer = GatewaySession(env.gateway, 'W2XYZ')
    answer.start()
    return caller, answer


def exchange(env, who, **kwargs):
    caller, answer = pair(env, who, **kwargs)
    out = caller.start()
    for _ in range(65):
        if not out:
            break
        out = caller.feed(answer.feed(out))
    answer.link_lost()
    assert caller.done and not caller.failure and not answer.failure
    return caller


def send(env, size=100):
    msg = Message.compose(env.a.credential.address, [env.b.credential.address], 'Message',
                          'Body', files=[('file', 'application/octet-stream', os.urandom(size))])
    env.a.queue(msg)
    return msg


def offline(*args, **kwargs):
    raise RadioPostError(Code.POST_OFFICE_UNREACHABLE)


def test_drops_and_replay(network):
    env = network
    msg = send(env, 6000)
    caller, ans = pair(env, env.a)
    hello = caller.start()
    upload = caller.feed(ans.feed(hello))
    ans.feed(upload[:2200])
    ans.link_lost()
    restart(env)
    caller, ans = pair(env, env.a)
    challenge = ans.feed(hello)
    assert next(office_api.frames(challenge))[1].status == wire.SIGN
    ans.link_lost()
    caller, ans = pair(env, env.a)
    welcome = ans.feed(caller.start())
    assert next(office_api.frames(welcome))[1].accept == [[msg.content_id, 1920]]
    receipt = ans.feed(caller.feed(welcome))
    assert next(office_api.frames(receipt))[1].complete == [msg.content_id]
    ans.link_lost()
    restart(env)
    assert exchange(env, env.a).sent == [msg]
    caller, ans = pair(env, env.b)
    caller.feed(ans.feed(caller.start())[:2200])
    ans.link_lost()
    caller, ans = pair(env, env.b)
    reply = ans.feed(caller.start())
    assert list(office_api.frames(reply))[1][1].offset == 1920
    pickup = caller.feed(reply)
    assert caller.received == [msg]
    ans.gateway.ask = offline
    ans.feed(pickup)
    restart(env)
    assert env.store.counts()['pending'] == 1
    env.gateway.replay()
    assert not exchange(env, env.b).waiting
    assert len(env.b.inbox()) == 1


def test_offline_copy_and_upload(network):
    env = network
    office_api.api(env.office, '/settings', dict(usual_gateways=['W2XYZ']), env.user, 204, 'PUT')
    first = send(env)
    exchange(env, env.a)
    assert env.gateway.poll()
    restart(env)
    env.gateway.ask = offline
    caller = exchange(env, env.b)
    assert caller.received == [first] and caller.waiting[0][-1] == 2 and not caller.online
    assert not exchange(env, env.b).waiting
    second = send(env)
    assert not exchange(env, env.a).sent and env.a.queued()
    assert not exchange(env, env.a).sent
    restart(env)
    env.gateway.replay()
    env.gateway.replay()
    probe = exchange(env, env.a)
    assert probe.online and not probe._offers and env.a.queued()
    assert exchange(env, env.a).sent == [second]
    assert exchange(env, env.b).received == [second]
    assert env.gateway.poll()
    assert not any(env.store.counts().values())


def test_refusal(network):
    env = network
    office_api.api(env.office, '/office/revoke', dict(device=encode(env.b.device.public)), env.admin)
    for cached in (False, True):
        if cached:
            env.gateway.refresh()
            env.gateway.ask = offline
        caller, answer = pair(env, env.b)
        assert next(office_api.frames(answer.feed(caller.start())))[1].code == Code.CREDENTIAL_REVOKED
    env.now = env.a.credential.expires + 1
    caller, answer = pair(env, env.a)
    assert next(office_api.frames(answer.feed(caller.start())))[1].code == Code.CREDENTIAL_EXPIRED


def test_radio_application(network):
    env = network
    env.gateway.owner = env.a
    queued = send(env)
    device = DeviceKey(os.urandom(32))
    signature = device.sign(b'RadioPost-apply-radio-v1\0k4app@example.org\nK4APP\nW2XYZ')
    common = dict(versions=[1, 1], gateway='W2XYZ', caller='K4APP')
    apply = wire.encode(Pdu.APPLY, **common, operator='K4APP', address='k4app@example.org',
                        device=device.public, signature=signature, name='Applicant')
    assert wire.opens_session(apply, applications=True)
    assert not wire.opens_session(apply)
    def reply(data):
        _, ans = pair(env, env.a)
        return next(office_api.frames(ans.feed(data)))
    kind, pending = reply(apply)
    assert kind == Pdu.APPLIED and pending.status == 0
    query = wire.encode(Pdu.APPLY, **common, application=pending.application)
    assert reply(query)[1].status == 0
    for _ in range(3):
        reply(apply)
    assert reply(apply)[1].code == Code.BUSY
    assert env.a.queued()[0].message == queued and not env.a.inbox()


def test_gateway_vectors(tmp_path):
    from .test_session import play
    from .vectors import air, message
    for scenario in [load('session-01'), *load('session-02')['sessions']]:
        rows = scenario['transmissions']
        hello = next(office_api.frames(bytes.fromhex(rows[0]['bytes_hex'])))[1]
        welcome = next(office_api.frames(bytes.fromhex(rows[1]['bytes_hex'])))[1]
        store = vector_store(tmp_path, hello.gateway, welcome.time)
        store.remember(Credential.parse(bytes.fromhex(CREDENTIALS['facundo']['credential_hex'])))
        waiting = {}
        for name in ('maria-419', 'eoc-420', 'maria-421'):
            serial = int(name.split('-')[1])
            msg = message(name)
            waiting[serial] = dict(serial=serial, id=msg.id, subject=msg.subject,
                                   size=len(air(name)), priority=0, third_party=name.startswith('maria'),
                                   air=encode(air(name)), **{'from': msg.sender})
        def ask(method, path, body=None):
            if path == 'sessions':
                return dict(session='s_vector', more=0, waiting=[r for n, r in waiting.items() if n > hello.cursor],
                            accept=[dict(id=id_text(i), offset=0) for i, _, _ in hello.offers])
            if path.endswith('/messages'):
                return dict(results=[dict(id=m['id'], status='accepted') for m in body['messages']])
            if method == 'GET':
                return waiting[int(path.split('/')[-1])]
        gateway = SimpleNamespace(store=store, settings=dict(country='US'), ask=ask)
        answer = GatewaySession(gateway, hello.gateway, random=drawing(welcome.session.hex()))
        assert play(answer, rows, 'gateway') == b''
        answer.link_lost()
        store.close()


def vector_store(tmp_path, station, now):
    store = Spool(tmp_path / station, clock=lambda: now)
    row = CREDENTIALS['gateway-' + station.lower()]
    store._set('device', seed(row['device']))
    store.keep_credential(bytes.fromhex(row['credential_hex']))
    for domain in ('radiopost.org', 'hampost.org'):
        for key in office_keys(domain):
            store.trust(domain, key)
    return store


def test_application_vectors(tmp_path):
    data = load('applications-radio')
    for i in range(0, 6, 2):
        first, last = [bytes.fromhex(p['frame_hex']) for p in data['pdus'][i:i+2]]
        fields = wire.decode(last[2:])[1]
        row, = [r for r in data['story'] if r.get('at') == fields.time - 1]
        store = vector_store(tmp_path, 'KK4ODA-1', fields.time)
        with store._change() as db:
            db.execute('delete from office_key where domain=?', ('radiopost.org',))
        for public in fields.keys:
            store.trust('radiopost.org', OfficeKey(public))
        def ask(method, path, body=None):
            assert method == row['request']['method']
            assert body == row['request'].get('body')
            return row['response']['body']
        gateway = SimpleNamespace(store=store, api=fields.api, settings=dict(domain='radiopost.org'), ask=ask)
        session = GatewaySession(gateway, 'KK4ODA-1')
        session.start()
        assert session.feed(first) == last
        store.close()


def test_listing_vectors():
    data = load('third-party')
    for row in data['listing_cases']:
        visible, count = listing(data['waiting'], 'US', row['operator'])
        assert count == row['held_back']
        assert [int(item['entry'][1:].split(',')[0]) for item in visible] == row['listed']


@pytest.mark.parametrize('mode', ['ardop', 'rpr'])
def test_listener_to_https(network, listener, mode):
    from dataclasses import replace
    import time
    from hfmodem.station.listener import Service
    from hfmodem.station.listener_radiopost import RadioPostAnswer
    from hfmodem.tests.station.test_listener_dispatch import connect

    env = network
    listener.mycall = 'W2XYZ'
    listener.table = {'W2XYZ': 'sense'}
    other = []
    for name in ('chat', 'bbs', 'mail'):
        listener.register(Service(name, other.append))
    written = []
    listener.hosts[mode] = replace(listener.hosts[mode], write=written.append)
    service = RadioPostAnswer(listener, env.store, gateway=lambda call: GatewaySession(env.gateway, call))

    def contact(store):
        link = connect(listener, mode, 'W2XYZ')
        caller = Caller(store, 'W2XYZ', direct=False, clock=env.clock)
        data = caller.start()
        end = time.monotonic() + 5
        while time.monotonic() < end:
            for off in range(0, len(data), 23):
                listener.receive(mode, 'data', data[off:off+23])
                listener.poll()
            if caller.done:
                break
            listener.poll()
            data = b''.join(caller.feed(packet) for packet in written)
            written.clear()
            time.sleep(.002)
        assert caller.done and not caller.failure and link.service == 'radiopost'
        assert not listener.answering()[mode]['last']
        listener.receive(mode, 'line', 'DISCONNECTED')
        listener.poll()
        return caller

    try:
        msg = send(env, 5000)
        assert contact(env.a).sent == [msg]
        personal_mail, reply = personal(env)
        assert contact(env.b).received == [msg, personal_mail]
        assert [r.message for r in env.a.inbox()] == [reply]
        assert not other
        for name, opening in [('chat', b'5 <AWQ>'), ('bbs', b'H\r'), ('mail', b'[Pat-0.16-B2FHM$]\r')]:
            link = connect(listener, mode, 'W2XYZ')
            listener.receive(mode, 'data', opening)
            assert other.pop() is link and link.service == name and link.called == service.call
            listener.receive(mode, 'line', 'DISCONNECTED')
            listener.poll()
    finally:
        service.close()
    assert not exchange(env, env.b).waiting


def test_waiting_pages_and_rules(network):
    from hfmodem.rpoffice.mail import deliver
    env = network
    with env.office.transaction() as tx:
        for i in range(85):
            msg = Message.compose(env.a.credential.address, [env.b.credential.address], 'x' * 51, str(i))
            deliver(tx, env.b.credential.address, msg, third=i == 2)
    caller = exchange(env, env.b, operator='F/K1ABC', auto=0)
    assert len(caller.waiting) == 84 and all(len(r[3]) == 40 for r in caller.waiting)
    assert any('held back' in line for line in caller.log_lines)
    target = caller.waiting[-1][1]
    assert exchange(env, env.b, auto=0, want=[target]).received[0].body == '84'


def test_queue_if_post_reply_lost(network):
    env = network
    msg = send(env)
    request = env.gateway.ask
    def lose(method, path, body=None):
        result = request(method, path, body)
        if path.endswith('/messages'):
            offline()
        return result
    env.gateway.ask = lose
    assert not exchange(env, env.a).sent
    restart(env)
    env.gateway.replay()
    assert exchange(env, env.a).sent == [msg]
    assert exchange(env, env.b).received == [msg]
    assert not exchange(env, env.b).waiting


def test_queued_vectors(tmp_path):
    from .test_session import play
    data = load('queued')
    for index, case in enumerate(data['answer_cases']):
        store = Spool(tmp_path / str(index), clock=lambda: case['now'])
        queued = [dict(id=id_text(bytes.fromhex(mid))) for mid in case['queue_hex']]
        store.save('owner', dict(gateway_session='first', messages=queued, pickups=[]))
        for mid, at in case['passed_on'].items():
            store.clock = lambda: at
            store.finish('owner', 'second', passed=[dict(id=id_text(bytes.fromhex(mid)))])
        store.clock = lambda: case['now']
        held = bytes.fromhex(case['offer_hex']) in store.queued_here('owner')
        assert ('already-have' if held else 'accept') == case['expect']
        store.close()

    rows = data['session']['transmissions']
    hello = next(office_api.frames(bytes.fromhex(rows[0]['bytes_hex'])))[1]
    welcome = next(office_api.frames(bytes.fromhex(rows[1]['bytes_hex'])))[1]
    store = vector_store(tmp_path, hello.gateway, welcome.time)
    def ask(method, path, body=None):
        if path == 'sessions':
            return dict(session='s_again', more=0, waiting=[], accept=[],
                        decline=[dict(id=id_text(hello.offers[0][0]), code=14)])
    gateway = SimpleNamespace(store=store, settings=dict(country='US'), ask=ask)
    answer = GatewaySession(gateway, hello.gateway, random=drawing(welcome.session.hex()))
    assert play(answer, rows, 'gateway') == b''
    answer.link_lost()
    store.close()


def test_forms_and_held_files(network):
    from hfmodem.rpoffice.mail import deliver
    env = network
    a, b = env.a.credential.address, env.b.credential.address
    original = Message.compose(a, [b], 'Report', 'Good.')
    report = Message.from_fields(original.fields | {13: {1: b'12345678', 2: {1: 'open', 2: 17}}})
    env.a.queue(report)
    assert exchange(env, env.a).sent == [report]
    assert exchange(env, env.b).received == [report]
    ref = b'held'
    parent = Message.from_fields(original.fields | {11: 2, 12: [{1: 'test', 2: 'text/plain', 3: 4, 4: ref}]})
    with env.office.transaction() as tx:
        serial = deliver(tx, b, parent)
        tx.room.sql('insert into files values(?,?,?,?)', b, serial, ref, b'data')
    caller, answer = pair(env, env.b)
    reply = answer.feed(caller.start())
    assert next(office_api.frames(reply))[1].waiting[0][-1] == 1
    notice = answer.feed(wire.encode(Pdu.REQUEST, files=[[serial, ref]]))
    assert 'requested' in next(office_api.frames(notice))[1].text
    answer.feed(caller.feed(reply))
    answer.link_lost()
    assert exchange(env, env.b).received[0].files[0][3] == b'data'


def test_challenge_hash_miss_and_renewal(network):
    env = network
    env.now = env.b.credential.expires - 86400
    env.b.gateway_holds('W2XYZ', True)
    old = env.b.credential
    caller, answer = pair(env, env.b)
    caller.clock = lambda: env.now + 900
    data = caller.start()
    for expected in (wire.SEND_CREDENTIAL, wire.SIGN, wire.READY):
        reply = answer.feed(data)
        assert next(office_api.frames(reply))[1].status == expected
        data = caller.feed(reply)
    answer.feed(data)
    answer.link_lost()
    assert caller.done and env.b.credential.expires > old.expires


def test_no_ack_before_copy_commit(network):
    env = network
    office_api.api(env.office, '/settings', dict(usual_gateways=['W2XYZ']), env.user, 204, 'PUT')
    msg = send(env)
    exchange(env, env.a)
    request = env.gateway.ask
    def lose(method, path, body=None):
        if path == 'copies/ack':
            offline()
        return request(method, path, body)
    env.gateway.ask = lose
    with pytest.raises(RadioPostError):
        env.gateway.poll()
    restart(env)
    env.gateway.poll()
    assert [r['id'] for r in env.store.copies(env.b.credential.address)] == [msg.id]
    assert exchange(env, env.b).received == [msg]
    env.gateway.poll()
    assert not env.store.copies(env.b.credential.address)


@pytest.mark.parametrize('days_left', [29, -1])
def test_maintenance_renews_the_operator_without_a_caller(network, days_left):
    from hfmodem.rpoffice.gateway import Maintenance
    env = network
    old = env.a.credential
    env.now = old.expires - days_left * 86400
    upkeep = Maintenance(env.gateway, env.a, lambda line: None)
    upkeep.stop.wait = lambda seconds: upkeep.stop.set()
    upkeep.run()
    renewed = env.store.offices.verify(env.a.credential.raw, env.now)
    assert renewed.expires > old.expires and renewed.device == old.device and renewed.flags == old.flags
    assert env.store.credential.device != renewed.device and not upkeep.problems


def test_operator_renews_early_when_the_office_withdraws_its_key(network):
    env = network
    old = env.a.credential
    env.gateway.renew_operator(env.a)
    assert env.a.credential == old
    with env.office.transaction() as tx:
        tx.rotate(tx.config['kid'])
        env.store.trust(old.domain, OfficeKey(tx.key().public))
    env.store.revoke(old.domain, kid=old.kid)
    env.gateway.renew_operator(env.a)
    assert env.store.offices.verify(env.a.credential.raw, env.now).kid != old.kid


def test_maintenance_reports_failed_operator_renewal_and_keeps_serving(network):
    from hfmodem.rpoffice.gateway import Maintenance
    env = network
    old = env.a.credential
    env.now = old.expires - 86400
    with env.office.transaction() as tx:
        tx.revoke('serial=?', old.serial)
    lines = []
    upkeep = Maintenance(env.gateway, env.a, lines.append)
    upkeep.stop.wait = lambda seconds: upkeep.stop.set()
    upkeep.run()
    assert any('operator credential renewal failed' in line for line in lines)
    assert env.a.credential == old and env.gateway.reachable('example.org')
    assert exchange(env, env.b).online


def test_live_status_and_direct_calls(network, listener):
    from hfmodem.contact.chat_roam import builtin
    from hfmodem.rpoffice.gateway import Maintenance
    from hfmodem.station.listener_radiopost import RadioPostAnswer
    env = network
    listener.mycall = 'W2XYZ'
    listener.table = {'W2XYZ': 'sense', 'W2XYZ-5': 'radiopost'}
    listener.enter(builtin('varac40'))
    ready = threading.Event()
    upkeep = Maintenance(env.gateway, env.a, lambda line: ready.set())
    def service(**kwargs):
        return RadioPostAnswer(listener, env.store, gateway=lambda call: GatewaySession(env.gateway, call), **kwargs)
    gateway = service(maintenance=upkeep)
    try:
        assert listener.calls == ['W2XYZ']
        assert ready.wait(5)
        assert {c['modem'] for c in upkeep.state[1]} >= {'aether', 'vara-hf', 'ardop', 'ax25', 'rpr'}
        with env.office.transaction() as tx:
            assert '"listening"' in tx.one('select report from gateways')[0]
    finally:
        gateway.close()
    with env.office.transaction() as tx:
        assert '"stopped"' in tx.one('select report from gateways')[0]
    combined = service(direct=env.a)
    try:
        assert listener.calls == ['W2XYZ', 'W2XYZ-5']
        personal, _ = combined._session(SimpleNamespace(called='W2XYZ-5'))
        assert personal.store is env.a
    finally:
        combined.close()


def test_refused_offers_and_bad_openings(network):
    env = network
    message = send(env, 66000)
    caller = exchange(env, env.a)
    assert message in [row.message for row in env.a.queued()]
    assert any('too-large' in row for row in caller.log_lines)
    env.a.withdraw(message.content_id)
    env.a.queue(Message.compose(env.b.credential.address, [env.a.credential.address], 'Wrong sender', 'Body'))
    caller = exchange(env, env.a)
    assert not caller.sent and any('not-authorized' in row for row in caller.log_lines)
    caller, answer = pair(env, env.a)
    hello = next(office_api.frames(caller.start()))[1]
    for changes, code in [({'role': 1}, Code.REFUSED_BY_POLICY),
                          ({'role': 2}, Code.REFUSED_BY_POLICY),
                          ({'versions': [2, 2]}, Code.UNSUPPORTED_VERSION),
                          ({'gateway': 'W2XYZ-5'}, Code.NOT_AUTHORIZED),
                          ({'signature': bytes(64)}, Code.SIGNATURE_INVALID)]:
        _, answer = pair(env, env.a)
        response = answer.feed(wire.encode(Pdu.HELLO, **(vars(hello) | changes)))
        assert next(office_api.frames(response))[1].code == code
    _, answer = pair(env, env.a)
    apply = wire.encode(Pdu.APPLY, versions=[1, 1], gateway='W2XYZ', caller='K1ABC', device=bytes(32),
                        application=bytes(16))
    assert next(office_api.frames(answer.feed(apply)))[1].code == Code.MALFORMED


def test_crash_before_receipt(network):
    env = network
    msg = send(env)
    caller, answer = pair(env, env.a)
    upload = caller.feed(answer.feed(caller.start()))
    assert upload.endswith(wire.encode(Pdu.DONE))
    assert not answer.feed(upload[:-len(wire.encode(Pdu.DONE))])
    restart(env)
    assert env.store.counts()['pending'] == 1
    env.gateway.replay()
    assert exchange(env, env.a).sent == [msg]
    assert exchange(env, env.b).received == [msg]
    assert not exchange(env, env.b).waiting


def test_no_public_status_and_private_spool(network):
    env = network
    env.gateway.ask('PUT', 'status', dict(state='listening'))
    register(env.store, env.a, env.gateway.api, 'W2XYZ', status=False, context=env.context)
    with env.office.transaction() as tx:
        assert tx.one('select report from gateways')[0] is None
    if os.name != 'nt':
        env.path.chmod(0o644)
        with pytest.raises(ValueError, match='private'):
            Spool(env.path)
        env.path.chmod(0o600)

def test_deadline_stops_queued_download_at_frame_boundary(network, listener):
    from dataclasses import replace
    from hfmodem.station.listener_radiopost import RadioPostAnswer
    from hfmodem.tests.station.test_listener_dispatch import connect

    env = network
    msg = send(env, 40000)
    exchange(env, env.a)
    listener.mycall = 'W2XYZ'
    listener.table = {'W2XYZ': 'sense'}
    written = []
    listener.hosts['ardop'] = replace(listener.hosts['ardop'], write=written.append,
                                      drained=lambda: not written)
    now = 0
    service = RadioPostAnswer(listener, env.store, gateway=lambda call: GatewaySession(
        env.gateway, call, monotonic=lambda: now))
    try:
        connect(listener, 'ardop', 'W2XYZ')
        caller = Caller(env.b, 'W2XYZ', direct=False, auto=65536, clock=env.clock)
        listener.receive('ardop', 'data', caller.start())
        listener.poll()
        service.worker.submit(lambda: None).result(timeout=5)
        for _ in range(5):
            listener.poll()
            if written:
                assert not caller.feed(written.pop(0))
            if caller.arriving:
                break
        assert caller.arriving
        held = caller.arriving[1]
        now = 3600
        listener.poll()
        assert not written and listener.commands['ardop'][-1] == 'DISCONNECT'
    finally:
        service.close()
    caller, answer = pair(env, env.b)
    reply = answer.feed(caller.start())
    assert list(office_api.frames(reply))[1][1].offset == held
    answer.feed(caller.feed(reply))
    answer.link_lost()
    assert caller.received == [msg]

@pytest.mark.parametrize('status', [429, 500, 503, 507])
def test_office_failure_allows_offline_sign_in(network, monkeypatch, status):
    env = network
    response = SimpleNamespace(status=status, read=lambda n: b'', getheader=lambda name, default: default)
    conn = SimpleNamespace(request=lambda *a: None, getresponse=lambda: response, close=lambda: None)
    monkeypatch.setattr('hfmodem.rpoffice.gateway.HTTPSConnection', lambda *a, **kw: conn)
    msg = send(env)
    caller = exchange(env, env.a)
    assert not caller.online and not caller.sent
    assert env.store.queued_here(env.a.credential.address) == {msg.content_id}


def test_report_backoff_does_not_block_sign_in(network, monkeypatch):
    env = network
    env.gateway.poll()
    response = SimpleNamespace(status=429, read=lambda n: b'', getheader=lambda name, default: default)
    conn = SimpleNamespace(request=lambda *a: None, getresponse=lambda: response, close=lambda: None)
    with monkeypatch.context() as patch:
        patch.setattr('hfmodem.rpoffice.gateway.HTTPSConnection', lambda *a, **kw: conn)
        with pytest.raises(RadioPostError):
            env.gateway.ask('POST', 'reports', {})
    with pytest.raises(RadioPostError) as refused:
        env.gateway.ask('POST', 'reports', {})
    assert refused.value.code == Code.BUSY
    assert exchange(env, env.a).online


@pytest.mark.parametrize('failure', ['pickups', 'waiting', 'messages'])
def test_more_after_office_loss(network, failure):
    env = network
    office_api.api(env.office, '/settings', dict(usual_gateways=['W2XYZ']), env.user, 204, 'PUT')
    first, second = send(env), send(env)
    exchange(env, env.a)
    env.gateway.poll()
    ask = env.gateway.ask
    paths = []

    def interrupt(method, path, body=None):
        paths.append(path)
        if '/' + failure in path:
            offline()
        result = ask(method, path, body)
        if path == 'sessions':
            result.update(waiting=result['waiting'][:1], more=1)
        return result

    env.gateway.ask = interrupt
    caller = exchange(env, env.b)
    assert not any('None/' in p for p in paths)
    assert {msg.id for msg in caller.received} == {first.id, second.id}
    assert len(caller.waiting) == 2 and caller.waiting[-1][-1] == 2
    assert env.store.counts()['pending'] == 1
    restart(env)
    env.gateway.replay()
    assert not exchange(env, env.b).waiting

@pytest.mark.parametrize('kind', ['empty', 'refused'])
def test_offline_history_does_not_fill_queue(network, kind):
    env = network
    env.gateway.ask = offline
    owner = env.a.credential.address
    for i in range(256):
        record = dict(gateway_session=str(i), started=env.now, messages=[], pickups=[])
        if kind == 'refused':
            message = Message.compose(owner, [owner], 'Refused', '', files=[('f', 'application/octet-stream',
                                                                          os.urandom(12288))])
            record['messages'].append(dict(id=message.id, air=encode(message.air())))
        env.store.save(owner, record)
        if kind == 'refused':
            env.store.finish(owner, str(i), Code.REFUSED_BY_POLICY)
    assert env.store.capacity(owner) == 2 << 20
    msg = send(env)
    assert not exchange(env, env.a).online
    assert env.store.queued_here(owner) == {msg.content_id}


def test_unreported_and_refused_records_expire(network):
    env = network
    env.gateway.ask = offline
    msg = send(env)
    exchange(env, env.a)
    exchange(env, env.b)
    env.store.save('owner', dict(gateway_session='bad', started=env.now, messages=[], pickups=[1]))
    env.store.finish('owner', 'bad', Code.REFUSED_BY_POLICY)
    env.now += 30 * 86400 - 1
    restart(env)
    assert env.store.counts() == dict(pending=2, refused=1, copies=0, partials=0)
    assert env.store.queued_here(env.a.credential.address) == {msg.content_id}
    env.now += 1
    assert not env.store.pending()
    assert not any(env.store.counts().values())
    assert not env.store.queued_here(env.a.credential.address)
    assert env.a.queued()[0].id == msg.content_id

def test_upkeep_continues_after_bad_report_and_channel_update(network):
    from hfmodem.rpoffice.gateway import Maintenance
    env = network
    for sid in ('first', 'second'):
        env.store.save('owner', dict(gateway_session=sid, started=env.now, messages=[], pickups=[]))
    events, lines = [], []
    upkeep = Maintenance(env.gateway, env.a, lines.append)
    upkeep.update('listening', [dict(dial_hz=7101000)])
    upkeep.stop.wait = lambda seconds: upkeep.stop.set()

    def ask(method, path, body=None):
        if path == 'reports':
            sid = body['sessions'][0]['gateway_session']
            events.append(sid)
            if sid == 'first':
                raise RadioPostError(Code.INTERNAL, 'private text')
            return dict(sessions=[dict(results=[])])
        if path.startswith('copies?'):
            events.append('poll')
            return dict(cursor='c_0', items=[])
        if path == 'status':
            events.append(body['state'])

    def channels(*args):
        events.append('channels')
        raise ValueError('private text')

    env.gateway.ask, env.gateway.channels = ask, channels
    upkeep.run()
    assert events == ['first', 'second', 'poll', 'channels', 'listening', 'stopped']
    assert env.store.counts()['pending'] == 1
    log = ' '.join(lines).lower()
    assert 'report' in log and 'channel' in log and 'private' not in log


def copy_item(env, serial):
    msg = Message.compose(env.a.credential.address, [env.b.credential.address], 'private text', str(serial))
    return dict(kind='copy', address=env.b.credential.address, serial=serial, id=msg.id,
                size=len(msg.air()), air=encode(msg.air()), expires=env.now + 3600,
                priority=0, subject=msg.subject, third_party=False, **{'from': msg.sender})


def test_bad_copy_does_not_hide_valid_items(network):
    from hfmodem.rpoffice.gateway import Maintenance
    env = network
    lines, acks = [], []
    page = dict(cursor='c_5', items=[copy_item(env, 1), dict(kind='future'),
                                    dict(copy_item(env, 1), air='broken'), dict(kind='copy'),
                                    copy_item(env, 2)])

    def ask(method, path, body=None):
        if path.startswith('copies?'):
            return page
        if path == 'copies/ack':
            acks.append(body['cursor'])

    env.gateway.ask = ask
    upkeep = Maintenance(env.gateway, env.a, lines.append)
    upkeep.stop.wait = lambda seconds: upkeep.stop.set()
    upkeep.run()
    assert acks == ['c_5'] and env.store._get('cursor_copies') == 'c_5'
    assert [r['serial'] for r in env.store.copies(env.b.credential.address)] == [1, 2]
    log = ' '.join(lines).lower()
    assert 'skipped' in log and 'private' not in log


@pytest.mark.parametrize('reason', ['full', 'relay'])
def test_retryable_item_keeps_ack_behind_it(network, reason):
    env = network
    owner = env.b.credential.address
    if reason == 'full':
        with env.store._change() as db:
            db.executemany('insert into gateway_copy values(?,?,?,?)',
                           [(owner, n, env.now + 3600, '{}') for n in range(1, 513)])
        blocked = copy_item(env, 513)
    else:
        blocked = dict(kind='relay')
    other = dict(copy_item(env, 514), address=env.a.credential.address)
    page = dict(cursor='c_1', items=[blocked, other])
    acks = []

    def ask(method, path, body=None):
        if path == 'copies/ack':
            acks.append(body['cursor'])
        elif path.endswith('after=c_1'):
            return dict(cursor='c_1', items=[])
        else:
            return page

    env.gateway.ask = ask
    env.gateway.poll()
    assert not acks and not env.store._get('cursor_copies')
    assert env.store.copies(env.a.credential.address)[0]['serial'] == 514
    if reason == 'full':
        assert env.store.counts()['copies'] == 513
        with env.store._change() as db:
            db.execute('delete from gateway_copy where serial=1')
        env.gateway.poll()
        env.gateway.poll()
        assert acks == ['c_1']
        assert env.store._rows('select serial from gateway_copy where serial=513') == [(513,)]

def test_read_ahead_drop_survives_restart_without_ack(network):
    env = network
    item = copy_item(env, 1)
    first = dict(cursor='c_1', items=[dict(kind='forward'), item])
    second = dict(cursor='c_2', items=[dict(kind='drop', address=item['address'], serial=1),
                                       copy_item(env, 2)])

    def poll():
        def ask(method, path, body=None):
            assert method == 'GET'
            return second if path.endswith('after=c_1') else first
        env.gateway.ask = ask
        env.gateway.poll()
        return [r['serial'] for r in env.store.copies(item['address'])]

    assert poll() == [1]
    assert poll() == [2]
    restart(env)
    assert poll() == [2]
    assert not env.store._get('cursor_copies')


def test_report_failures_cannot_starve_the_next_batch(network):
    env = network
    for i in range(33):
        env.store.save('owner', dict(gateway_session=str(i), started=env.now, messages=[], pickups=[]))

    def ask(method, path, body):
        if body['sessions'][0]['gateway_session'] == '32':
            return dict(sessions=[dict(results=[])])
        return dict(sessions=[dict(code=int(Code.BUSY))])

    env.gateway.ask = ask
    with pytest.raises(RadioPostError):
        env.gateway.replay()
    env.gateway.replay()
    assert env.store.counts()['pending'] == 32

def test_copy_storage_failure_keeps_its_page_for_retry(network):
    env = network
    page = dict(cursor='c_3', items=[copy_item(env, serial) for serial in (1, 2, 3)])
    acks = []

    def ask(method, path, body=None):
        if method == 'GET':
            return page if path.endswith('after=') else dict(cursor='c_3', items=[])
        acks.append(body['cursor'])

    env.gateway.ask = ask
    with env.store._change() as db:
        db.execute("""create trigger room.blocked before insert on gateway_copy when new.serial=2
                      begin select raise(abort,'private text'); end""")
    env.gateway.poll()
    assert [r['serial'] for r in env.store.copies(env.b.credential.address)] == [1, 3]
    assert not acks and not env.store._get('cursor_copies')
    with env.store._change() as db:
        db.execute('drop trigger blocked')
    env.gateway.poll()
    env.gateway.poll()
    assert env.store.counts()['copies'] == 3 and acks == ['c_3']


def test_background_login_backoff_is_local_to_maintenance(network, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    env = network
    response = SimpleNamespace(status=429, getheader=lambda name, default: default)
    conn = SimpleNamespace(request=lambda *a: None, getresponse=lambda: response, close=lambda: None)
    with monkeypatch.context() as patch:
        patch.setattr('hfmodem.rpoffice.gateway.HTTPSConnection', lambda *a, **kw: conn)
        with ThreadPoolExecutor(max_workers=1) as worker, pytest.raises(RadioPostError) as error:
            worker.submit(env.gateway.poll).result(timeout=5)
        assert error.value.code == Code.BUSY
    assert exchange(env, env.a).online


def personal(env):
    env.gateway.owner = env.a
    incoming = Message.compose(env.b.credential.address, ['other@example.org'], 'From the caller', 'One',
                               cc=[env.a.credential.address.upper()])
    env.b.queue(incoming)
    return send(env), incoming


def test_operator_and_office_share_one_welcome(network):
    from hfmodem.rpoffice.mail import deliver, waiting
    env = network
    outgoing, incoming = personal(env)
    other = Message.compose(env.b.credential.address, ['other@example.org'], 'Office only', 'Two')
    env.b.queue(other)
    held = Message.compose('office@example.org', [env.b.credential.address], 'Office', 'Three')
    with env.office.transaction() as tx:
        deliver(tx, env.b.credential.address, held)
    caller, gateway = pair(env, env.b)
    caller.clock = lambda: env.now + 700
    challenge = gateway.feed(caller.start())
    assert next(office_api.frames(challenge))[1].status == wire.SIGN
    assert env.a.queued() and not env.a.inbox()
    ready = gateway.feed(caller.feed(challenge))
    welcome = next(office_api.frames(ready))[1]
    assert welcome.online and welcome.credential is welcome.signature is None
    assert [r[:2] for r in welcome.waiting] == [[1, held.content_id], [2, outgoing.content_id]]
    receipt = gateway.feed(caller.feed(ready))
    gateway.link_lost()
    assert not caller.feed(receipt) and caller.done and not caller.failure
    assert caller.received == [held, outgoing] and caller.sent == [incoming, other]
    assert not env.a.queued()
    row, = env.a.inbox()
    assert row.message == incoming
    assert env.a.proof(row.session) == env.b.proof(caller._session, 'mine')
    with env.office.transaction() as tx:
        assert not waiting(tx, env.a.credential.address) and not waiting(tx, env.b.credential.address)
        assert {r[0] for r in tx.room.sql('select id from sent')} == {outgoing.id, incoming.id, other.id}


@pytest.mark.parametrize('usual', [True, False])
def test_operator_offline_and_replay(network, usual):
    env = network
    outgoing, incoming = personal(env)
    copy = copy_item(env, 1)
    if usual:
        env.store.place(dict(items=[copy], cursor='c_1'))
        from hfmodem.rpoffice.mail import deliver
        with env.office.transaction() as tx:
            deliver(tx, env.b.credential.address, Message.compose(env.a.credential.address,
                    [env.b.credential.address], 'private text', '1'))
    env.gateway.ask = offline
    caller, answer = pair(env, env.b, auto=0, want=[outgoing.content_id])
    ready = answer.feed(caller.start())
    welcome = next(office_api.frames(ready))[1]
    assert not welcome.online and welcome.credential is welcome.signature is None
    if usual:
        assert [r[-1] for r in welcome.waiting] == [2, 4]
        assert welcome.waiting[1][:2] == [0, outgoing.content_id]
    else:
        assert not welcome.waiting
    reply = answer.feed(caller.feed(ready))
    if usual:
        msg, = [r for kind, r in office_api.frames(reply) if kind == Pdu.MSG]
        assert msg.serial is None and msg.id == outgoing.content_id
    answer.feed(caller.feed(reply))
    answer.link_lost()
    assert not caller.failure and caller.done and not caller.sent
    assert caller.received == ([outgoing] if usual else [])
    assert bool(env.a.queued()) == (not usual)
    assert [row.message for row in env.a.inbox()] == [incoming]
    assert env.b.deferred() and env.store.queued_here(env.a.credential.address) == {outgoing.content_id}
    restart(env)
    env.gateway.owner = env.a
    env.gateway.replay()
    assert not env.a.queued() and not env.a.deferred()
    assert (outgoing in exchange(env, env.b).received) == (not usual)
    assert exchange(env, env.b).sent == [incoming]
    assert not exchange(env, env.a).received and len(env.a.inbox()) == 1


def test_offline_receipt_only_clears_the_recipient_who_collected(network):
    env = network
    env.gateway.owner = env.a
    env.gateway.ask = offline
    env.store.place(dict(items=[copy_item(env, 1)], cursor='c_1'))
    other = 'other@example.org'
    msg = Message.compose(env.a.credential.address, [other], 'Copies', 'Test', cc=[env.b.credential.address])
    env.a.queue(msg)
    assert exchange(env, env.b, auto=0, want=[msg.content_id]).received == [msg]
    assert not env.a.queued(env.b.credential.address)
    assert env.a.queued(other)[0].id == msg.content_id and env.a.deferred()
    restart(env)
    env.gateway.owner = env.a
    env.gateway.replay()
    assert not env.a.queued() and not env.a.deferred()
    assert not exchange(env, env.b).received


def test_direct_receipt_lost_before_office_call(network):
    from hfmodem.radiopost.session import Answerer
    env = network
    env.gateway.owner = env.a
    msg = send(env)
    caller = Caller(env.b, 'W2XYZ-5', clock=env.clock)
    direct = Answerer(env.a, 'W2XYZ-5', clock=env.clock)
    direct.start()
    assert caller.feed(direct.feed(caller.start()))
    direct.link_lost()
    assert caller.received == [msg] and env.a.queued()
    row, = env.b.inbox()
    assert env.b.proof(row.session)
    assert not exchange(env, env.b).received and not env.a.queued()
    assert env.b.inbox() == [row] and not exchange(env, env.b).waiting


def test_operator_keeps_the_upload_before_done(network):
    env = network
    env.gateway.owner = env.a
    incoming = Message.compose(env.b.credential.address, [env.a.credential.address], 'Last byte', 'Test')
    env.b.queue(incoming)
    caller, answer = pair(env, env.b)
    data = caller.feed(answer.feed(caller.start()))
    assert data.endswith(wire.encode(Pdu.DONE))
    answer.feed(data[:-len(wire.encode(Pdu.DONE))])
    row, = env.a.inbox()
    assert row.message == incoming and env.a.proof(row.session) == env.b.proof(caller._session, 'mine')
    answer.link_lost()
    restart(env)
    env.gateway.owner = env.a
    assert exchange(env, env.b).sent == [incoming]
    assert len(env.a.inbox()) == 1


def test_operator_duplicate_before_and_after_restart(network):
    env = network
    outgoing, incoming = personal(env)
    env.a.receive(incoming.content_id, incoming.air(), env.a.begin_session('caller', 'N0CALL', env.now))
    env.a.mark_read(incoming.content_id)
    env.b.receive(outgoing.content_id, outgoing.air(), None)
    caller, answer = pair(env, env.b)
    upload = caller.feed(answer.feed(caller.start()))
    assert not caller.received
    assert answer.feed(upload)
    answer.link_lost()
    restart(env)
    env.gateway.owner = env.a
    again = exchange(env, env.b)
    assert not again.waiting and again.sent == [incoming]
    row, = env.a.inbox()
    assert row.read and env.a.proof(row.session) == env.b.proof(caller._session, 'mine')
    assert not env.a.queued() and len(env.b.inbox()) == 1


@pytest.mark.parametrize('first', ['office', 'owner'])
def test_operator_and_office_share_download_limit(network, monkeypatch, first):
    from hfmodem.rpoffice.mail import deliver
    env = network
    env.gateway.owner = env.a
    own = env.a.credential.address
    other = 'office@example.org'
    with env.office.transaction() as tx:
        for i in range(4):
            sender = own if first == 'owner' else other
            deliver(tx, env.b.credential.address, Message.compose(sender, [env.b.credential.address], str(i),
                    'Data', files=[('file', 'application/octet-stream', os.urandom(1024))]))
        if first == 'owner':
            deliver(tx, env.b.credential.address, Message.compose(other, [env.b.credential.address], 'Later', 'Two'))
        else:
            send(env, 1024)
    monkeypatch.setattr('hfmodem.rpoffice.answering.MAX_TRANSFER', 2600)
    first_call = exchange(env, env.b)
    assert {msg.sender for msg in first_call.received} == {own, other}
    assert sum(r[4] for r in first_call.waiting) <= 2600
    rest = exchange(env, env.b).received + exchange(env, env.b).received
    assert len({msg.id for msg in first_call.received + rest}) == 5


def test_operator_limits_and_caller_policy(network):
    from hfmodem.rpoffice.mail import deliver
    env = network
    env.gateway.owner = env.a
    large = send(env, 66000)
    other = Message.compose('someone@example.org', [env.b.credential.address], 'Bad sender', 'Test')
    env.a.queue(other)
    with env.office.transaction() as tx:
        deliver(tx, env.b.credential.address, other, third=True)
    small = send(env)
    caller = exchange(env, env.b, operator='F/K1ABC')
    assert caller.received == [small] and any('held back' in line for line in caller.log_lines)
    assert {item.id for item in env.a.queued()} == {large.content_id, other.content_id}


def test_operator_pages_only_as_far_as_the_duplicate_after_hangup(network):
    from hfmodem.rpoffice.mail import deliver, waiting
    env = network
    address = env.a.credential.address
    messages = [Message.compose(env.b.credential.address, [address], 'Mail', str(i)) for i in range(3)]
    with env.office.transaction() as tx:
        deliver(tx, address, messages[0])
    env.b.queue(messages[1])
    caller, answer = pair(env, env.b)
    assert answer.feed(caller.feed(answer.feed(caller.start())))
    answer.link_lost()
    with env.office.transaction() as tx:
        deliver(tx, address, messages[2])
    env.gateway.owner = env.a
    outgoing = send(env)
    ask = env.gateway.ask
    pages = []

    def paged(method, path, body=None):
        if '/waiting?' in path:
            pages.append(path)
            path = path.replace('limit=50', 'limit=1')
        reply = ask(method, path, body)
        if path == 'sessions' and len(reply['waiting']) > 1:
            return dict(reply, waiting=reply['waiting'][:1], more=len(reply['waiting']) - 1)
        return reply

    env.gateway.ask = paged
    caller, answer = pair(env, env.b)
    answer.feed(caller.feed(answer.feed(caller.start())))
    assert caller.done and caller.received == [outgoing] and caller.sent == [messages[1]]
    assert not pages and not env.a.inbox()
    answer.link_lost()
    assert len(pages) == 1 and [row.message for row in env.a.inbox()] == [messages[1]]
    with env.office.transaction() as tx:
        assert [row['serial'] for row in waiting(tx, address)] == [1, 3]


def test_operator_collects_a_duplicate_with_the_signed_offer(network):
    env = network
    msg = Message.compose(env.b.credential.address, [env.a.credential.address], 'First', 'Lost receipt')
    env.b.queue(msg)
    caller, answer = pair(env, env.b)
    assert answer.feed(caller.feed(answer.feed(caller.start())))
    answer.link_lost()
    assert not env.a.inbox()
    restart(env)
    env.gateway.owner = env.a
    again = exchange(env, env.b)
    assert again.sent == [msg] and not again._accepted
    row, = env.a.inbox()
    assert row.message == msg and env.a.proof(row.session) == env.b.proof(again._session, 'mine')


def test_operator_offline_resume_and_lost_pickup(network):
    env = network
    env.gateway.owner = env.a
    env.gateway.ask = offline
    env.store.place(dict(items=[copy_item(env, 1)], cursor='c_1'))
    msg = send(env, 5000)
    caller, answer = pair(env, env.b, auto=0, want=[msg.content_id])
    response = answer.feed(caller.feed(answer.feed(caller.start())))
    caller.feed(response[:2100])
    answer.link_lost()
    assert env.a.queued() and not env.b.inbox()
    restart(env)
    env.gateway.owner = env.a
    env.gateway.ask = offline
    caller, answer = pair(env, env.b, auto=0)
    response = answer.feed(caller.start())
    assert next(item.offset for kind, item in office_api.frames(response) if kind == Pdu.MSG) == 1920
    assert caller.feed(response) and caller.received == [msg]
    answer.link_lost()
    assert env.a.queued()
    restart(env)
    env.gateway.owner = env.a
    env.gateway.ask = offline
    assert not exchange(env, env.b, auto=0).received
    assert not env.a.queued() and len(env.b.inbox()) == 1
    assert [r['serial'] for r in env.store.copies(env.b.credential.address)] == [1]
