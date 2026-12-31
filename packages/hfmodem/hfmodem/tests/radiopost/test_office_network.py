# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import hashlib

import pytest

from hfmodem.core import cbor
from hfmodem.radiopost.identity import DeviceKey
from hfmodem.radiopost.message import Message
from hfmodem.rpoffice import gateways, held, inbound, mail, network, relay
from hfmodem.rpoffice.api import request
from hfmodem.rpoffice.common import decode, digest, dump, encode
from hfmodem.rpoffice.store import Office
from .test_office import NOW, api, enroll, gateway, exchange, Store
from .test_office import office as office_fixture

from .vectors import load, seed

office = office_fixture


def test_records():
    data = load('dns')
    for r in data['records']:
        assert network.txt(r['txt']) == r['result']
    for r in data['record_sets']:
        assert network.records(r['txts'])[0] == r['api']


def test_fingerprints(office):
    for case in load('office-link')['fingerprints']:
        with office.transaction() as tx:
            peer = dict(fingerprints=case['typed'], keys=[dict(public=encode(bytes.fromhex(s))) for s in case['held_hex']])
            tx.sql('insert or replace into peers values(?,?)', 'test.example', dump(peer))
            kept = relay.keep_keys(tx, 'test.example', [encode(bytes.fromhex(s)) for s in case['offered_hex']])
            assert [decode(v).hex() for v in kept] == case['expect']


@pytest.mark.parametrize('case', load('gateway-lists')['cases'], ids=lambda r: r['what'])
def test_directory(office, case):
    data = load('gateway-lists')
    with office.transaction() as tx:
        tx.domain = 'radiopost.org'
        tx.config['gateways'] = 'listed' if case['home_listed'] else 'any'
        for record in data['home_gateways']:
            tx.sql('insert into gateways(call,data,registered) values(?,?,?)', record['callsign'], dump(record), NOW)
        entries = [r for r in data['post_offices']['post_offices'] if r['domain'] in case['entries']
                   and r['domain'] != tx.domain]
        for api_url in case['expect']['fetched']:
            same = [r for r in entries if r['api'] == api_url]
            keys = [k for r in same for k in r['keys']]

            def get(url):
                api, doc = url.rsplit('/', 1)
                return data['served'][api][doc]

            result = network.documents(api_url, keys, get)
            for r in same:
                tx.sql('insert into peers values(?,?)', r['domain'], dump(dict(result, api=api_url)))
                assert bool(result.get('gateways')) == (r['domain'] not in case['expect']['left_out'])
        records = gateways.directory(tx)
        expected = {r['callsign']: r for r in case['expect']['gateways']
                    if r['callsign'] not in case['expect']['ambiguous']}
        assert records.keys() == expected.keys()
        for name, record in records.items():
            record.pop('registered')
            record['post_office'] = record.pop('domains')[0]
            assert record == expected[name]


def test_placement():
    case = load('forwarding')['placement']
    key = DeviceKey(seed('po:radiopost.org'))
    item = load('forwarding')['post_office'][11]['response']['body']['items'][0]
    assert relay.placement(key, item, item['gateway']).hex() == case['placement_hex']


def test_mime_proof(office):
    with office.transaction() as tx:
        key = DeviceKey(seed('po:radiopost.org'))
        tx.sql('insert into peers values(?,?)', 'radiopost.org', dump(dict(keys=[dict(public=encode(key.public))])))
        for case in load('email-in')['between']:
            email = inbound.parse(case['email'].encode())
            msg = relay.mime(tx, email, case['recipient'])
            assert bool(msg) == (case['message_from'] == 'part')
            if not msg:
                msg, _ = inbound.convert(tx, email, 65536)
                # RP-6 §4 drops a failed part. These vectors instead retain it as a file.
                expected = cbor.decode_canonical(bytes.fromhex(case['canonical_hex']))
                files = expected.pop(8)
                assert len(files) == 1 and files[0][2] == 'application/radiopost-message'
                assert msg.canonical == cbor.encode(expected)
            else:
                assert msg.canonical.hex() == case['canonical_hex']


def pair(office, tmp_path):
    other = Office.setup(tmp_path / 'holder', 'hill.example', 'N0ABC', clock=office.clock)
    for home, peer in [(office, other), (other, office)]:
        with home.transaction() as tx, peer.transaction() as remote:
            info = gateways.public(remote, 'info')
            tx.sql('insert into peers values(?,?)', remote.domain, dump(dict(api=remote.api, keys=info['keys'])))
    return other


def unseal(seed_bytes, data):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    key = X25519PrivateKey.from_private_bytes(hashlib.sha512(seed_bytes).digest()[:32])
    public = key.public_key().public_bytes_raw()
    start = b'RADIOPOST-DEVICES-1\n\x01'
    assert data.startswith(start)
    n = len(start)
    size = int.from_bytes(data[n:n+2], 'big')
    end = n + 2 + size
    block = data[n+2:end]
    prefix = b'RADIOPOST-BACKUP-2\n' + digest(public)[:8]
    assert block.startswith(prefix)
    ephemeral = block[len(prefix):len(prefix)+32]
    shared = key.exchange(X25519PublicKey.from_public_bytes(ephemeral))
    kek = HKDF(hashes.SHA256(), 32, ephemeral + public, b'radiopost sealed file 1').derive(shared)
    content = ChaCha20Poly1305(kek).decrypt(block[-60:-48], block[-48:], block[:-48])
    return ChaCha20Poly1305(content).decrypt(data[end:end+12], data[end+12:], data[:end+12])


def test_held(office, tmp_path):
    other = pair(office, tmp_path)
    with office.transaction() as tx:
        tx.config['holder'] = 'hill.example'
        tx.save()
    with other.transaction() as tx:
        tx.config['room_mb'] = 50
        tx.save()
    client = Store(tmp_path / 'account')
    token = enroll(office, client, 'K1ABC')
    assert api(office, '/held-copies', dict(on=True), token, method='PUT')['state'] == 'waiting'
    with office.transaction() as tx:
        msg = Message.compose('test@hill.example', [client.credential.address], 'Road', 'Road open.')
        mail.deliver(tx, client.credential.address, msg, original=b'Road open.')
    with other.transaction() as tx:
        body = held.ask(tx, 'example.org')
    api(office, '/held-copies/fetch', dict(body, signature=encode(bytes(64))), status=403)
    data = api(office, '/held-copies/fetch', body)
    with other.transaction() as tx:
        held.keep(tx, 'example.org', data)
    nonce = api(other, '/auth/challenge', {})['nonce']
    signature = client.device.sign(b'RadioPost-api-login-v1\0' + decode(nonce) + b'https://hill.example/rp/v1')
    session = api(other, '/auth/token', dict(nonce=nonce, signature=encode(signature),
                                              credential=encode(client.credential.raw)))['token']
    kept = api(other, '/held-copies/held', token=session)
    assert unseal(client._get('device'), decode(kept['messages'][0]['sealed'])) == b'Road open.'
    with office.transaction() as tx:
        tx.revoke('device=?', client.device.public)
    data = api(office, '/held-copies/fetch', body)
    with other.transaction() as tx:
        held.keep(tx, 'example.org', data)
    api(other, '/held-copies/held', token=session, status=404)
    client.close()


def test_links(office, tmp_path, monkeypatch):
    other = pair(office, tmp_path)
    client = Store(tmp_path / 'client', clock=office.clock)
    token = enroll(office, client, 'W2XYZ')
    gw = gateway(office, token)
    target = 'ana@hill.example'
    with other.transaction() as tx:
        tx.sql('insert into accounts(address,name) values(?,?)', target, 'Ana')
    record = dict(domain='hill.example', partner='N0ABC-1', gateway='W2XYZ-1',
                  every_s=3600, at_s=100, length_s=600, dial_hz=7101000)
    api(office, '/office/radio-links', record, token)
    msg = Message.compose(client.credential.address, [target], 'Road', 'Road open.')
    client.queue(msg)
    exchange(office, gw, client)
    assert [item['kind'] for item in api(office, '/copies', token=gw)['items']] == ['link']
    office.clock = other.clock = lambda: NOW + 901
    assert api(office, '/office/radio-links', token=token)['radio_links'][0]['waiting'] == 1
    assert api(office, '/copies', token=gw)['items'][-1]['kind'] == 'relay'

    def http(url, raw, headers):
        auth = headers['Authorization']
        status, _ = request(other, 'POST', '/rp/v1/relayed', raw + b' ', auth)
        assert status == 422
        status, result = request(other, 'POST', '/rp/v1/relayed', raw, auth)
        return status, dump(result).encode()

    monkeypatch.setattr(network, 'https', http)
    network.send_peer(office, 'hill.example', 'https://hill.example/rp/v1')
    with other.transaction() as tx:
        assert mail.waiting(tx, target)[0]['id'] == msg.id
    assert not api(office, '/office/radio-links', token=token)['relayed']
    client.close()


def test_peer_refresh(tmp_path, office, monkeypatch, capsys):
    from consolelib.radiopost import run
    other = Office.setup(tmp_path / 'hill', 'hill.example', 'N0ABC', clock=office.clock)
    with other.transaction() as tx:
        fingerprint = digest(tx.key().public)[:8].hex()
        records = [s.split('"')[1] for s in tx.dns()]
    with office.transaction() as tx:
        network.configure(tx, dict(peers={'hill.example': dict(fingerprints=[fingerprint])},
                                   holder='hill.example', resolver='https://resolver.example/query'))

    def fake(url, **kwargs):
        if url.startswith('https://resolver.example/query?'):
            reply = dict(Status=0, Answer=[dict(name='_radiopost.hill.example.', type=16, data=s) for s in records])
            return 200, dump(reply).encode()
        assert url.startswith('https://hill.example/')
        status, signed = request(other, 'GET', url.removeprefix('https://hill.example'))
        return status, signed.encode()

    monkeypatch.setattr(network, 'https', fake)
    network.refresh(office, 'hill.example', 'https://resolver.example/query')
    with office.transaction() as tx:
        assert 'hill.example' in tx.trust().keys
        assert gateways.public(tx, 'post-offices')['post_offices'][0]['api'] == 'https://hill.example/rp/v1'
        network.configure(tx, dict(peers={'hill.example': dict(fingerprints=['0' * 16])}))
    network.refresh(office, 'hill.example', 'https://resolver.example/query')
    with office.transaction() as tx:
        assert 'hill.example' not in tx.trust().keys
    assert run(['office', 'status', str(office.root)]) == 1
    assert 'stopped' in capsys.readouterr().out


def test_discovery(tmp_path, monkeypatch):
    data = load('dns')
    setup = data['office']
    office = Office.setup(tmp_path / 'office', setup['own'][0], 'W2XYZ', clock=lambda: NOW)
    resolver = 'https://resolver.example/query'
    with office.transaction() as tx:
        network.configure(tx, dict(discover=True, resolver=resolver, blocked=setup['blocked'],
                                   peers={host: {} for host in setup['accepted']}))
        for case in data['office_cases']:
            tx.meet(case['domain'])

    def fake(url, **kwargs):
        assert url.startswith(resolver + '?name=_radiopost.')
        host = url.split('_radiopost.')[1].split('&')[0]
        assert host not in setup['accepted'] + setup['blocked'] + setup['own']
        answer = [dict(type=16, name='_radiopost.' + host, data=txt) for txt in setup['zone'][host]]
        return 200, dump(dict(Status=0, Answer=answer, AD=True)).encode()

    monkeypatch.setattr(network, 'https', fake)
    network.discover_peers(office, resolver)
    with office.transaction() as tx:
        seen = [r['domain'] for r in network.health(tx)['seen'] if r['dnssec']]
        for case in data['office_cases']:
            host = case['domain']
            known = tx.one('select 1 from peers where domain=?', host)
            assert ('known' if known else 'seen' if host in seen else 'ignored') == case['expect']
        assert all(host not in tx.trust().keys for host in seen)
