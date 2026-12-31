# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Replay RP-5 requests at their published times against disposable offices."""
import secrets
import json

import pytest

from hfmodem.radiopost.errors import Code, RadioPostError, code_name
from hfmodem.radiopost.identity import DeviceKey
from hfmodem.rpoffice import mail
from hfmodem.rpoffice.api import request
from hfmodem.rpoffice.common import decode, digest, dump, encode, verify_jws
from hfmodem.rpoffice.store import Office
from .vectors import CREDENTIALS, KEYS, air, load, message, seed

FACUNDO = 'facundo@radiopost.org'
DOMAIN = 'radiopost.org'
API = 'https://po.radiopost.org/rp/v1'


def fixture(tmp_path, source, section, index, monkeypatch):
    now = 1793491200
    host = 'hampost.org' if source == 'office-link' or section == 'hampost' else DOMAIN
    peer = DOMAIN if host != DOMAIN else 'hampost.org'
    with monkeypatch.context() as m:
        m.setattr(secrets, 'token_bytes', lambda n: seed('po:' + host))
        office = Office.setup(tmp_path / 'office', host, 'KK4ODA', f'https://po.{host}/rp/v1', clock=lambda: now)
    with office.transaction() as tx:
        tx.sql('update keys set since=?', KEYS['po:' + host]['not_before'])
        key = DeviceKey(seed('po:' + peer))
        tx.sql('insert into peers values(?,?)', peer, dump(dict(keys=[dict(public=encode(key.public))])))
        if source not in ('api-office', 'applications-radio', 'roles', 'lists'):
            tx.config['operators'] = ['W1TEST']
        if source == 'api-office' and section == 'cases':
            tx.config.update(applications=index != 0, administration=index != 14)
        if source == 'api-office' and section == 'grant_cases':
            tx.config.update(grants=index != 0)
        if section == 'automatic':
            tx.config.update(automatic=True)
        if source == 'applications-radio' and section == 'cases' and index in (0, 1):
            tx.config['applications'] = False
        tx.save()
        tx.sql('insert into accounts(address,name) values(?,?)', FACUNDO, '')
        if source in ('api-account', 'api-exchanges', 'direct'):
            tx.sql('insert into accounts(address,name) values(?,?)', 'shelter3@radiopost.org', '')
        if source == 'api-account':
            for addr, entries in load(source)['context']['accept_lists_at_start'].items():
                tx.sql('update accounts set entries=? where address=?', dump(entries), addr)
        if source == 'api-exchanges':
            e = load(source)['context']['enrollment_code']
            tx.sql('insert into codes values(?,?,?,?,?,?)', e['code'], e['address'], e['operator'], e['flags'],
                   '', now + 86400)
        if source == 'api-office' and section == 'cases':
            for code, row in load(source)['context']['codes_at_start'].items():
                tx.sql('insert into codes values(?,?,?,?,?,?)', code, row['address'], row['operator'],
                       row['flags'], '', row['expires'])
        first = 1101 if source == 'api-account' else 1050
        tx.sql("insert into sqlite_sequence values('credentials',?)", first - 1)
        if (source, section, index) in [('api-exchanges', 'cases', 7), ('api-account', 'renewal_cases', 1)]:
            tx.sql('insert into credentials(serial,revoked) values(1041,1)')
        tx.sql('update accounts set serial=421 where address=?', FACUNDO)
        if source in ('lists', 'roles'):
            context = load(source)['context']
            tx.sql('update accounts set serial=0')
            tx.sql('insert into accounts(address,name) values(?,?)', 'shelter3@radiopost.org', 'Shelter 3')
            for name in context.get('gateways', []):
                record = dict(callsign=name, copies=context['copies'])
                tx.sql('insert into gateways(call,data,registered) values(?,?,?)', name, dump(record), now)
            for addr, settings in context.get('settings', {}).items():
                tx.sql('update accounts set settings=? where address=?', dump(settings), addr)
        if host == 'hampost.org':
            for name in ('bo', 'ana'):
                tx.sql('insert into accounts(address,name) values(?,?)', name + '@hampost.org', name)
        if source == 'forwarding':
            context = load(source)['context']
            tx.config['routes'] = [context['route']]
            tx.save()
            tx.sql('insert into accounts(address,name) values(?,?)', 'shelter3@radiopost.org', 'Shelter 3')
            for addr, names in context['usual_gateways'].items():
                tx.sql('update accounts set settings=?,serial=? where address=?',
                       dump(dict(usual_gateways=names if section == 'post_office' else [])),
                       420 if addr == FACUNDO else 500, addr)
            record = dict(callsign='N2CALL-5', copies=dict(users=50, days=7, max_air_bytes=16384))
            tx.sql('insert into gateways(call,data,registered) values(?,?,?)', record['callsign'], dump(record), now)
        if source == 'forwarding' or (source, section, index) == ('api-exchanges', 'cases', 14):
            setup = load('api-exchanges')['cases'][14]['setup']
            peer_data = json.loads(tx.one('select data from peers')[0])
            peer_data.update(setup['gateway_lists']['hampost.org'])
            tx.sql('update peers set data=?', dump(peer_data))
    return office


def arrivals(tx):
    tx.sql('update accounts set serial=418 where address=?', FACUNDO)
    for i, name in enumerate(('maria-419', 'eoc-420', 'maria-421')):
        tx.now = 1794224400 + i * 3600
        mail.deliver(tx, FACUNDO, message(name), air=air(name), third=i != 1)


def authorized(tx, who, auth):
    label = {'N1CALL-10': 'gateway-n1call-10', 'KK4ODA-1': 'gateway-kk4oda-1',
             'facundo': 'facundo', "Facundo's laptop": 'facundo', 'Shelter 3 (N3CALL)': 'shelter3-n3call'}[who]
    raw = bytes.fromhex(CREDENTIALS[label]['credential_hex'])
    tx.sql('insert into tokens values(?,?,?,?)', digest(auth.split()[1].encode()), raw, tx.now + 3600, False)


def replay(office, rows, source, section, index, monkeypatch):
    tokens = {}
    case = (source, section, index)
    for i, row in enumerate(rows):
        if 'request' not in row:
            with office.transaction() as tx:
                if source == 'forwarding':
                    forwarding(tx, section, i)
                if case == ('api-exchanges', 'cases', 14):
                    setup = load(source)['cases'][index]['setup']
                    if i == 16:
                        host = 'qrp-mail.example'
                        extra = setup['later']
                        public_key = bytes.fromhex(extra['keys'][host]['public_hex'])
                        tx.sql('insert into peers values(?,?)', host,
                               dump(dict(extra['gateway_lists'][host], keys=[dict(public=encode(public_key))])))
                    if i in (2, 18):
                        delivery = setup['deliveries'][int(i == 18)]
                        tx.now = delivery['at']
                        name = delivery['message']
                        mail.deliver(tx, FACUNDO, message(name), air=air(name), third=i == 18)
                if 'document' in row:
                    from hfmodem.rpoffice.gateways import public
                    tx.now = row['at']
                    assert public(tx, row['document'][1:]) == row['payload']
                if case == ('api-exchanges', 'cases', 13) and i == 0:
                    mail.deliver(tx, FACUNDO, message('maria-house'), air=air('maria-house'), third=True)
                    for f in load(source)['cases'][index]['held']:
                        tx.room.sql('insert into files values(?,?,?,?)', FACUNDO, 422, decode(f['ref']),
                               secrets.token_bytes(f['data'][1]))
                if case == ('api-exchanges', 'cases', 15) and i in (5, 18):
                    arrival = load(source)['cases'][index]['setup']['deliveries'][int(i == 18)]
                    tx.now = arrival['at']
                    name = arrival['message']
                    mail.deliver(tx, FACUNDO, message(name), air=air(name), third=i == 18)
                if case == ('api-office', 'cases', 20):
                    tx.config['operators'].append('N5CALL')
                    tx.save()
                if source == 'api-exchanges' and section == 'story' and i == 9:
                    arrivals(tx)
            continue
        q, expected = row['request'], row['response']
        office.clock = lambda row=row: row['at']
        path = q['path'].replace('wait=60', 'wait=0')
        body = expected.get('body', {})
        auth = q.get('authorization', '')
        if auth and auth not in tokens:
            with office.transaction() as tx:
                authorized(tx, row['who'], auth)
            tokens[auth] = auth
        with monkeypatch.context() as m:
            if 'nonce' in body:
                m.setattr(secrets, 'token_bytes', lambda n: decode(body['nonce']))
            for field, prefix in [('session', 's_'), ('application', 'ap_')]:
                if field in body and expected['status'] in (201, 202):
                    m.setattr(secrets, 'token_urlsafe', lambda n: body[field].removeprefix(prefix))
                    break
            if 'code' in body and expected['status'] == 200:
                chars = iter(body['code'].replace('-', ''))
                m.setattr(secrets, 'choice', lambda _: next(chars))
            status, got = request(office, q['method'], '/rp/v1' + path,
                                  dump(q.get('body', {})).encode(), tokens.get(auth, ''))
        if status != expected['status']:
            pytest.fail(f'{case} step {i} {path.split("/")[1]} got {status}, expected {expected["status"]}')
        if 'token' in body:
            tokens['Bearer ' + body['token']] = 'Bearer ' + got['token']
        for field in body.keys() - {'token', 'code', 'title', 'text'}:
            if case == ('api-exchanges', 'cases', 13) and i == 14 and field == 'waiting':
                # The vector names the blobs by label and length, without their bytes.
                for listing in (got[field], body[field]):
                    for item in listing[-2:]:
                        item.pop('id')
            if got.get(field) != body[field]:
                pytest.fail(f'{case} step {i} differs in {field}')
        if status >= 400:
            assert got['code'] == body['code']


def forwarding(tx, section, i):
    if section == 'placing' and i == 4:
        tx.sql('update accounts set settings=? where address=?', dump(dict(usual_gateways=['N2CALL-5'])),
               'shelter3@radiopost.org')
    deliveries = {('post_office', 0): ('maria-421', 1794231600), ('post_office', 7): ('ana-to-shelter3', 1794482400),
                  ('placing', 5): ('ana-to-shelter3', 1794461710), ('placing', 12): ('emergency-held', 1794462200)}
    if (section, i) in deliveries:
        name, tx.now = deliveries[section, i]
        mail.deliver(tx, FACUNDO if i == 0 else 'shelter3@radiopost.org', message(name), air=air(name), third=i == 0)


CASES = {
    'office-link': ['post_office'],
    'forwarding': ['post_office', 'placing'],
    'api-office': ['story', 'cases', 'grants', 'grant_cases', 'automatic'],
    'api-account': ['renewal', 'accept_list', 'forms', 'forms_cases', 'renewal_cases'],
    'api-exchanges': ['story', 'cases', 'report'],
    'applications-radio': ['story', 'cases'],
    'direct': ['radiopost', 'hampost', 'cases'],
    'roles': ['story','cases'],
    'lists': ['story','cases'],
}


def examples():
    for name, sections in CASES.items():
        for section in sections:
            if section.endswith('cases'):
                for i in range(len(load(name)[section])):
                    yield name, section, i
            else:
                yield name, section, None


@pytest.mark.parametrize('name,section,index', list(examples()))
def test_exchanges(tmp_path, monkeypatch, name, section, index):
    office = fixture(tmp_path, name, section, index, monkeypatch)
    rows = load(name)[section]
    if name == 'direct' and section == 'cases':
        with office.transaction() as tx:
            try:
                result = mail.direct(tx, FACUNDO, rows[index]['session'])
            except mail.BAD as error:
                result = mail.fault(error)
            assert result == rows[index]['expect']
        return
    if (section == 'renewal_cases' and index == 2) or name == 'api-exchanges' and section in ('cases', 'report') and (index is None or index <= 13):
        with office.transaction() as tx:
            arrivals(tx)
    replay(office, rows if index is None else rows[index]['exchanges'], name, section, index, monkeypatch)


def test_api_signatures():
    data = load('api')
    for name in ('login', 'enroll', 'register_gateway', 'apply'):
        row = data[name]
        assert DeviceKey(seed(row['device'])).sign(bytes.fromhex(row['signed_input_hex'])).hex() == row['signature_hex']
    grant = data['grant']
    assert decode(grant['grant']).hex() == grant['grant_hex']
    key = DeviceKey(seed(grant['device']))
    assert key.sign(bytes.fromhex(grant['enroll_signed_input_hex'])).hex() == grant['enroll_signature_hex']


def test_jws():
    for row in load('jws')['documents']:
        assert verify_jws(row['jws'], [DeviceKey(seed(row['signed_by'])).public]) == row['payload']
    for case in load('jws')['verification']:
        keys = [bytes.fromhex(k['public_hex']) for k in KEYS.values() if k['kid_hex'] in case['dns_kids']]
        try:
            if case['info_jws']:
                keys.extend(decode(k['public']) for k in verify_jws(case['info_jws'], keys)['keys'])
            verify_jws(case['jws'], keys)
            verdict = 'ok'
        except ValueError as error:
            verdict = code_name(error.code if isinstance(error, RadioPostError) else Code.MALFORMED)
        assert verdict == case['expect']


def test_dns(tmp_path, monkeypatch):
    office = fixture(tmp_path, '', '', None, monkeypatch)
    with office.transaction() as tx:
        assert [s.split('"')[1] for s in tx.dns()] == [r['txt'] for r in load('dns')['records'][:2]]


def test_radio_tags_and_fingerprints(tmp_path):
    from hfmodem.rpoffice.accounts import radio_code
    data = load('applications-radio')
    for f in data['fingerprints']:
        assert digest(bytes.fromhex(f['public_hex']))[:8].hex() == f['fingerprint'].replace(' ', '').replace('-', '').lower()
    office = Office.setup(tmp_path / 'office', DOMAIN, 'KK4ODA')
    with office.transaction() as tx:
        for r in data['tags']:
            tx.sql('insert into codes values(?,?,?,?,?,?)', r['code'], r['address'], r['operator'], 3,
                   '', tx.now + 60)
            radio_code(tx, r['address'], r['operator'], bytes.fromhex(r['device_hex']), bytes.fromhex(r['tag_hex']))
            assert not tx.one('select 1 from codes')


def test_offline_pickups_and_queued(tmp_path, monkeypatch):
    office = fixture(tmp_path, 'forwarding', 'post_office', None, monkeypatch)
    for source, stop in [('forwarding', 17), ('local-delivery', None), ('queued', None)]:
        replay(office, load(source)['post_office'][:stop], source, 'post_office', None, monkeypatch)


def test_country_vectors():
    from hfmodem.rpoffice import third_party
    vectors = load('third-party')
    for case in vectors['callsign_cases']:
        assert third_party.location(case['callsign']) == case['where']
        assert third_party.permitted('US', case['callsign']) == case['expect']
    for case in vectors['listing_cases']:
        listed = [int(r['entry'][1:].split(',')[0]) for r in vectors['waiting']
                  if not r['third_party'] or third_party.permitted('US', case['operator'])]
        assert listed == case['listed']
        assert len(vectors['waiting']) - len(listed) == case['held_back']
    assert not third_party.permitted('', 'K1ABC')
    assert third_party.permitted('GB', 'JA1ABC')
