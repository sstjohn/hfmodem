# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import pytest

from hfmodem.radiopost.errors import RadioPostError, code_name
from hfmodem.radiopost.identity import Credential
from hfmodem.radiopost.message import Message, open_air
from hfmodem.radiopost.session import Caller, queue_state
from hfmodem.rpoffice.answering import GatewaySession
from hfmodem.rpoffice.spool import Spool
from .test_gateway import offline, vector_store
from .test_office import frames
from .test_session import play, sent
from .vectors import CREDENTIALS, drawing, load, message, station


def test_queue(tmp_path):
    data = load('queued')
    for row in data['view_cases']:
        assert queue_state(row['queued_at'], row['now'], row['confirmed']) == row['expect']
    for i, row in enumerate(data['offer_cases']):
        name = data['context']['message']
        held = station(tmp_path / str(i), 'shelter3-n3call', now=row['now'], outgoing=[name])
        held.defer(message(name).content_id, 'N2CALL-5', row['queued_at'])
        for name, cut in row['cut_off_when_last_called'].items():
            held._set('offline ' + name, int(cut))
        caller = Caller(held, row['calling'], direct=False, clock=held.clock)
        assert bool(caller._offers) == row['expect']
        held.close()


def test_local_targets(tmp_path):
    data = load('local-delivery')
    context = data['context']
    spool = Spool(tmp_path / 'queue', clock=lambda: context['now'])
    with spool._change() as db:
        db.executemany('insert into usual values(?,?)', context['copies_seen'].items())
    for row in data['cases']:
        assert spool.local_users(Message.decode(bytes.fromhex(row['message_hex']))) == row['expect']
    for row in load('lists')['local']:
        with spool._change() as db:
            db.execute('delete from usual')
            db.execute('delete from groups')
            db.executemany('insert into usual values(?,?)', [(a, context['now']) for a in row['local_users']])
        spool.place(dict(cursor='', items=row['items']))
        try:
            got = dict(kept_for=spool.local_users(message(row['message'])))
        except RadioPostError as error:
            got = dict(refused=code_name(error.code))
        assert got == row['expect']
    spool.close()


def test_session_05(tmp_path):
    now = load('local-delivery')['context']['now']
    spool = vector_store(tmp_path, 'N2CALL-5', now)
    spool._set('cut', load('forwarding')['context']['cut_off_at'])
    item = load('forwarding')['post_office'][11]['response']['body']['items'][0]
    spool.place(dict(cursor='', items=[dict(item, kind='copy')]))
    with spool._change() as db:
        db.execute('insert into usual values(?,?)', ('facundo@radiopost.org', now))
    for name in ('shelter3-n3call', 'facundo'):
        spool.remember(Credential.parse(bytes.fromhex(CREDENTIALS[name]['credential_hex'])))
    for scenario in load('session-05')['sessions']:
        rows = scenario['transmissions']
        welcome = next(frames(sent(rows[1])))[1]
        spool.clock = lambda: welcome.time
        gateway = SimpleNamespace(store=spool, settings=dict(country='US'), ask=offline)
        session = GatewaySession(gateway, 'N2CALL-5', random=drawing(welcome.session.hex()))
        assert play(session, rows, 'gateway') == b''
        session.link_lost()
    assert not spool.copies('facundo@radiopost.org')
    assert spool.pending()[-1][1]['local_pickups'] == [message('shelter3-to-facundo').id]
    spool.close()


def check(row, action):
    try:
        action()
    except RadioPostError as error:
        assert code_name(error.code) == row['expect'], row['what']
    else:
        assert row['expect'] == 'ok', row['what']


def test_proofs(tmp_path):
    from hfmodem.core import cbor
    from hfmodem.rpoffice import forwarding as f
    for name in ('forwarding', 'office-link'):
        for i, row in enumerate(load(name)['proof_cases']):
            spool = vector_store(tmp_path / name / str(i), row['me'], 1794496500)
            trust = spool.offices
            for domain in set(trust.keys) - set(row.get('post_offices', trust.keys)):
                del trust.keys[domain]
            for raw in row.get('held_hex', []):
                spool.remember(Credential.parse(bytes.fromhex(raw)))
            raw = cbor.decode_canonical(bytes.fromhex(row['proof_hex']))
            check(row, lambda: f.verify(raw, trust, spool, row.get('caller') or row.get('sender'),
                                        row['me'], link=name == 'office-link', inward=row.get('inward')))
            spool.close()
    for row in load('office-link')['message_cases']:
        check(row, lambda: f.check_message(Message.decode(bytes.fromhex(row['message_hex'])),
                                          bytes.fromhex(row['statement_hex']), row['domains']))
    for row in load('forwarding')['placement_cases']:
        check(row, lambda: f.placement(bytes.fromhex(row['placement_hex']), trust,
                                      bytes.fromhex(row['content_id_hex']), row['me'], row['now']))


@pytest.mark.parametrize('role', [1, 2])
def test_partner_vectors(tmp_path, role):
    from hfmodem.core import cbor
    from hfmodem.rpoffice import forwarding as f
    from hfmodem.rpoffice.common import digest, encode
    from hfmodem.rpoffice.partner import ForwardCaller
    from .vectors import air
    rows = load('session-04' if role == 1 else 'session-06')['transmissions']
    hello = next(frames(sent(rows[0])))[1]
    welcome = next(frames(sent(rows[1])))[1]
    a, b = hello.operator, hello.gateway
    left = vector_store(tmp_path, a, hello.time)
    right = vector_store(tmp_path, b, welcome.time)

    def service(store, peer, host, mine, theirs):
        def ask(method, path, body):
            assert path == 'relayed'
            return dict(partner_keys=body.get('keys', []),
                        results=[dict(id=open_air(f.decode(m['air'])).id, status='accepted')
                                 for m in body['messages']])
        if role == 2:
            link = dict(kind='link', window={}, domain=host, partner=peer, domains=[store.credential.domain],
                        keys=list(map(encode, mine)), partner_keys=[], fingerprints=[digest(theirs[0])[:8].hex()])
            store.distrust(host)
            store.place(dict(cursor='', items=[link]))
        return SimpleNamespace(store=store, partners={peer: dict(domain=host, forward=True)},
                               settings=dict(country='US'), ask=ask, reachable=lambda host: store is right)

    caller = service(left, b, 'hampost.org', hello.keys, welcome.keys)
    partner = service(right, a, 'radiopost.org', welcome.keys, hello.keys)

    def relay(store, peer, host, record, name):
        store.place(dict(cursor='', items=[dict(kind='relay', proof=record, id=message(name).id, air=encode(air(name)),
                                               partner=peer, domain=host, to=message(name).to)]))

    for row in load('forwarding')['records']:
        raw = cbor.decode_canonical(bytes.fromhex(row['proof']['pdu_hex']))
        proof, record = f.verify(raw, left.offices, left, a, b, link=False)
        if role == 1:
            record['messages'] = [dict(id=message(m).id, air=encode(air(m))) for m in row['messages']]
            left.save(proof.addr, record)
        elif row['messages']:
            record['session'] = record.pop('gateway_session')
            relay(left, b, 'hampost.org', record, row['messages'][0])
    if role == 1:
        right.place(load('forwarding')['post_office'][11]['response']['body'])
    else:
        proof = list(frames(sent(rows[1])))[1][1].proof
        _, record = f.verify(proof, right.offices, right, b, a, link=True)
        relay(right, a, 'radiopost.org', record, 'ana-to-shelter3')
    answer = GatewaySession(partner, b, random=drawing(welcome.session.hex()))
    assert play(answer, rows, 'partner') == b''
    answer.link_lost()
    session = ForwardCaller(caller, b, role=role, random=drawing(hello.nonce.hex()))
    session._caps = lambda: hello.caps
    assert play(session, rows, 'caller') == b''
    assert session.done and not session.failure and not left.pending()
    if role == 1:
        assert left.copies('shelter3@radiopost.org')[0]['serial'] == 501
        assert len(right.pending()) == 2
    else:
        assert len(right.handoffs()) == len(left.handoffs()) == 1
    left.close()
    right.close()


def test_windows():
    from hfmodem.rpoffice.partners import permitted, send_now
    data = load('forwarding')
    for row in data['window_cases']:
        assert permitted(row['country'], row['occupied_hz']) == row['expect']
    for row in data['partner_cases']:
        assert send_now(row['calling'], row['partners'], row['now']) == row['expect']


def test_hash_proofs(tmp_path):
    from hfmodem.rpoffice import forwarding as f
    from hfmodem.rpoffice.common import digest, decode
    from hfmodem.radiopost.wire import Pdu, encode
    test_session_05(tmp_path)
    spool = Spool(tmp_path / 'N2CALL-5', clock=lambda: load('local-delivery')['context']['now'])
    for (_, record), row in zip(spool.pending(), load('local-delivery')['records'], strict=True):
        key = digest(decode(record['credential']))[:8]
        proof = f.proof_map(record, 'N2CALL-5', [key])
        assert encode(Pdu.PROOF, **f.proof_fields(proof)).hex() == row['proof']['frame_hex']
    spool.close()


def test_queued_answers(tmp_path):
    from hfmodem.radiopost.message import id_text
    for i, row in enumerate(load('queued')['answer_cases']):
        spool = Spool(tmp_path / str(i), clock=lambda: row['now'])
        owner = 'shelter3@radiopost.org'
        spool.save(owner, dict(gateway_session='1', pickups=[],
                               messages=[dict(id=id_text(bytes.fromhex(m))) for m in row['queue_hex']]))
        with spool._change() as db:
            db.executemany('insert into passed values(?,?,?)', [
                (owner, bytes.fromhex(m), at) for m, at in row['passed_on'].items()])
        held = bytes.fromhex(row['offer_hex']) in spool.queued_here(owner)
        assert ('already-have' if held else 'accept') == row['expect']
        spool.close()


def test_session_05_client(tmp_path, monkeypatch):
    monkeypatch.setattr("hfmodem.radiopost.session.COMPRESSIONS", (0, 1, 2))
    for name, case in zip(('shelter3-n3call', 'facundo'), load('session-05')['sessions'], strict=True):
        rows = case['transmissions']
        hello = next(frames(sent(rows[0])))[1]
        store = station(tmp_path / name, name, now=hello.time,
                        outgoing=['shelter3-to-facundo'] if hello.offers else [])
        store.advance(hello.cursor)
        store.gateway_holds(hello.gateway, True)
        caller = Caller(store, hello.gateway, direct=False, auto=hello.auto, clock=store.clock,
                        want=[] if hello.auto else [message("shelter3-to-facundo").content_id],
                        random=drawing(hello.nonce.hex()))
        assert play(caller, rows, 'client') == b''
        assert caller.done and not caller.failure
        store.close()
