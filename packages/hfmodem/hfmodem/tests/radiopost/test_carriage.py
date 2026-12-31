# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hfmodem.contact.mailgate import Heard, Notice, office_tag, parse
from hfmodem.radiopost import wire
from hfmodem.radiopost.errors import Code, RadioPostError
from hfmodem.radiopost.identity import OfficeKey
from hfmodem.radiopost.message import Message, open_air
from hfmodem.radiopost.session import Caller
from hfmodem.radiopost.store import Store
from hfmodem.rpoffice import gateway, mail, network, partners, relay
from hfmodem.rpoffice.answering import GatewaySession, exchange_local
from hfmodem.rpoffice.api import request
from hfmodem.rpoffice.carriage import Scores, record
from hfmodem.rpoffice.common import DAY, decode, digest, dump, encode, jws
from hfmodem.rpoffice.partner import ForwardCaller
from hfmodem.rpoffice.spool import Spool
from hfmodem.rpoffice.store import Office
from .test_federation import inbox
from .test_office import NOW, frames


@pytest.fixture
def net(tmp_path, monkeypatch):
    world = SimpleNamespace(now=NOW, sites=[], offices={})

    def clock():
        return world.now

    def local(api, context):
        def serve(method, path, body=None, token='', **kwargs):
            raw = dump(body).encode() if body is not None else b''
            status, data = request(world.offices[api], method, '/rp/v1/' + path, raw, 'Bearer ' + token)
            if status >= 400:
                raise RadioPostError(data['code'])
            return data
        return serve

    def station(i, count=20, carry=True, use=True):
        call, host = f'W{i}XYZ', f'o{i % count}.example'
        url = f'https://{host}/rp/v1'
        if url not in world.offices:
            world.offices[url] = Office.setup(tmp_path / host, host, call, url, clock=clock)
        office = world.offices[url]
        user = Store(tmp_path / (call + '.db'), clock=clock)
        with office.transaction() as tx:
            user.keep_credential(decode(tx.issue(call.lower() + '@' + host, call, user.device.public, 3)))
            public = tx.key().public
        store = Spool(tmp_path / call / 'gateway.db', clock=clock)
        g = gateway.register(store, user, url, call)
        schedule = partners.attach(g, dict(automatic=True, carry=carry, use_carriers=use))
        g.poll()
        site = SimpleNamespace(call=call, host=host, public=public, a=user, store=store, office=office,
                               gateway=g, schedule=schedule, routes=g.network, clock=clock)
        world.sites.append(site)
        return site

    monkeypatch.setattr(gateway, 'HTTPS', local)
    world.station = station
    yield world
    for site in world.sites:
        site.store.close()
        site.a.close()


def trust(dest, *origins):
    with dest.office.transaction() as tx:
        network.configure(tx, dict(peers={s.host: dict(fingerprints=[digest(s.public)[:8].hex()]) for s in origins}))
        for origin in origins:
            relay.keep_keys(tx, origin.host, [encode(origin.public)])
    dest.gateway.poll()


def submit(src, *recipients, n=1):
    msgs = [Message.compose(src.a.credential.address, [s.a.credential.address for s in recipients],
                            f'Post {i}', 'Message', date=src.clock()) for i in range(n)]
    for msg in msgs:
        src.a.queue(msg)
    caller = Caller(src.a, src.call, direct=False, clock=src.clock)
    exchange_local(src.gateway, caller)
    assert len(caller.sent) == n
    return msgs


def hear(site, peer, *routes, signal=0, hours='24', online=False):
    n = Notice(peer.call, ('RP',), (7101000,), ('AETHER/500',), hours, carry=peer.gateway.carry,
               routes=routes or ((office_tag(peer.host), 0, 0),), internet=online)
    site.routes.hear(Heard(parse('', n.binary(size=22)) if hours != '24' else parse(n.call, n.text().encode()),
                           'sabir', 7101000, site.clock(), signal))


def contact(a, b, visit=None, change=None):
    # A scheduled contact can have unrelated traffic even with no offers left.
    batch = visit.batch if visit else ((-1, False),)
    caller = ForwardCaller(a.gateway, b.call, batch=batch)
    answer = GatewaySession(b.gateway, b.call)
    answer.start()
    data = caller.start()
    tokens = []
    for i in range(12):
        if not data:
            break
        if change:
            data = change(i, data)
        for kind, fields in frames(data):
            if kind == wire.Pdu.RECEIPT:
                tokens.extend(fields.delivered or ())
        data = (answer if i % 2 == 0 else caller).feed(data)
    caller.link_lost()
    answer.link_lost()
    if not change:
        assert not caller.failure and not answer.failure, (caller.log_lines, answer.log_lines)
    return caller, answer, tokens


def send(a, b):
    visit = a.schedule.plan(a.clock())
    assert visit and visit.peer == b.call
    return contact(a, b, visit)


@pytest.fixture
def chain(net):
    a, b, c, d = [net.station(i) for i in range(4)]
    trust(a, d)
    trust(d, a)
    msg, = submit(a, d)
    net.now += 901
    a.gateway.poll()
    hear(c, d)
    hear(b, c, (office_tag(d.host), 1, 0))
    hear(a, b, (office_tag(d.host), 2, 0))
    net.now += 121
    return a, b, c, d, msg


def test_unchecked_receipt_limits(chain, monkeypatch):
    from hfmodem.rpoffice import forwarding
    a, b, c, d, msg = chain
    send(a, b)
    with d.office.transaction() as tx:
        tokens = [jws(tx.key(), dict(kind='RadioPost-delivered-v1', domain=d.host, id=msg.id,
                      to=[d.a.credential.address], path=[a.call, b.call], at=NOW + i)) for i in range(8)]
    for token in tokens:
        b.routes.receive(token, peer=c.call)
    assert list(b.routes.pending(a.call)) == tokens[:1]
    for i, token in enumerate(tokens[1:]):
        b.routes.receive(token, peer=f'K{i}ABC')
    assert list(b.routes.pending(a.call)) == tokens[:4]
    monkeypatch.setattr(forwarding, 'RECEIPT_BYTES', 420)
    assert contact(b, a)[2] == tokens[:1]
    assert list(b.routes.pending(a.call)) == tokens[1:4]
    b.store.trust(d.host, OfficeKey(d.public))
    b.routes.receive(tokens[-1], peer=c.call)
    assert b.store._rows('select receipt,checked from token') == [(tokens[-1], 1)]
    assert not b.routes.pending(c.call)


def test_only_signed_destination_receipt_updates_local_outbox(chain):
    from contextlib import closing
    from hfmodem.mailroom.room import Room
    from hfmodem.mailroom.address import rp_account
    a, b, c, d, msg = chain
    with closing(Room.open(a.store.room_path, clock=a.clock)) as room:
        room.queue(msg, to=(rp_account(d.a.credential.address),))
        room.delivered(msg.content_id, room.begin_session('caller', a.call, a.clock()))
        send(a, b)
        send(b, c)
        _, _, tokens = send(c, d)
        a.routes.receive(tokens[0].rsplit('.', 1)[0] + '.' + encode(bytes(64)), peer=b.call)
        assert room.outbox()[0]['state'] == 'taken'
        contact(c, b)
        contact(b, a)
        row, = room.outbox()
        assert row['state'] == 'delivered' and row['why'] == f'Signed receipt from {d.host}'
        assert room.attempts(row['copy_id'])[0]['record'] == tokens[0]
        assert not room.queued()


def test_carrier_caches_callers_credential(chain):
    a, b, *_ = chain
    caller, answer, _ = contact(a, b)
    assert answer._hello.credential == caller.credential.raw
    for miss in (False, True):
        if miss:
            with b.store._change() as db:
                db.execute('delete from credential')
        caller, answer, _ = contact(a, b)
        assert answer._hello.credential is None and answer._hello.credential_hash == caller.credential.hash
        assert caller._gave_credential == miss


@pytest.mark.parametrize('legacy', [False, True])
def test_receipt_encoding_preserves_signed_bytes(chain, legacy, monkeypatch):
    from hfmodem.core import cbor
    from hfmodem.rpoffice.forwarding import compact_receipt
    a, b, c, d, msg = chain
    send(a, b)
    send(b, c)
    if legacy:
        monkeypatch.setattr(ForwardCaller, '_caps', staticmethod(Caller._caps))
    entries = []

    def capture(i, data):
        rest = data
        while rest:
            end = 2 + int.from_bytes(rest[:2], 'big')
            pdu = cbor.decode_canonical(rest[2:end])
            if pdu[0] == wire.Pdu.RECEIPT:
                entries.extend(pdu.get(64, []))
            rest = rest[end:]
        return data

    caller, answer, tokens = contact(c, d, c.schedule.plan(c.clock()), change=capture)
    assert not caller.failure and not answer.failure
    token, = tokens
    entry, = entries
    assert entry == (token if legacy else compact_receipt(token))
    if not legacy:
        assert isinstance(entry, bytes) and len(entry) + 100 < len(token)
    assert contact(c, b)[2] == [token]
    assert contact(b, a)[2] == [token]
    assert not a.store.items('origin', d.host)


def test_strangers(chain):
    a, b, c, d, msg = chain
    for src, dest in ((a, b), (b, c), (c, d)):
        caller, answer, tokens = send(src, dest)
        assert caller.sent == answer.received == [msg.id]
    assert len(tokens) == 1 and inbox(d) == [msg.id]
    assert c.store.items('carry', d.host) and not c.store.receipts(d.host)
    assert not c.schedule.plan(c.clock())
    for before, after in [(c, b), (b, a)]:
        assert contact(before, after)[2] == tokens
        before.store.trust(d.host, OfficeKey(d.public))
        before.routes.recheck()
        assert not before.store.items('carry', d.host)
    assert not a.store.items('origin', d.host)
    a.gateway.poll()
    assert not a.schedule.plan(a.clock())
    a.gateway.replay()
    with a.office.transaction() as tx:
        assert not tx.room.one('select 1 from outgoing')
    assert Scores(a.store, a.clock()).limit(b.call) == 6
    assert not Scores(c.store, c.clock()).carriers


def test_direct_missing_key_and_mailbox_lifetime(net):
    a, b = net.station(1), net.station(2)
    trust(a, b)
    msg, = submit(a, b)
    net.now += 901
    a.gateway.poll()
    hear(a, b)
    net.now += 121
    visit = a.schedule.plan(net.now)
    caller, answer, tokens = contact(a, b, visit)
    assert not tokens and not inbox(b)
    assert b.store.carrying(b.host) == {msg.id}
    assert contact(a, b, visit)[0].accepted == {msg.content_id}
    with b.office.transaction() as tx:
        assert tx.one('select count(*) from awaiting_key')[0] == 1
    trust(b, a)
    assert inbox(b) == [msg.id]
    assert not b.store.carrying(b.host)
    assert contact(a, b, visit)[2]
    assert not a.store.items('origin', b.host)
    pickup = Caller(b.a, b.call, direct=False, clock=b.clock)
    exchange_local(b.gateway, pickup)
    assert b.a.has(msg.content_id) and not inbox(b)
    with b.a._change() as db:
        db.execute('delete from incoming where id=?', (msg.content_id,))
    assert not b.a.has(msg.content_id)
    net.now += 31 * DAY
    b.store.expire()
    with b.office.transaction() as tx:
        assert tx.room.one('select count(*) from mailbox where id=?', msg.id)[0] == 1
        assert mail.deliver(tx, b.a.credential.address, msg) is None
        assert not mail.waiting(tx, b.a.credential.address)


def test_no_calls_without_opt_in(net):
    a, b = net.station(0, carry=False, use=False), net.station(1)
    assert not a.routes and not a.schedule.plan(net.now)
    assert not a.store._rows("select name from sqlite_master where name='neighbour'")
    assert not contact(b, a, change=lambda i, data: data)[0].sent
    path = a.store.path.with_name('partners.toml')
    path.write_text('carry = true\nbeacon_dials = [7101000]\n')
    partners.attach(a.gateway, partners.read(path))
    assert a.gateway.network.dials == (7101000,)
    assert not a.schedule.plan(net.now)
    path.write_text('beacon_dials = [0]\n')
    with pytest.raises(ValueError):
        partners.read(path)


def test_routes_split_horizon_age_and_load(net, monkeypatch):
    from hfmodem.rpoffice.carriage import home_hours
    a, b, c = [net.station(i) for i in range(3)]
    tag = office_tag(c.host)
    hear(b, c)
    assert [tag, 1, 0] in b.routes.routes(a.call)
    assert not any(r[0] == tag for r in b.routes.routes(c.call))
    contact(a, b)
    assert a.routes.distances(net.now)[tag] == (2, net.now, b.call)
    net.now += 3600
    contact(a, b)
    assert a.routes.distances(net.now)[tag][1] == NOW
    net.now += 47 * 3600
    assert tag not in a.routes.distances(net.now)
    assert tag not in b.routes.distances(net.now)
    assert sum(a.routes.away(net.now + i*60, ()) for i in range(60)) == 30
    assert len(home_hours(a.gateway, net.now, ())) == 5
    monkeypatch.setattr('hfmodem.rpoffice.carriage.random.uniform', lambda x, y: 1)
    n = Notice(a.call, ('RP',), (7101000,), ('AETHER/500',), '00-30')
    for i in range(32):
        a.routes.hear(Heard(replace(n, call=f'K{i}ZZ', carry=i < 16), 'sabir', 7101000, net.now, None))
    assert a.routes.announce(n).routes[0] == (office_tag(a.host), 0, 0)
    assert a.routes.interval == 3600
    for _ in range(8):
        a.routes.beacon(7101000)
        a.routes.beacon(14105000)
    a.routes.announce(n)
    assert a.routes.interval == 4500
    a.routes.trip_dials = (14105000,)
    a.routes.announce(n)
    assert a.routes.interval == 1800
    a.routes.trip_dials = (7101000, 14105000)
    net.now += 3600
    a.routes.announce(n)
    assert a.routes.interval == 1800


def test_two_copies_only_the_receipted_path_scores(net, chain):
    a, b, c, d, msg = chain
    hear(b, d)
    hear(a, b, (office_tag(d.host), 1, 0))
    hear(a, c, (office_tag(d.host), 1, 0), signal=-5)
    net.now += 121
    send(a, b)
    send(a, c)
    assert not a.schedule.plan(net.now)
    hear(b, d)
    net.now += 121
    _, _, first = send(c, d)
    _, answer, duplicate = send(b, d)
    assert first == duplicate and not answer.received and inbox(d) == [msg.id]
    assert contact(b, a)[2] == first
    assert not a.store.items('origin', d.host)
    assert Scores(a.store, net.now).offices == {(c.call, office_tag(d.host)): pytest.approx((1, 1))}
    assert contact(a, c)[2] == first
    assert not a.schedule.plan(net.now)
    assert not contact(a, c)[2]
    net.now += DAY
    a.routes.expire(net.now)
    assert set(Scores(a.store, net.now).carriers) == {c.call}
    assert not a.schedule.plan(net.now)


def test_copy_ceiling_timeouts_and_notice(net, chain):
    a, b, c, d, msg = chain
    peers = [b, c, net.station(6), net.station(7), net.station(8)]
    for i in range(2):
        for j, peer in enumerate(peers):
            hear(peer, d)
            hear(a, peer, (office_tag(d.host), 1, 0), signal=-j)
        net.now += 121
        for peer in peers[i*2:i*2+2]:
            assert send(a, peer)[0].sent == [msg.id]
        assert a.schedule.plan(net.now) is None
        net.now += DAY
        a.routes.expire(net.now)
    assert not Scores(a.store, net.now).carriers
    hear(a, peers[-1], (office_tag(d.host), 1, 0))
    net.now += 121
    assert not a.schedule.plan(net.now)
    a.gateway.replay()
    net.now = NOW + 7 * DAY
    assert not a.routes.scores(net.now - 1).carriers
    a.routes.expire(net.now)
    scores = Scores(a.store, net.now)
    assert set(scores.carriers) == {p.call for p in peers[:4]}
    assert [scores.limit(p.call) for p in peers[:4]] == [2] * 4
    network.send_peer(a.office, d.host, None)
    with a.office.transaction() as tx:
        notice = open_air(tx.room.one('select air from mail where address=?', a.a.credential.address)[0])
        assert 'not confirmed' in notice.subject and 'lost' not in notice.body
        assert all(p.call in notice.body for p in peers[:4]) and peers[4].call not in notice.body
        assert notice.body.count('UTC') == 4 and notice.reply_to == msg.content_id


def test_blind_and_once(net):
    a, b, c, d = [net.station(i) for i in range(4)]
    msg, = submit(a, d)
    net.now += 901
    a.gateway.poll()
    hear(a, b)
    net.now += 121
    assert not a.schedule.plan(net.now)
    net.now += 6 * 3600
    hear(a, b)
    hear(a, c)
    net.now += 121
    assert send(a, b)[0].sent == [msg.id]
    assert not a.schedule.plan(net.now)
    hear(c, d)
    hear(b, c, (office_tag(d.host), 1, 0))
    net.now += 121
    send(b, c)
    net.now += DAY
    hear(b, net.station(5), (office_tag(d.host), 1, 0))
    net.now += 121
    assert not b.schedule.plan(net.now)


def test_multidestination_partial_forged_and_inflight(net):
    a, b, c, d = [net.station(i) for i in range(4)]
    with d.office.transaction() as tx:
        tx.issue('other@' + d.host, d.call, d.a.device.public, 3)
    other = SimpleNamespace(a=SimpleNamespace(credential=SimpleNamespace(address='other@' + d.host)))
    msg, = submit(a, d, other, c)
    second, = submit(a, c)
    net.now += 901
    a.gateway.poll()
    a.store.trust(d.host, OfficeKey(d.public))
    hear(b, c)
    hear(b, d)
    hear(a, b, (office_tag(c.host), 1, 0), (office_tag(d.host), 1, 0))
    net.now += 121
    with d.office.transaction() as tx:
        def sign(to):
            return jws(tx.key(), dict(kind='RadioPost-delivered-v1', domain=d.host, id=msg.id,
                                      to=[to], path=[c.call, d.call], at=net.now))
        one, two = sign(d.a.credential.address), sign('other@' + d.host)
    a.routes.receive(one.rsplit('.', 1)[0] + '.' + encode(bytes(64)))
    assert len(a.store.items('origin', d.host)[0]['to']) == 2
    a.routes.receive(one)
    a.gateway.poll()
    assert a.store.items('origin', d.host)[0]['to'] == ['other@' + d.host]
    def midair(i, data):
        if i == 2:
            a.routes.receive(two)
        return data
    visit = a.schedule.plan(net.now)
    other_serial = next(m['serial'] for m in a.store.items('origin', c.host) if m['id'] == msg.id)
    visit = replace(visit, batch=tuple(row for row in visit.batch if row[0] != other_serial))
    caller, answer, _ = contact(a, b, visit, change=midair)
    assert not caller.failure and set(answer.received) == {msg.id, second.id}
    assert not a.store.items('origin', d.host) and len(a.store.items('origin', c.host)) == 2
    a.gateway.poll()
    assert not a.store.items('origin', d.host)
    assert set(contact(a, b)[2]) == {one, two}


@pytest.mark.parametrize('fault', ['loop', 'proof', 'data', 'recipient', 'quota', 'policy'])
def test_declines(chain, fault, monkeypatch):
    a, b, c, d, msg = chain
    if fault == 'quota':
        monkeypatch.setattr(b.routes, 'room', lambda: 0)
    if fault == 'policy':
        b.gateway.carry = False
    if fault == 'proof':
        b.store.trust(a.host, OfficeKey(a.public))

    def tamper(n, data):
        if n != 2:
            return data
        out = b''
        for kind, fields in frames(data):
            if kind == wire.Pdu.PROOF:
                if fault == 'loop':
                    fields.path += [b.call, a.call]
                if fault == 'proof':
                    fields.signature = bytes(64)
            if kind == wire.Pdu.MSG and fault == 'recipient':
                replacement = Message.compose(a.a.credential.address, [c.a.credential.address], 'Post 0',
                                              'Message', date=NOW)
                assert len(replacement.air()) == fields.total
                fields.data = replacement.air()
            if kind == wire.Pdu.MSG and fault == 'data':
                fields.data = fields.data[:-1] + bytes([fields.data[-1] ^ 1])
            out += wire.encode(kind, **vars(fields))
        return out
    caller, answer, _ = contact(a, b, a.schedule.plan(a.clock()), change=tamper)
    assert not answer.received and not b.store.carrying(d.host)
    assert a.store.items('origin', d.host)
    if fault in ('quota', 'policy'):
        assert caller.declined[msg.content_id] == (Code.QUOTA_EXCEEDED if fault == 'quota' else Code.REFUSED_BY_POLICY)
        assert not caller._accepted
    if fault == 'policy':
        assert office_tag(d.host) not in a.routes.distances(a.clock())


@pytest.mark.parametrize('country,profile,control,allowed', [
    ('NZ', 'unregulated', 'automatic', True), ('', 'unregulated', 'local', True),
    ('US', 'part97', 'automatic', False), ('', 'part97', 'automatic', False),
    ('US', 'part97', 'local', True)])
def test_profile_gates_calls(net, country, profile, control, allowed):
    from hfmodem.core import config
    from hfmodem.core.regulatory import Control, profile as emission_profile
    from consolelib.radiopost import partner_calls
    a = net.station(0)
    a.gateway.settings['country'] = country
    cfg = config.parse(dict(schema=1, station=dict(mycall=a.call, control=control, transmit=True,
                       regulatory='part97', licence='extra'),
                       rig=dict(model='ft891', centre_hz=7101500, power_w=50, ptt=dict(port='/fake/ptt')),
                       audio=dict(input='fake', output='fake', capture_dir='/fake/captures'),
                       listener=dict(answer_bw=1500),
                       protocols=dict(aether=dict(enabled=True, host='vara', bandwidth='500'),
                                      sabir=dict(enabled=True, host='hostapi', bandwidth='2750'))))
    proxy = SimpleNamespace(station=cfg.station, protocols=cfg.protocols, listener=cfg.listener,
                            control=Control(control),
                            profile=cfg.profile if profile == 'part97' else emission_profile(profile, because='test'),
                            resolved_profile=cfg.resolved_profile, declared_power_w=cfg.declared_power_w)
    listener = SimpleNamespace(station=SimpleNamespace(cfg=proxy), hosts={'aether': None, 'sabir': None})
    settings = dict(use_carriers=True, automatic=True)
    partner_calls(listener, a.gateway, settings, control)
    assert a.gateway.network.channel(7101000, 'aether', 500)
    assert a.gateway.network.channel(7078000, 'aether', 500) == allowed
    assert a.gateway.network.channel(50330000, 'sabir', 1500)
    assert not a.gateway.network.channel(50330000, 'sabir', 2750)
    if country == 'NZ':
        settings['partners'] = {'K9ABC': dict(domain='x.example', window=dict(
            mode='aether', width=500, dials=[7078000], every_s=3600, at_s=0, length_s=600))}
        assert partner_calls(listener, a.gateway, settings, control)


def test_destination_dns(net, monkeypatch):
    a, b = net.station(1), net.station(2)
    with b.office.transaction() as tx:
        network.configure(tx, dict(discover=True, resolver='https://resolver.example/query'))
    msg, = submit(a, b)
    net.now += 901
    a.gateway.poll()
    hear(a, b)
    net.now += 121
    send(a, b)
    assert not inbox(b)
    keys = [dict(public=encode(a.public))]
    monkeypatch.setattr(network, 'lookup', lambda resolver, host: (a.gateway.api, keys, True))
    monkeypatch.setattr(network, 'documents', lambda api, keys: dict(info=dict(domains=[a.host]), keys=keys))
    network.discover_peers(b.office, 'https://resolver.example/query')
    b.gateway.poll()
    assert inbox(b) == [msg.id] and b.store.receipts(b.host)


def test_dead_carrier_and_backoff(chain, net):
    a, b, c, d, msg = chain
    for i in range(3):
        visit = a.schedule.plan(net.now)
        a.schedule.start(visit, net.now)
        a.schedule.finish(visit, False, net.now)
        assert not a.schedule.plan(net.now + 59)
        net.now += 60
    assert not a.schedule.plan(net.now)
    net.now += 60
    send(a, b)
    net.now += DAY
    hear(a, b, (office_tag(d.host), 1, 0))
    hear(a, c, (office_tag(d.host), 1, 0))
    net.now += 121
    assert send(a, c)[0].sent == [msg.id]
    assert Scores(a.store, net.now).limit(b.call) == 4
    assert a.store.items('origin', d.host)


def test_unlisted_contact_never_downloads_personal_mail(chain):
    a, b, c, d, msg = chain
    b.gateway.owner = b.a
    private = Message.compose(b.a.credential.address, [a.a.credential.address], 'Private', 'Hello')
    b.a.queue(private)
    caller, answer, _ = send(a, b)
    assert not caller.waiting and not answer.sent and not a.a.inbox()
    assert b.a.queued()[0].message == private


def test_unconfirmed_without_peer(net):
    a, b = net.station(0), net.station(1)
    msg, = submit(a, b)
    net.now += 901
    a.gateway.poll()
    net.now += 7 * DAY
    with a.office.transaction() as tx:
        relay.expire_offers(tx)
        row = tx.room.one('select air from mail where address=?', a.a.credential.address)
        notice = open_air(row[0])
        assert 'not confirmed' in notice.subject and notice.reply_to == msg.content_id
        assert 'No station reported' in notice.body
        assert not tx.room.one('select 1 from outgoing')


def test_offline_origin(net, monkeypatch):
    from .test_gateway import offline
    a, b = net.station(1), net.station(2)
    trust(a, b)
    trust(b, a)
    net.now += 61
    with monkeypatch.context() as m:
        m.setattr(a.gateway, 'ask', offline)
        msg = Message.compose(a.a.credential.address, [b.a.credential.address], 'From here', 'Body')
        a.a.queue(msg)
        caller = Caller(a.a, a.call, direct=False, clock=a.clock)
        exchange_local(a.gateway, caller)
        assert not caller.failure and a.store.items('origin', b.host)
        hear(a, b)
        net.now += 121
        assert send(a, b)[2]
        assert not a.store.items('origin', b.host)
    a.gateway.replay()
    a.gateway.poll()
    assert inbox(b) == [msg.id] and not a.store.items('origin', b.host)
    with a.office.transaction() as tx:
        assert not tx.room.one('select 1 from outgoing')


def test_two_gateways_same_office(net):
    from concurrent.futures import ThreadPoolExecutor
    a, b, second = net.station(0), net.station(1), net.station(21)
    assert second.office is b.office
    trust(b, a)
    msg, = submit(a, b)
    net.now += 901
    a.gateway.poll()
    item, = a.store.items('origin', b.host)

    def arrive(g):
        body = dict(domain=a.host, carried=True, unlisted=True, messages=[dict(air=item['air'], proof=item['proof'])])
        try:
            return g.gateway.ask('POST', 'relayed', body)['results'][0]
        except RadioPostError as e:
            assert e.code == Code.BUSY

    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(arrive, (b, second)))
    replies = [r or arrive(g) for r, g in zip(replies, (b, second))]
    assert sorted(r['status'] for r in replies) == ['accepted', 'duplicate']
    assert all(r.get('receipt') for r in replies) and inbox(b) == [msg.id]


def test_hold_drop_and_restart(net, chain):
    a, b, c, d, msg = chain
    a.store.control('hold', msg.id)
    a.gateway.poll()
    assert not a.schedule.plan(net.now)
    a.store.control('retry', msg.id)
    visit = a.schedule.plan(net.now)
    contact(a, b, visit, change=lambda i, data: b'' if i == 3 else data)
    assert b.store.carrying(d.host) == {msg.id}
    a.store.close()
    a.store = Spool(a.store.path, clock=a.clock)
    a.gateway = gateway.Gateway(a.store)
    a.schedule = partners.attach(a.gateway, dict(automatic=True, use_carriers=True))
    a.gateway.poll()
    assert send(a, b)[0].accepted == {msg.content_id}
    assert a.store._rows('select peer,confirmed from handout') == [(b.call, 1)]
    a.store.control('drop', msg.id)
    a.gateway.poll()
    assert not a.store.items('origin', d.host)


def test_resume_large_message_and_single_slot(net):
    from random import Random
    a, b, c, d = [net.station(i) for i in range(4)]
    msg = Message.compose(a.a.credential.address, [d.a.credential.address], 'Big', 'Body',
                          files=[('file', 'application/octet-stream', Random(17).randbytes(17000))])
    a.a.queue(msg)
    exchange_local(a.gateway, Caller(a.a, a.call, direct=False, clock=a.clock))
    net.now += 901
    a.gateway.poll()
    for peer in (b, c):
        hear(peer, d)
        hear(a, peer, (office_tag(d.host), 1, 0))
    net.now += 121
    visit = a.schedule.plan(net.now)
    caller = ForwardCaller(a.gateway, b.call, batch=visit.batch)
    answer = GatewaySession(b.gateway, b.call)
    answer.start()
    upload = caller.feed(answer.feed(caller.start()))
    answer.feed(upload[:3000])
    caller.link_lost()
    answer.link_lost()
    assert not b.store.carrying(d.host)
    again, _, _ = send(a, b)
    assert again._accepted[msg.content_id] > 0 and again.sent == [msg.id]
    assert not a.schedule.plan(net.now)


def test_office_score_beats_signal_and_a_lie(net, chain):
    a, b, c, d, msg = chain
    hear(b, d)
    net.now += 121
    send(a, b)
    send(b, d)
    contact(b, a)
    assert not a.store.items('origin', d.host)
    net.now += 1
    submit(a, d, n=2)
    net.now += 901
    a.gateway.poll()
    hear(a, b, (office_tag(d.host), 1, 0), signal=-20)
    c = net.station(5)
    hear(a, c, (office_tag(d.host), 1, 0), signal=10)
    net.now += 121
    assert a.schedule.plan(net.now).peer == b.call
    send(a, b)
    caller, answer, _ = send(a, c)
    assert not answer.received and set(caller.declined.values()) == {Code.REFUSED_BY_POLICY}


def test_online_carrier(net):
    a, b, d = net.station(0), net.station(1), net.station(2)
    trust(d, a, b)
    trust(a, d)
    partners.attach(b.gateway, dict(carry=True, automatic=True,
                    offices={d.host: dict(api=d.gateway.api, public=[d.public.hex()])}))
    b.routes = b.gateway.network
    msg, = submit(a, d)
    net.now += 901
    a.gateway.poll()
    b.gateway.offices[d.host].poll()
    assert b.routes.online()
    hear(a, b, online=True)
    net.now += 121
    send(a, b)
    b.gateway.replay()
    assert inbox(d) == [msg.id]
    assert contact(b, a)[2] and not a.store.items('origin', d.host)


def test_routes_beyond_one_frame(net):
    a, b = net.station(0), net.station(1)
    a.routes.contact('N0ABC', [[i, 1, 0] for i in range(1000)])
    b.routes.contact('N1ABC', [[i, 1, 0] for i in range(1000, 2000)])
    caller, answer, _ = contact(a, b)
    assert caller.extra_routes and answer.extra_routes
    assert set(range(2000)) <= a.routes.distances(net.now).keys()
    assert set(range(2000)) <= b.routes.distances(net.now).keys()


def test_fifth_holder_can_only_deliver(net, chain):
    a, b, c, d, msg = chain
    send(a, b)
    with b.store._change() as db:
        path = [a.call, 'K0AAA', 'K1AAA', 'K2AAA', 'K3AAA', b.call]
        db.execute("update dispatch set data=json_set(data,'$.proof.path',json(?)) where id=?",
                   (dump(path), msg.id))
    assert not b.schedule.plan(net.now)
    hear(b, d)
    net.now += 121
    assert send(b, d)[2] and inbox(d) == [msg.id]


def test_carrier_checks_an_issuer_learned_later(chain):
    a, b, c, d, msg = chain
    send(a, b)
    assert b.schedule.plan(b.clock())
    b.store.trust(a.host, OfficeKey(c.public))
    assert not b.schedule.plan(b.clock())


def test_unlisted_deadline(net):
    a, b = net.station(1), net.station(2)
    caller = ForwardCaller(a.gateway, b.call, batch=((-1, False),), monotonic=lambda: 0)
    answer = GatewaySession(b.gateway, b.call, monotonic=lambda: 0)
    answer.start()
    answer.feed(caller.start())
    assert caller.deadline == answer._deadline == 1200
    caller.link_lost()
    answer.link_lost()


def test_existing_cut_off_report_when_enabling_carriers(net, monkeypatch):
    from .test_gateway import offline
    a, b = net.station(0, carry=False, use=False), net.station(1)
    net.now += 61
    monkeypatch.setattr(a.gateway, 'ask', offline)
    msg = Message.compose(a.a.credential.address, [b.a.credential.address], 'One', 'Body')
    a.a.queue(msg)
    exchange_local(a.gateway, Caller(a.a, a.call, direct=False, clock=a.clock))
    assert not a.store.items('origin', b.host)
    partners.attach(a.gateway, dict(use_carriers=True))
    with pytest.raises(RadioPostError) as err:
        a.gateway.replay()
    assert err.value.code == Code.POST_OFFICE_UNREACHABLE
    assert a.store.items('origin', b.host)[0]['id'] == msg.id


@pytest.mark.parametrize('wins,losses,general,office,believe,limit', [
    (0, 0, .5, .5, True, 4),
    (1, 0, .75, 5/6, True, 6),
    (1000, 0, 1000.5/1001, .999999, True, 8),
    (0, 1, .25, 1/6, False, 2),
    (1, 1, .5, .5, True, 4),
    (0, 2, 1/6, 1/12, False, 1),
    (10, 1, .875, 11.75/13, True, 7),
    (10, 5, .65625, 11.3125/17, True, 5),
    (10, 15, 10.5/26, 281/702, True, 3),
])
def test_score_history(net, wins, losses, general, office, believe, limit):
    a = net.station(0)
    peer, host = 'W1XYZ', 'hill.example'
    tag = office_tag(host)
    a.routes.contact(peer, [(tag, 1, 0)])
    if wins or losses:
        with a.store._change() as db:
            record(db, net.now, peer, host, wins, wins + losses)
    scores = Scores(a.store, net.now)
    assert scores.general(peer) == pytest.approx(general)
    assert scores.office(peer, tag) == pytest.approx(office)
    assert (tag in a.routes.distances(net.now)) == believe
    assert scores.limit(peer) == limit


def test_score_fading_and_new_call(net):
    a, b, c, d = [net.station(i) for i in range(4)]
    tag = office_tag(d.host)
    other = office_tag(c.host)
    with a.store._change() as db:
        record(db, net.now, b.call, d.host, 0, 1)
    net.now += 7 * DAY
    a.routes.expire(net.now)
    scores = Scores(a.store, net.now)
    assert scores.carriers[b.call] == pytest.approx((0, .5))
    assert scores.offices[b.call, tag] == pytest.approx((0, .5))
    assert (scores.office(c.call, tag), scores.general(c.call)) == pytest.approx((.5, .5))
    for day, believed in [(13, set()), (14, {other}), (19, {other, tag})]:
        net.now = NOW + day * DAY
        hear(a, b, (tag, 1, 0), (other, 1, 0))
        assert a.routes.distances(net.now).keys() & {tag, other} == believed
    net.now = NOW + 30 * DAY
    a.routes.expire(net.now)
    assert not a.store._rows('select * from office_score')
    assert not a.store._rows('select * from carrier_score')


@pytest.mark.parametrize('expire_first', [True, False])
def test_late_receipt_for_failure_further_on(net, chain, expire_first):
    a, b, c, d, msg = chain
    send(a, b)
    send(b, c)
    assert not Scores(a.store, net.now).carriers
    assert not Scores(a.store, net.now).offices
    _, _, tokens = send(c, d)
    net.now += DAY
    if expire_first:
        a.routes.expire(net.now)
        assert not Scores(a.store, net.now).carriers
    net.now += DAY
    assert a.routes.receive(tokens[0]) == msg.id
    assert not a.routes.receive(tokens[0])
    scores = Scores(a.store, net.now)
    expected = pytest.approx((1, 1))
    assert scores.carriers == {b.call: expected}
    assert scores.offices == {(b.call, office_tag(d.host)): expected}


def test_low_score_hides_only_outgoing_routes(net, chain):
    a, b, c, d, msg = chain
    tag = office_tag(d.host)
    n = Notice(a.call, ('RP',), (7101000,), ('AETHER/500',), '24')
    with a.store._change() as db:
        record(db, net.now, b.call, d.host, 0, 1)
    assert not a.schedule.plan(net.now)
    assert tag not in a.routes.offer_routes(net.now)
    assert not any(r[0] == tag for r in a.routes.routes(c.call))
    assert not any(r[0] == tag for r in a.routes.announce(n).routes)
    listener = net.station(5)
    contact(listener, a)
    assert tag not in listener.routes.distances(net.now)
    assert a.store._rows('select hops from hint where peer=? and tag=?', b.call, tag) == [(2,)]
    assert a.routes.decline(d.host, bytes(12), {tag: 4}) is None
    assert a.store.items('origin', d.host) and not a.store.receipts(d.host)
    net.now = NOW + 6 * 3600 - 122
    hear(a, b, (tag, 2, 0))
    net.now += 121
    assert not a.schedule.plan(net.now)
    net.now += 1
    assert send(a, b)[0].sent == [msg.id]
    assert not a.schedule.plan(net.now)
    with b.store._change() as db:
        record(db, net.now, c.call, d.host, 0, 1)
    hear(b, c, (tag, 1, 0))
    net.now += 121
    assert not b.schedule.plan(net.now)
    assert b.store.carrying(d.host) == {msg.id}
    hear(b, d)
    net.now += 121
    send(b, d)
    contact(b, a)
    assert Scores(a.store, net.now).office(b.call, tag) >= .4


@pytest.mark.parametrize('wins,losses,count', [(0, 0, 4), (0, 1, 2), (0, 2, 1), (100, 0, 8)])
def test_outstanding_copy_limit_and_direct_delivery(net, wins, losses, count):
    a, b, d = net.station(0), net.station(1), net.station(2)
    submit(a, d, n=10)
    net.now += 6 * 3600
    a.gateway.poll()
    hear(b, d)
    hear(a, b, (office_tag(d.host), 1, 0))
    net.now += 121
    with a.store._change() as db:
        record(db, net.now, b.call, d.host, wins, wins + losses)
    visit = a.schedule.plan(net.now)
    assert len(visit.batch) == count
    assert len(contact(a, b, visit)[0].sent) == count
    assert not a.schedule.plan(net.now)
    hear(a, d)
    net.now += 121
    assert len(a.schedule.plan(net.now).batch) == 10


def test_existing_gateway_ignores_credit_and_proven(net, chain):
    a, b, c, d, msg = chain
    with a.store._change() as db:
        db.execute('drop table carrier_score')
        db.execute('drop table office_score')
        db.execute('create table credit(peer text primary key, allowance integer, losses integer)')
        db.execute('create table proven(peer text,host text,at integer,primary key(peer,host))')
        db.execute('insert into credit values(?,1,8)', (b.call,))
        db.execute('insert into proven values(?,?,?)', (c.call, d.host, net.now))
    a.store.close()
    a.store = Spool(a.store.path, clock=a.clock)
    a.gateway = gateway.Gateway(a.store)
    a.schedule = partners.attach(a.gateway, dict(automatic=True, use_carriers=True))
    a.gateway.poll()
    scores = Scores(a.store, net.now)
    assert scores.limit(b.call) == 4 and scores.office(c.call, office_tag(d.host)) == pytest.approx(.5)
    assert send(a, b)[0].sent == [msg.id]


def test_receipt_after_an_unscored_timeout(net, chain):
    a, b, c, d, msg = chain
    send(a, b)
    send(b, c)
    _, _, tokens = send(c, d)
    net.now += DAY
    with a.store._change() as db:
        db.execute('update handout set expired=1 where peer=?', (b.call,))
    assert a.routes.receive(tokens[0]) == msg.id
    scores = Scores(a.store, net.now)
    assert scores.carriers[b.call] == pytest.approx((1, 1))
    assert scores.offices[b.call, office_tag(d.host)] == pytest.approx((1, 1))


def test_call_weight_counts_shared_offers_and_prefers_direct(net):
    a, b, c, d, e = [net.station(i) for i in range(5)]
    submit(a, d, n=3)
    submit(a, e)
    net.now += 901
    a.gateway.poll()
    route = (office_tag(d.host), 1, 0)
    hear(a, b, route, signal=10)
    hear(a, c, route, (office_tag(e.host), 1, 0))
    net.now += 121
    with a.store._change() as db:
        record(db, net.now, b.call, d.host, 1, 1)
    visit = a.schedule.plan(net.now)
    assert visit.peer == b.call and len(visit.batch) == 3
    with a.store._change() as db:
        record(db, net.now, b.call, d.host, 4, 6)
    visit = a.schedule.plan(net.now)
    assert visit.peer == c.call and len(visit.batch) == 4
    hear(a, e)
    net.now += 121
    assert a.schedule.plan(net.now).peer == e.call


def test_scores_stay_off_the_wire(net, chain):
    from hfmodem.core import cbor
    from hfmodem.rpoffice.common import parse as body

    a, b, c, d, msg = chain
    hear(a, d)
    net.now += 121
    with a.store._change() as db:
        record(db, net.now, d.call, b.host, 3, 3)
    n = Notice(a.call, ('RP',), (7101000,), ('AETHER/500',), '24')
    beacon = a.routes.announce(n)
    assert all(word in ('RP', 'C') or word.startswith('O') for word in beacon.codes())
    assert parse(n.call, beacon.text().replace('RP,', 'RP,SCORE/100,').encode()) == beacon

    extensions = {wire.Pdu.HELLO: {65, 66}, wire.Pdu.WELCOME: {64}, wire.Pdu.RECEIPT: {64, 65, 66}}
    seen = set()

    def add_score(i, data):
        stream = wire.Frames()
        stream.feed(data)
        changed = bytearray()
        while raw := stream.next():
            fields = cbor.decode_canonical(raw)
            kind = wire.Pdu(fields[0])
            if kind in extensions:
                seen.add(kind)
                assert {k for k in fields if k >= 64} <= extensions[kind]
                fields[99] = {'carrier_score': 100, 'office_score': 0}
                raw = cbor.encode(fields)
            changed += len(raw).to_bytes(2, 'big') + raw
        return bytes(changed)

    caller, answer, tokens = contact(a, d, a.schedule.plan(net.now), change=add_score)
    assert not caller.failure and not answer.failure and caller.sent == [msg.id]
    assert seen == extensions.keys()
    assert set(body(decode(tokens[0].split('.')[1]))) == {'kind', 'domain', 'id', 'to', 'unknown', 'path', 'at'}
    assert Scores(a.store, net.now).carriers == {d.call: pytest.approx((3, 3))}
    assert not Scores(d.store, net.now).carriers


def test_beacon_skips_an_office_just_heard(net, monkeypatch):
    a, b = net.station(0), net.station(1)
    monkeypatch.setattr('hfmodem.rpoffice.carriage.random.uniform', lambda x, y: 1)
    n = Notice(a.call, ('RP',), (7101000,), ('AETHER/500',), '24')
    hear(a, b)
    route = (office_tag(b.host), 1, 0)
    assert route not in a.routes.announce(n).routes
    net.now += 1800
    assert route in a.routes.announce(n).routes


def test_gateway_status_shows_scores_even_without_a_route(net, chain, monkeypatch, capsys):
    import json
    from consolelib import radiopost
    a, b, c, d, msg = chain
    send(a, b)
    a.store.path.with_name('partners.toml').write_text('use_carriers = true\n')
    monkeypatch.setattr(radiopost, 'gateway_store', lambda: Spool(a.store.path, clock=a.clock))

    def status():
        assert radiopost.run(['gateway', 'status']) == 0
        rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')]
        general, = [r for r in rows if r.get('neighbour') == b.call]
        office, = [r for r in rows if r.get('via') == b.call and r.get('office') == d.host]
        return general, office

    general, office = status()
    assert general['general_score'] == office['office_score'] == '50.0%'
    assert general['weighted_copies'] == office['weighted_copies'] == 0
    assert general['copies_out'] == 1 and general['copy_limit'] == 4
    assert office['use_route']
    net.now += DAY
    general, office = status()
    assert general['copies_out'] == 0 and general['copy_limit'] == 4
    assert office['use_route']
    net.now = NOW + 7 * DAY
    a.routes.expire(net.now)
    hear(a, b, (office_tag(d.host), 2, 0))
    general, office = status()
    assert general['general_score'] == '25.0%' and office['office_score'] == '16.7%'
    assert general['weighted_copies'] == office['weighted_copies'] == 1
    assert general['copies_out'] == 0 and general['copy_limit'] == 2
    assert not office['use_route']
    net.now += 7 * DAY
    general, office = status()
    assert general['weighted_copies'] == office['weighted_copies'] == .5
    assert office['route'] is None
