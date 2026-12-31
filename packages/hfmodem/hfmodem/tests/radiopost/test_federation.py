# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import pytest

from hfmodem.radiopost.errors import Code, RadioPostError
from hfmodem.radiopost.identity import OfficeKey
from hfmodem.radiopost.message import Message, open_air
from hfmodem.radiopost.store import Store
from hfmodem.radiopost import wire
from hfmodem.rpoffice import gateway, mail, network, relay
from hfmodem.rpoffice.answering import GatewaySession
from hfmodem.rpoffice.api import request
from hfmodem.rpoffice.common import decode, digest, dump, encode
from hfmodem.rpoffice.partner import ForwardCaller
from hfmodem.rpoffice.spool import Spool
from hfmodem.rpoffice.store import Office
from .test_gateway import exchange
from .test_office import NOW, frames


@pytest.fixture
def line(tmp_path, monkeypatch):
    net = SimpleNamespace(now=NOW)
    clock = lambda: net.now
    offices = {}

    def local(api, context):
        def serve(method, path, body=None, token='', **kwargs):
            raw = dump(body).encode() if body is not None else b''
            status, data = request(offices[api], method, '/rp/v1/' + path, raw, 'Bearer ' + token)
            if status >= 400:
                raise RadioPostError(data['code'])
            return data
        return serve

    monkeypatch.setattr(gateway, 'HTTPS', local)
    stations = []
    for i, call in enumerate(('W2XYZ', 'K3ABC', 'N4XYZ', 'W5ABC')):
        host = f'site{i}.example'
        url = f'https://{host}/rp/v1'
        office = offices[url] = Office.setup(tmp_path / host, host, call, url, clock=clock)
        user = Store(tmp_path / (call + '.db'), clock=clock)
        with office.transaction() as tx:
            user.keep_credential(decode(tx.issue(call.lower() + '@' + host, call, user.device.public, 3)))
            public = tx.key().public
        path = tmp_path / call / 'gateway.db'
        spool = Spool(path, clock=clock)
        service = gateway.register(spool, user, url, call, 'US')
        stations.append(SimpleNamespace(office=office, store=spool, gateway=service, a=user,
                                        host=host, public=public, call=call, clock=clock, path=path))
    net.a, net.b, net.c, net.d = stations
    for here in stations:
        for there in stations:
            if there is here:
                continue
            here.store.trust(there.host, OfficeKey(there.public))
            here.gateway.partners[there.call] = dict(domain=there.host, forward=True, carry=[net.c.host])
        if here in (net.a, net.c):
            there = net.c if here == net.a else net.a
            with here.office.transaction() as tx:
                network.configure(tx, dict(peers={there.host: dict(fingerprints=[digest(there.public)[:8].hex()])},
                    links=[dict(domain=there.host, gateway=here.call, partner=there.call, dial_hz=7101000,
                                every_s=3600, at_s=0, length_s=600)]))
        here.gateway.poll()
    yield net
    for site in stations:
        site.store.close()
        site.a.close()


def queue(net, size=100):
    import random
    msg = Message.compose(net.a.a.credential.address, [net.c.a.credential.address], 'Test', 'Message',
                          files=[('data', 'application/octet-stream', random.Random(size).randbytes(size))])
    net.a.a.queue(msg)
    assert exchange(net.a, net.a.a).sent == [msg]
    net.now += 901
    net.a.gateway.poll()
    return msg


def restart(site):
    partners = site.gateway.partners
    site.store.close()
    site.store = Spool(site.path, clock=site.clock)
    site.gateway = gateway.Gateway(site.store)
    site.gateway.partners = partners


def visit(a, b, dest=None, *, cut=None, change=None, forward=False):
    caller = ForwardCaller(a.gateway, b.call, role=1 if dest or forward else 2, destination=dest)
    answer = GatewaySession(b.gateway, b.call)
    answer.start()
    data = caller.start()
    for n in range(10):
        if not data:
            break
        if change:
            data = change(n, data)
        if n == cut:
            break
        data = (answer if n % 2 == 0 else caller).feed(data)
    answer.link_lost()
    caller.link_lost()
    return caller, answer


def inbox(site):
    with site.office.transaction() as tx:
        return [m['id'] for m in mail.waiting(tx, site.a.credential.address)]


def test_three_offices(line):
    msg = queue(line)
    a, b, c = line.a, line.b, line.c
    b.gateway.owner = b.a
    personal = Message.compose(b.a.credential.address, [a.a.credential.address], 'Private queue', 'Test')
    b.a.queue(personal)
    caller, answer = visit(a, b, c.host)
    assert not caller.failure and not answer.failure
    assert not caller.waiting and b.a.queued()[0].message == personal and not b.a.inbox()
    assert not inbox(b) and not inbox(c)
    assert a.store.items('relay', c.host) and not a.store.handoffs()
    restart(b)
    assert not visit(b, c, c.host)[0].failure
    assert inbox(c) == [msg.id] and b.store.receipts(c.host)
    restart(a)
    line.now += 3601
    assert not visit(a, b, c.host)[0].failure
    assert a.store.handoffs()
    restart(a)
    a.gateway.replay()
    with a.office.transaction() as tx:
        assert not relay.links(tx)['relayed']
    assert not a.store.handoffs() and not inbox(b)


@pytest.mark.parametrize('cut', range(4))
def test_drop_and_restart(line, cut):
    msg = queue(line)
    a, c = line.a, line.c
    visit(a, c, cut=cut)
    restart(a)
    restart(c)
    line.now += 3601
    caller, answer = visit(a, c)
    assert not caller.failure and not answer.failure
    a.gateway.replay()
    assert inbox(c) == [msg.id]
    assert not a.store.items('relay', c.host)


def test_two_carriers_and_tampering(line):
    msg = queue(line)
    a, b, c, d = line.a, line.b, line.c, line.d
    visit(a, b, c.host)

    def corrupt(n, data):
        if n != 2:
            return data
        result = b''
        for kind, fields in frames(data):
            if kind == wire.Pdu.MSG:
                fields.data = fields.data[:-1] + bytes([fields.data[-1] ^ 1])
            result += wire.encode(kind, **vars(fields))
        return result

    caller, answer = visit(b, c, c.host, change=corrupt)
    assert not caller.failure and not answer.failure and not caller.proofs
    assert any('refused' in line for line in caller.log_lines)
    assert b.store.items('carry', c.host)[0]['retry'] > line.now
    assert not inbox(c) and b.store.items('carry', c.host)
    line.now += 3601
    visit(a, d, c.host)
    visit(d, c, c.host)
    visit(b, c, c.host)
    assert inbox(c) == [msg.id]
    assert b.store.receipts(c.host) and d.store.receipts(c.host)


def test_revoked_partner_and_expiry(line):
    msg = queue(line)
    a, b, c = line.a, line.b, line.c
    b.store.revoke(a.host, serial=a.store.credential.serial)
    assert visit(a, b, c.host)[0].failure
    assert not b.store.items('carry', c.host)
    assert a.store.items('relay', c.host)[0]['id'] == msg.id
    line.now += 8 * 86400
    a.store.expire()
    assert not a.store.items('relay', c.host)


def test_internet_returns(line, monkeypatch):
    msg = queue(line)
    a, b, c = line.a, line.b, line.c
    with c.office.transaction() as tx:
        relay.keep_keys(tx, a.host, [encode(a.public)])
    visit(a, b, c.host)

    def http(url, raw, headers):
        status, result = request(c.office, 'POST', '/rp/v1/relayed', raw, headers['Authorization'])
        return status, dump(result).encode()

    monkeypatch.setattr(network, 'https', http)
    network.send_peer(a.office, c.host, 'https://site2.example/rp/v1')
    assert not inbox(c)
    line.now += 901
    network.send_peer(a.office, c.host, 'https://site2.example/rp/v1')
    a.gateway.poll()
    assert not a.store.items('relay', c.host)
    assert inbox(c) == [msg.id]
    visit(b, c, c.host)
    assert inbox(c) == [msg.id]


def test_reordered_and_resumed(line):
    msg = queue(line, 9000)
    a, b, c = line.a, line.b, line.c
    def prefix(n, data):
        if n != 2:
            return data
        return b''.join(wire.encode(kind, **vars(fields)) for kind, fields in list(frames(data))[:3])
    visit(a, b, c.host, change=prefix)
    restart(b)
    line.now += 3601
    def reorder(n, data):
        if n == 1:
            assert next(frames(data))[1].accept == [[msg.content_id, 1920]]
        if n == 2:
            items = list(frames(data))
            items[1], items[2] = items[2], items[1]
            return b''.join(wire.encode(k, **vars(v)) for k, v in items)
        return data
    assert visit(a, b, c.host, change=reorder)[0].failure
    assert not b.store.items('carry', c.host)
    line.now += 3601
    assert not visit(a, b, c.host)[0].failure
    assert b.store.items('carry', c.host)[0]['id'] == msg.id


def test_window_schedule_and_control(line):
    from hfmodem.rpoffice.partners import Schedule
    msg = queue(line)
    a, b, c, d = line.a, line.b, line.c, line.d
    schedule = Schedule(a.gateway)
    w = dict(every_s=3600, at_s=line.now % 3600, length_s=600, dials=[7101000, 7102000],
             mode='aether', width=500)
    a.gateway.partners[b.call]['window'] = w
    assert not schedule.plan(line.now)
    a.gateway.automatic = True
    a.store.control('hold', msg.id)
    a.store._set('up ' + a.host, line.now)
    assert not schedule.plan(line.now)
    a.store.control('retry', msg.id)
    assert not schedule.plan(line.now - 1)
    for i, dial in enumerate([7101000, 7102000, 7101000]):
        now = line.now + i * 60
        visit_plan = schedule.plan(now)
        assert visit_plan.dial == dial and visit_plan.destination == c.host
        schedule.start(visit_plan, now)
        schedule.finish(visit_plan, False, now)
        assert not schedule.plan(now + 59)
    assert not schedule.plan(line.now + 180)
    visit(a, b, c.host)
    a.gateway.partners[d.call]['window'] = w
    line.now += 3601
    assert schedule.plan(line.now).peer == d.call
    a.store.control('drop', msg.id)
    assert not a.store.items('relay', c.host)


def test_office_queue_commands(line, capsys, monkeypatch):
    from consolelib.radiopost import run
    msg = queue(line)
    a, c = line.a, line.c
    directory = str(a.office.root)
    monkeypatch.setattr('hfmodem.rpoffice.command.Office', lambda path: a.office)
    for action, ready in [('hold', False), ('retry', True), ('drop', False)]:
        assert not run(['office', action, directory, msg.id])
        assert not run(['office', 'status', directory])
        a.gateway.poll()
        assert bool(a.store.items('relay', c.host)) == ready
    text = capsys.readouterr().out
    assert msg.id in text and 'credential"' not in text and msg.body not in text


def test_offline_gateway_reports_through_partner(line, monkeypatch):
    from hfmodem.rpoffice.partners import attach
    from .test_gateway import offline
    a, b, c = line.a, line.b, line.c
    with a.office.transaction() as tx:
        network.configure(tx, dict(peers={b.host: dict(fingerprints=[digest(b.public)[:8].hex()])}))
        relay.keep_keys(tx, b.host, [encode(b.public)])
    attach(b.gateway, dict(partners={a.call: dict(domain=a.host, forward=True)},
                           offices={a.host: dict(public=[a.public.hex()], api=a.gateway.api)}))
    remote = b.gateway.offices[a.host]
    remote.refresh()
    remote.poll()
    monkeypatch.setattr(a.gateway, 'ask', offline)
    line.now += 61
    msg = Message.compose(a.a.credential.address, [c.a.credential.address], 'Offline', 'Test')
    a.a.queue(msg)
    exchange(a, a.a)
    assert a.store.pending()
    caller, answer = visit(a, b, forward=True)
    assert not caller.failure and not answer.failure
    assert b.store.pending() and not a.store.pending()
    assert not visit(b, a, forward=True)[0].sent
    remote.replay()
    assert not b.store.pending()
    with a.office.transaction() as tx:
        assert tx.room.one('select id from outgoing where id=?', msg.id)


def test_forged_acceptance_keeps_mail(line):
    msg = queue(line)
    a, b, c = line.a, line.b, line.c
    visit(a, b, c.host)

    def switch_signature(n, data):
        if n != 3:
            return data
        result = b''
        for kind, fields in frames(data):
            if kind == wire.Pdu.RECEIPT and fields.delivered:
                parts = fields.delivered[0].split('.')
                parts[2] = encode(bytes(64))
                fields.delivered = ['.'.join(parts)]
            result += wire.encode(kind, **vars(fields))
        return result

    caller, _ = visit(b, c, c.host, change=switch_signature)
    assert not caller.failure and not b.store.receipts(c.host)
    assert any('Skipped invalid' in entry for entry in caller.log_lines)
    assert b.store.items('carry', c.host)[0]['id'] == msg.id
    assert inbox(c) == [msg.id]
    line.now += 901
    visit(b, c, c.host)
    assert b.store.receipts(c.host) and inbox(c) == [msg.id]


def test_configured_office_pair(line):
    from hfmodem.rpoffice import partners
    a, c = line.a, line.c
    with c.office.transaction() as tx:
        key = list(tx.dns())[1].split('p=')[1].rstrip('"')
    path = a.path.with_name('partners.toml')
    path.write_text(f'''automatic = true
[partners.{c.call}]
domain = "{c.host}"
[partners.{c.call}.window]
every_s = 3600
at_s = 0
length_s = 600
dials = [7101000]
mode = "aether"
width = 500
[offices."{c.host}"]
public = ["{key}"]
''')
    schedule = partners.attach(a.gateway, partners.read(path))
    assert not schedule.plan(line.now - line.now % 3600)
    msg = queue(line)
    line.now += 3600 - line.now % 3600
    assert schedule.plan(line.now).role == 2
    visit(a, c)
    assert inbox(c) == [msg.id]
    path.write_text(path.read_text().replace('length_s = 600', 'length_s = 3601'))
    with pytest.raises(ValueError, match='windows'):
        partners.read(path)


def test_scheduled_session_and_published_window(line, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from hfmodem.core import config
    from consolelib import ale_gateway as ag, radiopost
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    a, c = line.a, line.c
    msg = queue(line)
    line.now += 3600 - line.now % 3600
    cfg = config.parse(dict(schema=1, station=dict(mycall=a.call, control='automatic', transmit=True,
                            regulatory='part97', licence='extra'),
                            rig=dict(model='ft891', centre_hz=7101500, power_w=50, ptt=dict(port='/fake/ptt')),
                            audio=dict(input='fake', output='fake', capture_dir='/fake/captures'),
                            protocols=dict(aether=dict(enabled=True, host='vara', bandwidth='500'))))
    listener = SimpleNamespace(station=SimpleNamespace(cfg=cfg), hosts={'aether': None})
    w = dict(mode='aether', width=500, dials=[7101000], every_s=3600, at_s=0, length_s=600)
    settings = dict(automatic=True, listen=[w], partners={c.call: dict(domain=c.host, window=w)})
    schedule = radiopost.partner_calls(listener, a.gateway, settings)
    channel = dict(dial_hz=7101000, modem='aether', mode='USB', bandwidth_hz=500)
    a.gateway.channels(a.a, [channel])
    window, = a.store.settings['record']['forwarding']
    assert window['channel']['occupied_hz'] == [7102125, 7102875]
    a.gateway.channels(a.a, [dict(channel, bandwidth_hz=2300)])
    assert 'forwarding' not in a.store.settings['record']
    with ThreadPoolExecutor(max_workers=1) as worker:
        box = ag.Mail(schedule.local, SimpleNamespace(schedule=schedule, worker=worker, direct=None))
        box.visit = schedule.plan(line.now)
        assert box.visit.role == 2
        session, finish = box.exchange(ag.Move(c.call, 7101000, 'aether', 500, True, 'RP/0'), None)
        answer = GatewaySession(c.gateway, c.call)
        answer.start()
        assert session.start() == b''
        for _ in range(12):
            if session.pending:
                session.pending.result(timeout=5)
            data = session.feed(b'')
            if not data:
                break
            session.feed(answer.feed(data))
        finish(session).result(timeout=5)
        answer.link_lost()
        assert not session.failure and inbox(c) == [msg.id]
    with pytest.raises(ValueError, match='automatic'):
        radiopost.partner_calls(listener, a.gateway, settings, declared_control='local')
    w['dials'] = [7104900]
    with pytest.raises(ValueError, match='outside'):
        radiopost.partner_calls(listener, a.gateway, settings)


def test_ale_only_ranks_listed_carriers_and_avoids_loop(line):
    from hfmodem.rpoffice.partners import Schedule
    queue(line)
    a, b, c, d = line.a, line.b, line.c, line.d
    w = dict(mode='aether', width=500, dials=[7101000], every_s=3600, at_s=line.now % 3600, length_s=600)
    for site in a, b:
        site.gateway.automatic = True
        for p in site.gateway.partners.values():
            p['forward'] = False
    for peer in b, d:
        a.gateway.partners[peer.call].update(window=w, ale=True)
    hints = SimpleNamespace(who_can_reach=lambda name: [
        SimpleNamespace(via='K1OTHER', quality=99), SimpleNamespace(via=d.call, quality=70)])
    schedule = Schedule(a.gateway)
    assert schedule.plan(line.now, ale=hints).peer == d.call
    assert not schedule.plan(line.now)
    visit(a, b, c.host)
    b.gateway.partners[a.call]['window'] = w
    assert not Schedule(b.gateway).plan(line.now)
    assert not visit(b, a, c.host)[0].sent
    line.now += 7 * 86400 - 901
    assert not b.store.items('carry', c.host)


def test_internet_wins_before_radio_hello(line, monkeypatch):
    msg = queue(line)
    a, c = line.a, line.c
    with c.office.transaction() as tx:
        relay.keep_keys(tx, a.host, [encode(a.public)])

    def http(url, raw, headers):
        status, result = request(c.office, 'POST', '/rp/v1/relayed', raw, headers['Authorization'])
        return status, dump(result).encode()

    monkeypatch.setattr(network, 'https', http)
    network.send_peer(a.office, c.host, c.gateway.api)
    assert a.store.items('relay', c.host)
    caller, answer = visit(a, c)
    assert not caller._offers and not answer.received and inbox(c) == [msg.id]


def test_gateway_queue_commands(line, capsys, monkeypatch):
    from consolelib import radiopost
    msg = queue(line)
    a, c = line.a, line.c
    monkeypatch.setattr(radiopost, 'gateway_store', lambda: Spool(a.path, clock=a.clock))
    for action, ready in [('hold', False), ('retry', True), ('drop', False)]:
        assert not radiopost.run(['gateway', action, msg.id])
        assert bool(a.store.items('relay', c.host)) == ready
    output = capsys.readouterr().out
    assert msg.id in output and 'held' in output and '"state": "up"' in output
    assert msg.body not in output and a.public.hex() not in output and 'signature' not in output


def test_broken_call_frees_unconfirmed_recipients(line):
    msg = queue(line)
    a, c = line.a, line.c
    first, _ = visit(a, c, cut=2)
    assert first.failure and not inbox(c)
    line.now += 60
    second, _ = visit(a, c)
    assert second.sent == [msg.id] and inbox(c) == [msg.id]


def test_forward_page_ack_waits_for_storage(line, monkeypatch):
    from .vectors import load
    b = line.b
    page = load('forwarding')['post_office'][11]['response']['body']
    item, = page['items']
    acks = []

    def ask(method, path, body=None):
        if path == 'copies/ack':
            acks.append(body['cursor'])
        elif 'after=' + page['cursor'] in path:
            return dict(items=[], cursor=page['cursor'])
        else:
            return page

    b.gateway.ask = ask
    with monkeypatch.context() as patch:
        patch.setattr(b.store, 'room', lambda size: False)
        b.gateway.poll()
        assert not acks and not b.store.items('forward', item['gateway'])
    b.gateway.poll()
    b.gateway.poll()
    assert acks == [page['cursor']]
    assert b.store.items('forward', item['gateway'])[0]['id'] == item['id']


def test_failed_handoff_does_not_block_other_reports(line):
    a = line.a
    with a.store._change() as db:
        for mid in ('first', 'second'):
            db.execute("""insert into dispatch(kind,target,id,data,expires,state)
                          values('relay','example.org',?,?,?,'accepted')""",
                       (mid, dump(dict(id=mid, to=[])), line.now + 60))
    a.store.save('owner', dict(gateway_session='third', started=line.now, messages=[], pickups=[]))

    def ask(method, path, body):
        if path == 'reports':
            return dict(sessions=[dict(results=[])])
        if body['delivered'][0]['id'] == 'first':
            raise RadioPostError(Code.BUSY)

    a.gateway.ask = ask
    with pytest.raises(RadioPostError):
        a.gateway.replay()
    assert [r['id'] for _, r in a.store.handoffs()] == ['first']
    assert not a.store.pending()


def test_carrier_keeps_mail_when_destination_office_busy(line, monkeypatch):
    a, b, c = line.a, line.b, line.c
    msg = queue(line)
    visit(a, b, c.host)
    with monkeypatch.context() as patch:
        def busy(*args):
            raise RadioPostError(Code.BUSY)
        patch.setattr(c.gateway, 'ask', busy)
        caller, answer = visit(b, c, c.host)
        assert not caller.failure and not answer.failure and not caller.proofs
        assert not inbox(c) and not b.store.receipts(c.host)
        assert b.store.items('carry', c.host)[0]['id'] == msg.id
    restart(b)
    assert not visit(b, c, c.host)[0]._offers
    line.now += 901
    visit(b, c, c.host)
    assert inbox(c) == [msg.id]


def test_partner_quota_counts_only_outstanding_work(line):
    b = line.b
    owner = 'via/' + line.a.call
    for i in range(256):
        b.store.save(owner, dict(gateway_session=str(i), started=line.now, messages=[], pickups=[]))
        b.store.save(owner, dict(gateway_session='r' + str(i), started=line.now, messages=[], pickups=[i]))
        b.store.finish(owner, 'r' + str(i), Code.REFUSED_BY_POLICY)
    record = dict(gateway_session='test', path=[line.a.call], started=line.now, statement=encode(b'proof'),
                  pickups=[], local_pickups=['id'])
    b.store.record_hop(line.a.call, {}, record, [])
    assert b.store.capacity(owner) < 2 << 20
    line.now += 30 * 86400
    assert not b.store.pending() and not b.store.counts()['refused']


def test_carrier_extension_keys(line):
    from hfmodem.core import cbor
    a, b, c = line.a, line.b, line.c
    caller = ForwardCaller(a.gateway, b.call, destination=c.host)
    hello = cbor.decode_canonical(caller.start()[2:])
    receipt = cbor.decode_canonical(wire.encode(wire.Pdu.RECEIPT, delivered=['token'])[2:])
    assert hello[64] == c.host and 18 not in hello
    assert receipt == {0: int(wire.Pdu.RECEIPT), 64: ['token']}


def test_pinned_office_without_api_stops_at_partner_removal(line):
    from hfmodem.rpoffice.partners import attach
    a, b = line.a, line.b
    settings = dict(offices={a.host: dict(public=[a.public.hex()])},
                    partners={a.call: dict(domain=a.host, forward=True)})
    attach(b.gateway, settings)
    assert a.host not in b.gateway.offices
    with a.office.transaction() as tx:
        tx.revoke('serial=?', a.store.credential.serial)
    assert not visit(a, b, forward=True)[0].failure
    restart(b)
    attach(b.gateway, dict(settings, partners={}))
    assert visit(a, b, forward=True)[0].failure


@pytest.mark.parametrize('count,size', [(513, 0), (60, 60000)])
def test_office_refills_bounded_relay_queue(line, count, size):
    import random
    a, c = line.a, line.c
    ids = []
    data = random.Random(42).randbytes(size)
    with a.office.transaction() as tx:
        for n in range(count):
            msg = Message.compose(a.a.credential.address, [c.a.credential.address], str(n), 'Mail',
                                  files=[('file', 'application/octet-stream', data)])
            mail.send(tx, msg, proof=dict(path=[a.call]))
            ids.append(msg.id)
        tx.sql('update accounts set settings=?', dump(dict(usual_gateways=[a.call])))
    line.now += 901
    with a.office.transaction() as tx:
        mail.deliver(tx, a.a.credential.address, Message.compose('x@example.org', [a.a.credential.address],
                                                                'Copy', 'Local mail'))
    for _ in range(7):
        if not a.gateway.poll():
            break
    else:
        pytest.fail('The poll did not reach the end of the queue')
    staged = a.store.items('relay', c.host)
    assert 0 < len(staged) < count
    assert [m['id'] for m in staged] == ids[:len(staged)]
    if not size:
        assert len(staged) == 512
    assert a.store.copies(a.a.credential.address)[0]['subject'] == 'Copy'
    assert a.store.links()[c.host]['partner'] == c.call
    restart(a)
    assert not a.gateway.poll()
    for item in staged[:count - len(staged)]:
        a.store.taken(item)
    a.gateway.replay()
    assert a.gateway.poll()
    assert not a.gateway.poll()
    assert [m['id'] for m in a.store.items('relay', c.host)] == ids[count - len(staged):]
    with a.office.transaction() as tx:
        assert not tx.room.one('select 1 from events where gateway=?', a.call)


def test_carry_limit_is_per_upstream_station(line, monkeypatch):
    from hfmodem.rpoffice import spool
    a, b, c, d = line.a, line.b, line.c, line.d
    monkeypatch.setattr(spool, 'QUEUE_ITEMS', 1)
    record = dict(statement=encode(b'proof'), path=[b.call], started=line.now)

    def carry(peer, host, body):
        msg = Message.compose(b.a.credential.address, [c.a.credential.address], 'Test', body)
        a.store.record_hop(peer, {}, record, [dict(id=msg.id, air=encode(msg.air()))], destination=host)

    carry(b.call, c.host, 'one')
    with pytest.raises(RadioPostError) as error:
        carry(b.call, d.host, 'two')
    assert error.value.code == Code.QUOTA_EXCEEDED
    carry(d.call, c.host, 'three')
    msg = queue(line)
    assert len(a.store.items('carry', c.host)) == 2
    assert a.store.items('relay', c.host)[0]['id'] == msg.id


def test_remote_poll_cannot_prune_home_relays(line):
    a, b, c = line.a, line.b, line.c
    msg = queue(line)
    remote = gateway.Gateway(a.store, settings=dict(domain=b.host, api=b.gateway.api))
    remote.ask = lambda *args: dict(items=[], cursor='c_1', active=[])
    remote.poll()
    assert a.store.items('relay', c.host)[0]['id'] == msg.id
    assert a.store._get('copies ' + b.host) == 'c_1'
    a.store.place(dict(items=[], active=[]), cursor=None)
    assert not a.store.items('relay', c.host)


@pytest.mark.parametrize('step', ['status', 'channels'])
def test_good_poll_prevents_offline_call_after_update_failure(line, step, monkeypatch):
    from hfmodem.rpoffice.partners import Schedule
    a, b = line.a, line.b
    line.now += 61
    a.gateway.automatic = True
    a.gateway.partners[b.call]['window'] = dict(every_s=3600, at_s=line.now % 3600,
                                               length_s=600, dials=[7101000], mode="aether", width=500)
    assert Schedule(a.gateway).plan(line.now)
    ask = a.gateway.ask

    def update(*args):
        raise RadioPostError(Code.INTERNAL)

    def request(method, path, body=None):
        if path == 'status' and step == 'status':
            update()
        return ask(method, path, body)

    monkeypatch.setattr(a.gateway, 'ask', request)
    monkeypatch.setattr(a.gateway, 'channels', update if step == 'channels' else lambda *args: None)
    upkeep = gateway.Maintenance(a.gateway, a.a, lambda line: None)
    upkeep.update('listening', [dict(dial_hz=7101000)])
    upkeep.stop.wait = lambda seconds: upkeep.stop.set()
    upkeep.run()
    assert ('channel update' if step == 'channels' else 'status update') in upkeep.problems
    assert a.gateway.reachable(a.host)
    assert not Schedule(a.gateway).plan(line.now)


def test_carrier_already_holds_offer(line):
    a, b, c, d = line.a, line.b, line.c, line.d
    msg = queue(line)
    visit(a, b, c.host)
    restart(b)
    line.now += 901

    def check(n, data):
        if n == 1:
            welcome = next(frames(data))[1]
            assert welcome.decline == [[msg.content_id, Code.ALREADY_HAVE]]
        if n == 2:
            assert [k for k, _ in frames(data)] == [wire.Pdu.PROOF, wire.Pdu.DONE]
        return data

    caller, answer = visit(a, b, c.host, change=check)
    assert not caller.failure and not answer.failure
    assert not caller.sent and not answer.received
    assert not a.store.handoffs() and not b.store.receipts(c.host)
    assert b.store.items('carry', c.host)[0]['id'] == msg.id
    item, = a.store.items('relay', c.host)
    assert item['last'] == b.call and item['retry'] == line.now + 900
    assert not visit(a, d, c.host)[0]._offers
    line.now += 901
    assert visit(a, d, c.host)[0].sent == [msg.id]


def test_unsigned_carrier_refusal_only_postpones_that_item(line):
    a, b, c, d = line.a, line.b, line.c, line.d
    first = queue(line)
    second = queue(line, 200)

    def refuse(n, data):
        if n != 3:
            return data
        result = b''
        for kind, fields in frames(data):
            if kind == wire.Pdu.RECEIPT and fields.complete:
                fields.complete.remove(first.content_id)
                fields.failed = [[first.content_id, int(Code.REFUSED_BY_POLICY)]]
            result += wire.encode(kind, **vars(fields))
        return result

    caller, answer = visit(a, b, c.host, change=refuse)
    assert not caller.failure and not answer.failure and not caller.proofs
    assert caller.sent == [second.id]
    assert not a.store.handoffs() and not inbox(a)
    assert not visit(a, d, c.host)[0]._offers
    assert {r['state'] for r in a.store.status() if r.get('kind') == 'relay'} == {
        'refused-by-policy', 'awaiting signed receipt'}
    line.now += 901
    assert set(visit(a, d, c.host)[0].sent) == {first.id, second.id}


def test_pickup_only_refusal_settles_without_losing_report(line):
    from hfmodem.radiopost.identity import statement
    a, b = line.a, line.b
    addr = a.a.credential.address
    signed = statement(addr, a.call, a.call, [], time=line.now, nonce=bytes(8))
    record = dict(credential=encode(a.a.credential.raw), statement=encode(signed),
                  signature=encode(a.a.device.sign_statement(signed)), started=line.now,
                  gateway_session='0011223344556677', messages=[], pickups=[1])
    a.store.save(addr, record)
    b.store.revoke(a.host, serial=a.a.credential.serial)
    line.now += 61
    caller, answer = visit(a, b, forward=True)
    assert caller.records and not caller.proofs and not caller.failure and not answer.failure
    assert not b.store.pending() and not a.store.pending()
    assert a.store.pending(a.host) == [(addr, record)]
    line.now += 901
    assert a.store.pending() == [(addr, record)]


def submit(line, recipients, subject):
    a = line.a
    msg = Message.compose(a.a.credential.address, recipients, subject, 'Test')
    a.a.queue(msg)
    assert exchange(a, a.a).sent == [msg]
    return msg


@pytest.mark.parametrize('route', ['direct', 'reverse', 'carrier', 'internet'])
def test_unknown_recipients_reported_once(line, route, monkeypatch):
    a, b, c = line.a, line.b, line.c
    good = c.a.credential.address
    bad = 'missing@' + c.host
    mixed = submit(line, [good, bad], 'Mixed')
    refused = submit(line, [bad], 'Nobody')
    other = submit(line, [good], 'Other')
    line.now += 901
    a.gateway.poll()

    def check(left, right, dest=None):
        caller, answer = visit(left, right, dest)
        assert caller.done and not caller.failure and not caller.proofs and not answer.failure
        assert caller.stage == 'closed'

    if route == 'carrier':
        check(a, b, c.host)
        check(b, c, c.host)
        assert not b.store.items('carry', c.host) and not inbox(a)
        restart(b)
        line.now += 901
        check(a, b, c.host)
    elif route == 'internet':
        with c.office.transaction() as tx:
            relay.keep_keys(tx, a.host, [encode(a.public)])

        def http(url, raw, headers):
            status, result = request(c.office, 'POST', '/rp/v1/relayed', raw, headers['Authorization'])
            return status, dump(result).encode()

        monkeypatch.setattr(network, 'https', http)
        network.send_peer(a.office, c.host, c.gateway.api)
    elif route == 'direct':
        check(a, c)
    else:
        check(c, a)
    if route != 'internet':
        reports = {m['id']: m for _, m in a.store.handoffs()}
        assert reports[mixed.id]['to'] == [good] and reports[mixed.id]['unknown'] == [bad]
        assert reports[refused.id]['to'] == [] and reports[refused.id]['unknown'] == [bad]
        assert reports[other.id]['to'] == [good]
    restart(a)
    a.gateway.replay()
    a.gateway.poll()
    a.gateway.replay()
    assert not a.store.items('relay', c.host) and not a.store.handoffs()
    assert sorted(inbox(c)) == sorted([mixed.id, other.id])
    with a.office.transaction() as tx:
        assert not tx.room.one('select 1 from outgoing')
        notices = [open_air(row[0]) for row in tx.room.sql('select air from mail where address=?', a.a.credential.address)]
        assert len(notices) == 2
        assert {m.reply_to for m in notices} == {mixed.content_id, refused.content_id}
        assert all(bad in m.body and good not in m.body and 'Not delivered' in m.subject for m in notices)


def test_receipt_omission_is_not_a_refusal(line):
    from hfmodem.rpoffice.common import jws
    a, b, c = line.a, line.b, line.c
    good = c.a.credential.address
    missing = 'other@' + c.host
    msg = submit(line, [good, missing], 'Partial')
    line.now += 901
    a.gateway.poll()
    visit(a, b, c.host)
    with c.office.transaction() as tx:
        token = jws(tx.key(), dict(kind='RadioPost-delivered-v1', id=msg.id, domain=c.host,
                                   to=[good], path=[a.call, b.call, c.call], at=line.now))
    with b.store._change() as db:
        db.execute('insert into delivered values(?,?,?,?)', (c.host, msg.id, token, line.now))
    line.now += 901
    assert not visit(a, b, c.host)[0].failure
    assert a.store.items('relay', c.host)[0]['to'] == [missing]
    restart(a)
    a.gateway.replay()
    a.gateway.poll()
    assert not inbox(a)
    with a.office.transaction() as tx:
        assert [r[0] for r in tx.room.sql('select recipient from outgoing')] == [missing]
    assert a.store.items('relay', c.host)[0]['to'] == [missing]


def test_bad_or_oversized_receipt_does_not_block_the_next(line):
    a, b, c = line.a, line.b, line.c
    bad = queue(line)
    large = queue(line, 200)
    other = queue(line, 300)
    visit(a, b, c.host)
    visit(b, c, c.host)
    with b.store._change() as db:
        db.execute('update delivered set receipt=? where id=?', ('bad', bad.id))
        db.execute('update delivered set receipt=? where id=?', ('x' * wire.MAX_PDU, large.id))
    line.now += 901
    caller, answer = visit(a, b, c.host)
    assert not caller.failure and not answer.failure and not caller.proofs
    assert any('Skipped invalid' in entry for entry in caller.log_lines)
    assert any('too-large' in entry for entry in caller.log_lines)
    assert any('oversized' in entry for entry in answer.log_lines)
    a.gateway.replay()
    assert {m['id'] for m in a.store.items('relay', c.host)} == {bad.id, large.id}
    with a.office.transaction() as tx:
        assert not tx.room.one('select 1 from outgoing where id=?', other.id)
    assert not inbox(a)


@pytest.mark.parametrize('carried', [False, True])
def test_refusal_and_success_in_one_proof(line, carried):
    a, b, c = line.a, line.b, line.c
    for addr in ('missing@' + c.host, c.a.credential.address):
        a.a.queue(Message.compose(a.a.credential.address, [addr], 'Same call', 'Test'))
    assert len(exchange(a, a.a).sent) == 2
    line.now += 901
    a.gateway.poll()
    if carried:
        visit(a, b, c.host)
        caller, answer = visit(b, c, c.host)
        assert len(caller.records) == 1 and not caller.failure and not answer.failure
        line.now += 901
        caller, answer = visit(a, b, c.host)
    else:
        caller, answer = visit(a, c)
    assert len(caller.records) == 1 and not caller.failure and not answer.failure
    a.gateway.replay()
    assert len(inbox(a)) == len(inbox(c)) == 1
    assert not a.store.items('relay', c.host) and not b.store.items('carry', c.host)


def test_empty_offline_sessions_do_not_hide_forwarding_work(line):
    from .test_gateway import offline
    a, b, c = line.a, line.b, line.c
    a.gateway.ask = offline
    line.now += 61
    for i in range(32):
        a.store.save(a.a.credential.address, dict(gateway_session=str(i), started=line.now,
                                                 messages=[], pickups=[]))
    msg = Message.compose(a.a.credential.address, [c.a.credential.address], 'Offline', 'Test')
    a.a.queue(msg)
    exchange(a, a.a)
    caller, answer = visit(a, b, forward=True)
    assert caller.sent == answer.received == [msg.id]
    assert len(a.store.pending()) == 32
    assert len(b.store.pending()) == 1


def test_unavailable_claim_keeps_relay_queued(line, monkeypatch):
    from .test_gateway import offline
    msg = queue(line)
    a, b, c = line.a, line.b, line.c
    with monkeypatch.context() as patch:
        patch.setattr(a.gateway, 'ask', offline)
        caller, answer = visit(a, b, c.host)
        assert not caller.failure and not caller.sent and not answer.received
        assert not a.gateway.reachable(a.host)
        assert a.store.items('relay', c.host)[0]['id'] == msg.id
    assert visit(a, b, c.host)[0].sent == [msg.id]


def test_email_to_trusted_peer_uses_only_smtp(line):
    from hfmodem.rpoffice import inbound, transport

    a, c = line.a, line.c
    recipient = c.a.credential.address
    account = 'other@' + c.host
    with a.office.transaction() as tx:
        assert relay.keep_keys(tx, c.host, [encode(c.public)]) == [encode(c.public)]
    msg = Message.compose(a.a.credential.address, [recipient], 'Mixed', 'Test', cc=[account]).with_email([recipient])
    a.a.queue(msg)
    assert exchange(a, a.a).sent == [msg]
    line.now += 901
    a.gateway.poll()
    staged, = a.store.items('relay', c.host)
    assert staged['to'] == [account]
    deliveries = {}

    def deliver(port, sender, target, raw):
        deliveries[target] = [p.get_content_type() for p in inbound.parse(raw).iter_attachments()]

    transport.flush(a.office, 1, deliver)
    assert deliveries == {recipient: [], account: ['application/radiopost-message']}
    with a.office.transaction() as tx:
        assert dict(tx.room.sql("select name,net from copy where box='dispatch'")) == {
            recipient.partition('@')[0]: 'email', 'other': 'rp'}
