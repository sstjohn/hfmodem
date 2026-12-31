# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from datetime import datetime, timezone

import pytest

from hfmodem.mailroom.doors import Caller
from hfmodem.mailroom.room import Room
from hfmodem.mailroom.route import Step, plan
from hfmodem.radiopost.identity import OfficeKey
from hfmodem.radiopost.message import Message
from hfmodem.rpoffice import network, partners, relay
from hfmodem.rpoffice.common import digest, encode
from hfmodem.tests.radiopost.test_federation import line as line, visit
from hfmodem.tests.radiopost.test_gateway import offline


@pytest.fixture
def owner(line, tmp_path):
    a = line.a
    room = Room.open(tmp_path / 'mailroom' / 'room.db', clock=a.clock, mycall=a.call, outbox=tmp_path / 'outbox')
    room._set('device', a.a._get('device'))
    room.keep_credential(a.a.credential.raw)
    room.trust(a.host, OfficeKey(a.public))
    a.gateway.owner = room
    room.queue(Message.compose(room.credential.address, [line.c.a.credential.address], 'Test', 'News'))
    yield room
    room.close()


def test_queued_account_can_collect(line, owner):
    from hfmodem.mailroom.address import rp_account
    address = line.b.a.credential.address
    msg = Message.compose(owner.credential.address, [address], 'News', 'Hello')
    owner.queue(msg, to=(rp_account(address),))
    owner.defer(msg.content_id, line.a.call, line.now)
    assert [item.id for item in owner.queued(address)] == [msg.content_id]


def test_radiopost_composer_leaves_replies_for_office_routing(owner):
    msg = Message.compose(owner.credential.address, ['jo@new.example'], 'Re: Test', 'Reply', reply_to=bytes(12))
    owner.queue(msg)
    row, = [r for r in owner.outbox() if r['native'] == msg.content_id.hex()]
    assert row['target_net'] == 'rp' and not row['route']


@pytest.mark.parametrize('third_party, net', [(False, 'rp'), (True, 'email'), (None, 'email')])
def test_reply_through_office(line, owner, third_party, net):
    from consolelib import mail
    from hfmodem.mailroom.room import target
    from hfmodem.radiopost.message import open_air
    from hfmodem.radiopost.wire import Pdu, READY, encode
    sender = 'jo@' + line.a.host if third_party else 'jo@new.example'
    msg = Message.compose(sender, [owner.credential.address], 'Test', 'News')
    air = msg.air()
    if third_party is None:
        owner.receive(msg.content_id, air, owner.begin_session('caller', line.a.call, line.now))
    else:
        caller = Caller(owner, line.a.call, direct=False, clock=line.a.clock, send=False)
        caller.start()
        entry = [1, msg.content_id, msg.sender, msg.subject, len(air), 0, 8 if third_party else 0]
        caller.feed(encode(Pdu.WELCOME, version=1, session=bytes(8), status=READY, time=line.now,
                           online=True, cached=False, accept=[], decline=[], waiting=[entry], more=0)
                    + encode(Pdu.MSG, id=msg.content_id, total=len(air), offset=0, data=air, serial=1)
                    + encode(Pdu.DONE))
        caller.link_lost()
        assert not caller.failure
    row, = owner.inbox()
    sender, subject, *_ = mail.answer(row, True)
    assert sender.net == net
    mail.enqueue(owner, mail.destinations(owner, [sender], row), {}, subject, 'Thanks', [], [], parent=row)
    reply, = [r for r in owner.outbox() if r['answers'] == row['id']]
    assert target(reply) == sender
    assert reply['route'] == ('gateway' if net == 'email' else '')
    sent = open_air(reply['raw'])
    assert sent.to == [msg.sender] and sent.reply_to == msg.content_id
    assert sent.email_targets == ({msg.sender} if net == 'email' else set())


def test_local_office_exchange(line, owner):
    client = line.a.gateway.exchange_owner()
    assert not client.failure and client.online and len(client.sent) == 1
    assert owner.outbox()[0]['state'] == 'taken'
    assert not line.a.gateway.exchange_owner().sent


@pytest.mark.parametrize('outcome', ['taken', 'collected', 'refused'])
def test_gateway_after_direct_pickup(line, owner, outcome):
    from hfmodem.mailroom.address import rp_account
    from hfmodem.mailroom.route import gateway_ids
    first, second = line.b.a.credential.address, line.c.a.credential.address
    msg = Message.compose(owner.credential.address, [first, second], 'Net', 'Tuesday')
    owner.queue(msg, to=(rp_account(first), rp_account(second)))
    item, = owner.waiting(rp_account(first), for_door='rp', radio=line.b.call)
    owner.settle(item.copy_id, outcome)
    allowed = outcome != 'refused'
    assert (msg.content_id.hex() in gateway_ids(owner)) == allowed
    client = line.a.gateway.exchange_owner()
    assert not client.failure
    assert len(client.sent) == 1 + allowed
    assert owner.copy(item.copy_id)['state'] == outcome


def test_partner_window_waits_for_receipt(line, owner, monkeypatch):
    a, b = line.a, line.b
    with a.office.transaction() as tx:
        network.configure(tx, dict(peers={b.host: dict(fingerprints=[digest(b.public)[:8].hex()])}))
        relay.keep_keys(tx, b.host, [encode(b.public)])
    partners.attach(b.gateway, dict(partners={a.call: dict(domain=a.host, forward=True)},
                                   offices={a.host: dict(public=[a.public.hex()], api=a.gateway.api)}))
    remote = b.gateway.offices[a.host]
    remote.refresh()
    remote.poll()
    monkeypatch.setattr(a.gateway, 'ask', offline)
    line.now += 61
    a.gateway.partners[b.call]['window'] = dict(every_s=3600, at_s=line.now % 3600, length_s=600,
                                                 dials=[7101000], mode='pactor', width=500)
    schedule = partners.Schedule(a.gateway)
    assert schedule.plan(line.now) is None
    a.gateway.automatic = True
    assert schedule.plan(line.now + 600) is None and not a.store.pending()
    assert schedule.plan(line.now).peer == b.call
    visit(a, b, forward=True, cut=1)
    assert len(a.store.pending()) == 1 and len(owner.queued()) == 1
    row, = owner.outbox()
    assert row['state'] != 'taken'
    channels = [Step('gateway', station=s.call, protocol='rp') for s in (a, line.c)]
    steps = plan(owner, row, now=datetime.fromtimestamp(line.now, timezone.utc), channels=channels)
    assert any(s.kind == 'hold' and s.station == a.call for s in steps)
    assert [s.station for s in steps if s.kind == 'gateway' and not s.needs] == [line.c.call]
    assert not owner.queued(line.c.a.credential.address)  # E-mail goes through the gateway.
    for station in (a, line.c):
        other = Caller(owner, station.call, direct=False, clock=a.clock, offer=[row['native']])
        other.start()
        assert bool(other._offers) == (station is line.c)
        other.link_lost()
    caller, answer = visit(a, b, forward=True)
    assert not caller.failure and not answer.failure
    assert len(b.store.pending()) == 1 and len(a.store.pending()) == 0
    assert owner.outbox()[0]['state'] == 'taken'
    assert not visit(a, b, forward=True)[0].sent
