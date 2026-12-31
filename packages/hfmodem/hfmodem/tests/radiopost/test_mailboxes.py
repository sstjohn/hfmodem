# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

import pytest

from hfmodem.bbs.mail import Mailbox
from hfmodem.mailroom.address import parse, rp_account
from hfmodem.mailroom.room import Room
from hfmodem.mailroom.signin import add
from hfmodem.radiopost.message import Message
from hfmodem.rpoffice import inbound, mail, transport
from hfmodem.rpoffice.store import Office, Queries, Transaction
from .test_office import NOW

A, B = 'w2xyz@club.example', 'k1abc@club.example'


@pytest.fixture
def office(tmp_path):
    office = Office.setup(tmp_path / 'office', 'club.example', 'W2XYZ', clock=lambda: NOW,
                          room_path=tmp_path / 'mailroom' / 'room.db')
    with office.transaction() as tx:
        for addr in (A, B):
            tx.sql('insert into accounts(address,name) values(?,?)', addr, '')
    return office


def letter():
    return Message.compose(A, [B], 'Bridge', 'Road open.', date=NOW)


@pytest.mark.parametrize('stop', ['before', 'room', 'office'])
def test_commit_order(office, stop, monkeypatch):
    commit = Queries.commit

    def interrupt(store):
        authority = isinstance(store, Transaction)
        if stop == 'before' or stop == 'room' and authority:
            raise KeyboardInterrupt
        commit(store)
        if authority:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Queries, 'commit', interrupt)
        with pytest.raises(KeyboardInterrupt), office.transaction() as tx:
            mail.send(tx, letter())
    with closing(sqlite3.connect(office.file)) as db:
        assert db.execute('select serial from accounts where address=?', (B,)).fetchone()[0] == (stop == 'office')
        assert not db.execute("select 1 from sqlite_master where name in ('mail','sent','outgoing')").fetchone()
    with Office(office.root, clock=office.clock).transaction() as tx:
        assert len(mail.waiting(tx, B)) == (stop != 'before')
        mail.send(tx, letter())
        assert tx.account(B)['serial'] == 1
        assert json.loads(tx.account(A)['entries']) == [B]
        assert mail.deliver(tx, B, letter()) is None
        assert tx.room.one('select count(*) from message')[0] == 1
        assert tx.room.one('select count(*) from outgoing')[0] == 1
    with office.transaction() as tx:
        assert mail.deliver(tx, B, Message.compose(A, [B], 'Next', 'Hi')) == 2


def test_email_only_even_at_home(office):
    with closing(Room.open(office.room_path)) as room:
        msg, _ = room.queue(letter(), to=(parse(B),))
        assert msg.email_targets == {B}
    with office.transaction() as tx:
        mail.send(tx, msg, dict(path=['W2XYZ']))
        assert not mail.waiting(tx, B)
        assert tx.room.one("select net from copy where box='dispatch'")[0] == 'email'
        assert tx.room.one('select peer from outgoing')[0] is None


@pytest.mark.parametrize('failure', [KeyboardInterrupt, ConnectionResetError])
def test_smtp_stop(office, failure):
    with office.transaction() as tx:
        mail.send(tx, letter().with_email([B]))
    calls = []

    def send(port, sender, target, raw):
        email = inbound.parse(raw)
        assert not list(email.iter_attachments())
        calls.append((target, email['Message-ID'], raw))
        if len(calls) == 1:
            raise failure

    def state():
        with office.transaction() as tx:
            return tx.room.one("select state from copy where box='dispatch'")[0]

    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            transport.flush(office, 1, send)
    else:
        transport.flush(office, 1, send)
    transport.flush(office, 1, send)
    assert len(calls) == 1 and state() == 'unconfirmed'
    office.clock = lambda: NOW + 301
    transport.flush(office, 1, send)
    transport.flush(office, 1, send)
    assert len(calls) == 2 and calls[0] == calls[1] and state() == 'taken'


def test_board_pickup(office):
    with office.transaction() as tx:
        mail.send(tx, letter())
    board = Mailbox(SimpleNamespace(callsign='K1ABC', id='test', mode='local'), office.root)
    with closing(Room.open(office.room_path)) as room:
        board.room = room
        for box in (rp_account(B), parse('rp:other.example/K1ABC')):
            add(room, box)
        assert board.rows() == [] and not room.inbox()
        board.auth.account = box
        assert board.rows() == []
        board.auth.account = rp_account(B)
        row, = board.rows()
        item, text = board.read(row['copy_id'], False)
        assert 'unverified' in text and 'Road open.' in text
        board.finish(item, False)
        with office.transaction() as tx:
            assert len(mail.waiting(tx, B)) == 1
        board.finish(item, True)
        assert room.inbox(rp_account(B))[0]['state'] == 'read'
        with office.transaction() as tx:
            assert not mail.waiting(tx, B)


def placement(message):
    from hfmodem.rpoffice.common import encode
    return dict(kind='copy', address=B, serial=1, expires=NOW+600, id=message.id,
                subject=message.subject, size=len(message.air()), priority=0, third_party=False,
                air=encode(message.air()), **{'from': message.sender})


def test_shared_room(office, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from hfmodem.rpoffice.spool import Spool

    path = tmp_path / 'radiopost' / 'gateway.db'
    with office.transaction() as tx:
        mail.send(tx, letter())
    page = dict(items=[placement(letter())], cursor='c_1')
    with closing(Spool(path, clock=office.clock)) as gateway:
        assert gateway.room_path == office.room_path
        gateway.place(page)
        assert gateway.copies(B) == [dict(page['items'][0], held=False)]
    barrier = Barrier(5)
    deliveries = []

    def operate(side):
        barrier.wait(timeout=10)
        if side == 'board':
            with closing(Room.open(office.room_path, clock=office.clock)) as room:
                row, = room.inbox(rp_account(B))
                room.read(row['id'], rp_account(B))
        elif side == 'gateway':
            with closing(Spool(path, clock=office.clock)) as gateway:
                gateway.place(page)
        else:
            if side.startswith('radio'):
                with office.transaction() as tx:
                    assert mail.send(tx, letter()) is None
            transport.flush(office, 1, lambda *args: deliveries.append(args[2]))

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(operate, ['radio1', 'radio2', 'gateway', 'smtp', 'board']))
    assert deliveries == [B]
    with closing(Spool(path, clock=office.clock)) as gateway:
        assert not gateway.copies(B)
        assert gateway._get('cursor_copies') == 'c_1'
        assert not gateway._rows("""select name from main.sqlite_master
            where name in ('local','copy','dispatch','outgoing','work')""")
    with office.transaction() as tx:
        assert not mail.waiting(tx, B)
        assert tx.room.one('select count(*) from message')[0] == 1
        assert tx.room.one("select count(*) from copy where box='mailbox'")[0] == 1
        assert tx.room.one('select outcome from attempt')[0] == 'taken'
        assert tx.room.one('pragma integrity_check')[0] == 'ok'


def test_gateway_custody_and_quota(office, tmp_path):
    from hfmodem.rpoffice.common import dump
    from hfmodem.rpoffice.spool import Spool

    item = placement(letter())
    record = dict(started=NOW, gateway_session='abc', messages=[dict(id=item['id'], air=item['air'])], pickups=[])
    path = tmp_path / 'radiopost' / 'gateway.db'
    with closing(Spool(path, clock=office.clock)) as gateway:
        gateway.save(A, record, [(B, dict(item, serial=0))])
        gateway.place(dict(items=[item]), cursor=None)
        assert len(gateway.copies(B)) == 1
        assert gateway._usage(gateway._db, A) == (1, len(dump(record)))
        assert item['air'] not in gateway._rows('select record from work')[0][0]
        assert item['air'] not in gateway._rows('select data from gateway_copy')[0][0]
        assert gateway._rows('select count(*) from message') == [(1,)]
    with closing(Spool(path, clock=office.clock)) as gateway:
        assert gateway.pending() == [(A, record)]
        gateway.place(dict(items=[dict(kind='drop', address=B, serial=1)]), cursor=None)
        assert not gateway.copies(B)
    with closing(Room.open(office.room_path, clock=office.clock)) as room:
        assert not room.inbox(rp_account(B))


def test_lmtp_retry_without_date(office):
    raw = f'From: {A}\r\nTo: {A}, {B}\r\nMessage-ID: <bridge@club.example>\r\n\r\nOpen'.encode()
    for stamp in (NOW, NOW+300):
        office.clock = lambda: stamp
        with office.transaction() as tx:
            assert inbound.receive(tx, raw, A, [A, B], login=A) == inbound.TAKEN
            assert tx.room.one('select count(*) from originals')[0] == 1
            assert tx.room.one('select count(*) from message')[0] == 1
            assert tx.room.one('select count(*) from mailbox')[0] == 2
            assert tx.room.one('select original from mail where address=?', B)[0] == raw
            assert tuple(tx.room.one('select net,proof from message')) == ('email', 'none')


def test_gateway_expires_only_its_own_bodies(office, tmp_path):
    from hfmodem.rpoffice.spool import Spool
    now = [NOW]
    with closing(Spool(tmp_path / 'gateway.db', clock=lambda: now[0])) as gateway:
        item = placement(letter())
        other = Message.compose(A, [B], 'Temporary', 'Rain')
        gateway.place(dict(items=[item, dict(placement(other), serial=2)]), cursor=None)
        with office.transaction() as tx:
            mail.send(tx, letter())
        now[0] += 31 * 86400
        gateway.expire()
        assert not gateway.copies(B)
        assert gateway._rows('select subject from message') == [('Bridge',)]
    with office.transaction() as tx:
        assert mail.waiting(tx, B)[0]['subject'] == 'Bridge'


def test_retry_after_refused_connection(office):
    with office.transaction() as tx:
        mail.send(tx, letter().with_email([B]))

    def refuse(*args):
        raise ConnectionRefusedError

    transport.flush(office, 1, refuse)
    attempts = []
    for offset in (299, 300, 600):
        office.clock = lambda: NOW + offset
        transport.flush(office, 1, lambda *args: attempts.append(offset))
    assert attempts == [300]
