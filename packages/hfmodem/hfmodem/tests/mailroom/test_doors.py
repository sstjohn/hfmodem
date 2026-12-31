# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import closing
import subprocess
import sys

import pytest

from hfmodem.mailroom.address import Box, parse, rp_account
from hfmodem.mailroom.doors import Answerer, Caller, Door
from hfmodem.mailroom.room import Room, winlink
from hfmodem.tests.radiopost import vectors
from hfmodem.winlink import B2FSession, InboxStore, compose, compress, write_inbox
from hfmodem.tests.winlink.test_session import _body_stream, _proposal_block

NOW = 1794249600


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HFMODEM_STATION', str(tmp_path / 'station.toml'))
    return tmp_path / 'mailroom/room.db'


@pytest.mark.parametrize('sent', [False, True])
def test_only_one_process_offers_and_a_dead_owner_releases(path, sent):
    box = parse('wl:K1ABC')
    with closing(Room.open(path)) as store:
        store.file(winlink(compose('N0CALL','K1ABC','s','test')), door='operator')
        code = """import os, sys
from hfmodem.mailroom.room import Room
from hfmodem.mailroom.address import parse
room = Room.open(sys.argv[1])
item, = room.waiting(parse('wl:K1ABC'), for_door='wl')
if sys.argv[2] == 'True':
    room._progress(item.copy_id, 'wl', len(item.raw))
print(item.native, flush=True)
input()
os._exit(0)
"""
        with subprocess.Popen([sys.executable, '-c', code, str(path), str(sent)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as child:
            assert child.stdout.readline().strip()
            try:
                assert store.waiting(box, for_door='wl') == []
            finally:
                child.communicate('stop\n', timeout=15)
            with closing(Room.preview(path)) as preview:
                assert preview.outbox()[0]['state'] == ('unconfirmed' if sent else 'waiting')
            assert store._rows('SELECT state FROM copy')[0][0] == 'offered'
            assert store.outbox()[0]['state'] == ('unconfirmed' if sent else 'waiting')
    with closing(Room.open(path)) as again:
        assert again.outbox()[0]['state'] == ('unconfirmed' if sent else 'waiting')
        assert len(again.waiting(box, for_door='wl')) == 1


def test_unconfirmed_winlink_is_reoffered_unchanged(path):
    msg = compose('N0CALL','K1ABC','s','hello')
    for answer, state in ((b'Y','unconfirmed'),(b'-','taken')):
        with closing(Room.open(path)) as room:
            room.file(winlink(msg), door='operator')
            link = B2FSession('N0CALL', target='K1ABC', inbox_store=InboxStore(room=room), outbox=[msg])
            assert b'FC EM' in link.feed(b'[test-1-B2FHM$]\rN0CALL>\r')
            assert link.proposals[0].blob == compress(msg.render())
            link.feed(b'FS ' + answer + b'\r')
            assert room.outbox()[0]['state'] == 'offered'
            write_inbox(link, path.parent)
            assert room.outbox()[0]['state'] == state
    with closing(Room.open(path)) as room:
        assert not room.waiting(parse('wl:K1ABC'), for_door='wl')


def test_no_ack_after_write_failure(path):
    msg = compose('K1ABC','N0CALL','s','hello')
    blob = compress(msg.render())
    with closing(Room.open(path)) as room:
        room._db.execute("""CREATE TRIGGER full BEFORE INSERT ON copy
            BEGIN SELECT RAISE(ABORT,'disk full'); END""")
        link = B2FSession('N0CALL', target='K1ABC', inbox_store=InboxStore(room=room))
        link.feed(b'[test-1-B2FHM$]\rN0CALL>\r')
        link.feed(_proposal_block(f'FC EM {msg.mid} {len(msg.render())} {len(blob)} 0'))
        assert b'FF' not in link.feed(_body_stream(blob))
        link.wait_saved()
        assert b'FF' not in link.feed(b'')
        assert not room.inbox() and room.known('wl',msg.mid) is None


def test_fruitless_resumes_survive_a_change_of_radio(path):
    msg = compose('K1ABC','N0CALL','s','hello'*50)
    blob = compress(msg.render())
    with closing(Room.open(path)) as room:
        room.keep_partial('ONE',msg.mid,blob[:20])
    for reply in (b'!20', b'!20', b'+', b'!20'):
        with closing(Room.open(path)) as room:
            link = B2FSession('N0CALL', target='TWO', inbox_store=InboxStore(room=room))
            link.feed(b'[test-1-B2FHM$]\rN0CALL>\r')
            assert link.feed(_proposal_block(f'FC EM {msg.mid} {len(msg.render())} {len(blob)} 0')) == b'FS '+reply+b'\r'
            write_inbox(link,path.parent)


def test_rp_restarts_and_duplicate_acknowledges(path):
    roots = [path.parent.parent / name for name in ('facundo','ana')]
    for root in roots:
        with closing(vectors.station(root/'radiopost', root.name, now=NOW,
                     outgoing=('facundo-direct',) if root.name=='facundo' else ())) as old:
            assert old.credential
        (root/'radiopost'/f'{root.name}.db').rename(root/'radiopost/station.db')

    def station(root):
        return closing(Room.open(root/'mailroom/room.db', clock=lambda:NOW))

    for cut in (True,False):
        with station(roots[0]) as one, station(roots[1]) as two:
            if cut:
                from hfmodem.radiopost.message import Message
                email = parse(two.credential.address)
                letter = Message.compose(one.credential.address, [two.credential.address], 'Office only', 'hi')
                one.queue(letter, to=(email,))
            a = Caller(one, 'N0CALL', clock=lambda: NOW)
            b = Answerer(two, 'N0CALL', clock=lambda: NOW)
            b.start()
            wire = a.start()
            for _ in range(12):
                wire = b.feed(wire)
                if cut and b.received:
                    break
                wire = a.feed(wire)
                if not wire:
                    break
            a.link_lost()
            b.link_lost()
            assert len(two.rp_inbox()) == 1
            msg = vectors.message('facundo-direct')
            assert two.received_air(msg.content_id) == vectors.air('facundo-direct')
            assert next(r for r in one.outbox() if r['subject']=='Office only')['state'] == 'waiting'
            row = next(r for r in one.outbox() if r['native']==msg.content_id.hex() and r['target_name']=='ana')
            assert row['state'] == ('unconfirmed' if cut else 'delivered')
            if not cut:
                attempt = one.attempts(row['copy_id'])[0]
                assert attempt['detail'] == f'Confirmed by {two.credential.address}'
                assert one.proof(int(attempt['record'].split()[1])).credential == two.credential.raw
            assert next(r for r in one.outbox() if r['target_name']=='maria')['state'] == 'waiting'
            assert next(item for item in one.queued() if item.id == msg.content_id).waiting_for[-1] == 'maria@example.com'


def test_rp_and_wl_do_not_share_a_callsign(path):
    from hfmodem.radiopost.message import Message
    with closing(Room.open(path)) as store:
        boxes = [parse(s) for s in ('rp:a/K1ABC','rp:b/K1ABC')]
        for box in boxes:
            msg = Message.compose('us@a', ['k1abc@'+box.office], 'hello', 'test')
            store.queue(msg,to=(box,))
        store.file(winlink(compose('N0CALL','K1ABC','hello','test')),door='operator')
        from hfmodem.mailroom.room import Draft
        store.file(Draft('chat', 'vm', b'hi', Box('chat','N0CALL'), 'operator', 'hello', NOW,
                         (parse('chat:K1ABC'),)), door='operator')
        assert not store.waiting(parse('chat:K1ABC'), for_door='wl')
        wl = Door(store,'wl',Box('wl','N0CALL'),'K1ABC')
        item, = wl.offer()
        assert item.form=='wl'
        assert not Door(store,'rp',rp_account('us@a'),'k1abc@a').offer()
        rp, = Door(store,'rp',rp_account('us@a'),'k1abc@a',proven=True).offer()
        assert rp.form=='rp'
        assert {(r['target_net'], r['target_office']) for r in store.outbox() if r['state']=='waiting'} == {
            ('rp', 'b'), ('chat', '')}


def test_limits(path, monkeypatch):
    from hfmodem.winlink import lzhuf
    from hfmodem.radiopost import session, message
    monkeypatch.setattr(lzhuf, 'MAX_MESSAGE', 30)
    monkeypatch.setattr(session,'MAX_AIR',10)
    with closing(Room.open(path)) as room:
        with pytest.raises(ValueError,match='30 bytes'):
            winlink(compose('K1ABC','N0CALL','s','hello'*100))
        with pytest.raises(ValueError,match='10 bytes'):
            room.queue(message.Message.compose('a@b',['x@y'],'test','hello'))
        assert not room.outbox()


def test_unkeyed_tail_and_repeated_tries(path):
    msg = compose('N0CALL', ['K1ABC', 'K1DEF'], 's', 'hello')
    with closing(Room.open(path)) as room:
        room.file(winlink(msg), door='operator')
        for tail, state in [(b'x','waiting'), (b'','unconfirmed'), (b'x','unconfirmed')]:
            link = B2FSession('N0CALL', target='K1ABC', inbox_store=InboxStore(room=room), outbox=[msg])
            link.feed(b'[test-1-B2FHM$]\rN0CALL>\r')
            assert link.feed(b'FS Y\r')
            link.unkeyed = tail
            write_inbox(link, path.parent)
            assert {r['target_name']:r['state'] for r in room.outbox()} == {'K1ABC':state, 'K1DEF':'waiting'}
        assert [r[0] for r in room._rows('SELECT outcome FROM attempt ORDER BY id')] == [
            'dropped', 'unconfirmed', 'dropped']


@pytest.mark.parametrize('direct', [None, True, False])
def test_unsigned_welcome_needs_a_trusted_gateway(path, direct):
    from hfmodem.radiopost import wire
    from hfmodem.radiopost.errors import Code
    from hfmodem.radiopost.wire import Pdu

    old = path.parent.parent / 'radiopost'
    vectors.station(old, 'facundo', now=NOW, outgoing=('facundo-direct', 'facundo-to-eoc')).close()
    (old / 'facundo.db').rename(old / 'station.db')
    with closing(Room.open(path, clock=lambda: NOW)) as room:
        room.advance(42)
        caller = Caller(room, 'N0CALL', direct=direct, clock=lambda: NOW)
        _, hello = wire.decode(caller.start()[2:])
        assert hello.cursor == (42 if direct is False else 0)
        assert {r['state'] for r in room.outbox()} == {'offered'}
        first, second = [offer[0] for offer in hello.offers]
        welcome = wire.encode(Pdu.WELCOME, version=1, session=bytes(8), status=wire.READY, time=NOW,
                              online=True, cached=False, accept=[[first, 0]], decline=[[second, Code.ALREADY_HAVE]],
                              waiting=[], more=0)
        response = caller.feed(welcome + wire.encode(Pdu.DONE))
        caller.feed(wire.encode(Pdu.RECEIPT, complete=[first]))
        if direct is False:
            assert not caller.failure and caller.done
            assert {r['state'] for r in room.outbox()} == {'taken'}
        else:
            kind, error = wire.decode(response[2:])
            assert kind == Pdu.ERROR and error.code == Code.CREDENTIAL_REQUIRED
            assert caller.done and not caller.sent and not caller.door.sent
            assert {r['state'] for r in room.outbox()} == {'waiting'}
            assert not room._rows("SELECT 1 FROM attempt WHERE outcome='taken'")


def test_announcements_follow_collectible_copies(path):
    from hfmodem.radiopost.message import Message
    from hfmodem.radiopost.store import Proof

    old = path.parent.parent / 'radiopost'
    vectors.station(old, 'facundo', now=NOW).close()
    (old / 'facundo.db').rename(old / 'station.db')
    with closing(Room.open(path, clock=lambda: NOW)) as room, closing(vectors.station(old, 'ana', now=NOW)) as other:
        peer = other.credential
        account = rp_account(peer.address)
        for box in (parse(peer.address), Box('rp', account.name, 'other.example')):
            msg = Message.compose(room.credential.address, [f'{box.name}@{box.office}'], 'other', 'test')
            room.queue(msg, to=(box,))
        room.file(winlink(compose('N0CALL', ['K1ABC', 'K2ABC@example.org'], 's', 'hello')), door='operator')
        session = room.begin_session('called', peer.operator, NOW)
        room.keep_proof(session, theirs=Proof(peer.raw, b'', b''))
        assert not room.waiting_calls('rp')
        assert room.waiting_calls('wl') == ['K1ABC']
        room.queue(vectors.message('facundo-direct'))
        assert room.waiting_calls('rp') == [peer.operator]
        item, = room.waiting(account, for_door='rp')
        assert not room.waiting_calls()
        room.settle(item.copy_id, 'unconfirmed')
        assert room.waiting_calls() == [peer.operator]
        room.revoke(peer.domain, serial=peer.serial)
        assert not room.waiting_calls()
        assert room.waiting_calls('wl') == ['K1ABC']


@pytest.mark.parametrize('reply', [b'Y', b'-', b'R'])
def test_gateway_after_direct_delivery_retries_only_the_remainder(path, reply):
    from hfmodem.winlink import Attachment, Message, decompress

    original = compose('N0CALL', ['K1ABC', 'K2DEF'], 'Report', 'test', cc=['K3GHI', 'a@example.org'],
                       attachments=[Attachment('map.bin', bytes(range(256)))])
    data = original.render()
    with closing(Room.open(path)) as room:
        room.file(winlink(original), door='operator')
        direct = B2FSession('N0CALL', target='K1ABC', inbox_store=InboxStore(room=room), outbox=[original])
        direct.feed(b'[test-1-B2FHM$]\rN0CALL>\r')
        assert direct.proposals[0].mid == original.mid
        direct.feed(b'FS Y\r')
        direct.feed(b'FF\r')
        write_inbox(direct, path.parent)
        assert room.waiting_calls('wl') == ['K2DEF', 'K3GHI']

    for attempt in range(2):
        with closing(Room.open(path)) as room:
            link = B2FSession('N0CALL', target='N1GATE', inbox_store=InboxStore(room=room), outbox=[original])
            hello = link.feed(b'[WL2K-5.0-B2FHM$]\rN0CALL>\r')
            sent, = link.proposals
            assert f'FC EM {sent.mid} '.encode() in hello
            assert len(sent.mid) == 12 and sent.mid != original.mid
            msg = Message.parse(decompress(sent.blob))
            assert msg.mid == sent.mid and sent.usize == len(msg.render())
            assert msg.get_all('To') == ['K2DEF'] and msg.get_all('Cc') == ['K3GHI', 'SMTP:a@example.org']
            assert msg.body == original.body and msg.attachments == original.attachments
            assert original.render() == data
            assert not room.waiting_calls('wl')
            assert not Door(room, 'wl', None, 'K1ABC').winlink([original], direct=True)
            if attempt == 0:
                offered = sent.mid, sent.blob
                link.feed(b'FS Y\r')
                state = 'unconfirmed'
            else:
                assert (sent.mid, sent.blob) == offered
                link.feed(b'FS ' + reply + b'\r')
                link.feed(b'FF\r')
                state = 'refused' if reply == b'R' else 'taken'
            write_inbox(link, path.parent)
            assert {r['target_name']: r['state'] for r in room.outbox()} == {
                'K1ABC': 'taken', 'K2DEF': state, 'K3GHI': state, 'a': state}
            assert all(r['native'] == original.mid and decompress(r['raw']) == data for r in room.outbox())
            assert len(room._rows("SELECT 1 FROM attempt WHERE station='K1ABC'")) == 1
    with closing(Room.open(path)) as room:
        assert not Door(room, 'wl', None, 'N1GATE').winlink([original], direct=False)


def test_gateway_mid_changes_with_the_recipient_set(path):
    from hfmodem.winlink import Message, decompress

    original = compose('N0CALL', 'K1ABC', 'Report', 'body', cc=['K2DEF', 'K3GHI'])
    with closing(Room.open(path)) as room:
        room.file(winlink(original), door='operator')
        ids = {original.mid}
        for peer, left in [('K1ABC', ['K2DEF', 'K3GHI']), ('K2DEF', ['K3GHI'])]:
            item, = room.waiting(Box('wl', peer), for_door='wl')
            room.settle(item.copy_id, 'taken', station=peer)
            gateway = Door(room, 'wl', None, 'N1GATE')
            offer, = gateway.winlink([original], direct=False)
            assert offer.mid not in ids
            ids.add(offer.mid)
            msg = Message.parse(decompress(offer.blob))
            assert msg.get_all('To') == left[:1] and msg.get_all('Cc') == left[1:]
            gateway.finish()


def test_long_contact_keeps_exclusive_delivery(path):
    box = parse('wl:K1ABC')
    with closing(Room.open(path, clock=lambda: 1)) as first:
        first.file(winlink(compose('N0CALL', box.name, 'News', 'Text')), door='operator')
        item, = first.waiting(box, for_door='wl')
        first._progress(item.copy_id, 'wl', len(item.raw))
        with closing(Room.open(path, clock=lambda: 3700)) as second:
            assert not second.waiting(box, for_door='wl')
            assert first.settle(item.copy_id, 'taken')
            assert second.headers()[0]['state'] == 'taken'


def test_a_named_message_goes_to_a_gateway_with_its_own_greeting(tmp_path):
    named, other = (compose('N0CALL', 'jo@mail.example', subject, 'test') for subject in ('Named', 'Other'))
    with closing(Room.open(tmp_path / 'room.db', mycall='N0CALL')) as room:
        for message in (named, other):
            room.file(winlink(message, operator=True), door='operator')
        offered = Door(room, 'wl', None, 'N1GATE').winlink([named], direct=True, called=True)
        assert [m.mid for m in offered] == [named.mid]
