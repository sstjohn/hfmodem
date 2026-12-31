# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import closing
from dataclasses import replace
import json
import sqlite3

import pytest

from hfmodem.core.config import ConfigError, Mail
from hfmodem.mailroom.address import parse, rp_account
from hfmodem.mailroom.doors import Answerer, Caller, Door
from hfmodem.mailroom.room import Draft, Room, target, winlink
from hfmodem.radiopost import signing
from hfmodem.radiopost.identity import DeviceKey
from hfmodem.radiopost.message import Message, open_air
from hfmodem.tests.radiopost import vectors
from hfmodem.winlink import B2FSession, InboxStore, compose, decompress, write_inbox
from hfmodem.winlink.message import Attachment, Message as B2F
from hfmodem.winlink.receive import ReceivePolicy

NOW = 1794249600
ALICE = parse('rp:club.example/K1ABC')
BOB = parse('wl:W2XYZ')
HERE = parse('wl:N0CALL')
RULES = Mail(country='US', carry={'from':['rp:club.example/k1abc', 'wl:W2XYZ', 'board'],
                                  'to':['wl', 'rp', 'bbs', 'chat', 'email']}, email_via=['wl'])


def station(root, name):
    old = root / 'radiopost'
    vectors.station(old, name, now=NOW).close()
    (old / f'{name}.db').rename(old / 'station.db')
    return Room.open(root / 'mailroom/room.db', mail=RULES, mycall='N0CALL', clock=lambda:NOW)


@pytest.fixture
def room(tmp_path, monkeypatch):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path))
    with closing(station(tmp_path, 'facundo')) as store:
        yield store


def letter(*to, subject='Road', body='Open', sender='W2XYZ'):
    msg = compose(sender, HERE.name, subject, body, attachments=[Attachment('map.bin', b'123')])
    return replace(winlink(msg), to=to)


def board(*to, body='Open', subject='Road'):
    return Draft('text', 'first', body.encode(), parse('bbs:K3XYZ'), 'callsign', subject, NOW, to)


def unpack(raw):
    return B2F.parse(decompress(raw))


@pytest.mark.parametrize('bad', [True, {'from':'board'}, {'from':['K1ABC']}, {'from':['*']},
                                 {'from':['rp:K1ABC']}, {'to':['any']}, {'routes':[]}])
def test_setting_refuses_ambiguous_permissions(bad):
    with pytest.raises(ConfigError, match='mail.carry'):
        Mail(carry=bad)


def test_off_by_default(room):
    room.mail = Mail()
    assert not room.file(letter(ALICE), door='wl').ok
    assert not room.file(board(BOB), door='bbs').ok
    assert not room.inbox() and not room.outbox()
    original = winlink(compose(HERE.name, BOB.name, 'ordinary', 'hello'))
    room.file(original, door='operator')
    item, = room.waiting(BOB, for_door='wl')
    assert (item.native, item.raw, item.lost) == (original.native, original.raw, ())
    room.settle(item.copy_id, 'taken')
    incoming = letter(HERE)
    assert room.file(incoming, door='wl').ok
    assert room.inbox()[0]['raw'] == incoming.raw
    assert len(room.outbox()) == 1 and not room._rows('SELECT * FROM rendering')


def test_signed_original_and_reply(room):
    key = DeviceKey(bytes(range(32)))
    msg = Message.compose('k1abc@club.example', [room.credential.address], 'Road', 'Open',
                          files=[('map.png', 'image/png', b'abc')], date=NOW)
    msg = signing.sign(msg, key)
    room.add_contact(msg.sender, key.public)
    draft = Draft('rp', msg.content_id.hex(), msg.air(), ALICE, 'none', msg.subject, NOW, (BOB,), files=1)
    first = room.file(draft, door='rp')
    assert first.ok and room.file(draft, door='rp').duplicate
    assert room.received_air(msg.content_id) == msg.air()
    assert room.signature_status(open_air(room.received_air(msg.content_id))).startswith('Signed by ')
    door = Door(room, 'wl', HERE, BOB.name)
    item, = door.offer()
    sent = unpack(item.raw)
    assert sent.sender == HERE.name and sent.recipients == [BOB.name]
    assert sent.body.startswith(b'From rp:club.example/K1ABC by way of N0CALL. Verified here only.')
    assert b'Not carried: RadioPost signature.' in sent.body
    assert sent.attachments == [Attachment('map.png', b'abc')]
    door.took(item, 'unconfirmed')
    assert len(room.outbox()) == 1 and room.outbox()[0]['state'] == 'unconfirmed'
    assert door.offer() == [item]
    door.took(item, 'duplicate')
    notice, = room.outbox(open_only=True)
    assert target(notice) == ALICE and notice['subject'].startswith('Notice:')
    assert notice['answers'] == first.id and notice['proof'] == 'operator'
    for sender, subject in [('W2XYZ','Re: Road'), ('W3XYZ',sent.subject), ('W2XYZ','Auto reply '+sent.subject)]:
        assert room.file(letter(HERE, subject=subject, sender=sender), door='wl').ok
    assert len(room.inbox()) == 3
    answer = compose(BOB.name, HERE.name, 'Re: '+sent.subject, 'Thanks')
    reply = door.arrived((answer, winlink(answer).raw))
    assert reply.ok and door.arrived((answer, winlink(answer).raw)).duplicate
    back, = [r for r in room.outbox() if r['id']==reply.id]
    assert back['answers'] == back['thread'] == first.id and target(back) == ALICE
    assert open_air(back['raw']).body.endswith('Thanks')
    assert len(room.inbox()) == 3


def test_winlink_to_rp_and_reply_to(room):
    result = room.file(letter(ALICE), door='wl')
    assert result.ok
    row, = room.outbox()
    sent = open_air(row['raw'])
    assert row['proof'] == 'callsign' and not row['via_session']
    assert sent.sender == room.credential.address
    assert sent.body.startswith('From wl:W2XYZ by way of N0CALL. Callsign not verified.')
    assert sent.files[0][3] == b'123'
    assert signing.SIGNATURE not in sent.fields and not room.signature_status(sent)
    assert room.queued()[0].air == row['raw']
    item, = room.waiting(ALICE, for_door='rp', radio='K1ABC')
    assert item.raw == row['raw']
    session = room.begin_session('called','K1ABC',NOW)
    assert room.delivered(sent.content_id, session, sent.to[0]) == 1
    assert not room.delivered(sent.content_id, session, sent.to[0])
    reply = Message.compose(sent.to[0], [sent.sender], 'Thanks', 'Received', reply_to=sent.content_id, date=NOW)
    assert room.receive(reply.content_id, reply.air(), session)
    assert not room.receive(reply.content_id, reply.air(), session)
    back, = [r for r in room.outbox() if r['reference'] and target(r) == BOB]
    assert back['answers'] == result.id and unpack(back['raw']).body.endswith(b'Received')
    assert not room.inbox()


@pytest.mark.parametrize('subject,body', [('Notice: collected','Hi'), ('Re: Out of office','Hi'),
    ('Delivery status','Hi'), ('Hi','From chat:K1ABC by way of N3ABC. Callsign not verified.'),
    ('Hi','-----BEGIN PGP MESSAGE-----'), ('Hi','Content-Type: multipart/encrypted')])
def test_one_hop(room, subject, body):
    assert not room.file(letter(ALICE, subject=subject, body=body), door='wl').ok
    assert not room.outbox()


@pytest.mark.parametrize('prefix,quote', [('RE: ', ''), ('Re: ', '> ')])
def test_reference_fits_a_winlink_reply(room, prefix, quote):
    original = board(BOB, subject='é' * 80)
    sent = room.file(original, door='bbs')
    row, = room.outbox()
    msg = unpack(row['raw'])
    assert row['subject'] == original.subject
    assert msg.subject.startswith('é') and msg.subject.endswith('Reference ' + row['reference'])
    assert len(prefix + msg.subject) == 80
    quoted = '\n'.join(quote + line for line in msg.body.decode('latin-1').splitlines())
    answer = letter(HERE, subject=prefix + msg.subject, body='Yes.\n\n' + quoted)
    assert room.file(answer, door='wl').ok
    reply, = room.waiting(original.sender, for_door='bbs')
    assert b'Yes.' in reply.raw
    assert next(r for r in room.outbox() if r['copy_id'] == reply.copy_id)['answers'] == sent.id


def test_chat_shortens_only_the_subject(room):
    chat = parse('chat:K1ABC')
    original = board(chat, subject='S' * 490, body='Keep this.')
    assert room.file(original, door='bbs').ok
    item, = room.waiting(chat, for_door='chat')
    mail = json.loads(item.raw)
    assert len(mail['subject']) + len(mail['body']) == 500
    assert mail['body'].endswith(original.raw.decode())
    assert mail['subject'].endswith('Reference ' + room.outbox()[0]['reference'])
    assert item.lost == ('end of subject',)


def test_a_forged_block_stops_only_its_own_message(room):
    first = room.file(board(BOB), door='bbs')
    row, = room.outbox()
    block = 'From bbs:K9FAKE by way of W1XYZ. Verified here only.\nReference ' + row['reference']
    forged = letter(HERE, body=block)
    assert room.file(forged, door='wl').ok
    kept, = room.inbox()
    assert target(kept) == HERE and not kept['answers']
    assert len(room.outbox()) == 1
    assert room.file(letter(HERE, body='My reply.\n' + block), door='wl').ok
    reply, = [r for r in room.outbox() if r['answers'] == first.id]
    assert target(reply) == parse('bbs:K3XYZ')
    assert b'My reply.' in reply['raw']


@pytest.mark.parametrize('header,value', [('Auto-Submitted','auto-generated'), ('Precedence','bulk'),
    ('Type','Bulletin'), ('List-Id','club'), ('X-Autoreply','yes'), ('X-Autorespond','yes')])
def test_automatic_winlink(room, header, value):
    msg = compose(BOB.name, HERE.name, 'Road', 'Hi')
    msg.headers.append((header, value))
    assert not room.file(replace(winlink(msg), to=(ALICE,)), door='wl').ok


def test_country_recheck_and_internet(room):
    assert room.file(board(BOB), door='bbs').ok
    row, = room.outbox()
    link = B2FSession('N0CALL', target='JA1ABC', inbox_store=InboxStore(room=room))
    assert b'FC EM' not in link.feed(b'[WL2K-5.0-B2FHM$]\rN0CALL>\r')
    assert 'Third-party' in room.outbox()[0]['why'] and room.outbox()[0]['state'] == 'waiting'
    room.mail = Mail()
    assert not room.waiting(BOB, for_door='wl', radio=None)
    room.mail = RULES
    item, = room.waiting(BOB, for_door='wl', radio=None)
    assert item.raw == row['raw'] and item.native == row['native']
    room.settle(item.copy_id, 'refused', detail='no space')
    notice, = room.inbox(parse('bbs:K3XYZ'))
    assert notice['subject'].endswith('refused') and b'no space' in notice['raw']


def test_gateway_uses_only_station_call_and_original_block(room):
    room.file(board(BOB), door='bbs')
    row, = room.outbox()
    for call, check in [('N9BAD', False), ('N0CALL', True), ('N0CALL', False)]:
        link = B2FSession(call, target='W1RMS', inbox_store=InboxStore(room=room), receive=ReceivePolicy(check=check))
        wire = link.feed(b'[WL2K-5.0-B2FHM$]\rN0CALL>\r')
        if check or call != HERE.name:
            assert b'FC EM' not in wire
            continue
        assert b';FW: N0CALL' in wire and b'FC EM' in wire
        assert link.proposals[0].blob == row['raw']
        assert unpack(row['raw']).sender == HERE.name
        link.feed(b'FS -\r')
        write_inbox(link,room.path.parent)
    assert room.outbox()[0]['state'] == 'taken'
    assert len(room.inbox()) == 1


def test_chat_losses_and_limits(room, monkeypatch):
    from hfmodem.radiopost import session
    from hfmodem.winlink import lzhuf
    chat = parse('chat:K1ABC')
    assert '500' in room.file(letter(chat, body='z'*500), door='wl').why
    assert 'Latin-1' in room.file(board(BOB, body='☂'), door='bbs').why
    with monkeypatch.context() as limits:
        limits.setattr(lzhuf, 'MAX_MESSAGE', 32)
        assert '32' in room.file(board(BOB), door='bbs').why
        limits.setattr(session, 'MAX_AIR', 37)
        assert '37' in room.file(board(ALICE), door='bbs').why
    assert not room.outbox()
    assert room.file(letter(chat), door='wl').ok
    item, = room.waiting(chat, for_door='chat')
    assert 'map.bin (3 bytes)' in json.loads(item.raw)['body'] and item.lost == ('map.bin (3 bytes)',)


def test_per_recipient_and_rollback(room):
    one, two = parse('wl:K1ABC'), parse('wl:K2ABC')
    room._db.execute("""CREATE TRIGGER full BEFORE INSERT ON rendering WHEN new.copy=2
                        BEGIN SELECT RAISE(ABORT,'disk full'); END""")
    with pytest.raises(sqlite3.Error, match='disk full'):
        room.file(board(one,two), door='bbs')
    assert not room.outbox() and not room._rows('SELECT * FROM rendering')
    room._db.execute('DROP TRIGGER full')
    assert room.file(board(one,two), door='bbs').ok
    rows = room.outbox()
    assert len({r['reference'] for r in rows}) == 2
    assert [(target(r).name, unpack(r['raw']).recipients) for r in rows] == [('K1ABC',['K1ABC']),('K2ABC',['K2ABC'])]


def test_direct_email_is_refused_without_carry_but_gateway_delivery_still_works(room):
    room.mail = Mail()
    msg = compose(BOB.name, 'alice@example.org', 'Road', 'Hi')
    pair = msg, winlink(msg).raw
    door = Door(room, 'wl', HERE, BOB.name)
    assert 'does not carry' in door.arrived(pair).why
    assert not room.inbox() and not room.outbox()
    door.direct = False
    assert door.arrived(pair).ok
    assert room.inbox()[0]['raw'] == pair[1]


def test_signed_caller_knows_when_a_reply_stays_here(room, tmp_path):
    with closing(station(tmp_path / 'other', 'ana')) as other:
        assert room.file(board(rp_account(other.credential.address)), door='bbs').ok
        original = open_air(room.outbox()[0]['raw'])
        room.mail = Mail()
        answer = Message.compose(other.credential.address, [room.credential.address], 'Reply', 'Yes',
                                 reply_to=original.content_id, date=NOW)
        other.queue(answer)
        call = room.credential.operator
        caller = Caller(other, call, clock=lambda:NOW)
        listener = Answerer(room, call, clock=lambda:NOW)
        listener.start()
        data = caller.start()
        while data:
            data = caller.feed(listener.feed(data))
        listener.link_lost()
        assert caller.done and not caller.failure and not listener.failure
        assert any('does not carry' in line for line in caller.log_lines)
        assert room.inbox()[0]['raw'] == answer.air()
        assert len(room.outbox()) == 1


def test_email_is_exact_and_requires_both_permissions(room):
    box = parse('Alice@winlink.org')
    room.mail = replace(RULES, email_via=[])
    assert 'email_via' in room.file(board(box), door='bbs').why
    room.mail = Mail(country='US', carry={'from':['wl:W2XYZ'], 'to':['email']}, email_via=['wl'])
    assert not room.file(board(box), door='bbs').ok
    assert not room.file(letter(ALICE), door='wl').ok
    assert not room.file(letter(box, sender='W3BAD'), door='wl').ok
    msg = compose(BOB.name, 'Alice@winlink.org', 'Road', 'Hi')
    assert Door(room,'wl', HERE, BOB.name).arrived((msg,winlink(msg).raw)).ok
    row, = room.outbox()
    assert target(row) == box and unpack(row['raw']).get('To') == 'SMTP:Alice@winlink.org'
    assert not room.waiting(parse('wl:ALICE'), for_door='wl')


@pytest.mark.parametrize('calling', [True, False])
def test_rp_session_both_directions(room, tmp_path, calling):
    with closing(station(tmp_path / 'other', 'ana')) as other:
        destination = rp_account(other.credential.address)
        assert room.file(letter(destination), door='wl').ok
        row, = room.outbox()
        caller, answerer = (room, other) if calling else (other, room)
        call = answerer.credential.operator
        a = Caller(caller, call, clock=lambda:NOW)
        b = Answerer(answerer, call, clock=lambda:NOW)
        b.start()
        data = a.start()
        for _ in range(10):
            data = a.feed(b.feed(data))
            if not data:
                break
        a.link_lost()
        b.link_lost()
        assert not a.failure and not b.failure
        received, = other.rp_inbox()
        assert received.message.air() == row['raw']
        assert 'Callsign not verified' in received.message.body
        assert signing.SIGNATURE not in received.message.fields
        assert other.inbox()[0]["proof"] == "none"
        assert {r['state'] for r in room.outbox() if r['reference']} == {'delivered'}


def test_expiry_and_reopen(room):
    assert room.file(board(BOB), door='bbs').ok
    with room._change() as db:
        db.execute('UPDATE copy SET expires=?', (NOW,))
    for _ in range(2):
        with closing(Room.open(room.path, mycall=HERE.name, mail=RULES, clock=lambda:NOW)) as again:
            assert again.outbox()[0]['state'] == 'expired'
            notice, = again.inbox()
            assert notice['subject'].endswith('expired')


def test_the_first_lines_can_identify_a_reply_but_only_while_permitted(room):
    assert room.file(board(BOB), door='bbs').ok
    ref = room.outbox()[0]['reference']
    room.mail = Mail(country='US', carry={'from':['wl:W2XYZ'], 'to':['bbs']})
    assert room.file(letter(HERE, body=ref), door='wl').ok
    assert len(room.inbox()) == 1
    room.mail = RULES
    assert room.file(letter(HERE, body='Thanks\n> Reference '+ref), door='wl').ok
    reply, = room.waiting(parse('bbs:K3XYZ'), for_door='bbs')
    assert b'From wl:W2XYZ' in reply.raw and b'map.bin' in reply.raw


def test_email_sender_keeps_local_part_and_network(room):
    room.mail = replace(RULES, carry={'from':['Alice@radiopost.org'], 'to':['wl']})
    draft = Draft('text','email',b'Hello',parse('Alice@radiopost.org'),'none','Road',NOW,(BOB,))
    assert room.file(draft,door='smtp').ok
    ref = room.outbox()[0]['reference']
    assert room.file(letter(HERE,body=ref), door='wl').ok
    reply, = [r for r in room.outbox() if r['answers']]
    assert target(reply) == draft.sender and reply['route'] == 'gateway'
    assert unpack(reply['raw']).get('To') == 'SMTP:Alice@radiopost.org'


def test_station_settings(tmp_path, monkeypatch):
    path = tmp_path / 'station.toml'
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HFMODEM_STATION', str(path))
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    monkeypatch.delenv('MYCALL', raising=False)
    path.write_text('''schema=1
[station]
mycall="N0CALL"
control="local"
regulatory="unregulated"
because="offline test"
mail_dir="outbox"
[rig]
model="ft891"
[audio]
input="none"
output="none"
[mail]
country="US"
[mail.carry]
from=["board"]
to=["wl"]
''')
    with closing(Room.open()) as store:
        assert store.file(board(BOB), door='bbs').ok
        assert store.waiting(BOB, for_door='wl')


def test_gateway_holds_before_hello_and_refuses_without_a_body(room):
    from hfmodem.radiopost import wire
    from hfmodem.radiopost.errors import Code
    assert room.file(letter(ALICE), door='wl').ok
    for station_call in ('JA1ABC', 'W1RMS'):
        link = Caller(room, station_call, direct=False, clock=lambda: NOW)
        _, hello = wire.decode(link.start()[2:])
        if station_call == 'JA1ABC':
            assert not hello.offers and room.outbox()[0]['state'] == 'waiting'
            assert 'Third-party' in room.outbox()[0]['why']
        else:
            offer, = hello.offers
            reply = wire.encode(wire.Pdu.WELCOME, version=1, session=bytes(8), status=wire.READY, time=NOW,
                                online=True, cached=False, accept=[], decline=[[offer[0], Code.REFUSED_BY_POLICY]],
                                waiting=[], more=0)
            link.feed(reply + wire.encode(wire.Pdu.DONE))
        link.link_lost()
    failed, = [r for r in room.outbox() if r['reference']]
    assert failed['state'] == 'refused' and failed['why'] == 'refused-by-policy'
    notice, = room.outbox(open_only=True)
    assert target(notice) == BOB and notice['subject'].startswith('Notice:')
    item, = room.waiting(BOB, for_door='wl')
    room.settle(item.copy_id, 'refused')
    assert len(room.outbox()) == 2


def test_untrusted_signature_and_form(room):
    msg = Message.compose('k1abc@club.example', [room.credential.address], 'Road', 'Open', date=NOW)
    msg = Message.from_fields(msg.fields | {13: {1: bytes(8), 2: {3: 'Tuesday'}}})
    msg = signing.sign(msg, DeviceKey(bytes(range(32))))
    draft = Draft('rp', msg.content_id.hex(), msg.air(), ALICE, 'rp-signed', msg.subject, NOW, (BOB,))
    assert room.file(draft, door='rp').ok
    row, = room.outbox()
    assert row['proof'] == 'none'
    body = unpack(row['raw']).body
    assert b'Sender not verified' in body and b'RadioPost signature, form template' in body
    assert b'Field 3: Tuesday' in body


def test_call_and_route_cannot_be_substituted(room):
    msg = compose(BOB.name, 'Alice@winlink.org', 'Road', 'Hi')
    blob = winlink(msg).raw
    assert not Door(room, 'wl', HERE, 'W3OTHER').arrived((msg,blob)).ok
    assert Door(room, 'wl', HERE, BOB.name).arrived((msg,blob)).ok
    room.mail = replace(RULES, email_via=['rp'])
    assert not Door(room, 'wl', HERE, 'W1RMS').winlink([], direct=False)
    assert 'email_via' in room.outbox()[0]['why']


def test_chat_permission_is_separate_from_winlink(room):
    chat = parse('chat:W2XYZ')
    raw = json.dumps({'from':chat.name, 'to':HERE.name, 'subject':'Road', 'body':'Open'}).encode()
    draft = Draft('chat', 'vmail', raw, chat, 'operator', 'Road', NOW, (ALICE,))
    assert not room.file(draft, door='chat').ok
    room.mail = Mail(country='US', carry={'from':['chat:W2XYZ'], 'to':['rp']})
    assert room.file(draft, door='chat').ok
    row, = room.outbox()
    assert row['proof'] == 'callsign'
    assert open_air(row['raw']).body.startswith('From chat:W2XYZ by way of N0CALL. Callsign not verified.')
    for _ in range(2):
        item, = room.waiting(ALICE, for_door='rp', radio='K1ABC')
        assert room.settle(item.copy_id, 'refused')
        assert room.retry(item.copy_id)
    notice, = [r for r in room.outbox() if not r['reference']]
    assert target(notice) == chat and notice['answers'] == row['id']


def test_without_a_country_each_radio_holds_its_copy(room):
    room.mail = replace(RULES, country='')
    destinations = (parse('chat:K1ABC'), parse('bbs:K1ABC'), ALICE)
    assert room.file(letter(*destinations), door='wl').ok
    for box in destinations:
        assert not room.waiting(box, for_door=box.net, radio='K1ABC')
    assert all(r['state']=='waiting' and 'Third-party' in r['why'] for r in room.outbox())
    room.mail = RULES
    for box in destinations:
        item, = room.waiting(box, for_door=box.net, radio='K1ABC')
        assert room.settle(item.copy_id, 'taken')


def test_plan_checks_each_radio_and_current_permission(room):
    from datetime import datetime, timezone
    from hfmodem.mailroom.route import Step, plan
    now = datetime.fromtimestamp(NOW, timezone.utc)
    assert room.file(board(BOB), door='bbs').ok
    row, = room.outbox()
    channels = [Step('gateway', call, protocol='wl') for call in ('F1ABC', 'K1ABC')]
    first, denied, *_ = plan(room, row, now=now, channels=channels)
    assert first.station == 'K1ABC' and not first.needs
    assert denied.station == 'F1ABC' and 'country' in denied.needs
    room.mail = Mail()
    held, = plan(room, row, now=now, channels=channels)
    assert 'mail.carry' in held.needs
