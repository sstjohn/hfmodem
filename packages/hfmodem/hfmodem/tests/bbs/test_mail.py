# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import base64
from contextlib import closing
import json
import sqlite3
import time
import uuid

import pytest

from hfmodem.bbs.config import BBSConfig
from hfmodem.bbs.core import BBSCore
from hfmodem.bbs.model import Presentation
from hfmodem.bbs.store import Store
from hfmodem.core import config
from hfmodem.mailroom.address import parse
from hfmodem.mailroom.doors import Door
from hfmodem.mailroom.room import Draft, Room, target, winlink
from hfmodem.mailroom.signin import add, hotp
from hfmodem.radiopost.message import Message, open_air
from hfmodem.tests.bbs.test_core import drain
from hfmodem.winlink import Attachment, Message as B2F, compose, decompress


def settle_mail(core):
    for _ in range(3000):
        core.tick()
        if not core.mail.busy and not core._jobs:
            return
        time.sleep(.002)
    pytest.fail('mail request did not complete')


def command(core, text):
    sid = core.session.id
    core.input(sid, uuid.uuid4().hex, text)
    settle_mail(core)
    result = drain(core, sid)
    settle_mail(core)
    return result


def connect(core, call='K1ABC', mode='local', **settings):
    if core.session:
        core.close(core.session.id)
    drain(core, core.open(call, Presentation(**settings), mode=mode))


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setenv('HFMODEM_STATION', str(tmp_path / 'station.toml'))
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('MYCALL', 'N0CALL')
    with Store(tmp_path / 'state') as store, closing(Room.open()) as room:
        core = BBSCore(BBSConfig(state_root=store.root), store)
        connect(core, 'K1ABC-2')
        yield core, room
        core.shutdown()
        if core.mail._executor:
            core.mail._executor.shutdown()
        settle_mail(core)


def send(core, address, subject='Test', body='Hello'):
    assert 'Text.' in command(core, f'MAIL SEND {address} {subject}')
    assert not command(core, body)
    preview = command(core, '/EX')
    assert 'Y/N' in preview
    return command(core, 'Y')


def allow(tmp_path, room, owner='board', networks=('wl',)):
    path = tmp_path / 'station.toml'
    path.write_text(f'''schema=1
[station]
mycall="N0CALL"
control="local"
regulatory="unregulated"
because="offline test"
[rig]
model="ft891"
[audio]
input="none"
output="none"
[mail]
country="US"
email_via=["wl"]
[mail.carry]
from=["{owner}"]
to={json.dumps(networks)}
''')
    room.mail = config.load(path).mail


@pytest.mark.parametrize('owner', ['bbs:W2XYZ', 'rp:club.example/W2XYZ'])
def test_carry_by_mailbox_and_return_to_board(board, tmp_path, owner):
    core, room = board
    allow(tmp_path, room, owner)
    assert 'does not carry' in command(core, 'MAIL SEND wl:K1ABC')
    connect(core, 'W2XYZ')
    account = owner.startswith('rp:')
    if account:
        assert 'does not carry' in command(core, 'MAIL SEND wl:K1ABC')
        key = base64.b32decode(add(room, parse(owner)))
        assert 'Signed in' in command(core, 'MAIL CODE ' + hotp(key, 0))
    assert 'does not carry' in command(core, 'MAIL SEND chat:K1ABC')
    assert 'Subject?' in command(core, 'SEND wl:K1ABC')
    command(core, 'Lunch')
    command(core, 'Noon?')
    preview = command(core, '/EX')
    assert 'Via Winlink' in preview
    assert ('Not carried: office proof.' if account else 'Not carried: nothing.') in preview
    assert not room.outbox()
    assert 'Filed 1' in command(core, 'Y')
    assert command(core, 'STATUS') == '1 wl:K1ABC Waiting'
    door = Door(room, 'wl', parse('wl:N0CALL'), 'K1ABC')
    item, = door.offer()
    sent = B2F.parse(decompress(item.raw))
    assert sent.body.startswith(f'From {owner} by way of N0CALL.'.encode())
    door.took(item, 'taken')
    answer = compose('K1ABC', 'N0CALL', 'Re: ' + sent.subject, 'See you there.')
    assert door.arrived((answer, winlink(answer).raw)).ok
    assert door.arrived((answer, winlink(answer).raw)).duplicate
    connect(core, 'W2XYZ')
    assert command(core, 'MAIL STATUS') == 'No submissions.'
    if account:
        assert command(core, 'READ 3') == 'No such mail.'
    connect(core, 'W2XYZ', 'ssh')
    assert command(core, 'MAIL STATUS') == '1 wl:K1ABC Sent'
    assert '*3 wl:K1ABC Re: Lunch\n' in command(core, 'LIST')
    text = command(core, 'READ 3')
    assert text.startswith('Re: Lunch\nFrom wl:K1ABC') and text.endswith('See you there.')
    reply, = [row for row in room.outbox() if row['answers']]
    assert target(reply) == parse('bbs:W2XYZ') and reply['state'] == 'delivered'
    if account:
        assert 'does not carry' in command(core, 'REPLY 3')
        assert 'Signed in' in command(core, 'CODE ' + hotp(key, 1))
    assert 'Text.' in command(core, 'REPLY 3')
    command(core, 'Thanks')
    assert 'To wl:K1ABC' in command(core, '/EX')
    assert 'Filed 4' in command(core, 'Y')


@pytest.mark.parametrize('steps,address,form', [
    (['1', 'W2XYZ'], 'wl:W2XYZ', 'wl'),
    (['2', 'CLUB.EXAMPLE', 'W2XYZ'], 'rp:club.example/W2XYZ', 'rp'),
    (['3', 'W2XYZ'], 'chat:W2XYZ', 'chat'),
    (['4', 'BOB', 'EXAMPLE.ORG'], 'bob@example.org', 'wl'),
])
def test_board_carry_prompts(board, tmp_path, steps, address, form):
    from hfmodem.rpoffice.store import Office
    from hfmodem.tests.radiopost.test_office import enroll
    core, room = board
    if form == 'rp':
        enroll(Office.setup(tmp_path / 'office', 'example.org', 'N0CALL'), room, 'N0CALL')
    box = parse(address)
    allow(tmp_path, room, networks=[box.net])
    connect(core, mode='sitor')
    for line in ['MAIL SEND', *steps, 'S' * 72, 'HELLO']:
        assert '@' not in command(core, line)
    preview = command(core, '/EX')
    assert address.upper().replace('@', ' AT ') in preview
    assert 'NOT CARRIED' in preview and 'FILE Y/N?' in preview
    if form == 'wl':
        assert 'END OF SUBJECT' in preview
    assert 'FILED 1' in command(core, 'Y')
    assert 'WAITING' in command(core, 'STATUS')
    row, = room.outbox()
    assert target(row) == box and row['form'] == form
    if form == 'rp':
        sent = open_air(row['raw'])
        answer = Message.compose(sent.to[0], [sent.sender], 'Thanks', 'Received', reply_to=sent.content_id)
        session = room.begin_session('called', 'W2XYZ', room._now())
        assert room.receive(answer.content_id, answer.air(), session)
    elif form == 'chat':
        sent = json.loads(row['raw'])
        answer = Draft('chat', 'answer', b'{"body":"Received"}', box, 'callsign',
                       'Re: ' + sent['subject'], room._now(), (parse('chat:N0CALL'),))
        assert room.file(answer, door='chat').ok
    else:
        sent = B2F.parse(decompress(row['raw']))
        answer = compose('W2XYZ' if box.net == 'wl' else address, 'N0CALL', 'Re: ' + sent.subject, 'Received')
        assert room.file(winlink(answer), door='wl').ok
    assert 'RECEIVED' in command(core, 'READ 2')
    reply, = [r for r in room.outbox() if r['answers']]
    assert target(reply) == parse('bbs:K1ABC') and reply['state'] == 'delivered'


def test_invalid_crossing_is_refused_before_confirmation(board, tmp_path):
    core, room = board
    allow(tmp_path, room, networks=['chat'])
    command(core, 'MAIL SEND chat:W2XYZ Test')
    for _ in range(3):
        command(core, 'X' * 160)
    assert '500' in command(core, '/EX')
    assert 'discarded' in command(core, '.cancel')
    assert not room.outbox()


def test_preview_status_kill_and_session_scope(board):
    core, room = board
    assert 'No mail' in command(core, 'MAIL')
    assert 'mailbox' in command(core, 'SEND W2XYZ')
    assert command(core, 'SEND bbs:W2XYZ') == 'Subject?'
    command(core, 'Board test')
    command(core, 'Hello')
    command(core, '.blank')
    assert 'Draft open' in command(core, 'BBS GOODBYE')
    command(core, '73')
    assert command(core, '.preview') == 'Board test\nHello\n\n73'
    assert command(core, '/EX') == 'To bbs:W2XYZ\nHeld until W2XYZ calls\nFile Y/N?'
    assert not room.outbox()
    assert 'Filed 1' in command(core, 'Y')
    assert command(core, 'STATUS') == '1 bbs:W2XYZ Waiting'
    row, = room.outbox()
    assert row['raw'] == b'Hello\n\n73' and row['proof'] == 'callsign'
    connect(core)
    assert command(core, 'MAIL STATUS') == 'No submissions.'
    assert 'Cannot' in command(core, 'KILL 1')
    connect(core, mode='ssh')
    assert 'Waiting' in command(core, 'MAIL STATUS')
    assert 'withdrawn' in command(core, 'KILL 1')
    connect(core, 'W2XYZ')
    assert 'No mail' in command(core, 'MAIL')
    assert 'No such' in command(core, 'READ 1')


@pytest.mark.parametrize('mode', ['rtty', 'sitor', 'baudot'])
def test_uppercase_networks_without_at_and_sign_in(board, mode):
    core, room = board
    secret = base64.b32decode(add(room, parse('bbs:K1ABC')))
    room.card('Club', [parse('rp:club.example/K1ABC')])
    connect(core, mode=mode, page_bytes=79, width=60)
    def say(line):
        assert '@' not in line
        text = command(core, line)
        assert '@' not in text and text == text.upper()
        return text
    assert 'SIGNED IN' in say('MAIL CODE ' + hotp(secret, 0))
    for choice, expected in [('1', 'WL:W2XYZ'), ('2', 'RP:CLUB.EXAMPLE/W2XYZ'),
                             ('3', 'CHAT:W2XYZ'), ('4', 'W2XYZ AT WINLINK.ORG')]:
        assert 'NETWORK?' in say('SEND')
        result = say(choice)
        if choice == '2':
            assert '1 CLUB.EXAMPLE' in result
            result = say('1')
        assert 'NAME?' in result
        if choice == '4':
            assert 'LOWERCASE' in result and 'DOMAIN?' in say('W2XYZ')
        refusal = say('WINLINK.ORG' if choice == '4' else 'W2XYZ')
        assert expected in refusal and 'DOES NOT CARRY' in refusal
    assert not room.outbox()
    for line in ('SEND', '5', 'W2XYZ', 'REPORT', 'ALL WELL', '/EX'):
        say(line)
    assert 'FILED 1' in say('Y')
    connect(core, 'W2XYZ', mode)
    assert 'NO MAIL' in say('MAIL')
    connect(core, 'W2XYZ', 'ssh')
    assert 'ALL WELL' in command(core, 'MAIL READ 1')
    row = room.outbox()[0]
    assert row['state'] == 'delivered' and 'Board read' in row['why']
    assert 'ALL WELL' in command(core, 'MAIL READ 1')


def test_wrong_codes_replay_and_hangup(board):
    core, room = board
    key = base64.b32decode(add(room, parse('bbs:K1ABC')))
    login = 'MAIL CODE ' + hotp(key, 0)
    assert 'Signed in' in command(core, login)
    connect(core)
    for _ in range(2):
        assert command(core, login) == 'Wrong code.'
        assert not core.mail.state.auth.proven
    assert 'Three wrong codes' in command(core, login)
    assert core.session.state == 'closed' and core.mail.state is None


def test_pickup_proof_exact_boxes_and_files(board):
    core, room = board
    room.file(winlink(compose('N0CALL', 'K1ABC', 'Winlink', 'Forecast',
                              attachments=[Attachment('map.png', b'Not displayed')]), operator=True), door='operator')
    room.file(Draft('chat', 'one', json.dumps(dict(body='Sunny')).encode(), parse('chat:W2XYZ'),
                    'callsign', 'Weather', 1, (parse('chat:K1ABC'),)), door='chat')
    for domain in ('club.example', 'other.example'):
        box = parse(f'rp:{domain}/K1ABC')
        msg = Message.compose('w2xyz@club.example', [f'k1abc@{domain}'], domain, 'Private')
        room.file(Draft('rp', msg.content_id.hex(), msg.air(), parse('rp:club.example/W2XYZ'),
                        'rp-session', domain, 2, (box,)), door='rp')
    key = base64.b32decode(add(room, parse('rp:club.example/K1ABC')))
    listing = command(core, 'MAIL')
    assert 'Winlink' in listing and 'Weather' in listing and 'example' not in listing
    assert command(core, 'READ 3') == command(core, 'REPLY 4') == 'No such mail.'
    text = command(core, 'READ 1')
    assert 'Forecast' in text and 'map.png' in text and 'Not displayed' not in text
    assert room.outbox()[0]['state'] == 'collected'
    assert 'wl:N0CALL' in command(core, 'REPLY 1')
    assert 'Sunny' in command(core, 'READ 2')
    assert 'chat:W2XYZ' in command(core, 'REPLY 2')
    assert 'Signed in' in command(core, 'CODE ' + hotp(key, 0))
    assert 'Private' in command(core, 'READ 3')
    assert 'No such' in command(core, 'READ 4')
    send(core, 'bbs:W2XYZ')
    letter = room.outbox()[0]
    assert (letter['net'], letter['proof'], letter['office']) == ('rp', 'office', 'club.example')


@pytest.mark.parametrize('mode', ['vara', 'vchat', 'sitor', 'rtty', 'baudot', 'packet', 'sis'])
def test_station_call_requires_sign_in_for_inbox(board, mode):
    core, room = board
    room.file(winlink(compose('W2XYZ', 'N0CALL', 'Private', 'Weather')), door='wl')
    room.file(Draft('chat', 'chat', b'{"body":"Sunny"}', parse('chat:W2XYZ'), 'callsign',
                    'Private', 1, (parse('chat:N0CALL'),)), door='chat')
    box = parse('rp:club.example/N0CALL')
    key = base64.b32decode(add(room, box))
    msg = Message.compose('w2xyz@club.example', ['n0call@club.example'], 'Private', 'News')
    room.file(Draft('rp', msg.content_id.hex(), msg.air(), parse('rp:club.example/W2XYZ'), 'rp-session',
                    'Private', 2, (box,)), door='rp')
    connect(core, 'N0CALL-7', mode)
    assert 'no mail' in command(core, 'MAIL LIST').lower()
    for n in range(1, 4):
        for verb in ('READ', 'REPLY'):
            assert 'no such mail' in command(core, f'{verb} {n}').lower()
        assert 'cannot withdraw' in command(core, f'KILL {n}').lower()
    assert len(room.inbox(unread=True)) == 3
    assert 'signed in' in command(core, 'CODE ' + hotp(key, 0)).lower()
    assert command(core, 'LIST').lower().count('private') == 3
    connect(core, 'N0CALL', 'local')
    assert 'Weather' in command(core, 'MAIL READ 1')


@pytest.mark.parametrize('authenticated', [False, True])
def test_operator_answer_keeps_the_questions_access(board, authenticated):
    from consolelib import mail
    core, room = board
    key = base64.b32decode(add(room, parse('bbs:K1ABC')))
    if authenticated:
        assert 'Signed in' in command(core, 'MAIL CODE ' + hotp(key, 0))
    send(core, 'bbs:SYSOP', 'Net')
    question, = room.inbox()
    mail.enqueue(room, {parse('bbs:K1ABC'): 'bbs'}, {}, 'Re: Net', 'Tuesday', [], [], parent=question)
    connect(core, 'K1ABC-5', 'vara')
    if authenticated:
        assert 'No mail' in command(core, 'MAIL')
        assert 'No such' in command(core, 'READ 2')
        assert 'Signed in' in command(core, 'CODE ' + hotp(key, 1))
    assert 'Re: Net' in command(core, 'MAIL LIST')
    assert 'Tuesday' in command(core, 'READ 2')


def test_operator_mail_and_spoofing(board):
    core, room = board
    for line in ('SYSOP Question', 'Please reply.', '.send', 'Y'):
        command(core, line)
    question, = room.inbox()
    assert target(question) == parse('bbs:N0CALL') and question['proof'] == 'callsign'
    connect(core, 'N0CALL')
    assert 'No mail' in command(core, 'MAIL')
    assert 'No such' in command(core, 'READ 1')
    connect(core, 'W2XYZ')
    send(core, 'bbs:K1ABC')
    connect(core)
    assert 'unverified' in command(core, 'MAIL READ 2')
    assert 'Text.' in command(core, 'REPLY 2')
    command(core, 'Thanks')
    assert 'To bbs:W2XYZ' in command(core, '/EX')
    command(core, 'Y')
    reply, original = room.outbox()
    assert reply['answers'] == reply['thread'] == original['id']


def test_paging_and_caller_isolation(board):
    core, room = board
    for n in range(7):
        send(core, 'bbs:W2XYZ', f'Question {n}')
    assert 'NEXT' in command(core, 'STATUS')
    connect(core, 'W2XYZ')
    first = command(core, 'MAIL')
    assert 'Question 6' in first and 'Question 1' not in first and 'NEXT' in first
    assert len(first.replace('\n', '\r\n').encode()) <= 256
    assert 'Question 1' in command(core, 'NEXT')
    assert 'No more' in command(core, 'NEXT')
    assert 'Cannot' in command(core, 'KILL 1')


def test_partial_display_does_not_collect_or_release_to_another_door(board):
    core, room = board
    room.file(winlink(compose('N0CALL', 'K1ABC', 'Long', 'Word ' * 500), operator=True), door='operator')
    connect(core, page_bytes=128)
    sid = core.session.id
    core.input(sid, 'read', 'MAIL READ 1')
    settle_mail(core)
    event, = core.poll(sid)
    assert event.more
    core.output_done(sid, event.output_id)
    assert not room.waiting(parse('wl:K1ABC'), for_door='wl')
    command(core, 'BBS SKIP')
    assert room.outbox()[0]['state'] == 'waiting'
    assert command(core, 'READ 1').count('Word') == 500
    assert room.outbox()[0]['state'] == 'collected'


@pytest.mark.parametrize('after_commit', [False, True])
def test_failure_and_idempotent_retry(board, monkeypatch, after_commit):
    core, room = board
    for line in ('MAIL SEND bbs:W2XYZ Test', 'hello', '/EX'):
        command(core, line)
    box = core.mail.state
    def fail(draft):
        if after_commit:
            submit(draft)
        raise sqlite3.OperationalError('disk full')
    submit = box.submit
    with monkeypatch.context() as patch:
        if after_commit:
            patch.setattr(box, 'submit', fail)
        else:
            patch.setattr(box.room, '_remember', lambda *args: fail(None))
        assert 'Not confirmed' in command(core, 'Y')
    assert len(room.outbox()) == int(after_commit)
    assert 'Filed 1' in command(core, 'Y')
    assert len(room.outbox()) == 1


def test_cancel_and_size_limit(board):
    core, room = board
    command(core, 'MAIL SEND bbs:W2XYZ Test')
    for _ in range(8):
        command(core, 'x' * 255)
    assert '2048' in command(core, 'xx')
    command(core, '/EX')
    assert 'discarded' in command(core, 'N')
    assert not room.outbox()


def test_local_terminal_can_type_ahead_without_losing_lines(board):
    from io import StringIO
    from hfmodem.bbs.frontends.local import run
    core, room = board
    core.close(core.session.id)
    output = StringIO()
    lines = 'MAIL\nSEND\n5\nW2XYZ\nWeather\nClear\n/EX\nY\nSTATUS\nG\n'
    assert run(core, 'K1ABC', incoming=StringIO(lines), outgoing=output) == 0
    assert '1 bbs:W2XYZ Waiting' in output.getvalue()
    assert room.outbox()[0]['raw'] == b'Clear'


def test_drop_after_confirmation_keeps_submission_and_resets_access(board):
    core, room = board
    key = base64.b32decode(add(room, parse('bbs:K1ABC')))
    for line in ('MAIL CODE ' + hotp(key, 0), 'SEND bbs:W2XYZ Hello', '73', '/EX'):
        command(core, line)
    sid = core.session.id
    assert core.input(sid, 'confirm', 'Y')
    core.close(sid)
    core.mail._executor.submit(lambda: None).result(timeout=3)
    connect(core)
    assert 'No submissions' in command(core, 'MAIL STATUS')
    assert len(room.outbox()) == 1
    assert 'Signed in' in command(core, 'CODE ' + hotp(key, 1))
    assert '1 bbs:W2XYZ Waiting' in command(core, 'STATUS')
