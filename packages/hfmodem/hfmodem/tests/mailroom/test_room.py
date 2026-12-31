# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3

import pytest

from hfmodem.mailroom.address import Box, Incomplete, NotAnAddress, parse, show
from hfmodem.mailroom.room import Room, winlink, target
from hfmodem.radiopost.identity import OfficeKey
from hfmodem.radiopost.message import Message
from hfmodem.radiopost.store import Store
from hfmodem.winlink import compose, decompress


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('HFMODEM_STATION', str(tmp_path / 'station.toml'))
    monkeypatch.setenv('HOME', str(tmp_path))
    return tmp_path / 'mailroom/room.db'


def test_forms():
    for written in ('wl:K1ABC-7', 'chat:K1ABC/P', 'bbs:K1ABC', 'rp:club.org/K1ABC/P'):
        assert show(parse(written.lower())) == written
    assert show(parse(r'rp:RadioPost.org\w9ssj/p')) == 'rp:radiopost.org/W9SSJ/P'
    for domain in ('radiopost.org', 'winlink.org'):
        assert parse('X@' + domain.upper()) == Box('email', 'X', domain)
    with pytest.raises(Incomplete) as error:
        parse('rp:K1ABC', known=[parse('rp:a/k1abc'), parse('rp:b/k1abc'), parse('wl:K1ABC')])
    assert [b.office for b in error.value.known] == ['a', 'b']
    for word in ('K1ABC', 'rp:radiopost.org', 'wl:x@winlink.org', 'rp:/name', '@example.org'):
        with pytest.raises(NotAnAddress):
            parse(word)


def test_copies_and_read_state(path):
    draft = winlink(compose('K1ABC', 'N0CALL', 'A', 'body'))
    with closing(Room.open(path)) as room:
        assert room._db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
        assert room._db.execute('PRAGMA synchronous').fetchone()[0] == 2
        if os.name == 'posix':
            assert path.stat().st_mode & 0o777 == 0o600
        assert room.file(draft, door='wl').ok
        assert room.file(draft, door='wl').duplicate
        row, = room.inbox(unread=True)
        assert row['thread'] == row['id']
        assert room.read(row['id'], target(row))['raw'] == draft.raw
        assert not room.inbox(unread=True)
        assert not room.file(replace(draft, native='other', to=(parse('chat:N0CALL'),)), door='wl').ok
        assert room.known('wl', 'other') is None


def test_rollback_on_second_copy(path):
    with closing(Room.open(path)) as room:
        room._db.execute("""CREATE TRIGGER full BEFORE INSERT ON copy WHEN NEW.name='K1BBB'
            BEGIN SELECT RAISE(ABORT,'disk full'); END""")
        with pytest.raises(sqlite3.Error, match='disk full'):
            room.file(winlink(compose('K1ABC', ['K1AAA','K1BBB'], 'test', 'body')), door='operator')
        assert not room.outbox() and not room.book()
        assert not room._rows('SELECT * FROM message')


def test_second_open_waits_for_inbox_import(path, tmp_path, monkeypatch, capsys):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from hfmodem.mailroom import migrate
    folder = tmp_path / 'mail'
    folder.mkdir()
    (folder / 'old.b2f').write_bytes(compose('K1ABC', 'N0CALL', 'Weather', 'rain').render())
    entered, release = Event(), Event()

    def compress(message):
        with closing(sqlite3.connect(path, timeout=0)) as db:
            db.execute('BEGIN IMMEDIATE')
        entered.set()
        assert release.wait(5)
        return winlink(message)

    def open_inbox():
        with closing(Room.open(path)) as room:
            return [r['subject'] for r in room.inbox()]

    monkeypatch.setattr(migrate, 'winlink', compress)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(open_inbox)
        assert entered.wait(5)
        second = pool.submit(open_inbox)
        with pytest.raises(TimeoutError):
            second.result(timeout=.5)
        release.set()
        assert first.result() == second.result() == ['Weather']
    assert capsys.readouterr().err.splitlines() == ['Waiting for mail import to finish.']


def test_old_mail_and_later_drop(path, tmp_path, capsys):
    letter = compose('K1ABC', 'N0CALL', 'Weather', 'rain', mid='OLD')
    for name in ('working/x/arms/y/mail','vmail','outbox/sent','winlink'):
        (tmp_path / name).mkdir(parents=True)
    folder = tmp_path / 'working/x/arms/y/mail'
    (folder / 'OLD.b2f').write_bytes(letter.render())
    (folder / 'MID.partial.lzh').write_bytes(b'part')
    (folder / 'MID.partial.resumes').write_text('2')
    (tmp_path / 'winlink/read.json').write_text('{"OLD": "then"}')
    (tmp_path / 'outbox/sent/DONE.b2f').write_bytes(compose('N0CALL','K1AAA','sent','a',mid='DONE').render())
    (folder / 'broken.b2f').write_bytes(b'bad')
    (tmp_path / 'vmail/bad.json').write_text('{')
    (tmp_path / 'vmail/ok.json').write_text(json.dumps({
        'from':'K1ABC','to':'N0CALL','direction':'in','utc':'2025-01-01','subject':'Hi','body':'text'}))
    before = {p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    with closing(Room.open(path, outbox=tmp_path / 'outbox')) as room:
        assert not room._get('migrated')
        assert len(room.inbox()) == 2
        assert room.partial('other', 'MID') == b'part'
        assert room.inbox(parse('wl:N0CALL'))[0]['state'] == 'read'
        assert room.outbox()[0]['state'] == 'taken'
    errors = capsys.readouterr().err
    assert 'broken.b2f' in errors and 'bad.json' in errors
    drop = tmp_path / 'outbox/renamed.b2f'
    drop.write_bytes(compose('N0CALL','K1AAA','news','b',mid='NEW').render())
    for _ in range(2):
        with closing(Room.open(path, outbox=tmp_path / 'outbox')) as room:
            row, = room.outbox(open_only=True)
            assert row['native'] == 'NEW' and decompress(row['raw']) == drop.read_bytes()
            assert len(room.inbox()) == 2
    assert before == {p:p.read_bytes() for p in before}


def test_radiopost_retains_identity_state_and_air(path, tmp_path):
    old = tmp_path / 'radiopost/station.db'
    with closing(Store(old)) as store:
        store.advance(19)
        store._set('device', bytes(range(32)))
        session = store.begin_session('caller', 'K1BBB', 1)
        msg = Message.compose('a@club.org',['b@club.org','c@club.org'],'Hi','test')
        store.queue(msg)
        store.delivered(msg.content_id, session, 'b@club.org')
        store.receive(msg.content_id, msg.air(), session)
        store.mark_read(msg.content_id)
        store.keep_piece('peer', b'id', 12, 0, b'hello')
    before = old.read_bytes()
    for _ in range(2):
        with closing(Room.open(path)) as room:
            assert room.cursor == 19 and room._get('device') == bytes(range(32))
            assert room.assembled('peer', b'id') == b'hello'
            assert room.queued()[0].waiting_for == ['c@club.org']
            assert room.received_air(msg.content_id) == msg.air()
            assert room.rp_inbox()[0].read
            assert room.outgoing().__next__()[2][0][2] == 'K1BBB'
    assert old.read_bytes() == before


def test_call_help_before_station_setup(path, tmp_path):
    import subprocess
    import sys
    (tmp_path / 'station.toml').write_text('schema=1\n[station]\nmycall="N0CALL"\n')
    result = subprocess.run([sys.executable, '-m', 'hfmodem', 'mail', 'call', '--help'],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert 'hfmodem mail out' in result.stdout and 'hfmodem mail plan' in result.stdout
    assert not path.exists()


def test_operator(path, tmp_path, monkeypatch, capsys):
    from hfmodem import cli
    from consolelib import mail
    station = tmp_path / 'station.toml'
    station.write_text('schema=1\n[station]\nmycall="N0CALL"\ncontrol="local"\nregulatory="unregulated"\nbecause="offline test"\nmail_dir="outbox"\n[rig]\nmodel="ft891"\n[audio]\ninput="none"\noutput="none"\n')
    monkeypatch.setattr(mail.sys.stdin, 'isatty', lambda: False)
    monkeypatch.setenv('HFMODEM_CONSOLE_DIRECT', '1')
    for word, why in [('K1ABC','wl:CALL'), ('rp:K1ABC','office'), ('x@winlink.org','email_via')]:
        assert cli.main(['mail','new',word]) != 0
        assert why in capsys.readouterr().err
    station.write_text(station.read_text() + '[mail]\nemail_via=["wl"]\n')
    def editor(command):
        with Path(command[-1]).open('a') as output:
            output.write('Hello')
        return 0
    monkeypatch.setenv('EDITOR','editor')
    monkeypatch.setattr(mail.subprocess,'call',editor)
    assert cli.main(['mail','new','x@radiopost.org','x@winlink.org','wl:K1ABC']) == 0
    assert cli.main(['mail','out']) == 0
    assert capsys.readouterr().out.count('Waiting') == 3
    with closing(Room.open(path)) as room:
        assert [target(row).net for row in room.outbox()] == ['email','email','wl']
    assert cli.main(['mail','book','card','Pat','rp:a/K1ABC','rp:b/K1ABC']) == 0
    monkeypatch.setattr(mail.sys.stdin,'isatty',lambda:True)
    monkeypatch.setattr('builtins.input',lambda _: '2')
    with closing(Room.open(path)) as room:
        assert mail._address(room,'rp:K1ABC') == parse('rp:b/K1ABC')
    assert '1  a' in capsys.readouterr().out


def test_interrupted_held_mail_and_refusals(path, tmp_path, capsys):
    import hashlib
    folder = tmp_path / 'station/chat/mail/held'
    folder.mkdir(parents=True)
    missing = folder / 'two.lzh'
    with closing(sqlite3.connect(folder / 'held.db')) as old, old:
        old.executescript("""
            CREATE TABLE mail(mid, sender, subject, date, usize, csize, sha256, brought_by, taken, file);
            CREATE TABLE copy(mid, recipient, state, until, changed, collected_by);
            CREATE TABLE refused(mid, sender, recipients, csize, date, brought_by, at, reason);
            INSERT INTO refused VALUES('NO', 'K1ABC', '[]', 10, '', 'K1ABC', 100, 'no room');
        """)
        for mid, state in [('one','paused'), ('two','held')]:
            message = compose('K1ABC', 'N0CALL', 'test', 'hi', mid=mid)
            block = winlink(message).raw
            old.execute("INSERT INTO mail VALUES(?, 'K1ABC', 'test', '', 0, 0, ?, 'K1ABC', 100, ?)",
                        (message.mid, hashlib.sha256(block).hexdigest(), mid+'.lzh'))
            old.execute("INSERT INTO copy VALUES(?, 'N0CALL', ?, 500, 100, '')", (message.mid, state))
            if state == 'paused':
                (folder / 'one.lzh').write_bytes(block)
    before = {p:p.read_bytes() for p in folder.iterdir()}
    with closing(Room.open(path, clock=lambda:200)) as room:
        assert not room._get('migrated held mail')
        assert room.held_rows()[0]['why'] == 'paused'
        assert not room.waiting(parse('wl:N0CALL'), for_door='wl')
        assert room.known('wl','NO') == 'refused:no room'
    assert str(missing) in capsys.readouterr().err
    missing.write_bytes(block)
    for _ in range(2):
        with closing(Room.open(path, clock=lambda:200)) as room:
            assert room._get('migrated') and len(room.held_rows()) == 2
            item, = room.waiting(parse('wl:N0CALL'), for_door='wl')
            assert item.raw == block and len(room.refusals()) == 1
    assert before == {p:p.read_bytes() for p in before}


def test_both_spellings_of_rehearsal(path, monkeypatch):
    from hfmodem import cli
    seen = []
    monkeypatch.setattr(cli, 'cmd_mail', lambda args: seen.append((args.gateway, args.protocol)) or 0)
    for command in (['mail'], ['mail', 'rehearse']):
        assert cli.main(command + ['--gateway','K1ABC','--protocol','vara','--mycall','N0CALL']) == 0
    assert seen == [('K1ABC','vara')] * 2


@pytest.mark.parametrize('name', ['RadioPost','Winlink','outbox','held mail','VMail','board mail'])
def test_interrupt_between_import_and_marker(path, tmp_path, monkeypatch, name):
    (tmp_path / 'outbox').mkdir()
    (tmp_path / 'outbox/out.b2f').write_bytes(compose('N0CALL','K1ABC','test','ok').render())
    with closing(Store(tmp_path / 'radiopost/station.db')) as old:
        old.advance(17)
    original = Room._set

    def interrupt(room, key, value):
        if key == 'migrated ' + name:
            raise KeyboardInterrupt
        original(room, key, value)

    with monkeypatch.context() as patch:
        patch.setattr(Room, '_set', interrupt)
        with pytest.raises(KeyboardInterrupt):
            Room.open(path, outbox=tmp_path / 'outbox')
    for _ in range(2):
        with closing(Room.open(path, outbox=tmp_path / 'outbox')) as room:
            assert room.cursor == 17 and len(room.outbox()) == 1
            assert room._get('migrated ' + name) and room._get('migrated')


def test_private_board_threads_and_parked_mail(path, tmp_path):
    from hfmodem.bbs.messages import MessageStore
    from hfmodem.bbs.store import Store as Board
    from hfmodem.tests.contact.storage_fakes import legacy_snapshot
    from hfmodem.mailroom.chat import ChatRows
    with Board(tmp_path / 'board') as board:
        player = board.player('K1ABC')
        messages = MessageStore(board, {'general': 'General'})
        messages.post_public(player.id, 'general', 'Public', 'hello', 'public')
        with board.transaction() as db:
            db.executemany("""INSERT INTO messages(scope,owner_id,author_id,subject,body,parent_id,
                thread_id,created_at,post_day) VALUES('sysop',?,?,'Private',?,?,2,'2026-12-01','2026-12-01')""",
                [(player.id, player.id, 'question', None), (player.id, None, 'answer', 2)])
    for name in ('one', 'two'):
        folder = tmp_path / name / 'vmail'
        folder.mkdir(parents=True)
        with closing(ChatRows(tmp_path / name / 'source')) as parked:
            row, _ = parked.accept(owner='N0CALL', sender='N0CALL', recipient='K1ABC', via='N0CALL',
                                   subject=name, body='text', origin='local')
        (folder / 'parked-mail.json').write_text(json.dumps(legacy_snapshot(row)))
    for _ in range(2):
        with closing(Room.open(path, mycall='N0CALL')) as store:
            assert not store.notes
            question, = store.inbox()
            assert question['raw'] == b'question'
            assert target(question) == parse('bbs:N0CALL')
            reply, = [r for r in store.outbox() if r['form'] == 'text']
            assert reply['answers'] == question['id'] and reply['thread'] == question['thread']
            assert reply['raw'] == b'answer' and target(reply) == parse('bbs:K1ABC')
            assert {r['subject'] for r in store.outbox() if r['form']=='chat'} == {'one', 'two'}
            assert all(r['route']=='hold' for r in store.outbox())
    from types import SimpleNamespace
    from hfmodem.bbs.mail import Mailbox
    caller = SimpleNamespace(id='visit', callsign='K1ABC', mode='vara')
    with closing(Mailbox(caller, tmp_path / 'board')) as box:
        assert 'answer' in box.run(box.read, reply['copy_id'], False)[1]


def test_chat_first_leaves_outbox_and_history_for_console(path, tmp_path):
    from hfmodem.mailroom.chat import ChatRows
    older = tmp_path / 'outbox'
    older.mkdir()
    letter = compose('N0CALL', 'K1ABC', 'old', 'text')
    (older / 'old.b2f').write_bytes(letter.render())
    out = tmp_path / 'real'
    (out / 'sent').mkdir(parents=True)
    (out / 'sent/done.b2f').write_bytes(compose('N0CALL', 'K1ABC', 'sent', 'ok').render())
    pending = compose('N0CALL', 'K1ABC', 'pending', 'text')
    (out / 'new.b2f').write_bytes(pending.render())
    with closing(ChatRows(tmp_path / 'vmail', data=tmp_path)) as chat:
        assert not chat.room.outbox()
        assert not chat.room._get('migrated outbox')
    with closing(Room.open(path, outbox=out, history=lambda paths: {pending.mid: [dict(fate='unconfirmed')]})) as room:
        assert {r['subject']: r['state'] for r in room.outbox()} == {'sent': 'taken', 'pending': 'unconfirmed'}


def test_old_uncertain_delivery_and_new_drop_after_success(path, tmp_path):
    out = tmp_path / 'outbox'
    out.mkdir()
    old = compose('N0CALL', 'K1ABC', 'old', 'text')
    new = compose('N0CALL', 'K1ABC', 'new', 'text')
    (out / 'old.b2f').write_bytes(old.render())
    with closing(Room.open(path, outbox=tmp_path / 'outbox', history=lambda paths: {old.mid:[dict(fate='unconfirmed')]})) as store:
        assert store._get('migrated') and store.outbox()[0]['state'] == 'unconfirmed'
    (out / 'other-name.b2f').write_bytes(new.render())
    for _ in range(2):
        with closing(Room.open(path, outbox=tmp_path / 'outbox')) as store:
            assert len(store.outbox()) == 2
            assert {r['native']:r['state'] for r in store.outbox()} == {old.mid:'unconfirmed', new.mid:'waiting'}


def test_configured_outbox_named_mail_is_never_an_inbox(path, tmp_path):
    out = tmp_path / 'working/custom/mail'
    out.mkdir(parents=True)
    letter = compose('N0CALL', 'K1ABC', 'outgoing', 'body')
    (out / 'drop.b2f').write_bytes(letter.render())
    with closing(Room.open(path, outbox=out, mycall='N0CALL')) as room:
        assert not room.inbox()
        row, = room.outbox()
        assert row['native'] == letter.mid and row['state'] == 'waiting'


def test_released_radiopost_store(path, tmp_path):
    old = tmp_path / 'radiopost/station.db'
    msg = Message.compose('me@club.example', ['ana@club.example', 'jo@mail.example'], 'Hi', 'test')
    answer = Message.compose('jo@mail.example', ['me@club.example'], 'Re: Hi', 'yes', reply_to=msg.content_id)
    with closing(Store(old)) as store:
        store.trust('club.example', OfficeKey(bytes(32), 0, 2**40))
        store.queue(msg)
        store.receive(answer.content_id, answer.air(), store.begin_session('caller', 'K1BBB', 1))
        for table in ('contact', 'deferred'):  # absent through 0.10.4
            store._db.execute(f'DROP TABLE {table}')
        store._db.commit()
    with closing(Room.open(path)) as room:
        assert not room.notes
        assert [show(target(r)) for r in room.outbox()] == ['rp:club.example/ana', 'jo@mail.example']
        row, = room.inbox()
        assert show(Box(row['net'], row['name'], row['office'])) == 'jo@mail.example'
        assert room.queued()[0].waiting_for == ['ana@club.example', 'jo@mail.example']


def test_chat_mail_from_an_email_address(path, tmp_path):
    folder = tmp_path / 'chat/vmail'
    folder.mkdir(parents=True)
    (folder / 'a.json').write_text(json.dumps({
        'direction': 'in', 'from': 'JO@MAIL.EXAMPLE', 'to': 'N0CALL', 'via': 'K1BBB', 'subject': 'Hi',
        'body': 'test', 'utc': '2026-12-23T10:14:00.000+00:00'}))
    with closing(Room.open(path)) as room:
        row, = room.inbox()
        assert (row['net'], row['name'], row['office']) == ('email', 'jo', 'mail.example')


def test_listing_looks_up_attempts_by_copy(path):
    with closing(Room.open(path)) as room, room._change() as db:
        room.file(winlink(compose('N0CALL', 'K1ABC', 'Report', 'Body')), door='operator')
        db.executemany("""INSERT INTO attempt(copy,at,door,kind,outcome)
            VALUES(1,?,'wl','direct','dropped')""", [(n,) for n in range(500)])
        for n in range(100):
            room.file(winlink(compose('K1ABC', 'N0CALL', str(n), 'Body')), door='wl')
        # A scan of the attempt history for each header would exceed this work budget.
        db.set_progress_handler(lambda: 1, 50000)
        rows = room.headers()
        assert len(rows) == 101
        assert [r['last'] for r in rows if r['last']] == ['dropped']


def test_hold_by_mailbox():
    from hfmodem.core.config import HeldMail
    policy = HeldMail(mailboxes=['wl:K1ABC', 'chat:K2ABC'])
    assert policy.serves(parse('wl:K1ABC'))
    assert policy.serves(parse('chat:K2ABC'))
    assert not policy.serves(parse('wl:K2ABC'))
    assert not policy.serves(parse('chat:K1ABC'))


def test_attempt_migration_preserves_claim_history(path):
    with closing(Room.open(path)) as room:
        draft = winlink(compose('W1ABC', 'K1ABC', 'Test', 'Text'), operator=True)
        room.file(draft, door='operator')
        item, = room.waiting(parse('wl:K1ABC'), for_door='wl')
        assert room.settle(item.copy_id, 'taken', kind='gateway', record='receipt')
        with room._change() as db:
            for column in ('proof', 'delivery', 'sent_as'):
                db.execute(f'ALTER TABLE attempt DROP COLUMN {column}')
            db.execute('DROP TABLE mailbox_id')
    for _ in range(2):
        with closing(Room.open(path)) as room:
            row, = room.outbox()
            assert row['raw'] == draft.raw and row['state'] == 'taken'
            attempt, = room.attempts(row['copy_id'])
            assert attempt['record'] == 'receipt' and attempt['delivery'] == 'gateway'
            assert not room._rows('PRAGMA foreign_key_check')
