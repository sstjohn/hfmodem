# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import closing
import json


from hfmodem.contact.vchat import VMail
from hfmodem.core.config import HeldMail, Mail
from hfmodem.mailroom.address import parse
from hfmodem.mailroom.chat import ChatRows
from hfmodem.mailroom.room import Room, target
from hfmodem.tests.contact.storage_fakes import legacy_snapshot
from hfmodem.tests.contact.test_mail_parking import off_channel_link
from hfmodem.tests.contact.test_vchat import Desk


def test_held_permission_limits_and_ssid(tmp_path):
    d = Desk(mailbox=tmp_path)
    d.mailbox.held = HeldMail()
    off_channel_link(d)
    letter = VMail('Water', '2 litres', recipient='K1ABC')
    d.receive(letter.wire())
    assert d.texts[-1] == '6 <SMFP>' and not d.mailbox.room.outbox()
    d.mailbox.held = HeldMail(calls=['K1ABC'], max_messages=1, keep_days=2)
    d.receive(letter.wire())
    assert d.texts[-1] == '5 <SMR>'
    row, = d.mailbox.room.outbox()
    assert row['expires'] - row['arrived'] == 2*86400
    d.receive(VMail('Rain', 'Later', recipient='K1ABC').wire())
    assert d.texts[-1] == '5 <SMF>'
    assert not d.session.mail.waiting('K2ABC')
    d.mailbox.held = HeldMail(any_ssid=False)
    assert not d.session.mail.waiting('K1ABC-7')
    d.mailbox.held = HeldMail(any_ssid=True)
    (n, mail), = d.session.mail.waiting('K1ABC-7')
    assert n == row['copy_id'] and mail == VMail('Water', '2 litres', sender='N0TEST')


def test_chat_crossing_requires_permission_and_caller(tmp_path):
    d = Desk(mailbox=tmp_path)
    off_channel_link(d)
    letter = VMail('Water', '2 litres', recipient='wl:K1ABC')
    d.receive(letter.wire())
    assert 'does not carry mail between networks' in d.texts[-2]
    assert d.texts[-1] == '5 <SMF>'
    room = d.mailbox.room
    room.mail = Mail(country='US', carry={'from':['chat:N0TEST'], 'to':['wl']})
    d.receive(VMail('Water', '2 litres', sender='K2XYZ', recipient='wl:K1ABC').wire())
    assert d.texts[-1] == '5 <SMF>' and not room.outbox()
    for _ in range(2):
        d.receive(letter.wire())
        assert d.texts[-1] == '5 <SMR>'
    copy, = room.outbox()
    assert target(copy) == parse('wl:K1ABC') and copy['form'] == 'wl' and copy['reference']


def test_reopen_only_visits_known_and_new_chat_folders(tmp_path, monkeypatch):
    from pathlib import Path
    path = tmp_path / 'mailroom/room.db'
    old = tmp_path / 'other/vmail'
    old.mkdir(parents=True)
    Room.open(path).close()
    def no_walk(*args):
        raise AssertionError('walked data again')
    monkeypatch.setattr(Path, 'rglob', no_walk)
    late = tmp_path / 'sessions/vmail'
    with closing(ChatRows(late, data=tmp_path)) as box:
        assert not box.room.inbox()
    for n, folder in enumerate((old, late, tmp_path / 'working' / 'vara-chat' / 'vmail', tmp_path / 'vmail')):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'{n}.json').write_text(json.dumps({
            'direction': 'in', 'from': 'K1ABC', 'to': 'N0CALL', 'utc': '2026-12-29',
            'subject': str(n), 'body': 'News'}))
    with closing(Room.open(path)) as room:
        assert {r['subject'] for r in room.inbox()} == {'0', '1', '2', '3'}


def test_legacy_session_finishes_after_first_import(tmp_path):
    root = tmp_path / 'data'
    folder = root / 'working' / 'chat' / 'vmail'
    folder.mkdir(parents=True)
    path = root / 'mailroom' / 'room.db'
    with closing(Room.open(path)) as room:
        assert room._get('migrated VMail')
    with closing(ChatRows(tmp_path / 'writer')) as old:
        row, _ = old.accept(owner='W9SSJ', sender='W9SSJ', recipient='K1ABC', via='W9SSJ',
                            subject='News', body='Hello', origin='local')
    snapshot = legacy_snapshot(row)
    parked = folder / 'parked-mail.json'
    parked.write_text(json.dumps(snapshot))
    notices = [dict(source='N0BBS', destination='W9SSJ', dial_hz=7105000, utc='2026-12-29')]
    (folder / 'relay-notices.json').write_text(json.dumps(notices))
    with closing(ChatRows(folder, data=root)) as box:
        assert box.notices() == notices
        box.dismiss('W9SSJ', 'N0BBS')
        assert box.get(1)['state'] == 'queued'
    row.update(state='delivered', attempts=1, delivered_utc=row['received_utc'])
    parked.write_text(json.dumps(snapshot))
    raw = dict(id='late', utc='2026-12-29', direction='in', via='N0TEST', to='W9SSJ',
               subject='Report', body='Cold')
    raw['from'] = 'N0TEST'
    (folder / 'late.json').write_text(json.dumps(raw))
    (folder / 'index.jsonl').write_bytes(b'{"id":"late"}\n{')
    before = {p:p.read_bytes() for p in folder.iterdir()}
    for _ in range(2):
        with closing(ChatRows(folder, data=root)) as box:
            assert box.notices() == [] and box.get(1)['state'] == 'delivered'
            assert box.get(1)['attempts'] == 1
            assert box.read(1) == raw
            assert box.duplicate('W9SSJ', 'N0TEST', VMail('Report', 'Cold')) == 1
            assert len(box.room.outbox()) == len(box.room.inbox()) == 1
    assert {p:p.read_bytes() for p in folder.iterdir()} == before
