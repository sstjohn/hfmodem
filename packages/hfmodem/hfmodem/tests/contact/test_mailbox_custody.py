# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
from pathlib import Path

import pytest

from hfmodem.contact import mail_storage, vchat as v
from hfmodem.tests.contact.test_vchat import Desk, answered
from hfmodem.tests.contact.storage_fakes import storage_fault
from hfmodem.mailroom.chat import ChatRows


def deposit(box, subject='Subject'):
    return box.store('in', 'W9SSJ', 'K1ABC', v.VMail(subject, 'café\r\n73'),
                     composed_utc='2026-10-28 12:00:00')


@pytest.mark.parametrize('composed', [None, '2026-12-16 05:56:31'])
@pytest.mark.parametrize('change', [
    {'via': 'K2ABC'}, {'from': 'K2ABC'}, {'to': 'K2ABC'}, {'subject': 'Different'},
    {'body': 'Different'}, {'composed_utc': '2026-12-16 05:57:31'}, {'direction': 'out'},
])
def test_durable_duplicate_requires_same_peer_addresses_content_and_time(tmp_path, composed, change):
    mail = v.VMail('Subject', 'Body', sender='K1ABC', composed=composed)
    record = dict(id='old', utc='2026-10-28', direction='in', via='N0BBS', to='W9SSJ',
                  subject='Subject', body='Body', composed_utc=composed)
    record['from'] = 'K1ABC'
    for root in (tmp_path/'first', tmp_path/'second'):
        root.mkdir()
        (root / 'index.jsonl').write_text(json.dumps(dict(id='old')) + '\n')
        (root / 'old.json').write_text(json.dumps(record))
        record.update(change)
    assert ChatRows(tmp_path/'first').duplicate('W9SSJ', 'N0BBS', mail) == 1
    assert ChatRows(tmp_path/'second').duplicate('W9SSJ', 'N0BBS', mail) is None


@pytest.mark.parametrize('tail', [b'{"id": "unfinished', b'\xff\xfe', b'', b'{bad}\n'])
def test_recovery_preserves_existing_numbers_and_appends_orphans(tmp_path, tail):
    for name in ('z','a'):
        row = dict(id=name, utc='2026-10-28', direction='in', via='N0BBS', to='W9SSJ',
                   subject=name, body='Body')
        row['from'] = 'K1ABC'
        (tmp_path / (name+'.json')).write_text(json.dumps(row))
    index = tmp_path / 'index.jsonl'
    original = b'{"id":"z"}\n' + tail
    index.write_bytes(original)
    for _ in range(2):
        box = ChatRows(tmp_path)
        assert [r['id'] for r in box.entries()] == ['z','a']
        assert index.read_bytes() == original
        box.close()


def test_legacy_index_and_record_are_readable_without_renumbering(tmp_path):
    old = dict(id='20261028T010203123456Z-K1ABC', utc='2026-10-28T01:02:03.123+00:00',
               direction='in', **{'from': 'K1ABC', 'to': 'W9SSJ'}, via='K1ABC',
               subject='legacy', body='hello')
    (tmp_path / (old['id'] + '.json')).write_text(json.dumps(old), encoding='utf-8')
    (tmp_path / 'index.jsonl').write_text(json.dumps(old) + '\n', encoding='utf-8')
    box = ChatRows(tmp_path)
    deposit(box, 'new')
    assert box.read(1) == old
    assert box.read(2)['subject'] == 'new'


def test_mailbox_recovery_ignores_uncommitted_temporaries(tmp_path):
    (tmp_path / '.vmail-interrupted').write_bytes(b'{bad')
    assert ChatRows(tmp_path).entries() == []


def test_successful_custody_is_readable_after_restart(tmp_path):
    record = deposit(ChatRows(tmp_path))
    assert ChatRows(tmp_path).read(1) == record


@pytest.mark.parametrize('boundary', ['before','after'])
def test_inbox_fault_never_sends_smr_and_restart_retry_keeps_one_record(tmp_path, monkeypatch, boundary):
    d = answered(mailbox=tmp_path)
    message = '<SM><TME:2026-10-28 12:00:00><FRM:K1ABC><SBJ:Custody><MSG:café\r\n73>'
    with monkeypatch.context() as patch:
        storage_fault(patch, boundary)
        d.receive(message)
    assert '5 <SMF>' in d.texts and '5 <SMR>' not in d.texts
    d.mailbox.close()
    restarted = answered(mailbox=tmp_path)
    assert len(restarted.mailbox.entries()) == int(boundary == 'after')
    restarted.receive(message)
    assert restarted.texts.count('5 <SMR>') == 1
    assert len(restarted.mailbox.entries()) == 1
    assert restarted.mailbox.read(1)['body'] == 'café\r\n73'


@pytest.mark.parametrize('boundary', ['before','after'])
def test_smr_outcome_disk_failure_reserves_link_and_restart_recovers_authoritative_state(
        tmp_path, monkeypatch, boundary):
    d = Desk(mailbox=tmp_path)
    for line in ('/vmail park N0TEST Outcome custody', 'payload', '.'):
        d.session.command(line)
    d.flow.dial = v.slot_frequency(20, 3)
    d.hear('CONNECTED N0TEST W9SSJ 500')
    assert d.session.parking.store.get(1)['state'] == 'in_flight'
    with monkeypatch.context() as patch:
        storage_fault(patch, boundary)
        d.receive('<SMR>')
    assert d.session.mail_ack.state == 'unresolved'
    assert d.session.mail_ack.busy and not d.session.parking.store.available
    before = list(d.host.data.sent)
    d.session.parking.start_delivery()
    d.session.command('/vmail send Cannot pass unresolved owner')
    assert d.host.data.sent == before
    d.session.parking.store.close()
    d.host.client.close()
    restarted = Desk(mailbox=tmp_path)
    committed = boundary == 'after'
    try:
        row = restarted.session.parking.store.get(1)
        assert row['state'] == ('delivered' if committed else 'uncertain')
        restarted.flow.dial = v.slot_frequency(20, 3)
        restarted.hear('CONNECTED N0TEST W9SSJ 500')
        sent = [raw for raw in restarted.host.data.sent if b'<SM>' in raw]
        assert len(sent) == int(not committed)
        if not committed:
            restarted.receive('<SMR>')
        row = restarted.session.parking.store.get(1)
        assert row['state'] == 'delivered' and row['attempts'] == (1 if committed else 2)
        assert ChatRows(tmp_path).records == [row]
    finally:
        restarted.session.parking.store.close()
        restarted.host.client.close()


def test_new_mailbox_directories_sync_their_naming_parents(tmp_path, monkeypatch):
    from hfmodem.mailroom.chat import ChatRows
    synced = []
    real_sync = mail_storage.sync_directory
    def sync(path):
        synced.append(Path(path))
        real_sync(path)
    monkeypatch.setattr(mail_storage, 'sync_directory', sync)
    root = tmp_path / 'new-parent' / 'mail'
    store = ChatRows(root)
    try:
        assert store.available
        assert tmp_path in synced and root.parent in synced and root in synced
    finally:
        store.close()


def test_parent_directory_sync_failure_cannot_accept_custody(tmp_path, monkeypatch):
    from hfmodem.mailroom.chat import ChatRows
    real_sync = mail_storage.sync_directory
    def sync(path):
        if Path(path) == tmp_path:
            raise OSError('parent directory fsync failed')
        real_sync(path)
    monkeypatch.setattr(mail_storage, 'sync_directory', sync)
    root = tmp_path / 'new-mail'
    store = ChatRows(root)
    assert not store.available
    with pytest.raises(OSError):
        store.accept(owner='W9SSJ', sender='K1ABC', recipient='K2ABC', via='K1ABC',
                     subject='not acknowledged', body='retained by depositor')
    assert not (root / 'parked-mail.json').exists()
