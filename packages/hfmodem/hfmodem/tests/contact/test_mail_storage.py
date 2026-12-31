# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace
from unittest.mock import Mock
from pathlib import Path

import pytest

from hfmodem.mailroom.chat import ChatRows
from hfmodem.contact import mail_storage


@pytest.mark.parametrize('platform', ['nt', 'posix'])
def test_directory_sync_uses_native_support(monkeypatch, tmp_path, platform):
    calls = Mock()
    calls.open.return_value = 42
    monkeypatch.setattr(mail_storage, 'os', SimpleNamespace(
        name=platform, O_RDONLY=0, open=calls.open, fsync=calls.fsync, close=calls.close))
    mail_storage.sync_directory(tmp_path)
    if platform == 'nt':
        assert calls.mock_calls == []
    else:
        from unittest.mock import call
        assert calls.mock_calls == [call.open(tmp_path, 0), call.fsync(42), call.close(42)]


def test_directory_sync_failure_closes_the_descriptor(monkeypatch, tmp_path):
    calls = Mock()
    calls.open.return_value = 42
    calls.fsync.side_effect = OSError('directory sync failed')
    monkeypatch.setattr(mail_storage, 'os', SimpleNamespace(
        name='posix', O_RDONLY=0, open=calls.open, fsync=calls.fsync, close=calls.close))
    with pytest.raises(OSError, match='directory sync failed'):
        mail_storage.sync_directory(tmp_path)
    calls.close.assert_called_once_with(42)


@pytest.mark.parametrize('operation', ['before', 'after'])
def test_notice_change_is_atomic_and_recoverable(tmp_path, monkeypatch, operation):
    from hfmodem.tests.contact.storage_fakes import storage_fault
    box = ChatRows(tmp_path)
    row = dict(source='K1ABC', destination='W9SSJ', utc='today', dial_hz=14105000)
    box.notice_arrived(row)
    with monkeypatch.context() as patch:
        storage_fault(patch, operation)
        with pytest.raises(OSError):
            box.dismiss('W9SSJ', 'K1ABC')
    assert ChatRows(tmp_path).notices() == ([] if operation == 'after' else [row])
    assert not list(tmp_path.glob('*.json'))


def test_mail_stores_roundtrip_utf8_with_a_non_utf8_locale(tmp_path, monkeypatch):
    from hfmodem.core.config import HeldMail
    from hfmodem.contact import mail_collection, vchat
    original_open = Path.open
    def locale_open(path, mode='r', buffering=-1, encoding=None, *args, **kwargs):
        if 'b' not in mode and encoding in (None, 'locale'):
            encoding = 'cp1252'
        return original_open(path, mode, buffering, encoding, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', locale_open)
    box = ChatRows(tmp_path)
    row = box.store('in', 'W9SSJ', 'K1ABC', vchat.VMail('café', 'café\r\n73'))
    assert ChatRows(tmp_path).read(1) == row
    parking = ChatRows(tmp_path, held=HeldMail(calls='anyone', max_age_days=3650))
    try:
        row, duplicate = parking.accept(owner='W9SSJ', sender='K1ABC', recipient='W9SSJ-1',
            via='K1ABC', subject='café', body='café\r\n73', composed='2026-10-28 12:00:00')
        assert not duplicate
    finally:
        parking.close()
    restarted = ChatRows(tmp_path)
    try:
        assert restarted.available and restarted.get(row['id']) == row
    finally:
        restarted.close()
    collection = mail_collection.MailCollection(SimpleNamespace(mailbox=box))
    notices = [dict(source='K1ABC', destination='W9SSJ', utc='café', dial_hz=14105000)]
    box.notice_arrived(notices[0])
    assert collection._load() == notices
    box.close()
    assert ChatRows(tmp_path).notices() == notices
