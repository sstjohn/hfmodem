# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import contextmanager
import sqlite3

from hfmodem.contact import mail_parking
from hfmodem.mailroom.room import Room


def storage_fault(monkeypatch, operation, *, commit=1):
    """Interrupt the requested write transaction before or after SQLite commits it."""
    original = Room._change

    @contextmanager
    def change(room):
        nonlocal commit
        outer = not room._db.in_transaction
        before = room._db.total_changes
        with original(room) as db:
            yield db
            if not outer or db.total_changes == before:
                return
            commit -= 1
            if commit == 0 and operation == 'before':
                raise sqlite3.OperationalError('injected parking custody failure')
        if commit == 0 and operation == 'after':
            raise sqlite3.OperationalError('injected parking custody failure')

    monkeypatch.setattr(Room, '_change', change)


def legacy_snapshot(row):
    return dict(version=1, records=[row], settings=dict(mail_parking.DEFAULT_SETTINGS),
                next_id=row['id']+1, cooldowns={}, dedup={row['dedup_key']: row['id']} if row['dedup_key'] else {})
