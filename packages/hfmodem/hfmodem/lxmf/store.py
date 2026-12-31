# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Owner-only station database. Mail and duplicate detection survive a restart."""
from contextlib import suppress
import os
from dataclasses import replace
from pathlib import Path
from secrets import token_bytes
import sqlite3
import stat

from .codec import unpack
from .crypto import Identity, digest, valid, work
from .mail import DAY, Message, ticket_field
from .wire import DELIVERY, destination, material


def _file(path, *, create=False, exclusive=False):
    path = Path(path)
    if create:
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    flags = os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    fd = os.open(path, flags | (os.O_CREAT if create else 0) | (os.O_EXCL if exclusive else 0), 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or (os.name == 'posix' and
                (info.st_uid != os.getuid() or info.st_mode & 0o077)):
            raise ValueError('Use a regular file readable only by its owner.')
    finally:
        os.close(fd)
    return path


def backup(source, target):
    """Make a consistent copy of an existing station. Never replace a backup."""
    path = _file(source)
    db = sqlite3.connect(path.absolute().as_uri()+'?mode=ro', uri=True)
    try:
        if not db.execute("SELECT 1 FROM account WHERE name='identity'").fetchone():
            raise ValueError('No LXMF identity here.')
        copy = sqlite3.connect(_file(target, create=True, exclusive=True))
        try:
            db.backup(copy)
        finally:
            copy.close()
    finally:
        db.close()


class Store:
    def __init__(self, path=None, *, capacity=8 << 20, entries=900, node_cost=22.5, flexibility=3.,
                 accepts=None, keep_days=30):
        if not 13 <= node_cost <= 31.5 or not 0 <= flexibility <= node_cost-13:
            raise ValueError('invalid node costs')
        self.costs = (node_cost, flexibility, 32.)
        self.accepts = accepts
        self.keep_days = min(keep_days, 30)
        self.capacity = capacity
        self.entries = min(entries, 900)
        self.db = sqlite3.connect(_file(path, create=True) if path is not None else ':memory:')
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS account(name TEXT PRIMARY KEY, value BLOB);
            CREATE TABLE IF NOT EXISTS inbox(id BLOB PRIMARY KEY, raw BLOB, verified INTEGER, stamped INTEGER);
            CREATE TABLE IF NOT EXISTS ticket(peer BLOB, issued INTEGER, expires REAL, token BLOB PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS contact(id BLOB PRIMARY KEY, mode TEXT);
            CREATE TABLE IF NOT EXISTS spool(id BLOB PRIMARY KEY, dest BLOB, raw BLOB, received REAL);
        """)
        self.identity = Identity(self._keep('identity', lambda: token_bytes(64)))

    def close(self):
        self.db.close()

    def _keep(self, name, make):
        def lookup():
            return self.db.execute('SELECT value FROM account WHERE name=?', (name,)).fetchone()
        if not (row := lookup()):
            with self.db:
                self.db.execute('INSERT OR IGNORE INTO account VALUES (?,?)', (name, make()))
            row = lookup()
        return row[0]

    def stamp(self, name):
        return self._keep(name, lambda: work(material(self.identity.public, name), 25, 14))

    def tickets(self, peer, now, issued):
        with self.db:
            self.db.execute('DELETE FROM ticket WHERE expires+? <= ?', (5*DAY, now))
        return self.db.execute('SELECT expires,token FROM ticket WHERE peer=? AND issued=? AND expires>? '
                               'ORDER BY expires DESC', (peer, issued, now-5*DAY if issued else now)).fetchall()

    def issue(self, peer, now):
        tickets = self.tickets(peer, now, True)
        if tickets and tickets[0][0]-now >= 14*DAY:
            return None
        value = ticket_field(now)
        with self.db:
            self.db.execute('INSERT INTO ticket VALUES (?,1,?,?)', (peer, *value))
        return value

    def receive(self, raw, public, now, cost=0, enforce=False, mode='private'):
        tickets = [v for _, v in self.tickets(raw[16:32], now, True)]
        msg = replace(Message.read(raw, public, cost, tickets), mode=str(mode))
        if enforce and not msg.stamped:
            raise ValueError('insufficient message stamp')
        with self.db:
            new = self.db.execute('INSERT OR IGNORE INTO inbox VALUES (?,?,?,?)',
                                  (msg.id, raw, msg.verified, msg.stamped)).rowcount
            if msg.verified and not new:
                self.db.execute('UPDATE inbox SET raw=?,verified=1,stamped=? WHERE id=? AND verified=0',
                                (raw, msg.stamped, msg.id))
            if new:
                self.mark(msg.id, mode)
            if mode == 'private' and (ticket := msg.ticket(now)):
                self.db.execute('INSERT OR IGNORE INTO ticket VALUES (?,0,?,?)', (msg.source, *ticket))
        return msg if new else None

    def verify(self, public, now, cost=0):
        """Check mail that came before its sender's key. Return what the key signed."""
        verified = []
        for mid, raw in self.db.execute('SELECT id,raw FROM inbox WHERE verified=0 AND substr(raw,17,16)=?',
                                        (destination(DELIVERY, public),)).fetchall():
            with suppress(ValueError):
                self.receive(raw, public, now, cost, mode=self.mode(mid))
                verified.append(replace(Message.read(raw, public, cost), mode=self.mode(mid)))
        return verified

    def mark(self, mid, mode):
        """Record how a message crossed. One that was once readable by anyone stays so."""
        self.db.execute("INSERT INTO contact VALUES (?,?) ON CONFLICT(id) DO UPDATE SET mode=excluded.mode "
                        "WHERE mode='private'", (mid, str(mode)))

    def mode(self, mid):
        row = self.db.execute('SELECT mode FROM contact WHERE id=?', (mid,)).fetchone()
        return row[0] if row else ''

    def inbox(self):
        """Committed messages with the signature and stamp verdicts at receipt."""
        for raw, verified, stamped in self.db.execute('SELECT raw,verified,stamped FROM inbox ORDER BY rowid'):
            yield replace(Message.read(raw), verified=bool(verified), stamped=bool(stamped))

    def expire(self, now):
        with self.db:
            self.db.execute('DELETE FROM spool WHERE received<=?', (now-self.keep_days*DAY,))

    def hold(self, data, now):
        value = unpack(data)
        if (not isinstance(value, list) or len(value) != 2 or type(value[0]) not in (int, float)
                or not isinstance(value[1], list) or len(value[1]) != 1 or not isinstance(value[1][0], bytes)
                or len(data) > 32000 or len(value[1][0]) < 144):
            raise ValueError('invalid upload')
        stamped = value[1][0]
        transient, stamp = stamped[:-32], stamped[-32:]
        if self.accepts and not self.accepts(transient[:16], len(transient)):
            return 0xf6
        mid = digest(transient)
        if not valid(mid, stamp, self.costs[0]-self.costs[1]):
            return 0xf5
        self.expire(now)
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if not self.db.execute('SELECT 1 FROM spool WHERE id=?', (mid,)).fetchone():
                count, total = self.db.execute('SELECT count(*),total(length(raw)) FROM spool').fetchone()
                if count >= self.entries or total+len(transient) > self.capacity:
                    return 0xf6
                self.db.execute('INSERT INTO spool VALUES (?,?,?,?)', (mid, transient[:16], transient, now))
        return None

    def get(self, dest, data, now):
        if dest is None:
            return 0xf0
        if not isinstance(data, list) or len(data) not in (2, 3):
            return 0xf4
        wanted, delete = data[:2]
        limit = data[2] if len(data) == 3 else 32
        if type(limit) not in (int, float) or not 0 <= limit <= 1e9:
            return 0xf4
        for group in (wanted, delete):
            if group is not None and (not isinstance(group, list) or len(group) > 1000 or
                                      any(not isinstance(k, bytes) or len(k) != 32 for k in group)):
                return 0xf4
        self.expire(now)
        with self.db:
            self.db.executemany('DELETE FROM spool WHERE id=? AND dest=?', ((k, dest) for k in delete or ()))
            if wanted is None:
                return [k for k, in self.db.execute('SELECT id FROM spool WHERE dest=? ORDER BY length(raw)', (dest,))]
            left = min(32000, int(limit*1000))
            result = []
            for mid in dict.fromkeys(wanted):
                row = self.db.execute('SELECT raw FROM spool WHERE id=? AND dest=?', (mid, dest)).fetchone()
                if row and len(row[0]) <= left:
                    result.append(row[0])
                    left -= len(row[0])
            return result
