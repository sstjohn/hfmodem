# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One station's RadioPost account and mail, in one database file.

Every message is kept as the air form it travels in, so a transfer resumes with
the same bytes (RP-3 §7). A commit is on disk before a session reports it.
"""
from collections import namedtuple
from contextlib import contextmanager
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import threading
import time

from .errors import RadioPostError
from .identity import REPLAY_S, Credential, DeviceKey, OfficeKey, PostOffices, base_call, lowercase, same_address
from .message import open_air

#: RP-3 §7 asks a station to hold an upload's pieces for a day at least.
PARTIAL_DAYS = 7
#: Free space left alone when a peer offers mail.
RESERVE = 256 << 20

_SCHEMA = """
CREATE TABLE IF NOT EXISTS account(name TEXT PRIMARY KEY, value BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS office_key(domain TEXT, public BLOB, not_before INTEGER, not_after INTEGER,
    PRIMARY KEY(domain, public));
CREATE TABLE IF NOT EXISTS revoked(domain TEXT, serial INTEGER, kid BLOB);
CREATE TABLE IF NOT EXISTS session(id INTEGER PRIMARY KEY, role TEXT NOT NULL, peer TEXT NOT NULL,
    started INTEGER NOT NULL, my_credential BLOB, my_statement BLOB, my_signature BLOB,
    credential BLOB, statement BLOB, signature BLOB);
CREATE TABLE IF NOT EXISTS outgoing(serial INTEGER PRIMARY KEY AUTOINCREMENT, id BLOB UNIQUE NOT NULL,
    air BLOB NOT NULL, priority INTEGER NOT NULL, date INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS recipient(id BLOB NOT NULL, address TEXT NOT NULL, delivered INTEGER,
    session INTEGER, PRIMARY KEY(id, address));
CREATE TABLE IF NOT EXISTS incoming(id BLOB PRIMARY KEY, air BLOB NOT NULL, received INTEGER NOT NULL,
    session INTEGER, read INTEGER);
CREATE TABLE IF NOT EXISTS piece(source TEXT, id BLOB, total INTEGER, start INTEGER, data BLOB,
    at INTEGER NOT NULL, PRIMARY KEY(source, id, start));
CREATE TABLE IF NOT EXISTS heard(address TEXT, nonce BLOB, at INTEGER NOT NULL, PRIMARY KEY(address, nonce));
"""

Queued = namedtuple('Queued', 'serial id air priority message waiting_for')
Received = namedtuple('Received', 'id message received read session')
#: Both stations' credential, statement and signature: RP-1 §6.4's proof.
Proof = namedtuple('Proof', 'credential statement signature')


def _readable(air):
    """The message, or None: one that can't be opened must not hide the others."""
    try:
        return open_air(air)
    except RadioPostError:
        return None


class Store:
    def __init__(self, path, *, clock=time.time):
        self.path, self.clock = Path(path), clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The device's private key is in here.
        os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        self._db.executescript(_SCHEMA)
        with self._change() as db:
            # An upload goes whole: what is left of one with a hole in it can't be resumed.
            db.execute('DELETE FROM piece WHERE (source, id) IN (SELECT source, id FROM piece GROUP BY source, id'
                       ' HAVING max(at) < ? OR max(start + length(data)) != sum(length(data)))',
                       (self._now() - PARTIAL_DAYS * 86400,))

    def close(self):
        with self._lock:
            self._db.close()

    def _now(self):
        return int(self.clock())

    @contextmanager
    def _change(self):
        with self._lock, self._db:
            yield self._db

    def _rows(self, query, *values):
        with self._lock:
            return self._db.execute(query, values).fetchall()

    # -- the account

    def _get(self, name):
        rows = self._rows('SELECT value FROM account WHERE name = ?', name)
        return rows[0][0] if rows else None

    def _set(self, name, value):
        with self._change() as db:
            db.execute('INSERT OR REPLACE INTO account VALUES (?, ?)', (name, value))

    @property
    def device(self):
        """This station's key, made the first time it is asked for."""
        with self._change() as db:
            db.execute('INSERT OR IGNORE INTO account VALUES (?, ?)', ('device', secrets.token_bytes(32)))
        return DeviceKey(self._get('device'))

    @property
    def credential(self):
        raw = self._get('credential')
        return Credential.parse(raw) if raw is not None else None

    def keep_credential(self, raw):
        credential = Credential.parse(raw)
        if credential.device != self.device.public:
            raise ValueError('This credential was issued to another device key.')
        self._set('credential', credential.raw)
        return credential

    @property
    def application(self):
        """The account last asked for: its post office's base URL and the ID given for it."""
        kept = self._get('application')
        return tuple(kept.decode().split('\n')) if kept else None

    def keep_application(self, office, application):
        self._set('application', f'{office}\n{application}'.encode())

    def gateway_holds(self, gateway, held=None):
        """Whether `gateway` keeps our present credential, so its hash is enough."""
        name, credential = f'held by {gateway.upper()}', self.credential
        if held is None:
            return credential is not None and self._get(name) == credential.hash
        self._set(name, credential.hash if held else b'')

    @property
    def cursor(self):
        """The highest mailbox serial picked up through a gateway."""
        return self._get('cursor') or 0

    def advance(self, serial):
        if serial > self.cursor:
            self._set('cursor', min(serial, (1 << 63) - 1))

    # -- post offices

    def trust(self, domain, key):
        with self._change() as db:
            db.execute('INSERT OR REPLACE INTO office_key VALUES (?, ?, ?, ?)',
                       (lowercase(domain), key.public, key.not_before, key.not_after))

    def distrust(self, domain):
        with self._change() as db:
            return db.execute('DELETE FROM office_key WHERE domain = ?', (lowercase(domain),)).rowcount

    def revoke(self, domain, *, serial=None, kid=None):
        with self._change() as db:
            db.execute('INSERT INTO revoked VALUES (?, ?, ?)', (lowercase(domain), serial, kid))

    @property
    def offices(self):
        offices = PostOffices()
        for domain, public, not_before, not_after in self._rows('SELECT * FROM office_key'):
            offices.trust(domain, OfficeKey(public, not_before, not_after))
        for domain, serial, kid in self._rows('SELECT * FROM revoked'):
            if serial is not None:
                offices.revoked_serials.setdefault(domain, set()).add(serial)
            if kid is not None:
                offices.revoked_kids.setdefault(domain, set()).add(kid)
        return offices

    def office(self, domain):
        """The key of a post office run here, and its next credential's serial."""
        name = lowercase(domain)
        with self._change() as db:
            db.execute('INSERT OR IGNORE INTO account VALUES (?, ?)', (f'office {name}', secrets.token_bytes(32)))
            serial = (self._get(f'serial {name}') or 0) + 1
            db.execute('INSERT OR REPLACE INTO account VALUES (?, ?)', (f'serial {name}', serial))
        return self._get(f'office {name}'), serial

    # -- calls heard

    def fresh(self, address, nonce, now):
        """RP-1 §6.3's replay cache: whether this call was not heard before. It
        outlives the process, or a restart would let a recorded call in again."""
        with self._change() as db:
            db.execute('DELETE FROM heard WHERE abs(? - at) > ?', (now, REPLAY_S))
            return db.execute('INSERT OR IGNORE INTO heard VALUES (?, ?, ?)',
                              (lowercase(address), nonce, now)).rowcount > 0

    def accounts(self, call):
        """The accounts that have answered at `call` or belong to its operator, whatever its SSID."""
        found = set()
        for peer, raw in self._rows('SELECT DISTINCT peer, credential FROM session WHERE credential IS NOT NULL'):
            credential = Credential.parse(raw)
            if base_call(call) in (base_call(peer), base_call(credential.operator)):
                found.add(lowercase(credential.address))
        return found

    # -- mail to send

    def queue(self, message, air=None):
        with self._change() as db:
            db.execute('INSERT OR IGNORE INTO outgoing(id, air, priority, date) VALUES (?, ?, ?, ?)',
                       (message.content_id, air or message.air(), message.priority or 0, message.date))
            db.executemany('INSERT OR IGNORE INTO recipient(id, address) VALUES (?, ?)',
                           [(message.content_id, lowercase(address)) for address in message.recipients])

    def queued(self, address=None):
        """Messages some recipient still waits for, or `address` does: the most
        urgent first, then the oldest (RP-3 §6.1)."""
        waiting = {}
        for content_id, recipient in self._rows('SELECT id, address FROM recipient WHERE delivered IS NULL'):
            waiting.setdefault(content_id, []).append(recipient)
        found = []
        for serial, content_id, air, priority in self._rows(
                'SELECT serial, id, air, priority FROM outgoing ORDER BY priority DESC, date, serial'):
            if (content_id in waiting
                    and (address is None or any(same_address(address, to) for to in waiting[content_id]))
                    and (message := _readable(air)) is not None):
                found.append(Queued(serial, content_id, air, priority, message, waiting[content_id]))
        return found

    @property
    def unreadable(self):
        """The IDs of queued messages that can't be opened, and so are never offered."""
        return [content_id for content_id, air in self._rows(
            'SELECT id, air FROM outgoing WHERE id IN (SELECT id FROM recipient WHERE delivered IS NULL)')
            if _readable(air) is None]

    def delivered(self, content_id, session, address=None):
        """`address` holds the message, or a gateway took it for everyone."""
        with self._change() as db:
            return db.execute('UPDATE recipient SET delivered = ?, session = ? WHERE id = ? AND delivered IS NULL'
                       ' AND (? IS NULL OR address = ?)',
                       (self._now(), session, content_id, address and lowercase(address),
                        address and lowercase(address))).rowcount

    def withdraw(self, content_id):
        with self._change() as db:
            db.execute('DELETE FROM recipient WHERE id = ? AND delivered IS NULL', (content_id,))

    # -- mail received

    def has(self, content_id):
        return bool(self._rows('SELECT 1 FROM incoming WHERE id = ?', content_id))

    def room(self, size):
        return shutil.disk_usage(self.path.parent).free > RESERVE + size

    def held(self, source, content_id, total):
        """How many of an air form's bytes came from `source` before."""
        rows = self._rows('SELECT total, sum(length(data)) FROM piece WHERE source = ? AND id = ?'
                          ' GROUP BY total', source, content_id)
        if rows and (len(rows) > 1 or rows[0][0] != total or rows[0][1] >= total):
            self.drop_pieces(source, content_id)
            return 0
        return rows[0][1] if rows else 0

    def partials(self, source):
        """(id, bytes to claim) of each air form with pieces here.

        A whole one claims all but its last byte: RP-3 §7 reads a claim of all
        of it as none.
        """
        return self._rows('SELECT id, min(sum(length(data)), total - 1) FROM piece WHERE source = ? GROUP BY id'
                          ' ORDER BY min(at), id', source)

    def keep_piece(self, source, content_id, total, start, data):
        with self._change() as db:
            db.execute('INSERT INTO piece VALUES (?, ?, ?, ?, ?, ?)',
                       (source, content_id, total, start, data, self._now()))

    def drop_pieces(self, source, content_id):
        with self._change() as db:
            db.execute('DELETE FROM piece WHERE source = ? AND id = ?', (source, content_id))

    def assembled(self, source, content_id):
        return b''.join(data for data, in self._rows(
            'SELECT data FROM piece WHERE source = ? AND id = ? ORDER BY start', source, content_id))

    def receive(self, content_id, air, session):
        with self._change() as db:
            db.execute('INSERT OR IGNORE INTO incoming(id, air, received, session) VALUES (?, ?, ?, ?)',
                       (content_id, air, self._now(), session))

    def inbox(self):
        found = []
        for content_id, air, received, read, session in self._rows(
                'SELECT id, air, received, read, session FROM incoming ORDER BY received, rowid'):
            if (message := _readable(air)) is not None:
                found.append(Received(content_id, message, received, read, session))
        return found

    def mark_read(self, content_id):
        with self._change() as db:
            db.execute('UPDATE incoming SET read = ? WHERE id = ? AND read IS NULL', (self._now(), content_id))

    # -- sessions and their proofs

    def begin_session(self, role, peer, started):
        with self._change() as db:
            return db.execute('INSERT INTO session(role, peer, started) VALUES (?, ?, ?)',
                              (role, peer, started)).lastrowid

    def keep_proof(self, session, *, mine=None, theirs=None):
        for prefix, proof in (('my_', mine), ('', theirs)):
            if proof is not None:
                with self._change() as db:
                    db.execute(f'UPDATE session SET {prefix}credential = ?, {prefix}statement = ?,'
                               f' {prefix}signature = ? WHERE id = ?', (*proof, session))

    def proof(self, session, whose='theirs'):
        prefix = {'mine': 'my_', 'theirs': ''}[whose]
        rows = self._rows(f'SELECT {prefix}credential, {prefix}statement, {prefix}signature'
                          ' FROM session WHERE id = ?', session)
        return Proof(*rows[0]) if rows and rows[0][0] is not None else None

    def sender_account(self, session):
        """The account that proved it sent a received message, if a station did."""
        proof = self.proof(session)
        try:
            return Credential.parse(proof.credential) if proof else None
        except RadioPostError:
            return None
