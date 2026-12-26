# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Mail held for other stations: taken from one caller, handed to another.

A proposal names no addressee, so a message is judged when it has arrived and
before it is acknowledged. One this station will not hold stays with its sender:
the session says why and closes, and the MID is deferred from then on without
another transfer. One it will hold is on disk, with its row, before the
acknowledgement goes out.

The held file is the compressed block as it was received, and that block is what
the addressee is sent. `held.db` has one row per message and one per addressee,
and says what has been delivered; several processes may use it at once.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re
import sqlite3
import time

from ..contact.mail_storage import durable_mkdir
from ..contact.vchat import base_call, canonical_call
from .lzhuf import decompress
from .message import Message
from .session import Packed
from .store import InboxStore, MailRefused, file_stem, remove_abandoned, write_durably

DAY = 86400
#: A MID is remembered this long after its last change, so a sender that missed
#: the acknowledgement is told the message was taken.
REMEMBER_DAYS = 60
TIDY_S = 3600

WAITING = ('held', 'paused')
#: States whose text stays on disk, for delivery or for the operator to release.
KEPT = (*WAITING, 'expired', 'declined')
#: States in which the far end may be told the message is already here.
TAKEN = (*WAITING, 'delivered', 'declined')

#: What can go in a proposal line, and in a file name on any disk.
_MID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
_CONTROLS = 'its headers hold control characters'

_SCHEMA = '''
CREATE TABLE IF NOT EXISTS mail(
    mid TEXT PRIMARY KEY, sender TEXT, subject TEXT, date TEXT, usize INTEGER,
    csize INTEGER, sha256 TEXT, brought_by TEXT, taken REAL, file TEXT);
CREATE TABLE IF NOT EXISTS copy(
    mid TEXT REFERENCES mail(mid) ON DELETE CASCADE, recipient TEXT, state TEXT,
    until REAL, changed REAL, collected_by TEXT DEFAULT '', PRIMARY KEY(mid, recipient));
CREATE TABLE IF NOT EXISTS refused(
    mid TEXT PRIMARY KEY, sender TEXT, recipients TEXT, csize INTEGER, date TEXT,
    brought_by TEXT, at REAL, reason TEXT);
'''


def mailbox(address):
    """The callsign a message address names, or '' when it is not a radio address."""
    address = re.sub(r'^SMTP:', '', address.strip(), flags=re.I)
    call, at, domain = address.partition('@')
    if at and domain.lower() != 'winlink.org':
        return ''
    try:
        return canonical_call(call)
    except ValueError:
        return ''


def _marks(values):
    return ','.join('?' * len(values))


def plain(text):
    """Text from a stranger's message, safe on the operator's terminal."""
    return ''.join(c if c.isprintable() else '?' for c in text)


def when(seconds):
    return datetime.fromtimestamp(seconds).astimezone().strftime('%Y-%m-%d %H:%M %Z')


class HeldMail:
    def __init__(self, directory, rules, mycall, *, clock=time.time):
        self.directory, self.rules, self.clock = Path(directory), rules, clock
        self.mycall = base_call(mycall)
        #: What the operator has not been told yet.
        self.notices = deque()
        self._writer = ThreadPoolExecutor(1, thread_name_prefix='held-mail')
        #: (MID, addressee) handed over and not yet recorded as such.
        self._handed = set()
        #: How often each MID has been offered without the caller settling it.
        self._tries = Counter()
        self._tidied = None
        durable_mkdir(self.directory)
        remove_abandoned(self.directory)
        with self._db() as db:
            db.executescript(_SCHEMA)

    @classmethod
    def open(cls, directory, rules, mycall, **options):
        """The store, or None for a station that neither takes nor holds any."""
        if rules.calls or (Path(directory) / 'held.db').exists():
            return cls(directory, rules, mycall, **options)

    @contextmanager
    def _db(self, *, write=False):
        db = sqlite3.connect(self.directory / 'held.db', timeout=10)
        try:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=FULL')
            db.execute('PRAGMA foreign_keys=ON')
            with db:
                if write:
                    # Everything read below is still so when it is acted on,
                    # whichever process is at the store.
                    db.execute('BEGIN IMMEDIATE')
                yield db
        finally:
            db.close()

    def close(self):
        self._writer.shutdown()

    def _say(self, text):
        self.notices.append(plain(text))

    # -- rules ------------------------------------------------------------- #
    def _serves(self, call):
        return self.rules.anyone or call in self.rules.calls or base_call(call) in self.rules.calls

    def reaches(self, recipient, caller):
        caller = canonical_call(caller)
        return recipient == caller or self.rules.any_ssid and recipient == base_call(caller)

    def ours(self, message):
        """Whether it goes to the station's own inbox. A message that also names
        others does: the sender keeps their copies, one per station it calls."""
        return not self.rules.calls or any(
            call and base_call(call) == self.mycall for call in map(mailbox, message.recipients))

    def refusal(self, recipients, csize, date, room):
        """Why a message is not held here, or ''."""
        calls = [mailbox(address) for address in recipients]
        unreachable = [address for address, call in zip(recipients, calls) if not call]
        unserved = [call for call in calls if call and not self._serves(call)]
        if not recipients:
            return 'it names no addressee'
        if unreachable or unserved:
            names = ', '.join(re.sub(r'[^!-~]', '?', name)[:40] for name in (unreachable + unserved)[:3])
            return f'no mail is held here for {names}'
        if csize > self.rules.max_message_kb * 1024:
            return self._too_big(csize)
        try:
            written = datetime.strptime(date, '%Y/%m/%d %H:%M').replace(tzinfo=timezone.utc)
        except ValueError:
            written = None
        if written and self.clock() - written.timestamp() > self.rules.max_age_days * DAY:
            return f'it is dated {date}, over {self.rules.max_age_days} days ago'
        if csize > room:
            return 'there is no room for it now'
        return ''

    def _too_big(self, csize):
        return f'it is {csize} bytes compressed; the limit is {self.rules.max_message_kb * 1024}'

    def _used(self, db):
        """The messages waiting, and their bytes."""
        return db.execute(f'''SELECT COUNT(*), COALESCE(SUM(csize), 0) FROM mail WHERE mid IN
            (SELECT mid FROM copy WHERE state IN ({_marks(WAITING)}))''', WAITING).fetchone()

    def _room(self, db):
        count, used = self._used(db)
        return self.rules.space_mb * 1024 * 1024 - used if count < self.rules.max_messages else 0

    # -- a caller's session ------------------------------------------------ #
    def visit(self, caller, inbox):
        return Visit(self, canonical_call(caller), inbox)

    def _read(self, query, otherwise):
        """A store that cannot be read is the operator's to know of; the caller
        is still answered."""
        try:
            with self._db() as db:
                return query(db)
        except (OSError, sqlite3.Error) as error:
            self._say(f'held mail: cannot read the store: {error}')
            return otherwise

    def forward(self):
        """The calls to list as ours. A caller offers what is addressed to a listed
        call, so none is listed while there is no room for a full-sized message."""
        if not self.rules.calls:
            return ()
        if self._read(self._room, 0) < self.rules.max_message_kb * 1024:
            self._say('held mail: no room for more, so callers are not asked for any')
            return ()
        return self.rules.named

    def outbox(self, caller):
        """What waits for `caller`, oldest first, as it will be sent. A message
        that was offered before and not settled goes behind the others, and
        those that share that fate take turns to go first, so one that breaks
        every call it is sent in cannot keep the rest from being collected."""
        # Copied first: a hand-over recorded after this is still among them, and
        # one recorded before it is out of the rows.
        handed = self._handed.copy()
        rows = self._read(lambda db: db.execute(
            """SELECT mail.*, recipient FROM mail JOIN copy USING(mid)
            WHERE state = 'held' AND until > ? ORDER BY taken, mid""", (self.clock(),)).fetchall(), [])
        waiting = {}
        for row in rows:
            if (row['mid'], row['recipient']) not in handed and self.reaches(row['recipient'], caller):
                waiting.setdefault(row['mid'], (row, []))[1].append(row['recipient'])
        ready = []
        for mid, (row, recipients) in waiting.items():
            try:
                if not _MID.fullmatch(mid):
                    raise ValueError('its ID cannot be sent')
                ready.append(Packed(mid, row['subject'], self._blob(row), row['usize'], tuple(recipients)))
            except (OSError, ValueError) as error:
                self._say(f'held mail: {mid} for {", ".join(recipients)} cannot be offered: {error}')
        ordered = []
        for tries, group in groupby(sorted(ready, key=lambda p: self._tries[p.mid]),
                                    key=lambda p: self._tries[p.mid]):
            group = list(group)
            first = tries % len(group)
            ordered += group[first:] + group[:first]
        return ordered

    def _blob(self, row):
        if not row['file']:
            raise ValueError('its text is no longer kept')
        blob = (self.directory / row['file']).read_bytes()
        if hashlib.sha256(blob).hexdigest() != row['sha256']:
            raise ValueError('its file is damaged')
        return blob

    def handed(self, packed, caller, state):
        """`caller` has the message, or will not take it. It is not offered again
        from this moment, though the row that says so is still being written."""
        self._handed.update((packed.mid, recipient) for recipient in packed.recipients)
        self._writer.submit(self._record, packed, caller, state)

    def _record(self, packed, caller, state):
        try:
            with self._db() as db:
                db.executemany("""UPDATE copy SET state = ?, changed = ?, collected_by = ?
                    WHERE mid = ? AND recipient = ? AND state IN ('held', 'paused', 'expired')""",
                    [(state, self.clock(), caller, packed.mid, recipient) for recipient in packed.recipients])
        except (OSError, sqlite3.Error) as error:
            self._say(f'held mail: {packed.mid} went to {caller}, and that could not be recorded: {error}')
            return
        self._handed.difference_update((packed.mid, recipient) for recipient in packed.recipients)
        self._say(f'held mail: {packed.mid} for {", ".join(packed.recipients)} ' + (
            f'delivered to {caller}' if state == 'delivered' else
            f'was refused by {caller}; it stays here, and release offers it again'))
        self.tidy()

    def known(self):
        """The MIDs a sender may be told are here already."""
        return self._read(lambda db: {mid for mid, in db.execute(
            f'SELECT mid FROM copy WHERE state IN ({_marks(TAKEN)})', TAKEN)}, set())

    def defer(self, mid, csize):
        """Why an offered MID is left with its sender, or '' to take it."""
        if not _MID.fullmatch(mid):
            return 'its ID is not letters and digits'
        if not self.rules.calls:
            return ''
        if csize > self.rules.max_message_kb * 1024:
            return self._too_big(csize)

        def query(db):
            if db.execute("SELECT 1 FROM copy WHERE mid = ? AND state = 'deleted'", (mid,)).fetchone():
                return 'it was deleted here'
            row = db.execute('SELECT * FROM refused WHERE mid = ?', (mid,)).fetchone()
            if row and row['reason'] == _CONTROLS:
                return _CONTROLS
            return row and self.refusal(json.loads(row['recipients']), csize, row['date'], self._room(db))
        return self._read(query, '') or ''

    def take(self, message, blob, brought_by):
        """Hold the message durably and return its path, or raise MailRefused."""
        now, recipients = self.clock(), message.recipients
        path = self.directory / f'{file_stem(message.mid)}.lzh'
        with self._db(write=True) as db:
            reason = (_CONTROLS if any(re.search(r'[\0-\x08\n-\x1f\x7f]', part) for h in message.headers for part in h)
                      else self.refusal(recipients, len(blob), message.get('Date'), self._room(db)))
            db.execute('DELETE FROM refused WHERE mid = ?', (message.mid,))
            if reason:
                db.execute('INSERT INTO refused VALUES(?, ?, ?, ?, ?, ?, ?, ?)',
                           (message.mid, message.sender, json.dumps(recipients), len(blob),
                            message.get('Date'), brought_by, now, reason))
            else:
                write_durably(path, blob)
                calls = sorted(set(map(mailbox, recipients)))
                db.execute('DELETE FROM mail WHERE mid = ?', (message.mid,))
                db.execute('INSERT INTO mail VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                           (message.mid, message.sender, message.subject, message.get('Date'),
                            int.from_bytes(blob[2:6], 'little'), len(blob),
                            hashlib.sha256(blob).hexdigest(), brought_by, now, path.name))
                db.executemany("INSERT INTO copy VALUES(?, ?, 'held', ?, ?, '')",
                               [(message.mid, call, now + self.rules.keep_days * DAY, now) for call in calls])
        if reason:
            self._say(f'held mail: {message.mid} from {message.sender}, brought by {brought_by}, '
                      f'refused: {reason}')
            raise MailRefused(f'{message.mid} not accepted: {reason}')
        self._say(f'held mail: {message.mid} for {", ".join(calls)} from {message.sender}, '
                  f'brought by {brought_by}: {message.subject}')
        return path

    # -- upkeep ------------------------------------------------------------ #
    def poll(self):
        """Tidy the store hourly, off the caller's thread."""
        now = time.monotonic()
        if self._tidied is None or now - self._tidied >= TIDY_S:
            self._tidied = now
            self._writer.submit(self.tidy)

    def tidy(self):
        """Expire what has waited too long, and drop the text nobody can ask for."""
        now, space = self.clock(), self.rules.space_mb * 1024 * 1024
        try:
            with self._db(write=True) as db:
                expired = db.execute(f"""SELECT mail.*, recipient FROM mail JOIN copy USING(mid)
                    WHERE state IN ({_marks(WAITING)}) AND until <= ?""", (*WAITING, now)).fetchall()
                db.execute(f"""UPDATE copy SET state = 'expired', changed = ?
                    WHERE state IN ({_marks(WAITING)}) AND until <= ?""", (now, *WAITING, now))
                old = now - REMEMBER_DAYS * DAY
                db.execute(f"""DELETE FROM mail WHERE mid NOT IN (SELECT mid FROM copy
                    WHERE changed > ? OR state IN ({_marks(WAITING)}))""", (old, *WAITING))
                db.execute('DELETE FROM refused WHERE at <= ?', (old,))
                spare = space - self._used(db)[1]
                kept = set()
                for row in db.execute(f"""SELECT mid, file, csize, MAX(state IN ({_marks(WAITING)})) AS waiting
                        FROM mail JOIN copy USING(mid) WHERE state IN ({_marks(KEPT)})
                        GROUP BY mid ORDER BY waiting DESC, taken DESC""", (*WAITING, *KEPT)).fetchall():
                    if not row['waiting']:
                        spare -= row['csize']
                    if row['waiting'] or spare >= 0:
                        kept.add(row['file'])
                dropped = [row['file'] for row in db.execute("SELECT file FROM mail WHERE file != ''")
                           if row['file'] not in kept]
                db.executemany("UPDATE mail SET file = '' WHERE file = ?", [(name,) for name in dropped])
                named = {row['file'] for row in db.execute('SELECT file FROM mail')}
                for path in self.directory.glob('*.lzh'):
                    if path.name not in named:
                        path.unlink(missing_ok=True)
        except (OSError, sqlite3.Error) as error:
            self._say(f'held mail: cannot tidy the store: {error}')
            return
        for row in expired:
            self._say(f'held mail: {row["mid"]} for {row["recipient"]} from {row["sender"]} expired: '
                      f'nobody collected it since {when(row["taken"])}; release offers it again')

    # -- the operator ------------------------------------------------------ #
    def listing(self, states=KEPT):
        """One row per message and addressee, oldest first."""
        with self._db() as db:
            return [dict(row) for row in db.execute(f"""SELECT mail.*, recipient, state, until, changed,
                collected_by FROM mail JOIN copy USING(mid) WHERE state IN ({_marks(states)})
                ORDER BY taken, mid, recipient""", states)]

    def refusals(self):
        with self._db() as db:
            return [dict(row) for row in db.execute('SELECT * FROM refused ORDER BY at, mid')]

    def message(self, mid):
        with self._db() as db:
            row = db.execute('SELECT * FROM mail WHERE mid = ?', (mid,)).fetchone()
        if row is None:
            raise ValueError(f'No held message {mid}.')
        return Message.parse(decompress(self._blob(row)))

    def change(self, mid, state, recipient=None):
        """Pause, release or delete the copies still here; returns whose they were."""
        sources = dict(paused=('held',), held=('paused', 'expired', 'declined'), deleted=KEPT)[state]
        now = self.clock()
        with self._db(write=True) as db:
            rows = [row for row in db.execute(f"""SELECT recipient, state, file FROM copy JOIN mail USING(mid)
                    WHERE mid = ? AND state IN ({_marks(sources)})""", (mid, *sources))
                    if recipient in (None, row['recipient'])]
            if state == 'held' and rows and not rows[0]['file']:
                raise ValueError(f'The text of {mid} is no longer here.')
            for row in rows:
                until = (now + self.rules.keep_days * DAY
                         if state == 'held' and row['state'] != 'paused' else None)
                db.execute("""UPDATE copy SET state = ?, changed = ?, until = COALESCE(?, until)
                    WHERE mid = ? AND recipient = ?""", (state, now, until, mid, row['recipient']))
        if state == 'deleted':
            self.tidy()
        return [row['recipient'] for row in rows]

    def status(self):
        with self._db() as db:
            states = Counter()
            for state, count in db.execute('SELECT state, COUNT(*) FROM copy GROUP BY state'):
                states[state] = count
            calls = dict(db.execute("""SELECT recipient, COUNT(*) FROM copy WHERE state = 'held'
                GROUP BY recipient ORDER BY recipient""").fetchall())
            refused, = db.execute('SELECT COUNT(*) FROM refused').fetchone()
            space = self.rules.space_mb * 1024 * 1024
            return dict(taking=bool(self.rules.calls), calls=list(self.rules.named), anyone=self.rules.anyone,
                        waiting=calls, paused=states['paused'], expired=states['expired'],
                        declined=states['declined'], delivered=states['delivered'], refused=refused,
                        used_bytes=self._used(db)[1], space_bytes=space)

    def status_line(self):
        now = self.status()
        served = ', '.join([*now['calls'], *(['anyone'] if now['anyone'] else [])])
        waiting = sum(now['waiting'].values())
        parts = [f'{waiting} waiting' + (' (' + ', '.join(f'{call} {n}' for call, n in now['waiting'].items()) + ')'
                                         if waiting else '')]
        parts += [f'{now[name]} {name}' for name in ('paused', 'expired', 'declined', 'delivered', 'refused')
                  if now[name]]
        return (f'held mail: {"taking for " + served if now["taking"] else "taking none"}; ' + ', '.join(parts)
                + f'; {now["used_bytes"] / 1024:.0f} of {now["space_bytes"] // 1024} kB used')


class Visit(InboxStore):
    """One caller's session: what it may leave, and what waits for it."""

    def __init__(self, held, caller, inbox):
        super().__init__([inbox], save_to=inbox)
        self.held, self.caller = held, caller
        self.forward, self.outbox = held.forward(), held.outbox(caller)
        self.mids |= held.known()
        self._settled, self._tried = set(), set()

    def defer(self, mid, csize):
        return self.held.defer(mid, csize)

    def _write(self, message, blob):
        if self.held.ours(message):
            return super()._write(message, blob)
        return self.held.take(message, blob, self.caller)

    def settle(self, session):
        """Record what the far end has shown it has, or will not take."""
        session.confirm()
        for offer in session.proposals:
            state = ('delivered' if offer.confirmed or offer.status == 'duplicate'
                     else 'declined' if offer.status == 'rejected' else '')
            if state and offer.packed and offer.mid not in self._settled:
                self._settled.add(offer.mid)
                self.held.handed(offer.packed, self.caller, state)
            elif offer.packed and not state and offer.mid not in self._tried:
                self._tried.add(offer.mid)
                self.held._tries[offer.mid] += 1
