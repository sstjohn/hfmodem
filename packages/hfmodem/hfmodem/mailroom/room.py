# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station mail. A copy is the unit of delivery and of read state."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import NamedTuple
import uuid

from ..radiopost.errors import RadioPostError
from ..radiopost.identity import RECEIVE, SEND, base_call, lowercase, same_address
from ..radiopost.message import open_air
from ..radiopost.store import Store, Queued, Received, _BASE, _readable
from . import cross, evidence
from .address import NETWORKS, Box, routed, rp_account, to_rp_wire, wl_address

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
PRAGMA foreign_keys=ON;
BEGIN IMMEDIATE;
""" + _BASE + """
CREATE TABLE IF NOT EXISTS message(
  id        INTEGER PRIMARY KEY,
  form      TEXT NOT NULL,
  native    TEXT NOT NULL,
  raw       BLOB NOT NULL,

  net       TEXT NOT NULL,
  name      TEXT NOT NULL,
  office    TEXT NOT NULL DEFAULT '',
  proof     TEXT NOT NULL,
  subject   TEXT NOT NULL,
  date      INTEGER NOT NULL,
  size      INTEGER NOT NULL,
  files     INTEGER NOT NULL DEFAULT 0,
  thread    INTEGER NOT NULL,
  answers   INTEGER REFERENCES message(id),
  via_door  TEXT NOT NULL,
  via_peer  TEXT NOT NULL DEFAULT '',
  via_session INTEGER,
  arrived   INTEGER NOT NULL,
  UNIQUE(form, native));
CREATE TABLE IF NOT EXISTS mailbox_id(
  message INTEGER PRIMARY KEY REFERENCES message(id) ON DELETE CASCADE,
  identity TEXT NOT NULL, sender TEXT NOT NULL, recipient TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS by_identity ON mailbox_id(identity,sender,recipient);
CREATE TABLE IF NOT EXISTS copy(
  id        INTEGER PRIMARY KEY,
  message   INTEGER NOT NULL REFERENCES message(id),
  role      TEXT NOT NULL,
  net       TEXT NOT NULL, name TEXT NOT NULL, office TEXT NOT NULL DEFAULT '',
  box       TEXT NOT NULL,
  state     TEXT NOT NULL,
  why       TEXT NOT NULL DEFAULT '',
  route     TEXT NOT NULL DEFAULT '',
  station     TEXT NOT NULL DEFAULT '',
  claim     TEXT NOT NULL DEFAULT '',
  claimed   INTEGER,
  expires   INTEGER,
  changed   INTEGER NOT NULL,
  UNIQUE(message, box, net, name, office));
CREATE INDEX IF NOT EXISTS copy_waiting ON copy(net, name, office, state);
CREATE INDEX IF NOT EXISTS active_claim ON copy(claim) WHERE state='offered';
CREATE TABLE IF NOT EXISTS post_call(id INTEGER PRIMARY KEY, offers TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS attempt(
  id INTEGER PRIMARY KEY, copy INTEGER NOT NULL REFERENCES copy(id),
  at INTEGER NOT NULL, door TEXT NOT NULL, kind TEXT NOT NULL,
  station TEXT NOT NULL DEFAULT '', dial_hz INTEGER, mode TEXT NOT NULL DEFAULT '',
  outcome TEXT NOT NULL,
  bytes INTEGER NOT NULL DEFAULT 0, detail TEXT NOT NULL DEFAULT '', record TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS attempt_copy ON attempt(copy);
CREATE TABLE IF NOT EXISTS partial(
  peer TEXT NOT NULL, native TEXT NOT NULL, total INTEGER, data BLOB NOT NULL,
  fruitless INTEGER NOT NULL DEFAULT 0, at INTEGER NOT NULL, PRIMARY KEY(native));
CREATE TABLE IF NOT EXISTS seen(
  form TEXT NOT NULL, native TEXT NOT NULL, verdict TEXT NOT NULL, why TEXT NOT NULL DEFAULT '',
  metadata TEXT, until INTEGER NOT NULL, PRIMARY KEY(form, native));
CREATE TABLE IF NOT EXISTS home(
  net TEXT NOT NULL, name TEXT NOT NULL, office TEXT NOT NULL DEFAULT '',
  kind TEXT NOT NULL, hotp BLOB, counter INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(net,name,office));
CREATE TABLE IF NOT EXISTS signin_failure(call TEXT NOT NULL, at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS chat_notice(
  source TEXT, destination TEXT, data TEXT NOT NULL, PRIMARY KEY(source,destination));
CREATE TABLE IF NOT EXISTS chat_cancel(copy INTEGER PRIMARY KEY REFERENCES copy(id));
CREATE TABLE IF NOT EXISTS outbox_file(
  message INTEGER PRIMARY KEY REFERENCES message(id) ON DELETE CASCADE, path TEXT NOT NULL, digest BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS chat_import(path TEXT PRIMARY KEY, stamp TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS board_submission(
  message INTEGER PRIMARY KEY REFERENCES message(id), session TEXT NOT NULL, authenticated INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS book(
  net TEXT NOT NULL, name TEXT NOT NULL, office TEXT NOT NULL DEFAULT '',
  card TEXT NOT NULL DEFAULT '',
  source TEXT NOT NULL,
  first INTEGER NOT NULL, last INTEGER NOT NULL, used INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(net, name, office));
""" + cross.SCHEMA + """
COMMIT;
"""


@dataclass(frozen=True)
class Draft:
    form: str
    native: str
    raw: bytes
    sender: Box
    proof: str
    subject: str
    date: int
    to: tuple
    cc: tuple = ()
    answers: int | None = None
    files: int = 0


class Filed(NamedTuple):
    id: int | None
    verdicts: dict
    duplicate: bool = False

    @property
    def ok(self):
        return bool(self.id) and not any(self.verdicts.values())

    @property
    def why(self):
        return next(filter(bool, self.verdicts.values()), '')


class Item(NamedTuple):
    copy_id: int
    form: str
    native: str
    raw: bytes
    lost: tuple = ()


def winlink(message, block=None, *, operator=False):
    from ..winlink.lzhuf import compress, MAX_MESSAGE
    if not message.mid:
        raise ValueError('Missing Winlink MID.')
    if block is None:
        rendered = message.render()
        if len(rendered) > MAX_MESSAGE or len(block := compress(rendered)) > MAX_MESSAGE:
            raise ValueError(f'Winlink takes at most {MAX_MESSAGE} bytes.')
    from .migrate import timestamp
    return Draft('wl', message.mid, block, wl_address(message.sender),
                 'operator' if operator else 'callsign', message.subject,
                 timestamp(message.get('Date')), tuple(map(wl_address, message.get_all('To'))),
                 tuple(map(wl_address, message.get_all('Cc'))), files=len(message.attachments))


_COPIES = " FROM message m JOIN copy c ON m.id=c.message LEFT JOIN rendering r ON r.copy=c.id "
_RP_COPY = " WHERE coalesce(r.form,m.form)='rp' AND coalesce(r.native,m.native)=? "
_FIELDS = """SELECT m.id, coalesce(r.form,m.form) AS form, coalesce(r.native,m.native) AS native,
    {body}coalesce(length(r.raw),m.size) AS size,
    m.net,m.name,m.office,m.proof,m.subject,m.date,m.files,m.thread,m.answers,
    m.via_door,m.via_peer,m.via_session,m.arrived,r.reference,r.owner,r.network,r.operator,r.lost,
    c.id AS copy_id, c.role, c.net AS target_net, c.name AS target_name,
    c.office AS target_office, c.state, c.why, c.route, c.changed, c.station, c.expires,
    (SELECT outcome FROM attempt WHERE copy=c.id ORDER BY id DESC LIMIT 1) AS last, c.box
    """ + _COPIES
_ROWS = _FIELDS.format(body="coalesce(r.raw,m.raw) AS raw, ")


def target(row):
    return Box(row['target_net'], row['target_name'], row['target_office'])


def office_delivery(db, mid, host, accepted, token, now):
    from ..radiopost.message import id_bytes
    native = id_bytes(mid).hex()
    detail = f'Signed receipt from {host}'
    for address in accepted:
        copies = db.execute("SELECT c.id" + _COPIES + _RP_COPY + '''AND c.box='out'
            AND c.state IN ('waiting','unconfirmed','taken') AND c.net='rp'
            AND c.office=? AND c.name||'@'||c.office=?''', (native, host, lowercase(address))).fetchall()
        for copy, in copies:
            db.execute("UPDATE copy SET state='delivered',station=?,why=?,changed=? WHERE id=?",
                       (host, detail, now, copy))
            db.execute("INSERT INTO attempt(copy,at,door,kind,station,outcome,detail,record,delivery) "
                       "VALUES(?,?,'rp','office',?,'delivered',?,?,'office')", (copy, now, host, detail, token))


def save_message(db, draft, now, door, peer='', session=None):
    thread = db.execute('SELECT thread FROM message WHERE id=?', (draft.answers,)).fetchone()
    cursor = db.execute("""INSERT INTO message(form,native,raw,net,name,office,proof,subject,date,
        size,files,thread,answers,via_door,via_peer,via_session,arrived)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(form,native) DO NOTHING""",
        (draft.form, draft.native, draft.raw, *draft.sender, draft.proof, draft.subject, draft.date,
         len(draft.raw), draft.files, thread[0] if thread else 0, draft.answers, door, peer, session, now))
    if cursor.rowcount:
        ident = cursor.lastrowid
        if not thread:
            db.execute('UPDATE message SET thread=id WHERE id=?', (ident,))
    else:
        ident, = db.execute('SELECT id FROM message WHERE form=? AND native=?',
                            (draft.form, draft.native)).fetchone()
    return ident, bool(cursor.rowcount)


class Room(Store):
    schema = _SCHEMA
    _radio = ''
    _lx = None

    @property
    def lx(self):
        if not self.mail.lx:
            raise ValueError('Set up [mail.lx] in the station file first.')
        if self._lx is None:
            from .reticulum import Contact
            self._lx = Contact(self, clock=self.clock)
            self._lx.sync()
        return self._lx

    def __init__(self, path, *, clock=time.time, existing=False):
        super().__init__(path, clock=clock, existing=existing)
        if not existing:
            with self._change() as db:
                if 'delivery' not in {r[1] for r in db.execute('PRAGMA table_info(attempt)')}:
                    db.execute("ALTER TABLE attempt ADD COLUMN delivery TEXT NOT NULL DEFAULT 'none'")
                    db.execute("ALTER TABLE attempt ADD COLUMN sent_as TEXT NOT NULL DEFAULT ''")
                    db.execute("ALTER TABLE attempt ADD COLUMN proof TEXT NOT NULL DEFAULT 'none'")
                    for number, door, kind, outcome in db.execute('SELECT id,door,kind,outcome FROM attempt'):
                        db.execute('UPDATE attempt SET delivery=? WHERE id=?',
                                   (evidence.level(door, kind, outcome), number))

    @classmethod
    def preview(cls, path, station=None):
        from ..core import config
        settings = config.load(station) if station and station.is_file() else None
        room = cls(path, existing=True)
        room.mycall = os.environ.get('MYCALL') or (settings.station.mycall if settings else '')
        room.mail = settings.mail if settings else config.Mail()
        room.imports = []
        room._db.row_factory = sqlite3.Row
        room._db.execute('PRAGMA query_only=ON')
        room._db.execute('BEGIN')
        room._token = None
        return room

    @classmethod
    def open(cls, path=None, *, clock=time.time, outbox=None, mycall='', history=None, extra=(),
             data=None, station=None, mail=None, vmail=None, held_mail=None):
        from ..core import config
        from .migrate import import_lock, migrate
        station = Path(station or os.environ.get(config.STATION_ENV, 'station.toml')).expanduser().resolve()
        settings = config.load(station) if mail is None and station.is_file() else None
        if path is None:
            from ..core.public_data import data_root
            path = (data or data_root()) / 'mailroom' / 'room.db'
            mycall = mycall or os.environ.get('MYCALL', '')
            if settings and settings.station.mail_dir and not outbox:
                outbox = station.parent / Path(settings.station.mail_dir).expanduser()
            outbox = outbox or Path.home() / 'radio' / 'outbox'
        with import_lock(path):
            room = cls(path, clock=clock)
            try:
                if os.name == 'posix':
                    room.path.chmod(0o600)
                room._db.row_factory = sqlite3.Row
                room._token = ''
                room.held_mail = held_mail or (settings.held_mail if settings else config.HeldMail())
                room.mail = mail or (settings.mail if settings else config.Mail())
                if not mycall and settings:
                    mycall = os.environ.get('MYCALL') or settings.station.mycall
                room.mycall = mycall.upper()
                room.notes = []
                room.imports = []
                room.drops = {}
                migrate(room, outbox, history, extra, vmail)
                if room.mail.internet:
                    from .internet import setup
                    setup(room)
                from .internet import index_inbox
                index_inbox(room)
                room._recover()
                return room
            except BaseException:
                room.close()
                raise

    @contextmanager
    def _change(self):
        with self._lock:
            if self._db.in_transaction:
                yield self._db
            else:
                with self._db:
                    self._db.execute('BEGIN IMMEDIATE')
                    yield self._db

    def _remember(self, box, source, card=None):
        now = self._now()
        self._db.execute("""INSERT INTO book VALUES(?,?,?,?,?,?,?,?)
            ON CONFLICT(net,name,office) DO UPDATE SET last=excluded.last,
            card=coalesce(?,card), used=used+excluded.used,
            source=CASE WHEN excluded.source='typed' THEN 'typed' ELSE source END""",
            (*box, card or '', source, now, now, int(source == 'typed'), card))

    def book(self):
        return self._rows('SELECT * FROM book ORDER BY used DESC, last DESC, net, name, office')

    def card(self, label, boxes):
        with self._change():
            for box in boxes:
                self._remember(box, 'typed', label)

    def known(self, form, native):
        rows = self._rows('SELECT verdict,why FROM seen WHERE form=? AND native=? AND until>?',
                          form, native, self._now())
        if rows:
            verdict, why = rows[0]
            return verdict if not why else f'{verdict}:{why}'
        if self._rows("""SELECT 1 FROM message m JOIN copy c ON c.message=m.id
                WHERE m.form=? AND m.native=? AND (c.box='in' OR c.box='mirror' OR c.route='hold'
                OR EXISTS (SELECT 1 FROM rendering WHERE copy=c.id))""", form, native):
            return 'taken'

    def file(self, draft, *, door, peer='', session=None):
        boxes = (*draft.to, *draft.cc)
        if not boxes:
            raise ValueError('Give at least one mailbox.')
        verdicts = {box: '' for box in boxes}
        with self._change() as db:
            known = self.known(draft.form, draft.native)
            if door != 'operator' and known and known.startswith('refused:'):
                return Filed(None, {box: known[8:] for box in boxes}, True)
            prior = db.execute('SELECT id FROM message WHERE form=? AND native=?',
                               (draft.form, draft.native)).fetchone()
            if prior and (door == 'operator' or known):
                return Filed(prior[0], verdicts, True)
            if door == 'bbs' and len(boxes) == 1 and boxes[0].net == 'bbs':
                operator = boxes[0].name in ('SYSOP', self.mycall)
                return self._file(draft, door, peer, incoming=operator, route='hold')
            if door not in ('operator', 'migrated'):
                if result := cross.file(self, draft, door, peer, session):
                    return result
            return self._file(draft, door, peer, session, incoming=door != 'operator')

    def _file(self, draft, door, peer='', session=None, *, incoming=False, state=None,
              route='', why='', arrived=None, changed=None, expires=None, station='', outgoing='out'):
        db = self._db
        now = self._now() if arrived is None else arrived
        ident, created = save_message(db, draft, now, door, peer, session)
        if created and incoming:
            self._remember(draft.sender, 'mail')
        verdicts = {}
        for role, addresses in (('to', draft.to), ('cc', draft.cc)):
            for box in addresses:
                added = db.execute("""INSERT INTO copy(message,role,net,name,office,box,state,route,
                    why,changed,expires,station) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT DO NOTHING""",
                    (ident, role, *box, 'in' if incoming else outgoing, state or ('unread' if incoming else 'waiting'),
                     route, why, now if changed is None else changed, expires, station))
                if added.rowcount and not incoming:
                    self._remember(box, 'typed' if door == 'operator' else 'mail')
                verdicts[box] = ''
        if incoming and draft.form in ('rp', 'internet'):
            from .internet import index_inbox
            if index_inbox(self, ident):
                return Filed(ident, verdicts, True)
        return Filed(ident, verdicts, not created)

    def prepare(self):
        from .internet import prepare
        if self._token is not None:
            prepare(self)

    def headers(self):
        self.prepare()
        self._recover_claims()
        return self._rows(_FIELDS.format(body='') + "WHERE c.box IN ('in','out') ORDER BY m.date DESC,m.id DESC,c.id")

    def copy(self, number, *, inbox=False):
        boxes = "c.box='in'" if inbox else "c.box IN ('in','out')"
        rows = self._rows(_ROWS + "WHERE c.id=? AND " + boxes, number)
        if not rows:
            raise LookupError('No such copy.')
        return rows[0]

    def attempts(self, number):
        return self._rows('SELECT * FROM attempt WHERE copy=? ORDER BY id DESC', number)

    def inbox(self, box=None, *, unread=False):
        query = _ROWS + ("WHERE c.box IN ('in','mailbox') AND (c.expires IS NULL OR c.expires>?)"
                         if box else "WHERE c.box='in'")
        if unread:
            query += " AND c.state='unread'"
        if box:
            query += ' AND (c.net,c.name,c.office)=(?,?,?)'
        return self._rows(query + ' ORDER BY m.date DESC,m.id DESC', *((self._now(), *box) if box else ()))

    def outbox(self, *, open_only=False, offer=()):
        self.prepare()
        abandoned = self._recover_claims(opening=self._token is None)
        query = _ROWS + "WHERE c.box='out'"
        if offer:
            marks = ','.join('?' * len(offer))
            query = _ROWS + f"WHERE c.box IN ('out','call') AND coalesce(r.native,m.native) IN ({marks})"
        if open_only:
            query += " AND c.state IN ('waiting','offered','unconfirmed')"
        rows = self._rows(query + ' ORDER BY m.date DESC,m.id DESC,c.id', *offer)
        if self._token is None:
            from .cross import service
            for i, row in enumerate(rows):
                if row['form'] == 'email' and not row['operator']:
                    parent = self._rows('SELECT form FROM message WHERE id=?', row['answers'])
                    via = [parent[0][0]] if parent else self.mail.email_via
                    if form := service(self, via):
                        rows[i] = dict(row, form=form, operator='')
        if abandoned:
            return [dict(row, state='unconfirmed' if row['last'] == 'unconfirmed' else 'waiting')
                    if row['copy_id'] in abandoned else row for row in rows]
        return rows

    def read(self, message_id, box, *, copy_id=None):
        with self._change() as db:
            row = db.execute(_ROWS + """WHERE m.id=? AND c.box IN ('in','mailbox')
                AND (c.net,c.name,c.office)=(?,?,?) AND (c.expires IS NULL OR c.expires>?)
                AND (? IS NULL OR c.id=?) ORDER BY c.box LIMIT 1""",
                (message_id, *box, self._now(), copy_id, copy_id)).fetchone()
            if not row:
                raise ValueError('No such message in this mailbox.')
            db.execute("UPDATE copy SET state='read',changed=? WHERE id=? AND state='unread'",
                       (self._now(), row['copy_id']))
            return row

    def partial(self, peer, native):
        rows = self._rows('SELECT data FROM partial WHERE native=?', native)
        return rows[0][0] if rows else b''

    def keep_partial(self, peer, native, data, total=None, fruitless=0):
        with self._change() as db:
            db.execute("""INSERT INTO partial VALUES(?,?,?,?,?,?) ON CONFLICT(native)
                DO UPDATE SET peer=excluded.peer,total=excluded.total,data=excluded.data,
                fruitless=excluded.fruitless,at=excluded.at WHERE length(data)<=length(excluded.data)""",
                (peer, native, total, data, fruitless, self._now()))

    def drop_partial(self, native):
        with self._change() as db:
            db.execute('DELETE FROM partial WHERE native=?', (native,))

    def close(self):
        if getattr(self, '_token', ''):
            with self._change() as db:
                self._release(db, self._token, self._now())
            self._token = ''
        if self._lx is not None:
            self._lx.store.close()
            self._lx = None
        super().close()

    @staticmethod
    def _release(db, token, now, *, copy_id=None):
        db.execute("""UPDATE copy SET state=CASE
            WHEN id IN (SELECT copy FROM chat_cancel) THEN 'withdrawn'
            WHEN
            (SELECT outcome FROM attempt a WHERE a.copy=copy.id AND outcome NOT IN ('dropped','no-link')
             ORDER BY a.id DESC LIMIT 1)='unconfirmed'
            THEN 'unconfirmed' ELSE 'waiting' END,claim='',claimed=NULL,changed=?
            WHERE state='offered' AND claim=? AND (? IS NULL OR id=?)""",
            (now, token, copy_id, copy_id))

    def _recover_claims(self, *, opening=False):
        from ..core import claim
        abandoned = set()
        for token, in self._rows("SELECT DISTINCT claim FROM copy WHERE state='offered' AND claim!=?", self._token or ''):
            pid, started, _ = token.split('|', 2)
            try:
                if not claim._exited(int(pid)) and (not opening or claim.process_matches(int(pid), started)):
                    continue
            except (claim.ClaimError, OSError):
                continue
            if self._token is None:
                abandoned.update(n for n, in self._rows('SELECT id FROM copy WHERE claim=?', token))
            else:
                with self._change() as db:
                    self._release(db, token, self._now())
        return abandoned

    def _recover(self):
        self._recover_claims(opening=True)
        with self._change() as db:
            now = self._now()
            expired = db.execute("""UPDATE copy SET state='expired',changed=? WHERE expires<=?
                AND (route!='hold' OR net='chat') AND state IN ('waiting','unconfirmed') RETURNING id""", (now, now)).fetchall()
            for ident, in expired:
                cross.notice(self, db.execute(_ROWS + 'WHERE c.id=?', (ident,)).fetchone(), 'expired')

    def _available(self, net, box=None, *, held=True):
        self._recover_claims()
        query = _ROWS + """WHERE c.box='out' AND c.net=?
            AND coalesce(r.form,m.form) IN (?,?) AND c.route!='gateway'
            AND c.state IN ('waiting','unconfirmed') AND c.why!='paused'
            AND (expires IS NULL OR expires>?)"""
        forms = NETWORKS[net].forms
        params = [net, forms[0], forms[-1], self._now()]
        if not held:
            query += " AND c.route!='hold'"
        if box:
            query += ' AND (c.name,c.office)=(?,?)'
            params.extend((box.name, box.office))
        return self._rows(query + ' ORDER BY m.arrived,c.id', *params)

    def waiting_calls(self, net='rp', *, held=True):
        """Calls that can collect mail on this service, without claiming it."""
        if net in ('wl', 'chat'):
            return sorted({r['target_name'] for r in self._available(net, held=held)
                           if r['raw'] and not r['target_office']})
        account = self.credential
        now = self._now()
        if net != 'rp' or not account or not account.flags & SEND or account.expires <= now:
            return []
        waiting = {target(r) for r in self._available(net) if _readable(r['raw'])}
        if not waiting:
            return []
        calls = set()
        offices = self.offices
        for raw, in self._rows('SELECT DISTINCT credential FROM session WHERE credential IS NOT NULL'):
            try:
                peer = offices.verify(raw, now, RECEIVE)
            except RadioPostError:
                continue
            if rp_account(peer.address) in waiting:
                calls.add(base_call(peer.operator))
        return sorted(calls)

    def waiting(self, box, *, for_door, radio=''):
        if box.net != for_door:
            return []
        with self._change():
            if radio == '' and NETWORKS[box.net].peer == 'call':
                radio = box.name
            return self._claim(self._available(for_door, box), radio=radio)

    def _claim(self, rows, *, radio=''):
        from ..core import claim
        if rows and not self._token:
            pid = os.getpid()
            self._token = f'{pid}|{claim.process_started(pid)}|{uuid.uuid4().hex}'
        items = []
        for row in rows:
            if row['form'] == 'email' or not cross.eligible(self, row, radio):
                continue
            if row['operator'] == '' and not self._db.execute(
                    'SELECT 1 FROM rendering WHERE copy=? AND form=? AND native=?',
                    (row['copy_id'], row['form'], row['native'])).fetchone():
                continue
            if self._db.execute("""UPDATE copy SET state='offered',claim=?,claimed=?,changed=?
                    WHERE id=? AND state IN ('waiting','unconfirmed')""",
                    (self._token, self._now(), self._now(), row['copy_id'])).rowcount:
                if row['state'] == 'unconfirmed' and not row['last']:
                    self._db.execute("""INSERT INTO attempt(copy,at,door,kind,outcome,bytes)
                        VALUES(?,?,?,'gateway','unconfirmed',?)""", (row['copy_id'], row['changed'],
                                                                   row['form'], row['size']))
                lost = tuple(json.loads(row['lost'])) if row['lost'] else ()
                items.append(Item(row['copy_id'], row['form'], row['native'], row['raw'], lost))
        return items

    def _progress(self, copy_id, form, size, station='', kind='direct'):
        with self._change() as db:
            db.execute("""INSERT INTO attempt(copy,at,door,kind,station,outcome,bytes,record,delivery,proof)
                SELECT c.id,?,?,?,?, 'unconfirmed',?,?,'uncertain',m.proof FROM copy c JOIN message m ON m.id=c.message
                WHERE c.id=? AND c.claim=? AND c.state='offered'""",
                (self._now(), form, kind, station, size, self._token, copy_id, self._token))

    def settle(self, copy_id, outcome, *, station='', dial_hz=None, mode='', bytes=0, detail='',
               kind='direct', door=None, record=''):
        state = {'duplicate':'taken', 'taken':'taken', 'refused':'refused', 'no-link':'waiting',
                 'dropped':'waiting', 'unconfirmed':'unconfirmed', 'collected':'collected', 'delivered':'delivered'}[outcome]
        with self._change() as db:
            row = db.execute(_ROWS + "WHERE c.id=? AND c.state='offered' AND c.claim=?",
                             (copy_id, self._token)).fetchone()
            if not row:
                return False
            changed = db.execute("""UPDATE attempt SET outcome=?,station=?,dial_hz=?,mode=?,detail=?,
                kind=?,bytes=?,record=? WHERE copy=? AND record=?""",
                (outcome, station, dial_hz, mode, detail, kind, bytes, record, copy_id, self._token))
            if state == 'waiting':
                previous = db.execute("""SELECT outcome FROM attempt WHERE copy=?
                    AND outcome NOT IN ('dropped','no-link') ORDER BY id DESC LIMIT 1""", (copy_id,)).fetchone()
                if previous and previous[0] == 'unconfirmed':
                    state = 'unconfirmed'
            if not changed.rowcount:
                db.execute("""INSERT INTO attempt(copy,at,door,kind,station,dial_hz,mode,outcome,bytes,detail,record)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?)""", (copy_id, self._now(), door or row['form'], kind, station, dial_hz,
                                                     mode, outcome, bytes, detail, record))
            db.execute("""UPDATE copy SET state=?,claim='',claimed=NULL,why=?,station=?,changed=? WHERE id=?""",
                       (state, detail, station, self._now(), copy_id))
            db.execute("""UPDATE attempt SET delivery=?,sent_as=?,proof=? WHERE id=
                       (SELECT max(id) FROM attempt WHERE copy=?)""",
                       (evidence.level(door or row['form'], kind, outcome), evidence.sent_as(self, row),
                        row['proof'], copy_id))
            if state in ('taken', 'refused') or state == 'delivered' and kind in ('direct', 'resource'):
                cross.notice(self, row, state, detail)
            return True

    def retry(self, copy_id):
        with self._change() as db:
            return db.execute("""UPDATE copy SET state='waiting',why='',expires=NULL,changed=?
                WHERE id=? AND box='out' AND state IN ('refused','expired')""", (self._now(), copy_id)).rowcount

    def withdraw(self, copy_id):
        with self._change() as db:
            if isinstance(copy_id, bytes):
                db.execute('DELETE FROM deferred WHERE id=?', (copy_id,))
                condition = "id IN (SELECT c.id" + _COPIES + _RP_COPY + ")"
                value = copy_id.hex()
            else:
                condition, value = 'id=?', copy_id
            changed = db.execute(f"""UPDATE copy SET state='withdrawn',why='',changed=? WHERE {condition} AND box='out'
                AND state IN ('waiting','unconfirmed','refused','expired')""", (self._now(), value)).rowcount
            if changed and isinstance(copy_id, int):
                row = self.copy(copy_id)
                if row['form'] == 'rp' and row['operator'] is None:
                    self._readdress(db, row)
            return changed

    def _readdress(self, db, row):
        from ..radiopost.message import EMAIL, Message
        from ..radiopost.signing import SIGNATURE
        rows = self._rows(_ROWS + "WHERE m.id=? AND c.box='out' AND c.state IN "
                          "('waiting','unconfirmed','offered') ORDER BY c.id", row['id'])
        if not rows:
            return
        if any(r['state'] == 'offered' for r in rows):
            raise ValueError('Wait for the call to end before withdrawing this copy.')
        to = [target(r) for r in rows if r['role'] == 'to']
        cc = [target(r) for r in rows if r['role'] == 'cc']
        if not to:
            to.append(cc.pop(0))
        original = open_air(row['raw'])
        fields = {k: v for k, v in original.fields.items() if k not in (SIGNATURE, EMAIL, 4)}
        fields[3] = list(map(to_rp_wire, to))
        if cc:
            fields[4] = list(map(to_rp_wire, cc))
        fields[5] = self._now()
        msg = self.sign(routed(Message.from_fields(fields), to + cc))
        if SIGNATURE in original.fields and SIGNATURE not in msg.fields:
            raise ValueError('Restore the signing key before replacing this message.')
        if db.execute("SELECT 1 FROM message WHERE form='rp' AND native=?", (msg.content_id.hex(),)).fetchone():
            raise ValueError('The replacement already exists. Check mail out before trying again.')
        self.queue(msg, to=to, cc=cc, answers=row['answers'])
        for r in rows:
            db.execute("UPDATE copy SET route=?,expires=?,why=? WHERE message="
                       "(SELECT id FROM message WHERE form='rp' AND native=?) AND (net,name,office)=(?,?,?)",
                       (r['route'], r['expires'], 'paused' if r['why'] == 'paused' else '',
                        msg.content_id.hex(), *target(r)))
        note = f'Queued a new message {msg.id} for the remaining recipients.'
        if any(r['state'] == 'unconfirmed' for r in rows):
            note += ' A recipient may get a second copy.'
        db.execute("UPDATE copy SET state='withdrawn',changed=?,why=? WHERE message=? AND box='out' "
                   "AND (id=? OR state IN ('waiting','unconfirmed'))", (self._now(), note, row['id'], row['copy_id']))

    def rp_box(self, address):
        """RadioPost and e-mail addresses look alike. A known office or mail sent there tells them apart."""
        box = rp_account(address)
        domain = lowercase(address).rpartition('@')[2]
        known = {d for d, in self._rows('SELECT domain FROM office_key')}
        if account := self.credential:
            known.add(lowercase(account.domain))
        return box if domain in known or self._rows(
            "SELECT 1 FROM copy WHERE net='rp' AND name=? AND office=?", box.name, box.office) else wl_address(address)

    def _rp(self, message, air, *, incoming=False, session=None, to=None, cc=None, third_party=None):
        parent = self._rows("SELECT id FROM message WHERE form='rp' AND native=?",
                            message.reply_to.hex()) if message.reply_to else []
        sender = self.rp_box(message.sender)
        proof = 'operator'
        if incoming:
            account = self.credential
            to = (rp_account(account.address if account else message.recipients[0]),)
            cc = ()
            if third_party is not None:
                sender = wl_address(message.sender) if third_party else rp_account(message.sender)
            prover = self.sender_account(session)
            proof = 'none'
            if prover and same_address(message.sender, prover.address):
                sender, proof = rp_account(message.sender), 'rp-session'
            if cross.carried(message.body):
                proof = 'none'
        elif to is None:
            email = message.email_targets

            def recipient(addr):
                if lowercase(addr) in email:
                    return wl_address(addr)
                return rp_account(addr) if message.reply_to else self.rp_box(addr)

            to = tuple(map(recipient, message.to))
            cc = tuple(map(recipient, message.cc or ()))
        return Draft('rp', message.content_id.hex(), air, sender, proof, message.subject, message.date,
                     to, cc or (), parent[0][0] if parent else None, len(message.files or ()))

    def queue(self, message, air=None, *, to=None, cc=None, answers=None, for_call=False):
        from ..radiopost.session import MAX_AIR
        if to is not None:
            tagged = routed(message, (*to, *(cc or ())))
            if tagged != message:
                if air or 0 in message.fields:
                    raise ValueError('Choose e-mail recipients before signing or encoding the message.')
                message = tagged
        air = air or message.air()
        if len(air) > MAX_AIR:
            raise ValueError(f'RadioPost takes at most {MAX_AIR} bytes.')
        with self._change() as db:
            draft = self._rp(message, air, to=to, cc=cc)
            box = 'call' if for_call else 'out'
            filed = self._file(replace(draft, answers=answers) if answers else draft, 'operator', outgoing=box)
            db.execute("UPDATE copy SET route='gateway' WHERE message=? AND box=? AND net='email'",
                       (filed.id, box))
        return message, air

    def post_call(self, offers):
        if offers:
            with self._change() as db:
                db.execute('INSERT INTO post_call(offers) SELECT ?1 WHERE ?1 IS NOT '
                           '(SELECT offers FROM post_call ORDER BY id DESC LIMIT 1)',
                           (json.dumps(offers, sort_keys=True),))

    def post_batches(self):
        if self._rows("SELECT 1 FROM sqlite_master WHERE name='post_call'"):
            for offers, in self._db.execute('SELECT offers FROM post_call ORDER BY id DESC'):
                yield json.loads(offers)

    def _post(self, waiting=False, offer=()):
        groups = {}
        for row in self.outbox(open_only=waiting, offer=offer):
            if row['form'] == 'rp' and row['state'] != 'withdrawn':
                groups.setdefault(row['native'], []).append(row)
        return groups.values()

    def queued(self, address=None, *, offer=()):
        if self._token is None and not self._rows("SELECT 1 FROM sqlite_master WHERE name='copy'"):
            return super().queued(address)
        found = []
        for rows in self._post(True, offer):
            waiting = [lowercase(to_rp_wire(target(r))) for r in rows
                       if r['state'] != 'offered' and not (address and r['route'] == 'gateway')]
            if not waiting or address and not any(same_address(address, a) for a in waiting):
                continue
            row = rows[0]
            if address and row['operator'] and not (self._radio and cross.eligible(self, row, self._radio)):
                continue
            if message := _readable(row['raw']):
                found.append(Queued(row['id'], message.content_id, row['raw'], message.priority or 0,
                                    message, waiting))
        return sorted(found, key=lambda item: (-item.priority, item.message.date, item.serial))

    @property
    def unreadable(self):
        return [bytes.fromhex(row['native']) for row, *_ in self._post(True) if not _readable(row['raw'])]

    def outgoing(self):
        for rows in self._post():
            receipts = [(to_rp_wire(target(r)), r['changed'] if r['state'] in ('taken','collected','delivered') else None,
                         r['station'] or None) for r in rows]
            yield open_air(rows[0]['raw']), rows[0]['size'], receipts

    def delivered(self, content_id, session, address=None):
        with self._change() as db:
            peer = db.execute('SELECT peer FROM session WHERE id=?', (session,)).fetchone()
            account = self.sender_account(session) if address else None
            confirmed = account and same_address(account.address, address)
            changed = 0
            for row in self._rows(_ROWS + _RP_COPY + """AND c.box IN ('out','call')
                    AND c.state IN ('waiting','unconfirmed','offered')""", content_id.hex()):
                if address and (row['route'] == 'gateway' or not same_address(address, to_rp_wire(target(row)))):
                    continue
                if row['state'] != 'offered':
                    self._claim([row], radio=peer[0] if peer else '')
                changed += self.settle(row['copy_id'], 'delivered' if confirmed else 'taken',
                                       station=peer[0] if peer else '', kind='direct' if address else 'gateway',
                                       bytes=row['size'], record=f'session {session}' if confirmed else '',
                                       detail=f'Confirmed by {account.address}' if confirmed else '')
            if not db.execute(_ROWS + _RP_COPY + "AND state IN ('waiting','unconfirmed','offered')",
                              (content_id.hex(),)).fetchone():
                db.execute('DELETE FROM deferred WHERE id=?', (content_id,))
            return changed

    def has(self, content_id):
        return self.received_air(content_id) is not None

    def received_air(self, content_id):
        rows = self._rows("""SELECT raw FROM message m JOIN copy c ON m.id=c.message
            WHERE form='rp' AND native=? AND (box IN ('in','mirror') OR EXISTS
            (SELECT 1 FROM rendering WHERE copy=c.id))""", content_id.hex())
        return rows[0][0] if rows else None

    def receive(self, content_id, air, session, *, add_proof=False, third_party=None):
        with self._change() as db:
            new = not self.has(content_id)
            if new or add_proof and self.proof(session):
                message = open_air(air)
                if content_id != message.content_id:
                    raise ValueError('RadioPost content ID does not match.')
                draft = self._rp(message, air, incoming=True, session=session, third_party=third_party)
                if new:
                    for address in message.recipients:
                        if not same_address(address, to_rp_wire(draft.to[0])):
                            self._remember(wl_address(address), 'mail')
                filed = self.file(draft, door='rp', session=session)
                db.execute("""UPDATE message SET via_session=?,proof=? WHERE id=? AND proof!='rp-signed' AND NOT EXISTS
                    (SELECT 1 FROM session WHERE id=via_session AND credential IS NOT NULL)""",
                    (session, draft.proof, filed.id))
            return new

    def rp_inbox(self, *, strict=False):
        found = []
        for row in self._rows(_ROWS + "WHERE m.form='rp' AND c.box='in' ORDER BY m.arrived,m.id"):
            if message := (open_air if strict else _readable)(row['raw']):
                found.append(Received(message.content_id, message, row['arrived'],
                                      row['changed'] if row['state']=='read' else None, row['via_session']))
        return found

    def mark_read(self, content_id):
        form, native = ('rp', content_id.hex()) if isinstance(content_id, bytes) else ('wl', content_id)
        with self._change() as db:
            db.execute("""UPDATE copy SET state='read',changed=? WHERE box='in' AND state='unread'
                AND message IN (SELECT id FROM message WHERE form=? AND native=?)""",
                (self._now(), form, native))

    def held_rows(self):
        return self._rows(_ROWS + """WHERE c.route='hold' AND m.form='wl'
            ORDER BY m.arrived,m.native,c.name""")

    def held_status(self):
        return self._rows("""SELECT count(*),coalesce(sum(size),0) FROM message WHERE form='wl'
            AND id IN (SELECT message FROM copy WHERE route='hold'
            AND state IN ('waiting','unconfirmed','offered'))""")[0]

    def refusals(self):
        return [json.loads(row[0]) for row in self._rows(
            "SELECT metadata FROM seen WHERE form='wl' AND verdict='refused' ORDER BY until,native")]

    def keep_held(self, message, blob, peer, until, reason):
        from ..winlink.held import REMEMBER_DAYS, DAY
        now = self._now()
        db = self._db
        db.execute("DELETE FROM seen WHERE form='wl' AND native=?", (message.mid,))
        if reason:
            record = dict(mid=message.mid, sender=message.sender, recipients=json.dumps(message.recipients),
                          csize=len(blob), date=message.get('Date'), brought_by=peer, at=now, reason=reason)
            db.execute("INSERT INTO seen VALUES('wl',?,'refused',?,?,?)",
                       (message.mid, reason, json.dumps(record), now+REMEMBER_DAYS*DAY))
        else:
            self._file(winlink(message, blob), 'wl', peer, route='hold', expires=until)
            self.drop_partial(message.mid)

    def change_held(self, copy_id, state, until=None):
        why = 'paused' if state=='paused' else ''
        if why:
            state = 'waiting'
        with self._change() as db:
            return db.execute("""UPDATE copy SET state=?,why=?,changed=?,expires=coalesce(?,expires)
                WHERE id=? AND route='hold' AND state!='offered'""",
                (state, why, self._now(), until, copy_id)).rowcount

    def tidy_held(self, old, space):
        with self._change() as db:
            now = self._now()
            expired = self._rows(_ROWS + """WHERE c.route='hold' AND m.form='wl'
                AND c.state IN ('waiting','unconfirmed') AND expires<=?""", now)
            for row in expired:
                self.change_held(row['copy_id'], 'expired')
            db.execute("DELETE FROM seen WHERE form='wl' AND until<=?", (now,))
            spare = space - self.held_status()[1]
            for mid, size, changed, kept in db.execute("""SELECT m.id,m.size,max(c.changed),
                    max(c.state IN ('refused','expired')) FROM message m JOIN copy c ON m.id=c.message
                    WHERE m.form='wl' GROUP BY m.id HAVING min(c.route='hold') AND
                    max(c.state IN ('waiting','offered','unconfirmed'))=0 ORDER BY m.arrived DESC""").fetchall():
                if changed <= old:
                    db.execute('DELETE FROM attempt WHERE copy IN (SELECT id FROM copy WHERE message=?)', (mid,))
                    db.execute('DELETE FROM copy WHERE message=?', (mid,))
                    db.execute('DELETE FROM message WHERE id=?', (mid,))
                elif not kept or size>spare:
                    db.execute("UPDATE message SET raw=x'' WHERE id=?", (mid,))
                else:
                    spare -= size
            return expired
