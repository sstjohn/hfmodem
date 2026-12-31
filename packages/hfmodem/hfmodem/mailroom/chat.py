# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""CHAT views of station copies. The copy number also identifies a parked message."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from types import MappingProxyType
import uuid

from ..contact import mail_parking as parking
from . import cross
from .address import Box, chat_box
from .room import Draft, Room, _ROWS, target

_STATES = dict(waiting='queued', offered='in_flight', unconfirmed='uncertain', taken='delivered',
               collected='delivered', withdrawn='cancelled', expired='expired', refused='refused')
_DAY = 86400


def _stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')


def _letter(row):
    from ..contact.vchat import VMail
    if row['form'] == 'text':
        body = row['raw'].decode().replace('\r\n', '\n').replace('\r', '\n').replace('\n', '\r\n')
        return VMail(row['subject'], body, composed=_stamp(row['date']))
    raw = json.loads(row['raw'])
    if row['operator']:
        return VMail(raw['subject'], raw['body'], raw['from'], raw['to'], raw['utc'])
    return VMail(raw['subject'], raw['body'], raw['from'] if raw.get('origin') == 'remote' else None,
                 composed=raw.get('composed_utc'))


class ChatRows:
    def __init__(self, root, *, data=None, station=None, held=None, clock=time.time, monotonic=time.monotonic):
        self.root = Path(root)
        self.path = (Path(data) if data else self.root) / 'mailroom' / 'room.db'
        self.station, self.held = station, held
        self.clock, self.monotonic = clock, monotonic
        self._room = None
        self._contacts = {}
        self._late = {}
        self._deadlines = {}
        self._expires = 0
        self._closed = False
        self.owner = ''
        self.error = None

    def bind(self, owner, clock, monotonic):
        from ..contact.vchat import canonical_call
        self._closed = False
        self.owner = canonical_call(owner)
        self.clock, self.monotonic = clock, monotonic
        if self._room:
            self._room.mycall = self.owner

    @property
    def room(self):
        if self._closed:
            raise OSError('VMail closed')
        if self._room is None:
            if not self.path.parent.exists():
                from ..contact.mail_storage import durable_mkdir
                durable_mkdir(self.path.parent)
            self._room = Room.open(self.path, clock=lambda: self.clock(), mycall=self.owner,
                                   station=self.station, vmail=self.root)
            if self.held is None:
                self.held = self._room.held_mail
            self.error = self.error or next((note for note in self._room.notes if 'parked-mail.json' in note), None)
        return self._room

    @contextmanager
    def change(self):
        try:
            with self.room._change() as db:
                yield db
        except (OSError, sqlite3.Error) as error:
            self.error = str(error)
            raise OSError(str(error)) from error

    def close(self):
        self._closed = True
        if self._room:
            self._room.close()
            self._room = None
            self._late.clear()
            self._contacts.clear()

    @property
    def available(self):
        try:
            return self.room is not None and not self.error
        except (OSError, sqlite3.Error) as error:
            self.error = str(error)
            return False

    @property
    def settings(self):
        if self._closed:  # the last status is taken after the store is closed
            return dict(parking.DEFAULT_SETTINGS)
        return parking.DEFAULT_SETTINGS | json.loads(self.room._get('chat settings') or '{}')

    def configure(self, **settings):
        with self.change():
            self._require()
            values = self.settings | settings
            parking._settings(values)
            self.room._set('chat settings', json.dumps(values))

    def _require(self):
        if not self.available:
            raise OSError('Parking store unavailable: ' + self.error)

    def notices(self):
        if any('relay-notices.json' in note for note in self.room.notes):
            raise ValueError('invalid relay-notices.json; existing file preserved')
        return [json.loads(data) for data, in self.room._rows('SELECT data FROM chat_notice ORDER BY rowid')]

    def notice_arrived(self, row):
        with self.change() as db:
            self.notices()
            db.execute('INSERT OR REPLACE INTO chat_notice VALUES(?,?,?)',
                       (row['source'], row['destination'], json.dumps(row)))

    def received(self, owner, peer):
        with self.change() as db:
            return db.execute("""UPDATE chat_notice SET data=json_set(data,'$.received',
                coalesce(json_extract(data,'$.received'),0)+1) WHERE source=? AND destination=?""",
                (peer, owner)).rowcount

    def dismiss(self, owner, peer):
        with self.change() as db:
            db.execute('DELETE FROM chat_notice WHERE source=? AND destination=?', (peer, owner))

    def _entries(self):
        return self.room._rows(_ROWS + """WHERE m.form='chat' AND r.copy IS NULL AND
            (c.box='in' OR json_extract(CAST(m.raw AS TEXT),'$.direction')='out' OR
             (m.via_door='operator' AND json_extract(CAST(m.raw AS TEXT),'$.origin')='direct')) ORDER BY c.id""")

    def entries(self):
        return [json.loads(r['raw']) for r in self._entries()]

    def read(self, n):
        rows = self._entries()
        if not 1 <= n <= len(rows):
            raise ValueError('no VMails yet' if not rows else f'/vmail N: N is 1 to {len(rows)}')
        row = rows[n-1]
        if row['state'] == 'unread':
            self.room.read(row['id'], target(row))
        return json.loads(row['raw'])

    def duplicate(self, owner, peer, mail, *, across_relays=False):
        for n, row in enumerate(self.entries(), 1):
            if (row['direction'] == 'in' and row['to'] == owner and row['from'] == (mail.sender or peer)
                    and (row['via'] == peer or across_relays and mail.composed)
                    and row.get('composed_utc') == mail.composed and row['subject'] == mail.subject
                    and row['body'] == mail.body):
                return n

    def carry(self, peer, mail, box):
        native = hashlib.sha256((peer + mail.wire()).encode()).hexdigest()
        raw = json.dumps(dict(body=mail.body, wire=mail.wire())).encode()
        draft = Draft('chat', native, raw, Box('chat', peer), 'callsign', mail.subject,
                      self.room._now(), (box,))
        result = self.room.file(draft, door='chat', peer=peer)
        if not result.ok:
            raise ValueError(result.why)

    def store(self, direction, mycall, peer, vmail, **detail):
        now = self.room._now()
        utc = datetime.fromtimestamp(now, timezone.utc)
        identity = [mycall, None if vmail.composed else peer, vmail.sender or peer,
                    vmail.composed, vmail.subject, vmail.body]
        native = hashlib.sha256(json.dumps(identity).encode()).hexdigest() + '-' + (vmail.sender or peer)
        record = dict(id=native, utc=utc.isoformat(timespec='milliseconds'), direction=direction,
                      via=peer, to=mycall, subject=vmail.subject, body=vmail.body, **detail)
        sender = record.setdefault('from', vmail.sender or peer)
        if vmail.composed:
            record['composed_utc'] = vmail.composed
        box = chat_box(sender)
        draft = Draft('chat', record['id'], json.dumps(record).encode(), box, 'callsign',
                      vmail.subject, now, (Box('chat', mycall),))
        result = self.room.file(draft, door='chat', peer=peer)
        if not result.ok:
            raise ValueError(result.why)
        if self.room._rows("SELECT 1 FROM copy WHERE message=? AND box='in'", result.id):
            return record

    def _rows(self, where='', *args):
        return self.room._rows(_ROWS + """WHERE c.box='out' AND c.net='chat'
            AND coalesce(r.form,m.form) IN ('chat','text')
            AND NOT (m.via_door='migrated' AND c.route!='hold') """ + where + ' ORDER BY c.id', *args)

    def _record(self, row):
        n = row['copy_id']
        raw = json.loads(row['raw']) if row['form'] == 'chat' else {}
        letter = _letter(row)
        owner = raw.get('owner') or row['operator'] or row['name']
        attempts, = self.room._rows('SELECT count(*) FROM attempt WHERE copy=?', n)[0]
        cancelled = bool(self.room._rows('SELECT 1 FROM chat_cancel WHERE copy=?', n))
        notification = json.loads(self.room._get(f"chat cooldown {owner}/{row['target_name']}") or '{}')
        result = dict(raw, id=n, owner=owner, to=row['target_name'], via=row['via_peer'] or owner,
                      subject=letter.subject, body=letter.body, composed_utc=letter.composed,
                      origin=raw.get('origin', 'local'), state=_STATES[row['state']],
                      attempts=raw.get('attempts', 0) + attempts, last_error=row['why'] or raw.get('last_error'),
                      received_utc=parking._utc(row['arrived']), received_unix=row['arrived'],
                      estimated_composed_utc=parking._utc(row['arrived']), expires_unix=row['expires'],
                      cancel_requested=cancelled, notification=notification)
        result.setdefault('bytes', len(letter.wire().encode()))
        result['from'] = raw.get('from', owner)
        for state in ('delivered', 'expired', 'cancelled'):
            result[state+'_utc'] = parking._utc(row['changed']) if result['state'] == state else None
        return result

    @property
    def records(self):
        self._require()
        return [self._record(r) for r in self._rows()]

    def get(self, n):
        self._require()
        rows = self._rows('AND c.id=?', int(n))
        if not rows:
            raise ValueError(f'No parked VMail {n}')
        return self._record(rows[0])

    def peek_pending(self, owner, recipient=None, *, snapshot=True):
        from ..contact.vchat import canonical_call, base_call
        self._require()
        owner = canonical_call(owner)
        recipient = canonical_call(recipient) if recipient else None
        self.room._recover_claims()
        where = "AND c.state IN ('waiting','unconfirmed') AND c.why!='paused' AND c.route!='gateway'"
        if recipient:
            rows = self._rows(where + ' AND c.name IN (?,?)', recipient, base_call(recipient))
        else:
            rows = self._rows(where)
        result = []
        for row in rows:
            if recipient and row['target_name'] != recipient and not (
                    self.held.any_ssid and row['route'] == 'hold' and row['target_name'] == base_call(recipient)):
                continue
            if cross.blocked(self.room, row, recipient or row['target_name']):
                continue
            record = self._record(row)
            if owner != record['owner']:
                continue
            if not snapshot:
                record['notification'] = MappingProxyType(record['notification'])
                record = MappingProxyType(record)
            result.append(record)
        return result

    def expire(self):
        now = self.clock()
        if now < self._expires:
            return
        due, = self.room._rows("""SELECT min(expires) FROM copy WHERE net='chat'
                                AND state IN ('waiting','unconfirmed')""")[0]
        if due is not None and due <= now:
            with self.change() as db:
                db.execute("""UPDATE copy SET state='expired',changed=? WHERE net='chat'
                              AND expires<=? AND state IN ('waiting','unconfirmed')""", (now, now))
            self._expires = 0
        else:
            self._expires = min(due, now + 1) if due else now + 1

    def pending(self, owner, recipient=None, *, snapshot=True):
        self.expire()
        return self.peek_pending(owner, recipient, snapshot=snapshot)

    def accept(self, *, owner, sender, recipient, via, subject, body, composed=None,
               origin='remote', contact=None):
        from ..contact.vchat import VMail, canonical_call
        from .migrate import timestamp
        self._require()
        address = canonical_call if origin == 'direct' else parking.parking_address
        owner, sender, recipient, via = map(address, (owner, sender, recipient, via))
        if owner == recipient:
            raise ValueError('Mail for this station belongs in its inbox, not the parking queue')
        if origin not in ('local', 'remote', 'direct'):
            raise ValueError('invalid mail origin')
        parking.validate_content(subject, body, local=origin != 'remote')
        onward = VMail(subject, body, sender=sender if origin == 'remote' else None, composed=composed)
        size = len(onward.wire().encode())
        if size > parking.ENVELOPE_MAX_BYTES:
            raise ValueError('VMail envelope exceeds the 8 KiB safety limit')
        fields = owner, sender, recipient, composed, subject, body
        key = parking._key(*fields)
        with self.change():
            prior = self._rows("AND m.form='chat' AND json_extract(CAST(m.raw AS TEXT),'$.dedup_key')=?", key) if key else []
            duplicate = prior[0]['copy_id'] if prior else self._contacts.get((contact, fields))
            if duplicate:
                previous = self.get(duplicate)
                if fields != tuple(previous[k] for k in ('owner','from','to','composed_utc','subject','body')):
                    raise ValueError('Parking deduplication hash collision; custody refused')
                return previous, True
            self.expire()
            settings = self.settings
            now = self.clock()
            days = settings['expiry_days']
            pending = [r for r in self.records if r['state'] in parking.PENDING]
            if origin == 'remote':
                rules = self.held
                if not settings['parking'] or not rules.serves(Box('chat', recipient)):
                    raise parking.ParkingDisabled('New third-party parking is disabled for this callsign')
                kept = [r for r in pending if r['origin'] == 'remote']
                if composed and now - timestamp(composed) > rules.max_age_days * _DAY:
                    raise ValueError('VMail is too old for [held_mail]')
                policy = rules.holding(Box('chat', recipient))
                if size > min(rules.max_message_kb * 1024, policy.remaining(len(kept), sum(r['bytes'] for r in kept))):
                    raise ValueError('VMail exceeds [held_mail] limits')
                days = min(days, policy.days)
            if len(pending) >= settings['total']:
                raise ValueError('Parking queue total quota reached')
            if sum(r['owner'] == owner and r['to'] == recipient for r in pending) >= settings['per_destination']:
                raise ValueError('Parking queue destination quota reached')
            native = uuid.uuid4().hex
            raw = dict(owner=owner, to=recipient, via=via, subject=subject, body=body, composed_utc=composed,
                       origin=origin, dedup_key=key, bytes=size)
            raw['from'] = sender
            if origin == 'direct':
                raw.update(direction='out', id=native, utc=parking._utc(now))
            used, = self.room._rows("SELECT coalesce(sum(size),0) FROM message WHERE form='chat' AND "
                                    "json_extract(CAST(raw AS TEXT),'$.origin') IS NOT NULL")[0]
            reserve = (len(pending) + 1) * (parking.LIFECYCLE_RESERVE_BYTES + parking.COOLDOWN_RESERVE_BYTES)
            encoded = json.dumps(raw).encode()
            if used + len(encoded) + reserve > parking.STORE_MAX_BYTES:
                raise ValueError('Parking is full including custody metadata reserve')
            draft = Draft('chat', native, encoded, chat_box(sender),
                          'callsign' if origin == 'remote' else 'operator', subject,
                          timestamp(composed) or int(now), (Box('chat', recipient),))
            filed = self.room._file(draft, 'chat' if origin == 'remote' else 'operator', via,
                                    route='hold', expires=now + days * _DAY, arrived=now)
            copy, = self._rows('AND m.id=?', filed.id)
            record = self._record(copy)
        self._expires = 0
        if contact is not None and not key:
            self._contacts[contact, fields] = record['id']
        return record, False

    def cancel(self, n):
        with self.change() as db:
            row = self.get(n)
            if row['state'] not in parking.PENDING:
                raise ValueError(f"VMail {n} is already {row['state']}")
            db.execute('INSERT OR IGNORE INTO chat_cancel VALUES(?)', (n,))
            self.room.withdraw(n)
            return self.get(n)

    def take(self, n, *, compact=False, peer=None):
        with self.change():
            row, = self._rows('AND c.id=?', n)
            peer = peer or row['target_name']
            self._late.pop(n, None)
            if (row['expires'] is not None and row['expires'] <= self.clock()
                    or row['why'] == 'paused' or row['route'] == 'gateway'
                    or not self.room._claim([row], radio=peer)):
                raise ValueError(f'VMail {n} is not eligible to forward')
            letter = _letter(row)
            if compact and letter.composed:
                when = datetime.strptime(letter.composed, '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc)
                if 0 <= self.clock() - when.timestamp() < 600:
                    from dataclasses import replace
                    letter = replace(letter, composed=None)
            self.room._progress(n, 'chat', len(letter.wire().encode()), peer)
            return n, letter

    def outcome(self, n, ack, reason='', peer=''):
        with self.change():
            row = self.get(n)
            outcome = 'unconfirmed' if ack is None else 'taken' if ack == 'SMR' else 'refused'
            db = self.room._db
            if ack == 'SMR' and n in self._late:
                # An interrupted writer can still get its answer on this link.
                db.execute("""UPDATE copy SET state='offered',claim=?,claimed=? WHERE id=?
                              AND state IN ('unconfirmed','withdrawn')
                              AND (SELECT max(id) FROM attempt WHERE copy=?)=?""",
                           (self.room._token, self.clock(), n, n, self._late.pop(n)))
            detail = parking._error_text(reason) if reason else (ack if outcome == 'refused' else '')
            if not self.room.settle(n, outcome, station=peer or row['to'], bytes=row['bytes'], detail=detail):
                raise ValueError(f'VMail {n} has no unresolved attempt')
            if ack is None:
                self._late[n] = db.execute('SELECT max(id) FROM attempt WHERE copy=?', (n,)).fetchone()[0]
            if row['cancel_requested'] and ack != 'SMR':
                self.room.withdraw(n)
            elif outcome == 'refused' and 'dedup_key' in row:
                db.execute("UPDATE copy SET state='waiting' WHERE id=?", (n,))
            return self.get(n)

    def notice(self, owner, recipient):
        return json.loads(self.room._get('chat cooldown ' + parking._notice_key(owner, recipient)) or '{}')

    def eligible(self, owner, recipient):
        key = parking._notice_key(owner, recipient)
        notice = self.notice(owner, recipient)
        if not notice:
            return True
        deadline = self._deadlines.setdefault((key, notice['last_attempt']),
                                             self.monotonic() + max(0, notice['next_eligible'] - self.clock()))
        return self.monotonic() >= deadline

    def reserve_notice(self, owner, recipient, *, operator=False):
        with self.change():
            key = parking._notice_key(owner, recipient)
            if not operator and not self.eligible(owner, recipient):
                raise ValueError('Notification cooldown has not elapsed')
            now = self.clock()
            notice = dict(last_attempt=now, next_eligible=now + parking.NOTICE_COOLDOWN_S,
                          last_sent=self.notice(owner, recipient).get('last_sent'))
            self.room._set('chat cooldown ' + key, json.dumps(notice))
        self._deadlines[key, now] = self.monotonic() + parking.NOTICE_COOLDOWN_S

    def notice_sent(self, owner, recipient):
        with self.change():
            value = self.notice(owner, recipient)
            if not value:
                raise ValueError('Notification has no durable admission reservation')
            value['last_sent'] = self.clock()
            self.room._set('chat cooldown ' + parking._notice_key(owner, recipient), json.dumps(value))
