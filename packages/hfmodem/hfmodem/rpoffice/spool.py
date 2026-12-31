# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Gateway storage. The proof travels with the work until the office takes it."""
from collections import Counter
from contextlib import closing, contextmanager
import json
import os
import sqlite3
import stat
from pathlib import Path

from hfmodem.radiopost.errors import Code, code_name
from hfmodem.radiopost.identity import Credential, base_call, lowercase
from hfmodem.radiopost.message import id_bytes
from hfmodem.radiopost.store import Store, _BASE
from hfmodem.mailroom.address import Box, Holding, rp_account
from hfmodem.mailroom.room import Room, office_delivery
from .common import (BAD, DAY, MAX_AIR, QUEUE_BYTES, QUEUE_ITEMS, address, call, decode, digest,
                     domain, dump, encode, number, require)
from .mail import mailbox, radio_message, store_message

_NONEMPTY = """(json_array_length(record,'$.messages') or json_array_length(record,'$.pickups')
                or json_array_length(record,'$.local_pickups'))"""
_SCHEMA = """
create table if not exists gateway_cursor(name text primary key, value);
create table if not exists sending(sid text primary key, until integer);
create table if not exists postponed(sid text primary key, until integer);
create table if not exists delivered(host text,id text,receipt text,at integer,primary key(host,id));
create table if not exists links(host text primary key, data text);
create table if not exists dispatch(
    serial integer primary key autoincrement, kind text, target text, id text, data text, expires integer,
    state text default 'ready', last text, retry integer default 0, overhead integer default 0, unique(kind,target,id));
create table if not exists evidence(peer text, rid blob, at integer, data text, primary key(peer,rid));
create table if not exists known(peer text, hash blob, expires integer, primary key(peer,hash));
create table if not exists route(peer text primary key, data text);
create table if not exists usual(owner text primary key, seen integer);
create table if not exists groups(owner text primary key, data text);
create table if not exists credential(hash blob primary key, raw blob, expires integer);
create table if not exists application(caller text, at integer);
-- Offline placements have a text content ID until the office assigns an integer serial.
create table if not exists gateway_copy(owner text, serial, expires integer, data text,
    primary key(owner,serial));
create view if not exists gateway_waiting as
    select g.*,g.rowid as placed from gateway_copy g where not exists (
        select 1 from copy c where c.message=json_extract(g.data,'$.air') and c.box='mailbox'
            and c.name||'@'||c.office=g.owner and c.state='read');
create trigger if not exists gateway_drop after delete on gateway_copy begin
    update copy set expires=0 where box='mailbox' and expires is not null
        and message=json_extract(old.data,'$.air') and name||'@'||office=old.owner
        and not exists(select 1 from gateway_copy where owner=old.owner
                       and json_extract(data,'$.air')=json_extract(old.data,'$.air'));
end;
create table if not exists work(owner text, sid text, record text, error integer, size integer,
    primary key(owner,sid));
create index if not exists work_started on work(json_extract(record,'$.started'));
create table if not exists passed(owner text, id blob, at integer, primary key(owner,id));
create table if not exists collected(owner text, serial integer, expires integer,
    primary key(owner,serial));
"""


class Spool(Store):
    network = None
    schema = _BASE

    def __init__(self, path, *, room_path=None, **kwargs):
        path = Path(path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        root = path.parent.parent if path.parent.name == 'radiopost' else path.parent
        default = root / 'mailroom' / ('room.db' if path.name == 'gateway.db' else path.name + '.db')
        self.room_path = Path(room_path or default)
        for file in (path, self.room_path):
            if file.is_symlink() or (os.name != 'nt' and file.exists() and
                    (file.stat().st_mode & 0o077 or not stat.S_ISREG(file.stat().st_mode)
                     or file.stat().st_uid != os.getuid())):
                raise ValueError(f'Keep {file.name} private to its owner (mode 600).')
        with closing(Room(self.room_path)) as room:
            room._db.executescript('begin immediate;\n' + _SCHEMA + 'commit;')
        super().__init__(path, **kwargs)
        self._db.execute('attach database ? as room', (str(self.room_path),))
        self._db.execute('pragma room.synchronous=FULL')
        self._db.execute('pragma foreign_keys=on')
        self._after_handoff = 0
        self.active = set()
        self._after_work = {}
        self._expire()

    @contextmanager
    def _change(self):
        with self._lock, self._db as db:
            db.execute('begin immediate')
            yield db

    def _get(self, name):
        if name in ('claims', 'cursor_copies') or name.startswith('copies '):
            rows = self._rows('select value from gateway_cursor where name=?', name)
            return rows[0][0] if rows else None
        return super()._get(name)

    def _store(self, item, *, owner=None, expires=None):
        if 'air' not in item:
            return item
        air = decode(item['air'])
        require(len(air) <= MAX_AIR, Code.TOO_LARGE)
        msg = radio_message(air)
        require(msg.id == item['id'])
        third = item.get('third_party', True) if owner else False
        if owner:
            require(owner not in msg.email_targets, Code.NOT_AUTHORIZED)
            require(len(air) == item['size'])
            item = dict(item, held=bool(msg.held))
        ident = store_message(self._db, msg, air, self._now(), third=third, door='gateway')
        if owner:
            mailbox(self._db, ident, owner, self._now(), expires=expires, third=third)
        return dict(item, air=ident)

    def _load(self, item):
        if 'air' in item:
            raw, = self._rows('select raw from message where id=?', item['air'])[0]
            return dict(item, air=encode(raw))
        return item

    def _record(self, raw):
        record = json.loads(raw)
        return dict(record, messages=[self._load(item) for item in record['messages']])

    def _work(self, db, owner, sid, record):
        items = [self._store(item) for item in record['messages']]
        db.execute('''insert into work values(?,?,?,null,?) on conflict(owner,sid)
                      do update set record=excluded.record,size=excluded.size''',
                   (owner, sid, dump(dict(record, messages=items)), len(dump(record))))

    @property
    def settings(self):
        return json.loads(self._get('gateway') or '{}')

    def remember(self, cred):
        with self._change() as db:
            db.execute('delete from credential where expires<=?', (self._now(),))
            db.execute('insert or replace into credential values(?,?,?)', (cred.hash, cred.raw, cred.expires))
            db.execute('delete from credential where rowid in '
                       '(select rowid from credential order by rowid desc limit -1 offset 4096)')

    def cached(self, digest):
        rows = self._rows('select raw from credential where hash=?', digest)
        return rows[0][0] if rows else None

    def applying(self, caller):
        now = self._now()
        with self._change() as db:
            db.execute('delete from application where at<=?', (now - 3600,))
            require(db.execute('select count(*) from application where caller=?', (caller,)).fetchone()[0] < 4,
                    Code.BUSY)
            db.execute('insert into application values(?,?)', (caller, now))

    def _expire(self):
        cutoff = self._now() - 30 * DAY
        with self._change() as db:
            db.execute("delete from work where json_extract(record,'$.started')<=?", (cutoff,))
            db.execute('delete from passed where at<=?', (cutoff,))
            db.execute('delete from postponed where until<=?', (self._now(),))

    @staticmethod
    def _usage(db, owner):
        return db.execute(f'''select count(*),coalesce(sum(size),0) from work
                              where owner=? and (error is null or error=-1) and {_NONEMPTY}''', (owner,)).fetchone()

    def capacity(self, owner):
        self._expire()
        with self._change() as db:
            db.execute('delete from piece where (source,id) in '
                       '(select source,id from piece group by source,id having max(at)<?)', (self._now() - 7 * DAY,))
            n, size = self._usage(db, owner)
            pieces, used = db.execute('select count(*),coalesce(sum(length(data)),0) from piece where source=?',
                                      (owner,)).fetchone()
            require(n < 256 and pieces < 8192 and self.room(MAX_AIR), Code.QUOTA_EXCEEDED)
            return max(0, (QUEUE_BYTES - size - used) // 2)

    def local_users(self, message):
        local = {a for a, in self._rows('select owner from usual where seen>?', self._now() - 30 * DAY)}
        sender = lowercase(message.sender)
        email = message.email_targets
        targets = [a for a in map(lowercase, message.recipients) if a not in email]
        extra = []
        for target in targets:
            for raw, in self._rows('select data from groups where owner=?', target):
                group = json.loads(raw)
                require(sender in group['senders'], Code.NOT_AUTHORIZED)
                extra.extend(a for a in group['members'] if a != sender)
        return [a for a in dict.fromkeys(targets + extra) if a in local and a not in email]

    def save(self, owner, record, local=()):
        sid = record['gateway_session']
        with self._change() as db:
            self._work(db, owner, sid, record)
            if self.network and self.network.gateway.use_carriers and not owner.startswith('via/'):
                self.network.stage_local(db, record)
            for target, item in local:
                item = self._store(item, owner=target, expires=self._now() + 30 * DAY)
                db.execute('''insert or ignore into gateway_copy select ?,?,?,? where not exists
                              (select 1 from gateway_copy where owner=? and json_extract(data,'$.id')=? and expires>?)''',
                           (target, item['id'], self._now() + 30 * DAY, dump(item), target, item['id'], self._now()))
                require(db.execute("select count(*) from gateway_copy where owner=? and typeof(serial)='text'",
                                   (target,)).fetchone()[0] <= 512,
                        Code.QUOTA_EXCEEDED)
            for key in [*record.get('local_pickups', []), *record['pickups']]:
                db.execute('delete from gateway_copy where owner=? and serial=?', (owner, key))
            for serial in record['pickups']:
                db.execute('insert or replace into collected values(?,?,?)',
                           (owner, serial, self._now() + 7 * DAY))

    @staticmethod
    def work_id(owner, record):
        if owner.startswith('via/'):
            return digest(decode(record['statement']))[:12].hex()
        return record['gateway_session']

    def pending(self, host=None, *, partner=None):
        self._expire()
        result = []
        with self._lock:
            key = host, partner
            eligible = _NONEMPTY if partner else '1'
            rows = self._rows('select rowid,owner,sid,record from work where error is null and rowid>? '
                              f'and {eligible} and (? or sid not in (select sid from postponed)) '
                              'order by rowid limit 33', self._after_work.get(key, 0), bool(host))
            self._after_work[key] = rows[31][0] if len(rows) > 32 else 0
            for _, owner, sid, raw in rows[:32]:
                if sid in self.active:
                    continue
                record = self._record(raw)
                if host:
                    domain = (Credential.parse(decode(record['credential'])).domain
                              if 'credential' in record else self.credential.domain)
                    if domain != host:
                        continue
                result.append((owner, record))
        return result

    def reserve(self, owner, record, seconds):
        sid = self.work_id(owner, record)
        with self._change() as db:
            db.execute('delete from sending where until<=?', (self._now(),))
            held = db.execute('select record from work where owner=? and sid=? and error is null',
                              (owner, sid)).fetchone()
            if not held or self._record(held[0]) != record:
                return False
            return db.execute('insert or ignore into sending values(?,?)', (sid, self._now()+seconds)).rowcount

    def release(self, sid):
        with self._change() as db:
            db.execute('delete from sending where sid=?', (sid,))

    def postpone(self, sid):
        with self._change() as db:
            db.execute('insert or replace into postponed values(?,?)', (sid, self._now() + 900))

    def queued_here(self, owner):
        recent = self._rows('select id from passed where owner=? and at>?', owner, self._now() - 30 * DAY)
        return {mid for mid, in recent} | {id_bytes(m['id']) for raw, in self._rows(
            'select record from work where owner=? and (error is null or error=-1)', owner)
            for m in json.loads(raw)['messages']}

    def finish(self, owner, sid, error=None, passed=()):
        with self._change() as db:
            db.execute('delete from sending where sid=?', (sid,))
            if passed:
                now = self._now()
                db.executemany('insert or replace into passed values(?,?,?)',
                               [(owner, id_bytes(m['id']), now) for m in passed])
            if error is None:
                db.execute('delete from work where owner=? and sid=?', (owner, sid))
            else:
                db.execute('update work set error=? where owner=? and sid=?', (int(error), owner, sid))

    def counts(self):
        return dict(pending=self._rows('select count(*) from work where error is null')[0][0],
                    refused=self._rows('select count(*) from work where error>=0')[0][0],
                    copies=self._rows("select count(*) from gateway_waiting where typeof(serial)='integer' and expires>?", self._now())[0][0],
                    partials=self._rows('select count(*) from (select distinct source,id from piece)')[0][0])

    def _place(self, db, item, now):
        owner, serial = address(item['address']), number(item['serial'])
        if item['kind'] == 'drop':
            db.execute('''delete from dispatch where kind='forward' and json_extract(data,'$.address')=?
                          and json_extract(data,'$.serial')=?''', (owner, serial))
            # A page before this drop may still be unacknowledged.
            db.execute('insert or replace into collected values(?,?,?)', (owner, serial, now + 7 * DAY))
        if item['kind'] == 'drop' or number(item['expires']) <= now or db.execute(
                'select 1 from collected where owner=? and serial=?', (owner, serial)).fetchone():
            db.execute('delete from gateway_copy where owner=? and serial=?', (owner, serial))
            return
        id_bytes(item['id'])
        number(item['priority'])
        require(number(item['size']) and isinstance(item['from'], str) and isinstance(item['subject'], str)
                and type(item.get('third_party', True)) is bool)
        if db.execute("select count(*) from gateway_copy where owner=? and serial!=? and typeof(serial)='integer'",
                      (owner, serial)).fetchone()[0] >= 512:
            return 'over the copy limit'
        raw = dump(item)
        if not self.room(len(raw) * 2):
            return 'low on disk space'
        stored = self._store(item, owner=owner, expires=item['expires'])
        db.execute('insert or replace into gateway_copy values(?,?,?,?)', (owner, serial, item['expires'], dump(stored)))
        db.execute('insert or replace into usual values(?,?)', (owner, now))
        db.execute('delete from gateway_copy where owner=? and serial=?', (owner, item['id']))

    def _placement(self, db, item, now, remote):
        kind = item['kind']
        if remote:
            require(kind not in ('link', 'relay') and address(item['address']).rpartition('@')[2] == remote)
        if kind in ('copy', 'drop'):
            return self._place(db, item, now)
        if kind in ('link', 'list') and not self.room(len(dump(item)) * 2):
            return 'low on disk space'
        if kind == 'link':
            host = domain(item['domain'])
            if item['window'] is None:
                db.execute('delete from links where host=?', (host,))
                db.execute("delete from dispatch where target=? and kind='relay'", (host,))
            else:
                call(item['partner'])
                db.execute('insert or replace into links values(?,?)', (host, dump(item)))
        elif kind in ('forward', 'relay'):
            if kind == 'forward':
                target = call(item['gateway'])
                if db.execute('select 1 from collected where owner=? and serial=?',
                              (address(item['address']), number(item['serial']))).fetchone():
                    return
                require(decode(item['placement']) and number(item['size']) and isinstance(item['subject'], str)
                        and isinstance(item['from'], str))
                number(item['priority'])
            else:
                target = domain(item['domain'])
                call(item['partner'])
                require(item['proof'] and item['to'] and item['air'])
            self._stage(db, kind, target, item, item.get('expires', now + 7 * DAY))
        elif kind == 'list':
            name = address(item['address'])
            db.execute('delete from groups where owner=?', (name,))
            if item['members']:
                db.execute('insert into groups values(?,?)', (name, dump(dict(
                    senders=list(map(address, item['senders'])), members=list(map(address, item['members']))))))

    def place(self, page, cursor='cursor_copies', *, advance=True, remote=None):
        now = self._now()
        skipped, deferred = Counter(), Counter()
        with self._change() as db:
            db.execute('delete from gateway_copy where expires<=?', (now,))
            db.execute('delete from collected where expires<=?', (now,))
            db.execute('delete from usual where seen<=?', (now - 30 * DAY,))
            for item in page['items']:
                db.execute('savepoint copy_item')
                kind = None
                try:
                    kind = item['kind']
                    if kind not in ('copy', 'drop', 'link', 'forward', 'relay', 'list'):
                        skipped['unsupported'] += 1
                    elif reason := self._placement(db, item, now, remote):
                        deferred[reason] += 1
                except BAD:
                    db.execute('rollback to copy_item')
                    if kind in ('forward', 'link', 'relay'):
                        deferred[kind] += 1
                    else:
                        skipped['invalid'] += 1
                except (sqlite3.Error, OSError):
                    if not db.in_transaction:
                        raise
                    db.execute('rollback to copy_item')
                    deferred['storage failure'] += 1
                db.execute('release copy_item')
            if not remote and self.network and 'outbound' in page:
                for item in page['outbound']:
                    self._stage(db, 'origin', domain(item['domain']), item, item['expires'])
            if not remote and 'active' in page:
                active = {(r['id'], r['domain']) for r in page['active']}
                for serial, mid, host, kind in db.execute(
                        "select serial,id,target,kind from dispatch where kind in ('relay','origin')"):
                    if (mid, host) in active:
                        continue
                    if kind == 'relay' or not db.execute(
                            "select 1 from work,json_each(record,'$.messages') where json_extract(value,'$.id')=?",
                            (mid,)).fetchone():
                        db.execute('delete from dispatch where serial=?', (serial,))
                db.execute("insert or replace into gateway_cursor values('claims',1)")
            if cursor and advance and not deferred:
                db.execute('insert or replace into gateway_cursor values(?,?)', (cursor, page['cursor']))
        return skipped, deferred

    def waiting_calls(self):
        now = self._now()
        owners = {a for a, in self._rows('select owner from gateway_waiting where expires>?', now)}
        for raw, in self._rows('SELECT raw FROM credential WHERE expires>?', now):
            cred = Credential.parse(raw)
            if lowercase(cred.address) in owners:
                yield base_call(cred.operator)

    def copies(self, owner):
        rows = self._rows("""select data from gateway_waiting where owner=? and expires>?
            order by typeof(serial),case when typeof(serial)='text' then placed else serial end""", owner, self._now())
        return sorted((self._load(json.loads(raw)) for raw, in rows), key=lambda r: -r['priority'])

    def replace(self, raw, anchor):
        with self._change() as db:
            db.executemany('insert or replace into account values(?,?)', [('credential', raw), ('anchor', anchor)])

    def configure(self, settings, raw, documents):
        trust, info, rev = documents
        domain = settings['domain']
        with self._change() as db:
            db.execute('delete from office_key where domain=?', (domain,))
            db.execute('delete from revoked where domain=?', (domain,))
            db.executemany('insert into office_key values(?,?,?,?)',
                           [(domain, k.public, k.not_before, k.not_after) for k in trust.keys[domain].values()])
            db.executemany('insert into revoked values(?,?,null)', [(domain, s) for s in rev['serials']])
            db.executemany('insert into revoked values(?,null,?)', [(domain, k) for k in trust.revoked_kids[domain]])
            db.executemany('insert or replace into account values(?,?)',
                           [('gateway', dump(settings)), ('info', dump(info)), ('issued', rev['issued']),
                            ('refresh', min(self._now() + 21600, number(rev['next'])))])
            if raw:
                anchor = trust.keys[domain][Credential.parse(raw).kid].public
                db.executemany('insert or replace into account values(?,?)', [('credential', raw), ('anchor', anchor)])

    def links(self):
        return {host: json.loads(data) for host, data in self._rows('select * from links')}

    def _stage(self, db, kind, target, item, expires):
        id_bytes(item['id'])
        require(self.room(len(dump(item)) * 2), Code.QUOTA_EXCEEDED)
        if self.network and kind in ('origin', 'carry', 'relay'):
            item = self.network.unsettled(db, item)
            if not item:
                return
        box = rp_account(item['address']) if item.get('address') else Box('rp', '', target)
        policy = Holding(box, QUEUE_ITEMS, QUEUE_BYTES, 7)
        if kind in ('carry', 'relay', 'origin'):
            expires = policy.expires(self._now(), expires)
        stored = dump(self._store(item))
        db.execute('delete from dispatch where expires<=?', (self._now(),))
        db.execute('''insert into dispatch(kind,target,id,data,expires,overhead) values(?,?,?,?,?,?)
                      on conflict(kind,target,id) do update set data=excluded.data,expires=excluded.expires,
                      overhead=excluded.overhead''',
                   (kind, target, item['id'], stored, number(expires), len(dump(item)) - len(stored)))
        if kind == 'carry' and item.get('open'):
            usage = db.execute("""select count(*),sum(length(data)+overhead) from dispatch
                                where kind='carry' and json_extract(data,'$.open')""")
        elif kind == 'carry':
            usage = db.execute("""select count(*),sum(length(data)+overhead) from dispatch
                                where kind='carry' and json_extract(data,'$.upstream')=?""", (item['upstream'],))
        else:
            usage = db.execute('select count(*),sum(length(data)+overhead) from dispatch where kind=? and target=?',
                               (kind, target))
        n, size = usage.fetchone()
        require(size <= policy.remaining(n - 1, 0), Code.QUOTA_EXCEEDED)

    def items(self, kind, target):
        rows = self._rows("""select serial,data,last,retry from dispatch where kind=? and target=?
                           and expires>? and state='ready' order by serial""", kind, target, self._now())
        return [dict(self._load(json.loads(data)), serial=n, last=last, retry=retry) for n, data, last, retry in rows]

    def taken(self, item):
        with self._change() as db:
            if item['kind'] == 'relay':
                db.execute("update dispatch set state='accepted' where serial=?", (item['serial'],))
            else:
                db.execute('delete from dispatch where serial=?', (item['serial'],))

    def handoffs(self):
        rows = self._rows("select serial,data from dispatch where state='accepted' and serial>? "
                          "order by serial limit 64", self._after_handoff)
        self._after_handoff = rows[-1][0] if len(rows) == 64 else 0
        return [(n, self._load(json.loads(data))) for n, data in rows]

    def known(self, peer):
        return {key for key, in self._rows('select hash from known where peer=? and expires>?', peer, self._now())}

    def knows(self, peer, raw, accepted):
        cred = Credential.parse(raw)
        with self._change() as db:
            db.execute('delete from known where expires<=? or (peer=? and hash=?)', (self._now(), peer, cred.hash))
            if accepted:
                db.execute('insert into known values(?,?,?)', (peer, cred.hash, cred.expires))

    def record_hop(self, peer, signed, record, messages, *, destination=None, unlisted=False):
        now = self._now()
        rid = digest(decode(record['statement']))[:12]
        with self._change() as db:
            db.execute('delete from evidence where at<=?', (now - 30 * DAY,))
            db.execute('insert or ignore into evidence values(?,?,?,?)', (
                peer, rid, now, dump(dict(signed, path=record['path'], ids=[m['id'] for m in messages]))))
            n, used = db.execute('select count(*),sum(length(data)) from evidence where peer=?', (peer,)).fetchone()
            require(n <= 4096 and used <= QUEUE_BYTES, Code.QUOTA_EXCEEDED)
            if destination:
                for msg in messages:
                    self._stage(db, 'carry', destination, dict(msg, kind='carry', proof=record,
                                domain=destination, upstream=peer, **({'open': True} if unlisted else {})),
                                record['started'] + 7 * DAY)
                    if unlisted:
                        self.network.connect(db, destination, msg['id'], peer, record['started'])
            elif 'gateway_session' in record:
                db.execute("delete from work where json_extract(record,'$.started')<=?", (now - 30 * DAY,))
                owner = 'via/' + peer
                sid = rid.hex()
                old = db.execute('select record from work where owner=? and sid=?', (owner, sid)).fetchone()
                merged = {m['id']: m for m in self._record(old[0])['messages']} if old else {}
                merged.update((m['id'], m) for m in messages)
                self._work(db, owner, sid, dict(record, messages=list(merged.values())))
                n, size = self._usage(db, owner)
                require(n <= 256 and size <= QUEUE_BYTES, Code.QUOTA_EXCEEDED)
        return rid

    def expire(self):
        now = self._now()
        with self._change() as db:
            db.execute("delete from work where json_extract(record,'$.started')<=?", (now - 30 * DAY,))
            for table in ('dispatch', 'gateway_copy', 'known', 'credential'):
                db.execute(f'delete from {table} where expires<=?', (now,))
            db.execute('delete from evidence where at<=?', (now - 30 * DAY,))
            db.execute('delete from delivered where at<=?', (now - 30 * DAY,))
            db.execute('delete from passed where at<=?', (now - 30 * DAY,))
            db.execute("delete from copy where box='mailbox' and expires<=?", (now,))
            db.execute("""delete from message where via_door='gateway' and arrived<=? and id not in (
                select message from copy union select answers from message where answers is not null
                union select json_extract(data,'$.air') from dispatch where json_type(data,'$.air')='integer'
                union select json_extract(j.value,'$.air') from work, json_each(record,'$.messages') j
                    where json_type(j.value,'$.air')='integer')""", (now - 30 * DAY,))

    def receipts(self, host):
        return dict(self._rows('select id,receipt from delivered where host=? and at>?',
                               host, self._now() - 30 * DAY))

    def carrying(self, host):
        return {mid for mid, in self._rows("select id from dispatch where kind='carry' and target=? and expires>?",
                                           host, self._now())}

    def confirm(self, item, receipt, accepted, unknown):
        host, ident = item['domain'], item['id']
        if self.network and item.get('open'):
            return self.network.receive(receipt)
        if item['kind'] == 'carry':
            msg = radio_message(decode(item['air']))
            targets = {address(a) for a in msg.recipients if a.lower().endswith('@' + host)
                       and lowercase(a) not in msg.email_targets}
        else:
            targets = set(item['to'])
        settled = targets & (accepted | unknown)
        require(settled, Code.NOT_AUTHORIZED)
        with self._change() as db:
            db.execute('delete from delivered where at<=?', (self._now() - 30 * DAY,))
            db.execute('insert or replace into delivered values(?,?,?,?)', (host, ident, receipt, self._now()))
            require(db.execute('select count(*) from delivered where host=?', (host,)).fetchone()[0] <= 4096,
                    Code.QUOTA_EXCEEDED)
            office_delivery(db, ident, host, settled & accepted, receipt, self._now())
            if item['kind'] == 'relay':
                row = db.execute('select data from dispatch where serial=?', (item['serial'],)).fetchone()
                if not row:
                    return
                current = json.loads(row[0])['to']
                settled.intersection_update(current)
                if not settled:
                    return
                report = dict(id=ident, to=sorted(settled & accepted), unknown=sorted(settled & unknown))
                db.execute("""insert into dispatch(kind,id,data,expires,state)
                              values('result',?,?,?,'accepted')""", (ident, dump(report), self._now() + 7 * DAY))
                remaining = [a for a in current if a not in settled]
                if remaining:
                    item['awaiting'] = True
                    db.execute("""update dispatch set data=json_set(data,'$.to',json(?)),retry=? where serial=?""",
                               (dump(remaining), self._now() + 900, item['serial']))
                    return
            elif targets - settled:
                db.execute('update dispatch set retry=? where serial=?', (self._now() + 900, item['serial']))
                return
            db.execute('delete from dispatch where serial=?', (item['serial'],))

    def delay(self, item, peer, code=None):
        with self._change() as db:
            db.execute("""update dispatch set last=?,retry=?,data=json_set(data,'$.refused',?)
                          where serial=? and state='ready'""",
                       (peer, self._now() + 900, code_name(code) if code is not None else None, item['serial']))

    def control(self, action, ident):
        with self._change() as db:
            db.execute('delete from postponed where sid=?', (ident,))
            if action == 'drop':
                if self.network:
                    db.execute("""insert or replace into skipped select target,id,'',expires from dispatch
                               where id=? and state!='accepted' and json_extract(data,'$.open')""", (ident,))
                n = db.execute('delete from work where sid=?', (ident,)).rowcount
                n += db.execute("delete from dispatch where id=? and state!='accepted'", (ident,)).rowcount
            else:
                held = action == 'hold'
                n = db.execute('update work set error=? where sid=?', (-1 if held else None, ident)).rowcount
                n += db.execute("""update dispatch set state=?,retry=0,last=null where id=? and state!='accepted'""",
                                ('held' if held else 'ready', ident)).rowcount
            if not n:
                raise ValueError('No queued record or transfer with that ID.')

    def status(self):
        from .common import parse
        for sid, data, error in self._rows('select sid,record,error from work order by rowid'):
            record = json.loads(data)
            state = 'held' if error == -1 else code_name(error) if error else 'waiting for office or partner'
            yield dict(record=sid, office=Credential.parse(decode(record['credential'])).domain,
                       messages=[m['id'] for m in record['messages']], path=record.get('path', [self.settings['call']]),
                       state=state)
        for kind, host, mid, data, state, last, retry, expires in self._rows(
                'select kind,target,id,data,state,last,retry,expires from dispatch where expires>?', self._now()):
            item = json.loads(data)
            if kind == 'result':
                yield dict(id=mid, state='report pending', to=item['to'], unknown=item['unknown'])
                continue
            if state == 'ready' and last and item.get('refused') is not None:
                state = item['refused']
            elif state == 'ready' and last:
                state = 'awaiting signed receipt' if retry > self._now() else 'receipt overdue'
            yield dict(kind=kind, id=mid, target=host, partner=item.get('partner'), path=item.get('proof', {}).get('path'),
                       state=state, last=last, retry=retry, expires=expires)
        for host, mid, receipt in self._rows('select host,id,receipt from delivered where at>?', self._now()-30*DAY):
            result = parse(decode(receipt.split('.')[1]))
            yield dict(id=mid, office=host, to=result['to'], unknown=result.get('unknown', []), path=result['path'])
        for peer, data in self._rows('select peer,data from evidence order by at desc limit 50'):
            row = json.loads(data)
            yield dict(received_from=peer, ids=row['ids'], path=row['path'])
