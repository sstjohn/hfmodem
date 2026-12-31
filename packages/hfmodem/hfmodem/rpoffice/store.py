# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Office authority and the mailbox ledger."""
import base64
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time
from urllib.parse import urlsplit

from hfmodem.mailroom.room import Room
from hfmodem.radiopost.errors import Code
from hfmodem.radiopost.identity import DeviceKey, OfficeKey, PostOffices, issue, key_id
from .common import DAY, address, call, domain, dump, encode, require

SCHEMA = """
create table config(data text);
create table keys(kid text primary key, public blob, since integer, until integer, revoked integer default 0);
create table accounts(address text primary key, name text, settings text default '{}',
                      entries text default '[]', trustees text default '[]', serial integer default 0);
create table credentials(serial integer primary key autoincrement, address text, operator text, device blob,
                         flags integer, expires integer, kid text, raw blob, granted integer, revoked integer default 0);
create table blocked(device blob primary key);
create table tokens(hash blob primary key, raw blob, expires integer, renewal integer);
create table nonces(nonce blob primary key, expires integer);
create table replay(address text, nonce blob, expires integer, primary key(address,nonce));
create table grants(id blob primary key, expires integer);
create table codes(code text primary key, address text, operator text, flags integer, name text, expires integer);
create table applications(id text primary key, address text, status text, data text, credential text, expires integer);
create table gateways(call text primary key, data text, registered integer, seen integer, report text, reported integer);
create table forms(id text primary key, data blob);
create table sessions(id text primary key, gateway text, device blob, proof text, waiting text, expires integer);
create table location(path text, applied integer default 0);
create table worker(last_good_pass integer);
create table choices(address text primary key,state text default 'waiting',asked integer);
create table lists(address text primary key, data text);
create table discovered(domain text primary key, data text, checked integer default 0);
create table peers(domain text primary key, data text);
"""


MAILBOXES = """
create table files(address text, serial integer, ref blob, data blob, primary key(address,serial,ref));
create table ledger(seq integer primary key autoincrement,address text,serial integer,entries text);
create table originals(hash blob primary key, received integer, raw blob);
create table mailbox(address text, serial integer, id text, copy integer unique references copy(id),
                     received integer, third_party integer, mid text, source blob references originals(hash), listing text,
                     primary key(address,serial), unique(address,id));
create view mail as select b.rowid as rowid,b.*,c.message,m.raw as air,o.raw as original,
    case when c.state='read' then c.changed end as picked
    from mailbox b join copy c on c.id=b.copy join message m on m.id=c.message left join originals o on b.source=o.hash;
create table submission(id text primary key,message integer references message(id),proof text,taken integer,mid text);
create view sent as select s.*,m.raw as air from submission s join message m on m.id=s.message;
create table outgoing(id text, recipient text, queued integer, raw blob, retry integer default 0,
                      peer text, attempts integer default 0, copy integer unique references copy(id),
                      primary key(id,recipient));
create index by_peer on outgoing(peer,retry);
create table transmitting(id text,recipient text,route text,until integer,primary key(id,recipient));
create table local_pickups(owner text,id text,expires integer,gateway text,started integer,primary key(owner,id));
create table held(address text primary key,home text,devices text,answered integer);
create table sealed(address text,home text,id text,received integer,size integer,data text,primary key(address,id));
create table relays(id text,recipient text,domain text,placed integer,primary key(id,recipient));
create trigger delivered after delete on outgoing begin
    delete from relays where id=old.id and recipient=old.recipient;
end;
create table events(seq integer, gateway text, data text, primary key(gateway,seq));
create index by_gateway on events(gateway,seq);
create table placed(gateway text, name text, data text, primary key(gateway,name));
create table polls(gateway text primary key, polled integer, ack integer default 0, seq integer default 0, owner text);
create table history(address text,id text,sender text,subject text,taken integer,members text,primary key(address,id));
"""


def private(path):
    if os.name == 'nt':
        return  # Windows permission bits do not describe who may read a file.
    st = path.stat()
    if st.st_mode & 0o077 or st.st_uid != os.getuid():
        raise ValueError(f'Only the owner may access {path}.')


class Office:
    def __init__(self, root, clock=time.time, *, timeout=10):
        self.timeout = timeout
        self.root, self.clock = Path(root).expanduser(), clock
        self.file = self.root / 'office.sqlite'
        if not self.file.is_file():
            raise ValueError('Set up the office first.')
        private(self.root)
        private(self.file)
        with closing(sqlite3.connect(self.file)) as db:
            self.room_path = Path(db.execute('select path from location').fetchone()[0])
        private(self.room_path)

    @classmethod
    def setup(cls, root, host, operator, api=None, *, clock=time.time, room_path=None):
        host, operator = domain(host), call(operator)
        api = api or f'https://{host}/rp/v1'
        url = urlsplit(api)
        if (url.scheme != 'https' or not url.hostname or url.username or not api.endswith('/rp/v1')
                or url.query or url.fragment or any(c in api for c in ' ;"\r\n')):
            raise ValueError('Give the public HTTPS URL ending in /rp/v1.')
        root = Path(root).expanduser()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        private(root)
        file = root / 'office.sqlite'
        file.touch(mode=0o600, exist_ok=False)
        room_path = Path(room_path or root / 'mailroom' / 'room.db').absolute()
        with closing(Room(room_path)) as room:
            private(room_path)
            room._db.executescript('begin immediate;\n' + MAILBOXES + 'commit;')
        config = dict(domain=host, api=api, operators=[operator], applications=True, grants=True,
                      gateways='any', routes=[], updated=int(clock()))
        with closing(sqlite3.connect(file)) as db, db:
            db.executescript(SCHEMA)
            db.execute('insert into location(path) values(?)', (str(room_path),))
            db.execute('insert into config values(?)', (dump(config),))
        office = cls(root, clock)
        with office.transaction() as tx:
            tx.rotate()
            templates = json.loads(Path(__file__).with_name('templates.json').read_text())
            tx.db.executemany('insert into forms values(?,?)',
                              [(k, bytes.fromhex(v)) for k, v in templates.items()])
        return office

    @contextmanager
    def transaction(self, *, preflight=False):
        def connect(path):
            db = sqlite3.connect(path.absolute().as_uri() + '?mode=rw', uri=True, timeout=self.timeout)
            db.row_factory = sqlite3.Row
            db.execute('pragma foreign_keys=on')
            db.execute('pragma synchronous=full')
            return db

        with closing(connect(self.file)) as db, closing(connect(self.room_path)) as room:
            if not preflight:
                db.execute('begin immediate')
            tx = Transaction(self.root, db, room, int(self.clock()))
            if not preflight:
                tx.expire()
            yield tx
            for host in tx.encountered:
                if not tx.one('select 1 from peers where domain=?', host):
                    tx.sql('insert or ignore into discovered(domain) values(?)', host)
            if tx.dirty:
                from .gateways import refresh
                refresh(tx)
            tx.commit()


class Queries:
    def __init__(self, db):
        self.db = db

    def commit(self):
        self.db.commit()

    def sql(self, query, *args):
        return self.db.execute(query, args)

    def one(self, query, *args):
        return self.sql(query, *args).fetchone()


class Transaction(Queries):
    def __init__(self, root, db, room, now):
        self.room = Queries(room)
        self.encountered = set()
        self.dirty = False
        self.root, self.db, self.now = root, db, now
        self.version = self.one('pragma data_version')[0]
        self.config = json.loads(self.one('select data from config')[0])
        self.domain, self.api = self.config['domain'], self.config['api']
        active = self.one('select kid from keys where since<=? and revoked=0 order by rowid desc', now)
        if active:
            self.config['kid'] = active[0]

    def lock(self):
        if not self.db.in_transaction:
            self.sql('begin immediate')
            # Never commit a decision made before a concurrent revocation or code use.
            require(self.one('pragma data_version')[0] == self.version, Code.BUSY)
            self.expire()

    def commit(self):
        self.room.commit()
        super().commit()

    def checkpoint(self, addr):
        row = self.account(addr)
        seq = self.room.sql('insert into ledger(address,serial,entries) values(?,?,?)',
                            addr, row['serial'], row['entries']).lastrowid
        self.sql('update location set applied=?', seq)

    def expire(self):
        # Lock the authority first. Keep unapplied changes until a later transaction
        # sees the office commit, even if recovery itself is interrupted.
        self.room.sql('begin immediate')
        applied = self.one('select applied from location')[0]
        self.room.sql('delete from ledger where seq<=?', applied)
        for seq, addr, serial, entries in self.room.sql('select * from ledger order by seq'):
            self.sql('update accounts set serial=?,entries=? where address=?', serial, entries, addr)
            self.sql('update location set applied=?', seq)
        for table in ('tokens', 'nonces', 'replay', 'grants', 'codes', 'applications', 'sessions'):
            self.sql(f'delete from {table} where expires<=?', self.now)

    def meet(self, host):
        if not self.config.get('discover') or not host:
            return
        try:
            host = domain(host)
        except (TypeError, AttributeError, ValueError):
            return
        if host != self.domain and host not in self.config['blocked']:
            self.encountered.add(host)

    def local(self, addr):
        return addr.rpartition('@')[2] == self.domain

    def account(self, addr):
        return self.one('select * from accounts where address=?', addr)

    def save(self):
        self.config['updated'] = self.now
        self.sql('update config set data=?', dump(self.config))

    def rotate(self, revoke=None):
        if revoke:
            require(self.sql('update keys set revoked=1 where kid=?', revoke).rowcount, Code.UNKNOWN_MESSAGE)
        since = self.now
        if not revoke and 'kid' in self.config:
            if self.one('select 1 from keys where since>? and revoked=0', self.now):
                raise ValueError('A new key is already scheduled.')
            # RP-1 §§7.3, 7.5 allow online verifiers six hours between refreshes.
            since += 6 * 3600
        seed = secrets.token_bytes(32)
        public = DeviceKey(seed).public
        kid = key_id(public).hex()
        with os.fdopen(os.open(self.root / (kid + '.key'), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as key:
            key.write(seed)
            key.flush()
            os.fsync(key.fileno())
        self.sql('insert into keys(kid,public,since,until) values(?,?,?,?)',
                 kid, public, since, since + 730 * DAY)
        if since == self.now:
            self.config['kid'] = kid
        self.save()
        return since

    def key(self):
        kid = self.config['kid']
        row = self.one('select * from keys where kid=? and revoked=0', kid)
        path = self.root / (kid + '.key')
        private(path)
        key = DeviceKey(path.read_bytes())
        require(row and row['public'] == key.public and row['since'] <= self.now < row['until'], Code.INTERNAL)
        return key

    def current(self):
        return self.sql('''select * from keys k where revoked=0 and (until>? or exists
                           (select 1 from credentials where kid=k.kid and expires>?)) order by rowid''',
                        self.now, self.now)

    def dns(self):
        prefix = f'_radiopost.{self.domain}. TXT "v=RP1; '
        yield prefix + f't=api; url={self.api}"'
        for row in self.current():
            public = base64.b64encode(row['public']).decode()
            yield prefix + f't=key; kid={row["kid"]}; p={public}"'

    def trust(self):
        offices = PostOffices()
        for row in self.sql('select * from keys'):
            offices.trust(self.domain, OfficeKey(row['public'], row['since'], row['until']))
        offices.revoked_kids[self.domain] = {bytes.fromhex(r[0]) for r in self.sql('select kid from keys where revoked')}
        offices.revoked_serials[self.domain] = {r[0] for r in self.sql('select serial from credentials where revoked')}
        from .common import decode
        for host, data in self.sql('select * from peers'):
            peer = json.loads(data)
            for key in peer['keys']:
                offices.trust(host, OfficeKey(decode(key['public'], 32), key.get('not_before'), key.get('not_after')))
            offices.revoked_serials[host] = peer.get('serials', [])
            offices.revoked_kids[host] = {bytes.fromhex(k) for k in peer.get('kids', [])}
        return offices

    def issue(self, addr, operator, device, flags, name='', granted=None):
        require(self.local(address(addr, account=True)), Code.NOT_AUTHORIZED)
        require(not self.one('select 1 from blocked where device=?', device), Code.CREDENTIAL_REVOKED)
        self.sql('insert or ignore into accounts(address,name) values(?,?)', addr, name)
        expires = self.now + 90 * DAY
        serial = self.sql('''insert into credentials(address,operator,device,flags,expires,kid,granted)
                          values(?,?,?,?,?,?,?)''', addr, operator, device, flags, expires,
                          self.config['kid'], granted).lastrowid
        raw = issue(self.key(), serial=serial, address=addr, operator=operator, device=device,
                    issued=self.now, expires=expires, flags=flags)
        self.sql('update credentials set raw=? where serial=?', raw, serial)
        return encode(raw)

    def renew(self, cred):
        return self.issue(cred.address, cred.operator, cred.device, cred.flags)

    def revoke(self, where, *args):
        rows = self.sql(f'select serial,raw from credentials where {where} order by serial', *args).fetchall()
        self.sql(f'update credentials set revoked=1 where {where}', *args)
        self.db.executemany('delete from tokens where raw=?', [(r['raw'],) for r in rows])
        return [r['serial'] for r in rows]
