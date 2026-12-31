# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RadioPost routes and copy limits for unlisted stations."""
from collections import Counter, defaultdict, deque
from dataclasses import replace
import json
import random

from hfmodem.contact.mailgate import home_hours, office_tag
from hfmodem.radiopost.errors import Code
from hfmodem.radiopost.identity import Credential, SEND, lowercase
from hfmodem.radiopost.message import id_bytes, id_text
from .common import (BAD, DAY, QUEUE_BYTES, address, array, call, decode, domain, dump,
                     number, parse, require, verify_jws)
from .mail import radio_message

LIFETIME = 7 * DAY
UNCHECKED_LIMIT = 4
FRESH = 2 * DAY
AGE = (0, 6 * 3600, 12 * 3600, DAY)
SESSION = 1200
HALF_LIFE = 7 * DAY
SCORE_LIFE = 30 * DAY
MIN_SCORE = 0.4
EXPIRED, TIMEOUT_COUNTED = 1, 2
_DUE = '''select peer,host,id,expires,confirmed from handout join adjacent using(host,id,peer)
          where not direct and not settled and not expired and expires<=?'''

SCHEMA = """
create table if not exists directory(host text primary key,data text,at integer);
create table if not exists neighbour(peer text primary key, heard integer, ready integer,
    signal real, service text, carrier integer, online integer);
create table if not exists hint(peer text,tag integer,hops integer,stamp integer,heard integer,
    primary key(peer,tag));
create table if not exists carrier_score(neighbour text primary key,ok real,tried real,at integer);
create table if not exists office_score(neighbour text,office_tag integer,ok real,tried real,at integer,
    primary key(neighbour,office_tag));
create table if not exists handout(host text,id text,peer text,at integer,direct integer,expired integer default 0,
    settled integer default 0,reported integer default 0,confirmed integer default 0,primary key(host,id,peer));
create index if not exists awaiting_receipt on handout(at) where not direct and not settled and not expired;
create table if not exists skipped(host text,id text,peer text,expires integer,primary key(host,id,peer));
create table if not exists adjacent(host text,id text,peer text,expires integer,primary key(host,id,peer));
create table if not exists token(host text,id text,receipt text primary key,expires integer,checked integer);
create index if not exists token_message on token(host,id);
create trigger if not exists forget_receipt after delete on token begin
    delete from returned where receipt=old.receipt;
end;
create table if not exists returned(receipt text,peer text,primary key(receipt,peer));
"""


def faded(now, ok, tried, at):
    weight = 0.5 ** (max(0, now - at) / HALF_LIFE)
    return ok * weight, tried * weight


def record(db, now, peer, host, ok, tried):
    def updated(row):
        wins, total = faded(now, *row) if row and row[2] > now - SCORE_LIFE else (0, 0)
        return wins + ok, total + tried, now

    tag = office_tag(host)
    general = db.execute('select ok,tried,at from carrier_score where neighbour=?', (peer,)).fetchone()
    office = db.execute('select ok,tried,at from office_score where neighbour=? and office_tag=?',
                        (peer, tag)).fetchone()
    db.execute('insert or replace into carrier_score values(?,?,?,?)', (peer, *updated(general)))
    db.execute('insert or replace into office_score values(?,?,?,?,?)', (peer, tag, *updated(office)))


class Scores:
    def __init__(self, store, now):
        since = now - SCORE_LIFE
        self.carriers = {p: faded(now, ok, tried, at) for p, ok, tried, at in
                         store._rows('select * from carrier_score where at>?', since)}
        self.offices = {(p, tag): faded(now, ok, tried, at) for p, tag, ok, tried, at in
                        store._rows('select * from office_score where at>?', since)}

    def general(self, peer):
        ok, tried = self.carriers.get(peer, (0, 0))
        return (ok + 0.5) / (tried + 1)

    def office(self, peer, tag):
        ok, tried = self.offices.get((peer, tag), (0, 0))
        return (ok + 2 * self.general(peer)) / (tried + 2)

    def limit(self, peer):
        return max(1, round(8 * self.general(peer)))


def targets(message, host):
    return sorted({address(a) for a in message.recipients if lowercase(a).endswith('@' + host)
                   and lowercase(a) not in message.email_targets})


def receipt_data(token, offices, now):
    header, body, signature = token.split('.')
    require(parse(decode(header))['alg'] == 'EdDSA' and len(decode(signature)) == 64)
    data = parse(decode(body))
    id_bytes(data['id'])
    number(data['at'])
    host = domain(data['domain'])
    require(data['kind'] == 'RadioPost-delivered-v1')
    path = [call(c) for c in array(data['path'])]
    require(1 <= len(path) <= 9 and len(set(path)) == len(path))
    accepted = set(map(address, array(data['to'])))
    unknown = set(map(address, array(data.get('unknown', []))))
    require(not accepted & unknown and all(a.endswith('@' + host) for a in accepted | unknown))
    checked = host in offices.keys
    if checked:
        keys = [key.public for kid, key in offices.keys[host].items()
                if kid not in offices.revoked_kids.get(host, ()) and key.valid_at(now)]
        verify_jws(token, keys)
    return host, data['id'], accepted, unknown, path, checked


def listening(hours, now):
    if not hours:
        return False
    if hours == '24':
        return True
    minute = now // 60 % 60
    return any(int(s[:2]) <= minute < int(s[-2:]) for s in hours.split(','))


class Network:
    def __init__(self, gateway, settings):
        self.gateway = gateway
        self.store = gateway.store
        self.me = gateway.settings['call']
        self.host = gateway.settings['domain']
        self.dials = tuple(settings.get('beacon_dials', ()))
        self.trip_dials = self.dials
        self.pins = set(settings.get('offices', {})) | {self.host}
        self.lookups, self.delivery_due = {}, {}
        self.turn = self.next_route = 0
        self.beacons = defaultdict(deque)
        self.interval = 1800
        self.next_expiry = 0
        self.channel = lambda dial, mode, width: True
        with self.store._lock:
            self.store._db.executescript(SCHEMA)
        with self.store._change() as db:
            if 'bringer' not in {r[1] for r in db.execute('pragma table_info(token)')}:
                db.execute("alter table token add column bringer text default ''")
                db.execute('''delete from token where not checked and rowid not in
                           (select min(rowid) from token where not checked group by host,id)''')

    def away(self, now, scans):
        return not listening(home_hours(self.gateway, int(now), scans), int(now))

    def remaining(self, now, scans):
        start = int(now // 60) * 60
        return next((start + m*60 - now for m in range(1, 61)
                     if not self.away(start + m*60, scans)), 3600)

    def beacon(self, dial):
        if dial:
            reports = self.beacons[dial]
            now = self.store._now()
            while reports and reports[0] <= now - 3600:
                reports.popleft()
            reports.append(now)

    def hear(self, item):
        self.beacon(item.received)
        n = item.notice
        peer, now = n.gateway, item.stamp
        if peer == self.me or not (n.routes or n.carry):
            return
        signal = item.quality if item.quality is not None else item.sn if item.sn is not None else -100
        service = dump(dict(dials=n.dials, pairs=n.pairs, hours=n.hours))
        with self.store._change() as db:
            db.execute('''insert into neighbour values(?,?,?,?,?,?,?) on conflict(peer) do update set
                       heard=excluded.heard, ready=excluded.ready, signal=excluded.signal,service=excluded.service,
                       carrier=coalesce(excluded.carrier,carrier),online=coalesce(excluded.online,online)
                       where excluded.heard>heard''',
                       (peer, now, now + random.randint(10, 120), signal, service,
                        now if n.carry else None, int(n.internet) if n.carry else None))
            self._learn(db, peer, n.routes, now)

    def contact(self, peer, routes):
        now = self.store._now()
        with self.store._change() as db:
            db.execute('''insert into neighbour(peer,heard) values(?,?)
                       on conflict(peer) do update set heard=excluded.heard''', (peer, now))
            self._learn(db, peer, routes or (), now)

    def _learn(self, db, peer, routes, now):
        for tag, hops, age in routes:
            require(0 <= tag < 1 << 18 and 0 <= hops <= 4 and 0 <= age < 4)
            stamp = now - (AGE[age] if hops else 0)
            # A repeated age class is not a fresh sighting. Only a direct
            # report or an improvement in age can move the timestamp up.
            old = db.execute('select stamp,hops,heard from hint where peer=? and tag=?', (peer, tag)).fetchone()
            if old and hops and age >= age_class(old[2] - old[0]):
                stamp = min(stamp, old[0])
            db.execute('insert or replace into hint values(?,?,?,?,?)', (peer, tag, hops, stamp, now))

    def forget(self, peer, host):
        with self.store._change() as db:
            db.execute('delete from hint where peer=? and tag=?', (peer, office_tag(host)))

    def hints(self, now):
        return self.store._rows('''select tag,hops,stamp,peer,hint.heard from hint join neighbour using(peer)
                                where stamp>? and neighbour.heard>?''', now - FRESH, now - FRESH)

    def scores(self, now):
        if self.store._rows(_DUE + ' limit 1', now):
            with self.store._change() as db:
                self.timeouts(db, now)
        return Scores(self.store, now)

    def believed(self, now, scores):
        return [r for r in self.hints(now) if scores.office(r[3], r[0]) >= MIN_SCORE]

    def distances(self, now, hints=None):
        if hints is None:
            hints = self.believed(now, self.scores(now))
        best = {office_tag(self.host): (0, now, None)}
        for host in self.gateway.offices:
            if self.gateway.reachable(host):
                best[office_tag(host)] = (0, now, None)
        for tag, hops, stamp, peer, _ in hints:
            if hops >= 4:
                continue
            old, when, _ = best.get(tag, (5, 0, None))
            if (hops + 1, -stamp) < (old, -when):
                best[tag] = hops + 1, stamp, peer
        return best

    def offer_routes(self, now):
        return {tag: [tag, hops, age_class(now - stamp)]
                for tag, (hops, stamp, _) in self.distances(now).items()}

    def routes(self, peer=None, *, hints=None):
        now = self.store._now()
        return [[tag, hops, age_class(now - stamp)]
                for tag, (hops, stamp, via) in self.distances(now, hints).items()
                if (not peer or via != peer) and (self.gateway.carry or not hops)]

    def announce(self, notice):
        now = self.store._now()
        count = max((sum(t > now - 3600 for t in self.beacons[dial])
                     for dial in self.trip_dials or self.beacons), default=0)
        self.interval = round(1800 * max(1, count / 16) * random.uniform(.8, 1.2))
        hints = self.believed(now, self.scores(now))
        routes = self.routes(hints=hints)
        recent = {(tag, hops) for tag, hops, _, _, heard in hints if heard > now - self.interval}
        choices = [r for r in routes[1:] if not any((r[0], h) in recent for h in range(r[1]+1))]
        selected = [routes[0]]
        self.turn += 1
        carry = self.gateway.carry
        alternating = carry and notice.hours == '24'
        route_first = not alternating or self.turn % 2 == 1
        if choices:
            selected.append(choices[self.next_route % len(choices)])
            if (self.turn // 2 if alternating else self.turn - 1) % 2:
                selected.reverse()
                if route_first:
                    self.next_route += 1
        online = carry and self.online()
        return replace(notice, carry=carry, internet=online, routes=tuple(map(tuple, selected)),
                       route_first=route_first, span=self.turn - 1)

    def online(self):
        return (self.gateway.reachable(self.host) and bool(self.gateway.settings.get('resolver'))
                or any(self.gateway.reachable(h) for h in self.gateway.offices if h != self.host))

    def room(self):
        size, = self.store._rows("""select coalesce(sum(length(data)+overhead),0) from dispatch
                                  where kind='carry' and json_extract(data,'$.open') and expires>?""",
                                 self.store._now())[0]
        partial, = self.store._rows("select coalesce(sum(length(data)),0) from piece where source like 'carry/%'")[0]
        return max(0, QUEUE_BYTES - size - partial)

    @staticmethod
    def timeouts(db, now):
        for peer, host, mid, deadline, confirmed in db.execute(_DUE, (now,)).fetchall():
            state = EXPIRED
            if confirmed and deadline > now - SCORE_LIFE:
                record(db, now, peer, host, *faded(now, 0, 1, deadline))
                state = TIMEOUT_COUNTED
            db.execute('update handout set expired=? where peer=? and host=? and id=?', (state, peer, host, mid))

    def expire(self, now):
        with self.store._change() as db:
            db.execute('delete from carrier_score where at<=?', (now - SCORE_LIFE,))
            db.execute('delete from office_score where at<=?', (now - SCORE_LIFE,))
            self.timeouts(db, now)
            db.execute('delete from neighbour where heard<=?', (now - FRESH,))
            db.execute('delete from hint where stamp<=? or peer not in (select peer from neighbour)', (now - FRESH,))
            db.execute('delete from skipped where expires<=?', (now,))
            db.execute('delete from adjacent where expires<=?', (now,))
            db.execute('delete from token where expires<=?', (now,))
            db.execute('delete from returned where receipt not in (select receipt from token)')
            db.execute('delete from handout where at<=?', (now - 30 * DAY,))

    def candidates(self, now, history):
        for peer, signal, raw, carrier, online in self.store._rows(
                'select peer,signal,service,carrier,online from neighbour where heard>? and ready<=?',
                now - 2700, now):
            if peer in self.gateway.partners or history(peer).get('retry', 0) > now:
                continue
            service = json.loads(raw)
            if not listening(service['hours'], now):
                continue
            for dial in service['dials']:
                for pair in service['pairs']:
                    mode, width = pair.lower().split('/')
                    if self.channel(dial, mode, int(width)):
                        yield peer, (dial, mode, int(width)), signal, bool(carrier and carrier > now - FRESH), online
                        break
                else:
                    continue
                break

    def plan(self, now, history):
        from .partners import Visit
        if now >= self.next_expiry:
            self.expire(now)
            self.next_expiry = now + 60
        stations = list(self.candidates(now, history))
        if not stations:
            return
        choices = defaultdict(list)
        deliveries, weights = Counter(), Counter()
        scores = self.scores(now)
        routes = self.believed(now, scores)
        best = self.distances(now, routes)
        hints = {(p, tag): hops for tag, hops, _, p, _ in routes}
        used = Counter()
        given = defaultdict(dict)
        uncertain = set()
        skipped = set(self.store._rows('select host,id,peer from skipped where expires>?', now))
        for host, mid, p, direct, late, settled, confirmed in self.store._rows(
                'select host,id,peer,direct,expired or at<=?,settled,confirmed from handout', now - DAY):
            if not confirmed and not late and not settled:
                uncertain.add((host, mid, p))
            given[host, mid][p] = direct, late or settled
            if not (direct or late or settled):
                used[p] += 1
        for item in self.waiting(now):
            host, mid, path = item['domain'], item['id'], item['proof']['path']
            origin = item['kind'] != 'carry'
            tag = office_tag(host)
            distance = best.get(tag, (5,))[0]
            if host == self.host:
                continue
            if distance == 0:
                if item['kind'] != 'relay' and self.gateway.reachable(host):
                    continue
                distance = 5
            past = given[host, mid]
            active = sum(not direct and not late for direct, late in past.values())
            slots = 2 if origin and item['size'] <= 16384 else 1
            full = active >= slots or sum(not d for d, _ in past.values()) >= (4 if origin else 1)
            options = []
            for peer, _, _, carries, online in stations:
                if peer in path or (host, mid, peer) in skipped:
                    continue
                if (host, mid, peer) in uncertain:
                    options.append((-1, peer, past[peer][0]))
                    continue
                if peer in past:
                    continue
                hops = hints.get((peer, tag))
                if hops == 0:
                    options.append((0, peer, True))
                    continue
                if full or not carries or len(path) >= 6 or used[peer] >= scores.limit(peer):
                    continue
                if online and scores.office(peer, tag) >= MIN_SCORE:
                    rank = 1
                elif hops is not None:
                    if hops >= distance:
                        continue
                    rank = 2
                elif origin and not active and now - item['proof']['started'] >= AGE[1]:
                    rank = 3
                else:
                    continue
                options.append((rank, peer, False))
            if not options:
                continue
            first = min(rank for rank, _, _ in options)
            for rank, peer, direct in options:
                if rank != first:
                    continue
                choices[peer].append((item['serial'], direct))
                if rank <= 1:
                    deliveries[peer] += 1
                else:
                    weights[peer] += 0.25 + scores.office(peer, tag)
                if rank > 0:
                    used[peer] += 1
        if choices:
            peer, channel, *_ = min(stations, key=lambda s: (-deliveries[s[0]], -weights[s[0]], -s[2], s[0]))
            return Visit(peer, *channel, now + SESSION, batch=tuple(choices[peer]))

    def waiting(self, now):
        offices = self.store.offices
        rows = self.store._rows("""select serial,data from dispatch where kind in ('origin','relay','carry')
                            and state='ready' and expires>? and retry<=?""", now, now)
        items = []
        for serial, raw in rows:
            item = json.loads(raw)
            if item['kind'] == 'carry':
                if not item.get('open') or (not self.gateway.carry and item['domain'] != self.host):
                    continue
                proof = item['proof']
                raw = decode(proof['credential'])
                if Credential.parse(raw).domain in offices.keys:
                    try:
                        offices.verify(raw, proof['started'], SEND)
                    except BAD:
                        continue
            elif not self.gateway.use_carriers:
                continue
            item = self.store._load(item)
            air = decode(item['air'])
            items.append(dict(item, serial=serial, size=len(air), priority=radio_message(air).priority or 0))
        return sorted(items, key=lambda m: (-m['priority'], m['size']))

    def stage_local(self, db, record):
        if not record.get('messages') or 'gateway_session' not in record or self.gateway.reachable(self.host):
            return
        proof = {k: record[k] for k in ('credential', 'statement', 'signature', 'started')}
        proof.update(path=[self.me], session=record['gateway_session'])
        if Credential.parse(decode(proof['credential'])).domain != self.host:
            return
        for m in record['messages']:
            msg = radio_message(decode(m['air']))
            for host in {lowercase(a).rpartition('@')[2] for a in msg.recipients} - {self.host}:
                if to := targets(msg, host):
                    self.store._stage(db, 'origin', host, dict(m, kind='origin', open=True, domain=host,
                                      to=to, proof=proof), proof['started'] + LIFETIME)

    def unsettled(self, db, item):
        if item['kind'] == 'carry' and not item.get('open'):
            return item
        host = item['domain']
        if db.execute("""select 1 from skipped where host=? and id=? and peer='' and expires>?
                       union all select 1 from delivered where host=? and id=? and at>?""",
                      (host, item['id'], self.store._now(), host, item['id'], self.store._now() - LIFETIME)).fetchone():
            return
        pending = set(item.get('to') or targets(radio_message(decode(item['air'])), host))
        require(pending, Code.REFUSED_BY_POLICY)
        for token, in db.execute('select receipt from token where host=? and id=? and checked and expires>?',
                                 (host, item['id'], self.store._now())):
            data = parse(decode(token.split('.')[1]))
            pending.difference_update(data['to'], data.get('unknown', []))
        if pending:
            return dict(item, to=sorted(pending))

    @staticmethod
    def connect(db, host, mid, peer, started):
        db.execute('insert or ignore into adjacent values(?,?,?,?)', (host, mid, peer, started + LIFETIME))

    def reserve(self, item, peer, direct):
        # The final acknowledgement can be lost after the other end has stored a copy.
        with self.store._change() as db:
            host, mid = item['domain'], item['id']
            self.connect(db, host, mid, peer, item['proof']['started'])
            db.execute('insert or ignore into handout(host,id,peer,at,direct,reported) values(?,?,?,?,?,?)',
                       (host, mid, peer, self.store._now(), direct, item['kind'] == 'carry'))

    def rejected(self, item, peer):
        with self.store._change() as db:
            db.execute('delete from handout where host=? and id=? and peer=? and not confirmed',
                       (item['domain'], item['id'], peer))

    def gave(self, item, peer):
        host, mid = item['domain'], item['id']
        with self.store._change() as db:
            self.connect(db, host, mid, peer, item['proof']['started'])
            if not db.execute('update handout set confirmed=1 where host=? and id=? and peer=?',
                              (host, mid, peer)).rowcount:
                db.execute('insert or replace into skipped values(?,?,?,?)',
                           (host, mid, peer, item['proof']['started'] + LIFETIME))
                return
            db.execute("update dispatch set last=? where serial=?", (peer, item['serial']))
            if not db.execute('select 1 from dispatch where target=? and id=?', (host, mid)).fetchone():
                db.execute('update handout set settled=1 where host=? and id=?', (host, mid))

    def pending(self, peer, offers=()):
        rows = self.store._rows('''select t.id,t.host,t.receipt from token t join adjacent a using(host,id)
                where a.peer=? and t.expires>? and not exists
                (select 1 from returned r where r.receipt=t.receipt and r.peer=a.peer) order by t.checked desc,t.rowid''', peer, self.store._now())
        result = {token: mid for mid, host, token in rows}
        for host, mid in offers:
            for token, in self.store._rows('select receipt from token where host=? and id=? and expires>?',
                                            host, mid, self.store._now()):
                result[token] = mid
        return result

    def send(self, session, peer, limit, offers=()):
        from .forwarding import send_receipts
        sent = self.pending(peer, offers)
        from hfmodem.radiopost.wire import Pdu
        session.return_peer, session.returned = peer, []
        for token, mid in sent.items():
            send_receipts(session, {mid: token}, limit)
        # A route needs at most eight CBOR bytes. Leave room for the map and array headers.
        extra = session.extra_routes
        count = (limit - 16) // 8
        for i in range(0, len(extra), count):
            session._send(Pdu.RECEIPT, routes=extra[i:i + count])

    def sent(self, session):
        if getattr(session, 'returned', None) and not session.failure:
            with self.store._change() as db:
                db.executemany('insert or ignore into returned values(?,?)', session.returned)

    def receive(self, token, *, peer=None):
        now = self.store._now()
        try:
            host, mid, accepted, unknown, path, checked = receipt_data(token, self.store.offices, now)
            with self.store._change() as db:
                rows = db.execute("""select serial,data from dispatch where target=? and id=?
                                   and kind in ('relay','origin','carry') and expires>?""", (host, mid, now)).fetchall()
                if not rows:
                    if peer:
                        db.execute("""insert or ignore into returned select receipt,? from token
                                   where receipt=? and host=? and id=?""", (peer, token, host, mid))
                    return
                item = json.loads(rows[0][1])
                pending = set(item.get('to') or targets(radio_message(decode(self.store._load(item)['air'])), host))
                require(pending & (accepted | unknown))
                expires = item['proof']['started'] + LIFETIME
                require(expires > now)
                if checked:
                    db.execute('delete from token where host=? and id=? and not checked', (host, mid))
                else:
                    held = db.execute('select bringer,receipt from token where host=? and id=? and not checked',
                                      (host, mid)).fetchall()
                    if any(t == token for _, t in held):
                        if peer:
                            db.execute('insert or ignore into returned values(?,?)', (token, peer))
                        return
                    if len(held) >= UNCHECKED_LIMIT or any(p == (peer or '') for p, _ in held):
                        return
                db.execute('insert or replace into token values(?,?,?,?,?,?)',
                           (host, mid, token, expires, checked, peer or ''))
                db.execute('''delete from token where rowid in (select rowid from token where host=?
                           order by checked desc, expires desc, rowid desc limit -1 offset 4096)''', (host,))
                if peer:
                    db.execute('insert or ignore into returned values(?,?)', (token, peer))
                if not checked:
                    return
                from hfmodem.mailroom.room import office_delivery
                office_delivery(db, mid, host, pending & accepted, token, now)
                self.timeouts(db, now)
                for via, state in db.execute('''select peer,expired from handout
                        where host=? and id=? and not direct and not settled''', (host, mid)):
                    if via in path:
                        record(db, now, via, host, 1, int(state != TIMEOUT_COUNTED))
                db.execute('update handout set settled=1 where host=? and id=?', (host, mid))
                left = pending - accepted - unknown
                if item['kind'] != 'carry':
                    report = dict(id=mid, to=sorted(pending & accepted), unknown=sorted(pending & unknown),
                                  receipt=token)
                    db.execute("""insert into dispatch(kind,id,data,expires,state)
                               values('result',?,?,?,'accepted')""", (mid, dump(report), now + LIFETIME))
                for serial, _ in rows:
                    if left:
                        db.execute("update dispatch set data=json_set(data,'$.to',json(?)) where serial=?",
                                   (dump(sorted(left)), serial))
                    else:
                        db.execute('delete from dispatch where serial=?', (serial,))
                if left:
                    return
                db.execute('insert or replace into delivered values(?,?,?,?)', (host, mid, token, now))
                db.execute('''delete from delivered where rowid in (select rowid from delivered where host=?
                           order by rowid desc limit -1 offset 4096)''', (host,))
                return mid
        except BAD:
            return

    def recheck(self):
        known = self.store.offices.keys
        for host, token in self.store._rows('select host,receipt from token where not checked and expires>?',
                                            self.store._now()):
            if host in known:
                self.receive(token)
                with self.store._change() as db:
                    db.execute('delete from token where receipt=? and not checked', (token,))

    def decline(self, host, mid, distances):
        ident = id_text(mid)
        if self.store._rows("""select 1 from dispatch where target=? and id=? and expires>?
                            union all select 1 from delivered where host=? and id=? and at>?""",
                            host, ident, self.store._now(), host, ident, self.store._now() - LIFETIME):
            return Code.ALREADY_HAVE
        if self.store._rows("select 1 from skipped where host=? and id=? and peer='' and expires>?",
                            host, ident, self.store._now()):
            return Code.REFUSED_BY_POLICY
        if host == self.host:
            return
        if not self.gateway.carry:
            return Code.REFUSED_BY_POLICY
        tag = office_tag(host)
        now = self.store._now()
        ours = self.distances(now, self.hints(now)).get(tag, (5,))[0]
        if self.gateway.reachable(host):
            return
        if tag == office_tag(self.host):
            return Code.REFUSED_BY_POLICY
        if self.online():
            return
        if tag in distances and ours >= distances[tag]:
            return Code.REFUSED_BY_POLICY

    def learn_keys(self, offices):
        for host, info in offices.items():
            if host in self.pins:
                continue
            domain(host)
            with self.store._change() as db:
                db.execute('delete from office_key where domain=?', (host,))
                db.execute('delete from revoked where domain=?', (host,))
                for key in info['keys']:
                    db.execute('insert into office_key values(?,?,?,?)',
                               (host, decode(key['public'], 32), key.get('not_before'), key.get('not_after')))
                for serial in info.get('serials', ()):
                    db.execute('insert into revoked values(?,?,null)', (host, number(serial)))
                for kid in info.get('kids', ()):
                    db.execute('insert into revoked values(?,null,?)', (host, bytes.fromhex(kid)))
                db.execute('insert or replace into directory values(?,?,?)',
                           (host, dump(info), self.store._now()))

    def discover(self, host):
        from . import network
        resolver = self.gateway.settings.get('resolver')
        if not resolver or host in self.pins or host in self.store.links():
            return
        now = self.store._now()
        if now < self.lookups.get(host, 0):
            return
        self.lookups[host] = now + 900
        try:
            api, keys, _ = network.lookup(resolver, domain(host))
            if keys and api:
                info = network.documents(api, keys)
                if host in info.get('info', {}).get('domains', ()):
                    self.learn_keys({host: dict(api=api, keys=info['keys'], kids=info.get('kids', []),
                                                serials=info.get('serials', []))})
                    self.lookups[host] = now + 21600
        except network.FAILED:
            return

    def deliver(self, office, host, record, item):
        from .forwarding import submit
        from hfmodem.radiopost.errors import RadioPostError
        origin = Credential.parse(decode(record['credential'])).domain
        receipts = {}
        proof = record
        if record['path'][-1] == self.me and len(record['path']) > 1:
            proof = dict(record, path=record['path'][:-1])
        try:
            submit(office, origin, proof, [item], receipts, carried=True, unlisted=True)
        except RadioPostError as error:
            if error.code not in (Code.UNKNOWN_POST_OFFICE, Code.BUSY, Code.TIMEOUT, Code.INTERNAL,
                                  Code.POST_OFFICE_UNREACHABLE, Code.QUOTA_EXCEEDED) and not receipts:
                if host == self.host:
                    with self.store._change() as db:
                        db.execute("delete from dispatch where kind='carry' and target=? and id=?", (host, item['id']))
                    raise
                return
        token = receipts.get(item['id'])
        if token:
            self.receive(token)
            return token

    def maintain(self):
        from .gateway import Gateway
        now = self.store._now()
        if now >= self.next_expiry:
            self.expire(now)
            self.next_expiry = now + 60
        self.delivery_due = {k: t for k, t in self.delivery_due.items() if t > now}
        self.lookups = {k: t for k, t in self.lookups.items() if t > now}
        for item in self.waiting(now):
            host, proof = item['domain'], item['proof']
            self.discover(host)
            if item['kind'] == 'carry':
                issuer = Credential.parse(decode(proof['credential'])).domain
                if issuer not in self.store.offices.keys:
                    self.discover(issuer)
            elif item['kind'] != 'origin':
                continue
            office = self.gateway.offices.get(host)
            if not office:
                row = self.store._rows('select data from directory where host=?', host)
                if row and (api := json.loads(row[0][0]).get('api')):
                    office = Gateway(self.store, settings=dict(api=api, domain=host))
            if office and now >= self.delivery_due.get(item['serial'], 0):
                self.delivery_due[item['serial']] = now + 60
                self.deliver(office, host, proof, item)
        self.recheck()
        rows = self.store._rows('select host,id,peer,at from handout where confirmed and not reported limit 64')
        if rows:
            self.gateway.ask('POST', 'copies/relayed', dict(delivered=[], handouts=[
                dict(domain=h, id=i, peer=p, at=t) for h, i, p, t in rows]))
            with self.store._change() as db:
                db.executemany('update handout set reported=1 where host=? and id=? and peer=? and at=?', rows)

    def status(self):
        now = self.store._now()
        scores = self.scores(now)
        out = dict(self.store._rows('''select peer,count(*) from handout where not direct and not settled
                                    and not expired and at>? group by peer''', now - DAY))
        neighbours = {p: dict(heard=stamp, signal=signal, **json.loads(data or '{}'))
                      for p, stamp, signal, data in self.store._rows(
                          'select peer,heard,signal,service from neighbour where heard>?', now - FRESH)}
        for peer in sorted(neighbours.keys() | scores.carriers.keys()):
            _, tried = scores.carriers.get(peer, (0, 0))
            yield dict(neighbour=peer, general_score=f'{scores.general(peer):.1%}', weighted_copies=round(tried, 2),
                       copies_out=out.get(peer, 0), copy_limit=scores.limit(peer), **neighbours.get(peer, {}))
        names = {office_tag(host): host for host, in self.store._rows('select distinct host from handout')}
        routes = {(p, tag): (hops, stamp) for tag, hops, stamp, p, _ in self.hints(now)}
        for peer, tag in sorted(routes.keys() | scores.offices.keys()):
            _, tried = scores.offices.get((peer, tag), (0, 0))
            score = scores.office(peer, tag)
            row = dict(via=peer, office_score=f'{score:.1%}', weighted_copies=round(tried, 2))
            if tag in names:
                row['office'] = names[tag]
            if (peer, tag) in routes:
                hops, stamp = routes[peer, tag]
                row.update(route=f'O{tag:05X}', hops=hops, age_s=now - stamp, use_route=score >= MIN_SCORE)
            else:
                row.update(office_tag=f'O{tag:05X}', route=None)
            yield row
        for host, mid, peer, at in self.store._rows('select host,id,peer,at from handout where not settled'):
            yield dict(office=host, id=mid, carrier=peer, age_s=now-at)
        for peer, mid in self.store._rows('''select peer,id from adjacent join token using(host,id)
                where not exists(select 1 from returned r where r.peer=adjacent.peer and r.receipt=token.receipt)'''):
            yield dict(receipt=mid, waiting_for=peer)


def age_class(seconds):
    return sum(seconds >= boundary for boundary in AGE[1:])
