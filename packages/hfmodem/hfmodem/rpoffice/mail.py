# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One mailbox and pickup ledger for RP-5 sessions, direct reports and the board."""
from contextlib import contextmanager
import json
import re
import secrets
import zlib

from hfmodem.core import cbor
from hfmodem.mailroom.address import rp_account, wl_address
from hfmodem.mailroom.cross import carried
from hfmodem.mailroom.room import Draft, save_message
from hfmodem.radiopost.errors import Code, RadioPostError, code_name
from hfmodem.radiopost.identity import GATEWAY, RECEIVE, SEND, check_statement, lowercase
from hfmodem.radiopost.message import DEFLATE, HELD, Message, id_bytes, id_text, open_air
from . import groups
from .accounts import accepts, bounded
from .common import (BAD, DAY, MAX_AIR, MAX_EMAIL, address, array, call, decode, digest, dump, encode, fault, number,
                     require, unique)


@contextmanager
def atomic(tx):
    for store in (tx, tx.room):
        store.sql('savepoint item')
    try:
        yield
    except Exception:
        for store in (tx, tx.room):
            store.sql('rollback to item')
        raise
    finally:
        for store in (tx, tx.room):
            store.sql('release item')


def store_message(db, msg, air, now, *, third=False, proven=False, door='office'):
    sender = wl_address(msg.sender) if third else rp_account(msg.sender)
    proof = 'office' if proven and not third and not carried(msg.body) else 'none'
    parent = db.execute("select id from message where form='rp' and native=?",
                        (msg.reply_to.hex(),)).fetchone() if msg.reply_to else None
    draft = Draft('rp', msg.content_id.hex(), air, sender, proof, msg.subject, msg.date, (),
                  answers=parent[0] if parent else None, files=len(msg.files or ()))
    ident, _ = save_message(db, draft, now, door)
    if door == 'office':
        db.execute("update message set via_door='office' where id=? and via_door='gateway'", (ident,))
    return ident


def mailbox(db, ident, addr, now, *, expires=None, third=False):
    box = rp_account(addr)
    route = 'third-party' if third else 'rp'
    return db.execute("""insert into copy(message,role,net,name,office,box,state,route,changed,expires)
        values(?,'to',?,?,?,'mailbox','unread',?,?,?)
        on conflict(message,box,net,name,office) do update set
            expires=case when excluded.expires is null then null else max(expires,excluded.expires) end
        returning id""", (ident, *box, route, now, expires)).fetchone()[0]


def deliver(tx, addr, message, *, air=None, picked=False, third=False, mid=None, original=None, proven=False):
    if tx.room.one('select 1 from mailbox where address=? and id=?', addr, message.id):
        return None
    serial = tx.account(addr)['serial'] + 1
    tx.sql('update accounts set serial=? where address=?', serial, addr)
    tx.checkpoint(addr)
    air = air or message.air()
    ident = store_message(tx.room.db, message, air, tx.now, third=third, proven=proven)
    copy = mailbox(tx.room.db, ident, addr, tx.now, third=third)
    size = tx.room.one('select size from message where id=?', ident)[0]
    listing = {'serial': serial, 'id': message.id, 'from': message.sender, 'subject': message.subject,
               'size': size, 'priority': message.priority or 0, 'held': bool((message.flags or 0) & HELD),
               'third_party': bool(third)}
    report = tx.room.one('select proof from submission where id=?', message.id)
    if report and (proof := json.loads(report[0])) and proof['path']:
        picked |= bool(tx.room.sql("""delete from local_pickups where owner=? and id=? and expires>?
                               and gateway=? and started>=?""", addr, message.id, tx.now,
                               proof['path'][0], proof['started']).rowcount)
    source = None
    if original is not None:
        source = digest(original)
        tx.room.sql('insert or ignore into originals values(?,?,?)', source, tx.now, original)
    tx.room.sql('insert into mailbox values(?,?,?,?,?,?,?,?,?)', addr, serial, message.id, copy,
                tx.now, third, mid, source, dump(listing))
    if picked:
        pickup(tx, addr, [serial])
    tx.dirty = True
    return serial


def pickup(tx, addr, serials, *, started=None):
    tx.dirty = True
    for serial in array(serials):
        require(tx.room.sql("""update copy set changed=case when state='read' then changed else ? end,
            state='read' where id=(select copy from mailbox where address=? and serial=? and received<=?)""",
            tx.now, addr, number(serial), tx.now if started is None else started).rowcount, Code.UNKNOWN_MESSAGE)


def entry(row):
    return json.loads(row['listing'])


def waiting(tx, addr):
    rows = tx.room.sql('select listing from mail where address=? and picked is null order by serial', addr)
    return sorted(map(entry, rows), key=lambda e: -e['priority'])


def enqueue(tx, msg, target, *, peer=None, raw=None, email=False):
    box = wl_address(target) if email else rp_account(target)
    role = 'cc' if target in (msg.cc or ()) else 'to'
    ident = tx.room.one("select id from message where form='rp' and native=?", msg.content_id.hex())[0]
    copy = tx.room.sql("""insert into copy(message,role,net,name,office,box,state,route,changed)
        values(?,?,?,?,?,'dispatch','waiting',?,?) on conflict do nothing returning id""",
        ident, role, *box, 'smtp' if email else 'office', tx.now).fetchone()
    if copy:
        tx.room.sql('insert into outgoing(id,recipient,queued,peer,raw,copy) values(?,?,?,?,?,?)',
                    msg.id, target, tx.now, peer, raw, copy[0])


def send(tx, msg, proof=None, skip=None, air=None):
    sender = address(msg.sender)
    targets = unique(address(a) for a in msg.recipients)
    if tx.room.one('select 1 from submission where id=?', msg.id):
        return None
    email = msg.email_targets
    recipients, lists, _ = groups.expand(tx, sender, [a for a in targets if a not in email])
    air = air or msg.air()
    require(len(air) <= MAX_AIR, Code.TOO_LARGE)
    ident = store_message(tx.room.db, msg, air, tx.now, proven=bool(proof))
    groups.record(tx, lists, msg)
    mid = f'<{msg.id}@{tx.domain}>'
    tx.room.sql('insert into submission values(?,?,?,?,?)', msg.id, ident, dump(proof), tx.now, mid)
    accepts(tx, sender, dict(add=targets), sent=True)
    sent_on = []
    for target in unique(recipients + [a for a in targets if a in email]):
        if target in email:
            enqueue(tx, msg, target, email=True)
        else:
            tx.meet(target.rpartition('@')[2])
            if target == skip:
                continue
            if tx.account(target):
                deliver(tx, target, msg, air=air, mid=mid, proven=bool(proof))
            peer = target.rpartition('@')[2] if proof and target in targets else None
            enqueue(tx, msg, target, peer=peer)
        sent_on.append(target)
    return sent_on


class Proof:
    def __init__(self, obj):
        self.raw = bounded(obj['credential'])
        self.signed = bounded(obj['statement'], MAX_AIR)
        self.signature = bounded(obj['signature'], 64)
        fields = cbor.decode_canonical(self.signed)
        require(type(fields) is dict and all(type(fields[i]) is str for i in (1, 2, 3)))
        self.addr, self.op, self.gateway = lowercase(fields[1]), fields[2], fields[3]
        self.ids = []
        for value in array(fields[6]):
            require(type(value) is bytes and len(value) == 12)
            self.ids.append(id_text(value))
        self.challenge = 7 in fields
        self.nonce = fields[7 if self.challenge else 5]
        require(type(self.nonce) is bytes and len(self.nonce) == (16 if self.challenge else 8))
        if self.challenge:
            require(4 not in fields and 5 not in fields)
        else:
            self.time = number(fields[4])

    def verify(self, tx, started, need, *, discover=False):
        offices = tx.trust()
        if discover and tx.config.get('discover'):
            from hfmodem.radiopost.identity import OfficeKey
            host = self.addr.split('@')[1]
            row = tx.one('select data from discovered where domain=? and data is not null', host)
            if row and host not in offices.keys and not tx.one('select 1 from peers where domain=?', host):
                peer = json.loads(row[0])
                if peer.get('verified'):
                    for key in peer['keys']:
                        offices.trust(host, OfficeKey(decode(key['public'], 32), key.get('not_before'), key.get('not_after')))
                    offices.revoked_kids[host] = {bytes.fromhex(k) for k in peer.get('kids', [])}
                    offices.revoked_serials[host] = peer.get('serials', [])
        self.cred = offices.verify(self.raw, started, need)
        require(not self.cred.flags & GATEWAY, Code.NOT_AUTHORIZED)

    def check(self, started, peer, *, exact=False, nonce=None):
        check_statement(self.signed, self.signature, self.cred, peer, exact=exact)
        if nonce is not None:
            require(not self.challenge and self.nonce == nonce, Code.SIGNATURE_INVALID)
        elif not self.challenge:
            require(abs(self.time - started) <= 600, Code.TIME_SKEW)


def radio_message(air):
    if not air or air[0] != DEFLATE:
        return open_air(air)
    limit = 4 * MAX_AIR
    stream = zlib.decompressobj(-15)
    try:
        raw = stream.decompress(air[1:], limit + 1)
    except zlib.error:
        raise RadioPostError(Code.MALFORMED) from None
    require(len(raw) <= limit, Code.TOO_LARGE)
    require(stream.eof and not stream.unused_data)
    return Message.decode(raw)


def unpack(value):
    if isinstance(value, Exception):
        raise value
    if isinstance(value, tuple):
        return value
    air = bounded(value, MAX_AIR)
    return air, radio_message(air)


def prepare(path, body):
    match path:
        case ['sessions', _, 'messages'] | ['relayed']:
            batches = [body.get('messages', [])]
        case ['reports'] | ['direct']:
            fields = ['messages'] if path == ['reports'] else ['sent', 'received']
            batches = (s.get(k, []) for s in array(body['sessions']) if type(s) is dict for k in fields)
        case _:
            return
    remaining = MAX_EMAIL
    count = 0
    for items in batches:
        if type(items) is not list:
            continue
        count += len(items)
        require(count <= 1000, Code.TOO_LARGE)
        for item in items:
            require(type(item) is dict)
            try:
                air, msg = unpack(item['air'])
            except BAD as error:
                if path == ['relayed']:
                    if getattr(error, 'code', None) == Code.TOO_LARGE:
                        raise
                else:
                    item['air'] = error.with_traceback(None)
                continue
            remaining -= len(msg.canonical)
            require(remaining >= 0, Code.TOO_LARGE)
            if path != ['relayed']:
                item['air'] = air, msg


def messages(tx, items, proof, *, record=None, skip=None, receiving=None):
    results = []
    for item in array(items):
        ident = item.get('id')
        result = dict(id=ident, status='accepted')
        try:
            with atomic(tx):
                require(ident in proof.ids, Code.NOT_AUTHORIZED)
                air, msg = unpack(item['air'])
                require(msg.id == ident)
                require(lowercase(msg.sender) == proof.addr, Code.NOT_AUTHORIZED)
                if receiving:
                    if not msg.addressed_to(receiving) or receiving in msg.email_targets:
                        raise RadioPostError(Code.NOT_AUTHORIZED, 'not addressed to this user')
                    serial = deliver(tx, receiving, msg, air=air, picked=True, proven=True)
                    if serial is None:
                        result['status'] = 'duplicate'
                    else:
                        result['serial'] = serial
                else:
                    targets = send(tx, msg, record, skip, air)
                    if targets is None:
                        result['status'] = 'duplicate'
                    elif skip:
                        result['sent_on'] = targets
        except BAD as e:
            reason = fault(e)
            detail = getattr(e, 'text', '')
            if reason['code'] == Code.TOO_LARGE:
                detail = 'Message too large.'
            elif record and not detail:
                detail = ('the air form is not this message' if reason['code'] == Code.MALFORMED
                          else "not from the statement's address" if ident in proof.ids
                          else "not in the session's statement")
            if not detail and reason['code'] == Code.NOT_AUTHORIZED:
                detail = ("not the other station's, signed" if receiving else "not this user's, in its statement")
            result.update(status='refused', text=detail or reason['name'], **reason)
        results.append(result)
    return results


def gateway_proof(tx, body, gateway, *, offline=False):
    started = number(body['started'])
    path = [call(v) for v in array(body.get('path', [gateway]))] if offline else [gateway]
    require(1 <= len(path) <= 8 and len(set(path)) == len(path) and path[-1] == gateway, Code.NOT_AUTHORIZED)
    proof = Proof(body)
    proof.verify(tx, started, SEND if proof.ids else 0)
    require(tx.local(proof.addr) and tx.account(proof.addr), Code.NOT_AUTHORIZED)
    proof.check(started, path[0], exact=True)
    require(re.fullmatch('[0-9a-fA-F]{16}', body['gateway_session']))
    record = {key: body[key] for key in ('credential', 'statement', 'signature', 'started')}
    record.update(session=body['gateway_session'], path=path)
    return proof, record


def start(tx, gateway, body):
    proof, record = gateway_proof(tx, body, gateway.operator)
    require(abs(tx.now - record['started']) <= 600, Code.TIME_SKEW)
    require(tx.sql('insert or ignore into replay values(?,?,?)', proof.addr, proof.nonce, tx.now + 1200).rowcount,
            Code.SIGNATURE_INVALID if proof.challenge else Code.TIME_SKEW)
    ident, expires = 's_' + secrets.token_urlsafe(18), tx.now + 3600
    listing = waiting(tx, proof.addr) if proof.cred.flags & RECEIVE else []
    tx.sql('insert into sessions values(?,?,?,?,?,?)', ident, gateway.address, gateway.device,
           dump(record), dump(listing), expires)
    result = dict(session=ident, expires=expires, waiting=listing, more=0, accept=[], decline=[])
    for mid in proof.ids:
        if tx.room.one('select 1 from sent where id=?', mid):
            result['decline'].append(dict(id=mid, code=14, name=code_name(14)))
        else:
            result['accept'].append(dict(id=mid, offset=0))
    if body.get('renew') is True:
        result['credential'] = tx.renew(proof.cred)
    return result


def session(tx, gateway, method, ident, path, query, body):
    row = tx.one('select * from sessions where id=? and gateway=? and device=?',
                 ident, gateway.address, gateway.device)
    require(row, Code.UNKNOWN_MESSAGE)
    record, listing = json.loads(row['proof']), json.loads(row['waiting'])
    require(record['path'][0] == gateway.operator, Code.UNKNOWN_MESSAGE)
    proof = Proof(record)
    proof.verify(tx, tx.now, 0)
    serials = [r['serial'] for r in listing]
    match method, path:
        case 'DELETE', []:
            tx.sql('delete from sessions where id=?', ident)
        case 'GET', ['waiting']:
            after, limit = number(int(query.get('after', 0))), number(int(query.get('limit', 100)))
            require(not after or after in serials, Code.UNKNOWN_MESSAGE)
            page = listing[serials.index(after) + 1:] if after else listing
            return dict(waiting=page[:limit], more=max(0, len(page) - limit))
        case 'GET', ['messages', number_text]:
            serial = number(int(number_text))
            require(serial in serials, Code.UNKNOWN_MESSAGE)
            msg = tx.room.one('select * from mail where address=? and serial=?', proof.addr, serial)
            return dict(serial=serial, id=msg['id'], air=encode(msg['air']))
        case 'POST', ['pickups']:
            require(all(number(n) in serials for n in array(body['serials'])), Code.UNKNOWN_MESSAGE)
            pickup(tx, proof.addr, body['serials'])
        case 'POST', ['messages']:
            return dict(results=messages(tx, body['messages'], proof, record=record))
        case 'POST', ['files']:
            require(proof.cred.flags & RECEIVE, Code.NOT_AUTHORIZED)
            requested_files(tx, proof.addr, body['files'])
        case _:
            raise RadioPostError(Code.UNKNOWN_MESSAGE)


def report(tx, gateway, body):
    proof, record = gateway_proof(tx, body, gateway, offline=True)
    if body.get('local_pickups'):
        from .gateways import refresh
        if tx.dirty:
            refresh(tx)
        tx.room.sql('delete from local_pickups where expires<=?', tx.now)
    if body.get('pickups') or body.get('local_pickups'):
        require(proof.cred.flags & RECEIVE, Code.NOT_AUTHORIZED)
        pickup(tx, proof.addr, body.get('pickups', []), started=record['started'])
        for mid in array(body.get('local_pickups', [])):
            id_bytes(mid)
            if not tx.room.sql('''update copy set changed=case when state='read' then changed else ? end,
                          state='read' where id=(select copy from mail where address=? and id=? and
                          (received<=? or exists(select 1 from sent where id=mail.id
                           and json_extract(proof,'$.started')<=? and json_extract(proof,'$.path[0]')=?)))''',
                          tx.now, proof.addr, mid, record['started'], record['started'], record['path'][0]).rowcount:
                tx.room.sql('insert or replace into local_pickups values(?,?,?,?,?)', proof.addr, mid,
                       tx.now + 30 * DAY, record['path'][0], record['started'])
                require(tx.room.one('select count(*) from local_pickups where owner=?', proof.addr)[0] <= 4096,
                        Code.QUOTA_EXCEEDED)
    return dict(results=messages(tx, body.get('messages', []), proof, record=record))


def direct(tx, addr, body):
    started = number(body['started'])
    mine, theirs = Proof(body['mine']), Proof(body['theirs'])
    require(body['role'] in ('caller', 'called'))
    caller, called = (mine, theirs) if body['role'] == 'caller' else (theirs, mine)
    nonce = decode(body['nonce'], 8) if caller.challenge else caller.nonce
    sent, received = array(body['sent']), array(body['received'])
    mine.verify(tx, started, (SEND if sent else 0) | (RECEIVE if received else 0))
    theirs.verify(tx, started, SEND if received else 0)
    require(tx.local(addr) and mine.cred.address == addr, Code.NOT_AUTHORIZED)
    caller.check(started, called.op)
    called.check(started, caller.op, nonce=nonce)
    return dict(results=messages(tx, sent, mine, skip=theirs.addr)
                + messages(tx, received, theirs, receiving=addr))


def reports(tx, who, body, handler):
    results = []
    for part in array(body['sessions']):
        try:
            with atomic(tx):
                results.append(handler(tx, who, part))
        except BAD as e:
            if getattr(e, 'code', None) == Code.UNKNOWN_POST_OFFICE:
                tx.meet(e.text)
            results.append(fault(e))
    return dict(sessions=results)


def requested_files(tx, addr, files):
    require(array(files))
    groups = {}
    for item in files:
        serial, ref = number(item['serial']), decode(item['ref'])
        groups.setdefault(serial, {})[ref] = None
    for serial, refs in groups.items():
        row = tx.room.one('select * from mail where address=? and serial=?', addr, serial)
        require(row, Code.UNKNOWN_MESSAGE)
        parent = open_air(row['air'])
        held = {f[4]: f for f in parent.held or []}

        def compose(parts):
            return Message.compose('postmaster@' + tx.domain, [addr], 'Attachments: ' + parent.subject,
                                   ''.join(f'{name}, {len(data)} bytes\n' for name, _, data in parts),
                                   files=parts, priority=parent.priority, date=tx.now, reply_to=parent.content_id)

        parts = []
        for ref in refs:
            require(ref in held, Code.UNKNOWN_MESSAGE)
            f = held[ref]
            require(not f.get(5), Code.TOO_LARGE)
            saved = tx.room.one('select data from files where address=? and serial=? and ref=?', addr, serial, ref)
            require(saved, Code.UNKNOWN_MESSAGE)
            part = (f[1], f[2], saved[0])
            if parts and len(compose(parts + [part]).air()) > MAX_AIR:
                deliver(tx, addr, compose(parts), third=row['third_party'])
                parts = []
            parts.append(part)
            require(len(compose(parts).air()) <= MAX_AIR, Code.TOO_LARGE)
        deliver(tx, addr, compose(parts), third=row['third_party'])
