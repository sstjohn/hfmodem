# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Proofs carried by MIME, authenticated Internet submissions and radio links."""
import json
import re

from hfmodem.core import cbor
from hfmodem.radiopost.errors import Code, RadioPostError
from hfmodem.radiopost.identity import SEND, key_id, lowercase
from hfmodem.radiopost.message import id_bytes, open_air
from . import mail
from .common import (BAD, DAY, MAX_AIR, QUEUE_BYTES, QUEUE_ITEMS, address, array, call, decode, digest,
                     domain, dump, encode, fault, jws, number, require, verify_jws)


def placement(key, item, gateway):
    protected = cbor.encode({1: -19, 4: key_id(key.public)})
    data = cbor.encode({1: 1, 2: item['address'], 3: item['serial'], 4: id_bytes(item['id']),
                        5: gateway, 6: item['expires']})
    signature = key.sign(cbor.encode(['Signature1', protected, b'RadioPost-placement-v1', data]))
    return cbor.encode([protected, {}, data, signature])


def forwards(tx, via, items):
    placing = False
    for route in tx.config['routes']:
        if route['via'] != via:
            continue
        placing = True
        for name in route['users_at']:
            poll = tx.room.one('select polled from polls where gateway=?', name)
            if not poll or poll[0] is None or tx.now - poll[0] < 900:
                continue
            for row in tx.room.sql('''select p.name,p.data from placed p where p.gateway=? and exists
                               (select 1 from events e where e.gateway=p.gateway and e.data=p.data)''', name):
                item = json.loads(row['data'])
                if item['kind'] != 'copy' or item['expires'] <= tx.now:
                    continue
                if name not in json.loads(tx.account(item['address'])['settings']).get('usual_gateways', []):
                    continue
                items['forward/' + name + '/' + row['name']] = dict(
                    item, kind='forward', gateway=name, placement=encode(placement(tx.key(), item, name)))
    return placing


def links(tx, body=None):
    configured = tx.config.setdefault('links', {})
    if body is not None:
        if 'remove' in body:
            host = domain(body['remove'])
            configured.pop(host, None)
        else:
            host = domain(body['domain'])
            gateway, partner = call(body['gateway']), call(body['partner'])
            require(host != tx.domain and tx.one('select 1 from peers where domain=?', host))
            require(gateway != partner and tx.one('select 1 from gateways where call=?', gateway))
            window = {k: number(body[k]) for k in ('dial_hz', 'every_s', 'at_s', 'length_s')}
            require(window['dial_hz'] and window['at_s'] < window['every_s']
                    and 1 <= window['length_s'] <= window['every_s'])
            configured[host] = dict(domain=host, gateway=gateway, partner=partner, **window)
        tx.room.sql('delete from relays where domain=?', host)
        tx.save()
        tx.dirty = True
    for name in {link['gateway'] for link in configured.values()}:
        linked(tx, name, {})
    placed = []
    records = []
    for host, link in configured.items():
        count = 0
        for row in tx.room.sql('select id,min(placed),group_concat(recipient) from relays where domain=? group by id', host):
            targets = row[2].split(',')
            placed.append(dict(domain=host, gateway=link['gateway'], partner=link['partner'],
                               id=row[0], placed=row[1], to=targets))
            count += len(targets)
        records.append(dict(link, waiting=count))
    return dict(radio_links=records, relayed=placed)


def linked(tx, name, items):
    placing = False
    for host, link in tx.config.get('links', {}).items():
        if name != link['gateway']:
            continue
        row = tx.one('select data from peers where domain=?', host)
        if not row:
            continue
        peer = json.loads(row[0])
        placing = True
        items['link/' + host] = dict(kind='link', domain=host, partner=link['partner'],
                                     window={k: link[k] for k in ('dial_hz', 'every_s', 'at_s', 'length_s')},
                                     fingerprints=peer.get('fingerprints', []),
                                     partner_keys=[k['public'] for k in peer['keys']],
                                     keys=[encode(r['public']) for r in tx.current()], domains=[tx.domain])
        remaining = QUEUE_BYTES
        for r in tx.room.sql('''select o.id,group_concat(o.recipient),s.air,s.proof,s.message from outgoing o join sent s on s.id=o.id
                           where o.queued<=? and o.queued>? and o.retry>=0 and o.raw is null and s.proof!='null'
                           and o.peer=? group by o.id order by min(o.rowid) limit ?''',
                        tx.now - 900, tx.now - 7 * DAY, host, QUEUE_ITEMS):
            msg = open_air(r['air'])
            targets = [a for a in r[1].split(',') if msg.addressed_to(a)]
            if not targets:
                continue
            item = dict(kind='relay', domain=host, partner=link['partner'], id=r['id'], air=encode(r['air']),
                        proof=json.loads(r['proof']), to=targets)
            remaining -= len(dump(item))
            if remaining < 0:
                break
            item['air'] = r['message']
            for addr in targets:
                tx.room.sql('insert or ignore into relays values(?,?,?,?)', r['id'], addr, host, tx.now)
            items['relay/' + host + '/' + r['id']] = item
    return placing


def outbound(tx, name, active):
    tx.room.sql("""create table if not exists offered(id text,host text,expires integer,
                primary key(id,host))""")
    items = []
    remaining = QUEUE_BYTES
    for mid, host, targets, air, proof, queued in tx.room.sql("""
            select o.id,o.peer,group_concat(o.recipient),s.air,s.proof,min(o.queued)
            from outgoing o join sent s using(id)
            where o.peer is not null and o.peer!=? and o.retry>=0 and o.raw is null and s.proof!='null'
            group by o.id,o.peer order by min(o.rowid)""", tx.domain):
        record = json.loads(proof)
        if record['path'][-1] != name:
            continue
        if host in tx.config.get('links', {}) or host in tx.config.get('blocked', ()):
            continue
        expires = record['started'] + 7 * DAY
        tx.room.sql('insert or ignore into offered values(?,?,?)', mid, host, expires)
        active.append(dict(id=mid, domain=host))
        if queued > tx.now - 900 or expires <= tx.now:
            continue
        item = dict(kind='origin', id=mid, domain=host, air=encode(air), to=targets.split(','),
                    proof=record, expires=expires, open=True)
        size = len(dump(item))
        if size <= remaining and len(items) < QUEUE_ITEMS:
            items.append(item)
            remaining -= size
    return items


def expire_offers(tx):
    from .transport import finish
    if not tx.room.one("select 1 from sqlite_master where name='offered'"):
        return
    for row in tx.room.sql("""select o.* from outgoing o join offered f on o.id=f.id and o.peer=f.host
                           where f.expires<=? and o.retry>=0""", tx.now).fetchall():
        finish(tx, row, 'Delivery expired after seven days.', 'rp')
    tx.room.sql('delete from offered where expires<=?', tx.now)


def assigned(tx, cred, host, proof):
    link = tx.config.get('links', {}).get(host)
    return (link and link['gateway'] == cred.operator) or json.loads(proof)['path'][-1] == cred.operator


def complete(tx, cred, body):
    from .transport import finish
    require(tx.local(cred.address), Code.NOT_AUTHORIZED)
    for event in array(body.get('handouts', [])):
        ident, host = event['id'], domain(event['domain'])
        row = tx.room.one('select proof from sent where id=?', ident)
        require(row and assigned(tx, cred, host, row[0]), Code.NOT_AUTHORIZED)
        tx.room.sql("""create table if not exists carriers(id text,host text,peer text,at integer,
                    primary key(id,host,peer))""")
        tx.room.sql('insert or ignore into carriers values(?,?,?,?)',
                    ident, host, call(event['peer']), number(event['at']))
    for item in array(body['delivered']):
        unknown = set(array(item.get('unknown', [])))
        if 'receipt' in item:
            from .carriage import receipt_data
            host, mid, to, missing, _, checked = receipt_data(item['receipt'], tx.trust(), tx.now)
            require(mid == item['id'] and set(array(item['to'])) <= to and unknown <= missing, Code.NOT_AUTHORIZED)
        for addr in array(item['to']) + list(unknown):
            if 'receipt' in item:
                row = tx.room.one('select o.*,s.proof from outgoing o join sent s using(id) where id=? and recipient=?',
                                  item['id'], address(addr))
                if row and row['peer'] == host and assigned(tx, cred, host, row['proof']):
                    if checked and addr in to:
                        from hfmodem.mailroom.room import office_delivery
                        office_delivery(tx.room.db, mid, host, {addr}, item['receipt'], tx.now)
                    finish(tx, row, 'Unknown recipient at the destination office.' if addr in unknown else None, 'rp')
                continue
            link = tx.config.get('links', {}).get(address(addr).split('@')[1])
            if link and link['gateway'] == cred.operator:
                row = tx.room.one('''select o.* from outgoing o join relays using(id,recipient)
                                where id=? and recipient=?''', item['id'], addr)
                if row:
                    finish(tx, row, 'Unknown recipient at the destination office.' if addr in unknown else None, 'rp')


def mime(tx, email, addr):
    for item in email.walk():
        if item.get_content_type() != 'application/radiopost-message':
            continue
        try:
            data = cbor.decode_canonical(item.get_payload(decode=True))
            proof = mail.Proof(dict(credential=encode(data[2]), statement=encode(data[3]), signature=encode(data[4])))
            proof.verify(tx, number(data[5]), SEND)
            proof.check(data[5], proof.gateway, exact=True)
            msg = open_air(data[1])
            if msg.id in proof.ids and lowercase(msg.sender) == proof.addr and msg.addressed_to(addr) and addr not in msg.email_targets:
                return msg
        except BAD:
            continue


def keep_keys(tx, host, offered):
    row = tx.one('select data from peers where domain=?', host)
    require(row, Code.UNKNOWN_POST_OFFICE)
    peer = json.loads(row[0])
    held = [k['public'] for k in peer['keys']]
    fingerprints = {v.replace('-', '').replace(' ', '').lower() for v in peer.get('fingerprints', [])}
    for value in array(offered):
        raw = decode(value, 32)
        if value in held or not fingerprints or peer.get('stopped'):
            continue
        if digest(raw)[:8].hex() in fingerprints:
            peer['keys'].append(dict(public=value, kid=key_id(raw).hex()))
            held.append(value)
        else:
            peer['rejected'] = True
    tx.sql('update peers set data=? where domain=?', dump(peer), host)
    return held


def authenticate(tx, auth, raw):
    trust = tx.trust()
    for host, keys in trust.keys.items():
        if host == tx.domain:
            continue
        public = [k.public for kid, k in keys.items() if k.valid_at(tx.now)
                  and kid not in trust.revoked_kids.get(host, ())]
        try:
            data = verify_jws(auth, public)
        except RadioPostError:
            continue
        require(data['sha256'] == digest(raw).hex(), Code.SIGNATURE_INVALID)
        require(abs(number(data['time']) - tx.now) <= 600, Code.TIME_SKEW)
        return host
    raise RadioPostError(Code.SIGNATURE_INVALID)


def defer(tx, cred, host, item, ident, started):
    tx.sql("""create table if not exists awaiting_key(domain text,id text,gateway text,item text,expires integer,
           primary key(domain,id,gateway))""")
    tx.sql('delete from awaiting_key where expires<=?', tx.now)
    size, = tx.one('select coalesce(sum(length(item)),0) from awaiting_key')
    raw = dump(item)
    if size + len(raw) > QUEUE_BYTES:
        return False
    tx.sql('insert or ignore into awaiting_key values(?,?,?,?,?)',
           host, ident, cred.operator, raw, started + 7 * DAY)
    tx.sql('update discovered set checked=0 where domain=? and checked<?', host, tx.now - 900)
    return True


def reconsider(tx, cred):
    if not tx.one("select 1 from sqlite_master where name='awaiting_key'"):
        return []
    tx.sql('delete from awaiting_key where expires<=?', tx.now)
    receipts = []
    for host, mid, raw in tx.sql('select domain,id,item from awaiting_key where gateway=? order by rowid limit 64',
                                cred.operator).fetchall():
        body = dict(domain=host, carried=True, unlisted=True, messages=[json.loads(raw)])
        result, = relayed(tx, body, cred, retry=True)['results']
        if result.get('code') == Code.UNKNOWN_POST_OFFICE:
            tx.sql("""update awaiting_key set rowid=(select max(rowid)+1 from awaiting_key)
                   where domain=? and id=? and gateway=?""", host, mid, cred.operator)
            continue
        if result.get('receipt'):
            receipts.append(result['receipt'])
        tx.sql('delete from awaiting_key where domain=? and id=? and gateway=?', host, mid, cred.operator)
    return receipts


def relayed(tx, body, cred=None, signer=None, *, retry=False):
    response = dict(results=[])
    partner = None
    carried = bool(cred and body.get('carried') is True)
    unlisted = carried and body.get('unlisted') is True
    require(not carried or 'domain' in body)
    if cred:
        require(tx.local(cred.address) or unlisted, Code.NOT_AUTHORIZED)
        if 'domain' in body:
            host = domain(body['domain'])
            link = tx.config.get('links', {}).get(host)
            if not unlisted:
                require(link and link['gateway'] == cred.operator, Code.NOT_AUTHORIZED)
                partner = link['partner']
            if not unlisted or tx.local(cred.address) and tx.one('select 1 from peers where domain=?', host):
                response['partner_keys'] = keep_keys(tx, host, body.get('keys', []))
    for item in array(body['messages']):
        result = dict(id=item.get('id', ''))
        try:
            with mail.atomic(tx):
                data = item['proof']
                proof = mail.Proof(data)
                started = number(data['started'])
                if unlisted:
                    require(started <= tx.now + 600 and tx.now < started + 7 * DAY, Code.REFUSED_BY_POLICY)
                    require(domain(body['domain']) == proof.addr.split('@')[1], Code.NOT_AUTHORIZED)
                    require(body['domain'] not in tx.config.get('blocked', ()), Code.REFUSED_BY_POLICY)
                    tx.meet(body['domain'])
                proof.verify(tx, started, SEND if proof.ids else 0, discover=unlisted)
                require(not signer or signer == proof.cred.domain, Code.NOT_AUTHORIZED)
                if partner:
                    require(proof.cred.domain == host, Code.NOT_AUTHORIZED)
                proof.check(started, proof.gateway, exact=True)
                path = [call(c) for c in array(data['path'])]
                require(re.fullmatch('[0-9a-fA-F]{16}', data['session']))
                direct = unlisted and path == [cred.operator] and cred.domain == proof.cred.domain
                require(1 <= len(path) <= 8 and len(set(path)) == len(path) and path[0] == proof.gateway
                        and (not partner or (partner in path if carried else path[-1] == partner))
                        and (not cred or direct or cred.operator not in path), Code.REFUSED_BY_POLICY)
                air = decode(item['air'])
                require(len(air) <= MAX_AIR, Code.TOO_LARGE)
                msg = open_air(air)
                result['id'] = msg.id
                require(msg.id in proof.ids and lowercase(msg.sender) == proof.addr, Code.NOT_AUTHORIZED)
                targets, unknown = [], []
                email = msg.email_targets
                for addr in dict.fromkeys(lowercase(a) for a in msg.recipients):
                    if tx.local(addr) and addr not in email:
                        (targets if tx.account(addr) else unknown).append(address(addr))
                if not targets and not unknown:
                    raise RadioPostError(Code.REFUSED_BY_POLICY, 'for no account here')
                taken = False
                for addr in targets:
                    mid = f'<{msg.id}@{proof.cred.domain}>'
                    if mail.deliver(tx, addr, msg, air=air, mid=mid, proven=True):
                        from .outbound import make
                        raw = make(tx, msg.air(), data)
                        mail.enqueue(tx, msg, addr, raw=raw, email=True)
                        taken = True
                result['status'] = 'accepted' if taken else 'duplicate'
                signed = carried or (partner and body.get('receipts') is True
                                     and (bool(unknown) or len(body['messages']) > 1))
                if unknown and (signed or signer):
                    result['unknown'] = unknown
                if signed:
                    result['receipt'] = jws(tx.key(), dict(kind='RadioPost-delivered-v1', domain=tx.domain,
                        id=msg.id, to=targets, unknown=unknown, path=path if direct else path + [cred.operator], at=tx.now))
                if not targets:
                    raise RadioPostError(Code.REFUSED_BY_POLICY, 'for no account here')
        except BAD as error:
            try:
                result['id'] = open_air(decode(item['air'])).id
            except BAD:
                pass
            if (unlisted and not retry and result['id'] and getattr(error, 'code', None) == Code.UNKNOWN_POST_OFFICE
                    and not defer(tx, cred, host, item, result['id'], started)):
                error = RadioPostError(Code.QUOTA_EXCEEDED)
            text = getattr(error, 'text', '') or ("its sender's proof does not cover it here"
                                                  if 'proof' in item else 'no proof of its sender')
            result.update(status='refused', text=text, **fault(error))
        response['results'].append(result)
    return response


def leases(tx):
    tx.room.sql('delete from transmitting where until<=?', tx.now)


def reserve(tx, ident, recipient, route, duration):
    leases(tx)
    return tx.room.sql('insert or ignore into transmitting values(?,?,?,?)',
                  ident, recipient, route, tx.now + duration).rowcount


def claim(tx, cred, body):
    require(tx.local(cred.address), Code.NOT_AUTHORIZED)
    ready = []
    leases(tx)
    for item in array(body['messages']):
        targets = []
        for addr in array(item['to']):
            link = tx.config.get('links', {}).get(address(addr).split('@')[1])
            require(link and link['gateway'] == cred.operator, Code.NOT_AUTHORIZED)
            if 'until' in item:
                wait = 900 if item.get('awaiting_receipt') is True else 0
                tx.room.sql('''update transmitting set until=min(until,?)
                          where route='radio' and id=? and recipient=? and until=?''',
                       tx.now + wait, item['id'], addr, number(item['until']))
                continue
            if tx.room.one('''select 1 from relays join outgoing using(id,recipient)
                         where id=? and recipient=? and retry>=0''', item['id'], addr) and reserve(
                             tx, item['id'], addr, 'radio', 3600):
                targets.append(addr)
        if targets:
            ready.append(dict(id=item['id'], to=targets))
    return dict(messages=ready, until=tx.now + 3600)
