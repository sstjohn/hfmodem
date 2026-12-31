# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Gateway registrations, signed public documents and durable copy cursors."""
import json
import re

from hfmodem.radiopost.errors import Code, RadioPostError
from hfmodem.radiopost.identity import GATEWAY, SEND, base_call, verifies
from . import relay
from .accounts import seen
from .common import DAY, MAX_AIR, MAX_EMAIL, array, call, decode, dump, encode, number, require, unique
from .mail import entry


def public(tx, name):
    data = dict(issued=tx.now)
    if name == 'info':
        data = dict(version=1, domains=[tx.domain], operator=tx.config['operators'][0],
                    contact='postmaster@' + tx.domain, updated=tx.config['updated'],
                    keys=[dict(kid=r['kid'], public=encode(r['public']), not_before=r['since'],
                               not_after=r['until']) for r in tx.current()],
                    limits=dict(max_air_bytes=MAX_AIR, max_email_bytes=MAX_EMAIL),
                    gateways=tx.config['gateways'], mail={}, device_grants=tx.config['grants'])
        if tx.config['applications']:
            data['applications'] = 'open'
            if tx.config.get('automatic'):
                data['approval'] = 'automatic'
    elif name == 'revocations':
        trust = tx.trust()
        data.update(next=tx.now + 21600, serials=sorted(trust.revoked_serials[tx.domain]),
                    kids=sorted(k.hex() for k in trust.revoked_kids[tx.domain]))
    elif name == 'routes':
        data['routes'] = tx.config['routes']
    elif name == 'post-offices':
        data['post_offices'] = [dict(domain=host, api=p['api'], keys=p['keys'])
                                for host, raw in tx.sql('select * from peers')
                                if (p := json.loads(raw)).get('api') and p['keys']]
    elif name == 'gateways':
        records = []
        for row in tx.sql('select * from gateways order by call'):
            record = json.loads(row['data'])
            if row['seen'] is not None:
                record['seen'] = row['seen']
            records.append(record)
        data['gateways'] = records
    elif name == 'gateways/status':
        data['status'] = [dict(callsign=r['call'], seen=r['seen'], reported=r['reported'],
                               report=json.loads(r['report']))
                          for r in tx.sql('select * from gateways where report is not null order by call')]
    else:
        raise RadioPostError(Code.UNKNOWN_MESSAGE)
    return data


def register(tx, actor, body, name=None):
    if name is not None:
        name = call(name)
        row = tx.one('select data from gateways where call=?', name)
        require(row, Code.UNKNOWN_MESSAGE)
    record = body['record']
    station = call(record['callsign'])
    require(name is None or station == name)
    old = tx.one('select data from gateways where call=?', station)
    require(actor.operator == call(record['operator']) and (
        not old or actor.operator == json.loads(old[0])['operator']), Code.NOT_AUTHORIZED)
    require(base_call(station) == base_call(actor.operator) or actor.operator in tx.config['operators'],
            Code.NOT_AUTHORIZED)
    for peer, in tx.sql('select data from peers'):
        require(all(g['callsign'] != station for g in json.loads(peer).get('gateways', [])),
                Code.REFUSED_BY_POLICY)
    for channel in array(record.get('channels', [])):
        number(channel['dial_hz'])
        require(type(channel['modem']) is str)
    if 'copies' in record:
        for key in ('users', 'days', 'max_air_bytes'):
            number(record['copies'][key])
    if name is None:
        device = decode(body['device'], 32)
        require(verifies(device, decode(body['signature']), b'RadioPost-api-gateway-v1\0'
                         + (station + tx.api).encode()), Code.SIGNATURE_INVALID)
    record.pop('seen', None)
    record.update(updated=tx.now, callsign=station, operator=actor.operator)
    if not old:
        forget(tx, station)
    tx.sql('''insert into gateways(call,data,registered) values(?,?,?)
              on conflict(call) do update set data=excluded.data''', station, dump(record), tx.now)
    if name is None:
        return dict(credential=tx.issue(actor.address, station, device, SEND | GATEWAY))


def withdraw(tx, name, actor=None):
    station = call(name)
    row = tx.one('select data from gateways where call=?', station)
    require(row, Code.UNKNOWN_MESSAGE)
    require(actor is None or actor.operator == json.loads(row[0])['operator'], Code.NOT_AUTHORIZED)
    tx.sql('delete from gateways where call=?', station)
    tx.dirty = True
    forget(tx, station)
    for host, link in list(tx.config.get('links', {}).items()):
        if link['gateway'] == station:
            relay.links(tx, dict(remove=host))
    return dict(callsign=station, revoked=tx.revoke('operator=? and flags & 8', station))


def status(tx, cred, body):
    name = cred.operator
    row = tx.one('select data from gateways where call=?', name)
    require(row, Code.UNKNOWN_MESSAGE)
    require(tx.local(cred.address), Code.NOT_AUTHORIZED)
    if body is None:
        tx.sql('update gateways set report=null, reported=null where call=?', name)
        return
    require(body['state'] in ('listening', 'session', 'opening', 'stopped'))
    report = dict(state=body['state'])
    known = {(c['dial_hz'], c['modem']) for c in json.loads(row[0]).get('channels', [])}
    channels = []
    for c in array(body.get('channels', [])):
        require(type(c['dial_hz']) is int and type(c['modem']) is str and type(c['up']) is bool)
        key = c['dial_hz'], c['modem']
        if key in known:
            channels.append({k: c[k] for k in ('dial_hz', 'modem', 'up')})
            known.remove(key)
    if channels:
        report['channels'] = channels
    problems = array(body.get('problems', []))
    require(len(problems) <= 16 and all(re.fullmatch('[a-z0-9-]{1,32}', p) for p in problems))
    if problems:
        report['problems'] = unique(problems)
    if 'carried' in body:
        report['carried'] = min(tx.now, number(body['carried'])) // 3600 * 3600
    seen(tx, name)
    tx.sql('update gateways set report=?,reported=? where call=?', dump(report), tx.now // 60 * 60, name)


def directory(tx):
    records = {}
    for row in tx.sql('select * from gateways'):
        records[row['call']] = dict(json.loads(row['data']), registered=row['registered'], domains=[tx.domain])
    local = set(records)
    if tx.config['gateways'] == 'listed':
        return records
    peers = {}
    for host, raw in tx.sql('select * from peers'):
        value = json.loads(raw)
        if value.get('api') and value['keys']:
            peers.setdefault(value['api'], []).append((host, value))
    for entries in peers.values():
        seen_here = set()
        gateways = next((peer['gateways'] for _, peer in entries if 'gateways' in peer), [])
        for record in gateways:
            name = record['callsign']
            if name in local or name in seen_here:
                continue
            seen_here.add(name)
            records[name] = None if name in records else dict(
                record, registered=0, domains=[e[0] for e in entries])
    return {k: v for k, v in records.items() if v}


def target(tx, cred):
    record = directory(tx).get(cred.operator)
    if record and cred.domain in record['domains']:
        return record


def forget(tx, station):
    for table in ('placed', 'events', 'polls'):
        tx.room.sql(f'delete from {table} where gateway=?', station)


def bind(tx, record):
    name, owner = record['callsign'], record['domains'][0]
    row = tx.room.one('select owner from polls where gateway=?', name)
    if row and row[0] != owner:
        forget(tx, name)
    tx.room.sql('insert or ignore into polls(gateway,owner) values(?,?)', name, owner)


def copies(tx, record):
    name = record['callsign']
    limits = record.get('copies', {})
    items = {}
    serving = relay.forwards(tx, name, items)
    if tx.domain in record['domains']:
        serving |= relay.linked(tx, name, items)
    if not limits.get('users'):
        return serving, items
    users = [r[0] for r in tx.sql('select address,settings from accounts order by rowid')
             if name in json.loads(r[1]).get('usual_gateways', [])]
    usual = set(users)
    memberships = {}
    placing = bool(users)
    for r in tx.sql('select data from lists order by address'):
        group = json.loads(r[0])
        named = name in group['gateways']
        placing |= named
        if named or usual.intersection(group['members']):
            items['list/' + group['address']] = dict(kind='list', **{
                k: group[k] for k in ('address', 'members', 'senders')})
        if named:
            for hist in tx.room.sql('select id,members from history where address=?', group['address']):
                for member in json.loads(hist['members']):
                    memberships.setdefault(member, set()).add(hist['id'])
    users = unique(users + list(memberships))
    for addr in users[:limits['users']]:
        for row in tx.room.sql('select id,serial,received,listing,message from mail where address=? and picked is null order by serial', addr):
            if addr not in usual and row['id'] not in memberships[addr]:
                continue
            expires = row['received'] + DAY * limits['days']
            if expires > tx.now and row['received'] >= record['registered']:
                item = entry(row)
                item.pop('held')
                item.update(address=addr, kind='copy', expires=expires)
                if item['size'] <= limits['max_air_bytes']:
                    item['air'] = row['message']
                items[f'{addr}/{row["serial"]}'] = item
    return placing or serving, items


def refresh(tx):
    records = directory(tx)
    for name, in tx.room.sql('select gateway from polls').fetchall():
        if name not in records:
            forget(tx, name)
    for name, record in records.items():
        bind(tx, record)
        _, items = copies(tx, record)
        reconcile(tx, name, items)


def enqueue(tx, name, data):
    tx.room.sql('update polls set seq=seq+1 where gateway=?', name)
    tx.room.sql('insert into events select seq,gateway,? from polls where gateway=?', data, name)


def reconcile(tx, name, items):
    previous = dict(tx.room.sql('select name,data from placed where gateway=? order by rowid', name))
    for key, item in items.items():
        data = dump(item)
        old = previous.pop(key, None)
        if old != data:
            if old and item['kind'] == 'relay':
                tx.room.sql('delete from events where gateway=? and data=?', name, old)
            tx.room.sql('insert or replace into placed values(?,?,?)', name, key, data)
            enqueue(tx, name, data)
    for key, data in previous.items():
        item = json.loads(data)
        if item['kind'] == 'relay':
            tx.room.sql('delete from events where gateway=? and data=?', name, data)
            tx.room.sql('delete from placed where gateway=? and name=?', name, key)
            continue
        if item['kind'] == 'link':
            drop = dict(kind='link', domain=item['domain'], window=None)
        elif item['kind'] == 'list':
            drop = dict(kind='list', address=item['address'], senders=[], members=[])
        else:
            if item['kind'] == 'copy' and item['expires'] > tx.now and tx.room.one(
                    'select 1 from mail where address=? and serial=? and picked is null',
                    item['address'], item['serial']):
                continue
            drop = dict(kind='drop', address=item['address'], serial=item['serial'])
        enqueue(tx, name, dump(drop))
        tx.room.sql('delete from placed where gateway=? and name=?', name, key)


def cursor(value):
    require(re.fullmatch('c_[0-9]+', value))
    return number(int(value[2:]))


def poll(tx, cred, query):
    record = target(tx, cred)
    if not record:
        return dict(cursor='c_0', placing=False, items=[])
    name = cred.operator
    if tx.local(cred.address):
        seen(tx, name)
    bind(tx, record)
    placing, items = copies(tx, record)
    reconcile(tx, name, items)
    ack, seq = tx.room.one('select ack,seq from polls where gateway=?', name)
    after = cursor(query.get('after') or 'c_0')
    after = max(ack, after) if after <= seq else 0
    events = tx.room.sql('select seq,data from events where gateway=? and seq>? order by seq limit 100',
                    name, after).fetchall()
    placing = placing or bool(tx.room.one('select 1 from events where gateway=?', name))
    tx.room.sql('update polls set polled=? where gateway=?', tx.now if placing else None, name)
    extra = {}
    if query.get('claims') == '1' and tx.local(cred.address):
        extra['active'] = [dict(id=item['id'], domain=item['domain']) for item in items.values()
                           if item['kind'] == 'relay']
    if tx.local(cred.address) and query.get('carriers') in ('send', 'receive'):
        extra['receipts'] = relay.reconsider(tx, cred)
        extra['offices'] = {host: {k: peer[k] for k in ('keys', 'serials', 'kids') if k in peer}
                            for host, raw in tx.sql('select * from peers')
                            if (peer := json.loads(raw)).get('keys') and not peer.get('stopped')}
        if query['carriers'] == 'send':
            extra['outbound'] = relay.outbound(tx, name, extra.setdefault('active', []))
    page = []
    for _, data in events:
        item = json.loads(data)
        if 'air' in item:
            item['air'] = encode(tx.room.one('select raw from message where id=?', item['air'])[0])
        page.append(item)
    return dict(cursor=f'c_{events[-1][0] if events else after}', placing=placing, **extra,
                items=page)


def ack(tx, cred, body):
    if target(tx, cred):
        name, seq = cred.operator, cursor(body['cursor'])
        if tx.room.one('select 1 from events where gateway=? and seq=?', name, seq):
            tx.room.sql('delete from events where gateway=? and seq<=?', name, seq)
            tx.room.sql('update polls set ack=? where gateway=?', seq, name)
