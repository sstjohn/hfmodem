# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Lists and trustee-managed role mailboxes."""
import json

from hfmodem.radiopost.errors import Code, RadioPostError
from .accounts import account_info, make_code, protect
from .common import DAY, address, array, call, dump, require, unique


def trustees(tx, addr, body):
    addr = address(addr)
    require(tx.account(addr), Code.UNKNOWN_MESSAGE)
    people = array(body['trustees'])
    require(len(people) <= 20)
    names = unique(address(a) for a in people)
    require(addr not in names and all(tx.local(a) for a in names))
    tx.sql('update accounts set trustees=? where address=?', dump(names), addr)
    return dict(address=addr, trustees=names)


def roles(tx, actor, method, path, body):
    if not path and method == 'GET':
        boxes = []
        for row in tx.sql('select * from accounts order by address'):
            if actor in json.loads(row['trustees']):
                entry = account_info(tx, row)
                entry.pop('waiting')
                entry['codes'] = [dict(r) for r in tx.sql(
                    'select operator,expires from codes where address=? order by rowid', row['address'])]
                boxes.append(entry)
        return dict(roles=boxes)
    require(method == 'POST' and len(path) == 2 and path[1] in ('codes', 'revoke'), Code.UNKNOWN_MESSAGE)
    addr = address(path[0])
    row = tx.account(addr)
    names = json.loads(row['trustees']) if row else []
    require(names, Code.UNKNOWN_MESSAGE)
    require(actor in names, Code.NOT_AUTHORIZED)
    op = call(body['operator'])
    protect(tx, op)
    if path[1] == 'codes':
        return make_code(tx, dict(address=addr, operator=op, flags=['send', 'receive', 'role']))
    tx.sql('delete from codes where address=? and operator=?', addr, op)
    return dict(revoked=tx.revoke('address=? and operator=?', addr, op))


def load_list(tx, addr):
    row = tx.one('select data from lists where address=?', addr)
    return json.loads(row[0]) if row else None


def validate(addr, body):
    require(type(body['name']) is str and not any(c in body['name'] for c in '\r\n'))
    data = dict(address=addr, name=body['name'])
    for field in ('owners', 'senders', 'members', 'gateways'):
        normal = call if field == 'gateways' else address
        data[field] = unique(normal(v) for v in array(body[field]))
        require(len(data[field]) <= (1000 if field == 'members' else 100), Code.TOO_LARGE)
    require(data['owners'])
    return data


def view(group, actor):
    if actor is None:
        return group
    rights = [name for name in ('owner', 'sender', 'member') if actor in group[name + 's']]
    if rights == ['member']:
        return dict(address=group['address'], name=group['name'], roles=rights)
    if rights:
        return dict(group, roles=rights)


def lists(tx, actor, method, path, body):
    tx.dirty = method != 'GET'
    if not path and method == 'GET':
        return dict(lists=[v for r in tx.sql('select data from lists order by address')
                           if (v := view(json.loads(r[0]), actor))])
    if not path and method == 'POST' and actor is None:
        addr = address(body['address'], account=True)
        require(tx.local(addr))
        data = validate(addr, dict(body, senders=[], members=[], gateways=[]))
        require(not tx.account(addr) and not load_list(tx, addr) and not tx.one(
            'select 1 from codes where address=?', addr), Code.ALREADY_HAVE)
        tx.sql('insert into lists values(?,?)', addr, dump(data))
        return 201, data
    require(path, Code.UNKNOWN_MESSAGE)
    addr = address(path[0])
    group = load_list(tx, addr)
    require(group, Code.UNKNOWN_MESSAGE)
    if method == 'GET' and path[1:] == ['messages']:
        require(actor in group['owners'] + group['senders'], Code.NOT_AUTHORIZED)
        return dict(messages=history(tx, addr))
    require(len(path) == 1, Code.UNKNOWN_MESSAGE)
    if method == 'DELETE' and actor is None:
        tx.sql('delete from lists where address=?', addr)
        tx.room.sql('delete from history where address=?', addr)
        return
    require(method == 'PUT', Code.UNKNOWN_MESSAGE)
    require(actor is None or actor in group['owners'], Code.NOT_AUTHORIZED)
    data = validate(addr, body)
    tx.sql('update lists set data=? where address=?', dump(data), addr)
    return view(data, actor) or dict(address=addr, name=data['name'], roles=[])


def history(tx, addr):
    result = []
    for r in tx.room.sql('select * from history where address=? and taken>=? order by taken desc, rowid desc',
                    addr, tx.now - 30 * DAY):
        states = []
        for member in json.loads(r['members']):
            row = tx.room.one('select picked from mail where address=? and id=?', member, r['id'])
            item = dict(address=member, state='waiting' if row else 'sent-on')
            if row and row[0] is not None:
                item.update(state='picked', at=row[0])
            states.append(item)
        result.append({'id': r['id'], 'from': r['sender'], 'subject': r['subject'],
                       'taken': r['taken'], 'members': states})
    return result


def expand(tx, sender, targets):
    direct, groups = [], []
    for addr in targets:
        group = load_list(tx, addr)
        if group:
            if sender not in group['senders']:
                raise RadioPostError(Code.NOT_AUTHORIZED, f'only its senders write to {addr}')
            groups.append(group)
        else:
            direct.append(addr)
    members = {}
    for group in groups:
        for addr in group['members']:
            if addr != sender and addr not in direct:
                members.setdefault(addr, group)
    return unique([a for a in direct if not groups or a != sender] + list(members)), groups, members


def record(tx, groups, msg):
    for group in groups:
        members = [m for m in group['members'] if m != address(msg.sender)]
        tx.room.sql('insert or ignore into history values(?,?,?,?,?,?)', group['address'], msg.id, msg.sender,
               msg.subject, tx.now, dump(members))
