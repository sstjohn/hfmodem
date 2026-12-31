# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Credentials, applications and RP-5 account authority."""
import hmac
import json
import re
import secrets

from hfmodem.core import cbor
from hfmodem.radiopost.errors import Code, RadioPostError
from hfmodem.radiopost.identity import Credential, GATEWAY, verifies, lowercase
from .common import (DAY, address, array, call, decode, digest, dump, encode, number,
                     require, unique)

MAX_PENDING = 1000
PER_DEVICE = 3


def bounded(value, limit=4096):
    require(len(value) <= (limit * 4 + 2) // 3, Code.TOO_LARGE)
    return decode(value)


def operator(tx, cred):
    return (tx.local(cred.address) and not cred.flags & GATEWAY
            and cred.operator in tx.config['operators'])


def challenge(tx):
    require(tx.one('select count(*) from nonces')[0] < 4096, Code.BUSY)
    nonce = secrets.token_bytes(32)
    expires = tx.now + 300
    tx.sql('insert into nonces values(?,?)', nonce, expires)
    return dict(nonce=encode(nonce), expires=expires)


def login_credential(tx, raw):
    trust = tx.trust()
    try:
        return trust.verify(raw, tx.now), False
    except RadioPostError as e:
        if e.code not in (Code.CREDENTIAL_EXPIRED, Code.CREDENTIAL_REVOKED):
            raise
        cred = Credential.parse(raw)
        if not (tx.local(cred.address) and tx.now < cred.expires + 30 * DAY and tx.one(
                'select 1 from credentials where serial=? and raw=? and revoked=0', cred.serial, raw)):
            raise
        if e.code == Code.CREDENTIAL_REVOKED:
            trust.revoked_kids.clear()
        return trust.verify(raw, min(cred.expires - 1, tx.now)), True


def login(tx, body):
    nonce = decode(body['nonce'])
    require(tx.one('select 1 from nonces where nonce=? and expires>?', nonce, tx.now), Code.NOT_AUTHORIZED, 401)
    raw = bounded(body['credential'])
    cred, renewal = login_credential(tx, raw)
    require(verifies(cred.device, decode(body['signature']), b'RadioPost-api-login-v1\0' + nonce + tx.api.encode()),
            Code.SIGNATURE_INVALID)
    tx.lock()
    require(tx.sql('delete from nonces where nonce=?', nonce).rowcount, Code.NOT_AUTHORIZED, 401)
    if cred.flags & GATEWAY:
        if tx.config['gateways'] == 'listed':
            require(tx.local(cred.address) and tx.one('select 1 from gateways where call=?', cred.operator),
                    Code.NOT_AUTHORIZED)
        if tx.local(cred.address):
            seen(tx, cred.operator)
    token = 'tok_' + secrets.token_urlsafe(32)
    expires = tx.now + 3600
    if tx.now < cred.expires:
        expires = min(expires, cred.expires)
    tx.sql('insert into tokens values(?,?,?,?)', digest(token.encode()), raw, expires, renewal)
    result = dict(token=token, expires=expires, address=cred.address, operator=cred.operator, flags=cred.flags)
    if renewal:
        result['renew_only'] = True
    elif operator(tx, cred):
        result['office'] = True
    return result


def authorize(tx, auth, renewing):
    scheme, _, token = auth.partition(' ')
    row = tx.one('select * from tokens where hash=? and expires>?', digest(token.encode()), tx.now)
    require(scheme.lower() == 'bearer' and row, Code.NOT_AUTHORIZED, 401)
    cred, restricted = login_credential(tx, row['raw'])
    require(not restricted or row['renewal'] and renewing, Code.CREDENTIAL_REVOKED)
    return cred


def seen(tx, gateway):
    tx.sql('update gateways set seen=? where call=?', tx.now // 60 * 60, gateway)


def grant(tx, body):
    parts = cbor.decode_canonical(bounded(body['grant'], 8192))
    require(type(parts) is list and len(parts) == 2)
    g, signature = parts
    require(type(g) is dict and list(g) == [1, 2, 3, 4, 5] and number(g[1]) == 1
            and type(g[2]) is bytes and type(g[3]) is bytes and len(g[3]) == 16
            and type(g[5]) is str and type(signature) is bytes and len(signature) == 64)
    expires = number(g[4])
    require(tx.config['grants'], Code.REFUSED_BY_POLICY)
    require(len(g[2]) <= 4096, Code.TOO_LARGE)
    cred = tx.trust().verify(g[2], tx.now)
    require(tx.local(cred.address) and not cred.flags & GATEWAY and g[5] == tx.api, Code.NOT_AUTHORIZED)
    require(verifies(cred.device, signature, b'RadioPost-device-grant-v1\0' + cbor.encode(g)), Code.SIGNATURE_INVALID)
    require(tx.now < expires <= tx.now + 3600 and not tx.one('select 1 from grants where id=?', g[3])
            and lowercase(body.get('address', cred.address)) == cred.address
            and body.get('operator', cred.operator) == cred.operator, Code.NOT_AUTHORIZED)
    return cred, g[3], expires


def enroll(tx, body):
    require(('grant' in body) != ('code' in body))
    device, signature = decode(body['device'], 32), decode(body['signature'])
    if 'grant' in body:
        cred, ident, expires = grant(tx, body)
        proof = body['grant']
        fields = dict(addr=cred.address, operator=cred.operator, flags=cred.flags, granted=cred.serial)
    else:
        proof = body['code']
        row = tx.one('select * from codes where code=? and address=? and operator=?',
                     proof, lowercase(body['address']), call(body['operator']))
        require(row, Code.NOT_AUTHORIZED)
        fields = dict(addr=row['address'], operator=row['operator'], flags=row['flags'], name=row['name'])
    require(verifies(device, signature, b'RadioPost-api-enroll-v1\0' + (proof + tx.api).encode()),
            Code.SIGNATURE_INVALID)
    tx.lock()
    if 'grant' in body:
        tx.sql('insert into grants values(?,?)', ident, expires)
    else:
        require(tx.sql('delete from codes where code=?', proof).rowcount, Code.NOT_AUTHORIZED)
    return dict(credential=tx.issue(device=device, **fields))


def rights(body):
    bits = {'send': 1, 'receive': 2, 'role': 4}
    flags = array(body.get('flags', ['send', 'receive']))
    return sum(bits[name] for name in set(flags))


def protect(tx, op):
    require(op not in tx.config['operators'], Code.REFUSED_BY_POLICY, operates=op)


def is_list(tx, addr):
    return tx.one('select 1 from lists where address=?', addr)


def make_code(tx, body, actor=None, days=7):
    addr, op = address(body['address'], account=True), call(body['operator'])
    require(op == body['operator'])
    name, flags = body.get('name', ''), rights(body)
    require(type(name) is str and not any(c in name for c in '\r\n') and tx.local(addr) and type(body.get('operates', False)) is bool)
    require(not is_list(tx, addr), Code.ALREADY_HAVE)
    expires = tx.now + days * DAY
    extra = {}
    if op in tx.config['operators']:
        if not (body.get('operates') or actor and (actor.address, actor.operator) == (addr, op)):
            protect(tx, op)
        extra['operates'] = True
    digits = ''.join(secrets.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(8))
    code = digits[:4] + '-' + digits[4:]
    tx.sql('insert or ignore into accounts(address,name) values(?,?)', addr, name)
    tx.sql('insert into codes values(?,?,?,?,?,?)', code, addr, op, flags, name, expires)
    return dict(code=code, address=addr, operator=op, flags=flags, expires=expires, **extra)


def radio_code(tx, addr, op, device, tag):
    data = b'RadioPost-apply-code-v1\0' + device + f'{addr}\n{op}'.encode()
    for row in tx.sql('select * from codes where address=? and operator=?', addr, op):
        if hmac.compare_digest(hmac.digest(row['code'].encode(), data, 'sha256')[:16], tag):
            tx.sql('delete from codes where code=?', row['code'])
            # RP-5 §6.11 spends a heard code even if the signature fails.
            tx.commit()
            tx.lock()
            return row
    raise RadioPostError(Code.NOT_AUTHORIZED)


def apply(tx, body, gateway=None):
    addr, op = address(body['address'], account=True), body['operator']
    require(addr == body['address'] and re.fullmatch('[A-Z0-9]{1,10}', op))
    device, signature = decode(body['device'], 32), decode(body['signature'], 64)
    data = dict(application='ap_' + secrets.token_urlsafe(16), status='pending', address=addr,
                operator=op, device=body['device'], received=tx.now, expires=tx.now + 30 * DAY)
    tagged = gateway and 'tag' in body
    if gateway:
        require('contact' not in body)
        data.update(by_radio=gateway, **{'as': call(body['as'])})
        signed = b'RadioPost-apply-radio-v1\0' + f'{addr}\n{op}\n{gateway}'.encode()
    else:
        data.update(contact=address(body['contact']))
        signed = b'RadioPost-api-apply-v1\0' + f'{addr}\n{op}\n{tx.api}'.encode()
    if tagged:
        row = radio_code(tx, addr, op, device, decode(body['tag'], 16))
        data.update(name=row['name'])
    else:
        name = body['name']
        require(type(name) is str and 1 <= len(name) <= 64 and name.isprintable())
        data.update(name=name)
        require(tx.config['applications'] and tx.local(addr), Code.REFUSED_BY_POLICY)
        protect(tx, op)
        require(not (tx.account(addr) or is_list(tx, addr) or tx.one(
            "select 1 from applications where address=? and status='pending' and expires>?", addr, tx.now)), Code.ALREADY_HAVE)
    require(verifies(device, signature, signed), Code.SIGNATURE_INVALID)
    tx.lock()
    credential = None
    if not tagged and not tx.config.get('automatic'):
        total, same = tx.one('''select count(*),count(case when json_extract(data,'$.device')=? then 1 end)
                                from applications where status='pending' ''', body['device'])
        require(total < MAX_PENDING and same < PER_DEVICE, Code.BUSY)
    else:
        flags = row['flags'] if tagged else 3
        credential = tx.issue(addr, op, device, flags, data['name'])
        data.pop('expires')
        data.update(status='approved', decided=tx.now, flags=flags)
    tx.sql('insert into applications values(?,?,?,?,?,?)', data['application'], addr, data['status'],
           dump(data), credential, tx.now + 30 * DAY)
    return application(tx, data['application'])


def application(tx, ident):
    row = tx.one('select * from applications where id=? and expires>?', ident, tx.now)
    require(row, Code.UNKNOWN_MESSAGE)
    app = json.loads(row['data'])
    result = {k: app[k] for k in ('application', 'status', 'expires', 'text') if k in app}
    if row['credential']:
        result['credential'] = row['credential']
    return result


def decide(tx, ident, body):
    row = tx.one('select * from applications where id=?', ident)
    require(row, Code.UNKNOWN_MESSAGE)
    data = json.loads(row['data'])
    addr, op = data['address'], data['operator']
    require(data['status'] == 'pending' and not tx.account(addr) and not is_list(tx, addr), Code.ALREADY_HAVE)
    decision = body['decision']
    require(decision in ('approve', 'postcard', 'decline'))
    data.pop('expires')
    data.update(decided=tx.now)
    credential = None
    if decision == 'decline':
        require(type(body['text']) is str)
        data.update(status='declined', text=body['text'])
    else:
        protect(tx, op)
        if decision == 'approve':
            data.update(status='approved', flags=rights(body))
            credential = tx.issue(addr, op, decode(data['device'], 32), data['flags'], data['name'])
        else:
            code = make_code(tx, data, days=30)
            data.update(status='postcard', code=code['code'], code_expires=code['expires'])
    tx.sql('update applications set data=?,credential=?,status=?,expires=? where id=?',
           dump(data), credential, data['status'], tx.now + 30 * DAY, ident)
    return data


def account_info(tx, row):
    addr = row['address']
    result = dict(address=addr, waiting=tx.room.one(
        'select count(*) from mail where address=? and picked is null', addr)[0], credentials=[])
    if row['name']:
        result['name'] = row['name']
    if trustees := json.loads(row['trustees']):
        result['trustees'] = trustees
    for r in tx.sql('select * from credentials where address=? and expires>? order by serial', addr, tx.now):
        item = dict(serial=r['serial'], operator=r['operator'], device=encode(r['device']), flags=r['flags'],
                    expires=r['expires'], revoked=bool(r['revoked']))
        if r['granted']:
            item['granted_by'] = r['granted']
        result['credentials'].append(item)
    return result


def admin(tx, method, path, body, actor=None):
    match method, path:
        case 'GET', ['status']:
            return {t: tx.one(f'select count(*) from {t}' + (" where status='pending'" if t == 'applications' else ''))[0]
                    for t in ('accounts', 'applications', 'codes', 'sessions')}
        case 'GET', ['accounts']:
            return dict(accounts=[account_info(tx, row) for row in tx.sql('select * from accounts order by address')])
        case 'GET', ['applications']:
            return dict(applications=[json.loads(r[0]) for r in tx.sql('select data from applications order by rowid')])
        case 'POST', ['applications', ident]:
            return decide(tx, ident, body)
        case 'POST', ['codes']:
            return make_code(tx, body, actor)
        case 'POST', ['revoke']:
            device = decode(body['device'], 32)
            tx.sql('insert or ignore into blocked values(?)', device)
            return dict(revoked=tx.revoke('device=?', device))
    raise RadioPostError(Code.UNKNOWN_MESSAGE)


def settings(tx, addr, body):
    result = {}
    for key in ('accept_on_send', 'radio_skips_read'):
        if key in body:
            require(type(body[key]) is bool)
            result[key] = body[key]
    for key in ('auto_bytes', 'attach_bytes'):
        if key in body:
            result[key] = number(body[key])
    if 'usual_gateways' in body:
        result['usual_gateways'] = unique(call(c) for c in array(body['usual_gateways']))
    tx.dirty = True
    tx.sql('update accounts set settings=? where address=?', dump(result), addr)


def accepts(tx, addr, body, *, sent=False):
    row = tx.account(addr)
    entries = json.loads(row['entries'])
    if sent and not json.loads(row['settings']).get('accept_on_send', True):
        return
    for item in array(body.get('add', [])):
        value = address(item, entry=not sent)
        if value not in entries and not (sent and '@' + value.split('@')[1] in entries):
            entries.append(value)
    for item in array(body.get('remove', [])):
        value = address(item, entry=True)
        if value in entries:
            entries.remove(value)
    tx.sql('update accounts set entries=? where address=?', dump(entries), addr)
    if sent:
        tx.checkpoint(addr)
    return dict(entries=entries)
