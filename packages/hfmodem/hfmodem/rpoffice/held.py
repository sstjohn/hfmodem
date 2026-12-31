# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-5 §6.12 sealed mail, home and holder."""
import json
import secrets

from hfmodem.radiopost.errors import Code
from hfmodem.radiopost.identity import key_id, verifies
from . import outbound
from .common import BAD, DAY, address, decode, digest, domain, dump, encode, number, parse, require

CONTEXT = b'RadioPost-held-copies-v1\0'
ROOM = 50_000_000


def wrap(public, key):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    # RFC 7748 §4.1, Edwards y to Montgomery u.
    p = 2**255 - 19
    y = int.from_bytes(public, 'little') & (2**255 - 1)
    require(y < p and y != 1)
    device = ((1 + y) * pow(1 - y, -1, p) % p).to_bytes(32, 'little')
    ephemeral = X25519PrivateKey.generate()
    fresh = ephemeral.public_key().public_bytes_raw()
    shared = ephemeral.exchange(X25519PublicKey.from_public_bytes(device))
    kek = HKDF(algorithm=hashes.SHA256(), length=32, salt=fresh + device,
               info=b'radiopost sealed file 1').derive(shared)
    nonce = secrets.token_bytes(12)
    header = b'RADIOPOST-BACKUP-2\n' + digest(device)[:8] + fresh + nonce
    return header + ChaCha20Poly1305(kek).encrypt(nonce, key, header)


def seal(raw, devices):
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
    require(1 <= len(devices) <= 32, Code.QUOTA_EXCEEDED)
    key = ChaCha20Poly1305.generate_key()
    header = b'RADIOPOST-DEVICES-1\n' + bytes([len(devices)])
    for public in devices:
        block = wrap(public, key)
        header += len(block).to_bytes(2, 'big') + block
    nonce = secrets.token_bytes(12)
    header += nonce
    return header + ChaCha20Poly1305(key).encrypt(nonce, raw, header)


def choice(tx, user, body=None):
    if body is not None:
        require(type(body['on']) is bool)
        if body['on']:
            tx.sql('insert or ignore into choices(address) values(?)', user)
        else:
            tx.sql('delete from choices where address=?', user)
    row = tx.one('select * from choices where address=?', user)
    host = tx.config.get('holder')
    peer = tx.one('select data from peers where domain=?', host)
    api = json.loads(peer[0]).get('api') if peer else None
    state = 'unavailable' if not api else 'off' if not row else row['state']
    return dict(holder=host, holder_api=api, on=bool(row), state=state, keep_days=7,
                keep_mb=50, asked_at=row['asked'] if row else None)


def fetch(tx, body):
    text = body['request'].encode()
    q, signature = parse(text), decode(body['signature'], 64)
    host, home = domain(q['holder']), domain(q['home'])
    at, room = number(q['at']), number(q['room'])
    after = {address(k): number(v) for k, v in q['after'].items()}
    require(host == tx.config.get('holder'), Code.REFUSED_BY_POLICY, 410, detail='This holder was removed.')
    trust = tx.trust()
    valid = any(key.valid_at(at) and key_id(key.public) not in trust.revoked_kids.get(host, ())
                and verifies(key.public, signature, CONTEXT + text) for key in trust.keys.get(host, {}).values())
    require(home == tx.domain and abs(tx.now - at) <= 600 and valid, Code.NOT_AUTHORIZED,
            detail='Check home, request time and holder signature.')
    tx.lock()
    result = dict(accounts=[], refused=[], devices={}, copies={}, keep_days=7, keep_mb=50)
    for row in tx.sql('select address from choices order by rowid'):
        addr = row[0]
        keys = [r[0] for r in tx.sql('''select distinct c.device from credentials c join keys k on c.kid=k.kid
            where c.address=? and c.expires>? and c.revoked=0 and k.revoked=0 and (c.flags & 8)=0
            and (c.flags & 2)!=0 order by c.device''', addr, tx.now)]
        if not keys:
            continue
        accepted = len(result['accounts']) < room
        tx.sql('update choices set state=?,asked=? where address=?', 'on' if accepted else 'refused', tx.now, addr)
        if not accepted:
            result['refused'].append(addr)
            continue
        result['accounts'].append(addr)
        result['devices'][addr] = [k.hex() for k in keys]
        copies = result['copies'][addr] = []
        for msg in tx.room.sql('select * from mail where address=? and received>? order by serial',
                          addr, max(after.get(addr, 0), tx.now - 7 * DAY)):
            mid = msg['mid'] or f'<{msg["id"]}@{tx.domain}>'
            try:
                raw = msg['original'] or outbound.make(tx, msg['air'], None)
            except BAD + (OSError,):
                continue
            copies.append(dict(id=digest(mid.encode())[:12].hex(), received=msg['received'],
                               bytes=len(raw), sealed=encode(seal(raw, keys))))
    return result


def ask(tx, home):
    room = tx.config.get('room_mb', 0) // 50
    used = tx.room.one('select count(*) from held where home!=?', home)[0]
    after = dict(tx.room.sql('select address,max(received) from sealed where home=? group by address', home))
    text = dump(dict(home=home, holder=tx.domain, at=tx.now, after=after, room=max(0, room - used)))
    return dict(request=text, signature=encode(tx.key().sign(CONTEXT + text.encode())))


def prune(tx):
    tx.room.sql('delete from sealed where received<=?', tx.now - 7 * DAY)
    tx.room.sql('delete from sealed where address not in (select address from held)')


def keep(tx, host, answer):
    tx.room.sql('delete from held where home=?', host)
    if answer:
        for addr in answer['accounts']:
            require(address(addr).split('@')[1] == host)
            tx.room.sql('insert into held values(?,?,?,?)', addr, host, dump(answer['devices'][addr]), tx.now)
            for msg in answer['copies'][addr]:
                sealed = decode(msg['sealed'])
                size = number(msg['bytes'])
                require(len(sealed) <= size + 5000 and number(msg['received']) <= tx.now + 600)
                tx.room.sql('insert or replace into sealed values(?,?,?,?,?,?)', addr, host, msg['id'],
                       msg['received'], max(size, len(sealed) - 5000), dump(msg))
            total = 0
            for row in tx.room.sql('select rowid,size from sealed where address=? order by received desc,rowid desc', addr):
                total += row['size']
                if total > ROOM:
                    tx.room.sql('delete from sealed where rowid=?', row['rowid'])
    require(tx.room.one('select count(*) from held')[0] <= tx.config.get('room_mb', 0) // 50, Code.QUOTA_EXCEEDED)
    prune(tx)


def read(tx, cred):
    row = tx.room.one('select * from held where address=?', cred.address)
    require(row and cred.device.hex() in json.loads(row['devices']), Code.UNKNOWN_MESSAGE)
    prune(tx)
    return dict(home=row['home'], answered_at=row['answered'],
                messages=[json.loads(r[0]) for r in tx.room.sql(
                    'select data from sealed where address=? order by received,rowid', cred.address)])
