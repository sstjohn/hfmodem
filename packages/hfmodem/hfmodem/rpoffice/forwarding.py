# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-7 placements, session records and office handoffs."""
from hfmodem.core import cbor
from hfmodem.radiopost.errors import Code
from hfmodem.radiopost.identity import Credential, GATEWAY, RECEIVE, SEND, OfficeKey, lowercase, verifies
from hfmodem.radiopost.message import id_bytes, id_text
from hfmodem.radiopost.wire import FIELDS, Pdu, blob, encode as frame, receipt_text
from .common import BAD, address, array, call, decode, digest, encode, number, parse, require, verify_jws
from .mail import Proof


def placement(raw, offices, mid, me, now):
    parts = cbor.decode_canonical(raw)
    require(type(parts) is list and len(parts) == 4 and parts[1] == {})
    header, _, payload, signature = parts
    require(blob()(header) and blob()(payload) and blob(64)(signature))
    alg, body = cbor.decode_canonical(header), cbor.decode_canonical(payload)
    require(type(alg) is dict and alg.keys() == {1, 4} and alg[1] == -19 and blob(4)(alg[4]))
    require(type(body) is dict and number(body[1]) == 1 and blob(12)(body[4]))
    owner, target = address(body[2]), call(body[5])
    serial, expires = number(body[3]), number(body[6])
    host = owner.split('@')[1]
    key = offices.keys.get(host, {}).get(alg[4])
    signed = cbor.encode(['Signature1', header, b'RadioPost-placement-v1', payload])
    require(key and alg[4] not in offices.revoked_kids.get(host, ()) and verifies(key.public, signature, signed),
            Code.SIGNATURE_INVALID)
    require(body[4] == mid and target == me, Code.NOT_AUTHORIZED)
    require(now < expires, Code.REFUSED_BY_POLICY)
    return dict(address=owner, serial=serial, expires=expires)


def proof_map(record, me, known=()):
    raw = decode(record['credential'])
    key = digest(raw)[:8]
    path = record.get('path') or [me]
    if path[-1] != me:
        path = path + [me]
    data = {2: decode(record['statement']), 3: decode(record['signature']), 4: record['started'],
            5: bytes.fromhex(record.get('session') or record['gateway_session']), 6: path}
    if key in known:
        data[9] = key
    else:
        data[1] = raw
    if record.get('pickups'):
        data[7] = record['pickups']
    if record.get('local_pickups'):
        data[8] = list(map(id_bytes, record['local_pickups']))
    return data


def proof_fields(data):
    return {name: data[k] for name, (k, _, _) in FIELDS[Pdu.PROOF].items() if k in data}


def verify(data, offices, store, peer, me, *, link=False, inward=False, unchecked=False):
    require(type(data) is dict)
    if inward:
        require(not data.keys() & {7, 8, 9})
    for k, check, needed in FIELDS[Pdu.PROOF].values():
        require(check(data[k]) if k in data else not needed)
    require((1 in data) != (9 in data))
    raw = data[1] if 1 in data else store.cached(data[9])
    require(raw is not None, Code.CREDENTIAL_REQUIRED)
    started = number(data[4])
    record = dict(credential=encode(raw), statement=encode(data[2]), signature=encode(data[3]),
                  started=started, session=data[5].hex(), path=[call(c) for c in data[6]])
    proof = Proof(record)
    need = SEND if proof.ids else 0
    if data.get(7) or data.get(8):
        need |= RECEIVE
    if unchecked:
        proof.cred = Credential.parse(raw)
    if not unchecked or proof.cred.domain in offices.keys:
        proof.cred = offices.verify(raw, started, need)
    else:
        require(proof.cred.flags & need == need and started < proof.cred.expires, Code.NOT_AUTHORIZED)
    require(not proof.cred.flags & GATEWAY, Code.NOT_AUTHORIZED)
    proof.check(started, proof.gateway, exact=True)
    path = record['path']
    require(1 <= len(path) <= 8 and len(set(path)) == len(path) and path[0] == proof.gateway
            and path[-1] == peer and me not in path, Code.REFUSED_BY_POLICY)
    if link:
        require(7 not in data and 8 not in data, Code.REFUSED_BY_POLICY)
    else:
        record.update(gateway_session=record.pop('session'), pickups=data.get(7, []))
        if 8 in data:
            record['local_pickups'] = list(map(id_text, data[8]))
    store.remember(proof.cred)
    return proof, record


def check_message(message, signed, domains=()):
    fields = cbor.decode_canonical(signed)
    require(message.content_id in fields[6] and lowercase(message.sender) == lowercase(fields[1]),
            Code.NOT_AUTHORIZED)
    if domains:
        require(any(lowercase(a.rpartition('@')[2]) in domains for a in message.recipients),
                Code.REFUSED_BY_POLICY)


def learn(gateway, offices, link, offered):
    host = link['domain']
    known = set(link['partner_keys'])
    pins = {s.replace(' ', '').replace('-', '').lower() for s in link['fingerprints']}
    offered = offered or []
    valid = [encode(k) for k in offered if digest(k)[:8].hex() in pins or encode(k) in known]
    if valid:
        result = gateway.ask('POST', 'relayed', dict(domain=host, keys=valid, messages=[]))
        known.update(set(result['partner_keys']) & set(valid))
        link['partner_keys'] = sorted(known)
        if gateway.store.links().get(host, {}).get('partner') == link['partner']:
            gateway.store.place(dict(items=[link]), cursor=None)
    require(known, Code.UNKNOWN_POST_OFFICE)
    for key in known:
        offices.trust(host, OfficeKey(decode(key, 32)))
    return all(encode(k) in known for k in offered)


def listing(message, air, **extra):
    return dict(id=message.id, air=encode(air), subject=message.subject, size=len(air),
                priority=message.priority or 0, held=bool(message.held), third_party=False,
                **{'from': message.sender}, **extra)


def submit(gateway, host, record, messages, receipts, *, carried=False, unlisted=False):
    body = dict(domain=host, receipts=True, messages=[dict(air=m['air'], proof=record) for m in messages])
    if unlisted:
        body['unlisted'] = True
    if carried:
        body.update(carried=True, keys=[encode(k.public) for k in gateway.store.offices.keys.get(host, {}).values()])
    reply = gateway.ask('POST', 'relayed', body)
    results = reply['results']
    require(len(results) == len(messages), Code.INTERNAL)
    # A failed record can still have individual messages the office took.
    need_receipts = carried or any(r.get('unknown') or r['status'] == 'refused' for r in results)
    for m, result in zip(messages, results):
        require(result['id'] == m['id'], Code.INTERNAL)
        if need_receipts and 'receipt' in result:
            receipts[m['id']] = result['receipt']
    for result in results:
        require(result['status'] in ('accepted', 'duplicate'), result.get('code', Code.INTERNAL))
        # A plain RP-7 completion would release every recipient at this office.
        require(carried or not result.get('unknown'), Code.REFUSED_BY_POLICY)


RECEIPT_BYTES = 8192
BINARY_RECEIPTS = 64


def compact_receipt(token):
    try:
        header, payload, signature = token.split('.')
        kid = bytes.fromhex(parse(decode(header))['kid'])
        raw = kid + decode(signature, 64) + decode(payload)
        if len(kid) == 4 and len(raw) > 68 and receipt_text(raw) == token:
            return raw
    except BAD:
        pass
    return token


def send_receipts(session, receipts, limit):
    for ident, token in receipts.items():
        entry = compact_receipt(token) if session.binary_receipts else token
        size = len(frame(Pdu.RECEIPT, delivered=[entry])) if len(entry) <= limit else None
        used = getattr(session, 'receipt_bytes', 0)
        if size is None or size > limit + 2:
            error = dict(code=int(Code.TOO_LARGE), id=id_bytes(ident), fatal=False)
            size = len(frame(Pdu.ERROR, **error))
            if used + size > RECEIPT_BYTES:
                break
            session.receipt_bytes = used + size
            session._note(f'Skipped oversized office receipt for {ident}.')
            session._send(Pdu.ERROR, **error)
            continue
        if used + size > RECEIPT_BYTES:
            continue
        session.receipt_bytes = used + size
        session._send(Pdu.RECEIPT, delivered=[entry])
        if getattr(session, 'network', None):
            session.returned.append((token, session.return_peer))
    receipts.clear()


def outcomes(session, tokens, host, items):
    offices = session.offices
    keys = [k.public for kid, k in offices.keys.get(host, {}).items()
            if k.valid_at(session.clock()) and kid not in offices.revoked_kids.get(host, ())]
    for token in tokens:
        try:
            data = verify_jws(token, keys)
            mid = id_bytes(data['id'])
            require(data['kind'] == 'RadioPost-delivered-v1' and data['domain'] == host
                    and mid in items and array(data['path']), Code.NOT_AUTHORIZED)
            accepted = set(map(address, array(data['to'])))
            unknown = set(map(address, array(data.get('unknown', []))))
            require(not accepted & unknown and all(a.endswith('@' + host) for a in accepted | unknown))
            session.store.confirm(items[mid], token, accepted, unknown)
        except BAD:
            session._note('Skipped invalid or unrelated signed office receipt.')
            continue
        yield mid


def delivery(gateway, link, msg, raw, offices, peer):
    proof, record = verify(raw, offices, gateway.store, peer, gateway.store.credential.operator,
                       link=True, inward=True)
    require(proof.cred.domain == link['domain'], Code.NOT_AUTHORIZED)
    check_message(msg, raw[2], link['domains'])
    return record


def response_keys(store, link, held):
    key = 'introduced ' + link['domain']
    stamp = digest(''.join(link['keys']).encode())
    if held is not None:
        store._set(key, stamp if held else b'')
    if store._get(key) != stamp:
        return [decode(k, 32) for k in link['keys']]


def partner(gateway, peer, role, destination=None):
    config = getattr(gateway, 'partners', {}).get(peer)
    require(config and role in (1, 2), Code.REFUSED_BY_POLICY)
    if role == 2:
        link = gateway.store.links().get(config['domain'])
        require(link and link['partner'] == peer and not destination, Code.REFUSED_BY_POLICY)
        return link
    if destination:
        require(destination in config.get('carry', ()), Code.REFUSED_BY_POLICY)
    else:
        require(config.get('forward'), Code.REFUSED_BY_POLICY)


def download_fields(entry, me):
    if entry.get('kind') == 'forward':
        return dict(placement=decode(entry['placement']))
    if entry.get('kind') == 'relay':
        return dict(proof=proof_map(entry['proof'], me))
    return {}
