# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The two directions of a forwarding call."""
from types import SimpleNamespace
import sqlite3

from hfmodem.contact.mailgate import office_tag
from hfmodem.core import cbor
from hfmodem.radiopost.errors import Code, RadioPostError, code_name
from hfmodem.radiopost.identity import Credential, GATEWAY, SEND, lowercase, same_address
from hfmodem.radiopost.message import id_bytes, id_text
from hfmodem.radiopost.session import Caller, Session, VERSION
from hfmodem.radiopost.wire import MIN_PDU, Pdu, encode as frame
from . import forwarding as f
from .common import BAD, MAX_AIR, decode, digest, encode, require
from .mail import radio_message


class Upload:
    def __init__(self, session, hello, signed, signature):
        self.session = session
        self.gateway, self.store = session.gateway, session.store
        self.peer, self.me = hello.operator, session.called
        self.link, self.destination = session.link, hello.destination
        self.network = session.network
        self.hosts = {offer[0]: host for offer, host in zip(hello.offers, hello.destinations or ())}
        self.evidence = dict(credential=encode(session.peer.raw), statement=encode(signed), signature=encode(signature))
        self.proofs, self.errors, self.arrived = {}, {}, {}
        self.records, self.receipts, self.refused = [], {}, []
        self.offered = {mid for mid, _, _ in hello.offers}
        self.delivered = self.store.receipts(self.destination) if self.destination else {}
        self.held = self.store.carrying(self.destination) if self.destination else set()
        self.closed = False
        self.count = 0

    def proof(self, fields):
        self.count += 1
        require(not self.closed and not self.arrived and self.count <= 64)
        data = {k: getattr(fields, name) for name, (k, _, _) in f.FIELDS[Pdu.PROOF].items()
                if getattr(fields, name) is not None}
        try:
            proof, record = f.verify(data, self.session.offices, self.store, self.peer, self.me,
                                     link=bool(self.link or self.destination or self.network), unchecked=bool(self.network))
            if self.link:
                require(proof.cred.domain == self.link['domain'], Code.NOT_AUTHORIZED)
            if self.network:
                require(len(record['path']) <= 6 and record['started'] <= self.store._now() + 600,
                        Code.REFUSED_BY_POLICY)
            if self.destination or self.network:
                require(self.store._now() < record['started'] + 7 * 86400, Code.REFUSED_BY_POLICY)
            if not self.link and self.destination != self.session.credential.domain:
                require(len(record['path']) < 8, Code.REFUSED_BY_POLICY)
            self.proofs[proof.signed] = record
        except BAD as error:
            code = getattr(error, 'code', Code.MALFORMED)
            self.refused.append([digest(fields.statement)[:12], int(code)])
            try:
                for mid in cbor.decode_canonical(fields.statement)[6]:
                    self.errors[mid] = code
            except BAD:
                pass

    def upload(self, fields):
        require(not self.closed and fields.id in self.session._expected)
        source, total, offset = expected = self.session._expected[fields.id]
        require(fields.total == total and fields.offset == offset and fields.data
                and fields.serial is fields.placement is fields.proof is None
                and offset + len(fields.data) <= total)
        self.store.keep_piece(source, fields.id, total, offset, fields.data)
        expected[2] += len(fields.data)
        if expected[2] == total:
            del self.session._expected[fields.id]
            air = self.store.assembled(source, fields.id)
            try:
                message = radio_message(air)
                require(message.content_id == fields.id)
                self.arrived[fields.id] = message, air
            except BAD as error:
                self.errors[fields.id] = getattr(error, 'code', Code.MALFORMED)
                self.store.drop_pieces(source, fields.id)

    def take(self, signed, record, ids):
        messages = []
        host = self.destination
        for mid in ids:
            if id_text(mid) in self.delivered:
                self.receipts[id_text(mid)] = self.delivered[id_text(mid)]
                continue
            if id_text(mid) in self.held:
                continue
            require(mid in self.arrived, self.errors.get(mid, Code.MALFORMED))
            message, air = self.arrived[mid]
            f.check_message(message, signed, self.link['domains'] if self.link else [host] if host else ())
            messages.append(dict(id=message.id, air=encode(air)))
        if self.link:
            f.submit(self.gateway, self.link['domain'], record, messages, self.receipts)
        elif host == self.session.credential.domain:
            origin = lowercase(cbor.decode_canonical(signed)[1]).split('@')[1]
            f.submit(self.gateway, origin, record, messages, self.receipts, carried=True)
            host = None
        else:
            record['path'].append(self.me)
        rid = self.store.record_hop(self.peer, self.evidence, record, messages, destination=host)
        self.records.append(rid)
        self.session._complete.extend(ids)
        self.session.received.extend(m['id'] for m in messages)

    def carry(self, signed, record, mid):
        host = self.hosts[mid]
        require(mid in self.arrived, self.errors.get(mid, Code.MALFORMED))
        msg, air = self.arrived[mid]
        f.check_message(msg, signed, [host])
        local = host == self.session.credential.domain
        if not local:
            require(len(record['path']) < 6, Code.REFUSED_BY_POLICY)
        proof = record if local else dict(record, path=record['path'] + [self.me])
        item = dict(id=msg.id, air=encode(air))
        rid = self.store.record_hop(self.peer, self.evidence, proof, [item], destination=host, unlisted=True)
        if local:
            token = self.network.deliver(self.gateway, host, proof, item)
            if token:
                self.receipts[msg.id] = token
        if rid not in self.records:
            self.records.append(rid)
        self.session._complete.append(mid)
        self.session.received.append(msg.id)

    def commit(self):
        if self.closed:
            return
        self.closed = True
        for signed, record in self.proofs.items():
            ids = [mid for mid in cbor.decode_canonical(signed)[6] if mid in self.offered]
            if self.network:
                for mid in ids:
                    try:
                        self.carry(signed, record, mid)
                    except BAD as error:
                        self.errors[mid] = getattr(error, 'code', Code.MALFORMED)
                    except (sqlite3.Error, OSError):
                        self.errors[mid] = Code.INTERNAL
                continue
            try:
                self.take(signed, record, ids)
            except (sqlite3.Error, OSError):
                code = Code.INTERNAL
            except BAD as error:
                code = getattr(error, 'code', Code.MALFORMED)
            else:
                continue
            self.errors.update(dict.fromkeys(ids, code))
            if not ids:
                self.refused.append([digest(signed)[:12], int(code)])
        for mid in self.offered:
            if mid not in self.session._complete:
                self.session._failed.append([mid, int(self.errors.get(mid, Code.NOT_AUTHORIZED))])
            if mid in self.arrived:
                self.store.drop_pieces(self.session._source, mid)


class ForwardCaller(Caller):
    def __init__(self, gateway, peer, *, role=1, destination=None, outward=True, batch=(), **kwargs):
        super().__init__(gateway.store, peer, direct=False, auto=MAX_AIR, send=False,
                         clock=gateway.store.clock, **kwargs)
        self.gateway, self.role, self.destination = gateway, role, destination
        self.batch = dict(batch)
        self.network = gateway.network if batch else None
        self.link = None if self.network else f.partner(gateway, self.called, role, destination)
        self.outward = outward
        self.source = 'partner/' + self.called
        self.records, self.proofs, self.items = {}, {}, {}
        self.accepted, self.confirmed = set(), set()
        self.declined = {}
        self.resolved, self.receipts = set(), {}
        self.reserved = []
        self.claims = {}
        self._limit = MIN_PDU
        self.remaining = min(2 << 20, self.store.capacity(self.source))

    def _caps(self):
        return super()._caps() | {f.BINARY_RECEIPTS: True}

    def _work(self):
        if self.network:
            for item in self.network.waiting(self.store._now()):
                mid = id_bytes(item['id'])
                if item['serial'] in self.batch and mid not in self.items:
                    self.items[mid] = item
                    yield None, item['proof'], [item]
        elif self.link or self.destination:
            host = self.destination or self.link['domain']
            for kind in ('relay', 'carry') if self.destination else ('relay',):
                for item in self.store.items(kind, host):
                    if item.get('open') or not self.destination and item['partner'] != self.called:
                        continue
                    if item['retry'] > self.store._now():
                        continue
                    self.items[id_bytes(item['id'])] = item
                    yield None, item['proof'], [item]
        elif self.outward:
            room = getattr(self.gateway, 'owner', None)
            if (room and room.credential and self.gateway.partners[self.called].get('forward')
                    and not self.gateway.reachable(self.gateway.settings['domain'])
                    and same_address(room.credential.address, self.store.credential.address)):
                self.gateway.exchange_owner(sending_only=True)
            for owner, record in self.store.pending(partner=self.called):
                if not self.gateway.reachable(Credential.parse(decode(record['credential'])).domain):
                    yield owner, record, record['messages']

    def _open(self):
        now, self._nonce = int(self.clock()), self.random(8)
        self.deadline = self.monotonic() + (1200 if self.network else 3600)
        self.offices.verify(self.credential.raw, now, GATEWAY)
        fields = dict(versions=[VERSION, VERSION], role=self.role, address=self.credential.address,
                      operator=self.operator, gateway=self.called, time=now, nonce=self._nonce,
                      cursor=self.store._get('cursor ' + self.called) or 0, auto=self.auto,
                      caps=self._caps(), destination=self.destination)
        if self.store.gateway_holds(self.called):
            fields['credential_hash'] = self.credential.hash
        else:
            fields['credential'] = self.credential.raw
        if self.link:
            fields.update(keys=f.response_keys(self.store, self.link, None), keys_held=bool(self.link['partner_keys']))
        if self.network:
            distances = self.network.offer_routes(now)

            def destinations(offers):
                hosts = [self.items[mid]['domain'] for mid, _, _ in offers]
                tags = dict.fromkeys(map(office_tag, hosts))
                fields.update(destinations=hosts, routes=[distances[t] for t in tags if t in distances])
                return tags
        for owner, record, messages in self._work():
            path = f.proof_map(record, self.operator)[6]
            if self.called in path or len(path) > 8 or len(set(path)) != len(path):
                continue
            group = {}
            for item in messages:
                mid, air = id_bytes(item['id']), decode(item['air'])
                group[mid] = SimpleNamespace(id=mid, air=air, message=radio_message(air))
            offers = self._offers + [[mid, len(m.air), m.message.priority or 0] for mid, m in group.items()
                                     if mid not in self._mail]
            if self.network:
                destinations(offers)
            if len(frame(Pdu.HELLO, **fields, offers=offers, signature=bytes(64))) > MIN_PDU + 2:
                break
            if owner:
                if not self.store.reserve(owner, record, 3600):
                    continue
                self.reserved.append(self.store.work_id(owner, record))
            rid = digest(decode(record['statement']))[:12]
            self.records.setdefault(rid, (owner, record, set()))[2].update(group)
            self._offers = offers
            self._mail.update(group)
            if len(self.records) == 32:
                break
        if self._offers:
            require(self.credential.flags & SEND, Code.NOT_AUTHORIZED)
        if self.store._get('claims') and (not self.network or self.gateway.reachable(self.network.host)):
            relays = [self.items[mid] for mid in self._mail
                      if mid in self.items and self.items[mid]['kind'] == 'relay']
            claimed = {id_bytes(m['id']): m for m in self.gateway.claim(relays)}
            self.claims = claimed
            self.items.update(claimed)
            skipped = {id_bytes(m['id']) for m in relays} - claimed.keys()
            self._offers = [row for row in self._offers if row[0] not in skipped]
            for rid, (_, _, ids) in list(self.records.items()):
                if ids & skipped:
                    ids.difference_update(skipped)
                    if not ids:
                        del self.records[rid]
        if self.network:
            offered = destinations(self._offers)
            routes = [r for r in self.network.routes(self.called) if r[0] not in offered]
            self.extra_routes = []
            for i, route in enumerate(routes):
                fields['routes'].append(route)
                if len(frame(Pdu.HELLO, **fields, offers=self._offers, signature=bytes(64))) > MIN_PDU + 2:
                    fields['routes'].pop()
                    self.extra_routes = routes[i:]
                    break
        partials = [list(p) for p in self.store.partials(self.source)[:32]]
        self._signed = self._statement(time=now, nonce=self._nonce)
        while True:
            hello = frame(Pdu.HELLO, **fields, offers=self._offers, signature=self._signed[1], partials=partials or None)
            if len(hello) <= MIN_PDU + 2:
                break
            require(partials, Code.TOO_LARGE)
            partials.pop()
        self._claimed = dict(partials)
        self._out += hello
        self.stage = 'HELLO sent'

    def feed(self, data):
        try:
            return super().feed(data)
        except BAD:
            self._refuse(RadioPostError(Code.MALFORMED))
            return self._turn()

    def _refuse(self, error):
        super()._refuse(RadioPostError(error.code))

    def _keep_mine(self, proof):
        self._signed = proof

    def _ready(self, welcome):
        if self.stage == 'HELLO sent':
            if self.link:
                f.learn(self.gateway, self.offices, self.link, welcome.keys)
                f.response_keys(self.store, self.link, welcome.keys_held)
            self.binary_receipts = (welcome.caps or {}).get(f.BINARY_RECEIPTS) is True
            self.store.gateway_holds(self.called, welcome.cached)
            self._limit = self._peer_limit(welcome.caps)
            if self.network:
                require(not welcome.waiting and not welcome.more)
                self.network.contact(self.called, welcome.routes)
            self.online = welcome.online
            self.store._set('online ' + self.called, int(self.online))
            for mid, offset in welcome.accept:
                require(mid in self._mail)
                self._accepted[mid] = offset
            for mid, code in welcome.decline:
                require(mid in self._mail and mid not in self._accepted)
                if self.network:
                    if code == Code.REFUSED_BY_POLICY:
                        self.network.forget(self.called, self.items[mid]['domain'])
                    if code == Code.ALREADY_HAVE:
                        self.network.gave(self.items[mid], self.called)
                    else:
                        self.store.delay(self.items[mid], self.called, code)
                if code == Code.ALREADY_HAVE:
                    self.accepted.add(mid)
                else:
                    self.declined[mid] = code
            self.stage = 'receiving'
        else:
            require(self._asked_more)
        self._pages += 1
        self._asked_more = False
        self._more = welcome.more
        for entry in welcome.waiting:
            serial, mid, _, _, size, _, _ = entry
            require(serial and 0 < size <= min(MAX_AIR, self.remaining) and len(self.waiting) < 512)
            self.remaining -= size
            self.waiting.append(entry)
            held = self.store.held(self.source, mid, size)
            self._expect(self.source, mid, size, held if mid in self._claimed else 0)

    def _on_msg(self, msg):
        require(msg.id in self._expected and any(e[:2] == [msg.serial, msg.id] for e in self.waiting))
        source, total, held = expected = self._expected[msg.id]
        if msg.offset == 0:
            self.store.drop_pieces(source, msg.id)
            held = expected[2] = 0
        require(msg.total == total and msg.offset == held and msg.data and held + len(msg.data) <= total)
        self.store.keep_piece(source, msg.id, total, held, msg.data)
        expected[2] += len(msg.data)
        if expected[2] < total:
            return
        del self._expected[msg.id]
        try:
            air = self.store.assembled(source, msg.id)
            message = radio_message(air)
            require(message.content_id == msg.id)
            if self.link:
                record = f.delivery(self.gateway, self.link, message, msg.proof, self.offices, self.called)
                f.submit(self.gateway, self.link['domain'], record, [dict(id=message.id, air=encode(air))],
                         self.receipts)
            else:
                copy = f.placement(msg.placement, self.offices, msg.id, self.operator, self.clock())
                third = next(e[6] & 8 for e in self.waiting if e[1] == msg.id)
                item = f.listing(message, air, kind='copy', **copy)
                item['third_party'] = bool(third)
                skipped, deferred = self.store.place(dict(items=[item]), cursor=None)
                require(not skipped)
                require(not deferred, Code.QUOTA_EXCEEDED)
            self._complete.append(msg.id)
            self.received.append(message.id)
            key = 'cursor ' + self.called
            self.store._set(key, max(self.store._get(key) or 0, msg.serial))
        except BAD as error:
            self._failed.append([msg.id, int(getattr(error, 'code', Code.MALFORMED))])
        self.store.drop_pieces(source, msg.id)

    def _postpone(self, rid, code):
        owner, record, ids = self.records[rid]
        self._note(f'Record {rid.hex()} refused ({code_name(code)}).')
        if owner:
            self.store.postpone(self.store.work_id(owner, record))
        else:
            for mid in ids - self.resolved:
                if self.network:
                    self.network.rejected(self.items[mid], self.called)
                self.store.delay(self.items[mid], self.called, code)
        self._pending.difference_update(ids)
        if self.proofs.pop(rid, None):
            self.store.knows(self.called, decode(record['credential']), False)

    def _my_turn(self):
        if self.network:
            self.network.send(self, self.called, self._limit)
        known = self.store.known(self.called)
        for rid, (_, record, ids) in self.records.items():
            if self.network:
                ids.intersection_update(self._accepted)
                if not ids:
                    continue
            if missing := ids - self._accepted.keys() - self.accepted:
                self._postpone(rid, self.declined.get(next(iter(missing)), Code.INTERNAL))
                continue
            data = f.proof_map(record, self.operator, known)
            raw = frame(Pdu.PROOF, **f.proof_fields(data))
            if len(raw) > self._limit + 2:
                self._postpone(rid, Code.TOO_LARGE)
                continue
            self._out += raw
            self.proofs[rid] = record
            known.add(digest(decode(record['credential']))[:8])
            self._pending.update(ids - self.accepted)
        for mid, offset in self._accepted.items():
            if mid in self._pending:
                item = self._mail[mid]
                self._send_message(item, self._resume(offset, item.air))
                if self.network:
                    copy = self.items[mid]
                    self.network.reserve(copy, self.called, self.batch[copy['serial']])
        self._receipt()
        self._request(self.waiting)

    def _receipt(self):
        f.send_receipts(self, self.receipts, self._limit)
        Session._receipt(self)

    def _on_receipt(self, receipt):
        if self.network:
            if receipt.routes:
                self.network.contact(self.called, receipt.routes)
            for token in receipt.delivered or ():
                if mid := self.network.receive(token, peer=self.called):
                    self.resolved.add(id_bytes(mid))
        if receipt.delivered and (self.destination or self.link):
            host = self.destination or self.link['domain']
            offered = {mid: self.items[mid] for rid in self.proofs for mid in self.records[rid][2]}
            for mid in f.outcomes(self, receipt.delivered, host, offered):
                self.resolved.add(mid)
                if not offered[mid].get('awaiting'):
                    self.claims.pop(mid, None)
        for mid in receipt.complete or ():
            if mid in self._pending:
                self.accepted.add(mid)
                self._pending.remove(mid)
        failed = dict(receipt.failed or ())
        refused = dict(receipt.refused_records or ())
        self.confirmed.update(receipt.records or ())
        for rid in list(self.proofs):
            owner, record, ids = self.records[rid]
            if rid in refused:
                self._postpone(rid, refused[rid])
                continue
            if self.network:
                for mid in ids & failed.keys():
                    self.network.rejected(self.items[mid], self.called)
                    self.store.delay(self.items[mid], self.called, failed[mid])
                    self._pending.discard(mid)
                    ids.remove(mid)
                if not ids:
                    del self.proofs[rid]
                    continue
            if rejected := ids & failed.keys():
                self._postpone(rid, failed[rejected.pop()])
                continue
            if rid not in self.confirmed or ids - self.accepted:
                continue
            self.store.knows(self.called, decode(record['credential']), True)
            if owner:
                room = getattr(self.gateway, 'owner', None)
                if room and room.credential and owner == lowercase(room.credential.address):
                    session = room.begin_session('caller', self.called, self.store._now())
                    for mid in ids:
                        room.delivered(mid, session)
                self.store.finish(owner, self.store.work_id(owner, record), passed=record['messages'])
            else:
                for mid in ids:
                    item = self.items[mid]
                    if self.network:
                        self.network.gave(item, self.called)
                        continue
                    if mid in self.resolved:
                        continue
                    if not self.destination:
                        self.store.taken(item)
                        self.claims.pop(mid, None)
                    else:
                        self.store.delay(item, self.called)
                        item['awaiting'] = True
                        self._note(f'{id_text(mid)} awaiting signed office receipt via {self.called}')
            self.sent.extend(id_text(mid) for mid in self._accepted if mid in ids)
            del self.proofs[rid]
        self._close_if_settled()

    def _settled(self):
        return super()._settled() and not self.proofs

    def link_lost(self):
        if self.claims:
            self.gateway.release_claims(self.claims.values())
            self.claims.clear()
        for sid in self.reserved:
            self.store.release(sid)
        for record in self.proofs.values():
            self.store.knows(self.called, decode(record['credential']), False)
        super().link_lost()
        if self.network:
            self.network.sent(self)

    @property
    def expired(self):
        return self.monotonic() >= self.deadline

    def tick(self, *, sending=False):
        if self.expired or self.peer_progress > 8192:
            self._fail('partner session limit')
            self._finish()
        else:
            super().tick(sending=sending)

    def _on_notice(self, notice):
        pass

    def _on_error(self, error):
        if error.fatal is not False:
            self._fail(f'partner error {error.code}')
        else:
            super()._on_error(error)

    def _on_credential(self, given):
        raise RadioPostError(Code.NOT_AUTHORIZED)
