# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-3 gateway. Each call is bound to one authenticated mailbox and one proof."""
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from urllib.parse import quote

from hfmodem.radiopost.errors import Code, RadioPostError
from hfmodem.radiopost.identity import Credential, GATEWAY, RECEIVE, SEND, base_call, lowercase, same_address
from hfmodem.radiopost.message import id_bytes, id_text
from hfmodem.radiopost.session import Answerer, Caller, PIECE, VERSION
from hfmodem.radiopost.store import Proof
from hfmodem.radiopost.wire import MIN_PDU, Pdu, READY, cut_subject, encode as frame
from .common import BAD, MAX_AIR, address, call, decode, domain, encode, number, require
from . import forwarding as f
from .gateway import unavailable, verdict
from .partner import Upload
from .mail import radio_message
from .third_party import permitted

MAX_SECONDS = 3600
MAX_TRANSFER = 2 << 20


def listing(entries, country, operator):
    allowed = permitted(country, operator)
    visible = [r for r in entries if allowed or not r.get('third_party', True)]
    return visible, len(entries) - len(visible)


class OwnerCall(Caller):
    """The operator's client talks to its own gateway without using the radio."""

    def _partials(self):
        return [(mid, held) for mid, held in super()._partials() if mid in self.want]

    def _ready(self, welcome):
        super()._ready(welcome)
        if self.want.issubset(entry[1] for entry in self.waiting):
            self._more = 0


def exchange_local(gateway, client, *, stop=lambda: False):
    local = GatewaySession(gateway, client.called)
    local.start()
    try:
        data = client.start()
        while data and not stop():
            data = client.feed(local.feed(data))
    finally:
        local.link_lost()
        client.link_lost()
    return client


class GatewaySession(Answerer):
    exact = True
    roles = (0, 1, 2)
    link = upload = None

    def __init__(self, gateway, called, **kwargs):
        super().__init__(gateway.store, called, clock=gateway.store.clock, **kwargs)
        self.gateway = gateway
        self.home = gateway
        self.network = None
        self.owner = None
        self._owner_session = None
        self._for_owner = set()
        self.claims = {}
        self.online = False
        self._path = self.record = None
        self._remaining = MAX_TRANSFER
        self._turns = 0
        self._picked = set()
        self._withheld = 0
        self._later = 0

    def _open(self):
        super()._open()
        self._deadline = self.monotonic() + MAX_SECONDS

    def feed(self, data):
        try:
            return super().feed(data)
        except BAD:
            self._refuse(RadioPostError(Code.MALFORMED))
            return self._turn()

    @property
    def expired(self):
        return self.monotonic() >= self._deadline

    def tick(self, *, sending=False):
        if self.expired:
            self._fail('session time limit')
            self._finish()
        else:
            super().tick(sending=sending)

    def _on_error(self, error):
        if error.fatal is not False:
            self._fail('caller ended the session')

    def _refuse(self, error):
        self._note(f'refused with code {int(error.code)}')
        self._send(Pdu.ERROR, code=int(error.code), text=error.text[:160] or None, fatal=True)
        self._fail(f'error {int(error.code)}')

    def _check_call(self, name):
        require(call(name) == self.called == self.credential.operator, Code.NOT_AUTHORIZED)
        self.offices.verify(self.credential.raw, self.clock(), GATEWAY)

    def _on_hello(self, hello):
        require(self.stage == 'waiting for HELLO')
        self._check_call(hello.gateway)
        call(hello.operator)
        if hello.destinations is not None:
            require(hello.role == 1 and not hello.destination and hello.operator not in self.gateway.partners
                    and self.gateway.network and len(hello.offers) == len(hello.destinations)
                    and all(domain(h) == h for h in hello.destinations), Code.REFUSED_BY_POLICY)
            self.network = self.gateway.network
            self._deadline = min(self._deadline, self.monotonic() + 1200)
        elif hello.role:
            self.link = f.partner(self.gateway, hello.operator, hello.role, hello.destination)
            if self.link:
                self.keys_held = f.learn(self.gateway, self.offices, self.link, hello.keys)
        address(hello.address, account=True)
        require(len({r[0] for r in hello.offers}) == len(hello.offers))
        super()._on_hello(hello)

    def _verify_caller(self, raw, need):
        if self.network:
            cred = Credential.parse(raw)
            if cred.domain not in self.offices.keys:
                require(cred.issued <= self.clock() < cred.expires and cred.flags & need == need,
                        Code.CREDENTIAL_INVALID)
                return cred
        return super()._verify_caller(raw, need)

    @property
    def _source(self):
        if self.network:
            return 'carry/' + self._hello.operator
        return super()._source

    def _welcome(self, status, **fields):
        if self.link:
            fields.update(keys_held=self.keys_held,
                          keys=f.response_keys(self.store, self.link, self._hello.keys_held))
        if self.network and status == READY:
            routes = self.network.routes(self._hello.operator)
            fields['routes'] = routes[:self._peer_limit(self._hello.caps) // 8]
        data = frame(Pdu.WELCOME, version=VERSION, session=self._id, status=status, time=self._now,
                     online=self.online, cached=status == READY, **fields)
        if self.network and status == READY:
            while fields['routes'] and len(data) > self._peer_limit(self._hello.caps) + 2:
                fields['routes'].pop()
                data = frame(Pdu.WELCOME, version=VERSION, session=self._id, status=status, time=self._now,
                             online=self.online, cached=True, **fields)
            self.extra_routes = routes[len(fields['routes']):]
        require(len(data) <= self._peer_limit(self._hello.caps) + 2, Code.TOO_LARGE)
        self._out += data

    def _personal(self):
        owner = getattr(self.home, 'owner', None)
        if not owner or self.upload or self._source == lowercase(self.credential.address) or self.owner:
            return
        account = owner.credential
        if not account or account.flags & GATEWAY or not same_address(account.address, self.credential.address):
            return
        try:
            self.offices.verify(account.raw, self.clock())
        except RadioPostError:
            self._note('The operator credential is invalid. Personal mail will wait.')
            return
        self.owner = owner
        self._can_receive = bool(account.flags & RECEIVE)
        if self.peer.flags & RECEIVE and account.flags & SEND:
            mail = [item for item in owner.queued(self._source) if len(item.air) <= MAX_AIR
                    and same_address(item.message.sender, account.address)]
            if mail:
                self._exchange(mail)

    def _exchange(self, outgoing=(), want=()):
        # Submit before the office takes the caller's mailbox snapshot. Only
        # the office assigns serials. Offline, RP-7 §4.4 decides who is local.
        client = OwnerCall(self.owner, self.called, direct=False, outgoing=outgoing,
                           auto=0, want=want, clock=self.clock)
        exchange_local(self.home, client, stop=lambda: self.expired)
        if client.failure:
            self._note('operator mail exchange incomplete')

    def _personal_session(self):
        if self._owner_session is None:
            self._owner_session = self.owner.begin_session('gateway', self._hello.operator, self._now)
            self.owner.keep_proof(self._owner_session, theirs=self._proof)
        return self._owner_session

    def _deliver(self, message, air):
        if (same_address(message.sender, self._source) and message.addressed_to(self.credential.address)
                and lowercase(self.credential.address) not in message.email_targets
                and self.owner.room(len(air))):
            self.owner.receive(message.content_id, air, self._personal_session(), add_proof=True)
            return True
        return False

    def _ready(self, signed, signature):
        hello, self.peer = self._hello, self._caller
        if hello.role:
            require(self.peer.flags & GATEWAY and self.peer.operator == hello.operator
                    and (self.network or self.peer.domain == self.gateway.partners[hello.operator]['domain']),
                    Code.NOT_AUTHORIZED)
            self.upload = Upload(self, hello, signed, signature)
        else:
            require(not self.peer.flags & GATEWAY, Code.NOT_AUTHORIZED)
            if self.peer.domain != self.credential.domain and hasattr(self.gateway, 'offices'):
                office = self.gateway.offices.get(self.peer.domain)
                require(office, Code.UNKNOWN_POST_OFFICE)
                self.gateway = office
        room = self.network.room() if self.network else self.store.capacity(self._source)
        self._proof = Proof(self.peer.raw, signed, signature)
        self._personal()
        proof = dict(statement=encode(signed), signature=encode(signature), credential=encode(self.peer.raw),
                     started=self._now, gateway_session=self._id.hex())
        body = dict(proof, cursor=hello.cursor, renew=(hello.caps or {}).get(3, False),
                    partials=[dict(id=id_text(mid), offset=n) for mid, n in hello.partials or ()])
        try:
            if self.upload:
                self.online = bool(self.link or self.gateway.reachable(self.peer.domain))
                if hello.destination or self.network:
                    entries = []
                elif self.link:
                    items = [item for item in self.store.items('relay', self.link['domain'])
                             if item['partner'] == hello.operator and item['retry'] <= self.store._now()]
                    if self.store._get('claims'):
                        items = self.gateway.claim(items[:32])
                        self.claims = {m['id']: m for m in items}
                    entries = []
                    for item in items:
                        air = decode(item['air'])
                        entries.append(item | f.listing(radio_message(air), air))
                else:
                    entries = [m for m in self.store.items('forward', hello.operator) if m['retry'] <= self._now]
                reply = dict(waiting=sorted(entries, key=lambda r: -r['priority']), more=0,
                             accept=[dict(id=id_text(mid)) for mid, _, _ in hello.offers])
            else:
                reply = self.gateway.ask('POST', 'sessions', body)
        except RadioPostError as error:
            if self.upload:
                raise
            if error.code == Code.TIME_SKEW and self._challenge is None:
                return self._challenge_caller()
            if not unavailable(error):
                raise
            if not self.store._get('cut'):
                self.store._set('cut', self._now)
            reply = dict(waiting=self.store.copies(self._source), more=0)
        else:
            if not self.upload:
                self.store._set('cut', 0)
                self.online = True
                self._path = 'sessions/' + quote(reply['session'], safe='')
        self._started_online = self.online
        self.store.remember(self.peer)
        self.record = dict(proof, messages=[], pickups=[])
        self._session = self._id.hex()
        self.store.active.add(self._session)
        if not self.online and not self.upload:
            self.store.save(self._source, self.record)
        accepted = {id_bytes(r['id']) for r in reply.get('accept', [])}
        declined = {id_bytes(r['id']): r['code'] for r in reply.get('decline', [])}
        if not self.online and not self.upload:
            declined = dict.fromkeys(self.store.queued_here(self._source), Code.ALREADY_HAVE)
        if self.owner and self._can_receive:
            self._for_owner.update(mid for mid, _, _ in hello.offers if declined.get(mid) == Code.ALREADY_HAVE)
        if hello.destination and self.upload:
            for mid, _, _ in hello.offers:
                if id_text(mid) in self.upload.delivered or id_text(mid) in self.upload.held:
                    declined[mid] = Code.ALREADY_HAVE
        if self.network:
            distances = {tag: hops for tag, hops, _ in hello.routes or ()}
            for mid, host in self.upload.hosts.items():
                if code := self.network.decline(host, mid, distances):
                    declined[mid] = code
                    self.upload.offered.discard(mid)
            from hfmodem.contact.mailgate import office_tag
            offered = {office_tag(h) for h in hello.destinations}
            self.network.contact(hello.operator, [r for r in hello.routes or () if r[0] not in offered])
        maximum = min(MAX_AIR, json.loads(self.store._get('info') or '{}').get('limits', {}).get(
            'max_air_bytes', MAX_AIR))
        accept, decline = [], []
        for mid, size, _ in hello.offers:
            code = declined.get(mid)
            if code is None:
                if self.online and mid not in accepted:
                    code = Code.REFUSED_BY_POLICY
                elif not 0 < size <= maximum:
                    code = Code.TOO_LARGE
                elif size > room or not self.store.room(size):
                    code = Code.QUOTA_EXCEEDED
            if code is not None:
                decline.append([mid, int(code)])
                if self.network:
                    self.upload.offered.discard(mid)
            else:
                held = self.store.held(self._source, mid, size)
                accept.append([mid, held])
                self._expect(self._source, mid, size, held)
                room -= size
        self._partials = dict(hello.partials or ())
        self._entries, self._more, self._after = [], 0, 0
        if self.upload or self.peer.flags & RECEIVE:
            self._list(reply)
        self._note(f'{self.peer.operator} signed in, {len(accept)} to receive, '
                   f'{len(self._entries) + self._more} waiting')
        self._page(accept, decline, reply.get('credential'))
        if self.network:
            self.network.send(self, hello.operator, self._peer_limit(hello.caps),
                              [(host, id_text(mid)) for mid, host in self.upload.hosts.items()])
        self._send(Pdu.DONE)
        self.stage = 'receiving'

    def _list(self, reply):
        entries = reply['waiting']
        self._more = number(reply['more'])
        if entries:
            self._after = number(entries[-1]['serial'])
        else:
            require(not self._more)
        visible, withheld = listing(entries, self.gateway.settings['country'], self._hello.operator)
        if self.owner:
            visible = self._budget(visible)
        self._entries.extend(visible)
        self._withheld += withheld

    def _budget(self, entries):
        # Reserve room for both sources, then fill unused space in mailbox order.
        room = self._remaining
        share = [room // 2, room // 2]
        keep, extra = set(), []
        for i, item in enumerate(entries):
            size = item['size']
            if size > self._hello.auto and id_bytes(item['id']) not in self._partials:
                keep.add(i)
                continue
            lane = int(same_address(item['from'], self.credential.address))
            if size <= share[lane]:
                keep.add(i)
                share[lane] -= size
                room -= size
            else:
                extra.append(i)
        for i in extra:
            if entries[i]['size'] <= room:
                keep.add(i)
                room -= entries[i]['size']
        self._later += len(entries) - len(keep)
        return [item for i, item in enumerate(entries) if i in keep]

    def _offline(self):
        self.online, self._path, self._more = False, None, 0
        self._send(Pdu.NOTICE, text='Office unreachable. Outgoing mail stays queued here.')
        if not self.peer.flags & RECEIVE:
            return
        copies, withheld = listing(self.store.copies(self._source), self.gateway.settings['country'],
                                   self._hello.operator)
        self._withheld = withheld
        self._entries = []
        for item in copies:
            serial = item['serial'] or id_bytes(item['id'])
            if serial not in self._waiting:
                self._entries.append(item)
            elif item['id'] == self._waiting[serial]['id']:
                self._waiting[serial] = item
        if self.owner:
            self._entries = self._budget(self._entries)

    def _page(self, accept, decline, renewal=None):
        if self._path and self._turns and not self._entries and self._more:
            try:
                self._list(self.gateway.ask('GET', f'{self._path}/waiting?after={self._after}&limit=50'))
            except RadioPostError as error:
                if not unavailable(error):
                    raise
                self._offline()
        waiting, total = [], len(self._entries) + self._more
        fields = dict(accept=accept, decline=decline, waiting=waiting, caps=self._caps())
        self.binary_receipts = (self._hello.caps or {}).get(f.BINARY_RECEIPTS) is True
        if self.binary_receipts:
            fields['caps'][f.BINARY_RECEIPTS] = True
        for r in self._entries:
            flags = int(bool(r.get('held'))) | (8 if r.get('third_party', True) else 0)
            if not r['serial']:
                flags |= 4
            elif self.upload:
                flags |= int('air' not in r)
            elif not self.online:
                flags |= 2 if 'air' in r else 1
            entry = [number(r['serial']), id_bytes(r['id']), r['from'], cut_subject(r['subject']),
                     number(r['size']), number(r['priority']), flags]
            waiting.append(entry)
            start = len(self._out)
            try:
                self._welcome(READY, more=total - len(waiting), **fields)
            except RadioPostError:
                waiting.pop()
                require(waiting or accept or decline, Code.TOO_LARGE)
                break
            del self._out[start:]
        self._welcome(READY, more=total - len(waiting), **fields)
        if renewal:
            raw = decode(renewal)
            renewed = self.offices.verify(raw, self.clock())
            require(renewed.device == self.peer.device and renewed.address == self.peer.address)
            if len(frame(Pdu.CREDENTIAL, credential=raw)) <= self._peer_limit(self._hello.caps) + 2:
                self._send(Pdu.CREDENTIAL, credential=raw)
        if not self.online and not self.upload and not self._turns:
            cut = datetime.fromtimestamp(self.store._get('cut') or self._now, timezone.utc)
            self._send(Pdu.NOTICE, text=f'No Internet here since {cut:%H:%M} UTC. Your mail waits in my queue'
                       "; mail for this gateway's own users is handed over here.")
        if self._withheld:
            self._send(Pdu.NOTICE, text=f'{self._withheld} third-party message(s) held back.')
            self._withheld = 0
        if self._later:
            self._send(Pdu.NOTICE, text=f'Call again for {self._later} more message(s) beyond the transfer limit.')
            self._later = 0
        page, self._entries = self._entries[:len(waiting)], self._entries[len(waiting):]
        self._waiting.update((r['serial'] or id_bytes(r['id']), r) for r in page)
        for serial, mid, *_ in waiting:
            r = self._waiting[serial or mid]
            if mid in self._partials or r['size'] <= self._hello.auto:
                self._download(r)

    def _download(self, entry):
        serial, mid = entry['serial'], id_bytes(entry['id'])
        require(not self.expired, Code.TIMEOUT)
        if self._path or 'air' in entry:
            require(0 < entry['size'] <= min(MAX_AIR, self._remaining), Code.QUOTA_EXCEEDED)
        if self._path:
            try:
                result = self.gateway.ask('GET', f'{self._path}/messages/{serial}')
            except RadioPostError as error:
                if not unavailable(error):
                    raise
                self._offline()
        if not self._path:
            result = self._waiting[serial or mid]
            if 'air' not in result:
                self._send(Pdu.NOTICE, text=f'Message {serial} is at the office only.')
                return
        air = decode(result['air'])
        message = radio_message(air)
        require(message.content_id == mid and len(air) == entry['size'])
        self._remaining -= len(air)
        offset = self._resume(self._partials.pop(mid, 0), air)
        extra = f.download_fields(entry, self.called)
        overhead = len(frame(Pdu.MSG, id=mid, offset=len(air), total=len(air), data=b'', serial=serial, **extra))
        room = self._peer_limit(self._hello.caps) - overhead - 4
        require(room > 0, Code.TOO_LARGE)
        size = len(air) if len(air) <= room else min(PIECE, room)
        display = SimpleNamespace(subject='', id=message.id)
        self._send_message(SimpleNamespace(air=air, id=mid, message=display), offset, serial or None, piece_size=size, **extra)

    def _on_proof(self, proof):
        self._in_session()
        require(self.upload)
        self.upload.proof(proof)

    def _on_msg(self, msg):
        self._in_session()
        if self.upload:
            return self.upload.upload(msg)
        require(msg.id in self._expected and msg.serial is None and msg.placement is msg.proof is None)
        source, total, held = expected = self._expected[msg.id]
        require(msg.total == total and msg.offset == held and msg.data and held + len(msg.data) <= total)
        require(self.peer_progress <= 8192, Code.QUOTA_EXCEEDED)
        self.store.keep_piece(source, msg.id, total, held, msg.data)
        expected[2] += len(msg.data)
        self.arriving = id_text(msg.id), expected[2], total
        if expected[2] != total:
            return
        del self._expected[msg.id]
        air = self.store.assembled(source, msg.id)
        try:
            message = radio_message(air)
            require(message.content_id == msg.id)
            require(lowercase(message.sender) == source, Code.NOT_AUTHORIZED)
            local = [] if self.online else self.store.local_users(message)
        except RadioPostError as error:
            self._failed.append([msg.id, int(error.code)])
        else:
            self.record['messages'].append(dict(id=message.id, air=encode(air)))
            item = dict(serial=0, id=message.id, air=encode(air), subject=message.subject, size=len(air),
                        priority=message.priority or 0, held=bool(message.held), third_party=False,
                        **{'from': message.sender})
            self.store.save(source, self.record, [(target, item) for target in local])
            self.received.append(message.id)
            self._complete.append(msg.id)
            if self.owner and self._can_receive and message.addressed_to(self.credential.address):
                self._submit()
                if msg.id in self._complete and self._deliver(message, air):
                    self._for_owner.add(msg.id)
            self._note(f'stored {message.id}')
        self.store.drop_pieces(source, msg.id)

    def _on_receipt(self, receipt):
        self._in_session()
        require(self.peer_progress <= 8192, Code.QUOTA_EXCEEDED)
        complete = set(receipt.complete or ())
        failed = dict(receipt.failed or ())
        before = len(self._picked)
        if self.network:
            if receipt.routes:
                self.network.contact(self.peer.operator, receipt.routes)
            for token in receipt.delivered or ():
                self.network.receive(token, peer=self.peer.operator)
        if self.link and receipt.delivered:
            waiting = {id_bytes(r['id']): r for serial, r in self._waiting.items() if serial not in self._picked}
            for mid in f.outcomes(self, receipt.delivered, self.link['domain'], waiting):
                self._picked.add(waiting[mid]['serial'])
                if not waiting[mid].get('awaiting'):
                    self.claims.pop(waiting[mid]['id'], None)
        for serial, r in self._waiting.items():
            if self.upload and serial not in self._picked and id_bytes(r['id']) in failed:
                self.store.delay(r, self.peer.operator, failed[id_bytes(r['id'])])
                continue
            if id_bytes(r['id']) in complete and serial not in self._picked:
                if self.upload:
                    self.store.taken(r)
                    self.claims.pop(r['id'], None)
                elif r['serial']:
                    self.record['pickups'].append(serial)
                else:
                    self.record.setdefault('local_pickups', []).append(r['id'])
                if self.owner and same_address(r['from'], self.credential.address):
                    self.owner.delivered(id_bytes(r['id']), self._personal_session(), self._source)
                self._picked.add(serial)
                self.sent.append(r['id'])
                self._note(f'collected {r["id"]}')
        if not self.upload and len(self._picked) != before:
            self.store.save(self._source, self.record)

    def _submit(self):
        messages, pickups = self.record['messages'], self.record['pickups']
        if not self.online or not (messages or pickups):
            return
        try:
            if messages:
                result = self.gateway.ask('POST', self._path + '/messages', dict(messages=messages))
                for mid, code in verdict(messages, result).items():
                    self._complete.remove(id_bytes(mid))
                    self._failed.append([id_bytes(mid), code])
                messages.clear()
                self.store.save(self._source, self.record)
            if pickups:
                self.gateway.ask('POST', self._path + '/pickups', dict(serials=pickups))
                pickups.clear()
            self.store.finish(self._source, self._session)
        except RadioPostError:
            self._offline()
            self._note('office report queued')

    def _receipt(self):
        records, refused = [], []
        if self.upload:
            self.upload.commit()
            f.send_receipts(self, self.upload.receipts, self._peer_limit(self._hello.caps))
            records = self.upload.records
            refused = self.upload.refused
        else:
            self._submit()
            if self._started_online and not self.online and self.record['messages']:
                pending = {id_bytes(item['id']) for item in self.record['messages']}
                self._failed.extend([mid, int(Code.POST_OFFICE_UNREACHABLE)]
                                    for mid in self._complete if mid in pending)
                self._complete = [mid for mid in self._complete if mid not in pending]
        partial = [[mid, n] for mid, (_, _, n) in self._expected.items() if n]
        while self._complete or self._failed or partial or records or refused:
            # Each list item costs at most 23 bytes, including a uint64.
            left = (self._peer_limit(self._hello.caps) - 16) // 23
            fields = {}
            for name, items in [('complete', self._complete), ('failed', self._failed), ('partial', partial),
                                ('records', records), ('refused_records', refused)]:
                if left and items:
                    fields[name] = items[:left]
                    del items[:left]
                    left -= len(fields[name])
            self._send(Pdu.RECEIPT, **fields)
        self._complete, self._failed = [], []

    def _in_session(self):
        super()._in_session()
        require(not self._closing and self.peer_progress <= 8192)

    def _on_request(self, request):
        self._in_session()
        self._turns += 1
        require(self._turns <= 64, Code.QUOTA_EXCEEDED)
        self._receipt()
        chosen = set(request.send or ()) | set(request.ids or ())
        if chosen - self._waiting.keys():
            self._send(Pdu.ERROR, code=int(Code.UNKNOWN_MESSAGE), fatal=False)
        for serial, entry in self._waiting.items():
            if serial in chosen:
                self._download(entry)
        if request.files:
            try:
                require(self._path, Code.POST_OFFICE_UNREACHABLE)
                files = [dict(serial=s, ref=encode(ref)) for s, ref in request.files]
                self.gateway.ask('POST', self._path + '/files', dict(files=files))
                text = 'Attachments requested. Collect them on the next call.'
            except RadioPostError as error:
                if self._path and unavailable(error):
                    self._offline()
                text = f'Attachments unavailable (code {int(error.code)}).'
            self._send(Pdu.NOTICE, text=text)
        if request.more:
            self._page([], [])
        self._send(Pdu.DONE)

    def link_lost(self):
        super().link_lost()
        if self.network:
            self.network.sent(self)
        try:
            if self.claims:
                self.gateway.release_claims(self.claims.values())
                self.claims.clear()
            if self._path:
                self.gateway.ask('DELETE', self._path)
        except RadioPostError:
            pass
        finally:
            self.store.active.discard(self._session)
        if self._for_owner:
            wanted, self._for_owner = self._for_owner, set()
            self._exchange(want=wanted)
            for mid in wanted:
                if air := self.owner.received_air(mid):
                    message = radio_message(air)
                    if message.content_id == mid:
                        self._deliver(message, air)

    def _on_apply(self, request):
        require(self.stage == 'waiting for HELLO')
        require(request.versions[0] <= VERSION <= request.versions[1], Code.UNSUPPORTED_VERSION)
        self._check_call(request.gateway)
        caller = call(request.caller)
        if request.application is None:
            require(lowercase(request.address.rpartition('@')[2]) == self.gateway.settings['domain'],
                    Code.REFUSED_BY_POLICY)
            self.store.applying(base_call(caller))
            body = {'as': caller, 'address': request.address, 'operator': request.operator,
                    'device': encode(request.device), 'signature': encode(request.signature)}
            if request.tag is not None:
                body['tag'] = encode(request.tag)
            else:
                body['name'] = request.name
            answer = self.gateway.ask('POST', 'radio-applications', body)
        else:
            answer = self.gateway.ask('GET', 'applications/ap_' + encode(request.application))
        status = ('pending', 'approved', 'declined', 'postcard').index(answer['status'])
        raw = decode(answer['credential']) if status == 1 else None
        keys = self.offices.keys[self.gateway.settings['domain']]
        data = frame(Pdu.APPLIED, status=status, application=decode(answer['application'][3:], 16),
                     expires=answer.get('expires'), credential=raw, text=answer.get('text'),
                     keys=[key.public for key in keys.values()], api=self.gateway.api, time=int(self.clock()))
        require(len(data) <= MIN_PDU + 2, Code.TOO_LARGE)
        self._out += data
        self.stage, self._closing = 'application answered', True
