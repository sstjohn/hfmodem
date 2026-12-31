# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One link, with custody of the copies it offers until the peer answers."""
from dataclasses import replace
import hashlib
import json

from ..radiopost import session
from ..radiopost.identity import lowercase, same_address
from ..radiopost.message import display_body, open_air
from . import cross
from .address import NETWORKS, Box, rp_account, to_rp_wire, wl_address
from .room import Filed, Room, target, winlink


def _remaining(message, recipients):
    headers = [(k, v) for k, v in message.headers
               if k.lower() not in ('to', 'cc') or wl_address(v) in recipients]
    if {wl_address(v) for k, v in headers if k.lower() in ('to', 'cc')} != recipients:
        raise ValueError(f'Queued recipients changed: {message.mid}')
    if not any(k.lower() == 'to' for k, _ in headers):
        # B2F requires a To even when only carbon copies remain.
        first = next(i for i, (k, _) in enumerate(headers) if k.lower() == 'cc')
        headers[first] = ('To', headers[first][1])
    reduced = replace(message, headers=headers)
    mid = hashlib.sha256(reduced.render()).hexdigest()[:12].upper()
    reduced.headers = [(k, mid if k.lower() == 'mid' else v) for k, v in headers]
    return winlink(reduced, operator=True)


class Door:
    def __init__(self, room, net, me, peer, *, proven=False, country='', radio=''):
        self.room, self.net, self.me, self.peer = room, net, me, peer
        self.proven, self.country = proven, country
        self.radio = peer if radio == '' else radio
        self.direct = True
        self.claims = {}
        self.sent = set()

    def known(self, native):
        return self.room.known(self.net, native)

    def offer(self):
        if NETWORKS[self.net].peer != 'call' and not self.proven:
            return []
        address = rp_account(self.peer) if self.net == 'rp' else Box(self.net, self.peer.upper() if NETWORKS[self.net].peer == 'call' else self.peer)
        return self._track(self.room.waiting(address, for_door=self.net, radio=self.radio))

    def _track(self, items):
        for item in items:
            self.claims.setdefault(item.native, []).append(item)
        return items

    def took(self, item, outcome, **details):
        self.room.settle(item.copy_id, outcome, station=self.peer, **details)
        self._forget(item)

    def _forget(self, item):
        self.claims[item.native].remove(item)
        if not self.claims[item.native]:
            del self.claims[item.native]

    def progress(self, native):
        if native in self.sent:
            return
        for item in self.claims.get(native, ()):
            self.room._progress(item.copy_id, self.net, len(item.raw), self.peer)
        self.sent.add(native)

    def arrived(self, native_obj):
        if self.net == 'wl':
            msg, block = native_obj
            draft = winlink(msg, block)
            with self.room._change():
                forward = (self.direct and draft.to
                           and all(b.net == 'email' for b in (*draft.to, *draft.cc)))
                if forward and draft.sender != Box('wl', self.peer.upper()):
                    return Filed(None, {b:'The sender must match the caller.' for b in (*draft.to, *draft.cc)})
                draft_for_room = draft if forward else replace(draft, to=(self.me,), cc=())
                filed = self.room.file(draft_for_room, door='wl', peer=self.peer)
                if filed.ok:
                    self.room.drop_partial(msg.mid)
                    if not filed.duplicate:
                        for box in (*draft.to, *draft.cc):
                            if box != self.me:
                                self.room._remember(box, 'mail')
                return filed
        if self.net == 'rp' and self.proven:
            air, proof = native_obj
            msg = open_air(air)
            new = self.room.receive(msg.content_id, air, proof, add_proof=True)
            ident, = self.room._rows("SELECT id FROM message WHERE form='rp' AND native=?", msg.content_id.hex())[0]
            return Filed(ident, {self.me:''}, not new)
        return Filed(None, {self.me:'No permission to leave mail here.'})

    def winlink(self, messages, *, direct, carry=True, called=False):
        """Claim the queue entries in this flight. Named files outside it pass through.

        Not every gateway greets as Winlink. A message named for a call goes to the station called."""
        from ..winlink.session import Packed
        from ..winlink.lzhuf import decompress
        from ..winlink.message import Message
        self.direct = direct
        ready = []
        with self.room._change():
            rows = {}
            for row in self.room.outbox():
                if row['form'] == 'wl':
                    rows.setdefault(row['native'], []).append(row)
            messages = list(messages)
            named = {m.mid for m in messages}
            for mid, group in rows.items():
                row = group[0]
                if (carry and row['operator'] and mid not in named
                        and row['state'] in ('waiting', 'unconfirmed')
                        and (not direct or target(row) == Box('wl', self.peer.upper()))):
                    messages.append(Message.parse(decompress(row['raw'])))
            for msg in messages:
                if msg.mid in rows and rows[msg.mid][0]['operator'] and (not carry or isinstance(msg, Packed)):
                    continue
                if isinstance(msg, Packed) and msg.recipients and not direct:
                    continue
                if isinstance(msg, Packed) or msg.mid not in rows:
                    ready.append(msg)
                    continue
                copies = rows[msg.mid]
                personal = direct and not (called and msg.mid in named
                                           and all(target(r) != Box('wl', self.peer.upper()) for r in copies))
                group = [r for r in copies if r['state'] in ('waiting', 'unconfirmed')
                         and r['route'] in ('', 'direct' if personal else 'gateway') and r['why'] != 'paused'
                         and (r['expires'] is None or r['expires'] > self.room._now())]
                if personal:
                    group = [r for r in group if target(r) == Box('wl', self.peer.upper())]
                if not group or not personal and any(r['state'] == 'offered' for r in copies):
                    continue
                mid, blob = msg.mid, copies[0]['raw']
                if msg.render() != decompress(blob):
                    raise ValueError(f'Queued message changed: {mid}')
                if not personal and len(group) != len(copies):
                    draft = _remaining(msg, {target(r) for r in group})
                    mid, blob = draft.native, draft.raw
                items = self.room._claim(group, radio=self.radio)
                if items:
                    self._track([item._replace(native=mid, raw=blob) for item in items])
                    ready.append(Packed(mid, msg.subject, blob, int.from_bytes(blob[2:6], 'little'), (),
                                        msg.mid if mid != msg.mid else ''))
        return ready

    def finish(self, link=None):
        for native, items in list(self.claims.items()):
            outcome = 'unconfirmed' if native in self.sent else 'dropped'
            kind = 'direct'
            if link is not None:
                kind = 'direct' if link.peer_to_peer else 'gateway'
                if getattr(link, 'role', '') == 'answering':
                    kind = 'hold'
                offer = next((m for m in link.proposals if m.mid==native), None)
                if offer:
                    if offer.confirmed:
                        outcome = 'taken'
                    elif offer.status == 'duplicate':
                        outcome = 'duplicate'
                    elif offer.status == 'rejected':
                        outcome = 'refused'
                    elif offer.status in ('sent', 'held') and link.unkeyed:
                        if offer.span[1] > link.traffic().queued_total - len(link.unkeyed):
                            outcome = 'dropped'
            for item in items.copy():
                size = len(item.raw) if native in self.sent and outcome != 'dropped' else 0
                self.took(item, outcome, bytes=size, kind=kind)


def post_offers(room, called, direct, offer=(), *, preview=False):
    from .route import gateway_block, queued_at
    rows = [r for r in room.outbox(open_only=True, offer=offer) if r['form'] == 'rp']
    offline = not direct and room._get('offline ' + called)
    blocked = set()
    for row in rows:
        eligible = not cross.blocked(room, row, called) if preview else cross.eligible(room, row, called)
        if (not eligible or row['state'] == 'offered' or offline and queued_at(room, row)
                or not direct and gateway_block(room, row)):
            blocked.add(row['native'])
    known = room.accounts(called) if direct and called else ()
    return [r for r in rows if r['native'] not in blocked
            and (not direct or r['route'] != 'gateway')
            and (not known or lowercase(to_rp_wire(target(r))) in known)]


class _Post:
    """The signed list and its claims are frozen in the same transaction."""

    def _open(self):
        self.door = Door(self.store, 'rp', rp_account(self.credential.address), self.called)
        with self.store._change():
            if isinstance(self, session.Caller):
                rows = post_offers(self.store, self.called, self.direct, self.offer)
                available = {r['native'] for r in rows}
                self._offers = [o for o in self._offers if o[0].hex() in available]
                super()._open()
                offered = {o[0].hex() for o in self._offers}
                self.store.post_call({mid.hex(): hashlib.sha256(self._mail[mid].air).hexdigest()
                                      for mid, *_ in self._offers})
                self.door._track(self.store._claim([r for r in rows if r['native'] in offered], radio=self.called))
            else:
                super()._open()

    def _claim_mail(self, queue, address):
        eligible = {item.id.hex() for item in queue}
        rows = [r for r in self.store.outbox(open_only=True)
                if r['form'] == 'rp' and r['route'] != 'gateway' and r['native'] in eligible
                and same_address(address, to_rp_wire(target(r)))]
        self.door._track(self.store._claim(rows, radio=self._hello.operator))

    def _send_message(self, item, *args, **kw):
        super()._send_message(item, *args, **kw)
        self.door.progress(item.id.hex())

    def _on_receipt(self, receipt):
        if isinstance(self, session.Answerer):
            self._in_session()
        for mid, code in receipt.failed or ():
            native = mid.hex()
            if native in self.door.sent and mid not in (receipt.complete or ()):
                for item in list(self.door.claims.get(native, ())):
                    self.door.took(item, 'refused', bytes=len(item.raw), detail=session.code_name(code))
        super()._on_receipt(receipt)
        if receipt.delivered:
            from ..rpoffice.carriage import receipt_data
            from ..rpoffice.common import BAD
            from .room import office_delivery
            for token in receipt.delivered:
                try:
                    host, mid, accepted, _, _, checked = receipt_data(token, self.offices, self.clock())
                except BAD:
                    continue
                if checked:
                    with self.store._change() as db:
                        office_delivery(db, mid, host, accepted, token, self.store._now())

    def _finish(self):
        super()._finish()
        if hasattr(self, 'door'):
            self.door.finish()


class Caller(_Post, session.Caller):
    def __init__(self, store, called, *, offer=None, **options):
        self.offer = set(offer or ())
        if offer is not None:
            options['outgoing'] = [item for item in store.queued(offer=self.offer) if item.id.hex() in self.offer]
        super().__init__(store, called, **options)

    def _partials(self):
        return [(mid, held) for mid, held in super()._partials() if self.auto or mid in self.want]

    def _first_welcome(self, welcome):
        from ..radiopost.errors import Code, code_name
        super()._first_welcome(welcome)
        for mid, code in welcome.decline:
            if code in (Code.REFUSED_BY_POLICY, Code.TOO_LARGE, Code.NOT_AUTHORIZED):
                for item in list(self.door.claims.get(mid.hex(), ())):
                    if self.store._rows('SELECT 1 FROM rendering WHERE copy=?', item.copy_id):
                        self.door.took(item, 'refused', detail=code_name(code))

    def _taken(self, content_id):
        if content_id.hex() in self.door.claims:
            super()._taken(content_id)

    def _verify_called(self, welcome):
        super()._verify_called(welcome)
        self.door.peer = self.peer.address
        self.door.proven = True
        with self.store._change() as db:
            own = {r['copy_id'] for r in self.store.outbox(open_only=True, offer=self.offer) if r['form'] == 'rp'
                   and r['route'] != 'gateway' and same_address(self.peer.address, to_rp_wire(target(r)))
                   and cross.eligible(self.store, r, self.peer.operator)}
            for group in list(self.door.claims.values()):
                for item in group.copy():
                    if item.copy_id not in own:
                        self.store._release(db, self.store._token, self.store._now(), copy_id=item.copy_id)
                        self.door._forget(item)

    def _my_turn(self):
        if self.peer is not None:
            self._accepted = {mid: offset for mid, offset in self._accepted.items()
                              if mid.hex() in self.door.claims}
        super()._my_turn()

    def _fail(self, why):
        super()._fail(why)
        if hasattr(self, 'door'):
            self.door.finish()


class Answerer(_Post, session.Answerer):
    def _on_msg(self, msg):
        count = len(self.received)
        super()._on_msg(msg)
        if len(self.received) > count and not self.store.mail.carry:
            message = self.received[-1]
            if same_address(message.sender, self.peer.address) and cross.reply_to(
                    self.store, rp_account(message.sender), message.subject, display_body(message), message.reply_to):
                self._send(session.Pdu.NOTICE, text='Reply kept here. ' + cross.NO_CARRY)

    def _ready(self, signed, signature):
        with self.store._change():
            self.store._radio = self._hello.operator
            try:
                super()._ready(signed, signature)
            finally:
                self.store._radio = ''
            self.door.peer = self.peer.address
            self._claim_mail(self._waiting.values(), self.peer.address)
            for native in self.door.sent:
                for item in self.door.claims.get(native, ()):
                    self.store._progress(item.copy_id, 'rp', len(item.raw), self.peer.address)


def gateway(operator, called, receive=''):
    from ..radiopost.message import id_bytes
    from ..radiopost.session import AUTO
    options = json.loads(receive or '{}')
    held = Room.open()
    try:
        return Caller(held, called, operator=operator, direct=options.get('direct', False),
                      auto=options.get('auto', AUTO), offer=options.get('offer'), send=options.get('send', True),
                      want=[id_bytes(value) for value in options.get('want', ())])
    except BaseException:
        held.close()
        raise


class ChatMail:
    """One CHAT session, with at most one claimed VMail awaiting its answer."""

    def __init__(self, session):
        self.session = session

    def waiting(self, peer):
        s = self.session
        store = s.mailbox
        if not store.available:
            return []
        with store.change():
            pending = store.pending(s.client.mycall, peer)
            return [store.take(pending[0]['id'], peer=peer)] if pending else []

    def handed(self, copy_id, ack):
        s = self.session
        s.mailbox.outcome(copy_id, ack, s.mail_ack.reason, s.peer)
        if ack and (s.mail_ack.kind != 'direct' or ack != 'SMR'):
            s.say(f'VMail {copy_id}: {"delivered (SMR)" if ack == "SMR" else ack + "; kept in the queue"}')

    def arrived(self, peer, vmail):
        from ..contact.mail_parking import RefusedMail
        from ..contact.vchat import canonical_call
        from ..core.session_transcript import Said
        from .address import parse
        s = self.session
        store = s.mailbox
        pactor = s.link.profile.name == 'pchat'
        try:
            mine = canonical_call(s.client.mycall)
            to = vmail.recipient
            if to and (':' in to or '@' in to):
                box = parse(to)
                if box.net != 'chat':
                    if vmail.sender and canonical_call(vmail.sender) != canonical_call(peer):
                        raise ValueError('The sender must match the caller.')
                    with store.change():
                        store.carry(peer, vmail, box)
                    return True
                to = box.name
            if to and canonical_call(to) != mine:
                if pactor:
                    return False
                return s.parking.deposit(replace(vmail, recipient=to))
            with store.change():
                duplicate = store.duplicate(mine, peer, vmail, across_relays=True)
                if not duplicate:
                    record = store.store('in', mine, peer, vmail, dial_hz=s.flow.dial, snr=s.client.snr)
                    n = len(store.entries())
        except RefusedMail:
            raise
        except (OSError, ValueError, KeyError) as error:
            s.say(f'VMail could not be saved; {"not acknowledged" if pactor else "custody refused (SMF)"}: {error}')
            if not pactor:
                notice = cross.NO_CARRY if str(error).startswith(cross.NO_CARRY) else ''
                raise RefusedMail('SMF', notice) from None
            return False
        if duplicate:
            s.mail_collection.arrived()
            s.say(f'VMail {duplicate} repeated by {peer}; already saved; /vmail {duplicate} reads it')
            return True
        if record is None:
            s.mail_collection.arrived()
            s.say(f'VMail from {peer} accepted for forwarding')
            return True
        via = f' via {peer}' if vmail.sender else ''
        s.say(Said(f'VMail {n} from {record["from"]}{via}: ', vmail.subject or '(no subject)',
                   f' ({len(vmail.body)} characters); /vmail {n} reads it'))
        s.emit('vmail', direction='in', peer=peer, id=record['id'], subject=vmail.subject)
        s.mail_collection.received()
        if s.away:
            s.new_vmails += 1
        return True
