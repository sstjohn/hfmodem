# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-3 sessions as byte engines: bytes from the link in, bytes for it out.

A session writes a whole turn at once, so a half-duplex modem changes direction
as seldom as the protocol allows. It never waits: `tick` tells it time passes,
and `done` tells its driver to hang up.
"""
import json
import os
import sqlite3
import time

from hfmodem.core import cbor
from .errors import Code, RadioPostError, code_name, malformed
from .identity import (RECEIVE, SEND, station_call, base_call, callsign, check_statement,
                       check_time, lowercase, statement)
from .message import COMPRESSIONS, id_bytes, id_text, open_air
from .store import Proof, Store
from .wire import (MAX_PDU, MIN_PDU, READY, SEND_CREDENTIAL, SIGN, Frames, Pdu, cut_subject, decode, encode)

VERSION = 1
CLIENT_ROLE = 0
#: A piece keeps its PDU under the 1,024 bytes every station takes, and is the
#: most a broken link can cost.
PIECE = 960
#: The largest air form taken; RP-2 §5 asks for 64 KiB at least.
MAX_AIR = 1 << 20
#: Fetched without asking; a caller sees the larger ones listed.
AUTO = 10_000
SILENCE_S = 300
RENEW_S = 30 * 86400
#: Whose pieces a caller's are: a download may resume through any station.
DOWNLOADS = 'downloads'


def _plain(line):
    """A log line that a peer's own text can't break in two."""
    return ''.join(letter if letter.isprintable() else ' ' for letter in line)


class Session:
    """What a caller and a station called have in common."""

    turn_due = False
    saves_finished = True

    def __init__(self, store, *, clock=time.time, monotonic=time.monotonic, random=os.urandom):
        self.store, self.clock, self.monotonic, self.random = store, clock, monotonic, random
        self.credential, self.device = store.credential, store.device
        if self.credential is None:
            raise ValueError('This station has no RadioPost credential yet.')
        self.offices = store.offices
        self.log_lines = []
        self.stage, self.failure, self.done = 'waiting for the link', '', False
        #: PDUs read from the peer.
        self.peer_progress = 0
        self.received, self.sent = [], []
        self._frames = Frames()
        self._out = bytearray()
        self._heard = None
        self._expected = {}
        self.written = 0
        self._sending = []
        self._message_end = 0
        self.arriving = None
        self._complete, self._failed = [], []
        self._session = None
        self._handlers = {kind: getattr(self, '_on_' + kind.name.lower(), None) for kind in Pdu}

    # -- driven by the link

    def start(self):
        self._heard = self.monotonic()
        self._open()
        return self._turn()

    def feed(self, data):
        if self.done or self.failure or not data:
            return b''
        self._heard = self.monotonic()
        if self.arriving and self.arriving[1] == self.arriving[2]:
            self.arriving = None
        self._frames.feed(data)
        try:
            while not self.done and not self.failure and (pdu := self._frames.next()) is not None:
                kind, fields = decode(pdu)
                self.peer_progress += 1
                handler = self._handlers[kind]
                if handler is None:
                    raise malformed(f'{kind.name} from this station')
                handler(fields)
        except RadioPostError as error:
            self._refuse(error)
        except (sqlite3.Error, OSError) as error:
            self._note(f'cannot keep mail: {error}')
            self._refuse(RadioPostError(Code.INTERNAL, 'this station cannot store mail now'))
        return self._turn()

    def tick(self, *, sending=False):
        """Time passes. Silence counts only while this station waits, so not
        while its own bytes are still going out."""
        if self.done or self._heard is None:
            return
        now = self.monotonic()
        if sending:
            self._heard = now
        elif now - self._heard >= SILENCE_S:
            self._note(f'nothing heard for {SILENCE_S} s')
            if not self._settled():
                self.failure = self.failure or code_name(Code.TIMEOUT)
            self._finish()

    def link_lost(self):
        """The modem ended the link; whatever was not receipted stays as it was."""
        if not self.done:
            if not self._settled():
                self.failure = self.failure or 'the link ended first'
            self._finish()

    # -- shared by both sides

    def _turn(self):
        out = bytes(self._out)
        if self._sending and self._sending[-1][1] > self.written:
            self._message_end = self.written + len(out)
        self.written += len(out)
        self._out.clear()
        return out

    def _send(self, kind, **fields):
        self._out += encode(kind, **fields)

    def _note(self, line):
        self.log_lines.append(_plain(line))

    def _finish(self):
        self.stage, self.done = ('failed' if self.failure else 'closed'), True

    def _refuse(self, error):
        self._note(f'refused: {error}')
        self._send(Pdu.ERROR, code=int(error.code), text=error.text[:200] or None, fatal=True)
        self._fail(str(error))

    def _fail(self, why):
        self.failure = _plain(why)
        self.stage = 'failed'

    def _on_error(self, error):
        about = f' about {id_text(error.id)}' if error.id else ''
        said = f'{code_name(error.code)}{f": {error.text}" if error.text else ""}{about}'
        self._note(f'peer: {said}')
        if error.fatal is not False:
            self._fail(f'peer: {said}')

    def _expect(self, source, content_id, total, held):
        self._expected[content_id] = [source, total, held]

    def _on_msg(self, msg):
        expected = self._expected.get(msg.id)
        if expected is None:
            if self.store.has(msg.id):
                # Our receipt was lost with an earlier link.
                return
            raise malformed('a message nobody asked for')
        source, total, held = expected
        if msg.offset == 0:
            self.store.drop_pieces(source, msg.id)
            held = 0
        if msg.total != total or msg.offset != held or not msg.data or held + len(msg.data) > total:
            raise malformed('a piece out of its place')
        self.store.keep_piece(source, msg.id, total, held, msg.data)
        expected[2] = held + len(msg.data)
        listed = next((entry for entry in getattr(self, 'waiting', ()) if entry[1] == msg.id), None)
        subject = listed[3] if listed else ''
        self.arriving = subject or id_text(msg.id), expected[2], total
        if expected[2] < total:
            return
        del self._expected[msg.id]
        air = self.store.assembled(source, msg.id)
        try:
            message = open_air(air)
            if message.content_id != msg.id:
                raise malformed('the content ID is another message\'s')
            self._check_recipient(message)
        except RadioPostError as error:
            self.store.drop_pieces(source, msg.id)
            self._failed.append([msg.id, int(error.code)])
            self._note(f'could not take a message: {error}')
            return
        new = self.store.receive(msg.id, air, self._session,
                                 third_party=bool(listed[6] & 8) if listed else None)
        self._stored(source, msg.id)
        self._complete.append(msg.id)
        if not new:
            return
        self.received.append(message)
        self.arriving = message.subject or message.id, total, total
        self._note(f'received {message.id} from {message.sender}')
        if status := self.store.signature_status(message):
            self._note(status)

    def _delivered(self, message):
        self.sent.append(message)
        self._note(f'delivered {message.id}')
        if status := self.store.signature_status(message, outgoing=True):
            self._note(status)

    def _stored(self, source, content_id):
        self.store.drop_pieces(source, content_id)

    def _check_recipient(self, message):
        if not message.addressed_to(self.credential.address):
            raise RadioPostError(Code.REFUSED_BY_POLICY, 'addressed to someone else')

    def _receipt(self):
        if self._complete or self._failed:
            self._send(Pdu.RECEIPT, complete=self._complete or None, failed=self._failed or None)
        self._complete, self._failed = [], []

    def _send_message(self, item, offset, serial=None, *, piece_size=PIECE, **fields):
        air = item.air
        # Count the fields after data for the progress meter.
        tail = 0 if serial is None else 1 + len(cbor.encode(serial))
        tail += sum(1 + len(cbor.encode(value)) for value in fields.values())
        for start in range(offset, len(air), piece_size):
            piece = air[start:start + piece_size]
            self._send(Pdu.MSG, id=item.id, offset=start, total=len(air), data=piece, serial=serial, **fields)
            end = self.written + len(self._out) - tail
            self._sending.append((end - len(piece), end, item.message.subject or item.message.id, start, len(air)))

    def sending(self, confirmed):
        """The air form at this link position, excluding framing and including resumed bytes."""
        if confirmed > self._message_end:
            return None
        for first, end, title, offset, size in reversed(self._sending):
            if confirmed >= first:
                return title, offset + min(end, confirmed) - first, size

    @staticmethod
    def _resume(offset, air):
        return offset if offset < len(air) else 0

    def _peer_limit(self, caps):
        return min((caps or {}).get(2, MIN_PDU), MAX_PDU)

    @staticmethod
    def _caps(renew=False):
        return {1: list(COMPRESSIONS), 2: MAX_PDU} | ({3: True} if renew else {})


def gateway(operator, called, receive=''):
    from hfmodem.core.public_data import data_root
    options = json.loads(receive or '{}')
    held = Store(data_root() / 'radiopost' / 'station.db')
    try:
        return Caller(held, called, operator=operator, direct=False, auto=options.get('auto', AUTO),
                      want=[id_bytes(value) for value in options.get('want', ())], send=options.get('send', True))
    except BaseException:
        held.close()
        raise


def queue_state(at, now, confirmed=False):
    if confirmed:
        return 'sent'
    return 'may have been dropped' if now - at >= 30 * 86400 else 'queued'


class Caller(Session):
    """The calling client: to another station, or to a gateway.

    Only `direct=False` allows a gateway's unsigned WELCOME. Otherwise
    the station called must prove who it is.
    `auto` is the largest message fetched unasked;
    `want` names larger ones, by content ID, to fetch as well.
    """

    def __init__(self, store, called, *, operator=None, direct=True, auto=AUTO, want=(), send=True,
                 outgoing=None, **kwargs):
        super().__init__(store, **kwargs)
        self.called = station_call(called)
        self.operator = callsign(operator or self.credential.operator)
        self.direct, self.auto, self.want = direct is not False, auto, frozenset(want)
        self.waiting = []
        self.online = None
        self.peer = None
        known = store.accounts(self.called) if self.direct else ()
        queue = (store.queued() if outgoing is None else outgoing) if send else ()
        if known:
            queue = [item for item in queue
                     if known.intersection(map(lowercase, item.waiting_for)) - item.message.email_targets]
        self._mail = {item.id: item for item in queue}
        if outgoing is None and not self.direct and store._get('offline ' + self.called):
            for mid, (_, at) in store.deferred().items():
                if queue_state(at, self.clock()) == 'queued':
                    self._mail.pop(mid, None)
        # Even the smallest offer occupies 16 bytes in HELLO.
        self._offers = [[item.id, len(item.air), item.priority] for item in self._mail.values()][:MIN_PDU // 16]
        self._accepted, self._pending, self._claimed, self._more = {}, set(), {}, 0
        self._pages = 0
        self._asked_more = self._proved = self._gave_credential = False

    def _statement(self, **form):
        signed = statement(self.credential.address, self.operator, self.called,
                           [offer[0] for offer in self._offers], **form)
        return signed, self.device.sign_statement(signed)

    def _keep_mine(self, proof):
        self.store.keep_proof(self._session, mine=Proof(self.credential.raw, *proof))

    def _open(self):
        now, self._nonce = int(self.clock()), self.random(8)
        self._session = self.store.begin_session('caller', self.called, now)
        by_hash = (self.store.met(self.called, self.credential) if self.direct
                   else self.store.gateway_holds(self.called))
        cursor = 0 if self.direct else self.store.cursor
        partials = [[content_id, held] for content_id, held in self._partials()]
        while True:
            signed = self._statement(time=now, nonce=self._nonce)
            hello = dict(versions=[VERSION, VERSION], role=CLIENT_ROLE, address=self.credential.address,
                         operator=self.operator, gateway=self.called, time=now, nonce=self._nonce,
                         offers=self._offers, cursor=cursor,
                         auto=self.auto, partials=partials or None,
                         caps=self._caps(not self.direct and self.credential.expires - now < RENEW_S),
                         credential=None if by_hash else self.credential.raw,
                         credential_hash=self.credential.hash if by_hash else None, signature=signed[1])
            # The peer's own limit is not known yet; what does not fit goes next time.
            if len(encode(Pdu.HELLO, **hello)) - 2 <= MIN_PDU or not (partials or self._offers):
                break
            (partials or self._offers).pop()
        if left := len(self._mail) - len(self._offers):
            self._note(f'{left} more message(s) wait for another call')
        self._send(Pdu.HELLO, **hello)
        self._claimed = dict(partials)
        self._keep_mine(signed)
        self.stage = 'HELLO sent'
        self._note(f'calling {self.called} as {self.operator}, offering {len(self._offers)} message(s)')

    def _partials(self):
        return self.store.partials(DOWNLOADS)

    def _on_welcome(self, welcome):
        if welcome.version != VERSION:
            raise RadioPostError(Code.UNSUPPORTED_VERSION)
        if welcome.status == SIGN:
            if self._proved or self.stage != 'HELLO sent':
                raise malformed('a second challenge')
            self._proved = True
            signed = self._statement(challenge=welcome.challenge)
            self._send(Pdu.AUTH, signature=signed[1])
            self._keep_mine(signed)
            self._note('signing the challenge: the clocks disagree')
        elif welcome.status == SEND_CREDENTIAL:
            if self._gave_credential or self.stage != 'HELLO sent':
                raise malformed('the credential was sent')
            self._gave_credential = True
            self._send(Pdu.CREDENTIAL, credential=self.credential.raw)
        elif welcome.status == READY:
            self._ready(welcome)
        else:
            raise malformed(f'WELCOME status {welcome.status}')

    def _ready(self, welcome):
        if self.stage == 'HELLO sent':
            self._first_welcome(welcome)
        elif not self._asked_more or self.stage != 'waiting for requested mail':
            raise malformed('a second WELCOME')
        self._pages += 1
        self._asked_more = False
        self._more = welcome.more
        listed = {entry[1] for entry in welcome.waiting}
        for content_id in self._claimed.keys() - listed:
            if self.store.has(content_id):
                self.store.drop_pieces(DOWNLOADS, content_id)
        for entry in welcome.waiting:
            serial, content_id, sender, subject, size, _, _ = entry
            if any(content_id == known[1] for known in self.waiting):
                continue
            self.waiting.append(entry)
            self._note(f'waiting: {id_text(content_id)} from {sender}, {subject!r}, {size} bytes')
            if self.store.has(content_id):
                self._complete.append(content_id)
            elif 0 < size <= MAX_AIR:
                # The peer starts where HELLO said our pieces end, or at 0 past the end.
                claimed = self._claimed.get(content_id, 0)
                self._expect(DOWNLOADS, content_id, size, claimed if claimed < size else 0)

    def _first_welcome(self, welcome):
        if self.direct or welcome.credential is not None or welcome.signature is not None:
            self._verify_called(welcome)
        else:
            self.store.gateway_holds(self.called, welcome.cached)
            self.store._set('offline ' + self.called, int(not welcome.online))
        self.online = welcome.online or self.peer is not None
        offered = {offer[0]: offer[1] for offer in self._offers}
        for content_id, offset in welcome.accept:
            if content_id not in offered:
                raise malformed('accepts a message not offered')
            self._accepted[content_id] = offset
        for content_id, code in welcome.decline:
            if content_id not in offered:
                raise malformed('declines a message not offered')
            self._accepted.pop(content_id, None)
            if code == Code.ALREADY_HAVE:
                self._taken(content_id)
            else:
                self._note(f'{self._mail[content_id].message.id} declined: {code_name(code)}')
        self.stage = 'receiving'

    def _check_recipient(self, message):
        # An office may address the mailbox through a distribution list.
        if self.direct or self.peer is not None:
            super()._check_recipient(message)

    def _verify_called(self, welcome):
        if welcome.credential is None or welcome.signature is None:
            if welcome.credential is welcome.signature is None:
                self._note(f'{self.called} answered unsigned. If you trust it with your whole queue, '
                           f'use rp mail {self.called} --gateway or list the call in ALE gateways.')
            raise RadioPostError(Code.CREDENTIAL_REQUIRED, 'the station called did not prove who it is')
        if welcome.online or welcome.more:
            raise malformed('a direct WELCOME must cover the whole list')
        need = SEND if welcome.waiting else 0
        peer = self.offices.verify(welcome.credential, self.clock(), need)
        signed = statement(peer.address, peer.operator, self.operator, [entry[1] for entry in welcome.waiting],
                           time=welcome.time, nonce=self._nonce)
        check_statement(signed, welcome.signature, peer, self.operator)
        self.peer = peer
        self.store.keep_proof(self._session, theirs=Proof(peer.raw, signed, welcome.signature))
        self._note(f'{self.called} is {peer.address}, operator {peer.operator}')
        if base_call(peer.operator) != base_call(self.called):
            self._note(f'warning: {self.called} answered with the credential of {peer.operator}')

    def _stored(self, source, content_id):
        """Keep the pieces, and so claim them in the next HELLO, until a WELCOME
        no longer lists the message: the peer then has our receipt. Until it does
        it sends the message again before it listens, and a link too short for
        that would never carry the receipt."""

    def _on_credential(self, given):
        """A renewed credential from the post office, by way of the gateway."""
        try:
            renewed = self.offices.verify(given.credential, self.clock())
            if renewed.address != self.credential.address:
                raise ValueError('it is another account\'s')
            self.store.keep_credential(renewed.raw)
        except ValueError as error:
            self._note(f'ignored a renewed credential: {error}')
        else:
            self._note('kept a renewed credential for the next call')

    def _on_notice(self, notice):
        self._note(f'{self.called}: {notice.text}')

    def _on_done(self, _):
        if self.stage == 'receiving':
            self._my_turn()
        elif self.stage == 'waiting for requested mail':
            self._last_turn()
        else:
            raise malformed('DONE out of turn')

    def _receipt(self):
        if self.peer is None:
            self.store.advance(max((entry[0] for entry in self.waiting if entry[1] in self._complete), default=0))
        super()._receipt()

    def _fail(self, why):
        # The caller hangs up after an error, whoever sent it.
        super()._fail(why)
        self.done = True

    def _my_turn(self):
        for content_id, offset in self._accepted.items():
            item = self._mail[content_id]
            if self.peer is not None and not item.message.addressed_to(self.peer.address):
                self._note(f'{item.message.id} is not for {self.peer.address}; it stays queued')
                continue
            self._send_message(item, self._resume(offset, item.air))
            self._pending.add(content_id)
        self._receipt()
        self._request(self.waiting)

    def _request(self, entries):
        wanted = [entry for entry in entries if entry[1] in self._expected
                  and (entry[4] <= self.auto or entry[1] in self.want)]
        more = bool(self._more) and self._pages < 64
        if wanted or more:
            serials = [entry[0] for entry in wanted if entry[0]]
            self._send(Pdu.REQUEST, send=serials or None, more=more or None,
                       ids=[entry[1] for entry in wanted if not entry[0]] or None)
            self._listed = len(self.waiting)
            self._asked_more = more
            self.stage = 'waiting for requested mail'
        else:
            self._send(Pdu.DONE)
            self.stage = 'waiting for receipts'
            self._close_if_settled()

    def _last_turn(self):
        self._receipt()
        if self._asked_more:
            self._more = 0
        self._request(self.waiting[self._listed:])

    def _on_receipt(self, receipt):
        for content_id in receipt.complete or ():
            if content_id in self._pending:
                self._pending.discard(content_id)
                self._taken(content_id)
        for content_id, code in receipt.failed or ():
            if content_id in self._pending:
                self._pending.discard(content_id)
                self._note(f'{self._mail[content_id].message.id} not taken: {code_name(code)}')
        self._close_if_settled()

    def _taken(self, content_id):
        """The peer holds it. A cut-off gateway only has it queued, so it is
        offered again later (RP-3 §5.5)."""
        message = self._mail[content_id].message
        if not self.online:
            self.store.defer(content_id, self.called, int(self.clock()))
            self._note(f'{message.id} is queued at {self.called}, not sent on yet')
        elif self.store.delivered(content_id, self._session, self.peer and self.peer.address):
            self._delivered(message)

    def _settled(self):
        return self.stage == 'waiting for receipts' and not self._pending

    def _close_if_settled(self):
        if self._settled():
            self._finish()


class Answerer(Session):
    """The station called, taking mail for its own account (RP-3 §10)."""

    def __init__(self, store, called, **kwargs):
        from ..core.config import HeldMail
        super().__init__(store, **kwargs)
        self.called = station_call(called)
        self.peer = None
        self._hello = self._challenge = None
        self.max_upload = getattr(store, 'held_mail', HeldMail()).rp_max_message_kb * 1024
        self._waiting = {}
        self._closing = False

    def _open(self):
        self.stage = 'waiting for HELLO'

    roles = (CLIENT_ROLE,)
    exact = False

    def _lookup(self, hello):
        return hello.credential if hello.credential is not None else self.store.cached(hello.credential_hash)

    def _on_hello(self, hello):
        if self._hello is not None:
            raise malformed('a second HELLO')
        self._hello = hello
        if not hello.versions[0] <= VERSION <= hello.versions[1]:
            raise RadioPostError(Code.UNSUPPORTED_VERSION)
        if hello.role not in self.roles:
            raise RadioPostError(Code.NOT_AUTHORIZED, 'this station does not forward mail')
        self._now, self._id = int(self.clock()), self.random(8)
        self._note(f'{hello.operator} calls for {hello.address}')
        raw = self._lookup(hello)
        if raw is None:
            self._welcome(SEND_CREDENTIAL)
            self.stage = 'waiting for the credential'
        else:
            self._authenticate(raw)

    def _on_credential(self, given):
        if self.stage != 'waiting for the credential':
            raise malformed('CREDENTIAL out of turn')
        self._authenticate(given.credential)

    def _signed(self, **form):
        hello = self._hello
        return statement(hello.address, hello.operator, hello.gateway, [offer[0] for offer in hello.offers],
                         **form)

    def _verify_caller(self, raw, need):
        return self.offices.verify(raw, self.clock(), need)

    def _authenticate(self, raw):
        hello = self._hello
        self._caller = self._verify_caller(raw, SEND if hello.offers else 0)
        if hello.credential_hash is not None and self._caller.hash != hello.credential_hash:
            raise RadioPostError(Code.CREDENTIAL_INVALID)
        if hello.signature is not None:
            signed = self._signed(time=hello.time, nonce=hello.nonce)
            check_statement(signed, hello.signature, self._caller, self.called, exact=self.exact)
            try:
                check_time(hello.time, hello.address, hello.nonce, int(self.clock()), self.store)
            except RadioPostError:
                self._note('the clocks disagree, or this call was heard before: asking for a signature')
            else:
                return self._ready(signed, hello.signature)
        self._challenge_caller()

    def _challenge_caller(self):
        self._challenge = self.random(16)
        self._welcome(SIGN, challenge=self._challenge)
        self.stage = 'waiting for AUTH'

    def _on_auth(self, auth):
        if self.stage != 'waiting for AUTH':
            raise malformed('AUTH out of turn')
        signed = self._signed(challenge=self._challenge)
        check_statement(signed, auth.signature, self._caller, self.called, exact=self.exact)
        self._ready(signed, auth.signature)

    def _welcome(self, status, **fields):
        self._send(Pdu.WELCOME, version=VERSION, session=self._id, status=status, time=self._now,
                   online=False, cached=status == READY and self._hello.credential_hash is not None, **fields)

    def _ready(self, signed, signature):
        hello, self.peer = self._hello, self._caller
        self._session = self.store.begin_session('called', hello.operator, self._now)
        self.store.keep_proof(self._session, theirs=Proof(self.peer.raw, signed, signature))
        accept, decline = [], []
        for content_id, size, _ in hello.offers:
            if content_id in self._expected:
                raise malformed('a message offered twice')
            if self.store.has(content_id):
                decline.append([content_id, int(Code.ALREADY_HAVE)])
            elif not 0 < size <= self.max_upload:
                decline.append([content_id, int(Code.TOO_LARGE)])
            elif not self.store.room(size):
                decline.append([content_id, int(Code.QUOTA_EXCEEDED)])
            else:
                held = self.store.held(self._source, content_id, size)
                accept.append([content_id, held])
                self._expect(self._source, content_id, size, held)
        mail = (self.store.queued(self.peer.address)
                if self.peer.flags & RECEIVE and self.credential.flags & SEND else [])
        limit = self._peer_limit(hello.caps)
        while True:
            waiting = [[item.serial, item.id, item.message.sender, cut_subject(item.message.subject),
                        len(item.air), item.priority, 0] for item in mail]
            mine = statement(self.credential.address, self.credential.operator, hello.operator,
                             [item.id for item in mail], time=self._now, nonce=hello.nonce)
            proof = Proof(self.credential.raw, mine, self.device.sign_statement(mine))
            start = len(self._out)
            self._welcome(READY, accept=accept, decline=decline, waiting=waiting, more=0, caps=self._caps(),
                          credential=proof.credential, signature=proof.signature)
            # One signature covers every message listed, so a list too long for
            # the peer's PDU waits in part for its next call.
            if len(self._out) - start - 2 <= limit or not mail:
                break
            del self._out[start:]
            mail.pop()
        self.store.keep_proof(self._session, mine=proof)
        self._waiting = {item.serial: item for item in mail}
        self._note(f'{hello.operator} is {self.peer.address}; {len(accept)} to receive, {len(mail)} to send')
        partials = dict(hello.partials or ())
        for item in mail:
            if item.id in partials or len(item.air) <= hello.auto:
                self._send_message(item, self._resume(partials.get(item.id, 0), item.air), item.serial)
        self._send(Pdu.DONE)
        self.stage = 'receiving'

    @property
    def _source(self):
        """Pieces join only within one account's uploads."""
        return lowercase(self._caller.address)

    def _in_session(self):
        if self.stage != 'receiving':
            raise malformed('out of turn')

    def _on_msg(self, msg):
        self._in_session()
        super()._on_msg(msg)

    def _on_receipt(self, receipt):
        self._in_session()
        ours = {item.id: item for item in self._waiting.values()}
        for content_id in receipt.complete or ():
            if content_id in ours and self.store.delivered(content_id, self._session, self.peer.address):
                self._delivered(ours[content_id].message)
        for content_id, code in receipt.failed or ():
            if content_id in ours:
                self._note(f'{ours[content_id].message.id} not taken: {code_name(code)}')

    def _on_request(self, request):
        self._in_session()
        self._receipt()
        chosen = [item for item in self._waiting.values()
                  if item.serial in (request.send or ()) or item.id in (request.ids or ())]
        for item in chosen:
            self._send_message(item, 0, item.serial)
        if request.files:
            self._send(Pdu.NOTICE, text='No attachments are held here.')
        self._send(Pdu.DONE)

    def _on_done(self, _):
        self._in_session()
        self._receipt()
        self._closing = True

    def _settled(self):
        return self._closing
