# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One active contact. The interface drains whole turns and reports when they finish.

Reticulum stations drop a packet whose hash they have seen, so each repeat is
sealed again. An answer to any earlier copy still counts.
"""
from dataclasses import dataclass
from enum import StrEnum
import time

from . import mail, plain, wire
from .codec import pack, unpack
from .crypto import digest, seal, short
from .resource import Incoming, Outgoing, receipt
from .wire import DELIVERY, NODE, Link, Packet, Peer, destination


class Mode(StrEnum):
    PRIVATE = 'private'
    OPEN = 'open'
    PLAIN = 'plain'


def remember(cache, key, value, bound=128):
    cache[key] = value
    if len(cache) > bound:
        del cache[next(iter(cache))]


@dataclass(frozen=True)
class Answered:
    """A link we answered that its caller has not used yet."""
    link: Link
    node: bool
    mode: Mode
    time: float
    packets: list


class Station:
    """Use Unix seconds throughout. A turn is take(), transmit, sent(end).

    send() or collect() starts a contact. Feed each received packet to feed()
    and call tick() when idle. The screen callback receives operator notices.
    After a delivery the link stays up for a moment in case the recipient has
    mail for us. A new contact ends an idle link.
    received contains newly committed mail only.
    """

    def __init__(self, store, name, *, mode='private', node=False, cost=None, enforce=False,
                 bitrate=150, clock=time.time, screen=print):
        self.store, self.identity = store, store.identity
        self.address = destination(DELIVERY, self.identity.public)
        self.node = destination(NODE, self.identity.public) if node else None
        self.name = name.encode()
        self.mode = self.active = Mode(mode)
        self.cost, self.enforce = cost, enforce
        self.clock, self.screen = clock, screen
        if not 5 <= bitrate < float('inf'):
            raise ValueError('invalid interface bitrate')
        self.bitrate = bitrate
        self.paths = {}
        self.keys = {}
        self.tags = {}
        self.seen = {}
        self.received = []
        self.queue = []
        self.turn = set()
        self.peer_open = False
        self.result = ''
        self.answered = {}
        self.calls = {}
        self.closed = {}
        self.assembly = plain.Assembly()
        self.status = 'idle'
        self.deadline = None
        self.link = None
        self.retry = None
        self.on_link = False
        self.reply = None
        self._warn()

    def _warn(self, mode=None):
        if (mode or self.active) == Mode.OPEN:
            self.screen(mail.WARNING)

    def _patience(self, count=1):
        """Time for a full packet or `count` parts, two turnarounds and the other station's queue."""
        return max(15, 12 + max(1, count)*4000/self.bitrate)

    @property
    def busy(self):
        """A transfer is under way, or the caller has its next step to send."""
        return bool(self.retry or self.link and self.owed
                    and self.clock()-max(self.last_sent, self.last_activity) < self._patience())

    @property
    def lingering(self):
        return bool(self.link and self.result)

    @property
    def takes_plain(self):
        return self.mode == Mode.PLAIN

    def listening(self, mode=None):
        """Override the station setting for the next incoming contact."""
        if self.busy:
            raise RuntimeError('contact in progress')
        if self.link:
            self.finish()
        self.active = Mode(mode or self.mode)
        self._warn()

    def announce(self, name=DELIVERY, *, answer=False, mode=None):
        if name not in (DELIVERY, NODE) or name == NODE and not self.node:
            raise ValueError('destination disabled')
        label = self.name + (b' - '+mail.WARNING.encode() if (mode or self.active) == Mode.OPEN else b'')
        now = self.clock()
        app = (mail.delivery_app(label, self.cost) if name == DELIVERY
               else mail.node_app(label, now, costs=self.store.costs))
        packet = wire.announce(self.identity, name, self.store.stamp(name), app, now, answer=answer)
        self.queue.append(packet)

    def _learn(self, packet):
        peer = Peer.read(packet)
        previous = self.paths.get(packet.dest)
        if previous and (previous[0].public != peer.public or previous[0].time >= peer.time):
            return
        data = unpack(peer.app)
        if not isinstance(data, list) or len(data) < (4 if peer.name == DELIVERY else 8):
            return
        if peer.name == DELIVERY:
            if not isinstance(data[2], list) or not (data[3] is None or
                    type(data[3]) in (int, float) and 0 <= data[3] <= 256):
                return
        elif (not isinstance(data[7], list) or len(data[7]) != 3 or type(data[7][0]) not in (float, int)
              or not 13 <= data[7][0] <= 31.5 or type(data[3]) not in (int, float)):
            return
        self._know(peer.public)
        remember(self.paths, packet.dest, (peer, self.clock()))
        if self.status == 'path' and self.wanted == packet.dest:
            try:
                self._start()
            except ValueError:
                self.finish('failed')

    def _know(self, public):
        remember(self.keys, destination(DELIVERY, public), public, 512)
        for msg in self.store.verify(public, self.clock(), self.cost or 0):
            self._verified(msg)

    def _verified(self, msg):
        self.received = [msg if m.id == msg.id else m for m in self.received]

    def peer(self, address):
        entry = self.paths.get(address)
        if entry and self.clock()-entry[1] < 7*mail.DAY:
            return entry[0]

    def compose(self, dest, content, title=b'', fields=None, *, mode=None, give_ticket=False):
        mode = Mode(mode or self.mode)
        fields = dict(fields or {})
        if mode != Mode.PRIVATE and (12 in fields or give_ticket):
            raise ValueError('tickets require private mail')
        now = self.clock()
        if give_ticket and (value := self.store.issue(dest, now)):
            fields[12] = value
        peer = self.peer(dest)
        cost = (unpack(peer.app)[3] or 0) if peer else 0
        tickets = self.store.tickets(dest, now, False) if mode == Mode.PRIVATE and cost else []
        return mail.message(self.identity, dest, now, content, title, fields, cost=cost,
                            ticket=tickets[0][1] if tickets else None)

    def send(self, raw, *, mode=None, via=None, opportunistic=False):
        msg = mail.Message.read(raw, self.identity.public)
        selected = Mode(mode or self.mode)
        if selected != Mode.PRIVATE and 12 in msg.fields:
            raise ValueError('tickets require private mail')
        if selected == Mode.PLAIN and via:
            raise ValueError('plain mail is direct only')
        self._begin(msg, via, selected, opportunistic)

    def collect(self, node, *, mode=None):
        selected = Mode(mode or self.mode)
        if selected == Mode.PLAIN:
            raise ValueError('collection needs a Reticulum link')
        self._begin(None, node, selected, False)

    def _begin(self, msg, node, mode, opportunistic):
        if node is not None and (not isinstance(node, bytes) or len(node) != 16):
            raise ValueError('invalid node address')
        if msg is None and node is None:
            raise ValueError('missing node address')
        self.listening(mode)
        self.message, self.via, self.opportunistic = msg, node, opportunistic
        self.status, self.result = 'starting', ''
        self.disclosures = []
        self.notice = None
        self.peer_open = False
        before = len(self.queue)
        try:
            if mode == Mode.OPEN:
                self.announce()
            self._start()
        except ValueError:
            del self.queue[before:]
            self.finish('failed')
            raise

    def _start(self):
        msg = self.message
        for address in ([msg.dest] if msg else []) + ([self.via] if self.via else []):
            if not self.peer(address):
                self.status, self.wanted = 'path', address
                self._wait(lambda: [wire.path_request(self.wanted, self.identity.hash)])
                return
        self.retry = self.deadline = None
        if msg:
            peer = self.peer(msg.dest)
            if peer.name != DELIVERY:
                raise ValueError('expected delivery address')
            self.recipient = peer
            cost = unpack(peer.app)[3] or 0
            if cost and not mail.Message.read(msg.wire, self.identity.public, cost).stamped:
                tickets = self.store.tickets(msg.dest, self.clock(), False) if self.active == Mode.PRIVATE else []
                raw = mail.message(self.identity, msg.dest, msg.time, msg.content, msg.title, msg.fields,
                                   cost=cost, ticket=tickets[0][1] if tickets else None)
                self.message = msg = mail.Message.read(raw, self.identity.public)
            self.payload = msg.wire
            if self.active == Mode.PLAIN:
                self.status = 'plain'
                self._wait(lambda: plain.split(msg.wire))
                return
            if not self.via and self.opportunistic and len(msg.wire)-16 <= 383:
                self.singles = {}
                self.status = 'single'
                self._wait(self._single)
                return
        if self.via:
            node = self.peer(self.via)
            if node.name != NODE:
                raise ValueError('expected propagation address')
            app = unpack(node.app)
            if msg:
                if not app[2]:
                    raise ValueError('node closed')
                transient, aes = mail.propagate(msg.wire, peer.public, peer.ratchet)
                if self.active == Mode.OPEN:
                    self.disclosures.append((digest(transient), aes))
                self.payload = mail.upload(transient, self.clock(), app[7][0])
                if len(self.payload) > 1000*app[3]:
                    raise ValueError('message exceeds node limit')
            peer = node
        elif self.active == Mode.OPEN:
            self.notice = self._notice(msg.dest)
        self.target = peer
        self.calls = {}
        self.status = 'calling'
        self._wait(self._call)

    def _single(self):
        peer, msg = self.recipient, self.message
        data, aes = seal(peer.public, msg.wire[16:], peer.ratchet)
        packet = Packet(0, msg.dest, data)
        self.singles[packet.hash] = packet, aes
        if self.active != Mode.OPEN:
            return [packet]
        return [packet, wire.disclosure([(ref, key) for ref, (_, key) in self.singles.items()])]

    def _call(self):
        link = Link.call(self.via or self.message.dest, self.target.public, self.target.cost)
        self.calls[link.id] = link, self.clock()
        return [link.request]

    def _session(self, link, node, opened):
        self.link, self.on_node = link, node
        self.last_sent = self.last_activity = self.clock()
        self.rtt = max(.001, self.last_activity-opened)
        self.identified = None
        self.identified_again = False
        self.incoming = self.outgoing = None
        self.offers = {}
        self.pending = {}
        self.queries = set()
        self.responses = {}
        self.proofs = {}
        self.disclosed = False
        self.told = node
        self.telling = self.peer_open = self.received_mail = False
        self.owed = not link.caller
        self.setup = []
        self.status = 'connected'

    def _wait(self, packets):
        """Send what packets() makes, and again if nothing answers it."""
        self.retry = packets
        self.attempts = 0
        self.deadline = None
        self.queue.extend(packets())

    def take(self):
        self.turn.clear()
        packets, self.queue = self.queue, []
        self.on_link |= bool(self.link) and any(p.dest == self.link.id for p in packets)
        return [p.raw for p in packets]

    def sent(self, end):
        if self.status in ('calling', 'single'):
            self._warn()
        if self.on_link:
            self.last_sent = end
        self.on_link = False
        if self.retry or self.lingering:
            count = len(self.incoming.waiting) if self.link and self.incoming else 1
            self.deadline = end + max(self._patience(count),
                                      60 if self.status == 'path' and self.bitrate < 2000 else 0)

    def tick(self):
        now = self.clock()
        if self.node:
            self.store.expire(now)
        for ident, old in list(self.answered.items()):
            if now-old.time >= 720:
                del self.answered[ident]
                if not self.link and not self.retry:
                    self.active = self.mode
        if self.deadline is not None and now >= self.deadline:
            if not self.retry:
                self.finish()
            elif self.attempts >= 4:
                self.finish('failed')
            else:
                self.attempts += 1
                self.deadline = None
                self.queue.extend(self.retry())
        elif self.link and not self.retry and now-max(self.last_sent, self.last_activity) >= 720:
            self.finish('timeout')

    @property
    def contact(self):
        return Mode.OPEN if self.link and self.peer_open else self.active

    def _notice(self, dest):
        return self.compose(dest, mail.WARNING.encode(), mode=Mode.OPEN)

    def _tell(self):
        """Send the peer our notice as mail. A called station can do so once the caller has identified."""
        if self.telling or not self.link.caller and not self.identified:
            return
        self.telling = True
        self._transfer(self.notice or self._notice(destination(DELIVERY, self.identified)))

    def _disclose(self, close=False):
        """Give out the AES half once the peer has been told, or as the link ends.

        Both ends of an open contact also announce it ahead of any mail.
        """
        if self.active != Mode.OPEN or not self.link:
            return
        if not self.told and not close:
            self._tell()
            return
        if not self.disclosed or close:
            self.queue.append(self.link.disclose())
            self.disclosed = True
        while self.disclosures:
            self.queue.append(wire.disclosure(self.disclosures[:12]))
            del self.disclosures[:12]

    def finish(self, status='closed', *, remote=False):
        if self.link:
            if not remote:
                self.queue.append(self._close(self.link))
                remember(self.closed, self.link.id, self.link, 8)
            self._disclose(True)
        self.link = self.incoming = self.outgoing = self.retry = self.deadline = None
        self.calls = {}
        self.disclosures = []
        self.status, self.result = self.result or status, ''
        self.active = self.mode

    @staticmethod
    def _close(link):
        return link.send(252, link.id)

    def feed(self, raw):
        """Drop unrelated, malformed and unauthenticated frames without answering."""
        try:
            packet = Packet.parse(raw, self.identity.hash)
            if packet.hash in self.turn:
                return
            if len(self.turn) < 512:
                self.turn.add(packet.hash)
            self._packet(packet)
        except ValueError:
            return

    def _packet(self, p):
        if p.kind == 1:
            self._learn(p)
        elif p.kind == 8 and p.dest == wire.PATH:
            addr, tag = wire.wanted_path(p)
            if addr in (self.address, self.node) and (addr, tag) not in self.tags:
                remember(self.tags, (addr, tag), True)
                self.announce(NODE if addr == self.node else DELIVERY, answer=True, mode=self._own())
        elif p.kind == 8 and p.dest == wire.PLAIN:
            if p.context == 5 and self.status == 'plain':
                plain.check(p, self.recipient.public, self.message.id)
                self.finish('delivered')
            elif (p.context in (0, 1) and (self.active == Mode.PLAIN or self.takes_plain and not self.busy)
                    and (raw := self.assembly.accept(p))):
                self.queue.append(plain.proof(self.identity, self._deliver(raw, Mode.PLAIN)))
        elif p.kind == 0 and p.dest == self.address and not p.context:
            self._sealed(p)
        elif p.kind == 3 and self.status == 'single':
            for packet, _ in self.singles.values():
                if packet.hash[:16] == p.dest:
                    packet.check(p, self.recipient.public)
                    self.finish('delivered')
                    break
        elif p.kind == 2 and p.dest in (self.address, self.node):
            self._answer(p)
        elif p.kind == 15 and p.context == 255 and p.dest in self.calls:
            self._connected(p)
        elif self.link and p.dest == self.link.id and p.kind in (12, 15):
            self._linked(p)
            self.last_activity = self.clock()
        elif p.kind == 12 and p.dest in self.answered:
            self._open(p)
        elif p.kind == 12 and p.dest in self.closed:
            self._closed(p)
        elif p.kind in (12, 15) and self.deadline and self.status in ('path', 'calling', 'single'):
            # Two other stations are talking. Call again once they have finished.
            self.deadline = max(self.deadline, self.clock()+self._patience())

    def _own(self):
        """The mode for a new contact. An idle link keeps its own."""
        return self.mode if self.link else self.active

    def _sealed(self, p):
        if self.busy:
            return
        if p.hash in self.seen:
            self.queue.append(self.seen[p.hash])
            return
        mode = Mode.OPEN if self._own() == Mode.OPEN else Mode.PRIVATE
        raw, aes = self.identity.open(p.data)
        self._deliver(self.address+raw, mode)
        proof = p.proof(self.identity.ed)
        remember(self.seen, p.hash, proof)
        self.queue.append(proof)
        if mode == Mode.OPEN:
            self._warn(mode)
            self.announce(mode=mode)
            self.queue.append(wire.disclosure([(p.hash, aes)]))
        if not self.link:
            self.active = self.mode

    def _answer(self, p):
        node = p.dest == self.node
        mode = self._own()
        if mode == Mode.PLAIN and node:
            mode = Mode.PRIVATE
        if mode == Mode.PLAIN or self.busy:
            return
        old = self.answered.get(wire.link_id(p))
        if old:
            self.queue.extend(old.packets)
            return
        if p.hash in self.seen:
            return
        link, proof = Link.answer(p, self.identity)
        remember(self.seen, p.hash, True)
        self._warn(mode)
        before = len(self.queue)
        self.queue.append(proof)
        if mode == Mode.OPEN:
            self.announce(NODE if node else DELIVERY, mode=mode)
        remember(self.answered, link.id, Answered(link, node, mode, self.clock(), self.queue[before:]), 8)

    def _open(self, p):
        """The caller holds the key, so our proof arrived whether or not its round trip did."""
        if self.busy or p.context in (1, 8, 250):
            return
        new = self.answered[p.dest]
        new.link.decrypt(p.data)
        del self.answered[p.dest]
        if self.link:
            self.finish()
        self.active, self.disclosures, self.notice = new.mode, [], None
        self._session(new.link, new.node, new.time)
        self._warn()
        self._linked(p)

    def _closed(self, p):
        """Repeat the close to a station that missed it."""
        link = self.closed[p.dest]
        if (self.busy or p.context == 1 or any(q.dest == p.dest for q in self.queue)
                or p.context not in (8, 250) and link.decrypt(p.data) and p.context == 252):
            return
        self.queue.append(self._close(link))

    def _connected(self, p):
        link, called = self.calls[p.dest]
        link.establish(p)
        self.calls = {}
        self._session(link, bool(self.via), called)
        self.setup = [lambda: link.send(254, pack(self.rtt))]
        if not self.on_node or not self.message:
            self.setup.append(lambda: link.identify(self.identity))
        if self.notice:
            self._tell()
        elif self.message:
            self._transfer(self.payload, 64 if self.on_node else 0)
        else:
            self._get([None, None], 'list')

    def _deliver(self, raw, mode=None):
        if raw[:16] != self.address:
            raise ValueError('wrong mailbox')
        mode = mode or (Mode.PRIVATE if self.link and self.on_node else self.contact)
        msg = self.store.receive(raw, self.keys.get(raw[16:32]), self.clock(), self.cost or 0, self.enforce, mode)
        if msg:
            self.received.append(msg)
            return msg.id
        return mail.Message.read(raw).id

    def _linked(self, p):
        link = self.link
        ctx = p.context
        if p.kind == 15:
            if not ctx and p.data[:-64] in self.pending:
                link.check(self.pending[p.data[:-64]], p)
                self._confirmed()
            elif ctx == 5 and self.outgoing and p.data == self.outgoing.proof:
                self._confirmed()
            return
        if ctx == 250:
            if not link.caller and p.data == b'\xff' and self.clock()-self.last_sent >= min(360, max(5, 206*self.rtt)):
                self.queue.append(link.keepalive())
            return
        if ctx == 8:
            if p.data in self.proofs:
                self.queue.append(self.proofs[p.data])
            return
        if ctx == 1:
            self._part(p)
            return
        data = link.decrypt(p.data)
        if ctx == 252 and data == link.id:
            self.finish('closed', remote=True)
            return
        if ctx == 254:
            seconds = unpack(data)
            if type(seconds) is not float or not 0 <= seconds < 86400:
                raise ValueError('invalid round trip')
            self.rtt = max(seconds, self.rtt)
            return
        if ctx == 251:
            public = link.identified(data)
            if self.identified and self.identified != public:
                raise ValueError('changed identity')
            self.identified = public
            self._know(public)
            if self.received_mail:
                self._disclose()
                self._reply()
        elif ctx == 2:
            incoming = Incoming(data)
            if incoming.hash in self.proofs:
                self.queue.append(self.proofs[incoming.hash])
                if incoming.query in self.responses:
                    self.queue.extend(self.responses[incoming.query]())
            elif not incoming.flags & 16 or incoming.query in self.queries:
                self.incoming = self.offers.get(incoming.hash, incoming)
                remember(self.offers, incoming.hash, self.incoming, 4)
                self._request_parts()
        elif ctx == 3 and self.outgoing:
            self.queue.extend(self.outgoing.requested(link, data))
            self.attempts = 0
            self.setup = []
        elif ctx == 4 and self.incoming and data[:32] == self.incoming.hash:
            block = unpack(data[32:])
            if isinstance(block, list) and len(block) == 2 and block[0] == 0:
                self.incoming.set_names(block[1])
                self._request_parts()
        elif ctx in (6, 7):
            self.finish('cancelled')
        elif ctx == 9:
            self._respond(p.hash[:16], data)
        elif ctx == 10:
            self._response(data)
        elif ctx == 0:
            if self._accept(data):
                self.queue.append(link.proof(p))
                self._disclose()
                self._reply()

    def _request_parts(self):
        link, window = self.link, 2 if self.bitrate < 300 else 4
        self._wait(lambda: [link.send(3, self.incoming.request(1 if self.attempts else window))])

    def _part(self, packet):
        rx = next((rx for rx in self.offers.values() if rx.accept(packet.data)), None)
        if not rx:
            return
        if not rx.complete:
            if rx is self.incoming and not rx.waiting:
                self._request_parts()
            return
        del self.offers[rx.hash]
        self.incoming = self.retry = self.deadline = None
        try:
            raw = rx.assemble(self.link.decrypt)
        except ValueError:
            self.queue.append(self.link.send(7, rx.hash))
            self.finish('cancelled')
            return
        proof = Packet(15, self.link.id, receipt(raw, rx.hash), 5)
        if rx.flags & 8:
            if short(raw) != rx.query:
                raise ValueError('wrong request id')
            self.queue.append(proof)
            self._respond(rx.query, raw)
        elif rx.flags & 16:
            if rx.query not in self.queries:
                raise ValueError('wrong response id')
            self.queue.append(proof)
            self._response(raw)
        elif self._accept(raw):
            self.queue.append(proof)
            self._disclose()
            self._reply()
        else:
            return
        remember(self.proofs, rx.hash, proof)
        remember(self.proofs, proof.hash, proof)

    def _transfer(self, raw, flag=0, query=None):
        link = self.link
        if len(raw) <= 431:
            def packets():
                packet = link.send({8: 9, 16: 10}.get(flag, 0), raw)
                if flag == 8:
                    self.queries.add(packet.hash[:16])
                elif flag != 16:
                    self.pending[packet.hash] = packet
                return [*(make() for make in self.setup), packet]
            if flag == 16:
                self.queue.extend(packets())
                return packets
            self.pending = {}
        else:
            compress = True
            if not self.on_node:
                peer = self.recipient if link.caller else (
                    self.peer(destination(DELIVERY, self.identified)) if self.identified else None)
                compress = peer is not None and 0 in unpack(peer.app)[2]
            out = Outgoing(link, raw, compress, flag, query)

            def packets():
                self.outgoing = out
                return [*(make() for make in self.setup), link.send(2, out.offer)]
        self._wait(packets)
        return packets

    def _confirmed(self):
        self.outgoing, self.pending = None, {}
        if self.queries:
            return
        if not self.incoming:
            self.retry = self.deadline = None
        if self.telling:
            self.telling, self.told = False, True
            self._disclose()
            if self.link.caller:
                self.setup = []
                self._transfer(self.payload)
            else:
                self._reply()
            return
        self._disclose()
        if self.link.caller:
            if self.on_node:
                self.finish('sent')
                return
            self.status = self.result = 'delivered'
            if not self.retry:
                self.deadline = self.clock() + self._patience()

    def _accept(self, data):
        if not self.on_node:
            if mail.Message.read(data).content == mail.WARNING.encode():
                self.told = self.peer_open = True
            self._deliver(data)
            self.received_mail = True
            self.owed = False
            return True
        if self.link.caller:
            self.finish('refused')
            return False
        error = self.store.hold(data, self.clock())
        if error:
            self.queue.append(self.link.send(0, pack([error])))
            self.finish('refused')
            return False
        self.owed = False
        return True

    def _reply(self):
        if self.reply and not self.telling and self.identified and not self.on_node and not self.link.caller:
            msg = mail.Message.read(self.reply, self.identity.public)
            if (msg.dest == destination(DELIVERY, self.identified)
                    and (self.contact != Mode.OPEN or 12 not in msg.fields)):
                self._transfer(self.reply)
                self.reply = None

    def _respond(self, query, data):
        if not self.on_node or self.link.caller:
            return
        if query in self.responses:
            self.queue.extend(self.responses[query]())
            return
        value = unpack(data)
        if not isinstance(value, list) or len(value) != 3 or value[1] != mail.GET:
            return
        dest = destination(DELIVERY, self.identified) if self.identified else None
        result = self.store.get(dest, value[2], self.clock())
        self.outgoing = self.retry = self.deadline = None
        self.owed = bool(result)
        remember(self.responses, query, self._transfer(pack([query, result]), 16, query), 8)
        self._disclose()

    def _get(self, data, step):
        self.step = step
        raw = pack([float(self.clock()), mail.GET, data])
        query = short(raw)
        self.queries = {query}
        self._transfer(raw, 8, query)

    def _response(self, data):
        if not self.on_node or not self.link.caller or not self.queries:
            return
        value = unpack(data)
        if not isinstance(value, list) or len(value) != 2 or value[0] not in self.queries:
            return
        result = value[1]
        if result == 0xf0 and self.step == 'list' and not self.identified_again:
            self.identified_again = True
            self.setup = [lambda: self.link.identify(self.identity)]
            self._get([None, None], 'list')
            return
        if not isinstance(result, list):
            self.finish('refused')
            return
        self.outgoing = None
        self.queries = set()
        self.setup = []
        self._disclose()
        if self.step == 'list' and result:
            if not all(isinstance(mid, bytes) and len(mid) == 32 for mid in result):
                raise ValueError('invalid transient list')
            self.wanted = result[:900]
            self._get([self.wanted, [], 32], 'fetch')
        elif self.step == 'fetch':
            delete = []
            for transient in result:
                if not isinstance(transient, bytes) or digest(transient) not in self.wanted:
                    continue
                try:
                    raw, _ = self.identity.open(transient[16:])
                    self._deliver(transient[:16]+raw)
                except ValueError:
                    continue
                delete.append(digest(transient))
            if delete:
                saved = set(delete)
                remaining = [mid for mid in self.wanted if mid not in saved]
                if remaining:
                    self.wanted = remaining
                    self._get([remaining, delete, 32], 'fetch')
                else:
                    self._get([None, delete], 'delete')
            else:
                self.finish('incomplete')
        else:
            self.finish('collected')
