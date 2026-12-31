# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A Reticulum station with its own state machine, and a paced half-duplex channel.

The peer remembers the hash of every packet it hears and drops repeats, before
it looks at whether the link is open. It keeps links up after use, calls again
with new keys, and sends a reply on a link whose caller has identified.
"""
from hfmodem.lxmf import mail, wire
from hfmodem.lxmf.codec import pack, unpack
from hfmodem.lxmf.crypto import digest, seal
from hfmodem.lxmf.resource import Incoming, Outgoing, receipt
from hfmodem.lxmf.wire import Packet

REPEATABLE = {1, 3, 5, 8, 14, 250}
TURN = 3.


class Session:
    def __init__(self, link, now, *, node=False):
        self.link, self.node = link, node
        self.at = self.used = now
        self.open = link.caller and link.ready
        self.rtt = 0.
        self.who = None
        self.offers = {}
        self.sending = None


class Letter:
    def __init__(self, dest, raw, route):
        self.dest, self.raw, self.route = dest, raw, route
        self.state = 'waiting'
        self.tries = 0
        self.at = 0.
        self.session = None


class Peer:
    """`mail` holds what arrived, one entry per message that was new."""

    def __init__(self, identity, clock, *, bitrate=1200, node=None):
        self.identity, self.clock, self.bitrate = identity, clock, bitrate
        self.address = wire.destination(wire.DELIVERY, identity.public)
        self.node = wire.destination(wire.NODE, identity.public) if node is not None else None
        self.spool = node or {}
        self.seen = set()
        self.keys = {}
        self.sessions = {}
        self.calls = {}
        self.mail, self.ids = [], set()
        self.letters = []
        self.collecting = None
        self.queue = []
        self.dropped = 0
        self.looked = 0.

    def know(self, public):
        self.keys[wire.destination(wire.DELIVERY, public)] = public
        self.keys[wire.destination(wire.NODE, public)] = public

    def post(self, dest, content, route='direct'):
        letter = Letter(dest, mail.message(self.identity, dest, self.clock(), content), route)
        self.letters.append(letter)
        return letter

    def collect(self, node):
        self.collecting = dict(node=node, state='waiting', at=0., tries=0, session=None, step=None)

    @property
    def patience(self):
        return 4000/self.bitrate + 12

    def call(self, dest, cost=3.25):
        link = wire.Link.call(dest, self.keys[dest], cost)
        self.calls[link.id] = Session(link, self.clock())
        self.queue.append(link.request)
        return self.calls[link.id]

    def tick(self):
        now = self.clock()
        for ident, s in list(self.sessions.items()):
            if now-s.used > (180 if s.node else 1200):
                del self.sessions[ident]
            elif s.sending and now > s.sending['due']:
                self.resend(s)
        if now-self.looked < 4:
            return
        self.looked = now
        for letter in self.letters:
            if letter.state in ('waiting', 'calling', 'sent'):
                self.advance(letter)
                break
        job = self.collecting
        if job and job['state'] not in ('done', 'failed') and now >= job['at']:
            if job['tries'] >= 5:
                job['state'] = 'failed'
                return
            job.update(tries=job['tries']+1, at=now+self.patience, session=self.call(job['node']), state='calling')

    def resend(self, s):
        out = s.sending
        if out['tries'] >= 4 or not out['resource']:
            s.sending = None
            self.drop(s)
            if letter := out['letter']:
                letter.state, letter.session, letter.at = 'waiting', None, self.clock()
            return
        out['tries'] += 1
        self.offer(s)

    def drop(self, s):
        self.sessions.pop(s.link.id, None)
        self.queue.append(s.link.send(252, s.link.id))

    def advance(self, letter):
        now = self.clock()
        if letter.state == 'sent' or now < letter.at:
            return
        if letter.route == 'direct':
            for s in self.sessions.values():
                if s.open and (s.link.caller and s.link.request.dest == letter.dest
                               or s.who and wire.destination(wire.DELIVERY, s.who) == letter.dest):
                    letter.state = 'sent'
                    self.transfer(s, letter.raw, letter)
                    return
        if letter.tries >= 5:
            letter.state = 'failed'
            return
        letter.tries += 1
        letter.at = now + self.patience
        if letter.route == 'single':
            data, _ = seal(self.keys[letter.dest], letter.raw[16:])
            packet = Packet(0, letter.dest, data)
            letter.copies = [*getattr(letter, 'copies', ()), packet]
            self.queue.append(packet)
        else:
            letter.state = 'calling'
            self.call(letter.dest)

    def transfer(self, s, raw, letter=None, flag=0, query=None):
        out = s.sending = dict(letter=letter, tries=0, resource=None, packet=None)
        if len(raw) <= 431:
            out['packet'] = s.link.send(0, raw)
            out['due'] = self.clock() + max(6*s.rtt, 2*self.patience)
            self.queue.append(out['packet'])
        else:
            out['resource'] = Outgoing(s.link, raw, True, flag, query)
            self.offer(s)

    def offer(self, s):
        out = s.sending
        out['due'] = self.clock() + max(6*s.rtt, self.patience)
        self.queue.append(s.link.send(2, out['resource'].offer))

    def feed(self, raw):
        p = Packet.parse(raw, self.identity.hash)
        if p.context not in REPEATABLE and p.kind != 1:
            if p.hash in self.seen:
                self.dropped += 1
                return
            self.seen.add(p.hash)
        if p.kind == 1:
            self.know(wire.Peer.read(p).public)
        elif p.kind == 0 and p.dest == self.address:
            body, _ = self.identity.open(p.data)
            self.queue.append(p.proof(self.identity.ed))
            self.take_mail(self.address+body)
        elif p.kind == 3:
            for letter in self.letters:
                for sent in getattr(letter, 'copies', ()):
                    if sent.hash[:16] == p.dest:
                        sent.check(p, self.keys[letter.dest])
                        letter.state = 'delivered'
        elif p.kind == 2 and p.dest in (self.address, self.node):
            link, proof = wire.Link.answer(p, self.identity)
            self.sessions[link.id] = Session(link, self.clock(), node=p.dest == self.node)
            self.queue.append(proof)
        elif p.kind == 15 and p.context == 255 and p.dest in self.calls:
            self.connected(p)
        elif p.kind in (12, 15) and p.dest in self.sessions:
            self.linked(self.sessions[p.dest], p)

    def connected(self, p):
        s = self.calls.pop(p.dest)
        s.link.establish(p)
        s.open = True
        s.rtt = self.clock()-s.at
        s.used = self.clock()
        self.sessions[s.link.id] = s
        self.queue.append(s.link.send(254, pack(s.rtt)))
        job = self.collecting
        if job and job['session'] is s:
            self.queue.append(s.link.identify(self.identity))
            self.ask(s, 'list', [None, None])
        for letter in self.letters:
            if letter.state == 'calling' and letter.dest == s.link.request.dest:
                letter.state = 'sent'
                self.transfer(s, letter.raw, letter)
                break

    def ask(self, s, step, data):
        request = s.link.send(9, pack([self.clock(), mail.GET, data]))
        self.collecting.update(step=step, query=request.hash[:16], at=self.clock()+6*s.rtt+2*self.patience,
                               state='asked')
        self.queue.append(request)

    def linked(self, s, p):
        link, ctx = s.link, p.context
        if p.kind == 15:
            out = s.sending
            if out and (ctx == 5 and out['resource'] and p.data == out['resource'].proof
                        or ctx == 0 and out['packet'] and p.data[:32] == out['packet'].hash):
                if not ctx:
                    link.check(out['packet'], p)
                s.sending = None
                s.used = self.clock()
                if letter := out['letter']:
                    letter.state = 'delivered'
                    if link.caller:
                        self.queue.append(link.identify(self.identity))
            return
        if ctx == 250:
            return
        if not s.open:
            if ctx == 254 and type(unpack(link.decrypt(p.data))) is float:
                s.open, s.rtt = True, self.clock()-s.at
            return
        s.used = self.clock()
        if ctx == 1:
            self.part(s, p)
            return
        data = link.decrypt(p.data)
        if ctx == 252 and data == link.id:
            del self.sessions[link.id]
            if s.sending and (letter := s.sending['letter']):
                letter.state, letter.at = 'waiting', self.clock()
        elif ctx == 251:
            s.who = link.identified(data)
            self.know(s.who)
        elif ctx == 2:
            rx = Incoming(data)
            rx = s.offers.setdefault(rx.hash, rx)
            self.want(s, rx)
        elif ctx == 3 and s.sending and s.sending['resource']:
            s.sending['due'] = self.clock() + 8*(500*4+200)/self.bitrate + 4*self.patience
            self.queue += s.sending['resource'].requested(link, data)
        elif ctx == 0:
            self.queue.append(link.proof(p))
            self.arrived(s, data)
        elif ctx == 9:
            self.serve(s, p.hash[:16], data)
        elif ctx == 10:
            self.answered(s, *unpack(data))

    def want(self, s, rx):
        self.queue.append(s.link.send(3, rx.request(4)))

    def part(self, s, p):
        rx = next((r for r in s.offers.values() if r.accept(p.data)), None)
        if not rx:
            return
        if not rx.complete:
            if not rx.waiting:
                self.want(s, rx)
            return
        raw = rx.assemble(s.link.decrypt)
        del s.offers[rx.hash]
        self.queue.append(Packet(15, s.link.id, receipt(raw, rx.hash), 5))
        if rx.flags & 8:
            self.serve(s, rx.query, raw)
        elif rx.flags & 16:
            self.answered(s, *unpack(raw))
        else:
            self.arrived(s, raw)

    def arrived(self, s, data):
        if not s.node:
            self.take_mail(data)
            return
        for item in unpack(data)[1]:
            self.spool[digest(item[:-32])] = item[:-32]

    def take_mail(self, raw):
        msg = mail.Message.read(raw, self.keys.get(raw[16:32]))
        if msg.id not in self.ids:
            self.ids.add(msg.id)
            self.mail.append(msg)

    def serve(self, s, query, data):
        _, path, (wanted, delete, *_) = unpack(data)
        assert path == mail.GET
        if not s.who:
            result = 0xf0
        else:
            own = wire.destination(wire.DELIVERY, s.who)
            for mid in delete or ():
                self.spool.pop(mid, None)
            held = {k: v for k, v in self.spool.items() if v[:16] == own}
            result = list(held) if wanted is None else [held[k] for k in wanted if k in held]
        raw = pack([query, result])
        if len(raw) <= 431:
            self.queue.append(s.link.send(10, raw))
        else:
            self.transfer(s, raw, flag=16, query=query)

    def answered(self, s, query, result):
        job = self.collecting
        if not job or query != job.get('query'):
            return
        if result == 0xf0:
            self.drop(s)
            job.update(state='waiting', at=self.clock())
        elif job['step'] == 'list' and result:
            self.ask(s, 'fetch', [result, [], 32])
        elif job['step'] == 'fetch':
            for transient in result:
                body, _ = self.identity.open(transient[16:])
                self.take_mail(transient[:16]+body)
            self.ask(s, 'delete', [None, [digest(t) for t in result]])
        else:
            job['state'] = 'done'


class Air:
    """One frequency. A station waits for a clear channel and sends all it has in one transmission.

    `lose(index, sender, packet)` is asked once for each packet on the air.
    """

    def __init__(self, clock, *stations, lose=None, bitrate=1200):
        self.clock, self.stations, self.bitrate = clock, stations, bitrate
        self.lose = lose or (lambda *_: False)
        self.log = []
        self.lost = []
        self.free = clock()

    def step(self):
        ready = [s for s in self.stations if s.queue]
        if not ready:
            self.clock.now += .5
            for s in self.stations:
                s.tick()
            return
        src = ready[0]
        self.stations = [*(s for s in self.stations if s is not src), src]
        if hasattr(src, 'take'):
            packets = [Packet.parse(raw) for raw in src.take()]
        else:
            packets, src.queue = src.queue, []
        self.clock.now = max(self.clock.now, self.free) + TURN
        for p in packets:
            self.clock.now += 8*len(p.raw)/self.bitrate
            index = len(self.log)
            self.log.append((self.clock.now, src, p))
            if self.lose(index, src, p):
                self.lost.append(p)
                continue
            for dest in self.stations:
                if dest is not src:
                    dest.feed(p.raw)
        self.free = self.clock.now
        if hasattr(src, 'sent'):
            src.sent(self.clock.now)

    def run(self, seconds, until=None):
        end = self.clock.now + seconds
        while self.clock.now < end:
            if until and until():
                return
            self.step()
        assert not until, 'the contact did not finish'
