# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station mail over a one-hop LXMF contact."""
from dataclasses import replace
import time

from ..lxmf import Station, Store, wire
from ..lxmf.codec import unpack
from ..lxmf.mail import WARNING, Message
from . import evidence
from .address import NETWORKS, Box, parse, show
from .room import Draft, target

DEFAULT_MODE = {False: 'private', True: 'plain'}


def mode(settings, box, carried=False):
    """The contact a copy goes out on. Mail carried for others opens only to its own recipient."""
    chosen = settings.mode
    if chosen == 'auto':
        chosen = ('open' if show(box) in settings.open else
                  DEFAULT_MODE[not settings.via and show(box) in settings.hfmodem])
    return 'private' if chosen == 'open' and carried and settings.via else chosen


def contact(room, row):
    """One word for how a message crossed, or will cross. Empty when unknown."""
    if row['form'] != 'lx' or not room.mail.lx:
        return ''
    if known := room.lx.store.mode(bytes.fromhex(row['native'])):
        return known
    waiting = row['box'] == 'out' and row['state'] in ('waiting', 'offered', 'unconfirmed')
    return mode(room.mail.lx, target(row), bool(row['operator'])) if waiting else ''


def spell(chosen):
    return f'{chosen.capitalize()}. {evidence.CONTACT[chosen]}'


def mailbox(address):
    return Box('lx', address.hex())


def resolve(room, text):
    try:
        box = parse(text)
    except ValueError:
        if not text.lower().startswith('lx:') or not text[3:].strip():
            raise
        matches = [Box(*r[:3]) for r in room.book() if r['net'] == 'lx'
                   and r['card'].casefold() == text[3:].casefold()]
        if len(matches) != 1:
            raise ValueError('Choose one Reticulum mailbox from mail book.') from None
        return matches[0]
    if box.net != 'lx':
        raise ValueError('Give a Reticulum mailbox.')
    return box


def text(raw):
    return Message.read(raw).content.decode('utf-8', 'replace')


class Contact(Station):
    receipt = b''
    resource = False
    item = None
    ax25 = False

    def __init__(self, room, *, clock=time.time):
        self.room = room
        self.settings = cfg = room.mail.lx
        held = room.held_mail
        self.path = room.path.with_name('reticulum.db')

        def accepts(dest, size):
            return held.serves(mailbox(dest)) and size <= held.max_message_kb * 1024

        store = Store(self.path, accepts=accepts, keep_days=held.keep_days,
                      capacity=held.space_mb << 20, entries=held.max_messages)
        super().__init__(store, cfg.name, mode='private' if cfg.mode == 'auto' else cfg.mode,
                         node=cfg.node, clock=clock)
        store.db.execute("""CREATE TABLE IF NOT EXISTS heard(
            address BLOB PRIMARY KEY, name TEXT, kind TEXT, packet BLOB, at REAL)""")
        store.db.execute('CREATE TABLE IF NOT EXISTS ax25(address BLOB PRIMARY KEY)')
        for dest, raw, at in store.db.execute('SELECT address,packet,at FROM heard ORDER BY at'):
            super()._learn(wire.Packet.parse(raw))
            if dest in self.paths:
                self.paths[dest] = self.paths[dest][0], at

    def _learn(self, packet):
        before = self.paths.get(packet.dest)
        super()._learn(packet)
        entry = self.paths.get(packet.dest)
        if not entry or entry == before:
            return
        peer, at = entry
        app = unpack(peer.app)
        label = app[0] if peer.name == wire.DELIVERY else app[6].get(1) if isinstance(app[6], dict) else None
        label = label.decode('utf-8', 'replace') if isinstance(label, bytes) else ''
        name = ''.join(c for c in label if c.isprintable())[:160]
        with self.store.db as db:
            db.execute('INSERT OR REPLACE INTO heard VALUES(?,?,?,?,?)',
                       (packet.dest, name, peer.name, packet.raw, at))
            db.execute('DELETE FROM heard WHERE address IN (SELECT address FROM heard ORDER BY at DESC LIMIT -1 OFFSET 128)')
            db.execute('DELETE FROM ax25 WHERE address=? OR address NOT IN (SELECT address FROM heard)', (packet.dest,))
            if self.ax25:
                db.execute('INSERT INTO ax25 VALUES(?)', (packet.dest,))

    def framed(self, address=None):
        """Whether this station, or any we have heard, sends its packets inside AX.25."""
        rows = self.store.db.execute('SELECT address FROM ax25').fetchall()
        return (address,) in rows if address else bool(rows)

    def listing(self):
        self.store.expire(self.clock())
        db = self.store.db
        heard = [dict(address=show(mailbox(dest)), name=name.removesuffix(' - ' + WARNING),
                      node=kind == wire.NODE, open=name.endswith(WARNING))
                 for dest, name, kind in db.execute('SELECT address,name,kind FROM heard ORDER BY at DESC')]
        held = [dict(address=show(mailbox(dest)), count=count, size=size) for dest, count, size in
                db.execute('SELECT dest,count(*),sum(length(raw)) FROM spool GROUP BY dest')]
        cards = [dict(name=r['card'], address=show(Box(*r[:3]))) for r in self.room.book()
                 if r['net'] == 'lx' and r['card']]
        cfg = self.settings
        return dict(address=show(mailbox(self.address)), name=cfg.name, heard=heard,
                    contact=mode(cfg, mailbox(self.address)), answers=str(self.mode), help=evidence.CONTACT,
                    contacts={a: mode(cfg, parse(a)) for a in (*cfg.open, *cfg.hfmodem)},
                    cards=cards, held=held, node=show(mailbox(self.node)) if self.node else '',
                    dial=cfg.dial_hz, via=cfg.via)

    def add(self, address, label=''):
        box = parse(address)
        heard = next((r for r in self.listing()['heard'] if r['address'] == show(box) and not r['node']), None)
        if not heard:
            raise ValueError('Choose a heard delivery address.')
        label = label.strip() or heard['name']
        if not label or not label.isprintable():
            raise ValueError('Give this address a name.')
        self.room.card(label, [box])

    def encode(self, box, subject, body, parent=None):
        fields = {0x30: bytes.fromhex(parent)} if parent else {}
        raw = self.compose(bytes.fromhex(box.name), body.encode(), subject.encode(), fields,
                           mode=mode(self.settings, box))
        if len(raw) > NETWORKS['lx'].limit:
            raise ValueError('Reticulum takes at most 31000 bytes including the envelope.')
        return Message.read(raw).id.hex(), raw

    def queue_mail(self, box, role, subject, body, parent=None):
        native, raw = self.encode(box, subject, body, parent['native'] if parent else None)
        draft = Draft('lx', native, raw, mailbox(self.address), 'operator', subject, self.room._now(),
                      (box,) if role == 'to' else (), (box,) if role == 'cc' else (),
                      parent['id'] if parent else None)
        return self.room.file(draft, door='operator')

    def sync(self):
        for msg in self.store.inbox():
            if msg.dest == self.address and not self.room.known('lx', msg.id.hex()):
                self.file(msg)

    def file(self, msg):
        sender = mailbox(msg.source)
        parent = msg.fields.get(0x30)
        rows = self.room._rows("SELECT id FROM message WHERE form='lx' AND native=?",
                               parent.hex()) if isinstance(parent, bytes) else []
        draft = Draft('lx', msg.id.hex(), msg.wire, sender, 'lx-signed' if msg.verified else 'none',
                      ' '.join(msg.title.decode('utf-8', 'replace').splitlines()), self.room._now(),
                      (mailbox(self.address),), answers=rows[0][0] if rows else None)
        first, _, rest = text(msg.wire).partition('\n')
        if msg.verified and first.startswith('To: ') and self.room.mail.carry:
            try:
                box = parse(first[4:])
            except ValueError:
                box = None
            if box and box.net != 'lx' and rest:
                onward = replace(draft, to=(box,))
                if self.room.file(onward, door='lx', peer=show(sender)).ok:
                    return
        self.room.file(draft, door='lx', peer=show(sender))

    def _verified(self, msg):
        super()._verified(msg)
        with self.room._change() as db:
            db.execute("UPDATE message SET proof='lx-signed' WHERE form='lx' AND native=? AND proof='none'",
                       (msg.id.hex(),))

    @property
    def takes_plain(self):
        return self.settings.mode in ('plain', 'auto')

    def _deliver(self, raw, mode=None):
        mid = super()._deliver(raw, mode)
        while self.received:
            self.file(self.received.pop(0))
        return mid

    def _packet(self, packet):
        previous = self.status
        super()._packet(packet)
        if self.item and self.status != previous and self.status in ('delivered', 'sent'):
            self.receipt = packet.raw
            self.resource = packet.kind == 15 and packet.context == 5

    def begin(self, number):
        with self.room._change():
            row = self.room.copy(number)
            if (row['form'] != 'lx' or row['target_net'] != 'lx' or row['why'] == 'paused'
                    or row['state'] not in ('waiting', 'unconfirmed')
                    or row['expires'] is not None and row['expires'] <= self.room._now()):
                raise ValueError('Choose a waiting Reticulum copy.')
            box = target(row)
            selected = mode(self.settings, box, bool(row['operator']))
            via = bytes.fromhex(parse(self.settings.via).name) if self.settings.via else None
            if Message.read(row['raw']).dest != bytes.fromhex(box.name):
                raise ValueError('The Reticulum envelope names another mailbox.')
            claimed = self.room._claim([row], radio=show(box))
            if not claimed:
                raise ValueError('This copy is held or already in flight.')
            if selected == 'plain':
                self.announce()
            self.send(row['raw'], mode=selected, via=via)
            self.item, = claimed
            self.selected = selected
            self.receipt, self.resource, self.started = b'', False, False
            self.peer_name = self.settings.via or show(box)

    def progress(self):
        if self.item and not self.started and self.status in ('plain', 'connected'):
            self.room._progress(self.item.copy_id, 'lx', len(self.item.raw), self.peer_name,
                                'node' if self.via else 'direct')
            self.started = True

    def settle(self):
        if not self.item:
            return
        item, self.item = self.item, None
        kind = 'node' if self.via else 'resource' if self.resource else 'direct'
        failed = 'unconfirmed' if self.started else 'no-link'
        outcome = {'delivered': 'delivered', 'sent': 'taken', 'refused': 'refused'}.get(self.status, failed)
        if outcome != 'no-link':
            with self.store.db:
                self.store.mark(Message.read(item.raw).id, 'open' if self.peer_open else self.selected)
        self.room.settle(item.copy_id, outcome, station=self.peer_name, mode='modem73',
                         dial_hz=self.settings.dial_hz, kind=kind, bytes=0 if outcome == 'no-link' else len(item.raw), door='lx',
                         detail=self.status, record=self.receipt.hex())
