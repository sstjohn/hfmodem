# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import random
import socket

import pytest

from hfmodem.ax25 import kiss
from hfmodem.lxmf import Monitor, Station, Store, crypto, mail, wire
from hfmodem.lxmf.codec import unpack
from hfmodem.lxmf.crypto import digest, token
from hfmodem.lxmf.interface import Local
from hfmodem.lxmf.resource import Incoming, Outgoing
from hfmodem.lxmf.store import backup
from .test_vectors import V, b, ids, links


NOTICE = mail.WARNING.encode()


class Clock:
    now = 1798761700.

    def __call__(self):
        return self.now


def station(key, clock, mode='private', **options):
    store = Store(node_cost=13., flexibility=0.)
    store.identity = ids[key]
    name = wire.NODE if key == 'N' else wire.DELIVERY
    stamp = next(a['stamp'] for a in V['announce'] if a['identity'] == key)
    store._keep(name, lambda: b(stamp))
    return Station(store, key, node=key == 'N', mode=mode, clock=clock, screen=lambda text: None, **options)


def pair(mode='private', *, known=True, **options):
    clock = Clock()
    a, z = station('A', clock, mode), station('B', clock, mode, **options)
    if known:
        for src, dest in ((a, z), (z, a)):
            src.announce()
            dest.feed(src.take()[0])
    return a, z


def run(a, z, *, lose=None, duplicate=False, reverse=False, listener=None):
    history = []
    for _ in range(100):
        if not a.queue and not z.queue:
            times = [s.deadline for s in (a, z) if s.deadline]
            if not times:
                break
            a.clock.now = min(times)+.1
            for s in (a, z):
                s.tick()
        for src, dest in ((a, z), (z, a)):
            if not src.queue:
                continue
            packets = src.take()
            a.clock.now += 5
            src.sent(a.clock.now)
            for raw in reversed(packets) if reverse else packets:
                history.append(raw)
                if lose == len(history)-1:
                    continue
                if listener:
                    listener.feed(raw)
                dest.feed(raw)
                if duplicate:
                    dest.feed(raw)
    else:
        pytest.fail('contact failed to settle')
    return history


@pytest.mark.parametrize('mode', ['private', 'open', 'plain'])
@pytest.mark.parametrize('size,single', [(30, True), (300, False), (4096, False)])
def test_every_frame(mode, size, single):
    data = random.Random(size).randbytes(size)
    def contact(**fault):
        a, z = pair(mode)
        raw = a.compose(z.address, data)
        a.send(raw, opportunistic=single)
        listener = Monitor()
        hist = run(a, z, listener=listener, **fault)
        assert a.status == 'delivered'
        told = [NOTICE] if mode == 'open' and not single else []
        assert [m.content for m in z.received] == [*told, data]
        assert z.received[-1].verified and z.received[-1].wire == raw
        assert {m.mode for m in z.received} == {mode}
        if not fault:
            assert [m.content for m in listener.received] == ([] if mode == 'private' else [*told, data])
            assert all(m.mode == mode for m in listener.received)
        return len(hist)
    for index in range(contact()):
        contact(lose=index)
    contact(duplicate=True)
    contact(reverse=True)


def test_discovery_and_vanished_peer():
    a, z = pair(known=False)
    a.send(a.compose(z.address, b'hello'))
    assert a.status == 'path'
    run(a, z)
    assert a.status == 'delivered' and z.received[0].verified
    a.send(a.compose(z.address, b'next'))
    z.feed(a.take()[0])
    a.feed(z.take()[0])
    for _ in range(5):
        a.take()
        a.sent(a.clock())
        a.clock.now += 100
        a.tick()
    assert a.status == 'failed' and a.link is None
    z.clock.now += 800
    z.tick()
    assert z.link is None


def test_open_warning_and_authentication():
    a, z = pair()
    notices = []
    a.screen = notices.append
    a.send(a.compose(z.address, b'open'), mode='open')
    assert notices == [mail.WARNING]
    adv, call = a.take()
    a.sent(a.clock())
    assert notices.count(mail.WARNING) == 2
    assert mail.WARNING.encode() in unpack(wire.Peer.read(wire.Packet.parse(adv)).app)[0]
    z.feed(call)
    a.feed(z.take()[0])
    packets = a.take()
    for raw in packets[:-1]:
        z.feed(raw)
    disclosed = a.link.disclose().data[4:]
    bad = wire.Packet(12, a.link.id, token(disclosed*2, a.message.wire))
    z.feed(bad.raw)
    assert not z.received
    z.feed(packets[-1])
    assert len(z.received) == 1
    a.finish()
    assert a.active == 'private'
    with pytest.raises(ValueError):
        a.send(a.compose(z.address, b'mail', give_ticket=True), mode='open')


def test_tickets_and_expiry():
    a, z = pair(cost=8, enforce=True)
    z.send(z.compose(a.address, b'ticket', give_ticket=True))
    run(z, a)
    assert a.received[0].ticket(a.clock())
    raw = a.compose(z.address, b'hello')
    assert len(unpack(raw[96:])[4]) == 16
    a.send(raw)
    run(a, z)
    assert z.received[0].stamped
    a.clock.now += 27*mail.DAY
    assert not z.store.tickets(a.address, a.clock(), True)
    assert not a.store.tickets(z.address, a.clock(), False)


def test_node_round_trip():
    a, z = pair()
    node = station('N', a.clock)
    node.announce(wire.NODE)
    advert = node.take()[0]
    a.feed(advert)
    z.feed(advert)
    listener = Monitor()
    for size in (12, 4096):
        raw = a.compose(z.address, random.Random(size).randbytes(size))
        a.send(raw, via=node.node, mode='open')
        run(a, node, listener=listener, duplicate=True)
        assert a.status == 'sent'
    assert len(listener.received) == 2
    assert not node.store.get(a.address, [None, None], a.clock())
    assert node.store.get(None, [None, None], a.clock()) == 0xf0
    listener = Monitor()
    z.collect(node.node, mode='open')
    hist = run(z, node, listener=listener)
    assert z.status == 'collected'
    assert [len(m.content) for m in z.received] == [12, 4096]
    assert all(m.verified for m in z.received)
    assert any(wire.Packet.parse(raw).dest == wire.OPEN for raw in hist)
    assert not listener.received
    assert {m.mode for m in z.received} == {'private'}
    assert not node.store.get(z.address, [None, None], a.clock())


def test_bounded_node():
    p = V['lxmf']['propagated']
    raw, mid = b(p['transient']), b(p['transient_id'])
    store = Store(entries=1)
    dest = raw[:16]
    assert store.hold(b(p['upload']), 1) is None
    assert store.hold(b(p['upload']), 2) is None
    assert store.get(bytes(16), [[mid], [mid], 32], 2) == []
    assert store.get(dest, [[mid], [], 0], 2) == []
    assert store.get(dest, [[mid], [], 1], 2) == [raw]
    store.costs = (13, 0, 32)
    assert store.hold(mail.upload(raw+b'0', 3, 13), 3) == 0xf6
    assert store.get(dest, [None, None], 1+30*mail.DAY) == []


def test_resource_boundary():
    link, other = links()
    raw = random.Random(3).randbytes(34250)
    out = Outgoing(link, raw, False, 8, digest(raw)[:16])
    rx = Incoming(out.offer)
    assert rx.count == 74
    if not rx.names:
        block, = out.requested(link, rx.request())
        rx.set_names(unpack(other.decrypt(block.data)[32:])[1])
    while not rx.complete:
        for packet in reversed(out.requested(link, rx.request())):
            rx.accept(packet.data)
    assert rx.assemble(other.decrypt) == raw
    with pytest.raises(ValueError):
        Outgoing(link, raw+bytes(464), False)


def test_backup(tmp_path):
    src, dest = tmp_path/'db', tmp_path/'copy'
    store = Store(src)
    raw = mail.message(ids['A'], wire.destination(wire.DELIVERY, store.identity.public), 1., b'message')
    store.receive(raw, ids['A'].public, 1.)
    backup(src, dest)
    copy = Store(dest)
    saved, = copy.inbox()
    assert saved.verified and saved.wire == raw
    assert copy.receive(raw, ids['A'].public, 2.) is None
    assert copy.identity.hash == store.identity.hash
    copy.close()
    with pytest.raises(FileExistsError):
        backup(src, dest)
    store.close()


def test_kiss():
    local = Local()
    try:
        with socket.create_connection(local.address, timeout=1) as client:
            local.accept(1)
            raw = b'\xc0\xdb'*40
            client.sendall(kiss.encode(raw))
            assert local.receive(1) == [raw]
            local.send([raw])
            assert client.recv(1024) == kiss.encode(raw)
            ua = bytes.fromhex('966282848640609664b0b2b440e173')
            client.sendall(kiss.encode(ua + b'\xa3\xf8', port=8))
            assert local.receive(1) == []
            assert local.parser.dropped == 1
            client.sendall(kiss.encode(ua + b'\xa3\xf9', port=8))
            assert local.receive(1) == [ua]
            local.send([ua])
            assert client.recv(1024) == kiss.encode(ua)
    finally:
        local.close()


@pytest.mark.parametrize('size', [20, 4096])
def test_reverse_mail_on_one_link(size):
    a, z = pair()
    z.reply = z.compose(a.address, random.Random(size).randbytes(size))
    raw = a.compose(z.address, b'first')
    a.send(raw, mode='open')
    listener = Monitor()
    hist = run(a, z, listener=listener)
    assert [m.content for m in z.received] == [NOTICE, b'first'] and len(a.received) == 1
    assert all(m.verified and m.mode == 'open' for m in a.received + z.received)
    assert sum(wire.Packet.parse(p).kind == 2 for p in hist) == 1
    assert len(listener.received) == 3
    assert a.status == 'delivered' and not z.link


def test_lost_path_answer():
    a, z = pair(known=False)
    a.send(a.compose(z.address, b'hello'))
    run(a, z, lose=1)
    assert a.status == 'delivered' and z.received[0].verified


def test_large_node_requests():
    a, z = pair()
    n = station('N', a.clock)
    n.announce(wire.NODE)
    z.feed(n.take()[0])
    for i in range(16):
        transient, _ = mail.propagate(a.compose(z.address, bytes([i])*2100), z.identity.public)
        assert n.store.hold(mail.upload(transient, a.clock(), 13), a.clock()) is None
    z.collect(n.node)
    run(z, n)
    assert z.status == 'collected'
    assert len(z.received) == 16
    assert not n.store.get(z.address, [None, None], a.clock())


@pytest.mark.parametrize('size', [20, 900])
@pytest.mark.parametrize('upload', [False, True])
def test_node_loss(size, upload):
    def contact(**fault):
        a, z = pair()
        n = station('N', a.clock)
        n.announce(wire.NODE)
        adv = n.take()[0]
        a.feed(adv)
        z.feed(adv)
        raw = a.compose(z.address, random.Random(8).randbytes(size))
        if upload:
            a.send(raw, via=n.node)
            hist = run(a, n, **fault)
            assert a.status == 'sent'
            assert len(n.store.get(z.address, [None, None], a.clock())) == 1
        else:
            transient, _ = mail.propagate(raw, z.identity.public)
            n.store.hold(mail.upload(transient, a.clock(), 13), a.clock())
            z.collect(n.node)
            hist = run(z, n, **fault)
            assert z.status == 'collected'
            assert [m.wire for m in z.received] == [raw]
            assert not n.store.get(z.address, [None, None], a.clock())
        return len(hist)
    for i in range(contact()):
        contact(lose=i)
    contact(reverse=True)
    contact(duplicate=True)


def test_open_timeout_and_keepalive():
    a, z = pair('open')
    a.send(a.compose(z.address, b'test'))
    for packet in a.take():
        z.feed(packet)
    a.feed(z.take()[0])
    packets = a.take()
    for packet in packets[:2]:
        z.feed(packet)
    z.sent(z.clock())
    z.clock.now += 361
    z.feed(a.link.keepalive().raw)
    assert z.take() == [z.link.keepalive().raw]
    a.clock.now += 721
    z.tick()
    assert not z.link
    close, disclosure = z.take()
    assert wire.Packet.parse(close).context == 252
    assert wire.Packet.parse(disclosure).dest == wire.OPEN


def test_malformed_frames_and_signature():
    a, z = pair()
    raw = a.compose(z.address, b'hello')
    with pytest.raises(ValueError):
        mail.Message.read(raw[:-1]+b'\x81', a.identity.public)
    changed = raw[:32]+bytes(64)+raw[96:]
    with pytest.raises(ValueError):
        mail.Message.read(changed, a.identity.public)
    assert not mail.Message.read(raw).verified
    for pkt in (b'', bytes(19), bytes(501), b'\x08\x01'+bytes(18), b'\x80'+bytes(29)):
        with pytest.raises(ValueError):
            wire.Packet.parse(pkt)
    z.feed(wire.Packet(0, z.address, bytes(96)).raw)
    assert not z.received and not z.queue


def test_open_receiver_alone():
    for single in (True, False):
        a, z = pair()
        z.listening('open')
        a.send(a.compose(z.address, b'one open end'), opportunistic=single)
        listener = Monitor()
        hist = run(a, z, listener=listener)
        assert [m.content for m in listener.received] == [b'one open end', *([] if single else [NOTICE])]
        assert [m.content for m in a.received] == ([] if single else [NOTICE])
        assert any(mail.WARNING.encode() in p for p in hist)
        assert z.active == 'private'


def test_compression_and_plain_limits():
    link, other = links()
    raw = b'hello'*5000
    out = Outgoing(link, raw)
    rx = Incoming(out.offer)
    assert rx.flags & 2 and rx.count == 1
    rx.accept(next(iter(out.parts.values())))
    assert rx.assemble(other.decrypt) == raw
    a, z = pair()
    with pytest.raises(ValueError):
        a.send(a.compose(z.address, bytes(34000)), mode='plain')
    assert not a.queue and a.active == 'private'


def keys(raw):
    p = wire.Packet.parse(raw)
    return p.dest == wire.OPEN


def test_notice_goes_out_before_every_key():
    for caller, called in (('open', 'private'), ('private', 'open'), ('open', 'open')):
        a, z = pair()
        a.mode = a.active = caller
        z.mode = z.active = called
        for _ in range(2):
            a.send(a.compose(z.address, b'hello'))
            hist = run(a, z)
            first = next(i for i, raw in enumerate(hist) if keys(raw))
            assert any(mail.WARNING.encode() in raw for raw in hist[:first])
        assert {m.mode for m in a.received + z.received} == {'open'}
        assert z.store.mode(z.received[-1].id) == 'open'
        notices = [m for m in a.received + z.received if m.content == NOTICE]
        assert len(notices) == 2


def test_caller_that_identifies_after_delivery():
    """The key waits until a caller that names itself late has confirmed the notice."""
    _, z = pair()
    z.listening('open')
    caller = ids['A']
    link = wire.Link.call(z.address, z.identity.public, 3.25)
    def turn(*packets):
        for p in packets:
            z.feed(p.raw)
        return [wire.Packet.parse(raw) for raw in z.take()]
    proof, advert = turn(link.request)
    assert NOTICE in unpack(wire.Peer.read(advert).app)[0]
    link.establish(proof)
    raw = mail.message(caller, z.address, 1., b'from stock')
    reply, = turn(link.send(254, b'\xcb' + bytes(8)), link.send(0, raw))
    assert reply.kind == 15 and z.received[-1].content == b'from stock'
    notice, = turn(link.identify(caller))
    assert mail.Message.read(link.decrypt(notice.data), z.identity.public).content == NOTICE
    signer = wire.Packet(15, link.id, notice.hash + link._signer.sign(notice.hash))
    assert [p.dest for p in turn(signer)] == [wire.OPEN]


def test_only_the_aes_half_is_given_out(monkeypatch):
    secret = []
    derive, exchange = crypto.derive, crypto.exchange
    def derived(shared, salt):
        key = derive(shared, salt)
        secret.extend((shared, key[:32]))
        return key
    def exchanged(private, public):
        secret.append(private.private_bytes_raw())
        return exchange(private, public)
    for module in (crypto, wire):
        monkeypatch.setattr(module, 'derive', derived)
        monkeypatch.setattr(module, 'exchange', exchanged)
    for single in (True, False):
        a, z = pair('open')
        a.send(a.compose(z.address, b'hello'), opportunistic=single)
        air = b''.join(run(a, z))
        for one in (a, z):
            secret += [one.identity.x.private_bytes_raw(), one.identity.ed.private_bytes_raw()]
        assert len(secret) > 4 and not any(value in air for value in secret)


def test_mail_held_for_others_stays_sealed():
    a, z = pair()
    node = station('N', a.clock, 'open')
    node.announce(wire.NODE)
    advert = node.take()[0]
    a.feed(advert)
    z.feed(advert)
    listener = Monitor()
    a.send(a.compose(z.address, b'private'), via=node.node)
    run(a, node, listener=listener)
    z.collect(node.node)
    hist = run(z, node, listener=listener)
    assert z.received[0].content == b'private' and any(map(keys, hist))
    assert not listener.received


def test_no_ticket_on_a_contact_the_peer_opened():
    a, z = pair()
    z.reply = z.compose(a.address, b'reply', give_ticket=True)
    a.send(a.compose(z.address, b'first'), mode='open')
    run(a, z)
    assert a.status == 'delivered' and z.reply and not a.received
