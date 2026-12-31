# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Contacts with a peer that drops repeated packets, on a channel that loses them."""
import random

import pytest

from hfmodem.lxmf import Monitor, mail, wire
from hfmodem.lxmf.codec import pack
from hfmodem.lxmf.crypto import digest
from hfmodem.lxmf.wire import DELIVERY, NODE

from .peer import Air, Peer
from .test_station import NOTICE, Clock, station
from .test_vectors import ids

SHORT = b'water at the bridge'
LONG = random.Random(4).randbytes(3000)
bodies = pytest.mark.parametrize('body', [SHORT, LONG], ids=['short', 'long'])


def setup(us='A', them='B', *, mode='private', lose=None, others=(), **kw):
    clock = Clock()
    ours = station(us, clock, mode, bitrate=1200, **kw)
    peers = [Peer(ids[key], clock, node={} if key == 'N' else None) for key in (them, *others)]
    everyone = [ours.identity.public, *(p.identity.public for p in peers), ids['B'].public]
    for peer in peers:
        for public in everyone:
            peer.know(public)
        for name in (DELIVERY, NODE) if peer.node else (DELIVERY,):
            learn(ours, peer.identity, name)
    if us != 'B':
        learn(ours, ids['B'], DELIVERY)
    return ours, peers, Air(clock, ours, *peers, lose=lose)


def learn(ours, identity, name):
    app = (mail.delivery_app(b'Peer') if name == DELIVERY else
           mail.node_app(b'Peer', ours.clock(), costs=(13., 0., 32.)))
    ours._know(identity.public)
    ours.paths[wire.destination(name, identity.public)] = (
        wire.Peer(identity.public, name, 1, b'', wire.LINK_COST, app), ours.clock())


def first(context, sender, *, kind=None, skip=0):
    """Lose one packet: the first from `sender` with this context, after `skip` of them."""
    left = [skip]

    def lose(index, src, p):
        if src.address != wire.destination(DELIVERY, ids[sender].public) or p.context != context:
            return False
        if kind is not None and p.flags & 3 != kind or not left:
            return False
        if left[0]:
            left[0] -= 1
            return False
        left.clear()
        return True
    return lose


def contents(box):
    return [m.content for m in box if m.content != NOTICE]


@pytest.mark.parametrize('mode', ['private', 'open'])
@pytest.mark.parametrize('route,body', [('single', SHORT), ('link', SHORT), ('link', LONG), ('node', SHORT), ('node', LONG)],
                         ids=['single-short', 'link-short', 'link-long', 'node-short', 'node-long'])
def test_one_lost_packet_when_we_send(route, body, mode):
    def contact(lose=None):
        us, (peer,), air = setup(them='N' if route == 'node' else 'B', mode=mode, lose=lose)
        listener = Monitor()
        air.stations = (*air.stations, Ear(listener))
        dest = wire.destination(DELIVERY, ids['B'].public)
        us.send(us.compose(dest, body), opportunistic=route == 'single',
                via=peer.node if route == 'node' else None)
        start = air.clock.now
        done = 'sent' if route == 'node' else 'delivered'
        air.run(300, lambda: us.status in ('failed', done))
        took = air.clock.now-start
        air.run(120)
        assert us.status == done and not us.link
        if route == 'node':
            stored, = peer.spool.values()
            assert mail.Message.read(stored[:16]+ids['B'].open(stored[16:])[0]).content == body
        else:
            assert contents(peer.mail) == [body]
        if mode == 'open' and not lose:
            assert contents(listener.received) == [body]
        return len(air.log), took

    count, clean = contact()
    slowest = max(contact(lambda i, src, p, n=n: i == n)[1] for n in range(count))
    assert slowest < clean+60


class Ear:
    """A listener on the channel."""
    queue = ()

    def __init__(self, monitor):
        self.feed = monitor.feed

    def tick(self):
        pass


@pytest.mark.parametrize('mode', ['private', 'open'])
@pytest.mark.parametrize('route,body', [('single', SHORT), ('direct', SHORT), ('direct', LONG)],
                         ids=['single-short', 'direct-short', 'direct-long'])
def test_one_lost_packet_when_they_send(route, body, mode):
    def contact(lose=None):
        us, (peer,), air = setup(mode=mode, lose=lose)
        letter = peer.post(us.address, body, route)
        air.run(400, lambda: letter.state in ('delivered', 'failed'))
        air.run(120)
        assert letter.state == 'delivered'
        assert contents(us.received) == [body]
        assert us.received[-1].verified
        assert {m.mode for m in us.received} == {mode}
        return len(air.log)

    for n in range(contact()):
        contact(lambda i, src, p, n=n: i == n)


@bodies
def test_one_lost_packet_when_we_collect(body):
    def contact(lose=None):
        us, (node,), air = setup(us='B', them='N', lose=lose)
        writer = ids['A']
        us._know(writer.public)
        sealed, _ = mail.propagate(mail.message(writer, us.address, 1., body), us.identity.public)
        node.spool[digest(sealed)] = sealed
        us.collect(node.node)
        air.run(400, lambda: us.status in ('collected', 'failed', 'incomplete', 'refused'))
        assert us.status == 'collected'
        assert contents(us.received) == [body]
        assert not node.spool
        return len(air.log)

    for n in range(contact()):
        contact(lambda i, src, p, n=n: i == n)


@bodies
def test_one_lost_packet_when_they_collect(body):
    def contact(lose=None):
        us, (peer,), air = setup(us='N', them='B', lose=lose)
        sealed, _ = mail.propagate(mail.message(ids['A'], peer.address, 1., body), peer.identity.public)
        assert us.store.hold(mail.upload(sealed, us.clock(), 13), us.clock()) is None
        peer.collect(us.node)
        air.run(400, lambda: peer.collecting['state'] in ('done', 'failed'))
        air.run(60)
        assert peer.collecting['state'] == 'done'
        assert contents(peer.mail) == [body]
        assert not us.store.get(peer.address, [None, None], us.clock())
        return len(air.log)

    for n in range(contact()):
        contact(lambda i, src, p, n=n: i == n)


@pytest.mark.parametrize('context,sender', [(254, 'A'), (0, 'A'), (0, 'B'), (255, 'B'), (251, 'A')])
def test_named_losses(context, sender):
    us, (peer,), air = setup(lose=first(context, sender))
    us.send(us.compose(peer.address, SHORT))
    air.run(60, lambda: us.status in ('delivered', 'failed'))
    assert us.status == 'delivered' and contents(peer.mail) == [SHORT] and len(air.lost) == 1


def test_every_repeat_is_a_new_packet():
    us, (peer,), air = setup(mode='open', lose=lambda i, src, p: True)
    for options in (dict(opportunistic=True), {}):
        us.send(us.compose(peer.address, SHORT), **options)
        air.run(300, lambda: us.status == 'failed')
    sent = [p for _, src, p in air.log if p.kind in (0, 2)]
    assert len(sent) == 10
    assert len({p.hash for p in sent}) == 10
    for size in ([p.data[:32] for p in sent], [p.data[32:64] for p in sent]):
        assert len(set(size)) == 10


def test_keys_cover_every_copy_of_a_single_packet():
    """The recipient hears nothing. A listener that kept only the first copy reads it with the last key packet."""
    us, (peer,), air = setup(mode='open', lose=lambda i, src, p: True)
    us.send(us.compose(peer.address, SHORT), opportunistic=True)
    air.run(300, lambda: us.status == 'failed')
    copies = [p for _, _, p in air.log if p.kind == 0]
    last = [p for _, _, p in air.log if p.dest == wire.OPEN][-1]
    assert len(copies) == 5
    for copy in copies:
        listener = Monitor()
        listener.feed(copy.raw)
        listener.feed(last.raw)
        assert contents(listener.received) == [SHORT]


@pytest.mark.parametrize('late', [0, 1])
def test_a_proof_of_an_earlier_copy_counts(late):
    us, (peer,), air = setup()
    for single in (True, False):
        us.send(us.compose(peer.address, SHORT), opportunistic=single)
        copies = []
        for _ in range(2):
            copies += [wire.Packet.parse(raw) for raw in us.take()]
            us.sent(us.clock())
            us.clock.now += 60
            us.tick()
        if single:
            us.feed(copies[late].proof(peer.identity.ed).raw)
            assert us.status == 'delivered'
            us.take()
        else:
            link, proof = wire.Link.answer(copies[late], peer.identity)
            us.feed(proof.raw)
            assert us.link.id == link.id and us.status == 'connected'


def test_a_late_response_to_an_earlier_request_counts():
    us, (node,), air = setup(us='B', them='N')
    us.collect(node.node)
    request, = us.take()
    link, proof = wire.Link.answer(wire.Packet.parse(request), node.identity)
    us.feed(proof.raw)
    first_copy = wire.Packet.parse(us.take()[-1])
    us.sent(us.clock())
    us.clock.now += 60
    us.tick()
    second_copy = wire.Packet.parse(us.take()[-1])
    assert first_copy.hash != second_copy.hash
    us.feed(link.send(10, pack([first_copy.hash[:16], []])).raw)
    assert us.status == 'collected'


@pytest.mark.parametrize('route', ['single', 'direct'])
def test_two_callers(route):
    """The second is served after the first, though the first keeps its link up."""
    us, (one, two), air = setup(us='B', them='A', others=('N',))
    letters = [one.post(us.address, LONG), two.post(us.address, SHORT, route)]
    air.run(400, lambda: all(m.state == 'delivered' for m in letters))
    assert sorted(contents(us.received)) == sorted([LONG, SHORT])


def test_our_call_waits_for_the_contact_before_it():
    """Neither caller fails, though the first needs longer than five calls take."""
    clock = Clock()
    called, one, two = (station(key, clock, bitrate=1200) for key in 'BAN')
    for caller in (one, two):
        learn(caller, called.identity, DELIVERY)
        called._know(caller.identity.public)
    long = random.Random(5).randbytes(24000)
    air = Air(clock, called, one, two)
    one.send(one.compose(called.address, long))
    two.send(two.compose(called.address, SHORT))
    air.run(600, lambda: all(s.status in ('delivered', 'failed') for s in (one, two)))
    assert one.status == two.status == 'delivered'
    assert contents(called.received) == [long, SHORT]
    assert sum(p.kind == 2 for _, src, p in air.log if src is two) <= 3


def test_an_idle_link_leaves_room():
    """While one station holds its link, another sends, calls and collects, and we send."""
    us, (node, writer), air = setup(us='B', them='N', others=('A',))
    held = node.post(us.address, SHORT)
    air.run(60, lambda: held.state == 'delivered')
    assert us.link and not us.busy
    for route in ('single', 'direct'):
        letter = writer.post(us.address, route.encode(), route)
        air.run(40, lambda: letter.state == 'delivered')
    assert us.link and not us.busy
    us.send(us.compose(writer.address, b'ours'))
    air.run(60, lambda: us.status in ('delivered', 'failed'))
    assert us.status == 'delivered'
    assert contents(writer.mail) == [b'ours']
    assert contents(us.received) == [SHORT, b'single', b'direct']


def test_a_transfer_finishes_before_the_next_caller():
    us, (one, two), air = setup(us='B', them='A', others=('N',))
    first_letter = one.post(us.address, LONG)
    air.run(60, lambda: us.link and us.incoming)
    link = us.link
    with pytest.raises(RuntimeError):
        us.send(us.compose(one.address, b'busy'))
    two.post(us.address, SHORT, 'single')
    second = two.post(us.address, b'link')
    air.run(120, lambda: first_letter.state == 'delivered')
    assert contents(us.received)[0] == LONG
    assert not any(p.dest != link.id for _, src, p in air.log if src is us and p.kind in (12, 15)
                   and p.context != 255)
    air.run(400, lambda: second.state == 'delivered')


def test_a_caller_that_missed_our_answer_calls_again():
    us, (peer,), air = setup(lose=first(255, 'A'))
    letter = peer.post(us.address, SHORT)
    air.run(60, lambda: letter.state == 'delivered')
    requests = [p for _, _, p in air.log if p.kind == 2]
    assert len(requests) == 2 and us.link.request.hash == requests[1].hash
    assert contents(us.received) == [SHORT]


def test_mail_ahead_of_the_round_trip_opens_the_link():
    us, (peer,), air = setup(lose=first(254, 'B'))
    letter = peer.post(us.address, LONG)
    air.run(60, lambda: letter.state == 'delivered')
    assert contents(us.received) == [LONG]
    assert sum(p.context == 2 and src is peer for _, src, p in air.log) == 1


def test_a_reply_uses_the_link_we_opened():
    us, (peer,), air = setup()
    us.send(us.compose(peer.address, SHORT))
    air.run(60, lambda: us.status == 'delivered')
    start = air.clock.now
    reply = peer.post(us.address, b'reply')
    air.run(60, lambda: reply.state == 'delivered')
    assert air.clock.now-start < 12
    assert contents(us.received) == [b'reply'] and us.status == 'delivered'
    assert sum(p.kind == 2 for _, _, p in air.log) == 1
    air.run(60)
    assert not us.link and us.status == 'delivered'
    assert not peer.sessions


def test_a_missed_close_is_repeated():
    us, (peer,), air = setup(lose=first(252, 'A'))
    us.send(us.compose(peer.address, SHORT))
    air.run(120, lambda: us.status == 'delivered' and not us.link and not us.queue)
    assert peer.sessions
    reply = peer.post(us.address, b'reply')
    air.run(60, lambda: reply.state == 'delivered')
    assert contents(us.received) == [b'reply']


def test_identify_after_the_mail_verifies_it():
    clock = Clock()
    us = station('A', clock, bitrate=1200)
    peer = Peer(ids['B'], clock)
    peer.know(us.identity.public)
    air = Air(clock, us, peer)
    letter = peer.post(us.address, SHORT)
    air.run(60, lambda: letter.state == 'delivered')
    assert [m.verified for m in us.received] == [False]
    air.run(20)
    assert [m.verified for m in us.received] == [True]
    saved, = us.store.inbox()
    assert saved.verified and us.store.mode(saved.id) == 'private'


def test_a_forged_sender_stays_unverified():
    us = station('A', Clock())
    raw = mail.message(ids['B'], us.address, 1., SHORT)
    us._deliver(raw[:32]+bytes(64)+raw[96:])
    us._know(ids['B'].public)
    assert not us.received[0].verified and not next(us.store.inbox()).verified


@pytest.mark.parametrize('seed', range(24))
def test_heavy_loss_never_misreports(seed):
    """One packet in five is lost. Nothing arrives twice, and what is reported delivered did arrive."""
    rng = random.Random(seed)
    us, (peer,), air = setup(mode=('private', 'open')[seed % 2], lose=lambda *_: rng.random() < .2)
    body = rng.choice([SHORT, LONG])
    us.send(us.compose(peer.address, body), opportunistic=seed % 4 == 0)
    air.run(900, lambda: us.status in ('delivered', 'failed') and not us.link)
    got = contents(peer.mail)
    assert got == [body] if us.status == 'delivered' else got in ([], [body])
    letter = peer.post(us.address, body, rng.choice(['single', 'direct']) if body is SHORT else 'direct')
    air.run(1500, lambda: letter.state in ('delivered', 'failed'))
    got = contents(us.received)
    assert got == [body] if letter.state == 'delivered' else got in ([], [body])
