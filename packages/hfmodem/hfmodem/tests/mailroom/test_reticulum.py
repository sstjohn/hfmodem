# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import closing, ExitStack
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from consolelib import mail
from hfmodem.core.config import HeldMail, Mail, Reticulum
from hfmodem.lxmf import Monitor, Store, wire
from hfmodem.lxmf.mail import WARNING
from hfmodem.mailroom.address import parse, show
from hfmodem.mailroom.room import Draft, Room, target
from hfmodem.mailroom.route import plan
from hfmodem.mailroom.reticulum import contact, mailbox, mode, resolve
from hfmodem.tests.lxmf.test_station import Clock, run
from hfmodem.tests.lxmf.test_vectors import V, b


@pytest.fixture
def network(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    clock = Clock()
    with ExitStack() as stack:
        def make(key, **kw):
            path = tmp_path / key
            with closing(Store(path / 'reticulum.db')) as store:
                name = wire.NODE if key == 'N' else wire.DELIVERY
                stamp = next(a['stamp'] for a in V['announce'] if a['identity'] == key)
                with store.db as db:
                    db.execute("UPDATE account SET value=? WHERE name='identity'", (b(V['identity'][key]['private']),))
                store._keep(name, lambda: b(stamp))
            cfg = Reticulum(key, dial_hz=7100000, **kw)
            return stack.enter_context(closing(Room.open(path / 'room.db', mycall='K1ABC', clock=clock,
                                                         mail=Mail(lx=cfg))))
        yield make


def learn(receiver, sender, kind=wire.DELIVERY):
    sender.lx.announce(kind)
    packet, = sender.lx.take()
    receiver.lx.feed(packet)


def deliver(a, z, dest, body='Text', parent=None, listener=None):
    mail.enqueue(a, mail.destinations(a, [dest], parent), {}, 'Title', body, [], [], parent=parent)
    row = a.outbox()[0]
    assert target(row) == dest
    step, = plan(a, row, now=datetime.now(timezone.utc))
    assert step.protocol == 'lx' and step.mode == 'modem73'
    a.lx.begin(row['copy_id'])
    run(a.lx, z.lx, duplicate=True, listener=listener)
    a.lx.settle()
    return a.copy(row['copy_id'])


@pytest.mark.parametrize('kind', ['private', 'plain'])
def test_delivery_and_reply(network, kind):
    a, z = network('A', mode=kind), network('B', mode=kind)
    learn(a, z)
    dest = mailbox(z.lx.address)
    a.lx.add(show(dest), 'Camp')
    assert resolve(a, 'lx:camp') == dest
    assert parse(show(dest).upper()) == dest
    assert mode(Reticulum('Test'), dest) == 'private'
    assert mode(Reticulum('Test', hfmodem=[show(dest)]), dest) == 'plain'
    sent = deliver(a, z, dest)
    assert sent['state'] == 'delivered'
    attempt, = a.attempts(sent['copy_id'])
    assert attempt['delivery'] == 'signed' and attempt['record']
    msg, = z.inbox()
    assert msg['proof'] == 'lx-signed' and mail._contents(msg)[0] == 'Text'
    learn(z, a)
    sender, *_ = mail.answer(msg, True)
    assert sender == mailbox(a.lx.address)
    deliver(z, a, sender, 'Reply', msg)
    reply, = a.inbox()
    assert reply['thread'] == sent['thread']
    a.lx.sync()
    assert len(a.inbox()) == 1


def letters(room):
    return [m for m in room.inbox() if mail._contents(m)[0] != WARNING]


@pytest.mark.parametrize('caller,called', [('open', 'private'), ('private', 'open')])
def test_one_open_end_tells_the_other_and_opens_the_contact(network, caller, called):
    a, z = network('A', mode=caller), network('B', mode=called)
    learn(a, z)
    listener = Monitor()
    dest = mailbox(z.lx.address)
    a.lx.queue_mail(dest, 'to', 'Title', 'Text')
    waiting, = a.outbox()
    assert contact(a, waiting) == caller
    a.withdraw(waiting['copy_id'])
    sent = deliver(a, z, dest, 'More', listener=listener)
    assert sent['state'] == 'delivered' and contact(a, sent) == 'open'
    assert contact(z, letters(z)[0]) == 'open'
    told = z if caller == 'open' else a
    assert [mail._contents(m)[0] for m in told.inbox()].count(WARNING) == 1
    assert [m.content.decode() for m in listener.received if m.mode == 'open'].count('More') == 1


def test_open_address_and_default(network):
    a, z = network('A'), network('B')
    learn(a, z)
    dest = mailbox(z.lx.address)
    cfg = Reticulum('Test', open=[show(dest).upper()])
    assert mode(cfg, dest) == 'open' and mode(cfg, mailbox(bytes(16))) == 'private'
    assert mode(replace(cfg, via=show(mailbox(bytes(16)))), dest, carried=True) == 'private'
    a.lx.settings = cfg
    a.mail = replace(a.mail, lx=replace(cfg, dial_hz=7100000))
    assert contact(a, deliver(a, z, dest)) == 'open'
    assert a.lx.mode == 'private'
    assert a.lx.listing()['contacts'] == {show(dest): 'open'}
    learn(a, z)
    z.lx.listening('open')
    learn(a, z)
    entry, = a.lx.listing()['heard']
    assert entry['name'] == 'B' and WARNING not in entry['name']


def test_collected_and_carried_mail_stays_private(network):
    n, z = network('N', node=True), network('B', mode='open')
    n.held_mail = HeldMail(mailboxes=[show(mailbox(z.lx.address))])
    a = network('A', mode='open', via=show(mailbox(n.lx.node)))
    n.lx.store.costs = (13., 0., 32.)
    learn(a, z)
    learn(z, a)
    learn(a, n, wire.NODE)
    learn(z, n, wire.NODE)
    listener = Monitor()
    dest = mailbox(z.lx.address)
    own = deliver(a, n, dest, 'Ours', listener=listener)
    assert contact(a, own) == 'open'
    assert [m.content for m in listener.received] == [b'Ours']
    a.mail = replace(a.mail, country='US', carry={'from': ['board'], 'to': ['lx']})
    source = parse('bbs:K2ABC')
    assert a.file(Draft('text', 'one', b'Theirs', source, 'callsign', 'News', a._now(), (dest,)), door='bbs').ok
    row = next(r for r in a.outbox() if r['state'] == 'waiting')
    step, = plan(a, row, now=datetime.now(timezone.utc))
    assert step.reason.startswith('Private.')
    a.lx.begin(row['copy_id'])
    run(a.lx, n.lx, listener=listener)
    a.lx.settle()
    assert contact(a, a.copy(row['copy_id'])) == 'private'
    listener = Monitor()
    z.lx.collect(n.lx.node)
    run(z.lx, n.lx, listener=listener)
    assert len(z.inbox()) == 2 and not listener.received
    assert {contact(z, m) for m in z.inbox()} == {'private'}


def test_carried_mail_on_an_open_call_to_its_recipient(network):
    a, z = network('A', mode='open'), network('B')
    learn(a, z)
    a.mail = replace(a.mail, country='US', carry={'from': ['board'], 'to': ['lx']})
    dest = mailbox(z.lx.address)
    assert a.file(Draft('text', 'one', b'Hello', parse('bbs:K2ABC'), 'callsign', 'News', a._now(), (dest,)),
                  door='bbs').ok
    row, = a.outbox()
    a.lx.begin(row['copy_id'])
    listener = Monitor()
    run(a.lx, z.lx, listener=listener)
    a.lx.settle()
    assert listener.received[0].content == WARNING.encode() and b'Hello' in listener.received[1].content
    assert all(12 not in m.fields for m in listener.received)


def test_large_delivery_records_the_resource_receipt(network):
    a, z = network('A'), network('B')
    learn(a, z)
    body = 'Text ' * 250
    sent = deliver(a, z, mailbox(z.lx.address), body)
    attempt, = a.attempts(sent['copy_id'])
    assert attempt['delivery'] == 'resource' and attempt['record']
    assert mail._contents(z.inbox()[0])[0] == body


def test_node_by_mailbox(network):
    n, z = network('N', node=True, mode='plain'), network('B')
    n.held_mail = HeldMail(mailboxes=[show(mailbox(z.lx.address))])
    a = network('A', via=show(mailbox(n.lx.node)))
    n.lx.store.costs = (13., 0., 32.)
    learn(a, z)
    learn(z, a)
    learn(a, n, wire.NODE)
    learn(z, n, wire.NODE)
    sent = deliver(a, n, mailbox(z.lx.address))
    assert sent['state'] == 'taken' and not n.inbox()
    assert n.lx.listing()['held'][0]['count'] == 1
    z.lx.collect(n.lx.node)
    run(z.lx, n.lx)
    assert z.lx.status == 'collected' and not n.lx.listing()['held']
    assert z.inbox()[0]['proof'] == 'lx-signed'


def test_crossing_only_when_permitted(network):
    a, z = network('A'), network('B')
    learn(a, z)
    z.mail = replace(z.mail, carry={'from': [show(mailbox(a.lx.address))], 'to': ['wl']}, country='US')
    deliver(a, z, mailbox(z.lx.address), 'To: wl:K2ABC\nHello')
    row, = z.outbox()
    assert target(row) == parse('wl:K2ABC')
    assert 'Verified here only.' in mail._contents(row)[0] and not z.inbox()


def test_disabled_and_wrong_addresses(tmp_path):
    with closing(Room.open(tmp_path / 'room.db')) as room:
        with pytest.raises(ValueError, match='mail.lx'):
            mail.destinations(room, [parse('lx:' + 'ab'*16)])
        assert not (tmp_path / 'reticulum.db').exists()
    for name in ('K1ABC', 'a'*31, 'b'*33, 'g'*32):
        with pytest.raises(ValueError):
            parse('lx:' + name)


def test_commands(tmp_path, monkeypatch, capsys):
    import console
    from hfmodem import cli
    from hfmodem.core import config
    path = tmp_path / 'station.toml'
    monkeypatch.setenv('HFMODEM_STATION', str(path))
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HFMODEM_CONSOLE_DIRECT', '1')
    path.write_text('schema = 1\n[station]\nmycall="N0TEST"\ncontrol="local"\nregulatory="part97"\n'
                    'licence="extra"\n[mail.lx]\nname="Camp"\ndial_hz=7100100\n')
    assert cli.main(['mail', 'lx']) == 0
    address = capsys.readouterr().out.splitlines()[0].split()[-1]
    assert parse(address).net == 'lx'
    copy = tmp_path / 'backup.db'
    assert cli.main(['mail', 'lx', 'backup', str(copy)]) == 0
    assert cli.main(['mail', 'lx', 'backup', str(copy)]) != 0
    with closing(Store(copy)) as saved:
        assert show(mailbox(wire.destination(wire.DELIVERY, saved.identity.public))) == address
    with closing(mail.room()) as room:
        dest = parse('lx:' + 'ab'*16)
        room.card('Mailbox', [dest])
        assert mail._address(room, 'lx:Mailbox') == dest
        mail.enqueue(room, {dest: 'lx'}, {}, 'Storm', 'Rain', [], [])
    assert cli.main(['mail', 'call', '1', '--dry-run']) == 0
    assert console.main(['modem73', 'lx', '--dry-run']) == 0
    assert console.main(['modem73', 'kiss', '--port', '8123', '--dry-run']) == 0
    shown = capsys.readouterr().out
    assert 'Reticulum direct' in shown and '127.0.0.1:8123' in shown
    assert 'Private. Only the recipient can read the mail.' in shown
    path.write_text(path.read_text() + f'mode = "auto"\nopen = ["{show(dest)}"]\n')
    assert cli.main(['mail', 'out']) == 0
    listed = capsys.readouterr().out
    assert listed.splitlines()[0].endswith('Delivery\tContact') and 'Anyone listening can read both sides.' in listed
    assert cli.main(['mail', 'call', '1', '--dry-run']) == 0
    assert 'Open. Anyone' in capsys.readouterr().out
    for bad in (dict(mode='plain', via=address), dict(hfmodem=[address], open=[address]), dict(open='x')):
        with pytest.raises(config.ConfigError):
            Reticulum('a', **bad)


def test_station_loop_simulated_modem73(network):
    import threading
    from types import SimpleNamespace
    import numpy as np
    from consolelib.modem73 import exchange
    from hfmodem.lxmf.interface import Modem73

    a, z = network('A', mode='plain'), network('B', mode='plain')
    learn(a, z)
    dest = mailbox(z.lx.address)
    a.lx.queue_mail(dest, 'to', 'News', 'Water')
    near, far = Modem73('K1ABC'), Modem73('K2ABC')
    samples = 0
    class Lane:
        def listen(self):
            nonlocal samples
            if z.lx.queue:
                samples += 4*48000
                far.feed(np.zeros(4*48000), samples/48000)
                for burst in far.send(z.lx.take(), samples/48000):
                    yield SimpleNamespace(at=samples, samples=burst)
                    samples += len(burst)
            if samples > 48000*300:
                pytest.fail('the contact did not finish')
            samples += 48000

        def transmit(self, burst, **options):
            nonlocal samples
            samples += len(burst)
            for packet in far.feed(burst, samples/48000):
                z.lx.feed(packet)
            return samples

    station = SimpleNamespace(lanes={'modem73': Lane()}, audio=SimpleNamespace(sample_now=lambda: samples),
                              _stop=threading.Event())
    assert exchange(a, station, near, 'send', 1) == 0
    assert a.attempts(1)[0]['delivery'] == 'signed'
    assert mail._contents(z.inbox()[0])[0] == 'Water'


class Channel:
    """The other station's modem and mail on a simulated MODEM73 channel."""

    def __init__(self, room, call, **options):
        import threading
        from types import SimpleNamespace
        from hfmodem.lxmf.interface import Modem73
        self.lx, self.modem = room.lx, Modem73(call, **options)
        self.samples = 0
        self.lanes, self._stop = {'modem73': self}, threading.Event()
        self.audio = SimpleNamespace(sample_now=lambda: self.samples)

    def listen(self):
        from types import SimpleNamespace
        import numpy as np
        if self.lx.queue:
            self.samples += 4*48000
            self.modem.feed(np.zeros(4*48000), self.samples/48000)
            for burst in self.modem.send(self.lx.take(), self.samples/48000):
                yield SimpleNamespace(at=self.samples, samples=burst)
                self.samples += len(burst)
            self.lx.sent(self.lx.clock())
        assert self.samples < 48000*600, 'the contact did not finish'
        yield SimpleNamespace(at=self.samples, samples=np.zeros(48000))
        self.samples += 48000
        self.lx.clock.now += 1
        self.lx.tick()

    def transmit(self, burst, **options):
        self.samples += len(burst)
        for packet in self.modem.feed(burst, self.samples/48000):
            self.lx.feed(packet)
        return self.samples


@pytest.mark.parametrize('known', [True, False])
def test_station_that_frames_its_packets_in_ax25(network, known):
    """The operator gives an address. Its framing comes from its announce or its answer to our path request."""
    from consolelib.modem73 import exchange
    from hfmodem.lxmf.interface import AX25, Modem73
    a, z = network('A', mode='private'), network('B', mode='private')
    if known:
        a.lx.ax25 = True
        learn(a, z)
    a.lx.queue_mail(mailbox(z.lx.address), 'to', 'News', 'Water')
    assert exchange(a, Channel(z, 'W1AW-3', ui=AX25), Modem73('K1ABC'), 'send', 1) == 0
    assert a.attempts(1)[0]['outcome'] == 'delivered'
    assert mail._contents(z.inbox()[0])[0] == 'Water'
    assert a.lx.framed(z.lx.address) and a.lx.framed() and not a.lx.framed(bytes(16))
    assert not a.lx.link and not z.lx.link


def test_a_reply_in_the_same_call(network):
    from consolelib.modem73 import exchange
    from hfmodem.lxmf.interface import Modem73
    a, z = network('A', mode='private'), network('B', mode='private')
    learn(a, z)
    learn(z, a)
    a.lx.queue_mail(mailbox(z.lx.address), 'to', 'News', 'Water')
    z.lx.reply = z.lx.compose(a.lx.address, b'Thanks')
    assert exchange(a, Channel(z, 'K2ABC'), Modem73('K1ABC'), 'send', 1) == 0
    assert a.attempts(1)[0]['outcome'] == 'delivered'
    assert mail._contents(a.inbox()[0])[0] == 'Thanks'
    assert not z.lx.link


def test_announce_reaches_both_kinds_of_station(network):
    from consolelib.modem73 import exchange
    from hfmodem.lxmf.interface import AX25, Modem73
    a, y, z = network('A'), network('N'), network('B')
    for options, heard in (({}, False), (dict(ui=AX25), True)):
        a.lx.ax25 = heard
        learn(a, z)
        assert a.lx.framed(z.lx.address) == heard
        assert exchange(a, Channel(y, 'K2ABC', **options), Modem73('K1ABC'), 'announce') == 0
        assert y.lx.peer(a.lx.address)
        y.lx.paths.clear()
        z.lx.clock.now += 5


def test_mail_verified_after_it_was_filed(network):
    a, z = network('A'), network('B')
    learn(a, z)
    deliver(a, z, mailbox(z.lx.address))
    with z.lx.store.db as db:
        db.execute('UPDATE inbox SET verified=0')
    with z._change() as db:
        db.execute("UPDATE message SET proof='none'")
    learn(z, a)
    assert z.inbox()[0]['proof'] == 'lx-signed'
    assert [m.verified for m in z.lx.store.inbox()] == [True]


def test_plain_mail_while_another_link_is_idle(network):
    a, n, z = network('A', mode='private'), network('N'), network('B')
    learn(a, z)
    learn(n, z)
    a.lx.send(a.lx.compose(z.lx.address, b'sealed'))
    while not z.lx.store.mode(a.lx.message.id):
        for src, dest in ((a, z), (z, a)):
            for packet in src.lx.take():
                dest.lx.feed(packet)
    n.lx.send(n.lx.compose(z.lx.address, b'plain'), mode='plain')
    run(n.lx, z.lx)
    assert n.lx.status == 'delivered' and z.lx.link
    assert {contact(z, m) for m in z.inbox()} == {'private', 'plain'}


def test_loopback_kiss_bridge_transmits_and_receives():
    import socket
    import threading
    from types import SimpleNamespace
    from consolelib.modem73 import exchange
    from hfmodem.ax25 import kiss
    from hfmodem.lxmf.interface import Local, Modem73

    incoming = bytes(range(220))
    outgoing = bytes(reversed(incoming))
    near, far = Modem73('K1ABC'), Modem73('K2ABC')
    wave, = far.send([incoming], 0)
    samples = len(wave) + 4*48000
    stop = threading.Event()
    class Lane:
        started = False

        def listen(self):
            import numpy as np
            assert not self.started
            self.started = True
            yield SimpleNamespace(at=0, samples=wave)
            yield SimpleNamespace(at=len(wave), samples=np.zeros(4*48000))

        def transmit(self, burst, **options):
            assert far.feed(burst, (samples+len(burst))/48000) == [outgoing]
            stop.set()
            return samples + len(burst)

    station = SimpleNamespace(lanes={'modem73': Lane()}, audio=SimpleNamespace(sample_now=lambda: samples), _stop=stop)
    with closing(Local()) as server, socket.create_connection(server.address, timeout=2) as client:
        server.accept(2)
        client.sendall(kiss.encode(outgoing))
        exchange(None, station, near, 'kiss', local=server)
        assert stop.is_set()
        assert list(kiss.Parser().feed(client.recv(1024))) == [(0, 0, incoming)]


def test_node_refuses_unlisted_recipient(network):
    node = network('N', node=True)
    value = V['lxmf']['propagated']
    assert node.lx.store.hold(b(value['upload']), 1) == 0xf6
    assert not node.lx.listing()['held']


def test_mail_to_reticulum_keeps_the_sender_and_requires_permission(network):
    a, z = network('A'), network('B')
    learn(a, z)
    dest = mailbox(z.lx.address)
    source = parse('bbs:K2ABC')
    draft = Draft('text', 'one', b'Hello', source, 'callsign', 'News', a._now(), (dest,))
    assert not a.file(draft, door='bbs').ok
    a.mail = replace(a.mail, country='US', carry={'from': ['board'], 'to': ['lx']})
    assert a.file(draft, door='bbs').ok
    row, = a.outbox()
    assert target(row) == dest
    allowed = a.mail
    a.mail = replace(a.mail, carry={})
    with pytest.raises(ValueError, match='held'):
        a.lx.begin(row['copy_id'])
    a.mail = allowed
    assert not a.attempts(row['copy_id'])
    a.lx.begin(row['copy_id'])
    run(a.lx, z.lx)
    a.lx.settle()
    received, = z.inbox()
    assert show(source) in mail._contents(received)[0]
    learn(z, a)
    deliver(z, a, mailbox(a.lx.address), 'Received', received)
    reply, = a.waiting(source, for_door='bbs')
    assert target(a.copy(reply.copy_id)) == source and b'Received' in reply.raw


def test_unanswered_call_and_change_of_mode(network):
    a, z = network('A'), network('B')
    dest = mailbox(z.lx.address)
    a.lx.queue_mail(dest, 'to', 'News', 'Hello')
    row, = a.outbox()
    step, = plan(a, row, now=datetime.now(timezone.utc))
    a.mail = replace(a.mail, lx=replace(a.mail.lx, mode='plain'))
    plain, = plan(a, row, now=datetime.now(timezone.utc))
    assert mail.call_key(step) != mail.call_key(plain)
    a.mail = replace(a.mail, lx=a.lx.settings)
    for known in (False, True):
        if known:
            learn(a, z)
        a.lx.begin(row['copy_id'])
        assert a.lx.status == ('calling' if known else 'path')
        a.lx.progress()
        a.lx.take()
        a.lx.finish('failed')
        a.lx.settle()
        attempt = a.attempts(row['copy_id'])[0]
        assert attempt['outcome'] == 'no-link' and attempt['bytes'] == 0
        assert a.outbox()[0]['state'] == 'waiting'
