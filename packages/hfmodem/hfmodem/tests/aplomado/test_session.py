# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import random

import pytest

from hfmodem.aplomado import frames as f, gears
from hfmodem.aplomado.air import Beacon
from hfmodem.aplomado.session import Burst, FEATURES, Session

from .channel import Channel, MODES, Wave, received, reception


@pytest.mark.parametrize('narrow', [False, True])
def test_duplex_loss_and_late_copy(narrow):
    c = Channel(narrow=narrow, hz=1150 if narrow else 1500, delay=.15)
    c.connect()
    a, b = c.ends
    payloads = [random.Random(i).randbytes(5000) for i in range(2)]
    losses = iter(['lost', 'all', None, None, 'lost'])
    c.impair = lambda i, tx: next(losses, None) if tx.frame.kind in (f.DATA, f.PARTS) else None
    for station, data in zip(c.ends, payloads):
        station.write(data)
    c.run(lambda: all(s.confirmed == 5000 for s in c.ends), 1500)
    for _, i, burst, heard in reversed(c.log.copy()):
        if heard.payload and burst.frame.kind in (f.DATA, f.PARTS, f.ACK):
            c.ends[1-i].heard(heard)
    for i, data in enumerate(payloads):
        assert received(c.ends[1-i]) == data
        assert c.ends[i].progress(5) == (len(data), 0)
    assert a.peer.session == b.peer.session
    a.disconnect()
    c.run(lambda: not a.active and not b.active and c.sent(f.ID))
    assert c.sent(f.DISC)[0].frame.body == dict(id='DE A1AA SK')
    assert c.sent(f.ID)[0].frame.body == dict(id='DE B2BB 73')


def test_partial_credit_and_lost_first_part():
    c = Channel(snr=11)
    c.connect()
    a, b = c.ends
    data = random.Random(0).randbytes(1792)
    a.write(data)
    once = iter([{0, 2}])
    c.impair = lambda i, tx: next(once, None) if tx.frame.kind == f.PARTS else None
    c.run(lambda: a.ahead)
    assert a.confirmed == 0 and a.queued == len(data) and a.ahead == 896
    assert received(b) == b''
    c.run(lambda: not a.queued)
    assert received(b) == data
    first, second = c.sent(f.PARTS)
    assert first.frame.sequence != second.frame.sequence
    assert [p.offset for p in second.frame.body] == [0, 896]
    assert c.sent(f.ACK)[0].frame.body.mask == 10


def test_rvs_and_damaged_part_combining():
    c = Channel(snr=11)
    c.connect()
    data = random.Random(0).randbytes(1700)
    c.a.write(data)
    faults = iter([{0, 1, 2}, {0, 1, 2}, {1, 2, 3}])
    c.impair = lambda i, tx: next(faults, None) if tx.frame.kind == f.PARTS else None
    c.run(lambda: not c.a.queued)
    first, second, third, last = c.sent(f.PARTS)
    assert [first.rv, second.rv, third.rv, last.rv] == [0, 1, 2, 0]
    assert first.frame == second.frame == third.frame
    assert c.sent(f.ACK)[2].frame.body.mask == 9
    assert received(c.b) == data


def test_recut_overlaps_and_late_ack():
    c = Channel(snr=25)
    c.connect()
    data = random.Random(0).randbytes(8000)
    c.a.write(data)
    c.impair = lambda i, tx: 'lost' if tx.frame.kind == f.ACK else None
    c.run(lambda: len(c.sent(f.PARTS)) == 3)
    first, repeat, recut = c.sent(f.PARTS)
    assert repeat.frame == first.frame and repeat.rv == 3
    assert recut.gear == 'G6' and recut.frame.sequence != first.frame.sequence
    c.a.heard(reception(c.sent(f.ACK)[0], c.now))
    assert c.a.confirmed == 6480
    c.impair = lambda i, tx: None
    c.run(lambda: not c.a.queued)
    assert received(c.b) == data


def test_file_epochs_and_urgent_chat():
    c = Channel()
    c.connect()
    c.a.file('first', b'one')
    c.a.file('second', b'two')
    c.a.write(b'mail')
    c.a.chat('hi')
    c.run(lambda: c.a.progress(2)[0] and not c.a.link.outbox.ready())
    assert received(c.b, 1) == b'hi\n'
    assert received(c.b) == b'mail'
    files = [e[1:] for e in c.b.events if e[0] == 'file']
    assert files == [('first', b'one'), ('second', b'two')]
    chat, second = c.sent(f.DATA)
    assert chat.frame.flags & f.URGENT and not chat.frame.flags & f.LAST
    assert second.frame.flags & f.EPOCH
    assert [p.stream for p in c.sent(f.PARTS)[0].frame.body] == [2, 5]


def test_call_rounds_and_disappearing_peer():
    c = Channel()
    c.b.listening = False
    c.a.call('A1AA', 'B2BB')
    c.run(lambda: not c.a.active)
    calls = c.sent(f.CONNECT)
    assert len(calls) == 15 and len({b.frame.sequence for b in calls}) == 3
    assert [b.gear for b in calls] == ['G1'] * 10 + ['G0'] * 5
    c.b.listening = True
    c.connect()
    c.a.write(bytes(600))
    c.impair = lambda i, tx: 'lost'
    c.run(lambda: not c.a.active)
    assert c.a.lost == 600
    assert c.sent(f.DATA)[-1].gear == 'G0'


def test_crossed_calls():
    c = Channel(delay=.2)
    a, b = c.ends
    a.call('A1AA', 'B2BB')
    b.call('B2BB', 'A1AA')
    smaller = min(a.peer.session, b.peer.session)
    c.run(lambda: a.connected and b.connected)
    assert a.peer.session == b.peer.session == smaller
    assert a.leads != b.leads


@pytest.mark.parametrize('gear', ['G0', 'N0', 'N1', 'N1H', 'N2', 'N2H', 'N3', 'N4', 'N5'])
@pytest.mark.parametrize('content', ['A1AA 59 WI', dict(m='q', u='A1AA')])
def test_a_short_contact_goes_out_in_any_narrow_gear_as_text_or_fields(gear, content):
    c = Channel()
    c.a.datagram('A1AA', 'CQ', 10, content, gear=gear)
    c.run(lambda: any(e[0] == 'datagram' for e in c.b.events))
    assert [e[-1] for e in c.b.events if e[0] == 'datagram'] == [content]


def test_datagram_retries_and_beacon():
    c = Channel()
    missed = iter(['lost'] * 3)
    c.impair = lambda i, tx: next(missed, None) if i else None
    seq = c.a.datagram('A1AA', 'B2BB', 0, 'PING', ack=True)
    c.run(lambda: not c.a.datagrams)
    assert [b.rv for b in c.sent(f.DATAGRAM)] == [0, 3, 3, 3]
    assert all(b.frame.sequence == seq and b.frame.session == 0 for b in c.sent(f.DATAGRAM))
    assert len(c.sent(f.ACK)) == 4
    assert [e[-1] for e in c.b.events if e[0] == 'datagram'] == ['PING']
    c.a.datagram('A1AA', '#TEST', 1, 'hello', ack=True)
    c.a.beacon(Beacon('A1AA', 1, 0, 30, 'FN42'))
    c.run(lambda: any(e[0] == 'beacon' for e in c.b.events))
    assert len(c.sent(f.ACK)) == 4
    with pytest.raises(ValueError):
        c.a.datagram('A1AA', 'CQ', 0, 'hi', gear='G1H')


def test_stock_station():
    """Independent wide caller, fixed call sequence per round and a lost reply."""
    s = Session(wave=Wave, calls=['B2BB-1'], listening=True, features=FEATURES | f.FAST)
    hello = f.Frame(f.CONNECT, 'A1AA', 'B2BB-1', 1, 111, 0x7d, 0,
                    dict(gear='G2', proto=f.PROTOCOL, comp=['zstd', 'zlib'], caps=['chat', 'file', 'qso']))
    at = 1.
    for expected in ('G1', 'N1', 'G0'):
        call = reception(Burst(hello, 'G1', 1500), at)
        s.heard(call)
        end = call.end / 48000
        assert s.due(end + .37) is None
        reply = s.due(end + .38)
        assert reply.burst.gear == expected and reply.burst.frame.body['ack_seq'] == 1
        assert reply.burst.frame.src == 'B2BB-1' and reply.burst.frame.flags == 0x7d
        done = reception(reply.burst, reply.at).end / 48000
        s.sent(reply.at, done)
        at = done + 2
    data = f.Frame(f.DATA, 'A1AA', 'B2BB-1', 2, 111, 16, 1, f.Part(1, 16, 0, b'hi\n'))
    for rv in (0, 1, 2, 3, 0):
        heard = reception(Burst(data, 'G2', 1500, rv), at, damage='all' if rv < 3 and not received(s, 1) else ())
        s.heard(heard)
        end = heard.end / 48000
        turn = s.due(end + .38)
        ack = turn.burst.frame.body
        assert ack.sequence == 2
        if not received(s, 1):
            assert not ack.ok and ack.rv == rv + 1
        else:
            assert ack.ok and ack.mask == 1 and ack.count == 0
        done = reception(turn.burst, turn.at).end / 48000
        s.sent(turn.at, done)
        at = done + (4 if ack.ok else .38)
    assert received(s, 1) == b'hi\n'


def test_gear_boundaries():
    for steps in (gears.BASIC, gears.NARROW, gears.WIDE):
        for low, high in zip(steps, steps[1:]):
            assert gears.choose(steps, high.up, low.name) == high.name
            assert gears.choose(steps, high.up - .01, low.name) == low.name
            assert gears.choose(steps, high.minimum, high.name) == high.name
    for name in MODES:
        assert Wave.seconds(name, 0, gears.capacity(Wave, name)) <= 25


def throughput(name):
    if name in ('N2', 'N3'):
        ladder, features = gears.BASIC, FEATURES & ~f.EXT
    else:
        ladder, features = (gears.NARROW if gears.narrow(name) else gears.WIDE), FEATURES
    step = next(g for g in ladder if g.name == name)
    c = Channel(narrow=gears.narrow(name), features=features, snr=step.minimum + .25)
    c.connect()
    size = step.size * (3 * step.count + 5 * (step.steady or step.count))
    data = random.Random(12).randbytes(size)
    c.a.write(data)
    c.run(lambda: c.a.confirmed == size)
    bursts = [(t, tx.gear) for t, _, tx, _ in c.log if tx.frame.kind in (f.DATA, f.PARTS)]
    assert [mode for _, mode in bursts] == [name] * 8
    assert received(c.b) == data
    assert all(.68 <= t - prev.end / 48000 + 1e-6 < 1 for (_, _, _, prev), (t, _, _, _) in zip(c.log, c.log[1:]))
    return round(8 * size / (c.log[-1][3].end / 48000 - bursts[0][0]))


@pytest.mark.parametrize('name', MODES)
def test_goodput(name):
    assert throughput(name) > 0


def test_long_narrow_turns_leave_room_for_periodic_id():
    rng = random.Random(21)
    c = Channel(narrow=True, snr=rng.uniform(7, 25), seed=21, delay=rng.uniform(.05, .25))
    c.connect()
    data = rng.randbytes(14000), rng.randbytes(8000)
    for s, payload in zip(c.ends, data):
        s.write(payload)

    def fault(i, tx):
        x = rng.random()
        if x < .1:
            return 'absent'
        if x < .17:
            return 'lost'
        if x < .28 and tx.frame.kind in (f.DATA, f.PARTS):
            return 'all'
        if x < .48 and tx.frame.kind == f.PARTS:
            return {rng.randrange(len(tx.frame.body))}

    c.impair = fault
    c.run(lambda: all(s.connected and not s.queued for s in c.ends), 2000)
    assert received(c.b) == data[0] and received(c.a) == data[1]
    assert c.sent(f.ID)
