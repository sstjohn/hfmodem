# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
from random import Random
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core.contact_end import CallAnswer
from hfmodem.goshawk.messages import NO_FRONT, Call, read_control
from hfmodem.goshawk.modes import MODES
from hfmodem.goshawk.receive import receive
from hfmodem.goshawk.session import Session
from hfmodem.goshawk.station_runtime import Occupancy, Receiver, StationModem, modulate
from hfmodem.goshawk.wave import Block, Burst
from .test_receive import channel
from .test_transfer import CALLER, PEER, INVITE, KEY


def pair(limit=2, *, reverse=False):
    events = [[], []]
    a,b = [Session(notify=lambda *event, log=log: log.append(event)) for log in events]
    a.limit = b.limit = limit
    source, target = (PEER, CALLER) if reverse else (CALLER, PEER)
    b.calls, b.listen = [target], True
    a.connect(source, target, 0., INVITE.nonce)
    return a,b,events


def send(a,b,db=24,drop=False):
    now = a.due
    bursts = a.tick(now)
    assert bursts
    for burst in bursts:
        wave = burst.render()
        now += len(wave)/8000
        if not drop:
            rx = receive(channel(wave,db,int(now*100),hz=-103 if a.listen else 101))
            assert rx and rx.header == burst.header
            assert b.hear(rx, now)
    return bursts[-1]


@pytest.mark.parametrize('final', [False, True])
def test_interrupted_send_releases_contact_and_takes_next_call(final):
    from hfmodem.core.audio import BurstInvalidated

    events = []
    down, sent = threading.Event(), threading.Event()

    def transmit(*args, **kwargs):
        if not down.is_set():
            raise BurstInvalidated('output dropped')
        sent.set()
        return 48000

    def disconnected():
        events.append('down')
        down.set()

    contact = SimpleNamespace(receive_boundary=(0, 0), admit=lambda **kw: True,
                              release_if=lambda idle, peer_closed: idle() and events.append('released'))
    air = SimpleNamespace(position=0, longest=30, contact=contact, send=transmit)
    modem = StationModem(air)
    if final:
        caller = Session()
        modem.set_mycall([PEER])
        modem.set_listen(True)
        caller.connect(CALLER, PEER, 0.)
        send(caller, modem.session)
        send(modem.session, caller)
        caller.disconnect(caller.last_rx)
        send(caller, modem.session)
        air.position = round(modem.session.due*48000)+1
    else:
        modem.connect(CALLER, PEER)
    modem.start(SimpleNamespace(modem_warning=events.append, modem_disconnected=disconnected,
                                modem_over=lambda *args: events.append(args)))
    try:
        assert down.wait(5)
        assert events[:4] == ['output dropped', 'released', (False, 0), 'down']
        modem.connect(CALLER, PEER)
        assert sent.wait(5)
    finally:
        modem.stop()


def test_compressed_contact():
    a, b, events = pair()
    assert not any(events)
    a.compress = b.compress = True
    send(a, b)
    send(b, a)
    out = b'Hello from W1AW. ' * 30
    back = b'Good morning, thanks for the call. ' * 15
    a.write(out, a.due)
    b.write(back, a.due)
    for sender, peer in ((a, b), (b, a)):
        data = send(sender, peer)
        ctl, _ = read_control(receive(data.render()), KEY, sender.link.direction)
        assert ctl.ext[15][0] & 0x80
    send(a, b)
    assert not a.waiting and not b.waiting
    for log, text in zip(events, (back, out)):
        assert b''.join(e[1] for e in log if e[0] == 'data_received') == text
        assert not any(e[0] == 'warning' for e in log)
    b.disconnect(b.last_rx)
    send(b, a)
    send(a, b)
    assert all(('over', True, 0) in log for log in events)
    # Which one closed decides whose ID goes first.
    assert a.peer_closed is True and b.peer_closed is False


def test_two_stations():
    a,b,events = pair()
    send(a,b)
    send(b,a,drop=True)
    send(a,b)
    send(b,a)
    assert a.link and b.link
    out, back = bytes(range(256))*4, bytes(range(239))*2
    a.write(out,a.due)
    b.write(back,a.due)
    first = send(a,b)
    send(b,a,drop=True)
    assert a.waiting and b.waiting
    modes = set()
    for _ in range(15):
        modes.add(send(a,b).mode.rec)
        modes.add(send(b,a).mode.rec)
        if not a.waiting and not b.waiting:
            break
    assert not a.waiting and not b.waiting
    assert any(m > first.mode.rec and 12 <= m <= 26 for m in modes)
    for log, expected in zip(events,(back,out)):
        assert b''.join(e[1] for e in log if e[0] == 'data_received') == expected
    a.disconnect(a.last_rx)
    send(a,b)
    send(b,a)
    assert not b.active and not a.link
    assert a.tick(a.due)[0].blocks[0].payload[4] == 16
    assert all(('over',True,0) in log for log in events)


@pytest.fixture
def sending_modem():
    a, b, events = pair()
    send(a, b)
    send(b, a)
    modem = StationModem(SimpleNamespace(longest=30, contact=SimpleNamespace(receive_boundary=(0, 0))))
    modem.session = a
    data = bytes(range(256))*64
    a.write(data, a.due)
    return modem, b, events, data


def texts(log):
    return b''.join(e[1] for e in log if e[0] == 'data_received')


def finish(a, b):
    for _ in range(20):
        send(a, b)
        send(b, a)
        if not a.link:
            break
    assert not a.link and not b.link


@pytest.mark.parametrize('lost', [False, True])
def test_withdraw_then_disconnect(sending_modem, lost):
    modem, b, events, data = sending_modem
    a = modem.session
    reports = []
    modem.observer = SimpleNamespace(modem_buffer=reports.append, modem_clean_tx_buffer=reports.append)
    send(a, b)
    sent = len(texts(events[1]))
    modem.clean_tx_buffer()
    assert reports == ['FAILED'] and a.waiting == len(data)
    modem.withdraw_tx_buffer()
    assert reports == ['FAILED', a.waiting] and sent <= a.waiting < sent+255
    kept = a.waiting
    a.disconnect(a.last_tx)
    send(b, a, drop=lost)
    finish(a, b)
    assert all(('over', True, 0) in log for log in events)
    assert texts(events[1]) == data[:kept]
    reports.clear()
    modem.withdraw_tx_buffer()
    assert not reports


def test_a_text_after_a_withdrawal_arrives_whole(sending_modem):
    modem, b, events, data = sending_modem
    a = modem.session
    send(a, b)
    modem.withdraw_tx_buffer()
    kept = a.waiting
    assert a.link.pending_payload()[1] and a.link.queue
    a.write(b'goodbye\r', a.last_tx)
    a.disconnect(a.last_tx)
    send(b, a)
    finish(a, b)
    assert texts(events[1]) == data[:kept]+b'goodbye\r'


def test_restart_after_withdrawal(sending_modem):
    modem, b, events, data = sending_modem
    a = modem.session
    tx, = a.tick(a.due)
    rx = receive(tx.render())
    _, first = read_control(rx, KEY, 0)
    rx.soft[first].fill(0)
    assert b.hear(rx, a.last_tx) and b.link.held
    b.link.wanted = 13
    modem.withdraw_tx_buffer()
    kept = a.waiting
    assert 0 < kept < len(data)
    a.disconnect(a.last_tx)
    send(b, a)
    link = a.link
    finish(a, b)
    assert link.epoch and texts(events[1]) == data[:kept]


@pytest.mark.parametrize('arbiter, expected', [
    (SimpleNamespace(contact_attended=True), True),
    (SimpleNamespace(), False),
])
def test_runtime_attended(arbiter, expected):
    contact = SimpleNamespace(receive_boundary=(0, 0), admit=lambda **kw: True, arbiter=arbiter)
    modem = StationModem(SimpleNamespace(longest=30, contact=contact))
    modem.attended = not expected
    seen = []
    modem.observer = SimpleNamespace(modem_connected=lambda *args: seen.append(modem.attended))
    modem.set_mycall([PEER])
    modem.set_listen(True)
    caller, _, _ = pair()
    send(caller, modem.session)
    assert seen == [expected]
    assert modem.session.attended is expected
    modem.attended = not expected
    assert modem.session.attended is not expected


@pytest.mark.parametrize('attended', [False, True])
def test_busy_contact_ids(attended):
    a, b, events = pair()
    send(a, b)
    send(b, a)
    if attended:
        a.attended = b.attended = True
    else:
        assert a.attended is b.attended is False
    ids = {s: s._id() for s in (a, b)}
    previous = {s: s.last_rx for s in (a, b)}
    start = a.last_rx
    while a.last_rx-start <= 1200:
        now = a.last_rx+40
        a.write(b'x', now)
        for sender, peer in ((a, b), (b, a)):
            now = max(now, sender.due)
            *prefix, ordinary = sender.tick(now)
            assert ordinary != ids[sender]
            if not attended:
                assert now-previous[sender] < 600
            if not attended and now-previous[sender] >= 510:
                assert prefix == [ids[sender]]
                previous[sender] = now
            else:
                assert not prefix
            for burst in (*prefix, ordinary):
                now += burst.header.samples/8000
                assert peer.hear(receive(burst.render()), now)
        assert not a.waiting
    assert texts(events[1])
    a.disconnect(a.last_rx)
    send(a, b)
    ack, identification = b.tick(b.due)
    assert identification == ids[b]
    end = b.last_tx-identification.header.samples/8000
    assert a.hear(receive(ack.render()), end)
    assert not a.link and not b.link
    assert not a.tick(end+2.49)
    assert a.tick(end+2.5) == (ids[a],)


@pytest.mark.parametrize('action', ['timeout', 'wake'])
def test_overdue_id_waits_for_room_on_repeat(action):
    a, b, _ = pair()
    a.longest = b.longest = 8
    send(a, b)
    send(b, a)
    if action == 'wake':
        send(a, b)
        send(b, a)
        a, b = b, a
    else:
        # Fill the send window so the first timeout poll repeats the long burst.
        for _ in range(6):
            a.link.burst()
    a.link.speed = 9
    a.link.duration = 3
    a.write(bytes(1500), max(a.last_tx, a.last_rx))
    original, = a.tick(a.due)
    assert a.action == action
    assert original.header.samples <= 8*8000 < original.header.samples+a._id().header.samples
    due = a.next_id = a.due
    bursts = a.tick(due)
    assert sum(tx.header.samples for tx in bursts) <= 8*8000
    assert len(bursts) == 1 and bursts[0] is original
    assert a.next_id == due

    assert b.hear(receive(original.render()), a.last_tx)
    send(b, a)
    now = a.due
    identification, ordinary = a.tick(now)
    assert identification == a._id()
    assert identification.header.samples+ordinary.header.samples <= 8*8000
    assert a.next_id == now+510


@pytest.mark.parametrize('action', ['wake', 'send'])
@pytest.mark.parametrize('delay', [.3, 1., 1.8, 2.05])
def test_write_during_peer_id(action, delay):
    a, b, events = pair()
    send(a, b)
    send(b, a)
    send(a, b)
    send(b, a)
    assert a.action == 'idle' and not b.action
    sender, peer, log = (a, b, events[0]) if action == 'wake' else (b, a, events[1])
    start = b.last_tx+8
    sender.write(b'first', start)
    sender.next_id = start
    identification, burst = sender.tick(start)
    assert identification == sender._id()
    wave = np.concatenate([modulate(identification), modulate(burst), np.zeros(800)])
    receiver = Receiver()
    heard = []
    for end in range(400, len(wave), 400):
        now = start+end/8000
        for rx in receiver.feed(wave[end-400:end]):
            assert peer.hear(rx, now)
            heard.append(rx.header)
            if len(heard) == 1:
                hold_until = now+3.5
        if end == round(delay*8000):
            peer.write(b'held', now)
            assert peer.action == action
            if not heard:
                assert peer.due == now
        # The 0.3 s deadline is already overdue when the receiver acquires sync.
        if receiver.start is not None or heard:
            assert not peer.tick(now, arriving=receiver.start is not None)
        if len(heard) == 1:
            assert peer.due >= hold_until
    assert heard == [identification.header, burst.header]
    send(peer, sender)
    assert texts(log) == b'held'


def test_overdue_id():
    a, b, _ = pair()
    send(a, b)
    send(b, a)
    a.attended = True
    a.next_id = a.due
    ordinary, = a.tick(a.due)
    assert b.hear(receive(ordinary.render()), a.last_tx)
    a.attended = False
    assert not a.tick(a.last_tx)
    send(b, a)
    identification, ordinary = a.tick(a.due)
    assert identification == a._id() != ordinary


def test_ids_and_lost_disc_ack():
    a,b,events = pair(0)
    send(a,b)
    send(b,a)
    a.next_id = 0
    bursts = a.tick(a.due)
    assert len(bursts) == 2
    assert bursts[0].blocks[0].payload[4] == 16
    for tx in bursts:
        assert b.hear(receive(tx.render()), a.last_tx)
    send(b,a)
    a.disconnect(a.last_rx)
    assert send(a,b).mode.rec == 31
    assert send(b,a,drop=True).mode.rec == 31
    assert send(a,b).mode.rec == 3
    assert send(b,a).mode.rec == 3
    assert not a.link and not b.link


@pytest.mark.parametrize('longest,retry', [(30, 3), (5, 9)])
def test_lost_disc(longest, retry):
    a,b,events = pair()
    a.longest = longest
    send(a,b)
    send(b,a)
    a.disconnect(a.last_rx)
    assert send(a,b,drop=True).mode.rec == 9
    assert send(a,b,drop=True).mode.rec == retry
    assert send(a,b).mode.rec == retry
    assert b.pending[0].mode.rec == retry
    send(b,a)
    assert all(('over', True, 0) in log for log in events)


@pytest.mark.parametrize('rec', [1,3,9,31])
def test_stream(rec):
    tx = INVITE.burst(MODES[rec])
    raw = channel(modulate(tx),12,4)
    receiver = Receiver()
    got = [r for i in range(0,len(raw),80) for r in receiver.feed(raw[i:i+80])]
    assert len(got) == 1
    assert got[0].header == tx.header
    assert Call.parse(got[0].read(0)[0]).key == KEY


def test_weak_call_and_answer():
    a,b,_ = pair()
    for sender, peer in ((a,b), (b,a)):
        burst, = sender.tick(sender.due)
        assert burst.mode.rec == 9
        rx = receive(channel(modulate(burst), -8, 1, fade=False))
        assert peer.hear(rx, sender.last_tx)
    assert a.link.key == b.link.key == KEY
    assert a.link.wanted == b.link.wanted == 9


def test_tone_fallback_and_wake():
    a,b,events = pair()
    send(a,b,drop=True)
    assert send(a,b).mode.rec == 3
    send(b,a)
    send(a,b)
    send(b,a)
    assert a.action == 'idle'
    b.write(b'Wake up',b.last_tx+1)
    assert b.action == 'wake' and b.due < a.due
    send(b,a)
    assert ('data_received',b'Wake up') in events[0]
    send(a,b)
    assert b.waiting == 0


def after_mail():
    """The caller has heard the peer's last answer, and the client has hung up."""
    a, b, events = pair()
    send(a, b)
    send(b, a)
    a.peer_closes = True
    a.disconnect(a.last_rx)
    return a, b, events


def test_a_gateway_closes_by_itself_after_the_mail():
    a, b, events = after_mail()
    heard = a.last_rx
    assert not a.tick(a.due) and a.due == heard+3
    assert not a.tick(heard+2.9, arriving=True)
    b.disconnect(heard+1)
    b._schedule('send', heard+1)
    send(b, a)
    assert ('told', 'link', f'closed by {PEER}') in events[0]
    answer = a.tick(a.due)[0]
    assert b.hear(receive(answer.render()), a.last_tx)
    assert not a.link and not b.link
    assert [e[1] for log in events for e in log if e[0] == 'over'] == [True, True]


def test_a_silent_peer_is_disconnected_after_the_wait():
    a, b, _ = after_mail()
    heard = a.last_rx
    assert not a.tick(a.due)
    assert a.tick(heard+3) and a.discs == 1


def test_the_peers_last_data_is_answered_before_the_wait():
    a, b, _ = pair()
    send(a, b)
    send(b, a)
    b.write(b'FQ\r', b.last_rx)
    send(a, b)
    send(b, a)
    a.peer_closes = True
    a.disconnect(a.last_rx)
    assert send(a, b).mode.frames and not a.discs
    assert b.waiting == 0


@pytest.mark.parametrize('closing', [False, True])
def test_a_signal_whose_start_was_missed_holds_the_retry(closing):
    a, b, _ = pair()
    send(a, b)
    send(b, a)
    if closing:
        a.disconnect(a.last_rx)
    send(a, b, drop=True)
    due = a.due
    assert not a.tick(due, occupied=True) and not a.tick(due+4, occupied=True)
    assert a.tick(due+4.1)
    due = a.due
    assert a.tick(due+6, occupied=True)


def test_the_channel_is_occupied_by_a_strong_signal_only():
    rng = np.random.default_rng(1)
    quiet = lambda s: rng.normal(size=int(8000*s))
    tone = lambda s, level: level*np.sin(2*np.pi*1500*np.arange(int(8000*s))/8000)
    channel = Occupancy()
    channel.push(tone(1, 9)+quiet(1), False)
    assert not channel.occupied
    channel = Occupancy()
    channel.push(quiet(3), False)
    assert not channel.occupied
    channel.push(quiet(2)+tone(2, .1), False)
    assert not channel.occupied
    channel.push(quiet(4)+tone(4, 2), False)
    assert channel.occupied
    channel.push(quiet(.4), False)
    assert not channel.occupied


def test_echoes_in_the_body_hold_the_speed_the_preamble_would_raise():
    a, b, _ = pair()
    send(a, b)
    send(b, a)
    send(a, b, drop=True)
    burst = Burst(MODES[22], (Block(b'other', 6543),)*2)
    wave = modulate(burst)
    for ms, gain in ((2, .7), (5, .5), (7, .3)):
        wave[8*ms:] += gain*modulate(burst)[:-8*ms]
    rx = receive(channel(wave, 24, 1, fade=False))
    assert rx.header == burst.header and rx.snr > 14 and rx.body < 9
    a.link.wanted = 22
    assert not a.hear(rx, a.last_tx+1)
    assert a.link.wanted == 20
    a.body = np.inf
    a._measure(receive(channel(modulate(burst), 24, 1, fade=False)).body)
    a.level, a.margin = 24., 0.
    a._recommend(24.)
    assert a.link.wanted == 26


def test_fixed_contact(monkeypatch):
    monkeypatch.setattr('hfmodem.goshawk.session.recommend', lambda *args: 11)
    a,b,events = pair()
    monkeypatch.setattr(a.random, 'uniform', lambda lo,hi: 17 if lo == 15 else 4)
    data = bytes((37*i*i + 11*i + 91*(i//8)) % 256 for i in range(220))
    steps = [
        (9,'1584b0523700000dab3e9b3c8b0012348a'),
        (9,'400000010a08021234020a'),
        (11,'01c0002d0101000b011f'),
        (31,'0000802d0401c00b011f'),
        (11,'0200012d0101040301401100'),
        (31,'0242802d'),
        (31,'0440002d'),
        (31,'0482802d'),
        (9,'400000010a0104'),
        (9,'400000010a0105')]
    for i,(rec, expected) in enumerate(steps):
        sender, peer = (a,b) if i % 2 == 0 else (b,a)
        if i == 2:
            a.link.size = b.link.size = 1
            a.write(data, a.last_rx)
        if i == 6:
            assert a.due == a.last_rx+17
        if i == 8:
            a.disconnect(a.last_rx)
        tx = sender.tick(sender.due)[0]
        assert tx.mode.rec == rec
        assert tx.blocks[0].payload.rstrip(b'\0') == bytes.fromhex(expected).rstrip(b'\0')
        rx = receive(tx.render())
        if i == 2:
            rx.soft[2].fill(0)
        assert peer.hear(rx,sender.last_tx)
    assert b''.join(e[1] for e in events[1] if e[0]=='data_received') == data
    assert not a.link and not b.link


def arriving_reply(caller, start, wave, header):
    receiver = Receiver()
    assert not list(receiver.feed(wave[:8000], connected=True))
    assert receiver.start.header == header
    assert not caller.tick(start+1, arriving=True)
    rx, = receiver.feed(wave[8000:], connected=True)
    assert rx.header == header
    return rx


@pytest.mark.parametrize('limit,snr,rec', [(1, -8, 9), (2, -5, 10), (0, -8, 30)])
def test_bulk_wish_and_reply(limit, snr, rec):
    a,b,_ = pair(limit)
    send(a,b)
    send(b,a)
    a.level = snr
    a._recommend(snr)
    b.write(bytes(1500), b.last_tx)
    request = send(a,b)
    ctl, _ = read_control(receive(request.render()), KEY, 0)
    assert (ctl.wanted, ctl.size) == (rec, 3)
    assert (14 in ctl.ext) == (limit > 0)
    start = b.due
    reply, = b.tick(start)
    assert reply.mode.rec == rec
    assert len(reply.blocks) == (11 if limit else 8)
    assert start+1 < a.due < b.last_tx
    wave = channel(reply.render(), 24, int(b.last_tx*100), hz=-103)
    rx = arriving_reply(a, start, wave, reply.header)
    assert b.last_tx < a.due
    assert a.hear(rx, b.last_tx)


def test_chat_wishes_stay_short():
    a,b,_ = pair()
    a.chat = True
    send(a,b)
    send(b,a)
    send(a,b)
    assert b.link.duration == b.link.request_size == 1
    send(b,a)
    assert a.link.duration == 1


def test_bad_control_does_not_earn_a_reply():
    a,b,_ = pair()
    send(a,b)
    send(b,a)
    a.write(b'hello', a.last_rx)
    rx = receive(a.tick(a.due)[0].render())
    rx.soft[0].fill(0)
    assert not b.hear(rx, a.last_tx)
    assert not b.tick(a.last_tx+3)


def test_mode_backs_off_and_recovers_after_clean_data():
    a,b,_ = pair()
    send(a,b)
    send(b,a)
    a.link.speed = b.link.wanted = 20
    b.level = 10
    a.write(bytes(8000), a.last_rx)
    wishes = []
    for i in range(5):
        tx, = a.tick(a.due)
        rx = receive(tx.render())
        rx.snr = 10
        if i == 0:
            rx.soft[1].fill(0)
        assert b.hear(rx, a.last_tx)
        wishes.append(b.link.wanted)
        if i < 4:
            send(b,a)
    assert wishes == [15, 15, 15, 20, 20]


@pytest.mark.parametrize('version,demand,reason,detail', [(2,0,1,17),(1,4,5,4)])
def test_refuse_unrecognised_calls(version, demand, reason, detail):
    _,b,_ = pair()
    call = Call(CALLER, PEER, 0x1234, version=version, demands=demand)
    assert b.hear(receive(call.burst(MODES[9]).render()), 2)
    nak, = b.tick(2.5)
    ctl, _ = read_control(receive(nak.render()), 0, 1)
    assert ctl.ext[10] == bytes([3, 0x12, 0x34, reason, detail])
    assert not b.link


def test_busy_station_says_so_to_a_caller_it_would_not_understand():
    a, b, _ = pair()
    send(a, b)
    call = Call('W9XYZ', PEER, 0x1234, version=2, demands=4)
    assert b.hear(receive(call.burst(MODES[9]).render()), b.last_rx)
    nak = next(tx for tx in b.tick(b.last_rx+.5) if tx.mode.frames)
    assert read_control(receive(nak.render()), 0, 1)[0].ext[10] == bytes([3, 0x12, 0x34, 3, 0])


@pytest.mark.parametrize('rec', [9, 3])
def test_call_with_abilities_and_bytes_of_a_later_release(rec):
    _, b, _ = pair()
    call = Call(CALLER, PEER, 0x1234, abilities=0xfffd)
    tx = call.burst(MODES[rec])
    block = tx.blocks[0]
    later = replace(tx, blocks=(replace(block, payload=block.payload+(b'' if rec == 3 else b'\x17\x02\x40\0')),))
    assert b.hear(receive(later.render()), 2)
    answer, = b.tick(2.5)
    value = read_control(receive(answer.render()), 0, 1)[0].ext[10]
    assert value[0] == 2 and value[5:] == bytes(3)
    assert b.link.front and b.call.abilities == 0xfffd


@pytest.mark.parametrize('reason, detail, words', [
    (1, 0x24, 'only supports Data2G versions 2 to 4'),
    (1, 0x22, 'only supports Data2G version 2'),
    (2, 0, 'heard us but is not listening for calls'),
    (3, 0, 'is in another contact'),
    (4, 0, 'refused the call'),
    (5, 1, 'cannot use tones alone for Data2G'),
    (5, 4, 'does not support Data2G demand 4'),
    (83, 0, 'refused the call (reason 83)'),
])
def test_refusal_only_answers_our_own_call(reason, detail, words):
    a, _, (events, _) = pair()
    a.tick(a.due)
    for call in (replace(a.call, nonce=a.call.nonce ^ 1), a.call):
        reply = call.answer(MODES[9], 2, reason=reason, detail=detail)
        ours = call == a.call
        assert a.hear(receive(reply.render()), a.last_tx+2) == ours
        assert a.active != ours
    warning, = [event[1] for event in events if event[0] == 'warning']
    assert isinstance(warning, CallAnswer) and warning == f'{PEER} {words}'


def test_an_answer_with_an_unknown_demand_ends_the_call_with_a_reason():
    a, _, (events, _) = pair()
    a.tick(a.due)
    answer = a.call.answer(MODES[9], 2, demands=2)
    assert a.hear(receive(answer.render()), a.last_tx+2)
    assert not a.active
    assert ('warning', f'{PEER} needs a newer Data2G') in events


def test_only_callee_can_receive_without_tones():
    a, b, _ = pair()
    b.abilities = NO_FRONT
    assert send(a, b).front and send(b, a).front
    assert not a.link.front and b.link.front
    a.disconnect(a.last_rx)
    disc, = a.tick(a.due)
    assert disc.front
    invalid = replace(disc, front=False)
    rx, = Receiver().feed(invalid.render(), connected=True)
    assert not b.hear(rx, a.last_tx)
    assert not b.pending and b.link
    assert b.hear(receive(disc.render()), a.last_tx)
    assert all(tx.front for tx in b.tick(b.due))


@pytest.mark.parametrize('limit', [0, 1, 2])
def test_connected_search_after_losses(limit):
    logs = [[], []]
    air = SimpleNamespace(longest=30, contact=SimpleNamespace(receive_boundary=(0, 0)))
    a, b = [StationModem(air).session for _ in logs]
    for station, log in zip((a, b), logs):
        station.notify = lambda *event, log=log: log.append(event)
        station.admit = lambda: True
        station.limit = limit
        station.random = Random(17)
    b.calls, b.listen = [PEER], True
    a.connect(CALLER, PEER, 0., INVITE.nonce)

    def turn(sender, drop=False, keep_front=False):
        peer = b if sender is a else a
        now = sender.due
        bursts = sender.tick(now)
        assert bursts
        receiver = Receiver()
        for tx in bursts:
            now += tx.samples/8000
            if drop:
                continue
            if keep_front:
                tx = replace(tx, front=True)
            samples = channel(modulate(tx), 26, int(now*100), hz=100 if sender is a else -100)
            rx, = [r for i in range(0, len(samples), 160)
                   for r in receiver.feed(samples[i:i+160], connected=peer.link is not None)]
            assert rx.header == tx.header
            assert peer.hear(rx, now)
        return bursts[-1]

    assert turn(a).front and b.call.abilities == NO_FRONT
    assert turn(b, drop=True).front
    assert turn(a).front and turn(b).front
    assert not a.link.front and not b.link.front
    data = [bytes(range(256))*5, bytes(range(251))*4]
    for station, text in zip((a, b), data):
        station.write(text, a.due)
    a.link.speed = (31, 9, 11)[limit]
    a.link.double = True
    first = turn(a, drop=True)
    assert not first.front and first.blocks[0].payload[0] >> 6 == 3
    for _ in range(5):
        retry = turn(a, drop=True)
        assert retry.front == (not retry.mode.frames)
        if retry.front:
            break
    assert retry.front and retry.blocks[0].payload[0] >> 6 == 2
    assert turn(a).front
    turn(b, drop=True)
    ignored = False
    for _ in range(60):
        sender = min((a, b), key=lambda s: s.due)
        tx = turn(sender, keep_front=not ignored)
        ignored |= not tx.front
        if not a.waiting and not b.waiting:
            break
    assert ignored and not a.waiting and not b.waiting
    assert list(map(texts, logs)) == data[::-1]
    a.disconnect(a.last_rx)
    assert turn(a).front and turn(b).front
    assert all(('over', True, 0) in log for log in logs)


@pytest.mark.parametrize('limit', [0, 2])
def test_opening_tones_are_left_out_for_a_peer_that_does_without(limit, monkeypatch):
    a, b, events = pair(limit)
    offer = Call.burst
    monkeypatch.setattr(Call, 'burst', lambda call, mode: offer(replace(call, abilities=3), mode))
    assert send(a, b).front
    assert send(b, a).front
    text = bytes(range(256))*6
    b.write(text, a.due)

    def keyed(tx):
        whole = replace(tx, front=True)
        wave = modulate(tx)
        assert len(wave) == tx.samples == whole.samples-(0 if tx.front else 2560)
        np.testing.assert_allclose(np.pad(wave, (whole.samples-tx.samples, 0))[4000:], modulate(whole)[4000:],
                                   atol=.02*abs(wave).max())
        return whole

    for i in range(24):
        sender, peer = (b, a) if i % 2 else (a, b)
        now = sender.due
        bursts = sender.tick(now)
        for tx in bursts:
            assert tx.front == (sender is a or not tx.mode.frames or tx is not bursts[-1])
            now += tx.samples/8000
            peer.hear(receive(channel(keyed(tx).render(), 24, i, hz=60)), now)
        assert sender.last_tx == pytest.approx(now)
        if not b.waiting:
            break
    assert texts(events[0]) == text
    b.disconnect(b.last_rx)
    assert b.tick(b.due)[-1].front


def test_key_budget_and_gap_reset():
    a,b,_ = pair(0)
    a.longest = b.longest = 6
    tx = send(a,b)
    send(b,a)
    a.write(bytes(800), a.last_rx)
    a.link.duration = 3
    assert send(a,b).header.samples <= 6*8000
    receiver = Receiver()
    wave = modulate(tx)
    assert not list(receiver.feed(wave[:6000]))
    assert receiver.start is not None
    assert not list(Receiver().feed(wave[6000:]))


@pytest.mark.parametrize('limit, expected', [(2, [48, 50, 3]), (0, [50, 51, 3])])
def test_silent_poll_deadlines_and_margin(limit, expected):
    a, b, _ = pair(limit)
    send(a, b)
    send(b, a)
    a.level = -12
    a._recommend(a.level)
    a.write(bytes(900), a.last_rx)
    send(a, b, drop=True)
    assert a.link.wanted == 2
    modes = []
    for _ in range(3):
        modes.append(send(a, b, drop=True).mode.rec)
        assert a.due-a.last_tx == pytest.approx(a.peer_turn+2.5)
    assert modes == expected
    assert a.due-a.last_rx < 60
    assert a.margin == 0 and a.link.wanted == 2


def test_resume_at_answered_poll():
    a, b, _ = pair()
    send(a, b)
    send(b, a)
    a.write(bytes(900), a.last_rx)
    send(a, b, drop=True)
    send(a, b, drop=True)
    assert send(a, b).mode.rec == 50
    send(b, a)
    send(a, b, drop=True)
    assert send(a, b, drop=True).mode.rec == 50
    assert send(a, b, drop=True).mode.rec == 3


def test_an_unanswered_burst_is_not_followed_by_a_faster_one():
    a, b, _ = pair()
    send(a, b)
    send(b, a)
    data = bytes(range(256))*120
    a.write(data, a.last_rx)
    a.link.speed = 23
    assert send(a, b, drop=True).mode.rec == 23

    def polled(wanted):
        assert send(a, b).blocks[0].payload[0] >> 6 == 2
        b.link.wanted = wanted
        send(b, a)

    polled(25)
    assert send(a, b, drop=True).mode.rec == 22
    polled(27)
    assert send(a, b).mode.rec == 21
    assert b.link.expect
    b.link.wanted = 23
    send(b, a)
    assert send(a, b).mode.rec == 23


def test_a_poll_for_our_unanswered_data_slows_the_answering_station():
    a, b, _ = pair()
    send(a, b)
    b.write(bytes(8000), b.last_tx)
    send(b, a)
    a.link.wanted = 22
    send(a, b)
    assert send(b, a, drop=True).mode.rec == 22
    a.link.wanted = 25
    for _ in range(2):
        poll = send(a, b)
        if poll.blocks[0].payload[0] >> 6 == 2:
            break
        send(b, a, drop=True)
    # The poll may have crossed the unanswered data, so the new cut waits for an answer to this.
    ctl, first = read_control(receive(send(b, a).render()), KEY, 1)
    assert ctl.lost and not ctl.resends and 2 not in ctl.ext
    send(a, b)
    slower = send(b, a)
    assert slower.mode.rec == 21
    assert 2 in read_control(receive(slower.render()), KEY, 1)[0].ext


@pytest.mark.parametrize('turn', [0, 10, 63])
def test_unread_answer_after_data(turn):
    a, b, _ = pair()
    b.turn = turn
    send(a, b)
    send(b, a)
    a.link.answer = 9
    a.write(b'hello', a.due)
    send(a, b)
    start = b.due
    reply, = b.tick(start)
    wave = modulate(reply)
    assert len(wave) == 15744
    wave[-10320:] = 0
    rx = arriving_reply(a, start, wave, reply.header)
    assert a.due > b.last_tx+10
    assert not a.hear(rx, b.last_tx)
    assert a.garbled and a.action == 'timeout'
    assert a.due == pytest.approx(max(b.last_tx, a.last_tx+turn/10)+1.)
    assert not a.tick(a.due-.01)
    assert a.tick(a.due) and a.silence == 1


@pytest.mark.parametrize('limit', [0, 1, 2])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('turn', [0, 5, 10, 63])
def test_silent_reply_wait(limit, reverse, turn):
    a, b, _ = pair(limit, reverse=reverse)
    b.turn = turn
    send(a, b)
    send(b, a)
    a.write(b'hello', a.due)
    send(a, b, drop=True)
    assert a.due-a.last_tx == pytest.approx(turn/10+2.5)
    assert not a.tick(a.due-.01)
    send(a, b)
    send(b, a)
    if a.waiting:
        send(a, b)
        send(b, a)
    assert not a.waiting and not a.silence
    assert not b.action


@pytest.mark.parametrize('limit', [0, 1, 2])
@pytest.mark.parametrize('front', [False, True])
def test_unread_id_before_data(limit, front):
    a, b, events = pair(limit)
    send(a, b)
    send(b, a)
    send(a, b)
    b.link.front = front
    b.write(b'hello', b.due)
    b.next_id = start = b.due
    identification, data = b.tick(start)
    first = modulate(identification)
    first[6400 if limit == 0 else 5424:] = 0
    wave = np.concatenate([first, modulate(data), np.zeros(800)])
    receiver = Receiver()
    heard = []
    for pos in range(0, len(wave), 800):
        block = wave[pos:pos+800]
        now = start+(pos+len(block))/8000
        for rx in receiver.feed(block, connected=True):
            heard.append(a.hear(rx, now))
            if len(heard) == 1:
                assert a.due-now == pytest.approx(1.)
        assert not a.tick(now, arriving=receiver.start is not None)
    assert heard == [False, True]
    assert texts(events[0]) == b'hello'


def test_false_start_keeps_the_long_wait():
    a, b, _ = pair(0)
    send(a, b)
    send(b, a)
    send(a, b)
    early = a.due
    receiver = Receiver()
    noise = np.zeros(8000)
    noise[:2560] = b._id().render()[:2560]
    assert not list(receiver.feed(noise[:6000], connected=True))
    assert receiver.start and not receiver.start.header
    assert not a.tick(early, arriving=True)
    assert not list(receiver.feed(noise[6000:], connected=True))
    assert not receiver.start
    assert not a.tick(early+2)
    assert a.due > early+8 and not a.garbled


def test_long_data_starts_late():
    a, b, events = pair()
    send(a, b)
    send(b, a)
    a.link.wanted = 2
    send(a, b)
    b.write(bytes(75), b.due)
    start = a.due-1
    reply, = b.tick(start)
    assert b.last_tx > a.due+20
    receiver = Receiver()
    wave = np.pad(modulate(reply), (0, 800))
    for pos in range(0, len(wave), 800):
        block = wave[pos:pos+800]
        now = start+(pos+len(block))/8000
        for rx in receiver.feed(block, connected=True):
            assert a.hear(rx, now)
        assert not a.tick(now, arriving=receiver.start is not None)
    assert texts(events[0]) == bytes(75) and not a.silence


def test_slow_answer_after_poll():
    a, b, _ = pair()
    send(a, b)
    send(b, a)
    a.link.wanted = 2
    a.write(bytes(900), a.last_rx)
    send(a, b, drop=True)
    b.write(bytes(100), a.last_tx)
    send(a, b)
    early = a.due
    reply, = b.tick(b.due)
    assert reply.mode.rec == 2 and b.last_tx > early
    receiver = Receiver()
    wave = modulate(reply)
    assert not list(receiver.feed(wave[:16000]))
    assert receiver.start.header == reply.header
    assert not a.tick(early, arriving=True)
    assert a.due > b.last_tx
    assert not a.tick(early+.1)
    rx, = receiver.feed(np.pad(wave[16000:], (0, 800)))
    assert a.hear(rx, b.last_tx)
    assert a.silence == 0 and a.action == 'send'


def test_caller_backs_off_for_damaged_answer_only():
    a, b, _ = pair()
    send(a, b)
    send(b, a)
    a.link.wanted = 9
    b.write(bytes(200), b.last_tx)
    send(a, b)
    reply, = b.tick(b.due)
    rx = receive(reply.render())
    assert rx.header.mode.rec == 9
    rx.soft[0].fill(0)
    assert not a.hear(rx, b.last_tx)
    assert a.margin == 4
    assert a.action == 'timeout'
    send(a, b, drop=True)
    assert a.margin == 4


@pytest.mark.parametrize('reason', ['lost', 'restart', 'wake'])
def test_caller_answers_control_without_idling(reason):
    a, b, events = pair()
    send(a, b)
    send(b, a)
    send(a, b)
    if reason == 'wake':
        send(b, a)
        assert a.action == 'idle'
        b._schedule('wake', b.last_tx+5)
    elif reason == 'lost':
        b.link.repeat = True
    else:
        b.link.restart = (0, bytes([0, 1]))
    events[0].clear()
    send(b, a)
    assert ('peer_idle',) not in events[0]
    assert a.action == 'send' and a.due-a.last_rx == pytest.approx(.12)
    send(a, b)
    send(b, a)
    assert a.action == 'idle'


def test_out_of_order_data_restarts_idle_clock():
    a, b, events = pair()
    send(a, b)
    send(b, a)
    a.write(bytes(600), a.due)
    tx, = a.tick(a.due)
    rx = receive(tx.render())
    _, first = read_control(rx, KEY, 0)
    rx.soft[first].fill(0)
    now = b.activity+299
    assert b.hear(rx, now)
    assert b.link.held and b.link.expect == 0
    assert not any(e[0] == 'data_received' for e in events[1])
    assert b.activity == now
    b.tick(now+2)
    assert not b.closing
    # A selective acknowledgement confirms progress without freeing bytes.
    assert a.hear(receive(b.link.last.render()), now+5)
    assert a.waiting == 600 and a.activity == now+5
    assert b.hear(rx, now+10)
    assert b.activity == now


def test_waiting_data_prevents_idle_close():
    a, b, _ = pair()
    send(a, b)
    send(b, a)
    a.write(b'pending', a.due)
    now = a.activity+301
    a.last_rx = now-1
    a.tick(now)
    assert a.waiting and not a.closing


def test_control_only_does_not_extend_idle_limit():
    a, b, _ = pair()
    send(a, b)
    send(b, a)
    send(a, b)
    now = a.activity+300
    reply, = b.tick(b.due)
    assert a.hear(receive(reply.render()), now)
    assert a.tick(now)
    assert a.closing and a.discs == 1


@pytest.mark.parametrize('hz', [0, 3, -6])
@pytest.mark.parametrize('db', [20, -8])
@pytest.mark.parametrize('caller', [0, 1])
def test_offset_contact(hz, db, caller):
    rng = np.random.default_rng(2026)
    data = [rng.bytes(n) for n in (1500, 2500)]
    a, b, events = pair(reverse=caller)
    stations = (b, a) if caller else (a, b)
    if caller:
        events.reverse()
    for i, station in enumerate(stations):
        station.random = Random(100+i)
    queued = False
    now = 0.
    for _ in range(200):
        i = min(range(2), key=lambda j: stations[j].due)
        sender, peer = stations[i], stations[1-i]
        assert np.isfinite(sender.due)
        now = max(now, sender.due)
        bursts = sender.tick(now)
        assert bursts
        receiver = Receiver()
        for tx in bursts:
            wave = modulate(tx)
            samples = channel(wave, db, rng.integers(2**32), hz=hz if i == 0 else -hz, ppm=0, fade=False)
            now += len(wave)/8000
            for pos in range(0, len(samples), 800):
                for rx in receiver.feed(samples[pos:pos+800]):
                    peer.hear(rx, now)
        if not queued and a.link and b.link:
            for station, message in zip(stations, data):
                station.write(message, now)
            queued = True
        if queued and not a.waiting and not b.waiting and a.link and b.link and not a.closing:
            a.disconnect(now)
        if not a.active and not b.active:
            break
    assert queued and not a.active and not b.active
    for log, message in zip(events, reversed(data)):
        assert b''.join(e[1] for e in log if e[0] == 'data_received') == message
        assert ('over', True, 0) in log


@pytest.mark.parametrize('limit,longest,modes', [
    (0, 30, [31, 3, 3, 1]), (2, 6, [9, 3, 3]), (1, 2, [9]),
])
def test_call_spans_two_scan_rounds_with_the_available_modes(limit, longest, modes):
    from hfmodem.station.listener_chat import Bridge

    caller = Session(longest)
    caller.limit = limit
    caller.random = Random(2026)
    caller.connect(CALLER, PEER, 0)
    starts = []
    for i in range(12):
        starts.append(caller.due)
        tx, = caller.tick(caller.due)
        assert tx.mode.rec == modes[i % len(modes)]
        assert tx.header.samples <= longest*8000
        assert caller.due >= caller.last_tx + tx.header.samples/8000
    assert starts[-1] >= 2*54
    assert all(11 <= gap <= 14 for gap in np.diff(starts))
    assert 132 <= caller.due <= 168
    assert Bridge('data2g', CALLER).factory().connect_timeout_s > caller.due
    assert not caller.tick(caller.due) and not caller.active


@pytest.mark.parametrize('stop', ['abort', 'disconnect', 'answer'])
def test_no_more_calls_after_stop_or_late_answer(stop):
    a, b, _ = pair()
    for _ in range(10):
        a.tick(a.due)
    if stop == 'answer':
        send(a, b)
        send(b, a)
        assert a.link and a.action == 'send'
    else:
        due = a.due
        if stop == 'abort':
            a.abort()
        else:
            a.disconnect(a.last_tx)
        assert not a.tick(due) and not a.active
