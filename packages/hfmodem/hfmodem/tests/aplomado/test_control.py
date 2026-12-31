# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import random
import zlib

import pytest

from hfmodem.aplomado import frames as f
from hfmodem.aplomado.channel import Channel as Access
from hfmodem.aplomado.messages import datagram, message
from hfmodem.aplomado.session import Burst, Session

from .channel import Channel, Wave, received, reception


def test_short_ack_hysteresis_and_fallback():
    c = Channel(narrow=True, hz=600.)
    c.connect()
    for snr in (7., 6., 8., 9.):
        c.snr = snr
        c.a.write(b'hello')
        c.run(lambda: not c.a.queued)
    assert [b.gear for b in c.sent(f.ACK)] == ['fast', 'robust', 'robust', 'fast']
    dropped = iter(['lost', 'lost'])
    c.impair = lambda i, tx: next(dropped, None) if i else None
    c.a.write(b'world')
    c.run(lambda: not c.a.queued)
    assert [b.gear for b in c.sent(f.ACK)[-3:]] == ['fast', 'robust', 'G0']
    assert received(c.b) == b'hello' * 4 + b'world'


def test_without_extensions():
    c = Channel(narrow=True, snr=25)
    c.b.features = f.IDENT
    c.connect()
    c.a.write(b'mail')
    c.run(lambda: not c.a.queued)
    assert c.sent(f.DATA)[0].gear == 'N3'
    assert c.sent(f.ACK)[0].gear == 'N1'
    with pytest.raises(ValueError):
        c.a.abort_transfer(2)


def test_lost_reply_and_narrow_mode_correction():
    c = Channel()
    c.a.call('A1AA', 'B2BB')
    c.run(lambda: c.b.connected)
    c.b._mode(True)
    c.b.write(random.Random(2).randbytes(700))
    c.impair = lambda i, tx: 'lost' if tx.frame.kind == f.REPLY else None
    c.run(lambda: c.a.connected)
    assert c.a.narrow and not c.a.link.features
    c.run(lambda: not c.b.queued)
    assert received(c.a) == random.Random(2).randbytes(700)


def test_file_resumes_on_reconnect():
    c = Channel(snr=11)
    c.connect()
    blob = random.Random(12).randbytes(8000)
    c.a.file('report', blob)
    c.run(lambda: c.a.progress(2)[0] > 0)
    offset = c.a.progress(2)[0]
    for s in c.ends:
        s.abort()
    c.connect()
    c.run(lambda: any(e[0] == 'file' for e in c.b.events))
    assert c.sent(f.RESUME)[0].frame.body == dict(rx_offset=offset)
    assert [e for e in c.b.events if e[0] == 'file'] == [('file', 'report', blob)]


@pytest.mark.parametrize('side', ['tx', 'rx'])
def test_abort_and_start_again(side):
    c = Channel(snr=11)
    c.connect()
    c.a.file('old', bytes(8000))
    c.run(lambda: c.a.progress(2)[0] > 0)
    (c.a if side == 'tx' else c.b).abort_transfer(2, side)
    c.run(lambda: any(e[0] == 'abort' for s in c.ends for e in s.events))
    c.a.file('new', b'replacement')
    c.run(lambda: any(e[0] == 'file' for e in c.b.events))
    assert [e for e in c.b.events if e[0] == 'file'] == [('file', 'new', b'replacement')]


def test_abort_timeout():
    c = Channel()
    c.connect()
    c.a.abort_transfer(2)
    c.impair = lambda i, tx: 'absent' if i else None
    c.run(lambda: any(e[0] == 'warning' for e in c.a.events))
    aborts = [(t, b, h) for t, _, b, h in c.log if b.frame.kind == f.RESUME]
    assert len(aborts) == 3 and len({b.frame.sequence for _, b, _ in aborts}) == 1
    for (_, _, h), (start, _, _) in zip(aborts, aborts[1:]):
        assert start - (h.end / 48000 - c.delay) == pytest.approx(8, abs=.05)


def test_change_and_lost_commit():
    c = Channel(dial=14145000, approve=lambda *_: None)
    c.connect()
    c.a.change(14147000, narrow=True)
    once = iter(['lost'])
    c.impair = lambda i, tx: next(once, None) if tx.frame.kind == f.ANSWER and tx.frame.body['stage'] == 'commit' else None
    c.run(lambda: all(s._moved for s in c.ends))
    assert [b.frame.body['stage'] for b in c.sent(f.ANSWER)] == [
        'accept', 'confirm', 'confirm', 'commit', 'confirm', 'commit']
    assert all(s.dial == 14147000 and s.narrow for s in c.ends)
    c.b.write(b'after')
    c.run(lambda: not c.b.queued)
    assert received(c.a) == b'after'


def test_change_rollback_and_reject():
    c = Channel(dial=14145000)
    c.connect()
    with pytest.raises(ValueError):
        c.a.change(1)
    c.a.change(14147000)
    c.run(lambda: not c.a._change)
    assert ('rejected', 'no_cat') in c.a.events
    c.b.approve = lambda *_: None
    c.impair = lambda i, tx: 'lost' if tx.frame.kind == f.ANSWER and tx.frame.body['stage'] == 'confirm' else None
    c.a.change(14147000, narrow=True)
    c.run(lambda: not c.a._change and not c.b._change)
    for s in c.ends:
        assert s.dial == 14145000 and not s.narrow
        assert ('cancelled', 2) in s.events


def test_channel_waits_and_carrier():
    access = Access(random.Random(4))
    frame = f.Frame(f.CONNECT, 'X', 'Y', 1, 1, 8, 0, {})
    access.reserve(1, True, frame)
    assert not access.ready(4.99) and not access.ready(5)
    assert 5.25 <= access.clear <= 6.
    access.busy(5.1)
    assert access.window == 8
    assert not access.ready(5.2) and access.ready(7.2)
    c = Channel()
    c.connect()
    c.a.write(b'mail')
    assert c.a.due(c.now, receiving=True) is None
    assert c.a.due(c.now + 24, receiving=True) is None
    assert not c.a.active and c.a.lost == 4


def test_busy_probe_and_closed_session():
    c = Channel()
    c.connect()
    third = c.sent(f.CONNECT)[0].frame._replace(src='C3CC', session=7)
    call = Burst(third, 'G1', 1500)
    c.b.heard(reception(call, c.now))
    c.b.heard(reception(call, c.now + .1))
    c.run(lambda: c.sent(f.BUSY))
    busy, = c.sent(f.BUSY)
    assert busy.frame.session == 7 and busy.frame.body['peer'] == 'A1AA'
    c.now += 35
    c.b.heard(reception(call, c.now))
    c.run(lambda: c.sent(f.DATA))
    assert c.sent(f.DATA)[0].frame.stream == 0
    c.run(lambda: not c.b._probe)
    c.a.disconnect()
    c.run(lambda: not c.b.active and c.sent(f.ID))
    old = reception(c.sent(f.DATA)[0], c.now + 5)
    c.a.heard(old)
    c.a.heard(old)
    c.run(lambda: len(c.sent(f.DISC)) == 2)
    assert not c.a.active


def test_beacon_period_and_control_frames():
    c = Channel()
    c.connect()
    c.now += 540
    assert c.a.due(c.now).burst.frame.kind == f.ID
    for kind, body in [(f.RESUME, dict(rx_offset=0, side='rx', abort=True, epoch=1)),
                       (f.ID, dict(id='DE A1AA')), (f.BUSY, dict(reason='busy', peer='B2BB', ack_seq=1))]:
        frame = f.Frame(kind, 'A1AA', 'B2BB', 7, 2, 8, 2, body)
        assert f.decode(frame.encode()) == frame
    raw = f.ordered(dict(v=1, orig='A1AA', seq=1, hop=1, sid=1, data=b'hello'), 'v orig seq hop sid data')
    relay = f.Frame(f.DATAGRAM, 'A1AA', 'CQ', 1, 0, 10, 14, zlib.compress(raw))
    assert message(relay)['data'] == b'hello'
    with pytest.raises(ValueError):
        datagram(14, raw)
    s = Session(wave=Wave)
    with pytest.raises(ValueError):
        s.datagram('A', 'B', 11, bytes(1500), gear='G0')


def test_no_file_replay_without_resume():
    c = Channel()
    c.connect()
    c.a.file('done', b'complete')
    c.run(lambda: any(e[0] == 'file' for e in c.b.events))
    for s in c.ends:
        s.abort()
    c.connect()
    c.a.write(b'reconnected')
    c.run(lambda: not c.a.queued)
    assert [e for e in c.b.events if e[0] == 'file'] == [('file', 'done', b'complete')]
    assert not c.sent(f.RESUME)
    assert not c.sent(f.PARTS)


def test_short_ack_is_bound_to_session_and_carrier():
    c = Channel(narrow=True)
    c.connect()
    c.a.write(b'hello')
    c.run(lambda: c.sent(f.ACK))
    ack, = c.sent(f.ACK)
    c.a.heard(reception(ack._replace(hz=1651), c.now))
    c.a.heard(reception(ack._replace(frame=ack.frame._replace(session=55)), c.now))
    assert c.a.queued == 5
    c.run(lambda: c.a.confirmed == 5)


def test_disconnect_drains_small_writes_only():
    for size in (2048, 2049):
        c = Channel()
        c.connect()
        c.a.write(bytes(size))
        c.a.disconnect()
        c.run(lambda: not c.b.active)
        assert received(c.b) == (bytes(size) if size == 2048 else b'')
        assert c.a.lost == (0 if size == 2048 else size)


def test_epoch_reuse_and_wrapped_sequences():
    from hfmodem.aplomado.streams import Incoming

    rx, events = Incoming(), []

    def take(seq, epoch, data, last):
        part = f.Part(128, epoch << 7 | (4 if last else 0), 0, data)
        assert rx.take(seq, part, lambda *args: events.append(args))

    take(65534, 0, b'old', True)
    take(65535, 1, b'next', True)
    take(1, 0, b'new', False)
    take(65533, 0, b'older and longer', True)
    assert events == [(128, b'old', True), (128, b'next', True), (128, b'new', False)]


def test_restore_or_replace_file():
    from hfmodem.aplomado.streams import Incoming

    rx = Incoming(resuming=True, offset=4, file=bytearray(b'past'))
    assert rx.take(5, f.Part(2, f.LAST, 0, b'new'), lambda *_: None)
    assert rx.complete and rx.file == b'new'


def test_narrow_correction_replies_and_reframes():
    c = Channel()
    c.connect()
    c.b._mode(True)
    c.now += 11
    data = random.Random(22).randbytes(900)
    c.a.write(data)
    c.run(lambda: not c.a.queued)
    assert c.a.narrow and c.b.narrow
    assert len(c.sent(f.REPLY)) == 2
    assert received(c.b) == data


def test_change_confirm_delay_and_cancellation():
    c = Channel(dial=14145000, approve=lambda *_: None)
    c.connect()
    c.a.change(14147000)
    c.run(lambda: len(c.sent(f.ANSWER)) == 2)
    accept, confirm = c.log[-2:]
    assert confirm[0] - accept[3].end / 48000 == pytest.approx(.4, abs=.05)
    c.run(lambda: all(s._moved for s in c.ends))
    c.a.change(14144000)
    c.run(lambda: c.a.dial == 14144000)
    c.a.cancel_change()
    c.run(lambda: all(not s._change for s in c.ends))
    assert c.a.dial == c.b.dial == 14147000


def test_known_rv_request_is_answered_promptly():
    c = Channel(narrow=True)
    c.connect()
    c.a.write(b'next')
    faults = iter(['all'])
    c.impair = lambda i, tx: next(faults, None) if not i else None
    c.run(lambda: not c.a.queued)
    nack, repeat = c.log[-3:-1]
    assert nack[2].gear == 'robust' and repeat[2].rv == 1
    assert .68 <= repeat[0] - nack[3].end / 48000 + 1e-6 < 1
    assert received(c.b) == b'next'


def test_new_call_replaces_silent_session_and_resumes_file():
    c = Channel(snr=11)
    c.connect()
    blob = random.Random(13).randbytes(7000)
    c.a.file('notes', blob)
    c.run(lambda: c.a.progress(2)[0])
    offset = c.a.progress(2)[0]
    old = c.b.peer
    c.a.abort()
    c.connect()
    assert c.b.peer.session == c.a.peer.session != old.session
    assert [e[0] for e in c.b.events if e[0] in ('connected', 'disconnected')] == [
        'connected', 'disconnected', 'connected']
    c.run(lambda: not c.a.link.saved_files and not c.a.link.outbox.ready())
    assert c.sent(f.RESUME)[0].frame.body == dict(rx_offset=offset)
    assert [e for e in c.b.events if e[0] == 'file'] == [('file', 'notes', blob)]


@pytest.mark.parametrize('gone', [0, 1])
def test_idle_link_checks_for_a_peer_before_giving_up(gone):
    c = Channel()
    c.connect()
    c.run(lambda: c.now >= 180)
    assert all(s.connected for s in c.ends)
    c.ends[gone].abort()
    c.impair = lambda i, tx: 'absent'
    other = c.ends[1-gone]
    c.run(lambda: not other.active, 180)
    assert ('disconnected', 'peer silent') in other.events


def test_short_ack_after_data_establishes_narrow_call():
    c = Channel(narrow=True, snr=14)
    c.impair = lambda i, tx: 'lost' if tx.frame.kind == f.REPLY else None
    c.a.call('A1AA', 'B2BB')
    c.run(lambda: c.b.connected)
    c.b.write(b'welcome')
    c.run(lambda: c.a.connected and not c.b.queued)
    assert not c.a.link.features
    c.a.write(b'hello')
    c.run(lambda: not c.a.queued)
    assert [tx.gear for tx in c.sent(f.ACK)] == ['N1', 'fast']
    assert received(c.b) == b'hello'


@pytest.mark.parametrize('narrow', [False, True])
def test_requests_for_more_redundancy_are_not_repeated_receipts(narrow):
    c = Channel(narrow=narrow, snr=18)
    c.connect()
    c.a.write(b'hello')
    faults = iter(['all', 'all'])
    c.impair = lambda i, tx: next(faults, None) if tx.frame.kind == f.DATA else None
    c.run(lambda: not c.a.queued)
    acks = c.sent(f.ACK)
    assert [tx.frame.body.rv for tx in acks] == [1, 2, 0]
    assert [tx.gear for tx in acks] == (['robust', 'robust', 'fast'] if narrow else ['G1'] * 3)
    assert received(c.b) == b'hello'


@pytest.mark.parametrize('narrow,snr,expected', [(False, 0, 'G1'), (True, 3, 'N0'), (True, 18, 'N4')])
def test_answerer_uses_the_signal_of_the_call(narrow, snr, expected):
    c = Channel(narrow=narrow, snr=snr)
    c.connect()
    c.b.write(b'hello')
    c.run(lambda: not c.b.queued)
    assert c.sent(f.DATA)[0].gear == c.sent(f.REPLY)[0].frame.body['rec_gear'] == expected


def test_bad_file_check_never_earns_credit_on_repeat():
    from hfmodem.aplomado import messages

    c = Channel()
    c.connect()
    raw = messages.file_transfer('broken', b'abc')
    c.a.write(raw[:-1] + b'!', messages.FILE, last=True)
    c.run(lambda: len(c.sent(f.ACK)) >= 2 or not c.a.link.outbox.ready())
    assert all(not b.frame.body.ok and not b.frame.body.mask for b in c.sent(f.ACK))
    assert not any(e[0] == 'file' for e in c.b.events)


def test_short_ack_can_reveal_narrow_mode_after_a_lost_reply():
    c = Channel()
    c.a.call('A1AA', 'B2BB')
    c.run(lambda: c.b.connected)
    c.b._mode(True)
    c.impair = lambda i, tx: 'lost' if tx.frame.kind == f.REPLY else None
    c.b.write(b'hello')
    c.run(lambda: c.a.connected and not c.b.queued)
    assert not c.a.narrow and not c.a.link.features
    c.a.write(b'next')
    c.run(lambda: c.sent(f.ACK)[-1].gear == 'fast')
    c.run(lambda: c.a.confirmed == 4)
    assert c.a.narrow
    assert [b.gear for b in c.sent(f.ACK)] == ['G1', 'fast']
