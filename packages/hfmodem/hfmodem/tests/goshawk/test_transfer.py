# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import zlib

import numpy as np
import pytest

from hfmodem.goshawk.messages import (Call, Control, announcement, bitmap, control_mask, inline_check, mask,
                                    message, pack, read_control, short_answers, versions)
from hfmodem.goshawk.modes import MODES
from hfmodem.goshawk.receive import receive
from hfmodem.goshawk.stream import Reader
from hfmodem.goshawk.transfer import Transfer
from hfmodem.goshawk.wave import Burst
from .test_codes import numbers
from .test_wave import CALL

CALLER = 'W1AW'
PEER = 'N0CALL-1'
KEY = 0xd561
INVITE = Call(CALLER, PEER, 0x1234)


def test_messages():
    assert pack(CALLER) == 6213070848000000 and pack(PEER) == 3847460077996800
    assert INVITE.key == KEY
    m = MODES[9]
    assert Call.parse(CALL) == INVITE
    assert INVITE.burst(m).blocks[0].payload == CALL
    assert INVITE.answer(m, 2, 12).blocks[0].payload.hex() == '400000010a08021234020c000000'
    assert INVITE.answer(m, 2, reason=3).blocks[0].payload.hex() == '400000010a050312340300'
    assert message(m, 10, b'\4').blocks[0].payload.hex() == '400000010a0104'
    assert message(m, 10, b'\5').blocks[0].payload.hex() == '400000010a0105'
    assert [b.payload.hex() for b in message(MODES[48],10,b'\5').blocks] == ['50000001','0a0105']
    assert control_mask(KEY, 0, 0) == 0x9463b480 and control_mask(KEY, 1, 1) == 0xfa7fb557
    assert mask(KEY, 0, 5) == 0x09b1c32f and mask(KEY, 1, 2, 3, True) == 0x104d4a43
    assert announcement(m, CALLER, KEY).blocks[0].payload.hex() == '40000001100a05dc057000000000d561'
    assert announcement(m, CALLER, limit=1).blocks[0].payload.hex() == '400000010d0905dc05700000000001'
    assert Control(5, 3, 77, True, 9, 18, 2).payload(2).hex() == '1ae6c94a'
    assert inline_check(KEY, 0, 5, 0, False, b'\x05hello'+bytes(40)).hex() == '6428'
    assert bitmap([1,2,9]).hex() == '6040'
    assert versions([1,0,3,2,1]).hex() == '4e40'
    assert bitmap([0,8]).hex() == '8080'
    assert numbers(short_answers(KEY, 1, 3, 5)) == '4fa33af6b84577de'


def transfer(sender, peer, expected, loss=None):
    tx = sender.burst()
    assert tx.blocks[0].payload == bytes.fromhex(expected)
    rx = receive(tx.render())
    ctl, first = read_control(rx, KEY, sender.direction)
    if loss is not None:
        rx.soft[first+loss] *= 0
    return peer.receive(rx, ctl, first)


def test_loss_and_idle():
    a,b = [Transfer(KEY,d,2) for d in (0,1)]
    a.size = b.size = 1
    data = bytes((37*i*i+11*i+91*(i//8)) % 256 for i in range(220))
    a.write(data)
    out = transfer(a,b,'01c0002d 010100 0b011f',1)
    assert a.last.blocks[1].payload.hex().startswith('dc0030aa6e7cd476')
    assert len(a.last.blocks) == 5
    transfer(b,a,'0000802d 0401c0 0b011f')
    out += transfer(a,b,'0200012d 010104 030140 1100')
    assert a.last.blocks[1].version == 1
    transfer(b,a,'0242802d')
    assert not a.waiting and out == data
    transfer(a,b,'0440002d')
    transfer(b,a,'0482802d')


@pytest.mark.parametrize('limit, fast, robust', [(0, 37, 50), (1, 18, 48), (2, 24, 49)])
def test_short_tail_and_retry_keep_the_requested_speed(limit, fast, robust):
    a, b = [Transfer(KEY, d, limit) for d in (0, 1)]
    b.wanted = fast

    def answer():
        rx = receive(b.burst().render())
        a.receive(rx, *read_control(rx, KEY, 1))

    answer()
    a.write(b'FQ\r')
    for version in (0, 1):
        tx = a.burst()
        assert tx.mode.rec == a.previous_mode == robust and a.speed == fast
        assert tx.header.samples <= MODES[fast].samples(1)
        assert tx.blocks[-1].version == version and a.epoch == 0
        rx = receive(tx.render())
        ctl, first = read_control(rx, KEY, 0)
        if not version:
            rx.soft[first].fill(0)
        assert b.receive(rx, ctl, first) == (b'FQ\r' if version else b'')
        answer()
    assert not a.waiting
    a.write(bytes(2000))
    assert a.burst().mode.rec == fast


def test_repack_only_the_unconfirmed_record_bytes():
    a, b = [Transfer(KEY, d, 0) for d in (0, 1)]
    a.speed = b.wanted = 37
    a.duration = 3
    data = bytes(MODES[37].size-1) + b'FQ\0'
    a.write(data)
    tx = a.burst()
    assert tx.mode.rec == 37
    rx = receive(tx.render())
    ctl, first = read_control(rx, KEY, 0)
    rx.soft[first+1].fill(0)
    assert b.receive(rx, ctl, first) == data[:-3]
    ack = receive(b.burst().render())
    a.receive(ack, *read_control(ack, KEY, 1))
    assert a.waiting == 3
    assert a.receipt('rx') == b.receipt('tx') == f' ack={len(data) - 3}/{MODES[37].size}'
    retry = a.burst()
    assert retry.mode.rec == 50 and retry.header.samples <= MODES[37].samples(1)
    rx = receive(retry.render())
    assert b.receive(rx, *read_control(rx, KEY, 0)) == data[-3:]
    ack = receive(b.burst().render())
    a.receive(ack, *read_control(ack, KEY, 1))
    assert not a.waiting and a.confirmed.history == b.reader.history
    assert a.receipt('rx') == b.receipt('tx') == f' ack={len(data)}/{MODES[37].size + MODES[50].size}'


def test_inline_restart_and_deflate():
    a = Transfer(KEY,0,2)
    a.size = 1
    a.speed = 48
    a.write(b'A'*100 + np.random.default_rng(0).bytes(500))
    a.burst()
    a.burst(poll=48)
    ctl = Control.parse(bytes.fromhex('0040002d 0b011f 1100 120c 00 0857656c636f6d652e c537'))
    rx = receive(message(MODES[11],10,b'\4').render())
    assert a.receive(rx, ctl, 1) == b'Welcome.'
    a.compress = True
    tx = a.burst()
    assert tx.blocks[0].payload.hex() == '0400802d010100020200010f0180'
    assert tx.blocks[1].mask == mask(KEY, 0, 0, 1, True)
    assert tx.blocks[2].mask == mask(KEY, 0, 1, 1, False)
    reader = Reader()
    assert reader.feed(tx.blocks[1].payload, True) + reader.feed(tx.blocks[2].payload)[:9] == b'A'*100


@pytest.mark.parametrize('direction', [0, 1], ids=['caller', 'called'])
def test_lost_restart_announcement(direction):
    sender = Transfer(KEY, direction, 2)
    peer = Transfer(KEY, 1-direction, 2)
    text = b'The quick brown fox jumps over the lazy dog. ' * 4
    sender.write(text)
    rx = receive(sender.burst().render())
    ctl, first = read_control(rx, KEY, direction)
    rx.soft[first+1].fill(0)
    out = peer.receive(rx, ctl, first)
    assert peer.expect == 1 and peer.soft and peer.held

    peer.wanted = 13
    reply = receive(peer.burst().render())
    sender.receive(reply, *read_control(reply, KEY, peer.direction))
    lost = sender.burst()
    assert Control.parse(lost.blocks[0].payload).ext[2] == b'\x01\x01'

    peer.wanted = 15
    poll = receive(peer.burst(poll=48).render())
    sender.receive(poll, *read_control(poll, KEY, peer.direction))
    # A peer can recut again before its first announcement is acknowledged.
    sender._recut()
    rx = receive(sender.burst().render())
    ctl, first = read_control(rx, KEY, direction)
    assert ctl.ext[2] == b'\x01\x02'
    out += peer.receive(rx, ctl, first)
    assert out == text and not peer.held and not peer.soft
    assert peer.receive(rx, ctl, first) == b''
    reply = receive(peer.burst().render())
    sender.receive(reply, *read_control(reply, KEY, peer.direction))
    assert not sender.waiting


def test_mode_change_waits_for_an_answer_to_the_last_data():
    a, b = [Transfer(KEY, d, 2) for d in (0, 1)]
    text = np.random.default_rng(5).bytes(900)
    b.write(text)
    b.size = 1

    def hear(station, tx):
        rx = receive(tx.render())
        return station.receive(rx, *read_control(rx, KEY, 1-station.direction))

    out = hear(a, b.burst())
    hear(b, a.burst())
    # The next answer and a poll cross: the poll was written before the data arrived.
    crossing = b.burst()
    a.wanted = 9
    poll = a.burst(poll=48)
    out += hear(a, crossing)
    hear(b, poll)
    held = b.burst()
    ctl = Control.parse(held.blocks[0].payload)
    assert ctl.lost and not ctl.resends and len(held.blocks) == 1 and 2 not in ctl.ext
    out += hear(a, held)
    for _ in range(12):
        hear(b, a.burst())
        if not b.waiting:
            break
        out += hear(a, b.burst())
    assert out == text


def test_cannot_accept_the_old_cut_after_a_new_start():
    a = Transfer(KEY, 0, 2)
    a.write(bytes(200))
    a.burst()
    a.burst(poll=48)
    a._recut()
    a.burst()
    rx = receive(message(MODES[11], 10, b'\4').render())
    with pytest.raises(ValueError, match='before the new start'):
        a.receive(rx, Control(number=0, acts=0, expect=1), 1)


def test_repeated_compressed_data_without_its_flag():
    a, b = [Transfer(KEY, d, 2) for d in (0, 1)]
    a.size, a.compress = 1, True
    text = b'Good morning from W1AW. ' * 3
    a.write(text)
    a.burst()
    for i in range(1, 5):
        rx = receive(a.burst().render())
        ctl, first = read_control(rx, KEY, 0)
        assert ctl.ext.pop(15)
        ctl.acts, ctl.resends = 7, 1
        if i < 4:
            rx.soft[first:] = [np.zeros_like(x) for x in rx.soft[first:]]
        out = b.receive(rx, ctl, first)
    assert out == text


def test_received_data_is_progress():
    a, b = [Transfer(KEY, d, 2) for d in (0, 1)]
    a.write(b'one')
    a.burst()
    a.stalls, a.restarts = 7, 3
    b.write(b'two')
    b.sent = -1
    rx = receive(b.burst().render())
    assert a.receive(rx, *read_control(rx, KEY, 1)) == b'two'
    assert a.stalls == a.restarts == 0


def test_longer_and_unknown_fields_of_a_later_release():
    ctl = Control.parse(bytes.fromhex('00000000 0203050607 0b020312 1a0199 2e'))
    assert ctl.ext == {2: b'\5\6\7', 11: b'\3\x12', 26: b'\x99'}


def test_restart_requires_expected_sequence():
    peer = Transfer(KEY, 1, 2)
    rx = receive(Transfer(KEY, 0, 2).burst().render())
    ctl, first = read_control(rx, KEY, 0)
    ctl.ext[2] = b'\x01\x02'
    with pytest.raises(ValueError, match='Invalid new start'):
        peer.receive(rx, ctl, first)


def test_new_start_after_seven_lost_polls():
    a, b = [Transfer(KEY, d, 2) for d in (0, 1)]
    a.size = 1
    rx = receive(a.burst().render())
    b.receive(rx, *read_control(rx, KEY, 0))
    rx = receive(b.burst().render())
    a.receive(rx, *read_control(rx, KEY, 1))

    a.wanted = 13
    for _ in range(7):
        poll = a.burst(poll=48)
    assert a.burst(poll=50) is poll
    data = bytes(range(200))
    b.write(data)
    rx = receive(b.burst().render())
    ctl, first = read_control(rx, KEY, 1)
    rx.soft[first+2].fill(0)
    out = a.receive(rx, ctl, first)
    assert a.expect == 2 and set(a.held) == {3}

    a.write(b'waiting')
    reply = receive(a.burst().render())
    ack, first = read_control(reply, KEY, 0)
    assert b.receive(reply, ack, first) == b''
    rx = receive(b.burst().render())
    ctl, start = read_control(rx, KEY, 1)
    out += a.receive(rx, ctl, start)
    assert out == data and ctl.ext[2] == b'\x02\x01'
    assert (ack.number, ack.acts, ack.expect, ack.ext[4]) == (7, 1, 2, b'\x80')
    assert ack.kind == 0 and first == len(reply.soft)
    assert a.sent == a.acted == 7 and a.history[7] == (2, {3})


@pytest.mark.parametrize('poll, decoded', [(None, False), (50, True)])
def test_full_window_with_lost_answer(poll, decoded):
    a, b = [Transfer(KEY, d, 2) for d in (0, 1)]
    back = bytes(range(120))
    b.write(back)
    b.wanted = 13
    wake = receive(b.burst().render())
    for _ in range(6):
        a.burst(poll=48)
    a.write(b'outbound')
    original = receive(a.burst().render())
    ctl, first = read_control(original, KEY, 0)
    if not decoded:
        original.soft[first].fill(0)
    received = b.receive(original, ctl, first)
    assert received == (b'outbound' if decoded else b'')
    b.burst()

    ctl, first = read_control(wake, KEY, 1)
    wake.soft[first+1].fill(0)
    out = a.receive(wake, ctl, first)
    assert a.waiting == len(b'outbound') and a.sent-a.acted == 7
    a.write(b'next')
    tx = a.burst(poll=poll)
    rx = receive(tx.render())
    ctl, first = read_control(rx, KEY, 0)
    assert (tx.mode.rec, ctl.kind) == ((50, 2) if poll else (a.quiet, 0))
    assert first == len(rx.soft) and not a.epoch and a.pending[0].version == 0
    assert ctl.number == 6 and a.history[6] == (1, {2})
    assert b.receive(rx, ctl, first) == b'' and b.repeat

    rx = receive(b.burst().render())
    ctl, first = read_control(rx, KEY, 1)
    assert ctl.lost and ctl.resends == 1
    out += a.receive(rx, ctl, first)
    assert out == back and a.waiting == len(b'outboundnext')-len(received)
    rx = receive(a.burst().render())
    received += b.receive(rx, *read_control(rx, KEY, 0))
    assert received == b'outboundnext'
    assert not b.waiting
    rx = receive(b.burst().render())
    assert a.receive(rx, *read_control(rx, KEY, 1)) == b''
    assert not a.waiting


def test_invalid_extensions_and_bounded_inflate():
    for bad in ('8000','020100','010244','0202ffff0101ab'):
        with pytest.raises(ValueError):
            Control.parse(bytes(4)+bytes.fromhex(bad))
    reader = Reader()
    reader.feed(b'\x03a')
    with pytest.raises(ValueError, match='deflate length'):
        reader.feed(zlib.compress(bytes(65537), wbits=-15), True)
    assert reader.history == b'\x03a'
    assert reader.feed(b'bc') == b'bc'


def test_double_control_and_duplicate_data():
    a,b = [Transfer(KEY,d,2) for d in (0,1)]
    a.double = True
    a.write(b'lost first control')
    rx = receive(a.burst().render())
    rx.soft[0].fill(0)
    ctl, first = read_control(rx, KEY, 0)
    assert first == 2 and ctl.kind == 3
    assert b.receive(rx, ctl, first) == b'lost first control'
    assert b.receive(rx, ctl, first) == b''
    reply = b.burst()
    assert Control.parse(reply.blocks[0].payload).lost
    rx.soft[1].fill(0)
    assert read_control(rx, KEY, 0) is None


@pytest.mark.parametrize('rec', range(9))
def test_doubled_tone_control(rec):
    a = Transfer(KEY, 0, 2)
    a.speed = rec
    a.double = True
    a.write(b'hello')
    tx = a.burst()
    assert tx.header.double and tx.header.count == 1
    assert Control.parse(tx.blocks[0].payload).kind == 3
    samples = tx.render()
    length = 360//tx.mode.q*tx.mode.symbol
    if tx.mode.band == 'T32':
        samples[4608:4608+length] = 0
    else:
        samples[12800:19840] = 0
        samples[32640:25600+length] = 0
    rx = receive(samples)
    ctl, first = read_control(rx, KEY, 0)
    assert ctl.kind == 3
    assert Transfer(KEY, 1, 2).receive(rx, ctl, first) == b'hello'


@pytest.mark.parametrize('kind, double', [(3, False), (0, True)])
def test_tone_control_must_agree_with_head(kind, double):
    mode = MODES[3]
    tx = Burst(mode, Control(kind=kind).blocks(mode, KEY, 0), double=double)
    rx = receive(tx.render())
    assert rx.header == tx.header
    assert read_control(rx, KEY, 0) is None


def test_sequence_and_burst_wrap():
    a,b = [Transfer(KEY,d,2) for d in (0,1)]
    a.base = b.expect = 125
    a.write(bytes(range(254))*3)
    received = bytearray()
    for _ in range(13):
        for sender, peer in [(a,b),(b,a)]:
            rx = receive(sender.burst().render())
            ctl, first = read_control(rx, KEY, sender.direction)
            received += peer.receive(rx, ctl, first)
    assert a.sent == b.peer == 12
    assert a.base == b.expect > 128
    assert not a.waiting and received == bytes(range(254))*3


def test_unsent_or_stale_ack():
    a = Transfer(KEY,0,2)
    tx = a.burst()
    rx = receive(tx.render())
    with pytest.raises(ValueError):
        a.receive(rx, Control(acts=2), 1)
    with pytest.raises(ValueError):
        a.receive(rx, Control(number=1,expect=1), 1)


def test_deflate_across_records():
    a,b = [Transfer(KEY,d,2) for d in (0,1)]
    a.compress = True
    body = b'abcd'*3100
    a.write(body)
    out = bytearray()
    for _ in range(40):
        rx = receive(a.burst().render())
        ctl, first = read_control(rx, KEY, 0)
        assert 15 in ctl.ext
        out.extend(b.receive(rx, ctl, first))
        ack = receive(b.burst().render())
        a.receive(ack, *read_control(ack, KEY, 1))
        if not a.waiting:
            break
    assert not a.waiting and out == body
