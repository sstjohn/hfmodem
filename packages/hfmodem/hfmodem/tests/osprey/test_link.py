# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.core.contact_end import CallAnswer
from hfmodem.osprey import frames as f
from hfmodem.osprey.blocks import pieces
from hfmodem.osprey.link import Burst, Session, slot_end
from hfmodem.osprey.profile import CONTROL, LADDERS, MODES, NARROW, RATE, WIDE
from hfmodem.osprey.receiver import Reception
from hfmodem.osprey.sequences import patterns
from .lab import WAVES, channel


def pair(width=2300):
    a, b = Session(WAVES, width=width), Session(WAVES, calls=("W1AW",), width=width)
    for end in a, b:
        end.available.update(WAVES)
    b.listening = True
    a.dial("N0CALL", "W1AW", 0., 42)
    return a, b


def transfer(sender, receiver, at, db=10, *, drop=(), rng=None):
    burst = sender.due(at)
    assert burst, (sender.state, at, sender.when)
    return deliver(sender, receiver, burst, at, db, drop, rng)


def deliver(sender, receiver, burst, at, db, drop, rng):
    end = at+burst.duration
    sender.sent(burst, end)
    if callable(drop):
        drop = drop(burst)
    if burst.pattern and not drop:
        ack, stop = patterns(receiver.seed, receiver.waves[CONTROL].tables)
        assert tuple(burst.pattern) in (tuple(ack), tuple(stop))
        receiver.pattern(end, tuple(burst.pattern) == tuple(stop))
    i = 0
    for part in (burst.control, burst):
        if not part:
            continue
        wave = WAVES[part.name]
        cursor = at+.1
        for payload in part.payloads:
            cursor += wave.mode.samples/RATE
            if i not in drop:
                if rng:
                    signal = wave.modulate(payload, part.seed)
                    result = wave.receive(channel(signal, db, rng, hz=50 if sender.caller else -50), receiver.seed)
                    assert result, (at, part.name, db)
                else:
                    result = Reception(payload, 0, wave.mode.samples, 0, db, part.seed)
                receiver.heard(part.name, result, cursor+.2)
            cursor += wave.mode.gap
            i += 1
        at += part.duration
    return burst


def test_duplex():
    a, b = pair(500)
    rng = np.random.default_rng(123)
    transfer(a, b, 0, 8, rng=rng)
    transfer(b, a, b.when, 8, rng=rng)
    left, right = rng.bytes(5300), rng.bytes(2600)
    a.tx.queue.extend(left)
    modes = set()
    for i in range(60):
        sender, receiver = (a, b) if a.when <= b.when else (b, a)
        at = sender.when
        assert at < 600
        burst = transfer(sender, receiver, at, 21, drop=(0,) if i in (0, 5) else (), rng=rng)
        modes.add(burst.name)
        if b.state == "linked" and not any(e[0] == "queued" for e in b.events):
            b.tx.queue.extend(right)
            b.events.append(("queued",))
        if not a.pending and not b.pending:
            a.close()
        if not a.active and not b.active:
            break
    assert not a.active and not b.active
    assert len(modes-set((CONTROL, "PSKC"))) >= 2
    for station, expected in ((a, right), (b, left)):
        assert b"".join(e[1] for e in station.events if e[0] == "data_received") == expected


def contact(width, db, start):
    a, b = pair(width)
    for side in a, b:
        side.session = 42
        side.source, side.target, side.tones = "N0CALL", "W1AW", False
        side.setup(width, LADDERS[width][0] if not start else CONTROL, 0x1234, start, db, not start, False)
        side.connected()
        side.last = 0
    a.place(1)
    return a, b


@pytest.mark.parametrize("size", [0, 40, 100, 5000])
@pytest.mark.parametrize("repeat", [False, True])
def test_data_answers_data(size, repeat):
    a, b = contact(500, 18, 6)
    left, right = np.random.default_rng(42).bytes(size), b"peer text"
    b.tx.queue.extend(right)
    transfer(a, b, a.when, 18)
    a.tx.queue.extend(left)
    incoming = transfer(b, a, b.when, 18)
    end = b.muted
    if repeat:
        raw, = incoming.payloads
        end += incoming.duration
        a.heard(incoming.name, Reception(raw, 0, 0, 0, 18, a.seed), end)
    assert end < a.when <= end+1
    assert a.due(a.when-.001) is None
    answer = transfer(a, b, a.when, 18)
    if size:
        assert answer.name == a.ladder[6]
        data = f.Data.read(answer.payloads[0], a.size, a.ladder, 6)
        ack = read_poll(a, answer.control) if answer.control else data.control
        if size <= 100:
            assert ("data_received", left) in b.events
    else:
        ack = read_poll(a, answer)
    assert ack.base == 1 and not ack.count and not b.pending
    for _ in range(40):
        if not a.pending:
            break
        sender, receiver = (a, b) if a.when < b.when else (b, a)
        assert sender.when > receiver.muted
        transfer(sender, receiver, sender.when, 18)
    assert not a.pending and not b.pending
    for station, expected in ((a, right), (b, left)):
        assert b"".join(e[1] for e in station.events if e[0] == "data_received") == expected


@pytest.mark.parametrize("limit", [8, 30])
def test_small_data_frame_needs_room_for_the_ack_prefix(limit):
    a, b = contact(500, -4, 1)
    b.tx.queue.extend(b"hello")
    transfer(a, b, a.when, -4)
    transfer(b, a, b.when, -4)
    a.limit = limit
    a.tx.queue.extend(b"reply")
    assert a.when == pytest.approx(b.muted+.5)
    burst = transfer(a, b, a.when, -4)
    report = read_poll(a, burst.control or burst)
    assert not b.pending and report.base == 1
    assert burst.duration <= limit
    if limit == 8:
        assert not report.own_count and a.tx.queue == b"reply"
    else:
        assert (report.own_rung, report.own_count, report.own_number) == (1, 1, a.number)
        assert ("data_received", b"reply") in b.events
        transfer(b, a, b.when, -4)
        assert not a.pending


@pytest.mark.parametrize("drop", [(), (0,), (0, 1, 2, 3)])
def test_caller_waits_for_the_grant_in_its_data_even_if_the_reply_prefix_fades(drop):
    a, b = contact(500, 18, 6)
    b.tx.queue.extend(bytes(1500))
    transfer(a, b, a.when, 18)
    transfer(b, a, b.when, 18)
    a.tx.queue.extend(b"reply")
    answer = transfer(a, b, a.when, 18)
    grant = f.Data.read(answer.payloads[0], a.size, a.ladder, 6).control
    assert grant.count == 3 and grant.needs[0] < 127
    assert b.when == pytest.approx(a.muted+.9)
    deadline = a.when
    reply = transfer(b, a, b.when, 18, drop=drop)
    assert reply.control and len(reply.payloads) == grant.count
    assert deadline > b.muted and a.due(b.muted) is None
    if not drop:
        assert not a.pending


@pytest.mark.parametrize("grant", [None, 0, 1])
def test_called_station_needs_a_grant_in_the_incoming_round(grant):
    a, b = contact(500, 18, 6)
    a.number, a.count = 4, 2
    a.tx.queue.extend(bytes(300))
    b.tx.queue.extend(b"answer")
    first, last = a.round(reply_count=grant).payloads
    name = a.ladder[6]
    if grant is not None:
        data = f.Data.read(first, a.size, a.ladder, 6)
        msg = f.Control(number=4, rung=6, count=grant, hint=True)
        first = replace(data, control=msg).pack(MODES[name].payload)
    b.heard(name, Reception(first, 0, 0, 0, 18, a.seed), 10)
    end = 10+MODES[name].samples/RATE+MODES[name].gap
    assert b.due(end) is None
    b.heard(name, Reception(last, 0, 0, 0, 18, a.seed), end)
    assert b.when == pytest.approx(end+.9)
    answer = b.due(b.when)
    report = read_poll(b, answer.control or answer)
    assert report.base == 1 and report.more
    assert report.own_count == (grant or 0)
    if grant:
        assert answer.name == name and len(answer.payloads) == 1
    else:
        assert b.tx.queue == b"answer"


@pytest.mark.parametrize("size", [40, 5000])
def test_lost_joined_answer_reports_the_completed_round_and_waits_for_a_new_grant(size):
    a, b = contact(2300, 12, 5)
    a.tx.queue.extend(b"a"*40)
    b.tx.queue.extend(b"b"*size)
    a.ack_due = a.peer_more = True
    transfer(a, b, a.when, 12)
    lost = transfer(b, a, b.when, 12, drop=(0, 1))
    assert lost.control and len(lost.payloads) == 1
    question = read_poll(a, transfer(a, b, a.when, 12))
    assert question.kind == 1 and question.own_number == 0
    status = read_poll(b, transfer(b, a, b.when, 12))
    assert status.base == 1 and status.more and not status.count and not status.own_count
    grant = read_poll(a, transfer(a, b, a.when, 12))
    assert grant.count and not a.pending
    answer = transfer(b, a, b.when, 12)
    assert answer.name == a.ladder[grant.rung]
    while b.pending:
        assert a.when < 120
        transfer(a, b, a.when, 12)
        if b.pending:
            transfer(b, a, b.when, 12)
    assert b"".join(e[1] for e in a.events if e[0] == "data_received") == b"b"*size
    assert [e[1] for e in b.events if e[0] == "data_received"] == [b"a"*40]


def test_pattern_after_nine_narrow_frames_leaves_no_hole_in_the_first_block():
    a, b = contact(500, 25, 6)
    body = np.random.default_rng(12).bytes(5000)
    b.tx.queue.extend(body)
    transfer(a, b, a.when, 25)
    transfer(b, a, b.when, 25)
    a.tx.queue.extend(bytes(40))
    a.number = 1
    outgoing = a.round()
    request = replace(a.control(11), own_number=1, own_rung=6, own_count=1)
    assert request.needs[0] == 87 and request.gap == 9
    a.answer = replace(outgoing, control=a.short("PSKC", request.pack(), a.seed))
    transfer(a, b, a.when, 25)
    first = transfer(b, a, b.when, 25)
    assert first.control and len(first.payloads) == 9
    a.number += 1
    a.answer = Burst(NARROW, (), pattern=tuple(patterns(a.seed)[0]))
    transfer(a, b, a.when, 25)
    assert b.tx.window[0].need == a.rx.state()[1][0] == 6
    second = transfer(b, a, b.when, 25)
    assert len(second.payloads) == 10
    assert ("data_received", body[:2300]) in a.events
    assert a.rx.state()[:2] == (1, (12,)+(127,)*7)


def test_gap_repair_stops_where_new_pieces_start():
    a, b = contact(500, 25, 6)
    a.tx.queue.extend(bytes(2300))
    transfer(a, b, a.when, 25)
    a.feedback(f.Control(rung=6, count=1, needs=(88,)+(127,)*7, gap=8))
    sent = a.round()
    parts = f.Data.read(sent.payloads[0], a.size, a.ladder, 6).segments
    assert [(p.index, len(p.pieces)) for p in parts] == [(8, 1), (9, 8)]


def test_question_without_a_new_grant_announces_the_change_to_floor():
    a, b = contact(2300, 12, 6)
    body = np.random.default_rng(62).bytes(2700)
    a.tx.next = b.rx.base = 1
    a.tx.queue.extend(body)
    a.tx.open()
    block = a.tx.window[1]
    block.index = 111
    for start, stop in ((0, 18), (65, 111)):
        b.rx.add(f.Segment(1, 96, start, 0, pieces(block.source, start, stop-start)))
    a.number = b.number = 5
    a.feedback(f.Control(number=5, rung=6, count=2, snr=14, loss=2, base=1,
                         needs=(32,)+(127,)*7, gap=18, hint=True))
    sent = transfer(a, b, a.when, 12, drop=(0,))
    assert len(sent.payloads) == 2
    assert b.rx.state() == (1, (32, 14)+(127,)*6, 18)
    b.answer = Burst(WIDE, (), pattern=tuple(patterns(b.seed)[0]))
    transfer(b, a, b.when, 12)
    for number, loss in ((8, 8), (10, 11)):
        missed = transfer(a, b, a.when, 12, drop=range(3))
        assert missed.name == "QAM16C2"
        question = read_poll(a, transfer(a, b, a.when, 12))
        assert (question.kind, question.number, question.own_number) == (1, number, number-1)
        status = f.Control(number=number, snr=14, loss=loss, base=1, gap=18,
                           needs=(32, 14)+(127,)*6, highest=0, hint=True)
        b.answer = b.short(CONTROL, status.pack(), b.seed)
        transfer(b, a, b.when, 12)
    recovery = transfer(a, b, a.when, 12)
    assert recovery.name == WIDE and recovery.control.name == "PSKC"
    report = read_poll(a, recovery.control)
    assert (report.number, report.own_number, report.own_rung, report.own_count) == (11, 11, 0, 1)
    assert b.rx.state()[2] > 18
    while a.pending:
        assert b.when < 180
        transfer(b, a, b.when, 12)
        if a.pending:
            transfer(a, b, a.when, 12)
    assert b"".join(e[1] for e in b.events if e[0] == "data_received") == body


def test_wide():
    a, b = contact(2300, 10, 4)
    a.tx.queue.extend(b"The "*1500)
    first = transfer(a, b, 1)
    assert first.payloads[0][:8].hex() == "08000bea80005468"
    assert b.when == pytest.approx(6.6)
    assert transfer(b, a, b.when).payloads[0].hex() == "00a21097ffffffffffff158100f4"
    second = transfer(a, b, a.when)
    assert second.payloads[0][:6].hex() == "08100bf88a80"
    assert transfer(b, a, b.when).payloads[0].hex() == "02c20035ffffffffffff468100f4"
    third = transfer(a, b, a.when)
    assert third.payloads[0][:2] == bytes.fromhex("0821")
    assert transfer(b, a, b.when).payloads[0].hex() == "04c40199ffffffffffff148100f4"
    for prefixes in (["1032", "0032"], ["0042"]):
        sent = transfer(a, b, a.when)
        assert [p[:2].hex() for p in sent.payloads] == prefixes
        b.again = False  # Exercise full replies instead of short ACKs.
        reply = transfer(b, a, b.when)
    assert reply.payloads[0].hex() == "080003ffffffffffffffff8100f4"
    assert a.pending == 0


def test_narrow():
    a, b = contact(500, -4, 1)
    b.tx.queue.extend(b"0123456789"*20)
    assert transfer(a, b, 1, -4).payloads[0].hex() == "002220ffffffffffffffff4200f4"
    assert transfer(b, a, b.when, -4).payloads[0][:8].hex() == "0000010080303031"
    assert transfer(a, b, a.when, -4).payloads[0].hex() == "02421011ffffffffffff014200f4"
    assert transfer(b, a, b.when, -4).payloads[0][:6].hex() == "0010010100b0"
    assert transfer(a, b, a.when, -4).payloads[0].hex() == "0444000dffffffffffff034200f4"
    assert [raw[:2].hex() for raw in transfer(b, a, b.when, -4).payloads] == ["1020", "0020"]


def test_floor():
    a, b = contact(2300, -12, 0)
    a.tx.queue.extend(b"The "*15)
    assert transfer(a, b, 1, -12).payloads[0][:8].hex() == "0000004200155468"
    assert transfer(b, a, b.when, -12).payloads[0][:15].hex() == "07010011ffffffffffffffff2200f4"
    assert transfer(a, b, a.when, -12).payloads[0][:15].hex() == "07030220ffffffffffffffff220004"
    assert transfer(b, a, b.when, -12).payloads[0][:15].hex() == "0783000000000000000000002200f4"


def calls(width):
    a, _ = pair(width)
    a.finish()
    a.dial("N0CALL", "W1AW", 0)
    now, sent = 0, []
    while a.active:
        burst = a.due(now)
        if burst:
            sent.append((now, burst.name, a.session))
            now += burst.duration
            a.sent(burst, now)
        else:
            now += .1
    return sent


@pytest.mark.parametrize("width, slow", ((500, {NARROW}), (2300, {WIDE, NARROW})))
def test_a_call_repeats_quickly_for_a_station_that_scans(width, slow):
    sent = calls(width)
    names = [name for _, name, _ in sent]
    assert names[:6] == [CONTROL]*6 and sent[5][0] < 60
    assert set(names) - {CONTROL} == slow
    assert all(a[2] != b[2] for a, b in zip(sent, sent[1:]))


def test_a_missed_answer_is_followed_by_one_as_short():
    a, b = pair(500)
    transfer(a, b, 0)
    transfer(b, a, b.when, drop=(0,))
    transfer(a, b, a.when)
    assert transfer(b, a, b.when).name == CONTROL
    assert a.state == "linked" and a.session == b.session


@pytest.mark.parametrize("revision", [1, 2, 3])
def test_incompatible_call_names_both_revisions_without_answering(revision):
    a, b = pair(500)
    call = bytearray(a.request)
    call[0] |= revision << 2
    incoming = Reception(bytes(call), 0, 0, 0, 7, 0)
    b.listening = False
    b.heard(CONTROL, incoming, 1)
    b.listening = True
    b.calls = ("K1ABC",)
    b.heard(CONTROL, incoming, 2)
    assert not b.events
    b.calls = ("W1AW",)
    b.heard(CONTROL, incoming, 3)
    assert list(b.events) == [("warning", f"N0CALL calls with Mercury revision {revision}. We use revision 0.")]
    assert not b.active and b.answer is None and b.due(4) is None


def test_repeat_late_and_revision():
    a, b = pair(500)
    transfer(a, b, 0)
    first = transfer(b, a, b.when, drop=(0,))
    b.heard(CONTROL, Reception(a.request, 0, 0, 0, 10, 0), a.when)
    repeat = b.due(b.when)
    assert repeat.name == NARROW and repeat.payloads[0][:14] == first.payloads[0]
    bad = bytearray(first.payloads[0])
    bad[0] |= 4
    a.heard(CONTROL, Reception(bytes(bad), 0, 0, 0, 7, 0), a.when)
    assert not a.active
    warning, = [event[1] for event in a.events if event[0] == 'warning']
    assert isinstance(warning, CallAnswer) and warning == 'W1AW answered with a different version of Mercury'
    a, b = contact(500, 3, 1)
    a.tx.queue.extend(b"abcdef")
    burst = a.due(1)
    b.heard(burst.name, Reception(burst.payloads[0], 0, 0, 0, 4, a.seed), 10, 12)
    assert b.when == float("inf") and b.rx.base == 1
    assert slot_end(10, CONTROL, NARROW, 1, NARROW) == pytest.approx(39.51)



def test_slots_and_late_poll():
    a, b = contact(500, -4, 1)
    transfer(a, b, 1, -4)
    b.close()
    transfer(b, a, b.when)
    assert a.closing
    old_seed = b.seed
    transfer(a, b, a.when)
    assert transfer(b, a, b.when).pattern
    assert not a.active and not b.active
    for i in range(3):
        raw = f.Control(number=i, rung=1, count=1).pack()
        b.heard(CONTROL, Reception(raw, 0, 0, 0, 2., old_seed), 23.+10*i)
        if i < 2:
            assert b.active
            reply = b.due(b.when)
            assert reply.payloads[0] == f.disconnect(42, 2.)
            b.sent(reply, 28.+10*i)
        else:
            assert not b.active
    assert b.events.count(("over", True, 0)) == b.events.count(("disconnected",)) == 1


@pytest.mark.parametrize("missed_slot", [False, True])
def test_late_accept_after_timeout_reports_only_one_disconnect(missed_slot):
    a, b = pair()
    transfer(a, b, 0)
    reply = b.due(b.when)
    assert a.due(300) is None
    a.heard(CONTROL, Reception(reply.payloads[0], 0, 0, 0, 10, 0), 301)
    if missed_slot:
        assert a.due(a.latest+.1) is None
    else:
        burst = a.due(a.when)
        assert burst.payloads == (f.disconnect(42, 10),)
        a.sent(burst, 302+burst.duration)
    assert not a.active
    assert list(a.events)[-2:] == [("over", False, 0), ("disconnected",)]
    assert a.events.count(("disconnected",)) == 1


def test_peer_disconnect_with_missed_ack_slot_reports_pending_bytes():
    a, b = contact(500, 10, 4)
    b.tx.queue.extend(b"pending")
    a.close()
    transfer(a, b, a.when)
    assert b.due(b.latest+.1) is None
    assert not b.active
    assert list(b.events)[-2:] == [("over", True, 7), ("disconnected",)]
    for _ in range(2):
        transfer(a, b, a.when, drop=(0,))
    assert not a.active
    assert list(a.events)[-2:] == [("over", False, 0), ("disconnected",)]


def test_link_silence_reports_unconfirmed_bytes():
    a, b = contact(2300, 10, 4)
    a.tx.queue.extend(b"pending")
    transfer(a, b, a.when, drop=(0,))
    transfer(a, b, 241, drop=(0, 1))
    assert not a.active
    assert list(a.events)[-2:] == [("over", False, 7), ("disconnected",)]


@pytest.mark.parametrize("lose_thirds", [False, True])
def test_slow_duplex_progress(lose_thirds):
    a, b = contact(500, -10, 0)
    frames = 0

    def losses(burst):
        nonlocal frames
        if burst.pattern or burst.payloads[0][0] == 7:
            return ()
        assert burst.name == NARROW
        frames += 1
        return (0,) if lose_thirds and frames % 3 == 0 else ()

    left, right = b"a"*300, b"b"*300
    a.tx.queue.extend(left)
    b.tx.queue.extend(right)
    for _ in range(100):
        sender, receiver = (a, b) if a.when <= b.when else (b, a)
        transfer(sender, receiver, sender.when, -10, drop=losses)
        assert a.want == b.want == 0
        assert a.state == b.state == "linked"
        if not a.pending and not b.pending:
            break
    assert not a.pending and not b.pending
    for station, expected in ((a, right), (b, left)):
        assert b"".join(e[1] for e in station.events if e[0] == "data_received") == expected


def test_idle_then_polls_without_data():
    a, b = contact(500, 10, 6)
    while a.when < 1201:
        transfer(a, b, a.when)
        transfer(b, a, b.when)
    assert a.state == b.state == "linked"

    start = a.when
    a.tx.queue.extend(b"lost")
    while a.when < start+600:
        transfer(a, b, a.when, drop=(0,))
        if a.when >= start+600:
            break
        assert read_poll(a, transfer(a, b, a.when)).kind == 1
        transfer(b, a, b.when)
    assert a.when < start+650 and a.when-a.last < 60
    burst = transfer(a, b, a.when)
    assert burst.payloads == (f.disconnect(42, 10),)
    assert list(a.events)[-2:] == [("over", False, 4), ("disconnected",)]


def test_peer_more_without_delivery():
    a, b = contact(500, 10, 6)
    while a.active:
        at = a.when
        assert at < 620
        burst = transfer(a, b, at)
        if not a.active:
            break
        status = f.Control(number=a.number, more=True)
        b.answer = b.short(CONTROL, status.pack(), b.seed)
        transfer(b, a, b.when)
    assert at >= 600 and burst.payloads == (f.disconnect(42, 10),)


def test_pattern_gate_and_provisional_receipt():
    a, b = contact(2300, 10, 4)
    a.tx.queue.extend(bytes(600))
    transfer(a, b, 1)
    before = a.when
    a.pattern(a.opened-.01)
    assert a.when == before
    a.pattern(a.opened+.1)
    assert a.when < before and a.pending == 600
    answer = a.due(a.when)
    assert answer.payloads[0][5] & 2


@pytest.mark.parametrize("rung,db,stop", [(6, 15, False), (0, -12, True)])
def test_confirm_after_pattern(rung, db, stop):
    a, b = contact(500, db, rung)
    data = b"one block"
    a.tx.queue.extend(data)
    first = transfer(a, b, a.when, db)
    sent = f.Data.read(first.payloads[0], a.size, a.ladder, rung)
    b.answer = Burst(b.pattern_mode, (), pattern=tuple(patterns(b.seed)[stop]))
    transfer(b, a, b.when, db)
    a.close()
    assert a.pending == len(data) and a.tx.window[0].need == 0
    repair = transfer(a, b, a.when, db)
    assert repair.name == first.name and len(repair.payloads) == 1
    frame = f.Data.read(repair.payloads[0], a.size, a.ladder, rung)
    assert frame.pattern and not frame.following
    assert frame.segments[0].block == 0
    assert frame.segments[0].index == len(sent.segments[0].pieces)
    assert a.pending == len(data)
    reply = transfer(b, a, b.when, db)
    raw = reply.payloads[0]
    msg = f.Control.read(raw if rung else raw[1:15], a.ladder)
    assert msg.kind == 0 and msg.base == 1 and not a.pending
    assert [e[1] for e in b.events if e[0] == "data_received"] == [data]
    assert transfer(a, b, a.when, db).payloads[0][:14] == f.disconnect(42, db)
    assert transfer(b, a, b.when, db).pattern
    assert not a.active and not b.active


def test_status_leaves_oldest_block_for_confirmation():
    a, b = contact(500, 15, 6)
    a.count = 3
    for data in (b"first", b"second"):
        a.tx.queue.extend(data)
        a.tx.open()
    transfer(a, b, a.when, 15)
    a.pattern(a.opened+.1)
    a.feedback(f.Control(kind=2, needs=(0,)*8, gap=0))
    assert a.pending == 11
    repair = a.due(a.when)
    raw, = repair.payloads
    part, = f.Data.read(raw, a.size, a.ladder, a.grant).segments
    assert part.block == 0 and part.index == 1


@pytest.mark.parametrize("caller_closes", [True, False])
def test_lost_disconnect_ack(caller_closes):
    a, b = contact(500, 15, 5)
    left, right = bytes(range(200))*3, bytes(range(200))*2
    a.tx.queue.extend(left)
    b.tx.queue.extend(right)
    for _ in range(30):
        sender, receiver = (a, b) if a.when < b.when else (b, a)
        transfer(sender, receiver, sender.when, 15)
        if not a.pending and not b.pending:
            break
    assert not a.pending and not b.pending
    for station, expected in ((a, right), (b, left)):
        assert b"".join(e[1] for e in station.events if e[0] == "data_received") == expected
    (a if caller_closes else b).close()
    if not caller_closes:
        if a.when < b.when:
            transfer(a, b, a.when, 15)
        transfer(b, a, b.when, 15)
        assert a.closing
    disconnect = transfer(a, b, a.when, 15)
    assert disconnect.payloads == (f.disconnect(42, 15),)
    at = b.when
    lost = b.due(at)
    assert lost.pattern
    b.sent(lost, at+lost.duration)
    assert a.active and not b.active
    a.pattern(at+lost.duration, stop=True)
    assert a.active
    expiry = b.recent[0]
    assert transfer(a, b, a.when, 15).payloads == disconnect.payloads
    assert b.when < float("inf")
    assert transfer(b, a, b.when, 15).pattern == lost.pattern
    b.heard(CONTROL, Reception(disconnect.payloads[0], 0, 0, 0, 15, 0), expiry+1)
    for station in a, b:
        assert not station.active
        assert station.events.count(("over", True, 0)) == 1
        assert station.events.count(("disconnected",)) == 1


def test_floor_slots():
    a, b = contact(2300, -10, 0)
    a.length = 2
    b.tx.queue.extend(bytes(700))
    sent = transfer(a, b, 1, -10)
    first = b.when
    reply = b.due(first)
    b.sent(reply, first+reply.duration)
    assert b.when > first+reply.duration
    assert a.when > b.when
    assert b.due(b.when).payloads[0][0] & 7 == 1
    assert sent.name == "MFSK"


def test_caller_sends_slot_zero_after_hearing_second_slot():
    a, b = contact(2300, -7, 0)
    body = bytes(range(100))*3
    b.tx.queue.extend(body)
    for _ in range(2):
        transfer(a, b, a.when, -7)
        transfer(b, a, b.when, -7)
    transfer(a, b, a.when, -7)
    transfer(b, a, b.when, -7, drop=(0, 1))
    repeat = transfer(b, a, b.when, -7)
    assert repeat.payloads[0][0] & 7 == 1
    assert ("data_received", body) in a.events

    a.tx.queue.extend(b"text")
    sent = transfer(a, b, a.when, -7)
    assert sent.payloads[0][0] & 7 == 0
    assert ("data_received", b"text") in b.events and not b.pending
    transfer(b, a, b.when, -7)
    assert not a.pending


def test_called_station_reads_caller_slot_one():
    a, b = contact(2300, -7, 0)
    a.tx.queue.extend(b"text")
    burst = a.due(a.when)
    raw, = burst.payloads
    b.heard(burst.name, Reception(b"\x01"+raw[1:], 0, 0, 0, -7, a.seed), 15)
    assert ("data_received", b"text") in b.events


def test_embedded_control_and_corrupt_header():
    msg = f.Control(number=3, rung=3, count=1)
    data = f.Data(3, 0, (f.Segment(0, 1, 0, 1, (bytes(24),)),), control=msg)
    raw = data.pack(126)
    assert f.Data.read(raw, 24, LADDERS[2300], 3) == data
    for bad in (replace(data, segments=(replace(data.segments[0], fill=24),)),
                replace(data, segments=(replace(data.segments[0], k=97),))):
        with pytest.raises(ValueError):
            f.Data.read(bad.pack(126), 24, LADDERS[2300], 3)


def test_pattern_in_wide_round():
    from hfmodem.osprey.receiver import detect_pattern

    a, b = contact(2300, 10, 4)
    a.tx.queue.extend(b"The "*1500)
    for _ in range(3):
        transfer(a, b, a.when)
        transfer(b, a, b.when)
    transfer(a, b, a.when)
    start = b.when
    ack = b.due(start)
    pair = patterns(a.seed)
    assert np.array_equal(ack.pattern, pair[0])
    assert detect_pattern(ack.render(), 256, pair)[1] is False
    b.sent(ack, start+ack.duration)
    a.pattern(start+ack.duration)
    last = transfer(a, b, a.when)
    assert [p[:2].hex() for p in last.payloads] == ["1042", "0042"]
    assert transfer(b, a, b.when).payloads[0].hex() == "080003ffffffffffffffff8100f4"
    assert a.pending == 0


@pytest.mark.parametrize("caller,kind", [(False, 0), (False, 3), (True, 0)])
@pytest.mark.parametrize("lost", [(), (1,), (0, 1)])
def test_announced_round(caller, kind, lost):
    a, b = contact(2300, 15, 4)
    rx, tx = (a, b) if caller else (b, a)
    rx.number = tx.number = 1
    tx.grant, tx.count = 6, 2
    body = bytes(range(251))*7
    tx.tx.queue.extend(body)
    burst = tx.round()
    first, last = burst.payloads
    msg = f.Control(kind, True, 1, rung=6, count=1, own_rung=6, own_count=2, own_number=1)
    rx.heard("PSKC", Reception(msg.pack(), 0, 0, 0, 15, rx.seed), 10)
    assert burst.name in rx.targets()
    pause = .5 if caller else .9
    assert rx.when == pytest.approx(10+.3+2*3.3+.2+pause)
    assert rx.due(11) is None
    for i, raw in enumerate((first, last)):
        if i not in lost:
            rx.heard(burst.name, Reception(raw, 0, 0, 0, 15, rx.seed), 10.3+2.88+i*3.08)
            assert rx.when == pytest.approx(10.3+2*2.88+.2+pause)
    assert rx.due(rx.when-.001) is None
    reply = rx.due(rx.when)
    assert reply and reply.seed
    assert [e[1] for e in rx.events if e[0] == "data_received"] == ([] if lost else [body])


def test_embedded_round_uses_remaining_frames():
    a, b = contact(2300, 10, 3)
    a.number = 4
    a.tx.queue.extend(b"hello")
    data = f.Data.read(a.round().payloads[0], a.size, a.ladder, 3)
    msg = f.Control(3, number=4, own_count=2, own_number=4, own_rung=3)
    raw = replace(data, following=1, control=msg).pack(126)
    b.heard("DATAC3", Reception(raw, 0, 0, 0, 10, a.seed), 5)
    assert b.when == pytest.approx(5+.1+3.41+.9)
    assert ("data_received", b"hello") in b.events
    assert b.closing and b.due(b.when).seed


def test_announced_round_keeps_longer_decode_delay():
    a, b = contact(2300, 10, 3)
    msg = f.Control(number=1, own_count=1, own_number=1, own_rung=3)
    raw = b"\x07"+msg.pack()+bytes(83)
    b.heard("MFSK", Reception(raw, 0, 0, 0, 10, a.seed), 15)
    assert b.latest == pytest.approx(15+.3+3.82+.9+4.5)
    a.number = 1
    a.tx.queue.extend(b"hello")
    b.heard("DATAC3", Reception(a.round().payloads[0], 0, 0, 0, 10, a.seed), 18.71, 20)
    assert b.latest == pytest.approx(18.71+.9+4.5)
    assert b.due(20).seed


def read_poll(station, burst):
    raw, = burst.payloads
    return f.Control.read(raw if len(raw) == 14 else raw[1:15], station.ladder)


def test_request_count_fits_rung():
    for width, ladder in LADDERS.items():
        a, _ = contact(width, 10, 1)
        a.number = 0
        for rung, name in enumerate(ladder):
            a.want = rung
            for length in range(1, 16):
                request = a.control(length)
                assert (request.rung, request.count) == (rung, min(length, MODES[name].maximum))


@pytest.mark.parametrize("db,start", [(15, 50), (15, 60), (10, 70)])
def test_duplex_after_one_way_fade(db, start):
    a, b = contact(500, db, 6)
    left, right = bytes(range(250))*4, bytes(reversed(range(250)))*4
    a.tx.queue.extend(left)
    b.tx.queue.extend(right)
    for _ in range(40):
        transfer(a, b, a.when, db)
        drop = range(15) if start <= b.when < start+120 else ()
        transfer(b, a, b.when, db, drop=drop)
        if not a.pending and not b.pending:
            break
    assert not a.pending and not b.pending
    transfer(a, b, a.when, db)
    for station, expected in ((a, right), (b, left)):
        assert b"".join(e[1] for e in station.events if e[0] == "data_received") == expected


@pytest.mark.parametrize("limits", [(20, 20), (30, 20), (20, 30)])
@pytest.mark.parametrize("start,duration", [(20, 95), (50, 135), (95, 190)])
@pytest.mark.parametrize("fade_caller", [False, True])
def test_short_key_limit_after_fade(limits, start, duration, fade_caller):
    a, b = contact(500, 14, 6)
    a.limit, b.limit = limits
    left, right = bytes(range(250))*16, bytes(reversed(range(250)))*16
    a.tx.queue.extend(left)
    b.tx.queue.extend(right)
    for _ in range(100):
        sender, receiver = (a, b) if a.when <= b.when else (b, a)
        faded = sender.caller == fade_caller and start <= sender.when < start+duration
        transfer(sender, receiver, sender.when, 14, drop=range(15) if faded else ())
        assert a.state == b.state == "linked"
        if not a.pending and not b.pending:
            break
    assert not a.pending and not b.pending
    for station, expected in ((a, right), (b, left)):
        assert b"".join(e[1] for e in station.events if e[0] == "data_received") == expected


@pytest.mark.parametrize("width,limit", [(500, 20), (2300, 10), (2750, 10)])
@pytest.mark.parametrize("caller_asks", [True, False])
def test_two_floor_requests_answered_without_data(width, limit, caller_asks):
    a, b = contact(width, 14, 0)
    asker, sender = (a, b) if caller_asks else (b, a)
    sender.limit = limit
    sender.tx.queue.extend(b"waiting")
    if not caller_asks:
        transfer(a, b, a.when, 14)
    for _ in range(2):
        request = read_poll(asker, transfer(asker, sender, asker.when, 14))
        assert (request.rung, request.count) == (0, 1)
        reply = transfer(sender, asker, sender.when, 14)
        assert read_poll(sender, reply).more and sender.pending == 7
    request = read_poll(asker, transfer(asker, sender, asker.when, 14))
    assert request.rung == asker.tracking_limit(14) and request.count == 1
    assert transfer(sender, asker, sender.when, 14).name == sender.ladder[request.rung]
    assert ("data_received", b"waiting") in asker.events


@pytest.mark.parametrize("caller_asks", [True, False])
def test_floor_requests_alternate_after_lost_probe(caller_asks):
    a, b = contact(500, -10, 0)
    a.limit = b.limit = 20
    asker, sender = (a, b) if caller_asks else (b, a)
    asker.available.remove(asker.ladder[1])
    sender.tx.queue.extend(b"waiting")
    if not caller_asks:
        transfer(a, b, a.when, -10)
    for rung in (0, 0, 2, 0, 2):
        request = read_poll(asker, transfer(asker, sender, asker.when, -10))
        assert (request.rung, request.count) == (rung, 1)
        transfer(sender, asker, sender.when, -10, drop=(0,) if rung else ())
        if rung and not caller_asks:
            assert read_poll(a, transfer(a, b, a.when, -10)).kind == 1
    sender.limit = 30
    assert read_poll(asker, transfer(asker, sender, asker.when, -10)).rung == 0
    transfer(sender, asker, sender.when, -10)
    assert ("data_received", b"waiting") in asker.events


def test_floor_requests_need_consecutive_replies():
    a, b = contact(500, -10, 0)
    a.limit = b.limit = 20
    b.tx.queue.extend(b"waiting")
    for drop in ((), (0,), (), ()):
        assert read_poll(a, transfer(a, b, a.when, -10)).rung == 0
        transfer(b, a, b.when, -10, drop=drop)
    assert read_poll(a, a.due(a.when)).rung == 1


def test_floor_requests_answered_on_previous_rung_then_by_status():
    a, b = contact(500, -10, 1)
    a.limit = b.limit = 20
    a.want, a.proven = 0, 1
    b.tx.queue.extend(bytes(500))
    transfer(a, b, a.when, -10)
    b.grant = 1  # Model a peer still using the previous grant in this slot.
    assert transfer(b, a, b.when, -10).name == a.ladder[1]
    assert read_poll(a, transfer(a, b, a.when, -10)).rung == 0
    assert read_poll(b, transfer(b, a, b.when, -10)).more
    assert read_poll(a, a.due(a.when)).rung == 1


@pytest.mark.parametrize("limit,rung", [(30, 0), (20, 6)])
def test_silence_uses_floor_for_data_when_limit_allows(limit, rung):
    a, b = contact(500, 14, 6)
    a.limit = limit
    a.tx.queue.extend(b"waiting")
    assert transfer(a, b, 151, 14).name == a.ladder[rung]
    assert ("data_received", b"waiting") in b.events
    assert a.want == 0


def test_short_key_limit_skips_narrow_control():
    a, b = contact(500, -9, 0)
    a.limit = b.limit = 20
    assert transfer(a, b, a.when, -9).name == CONTROL
    assert transfer(b, a, b.when, -9).name == CONTROL
    assert a.state == b.state == "linked"
    a.close()
    assert transfer(a, b, a.when, -9).name == CONTROL
    assert transfer(b, a, b.when, -9).pattern
    assert not a.active and not b.active


def test_called_station_answers_poll_and_round_in_one_keydown():
    a, b = contact(2750, 30, 6)
    a.number, a.count = 9, 2
    a.tx.queue.extend(bytes(1800))
    request = f.Control(number=9, more=True, rung=6, count=8, snr=30,
                        own_rung=6, own_count=2, own_number=9)
    b.heard("PSKC", Reception(request.pack(), 0, 0, 0, 30, b.seed), 10)
    for i, raw in enumerate(a.round().payloads):
        b.heard("QAM16C2W", Reception(raw, 0, 0, 0, 30, b.seed), 12.7+2.5*i)
    assert b.when == pytest.approx(16.1)
    body = np.random.default_rng(110).bytes(9000)
    b.tx.queue.extend(body)
    reply = b.due(b.when)
    b.sent(reply, 16.1+reply.duration)
    samples = reply.render(WAVES)
    control, data = WAVES["PSKC"], WAVES["QAM16C2W"]
    end = 800+control.mode.samples
    status = control.receive(samples[800:end], a.seed)
    poll = f.Control.read(status.payload, a.ladder)
    assert (poll.kind, poll.number, poll.base) == (0, 9, 1)
    assert (poll.own_number, poll.own_rung, poll.own_count) == (9, 6, 8)
    assert len(samples) == round(reply.duration*RATE)
    assert not np.any(samples[end:end+2400])
    a.heard("PSKC", status, 16.1+end/RATE+.2)
    for i in range(8):
        start = end+(2400 if not i else 800)
        end = start+data.mode.samples
        frame = data.receive(samples[start:end], a.seed)
        assert frame.payload[:2] == bytes([(7-i)*16, 0x93])
        a.heard("QAM16C2W", frame, 16.1+end/RATE+.2)
    assert end+1600 == len(samples)
    assert a.when == pytest.approx(16.1+reply.duration+.5)
    assert not a.pending
    assert b"".join(e[1] for e in a.events if e[0] == "data_received") == body
    transfer(a, b, a.when, 30)
    assert not b.pending


@pytest.mark.parametrize("limit,requested,expected", [(8, 3, 1), (5, 3, 0), (30, 0, 0)])
def test_embedded_request_respects_combined_keydown_limit(limit, requested, expected):
    a, b = contact(2300, 15, 6)
    b.limit = limit
    b.tx.queue.extend(bytes(5000))
    a.number = 4
    a.tx.queue.extend(b"hello")
    data = f.Data.read(a.round().payloads[0], a.size, a.ladder, 6)
    msg = f.Control(number=4, rung=6, count=requested, own_count=1, own_number=4, own_rung=6)
    raw = replace(data, control=msg).pack(WAVES["QAM16C2"].payload)
    b.heard("QAM16C2", Reception(raw, 0, 0, 0, 15, b.seed), 5)
    reply = b.due(b.when)
    assert reply.duration <= limit
    assert read_poll(b, reply.control or reply).own_count == expected
    assert b.tx.next == expected


def test_next_text_after_zero_count_ack():
    a, b = contact(2300, 10, 4)
    a.tx.queue.extend(b"first")
    first = transfer(a, b, a.when)
    ack = read_poll(b, transfer(b, a, b.when))
    assert ack.count == 0 and not a.pending
    assert b.want > b.proven == a.grant

    a.tx.queue.extend(b"second")
    assert first.name in b.targets()
    second = transfer(a, b, a.when)
    assert second.name == first.name
    assert [e[1] for e in b.events if e[0] == "data_received"] == [b"first", b"second"]
    assert b.when < a.when
    transfer(b, a, b.when)
    assert not a.pending and a.retry is None and not a.questions


def test_caller_hears_previous_rung_after_lost_grant():
    a, b = contact(2300, 10, 4)
    body = bytes(600)
    b.tx.queue.extend(body)
    transfer(a, b, a.when)
    first = transfer(b, a, b.when)
    grant = read_poll(a, transfer(a, b, a.when, drop=(0,)))
    assert grant.count and grant.rung == a.want > b.grant

    # Model a peer answering this slot with its last received grant.
    b.number = a.number
    second = b.round()
    assert second.name == first.name
    targets = a.targets()
    raw, = second.payloads
    a.heard(second.name, Reception(raw, 0, 0, 0, 10, b.seed), a.muted+.9+second.duration)
    assert ("data_received", body) in a.events
    assert second.name in targets


def test_unanswered_probe_and_proven_rung():
    a, b = contact(2300, 20, 6)
    b.tx.queue.extend(bytes(8000))
    transfer(a, b, a.when, 20)
    transfer(b, a, b.when, 20)
    probe = transfer(a, b, a.when, 20)
    assert read_poll(a, probe).rung == 7
    transfer(b, a, b.when, 20, drop=(0,))
    for rung in (6, 6, 6, 5):
        poll = read_poll(a, transfer(a, b, a.when, 20))
        assert poll.rung == rung
        if rung == 5:
            assert poll.count == 1 and poll.loss == 15
            break
        if poll.count == 1:
            transfer(b, a, b.when, 20)
        else:
            transfer(b, a, b.when, 20, drop=(0, 1))


@pytest.mark.parametrize("width,db", [(2300, 14), (2750, 18)])
def test_rung_seven_needs_measured_snr(width, db):
    a, b = contact(width, db, 6)
    b.tx.queue.extend(bytes(3000))
    transfer(a, b, a.when, db)
    transfer(b, a, b.when, db)
    assert read_poll(a, a.due(a.when)).rung == 6


def test_unproven_start_and_lost_round_question():
    a, b = contact(500, 15, 6)
    transfer(a, b, a.when, drop=(0,))
    poll = read_poll(a, a.due(a.when))
    assert (poll.rung, poll.count, poll.loss) == (5, 1, 15)

    a, b = contact(500, 15, 6)
    a.tx.queue.extend(bytes(900))
    transfer(a, b, a.when, 15)
    transfer(b, a, b.when, 15)
    missed = transfer(a, b, a.when, -1, drop=(0, 1, 2))
    assert len(missed.payloads) == 3
    question = transfer(a, b, a.when, -1)
    assert read_poll(a, question).kind == 1
    answer = read_poll(b, b.due(b.when))
    assert 0 < answer.rung < 6 and answer.count == 1 and answer.loss == 15


def bare(peer, asked, loss=8, **fields):
    base, needs, gap = peer.rx.state()
    status = f.Control(number=asked.number, snr=21, loss=loss, base=base, needs=needs, gap=gap,
                       hint=True, **fields)
    return peer.short(CONTROL, status.pack(), peer.seed)


def test_new_rung_never_read():
    a, b = contact(500, 21, 5)
    body = np.random.default_rng(6).bytes(4880)
    a.tx.queue.extend(body)
    sent = []
    while a.pending:
        assert a.when < 400, sent
        assert b.due(a.when) is None  # The round's time is up for the peer too.
        burst = transfer(a, b, a.when, 21, drop=lambda burst: range(15) if burst.name == "QAM16N2" else ())
        asked = read_poll(a, burst) if burst.name == CONTROL else None
        sent.append((burst.name, asked and asked.kind, len(burst.payloads)))
        if asked and asked.kind == 1:
            b.answer = bare(b, asked)
        if b.when < a.when:
            transfer(b, a, b.when, 21)
    assert b"".join(e[1] for e in b.events if e[0] == "data_received") == body
    missed = [i for i, burst in enumerate(sent) if burst[0] == "QAM16N2"]
    assert missed
    for i in missed:
        assert sent[i+1] == ("QAM16N1", None, 1)


def test_question_answered_without_a_rung():
    a, b = contact(500, 21, 5)
    a.tx.queue.extend(bytes(3000))
    transfer(a, b, a.when, 21)
    transfer(b, a, b.when, 21)
    names = []
    for _ in range(3):
        while True:
            burst = transfer(a, b, a.when, 21, drop=lambda burst: range(15) if burst.name != CONTROL else ())
            names.append(burst.name)
            if burst.name == CONTROL:
                break
        question = read_poll(a, burst)
        assert question.kind == 1
        b.answer = bare(b, question)
        transfer(b, a, b.when, 21)
    assert names == ["QAM16N2", "QAM16N1", CONTROL, "QAM16N1", CONTROL, NARROW, CONTROL]


def test_a_rung_that_fails_with_its_fallback_is_not_asked_for_again():
    a, b = contact(500, 21, 5)
    a.tx.queue.extend(bytes(3000))
    transfer(a, b, a.when, 21)
    assert read_poll(b, transfer(b, a, b.when, 21)).rung == 6
    for name in "QAM16N2", "QAM16N1":
        assert transfer(a, b, a.when, 21, drop=range(15)).name == name
    assert read_poll(a, transfer(a, b, a.when, 21)).kind == 1
    assert read_poll(b, transfer(b, a, b.when, 21)).rung == 5


def test_silence_then_a_report_of_nothing_new_moves_data_to_the_floor():
    a, b = contact(500, 21, 5)
    a.tx.queue.extend(bytes(3000))
    transfer(a, b, a.when, 21)
    transfer(b, a, b.when, 21)
    questions = 0
    while questions < 4:
        burst = transfer(a, b, a.when, 21, drop=range(15) if questions < 3 else lambda burst: (
            () if burst.name in (CONTROL, NARROW) else range(15)))
        questions += burst.payloads[0][0] == 7 or burst.name == CONTROL
    b.answer = bare(b, read_poll(a, burst))
    transfer(b, a, b.when, 21)
    assert a.due(a.when).name == NARROW


@pytest.mark.parametrize("limit,name", [(30, NARROW), (20, "QAM16N1")])
def test_first_rung_never_read(limit, name):
    a, b = contact(500, 21, 5)
    a.limit = limit
    a.tx.queue.extend(b"waiting")
    for _ in range(2):
        assert transfer(a, b, a.when, 21, drop=(0,)).name == "QAM16N1"
        question = read_poll(a, transfer(a, b, a.when, 21))
        b.answer = bare(b, question)
        transfer(b, a, b.when, 21)
    assert a.due(a.when).name == name


def test_hint_names_the_next_rung():
    a, b = contact(500, 21, 5)
    a.tx.queue.extend(bytes(3000))
    for rung, expected in ((4, 4), (0, 4)):
        burst = transfer(a, b, a.when, 21)
        b.answer = bare(b, f.Data.read(burst.payloads[0], a.size, a.ladder, a.grant), rung=rung)
        transfer(b, a, b.when, 21)
        assert (a.grant, a.count) == (expected, 1)


def test_peer_keeps_the_new_rung_after_a_lost_answer():
    a, b = contact(500, 21, 5)
    body = bytes(range(250))*12
    a.tx.queue.extend(body)
    lost = 0
    while a.pending:
        assert a.when < 200
        burst = transfer(a, b, a.when, 21)
        if b.when < a.when:
            drop = burst.name == "QAM16N2" and not lost
            lost += drop
            transfer(b, a, b.when, 21, drop=(0,) if drop else ())
    assert lost
    assert b"".join(e[1] for e in b.events if e[0] == "data_received") == body


def test_question_after_lost_ack_does_not_penalize_data():
    a, b = contact(500, 15, 6)
    a.tx.queue.extend(bytes(900))
    transfer(a, b, a.when, 15)
    transfer(b, a, b.when, 15, drop=(0,))
    transfer(a, b, a.when, 15)
    answer = read_poll(b, b.due(b.when))
    assert answer.rung == 6 and answer.loss < 15


def test_failed_probes_back_off_for_longer():
    a, b = contact(2300, 20, 6)
    b.tx.queue.extend(bytes(18000))
    transfer(a, b, a.when, 20)
    transfer(b, a, b.when, 20)
    for expected in (15, 30):
        assert read_poll(a, transfer(a, b, a.when, 20)).rung == 7
        transfer(b, a, b.when, 20, drop=(0,))
        start = a.when
        while True:
            poll = read_poll(a, transfer(a, b, a.when, 20))
            assert poll.rung == 6
            transfer(b, a, b.when, 20)
            if a.last >= start+expected:
                break
            assert a.want == 6
        assert a.want == 7


@pytest.mark.parametrize("width,lowest", [(500, 1), (2300, 2), (2750, 2)])
def test_lowest_available_rung_from_call_through_silence(width, lowest):
    a, b = pair(width)
    for side in (a, b):
        side.available.difference_update({NARROW, "MFSK", "MFSK2K"})
    transfer(a, b, 0, -9)
    reply = transfer(b, a, b.when, -9)
    assert reply.payloads[0][8] == lowest
    assert a.size == b.size == 24
    for _ in range(2):
        poll = read_poll(a, transfer(a, b, a.when, -10))
        assert not poll.deaf and poll.rung == lowest
        status = read_poll(b, transfer(b, a, b.when, -10))
        assert not status.deaf and status.rung == lowest
    for _ in range(2):
        poll = read_poll(a, transfer(a, b, a.when, -10, drop=(0,)))
        assert not poll.deaf and poll.rung == lowest
    a.questions = 2
    burst = a.due(a.last+151)
    assert burst and burst.name == CONTROL
    assert read_poll(a, burst).rung == lowest
    assert a.grant == lowest and not a.deaf and not a.peer_deaf


def test_caller_avoids_unreadable_start():
    a, b = pair()
    a.available.difference_update({"MFSK", "MFSK2K"})
    transfer(a, b, 0, -4)
    transfer(b, a, b.when, -9)
    poll = read_poll(a, a.due(a.when))
    assert poll.rung == 2 and not poll.deaf and "PSK3" in a.targets()


@pytest.mark.parametrize("tones,deaf", [(True, False), (False, True)])
def test_poll_reserves_floor_status(tones, deaf):
    a, b = pair(500)
    transfer(a, b, 0, 15)
    raw = f.accept("N0CALL", "W1AW", 42, 500, 1234, 6, 15, tones=tones)
    a.heard(CONTROL, Reception(raw, 0, 0, 0, -9 if deaf else 15, 0), 8)
    start = a.when
    poll = a.due(start)
    assert read_poll(a, poll).count == 1
    end = start+poll.duration
    a.sent(poll, end)
    assert a.when == pytest.approx(end+.9+1+.61+27+.7)
    status = f.Control(2, number=a.number, needs=(0,)*8, gap=0).pack()
    answer = a.short(NARROW, status, a.seed)
    off = end+.9+answer.duration
    assert a.due(off-.01) is None
    a.heard(NARROW, Reception(answer.payloads[0], 0, 0, 0, 10, a.seed), off)
    assert ("peer_idle",) in a.events and a.when == pytest.approx(off+3)


def test_short_round_reserves_datac16_status():
    a, b = contact(2300, 20, 6)
    poll = transfer(a, b, a.when)
    assert a.when == pytest.approx(1+poll.duration+.9+1+.61+3.74+.7)


def test_a_caller_answered_on_tones_takes_short_answers():
    a, b = pair(500)
    b.heard(NARROW, Reception(a.short(NARROW, a.request).payloads[0], 0, 0, 0, 13, 0), 27)
    assert b.deaf
    a.heard(NARROW, Reception(b.answer.payloads[0], 0, 0, 0, 13, 0), 55)
    assert a.state == "linked" and a.peer_deaf and not a.deaf


@pytest.mark.parametrize("db,deaf", [(13, False), (-9, True)])
def test_a_clear_frame_on_tones_ends_a_deaf_spell(db, deaf):
    a, b = contact(500, -9, 0)
    a.deaf, a.number, b.number = True, 0, 0
    status = b.short(NARROW, b.control().pack(), a.seed).payloads[0]
    a.heard(NARROW, Reception(status, 0, 0, 0, db, a.seed), 100)
    assert a.last == 100 and a.deaf == deaf


def test_the_part_of_a_block_that_arrived_counts():
    a, b = contact(500, 10, 4)
    a.tx.queue.extend(b"The "*1500)
    a.count = 1
    assert a.tx.left == 6000
    transfer(a, b, 1)
    transfer(b, a, b.when)
    assert a.pending == 6000 and 0 < 6000-a.tx.left < 300


def test_hanging_up_closes_the_link_though_the_peer_never_reads_our_last_bytes():
    a, b = pair(500)
    transfer(a, b, 0.)
    transfer(b, a, b.when)
    a.tx.queue.extend(b"FQ\r")
    a.close()
    deaf_to_data = lambda burst: () if burst.name == CONTROL else range(9)
    end = 0.
    while end < 60:
        caller = a.when <= b.when
        tx, rx = (a, b) if caller else (b, a)
        end = tx.when
        transfer(tx, rx, end, drop=deaf_to_data if caller else ())
    assert a.state == "linked" and a.pending == 3
    a.hang_up(end)
    if b.when < a.when:
        transfer(b, a, b.when)
    assert a.when >= end
    assert transfer(a, b, a.when).payloads == (f.disconnect(42, 10),)
    assert transfer(b, a, b.when).pattern
    assert not a.active and not b.active
    assert ("over", True, 3) in a.events or ("over", False, 3) in a.events


@pytest.mark.parametrize("fade,elapsed", [
    ("clear", 13.72), ("data", 15.67), ("answer", 15.67), ("disconnect", 25.32),
    ("stop", 15.67), ("stop_during_tx", 13.72),
])
def test_mail_sign_off(fade, elapsed, monkeypatch):
    from types import SimpleNamespace

    from hfmodem.osprey.station_runtime import MercuryRuntime
    from hfmodem.station import mail_call
    from hfmodem.winlink import B2FSession, compose

    a, b = contact(500, 11, 5)
    a.number = b.number = 6
    a.confirmed, a.peer_level, a.want = 5, 11, 0
    a.tx.next = b.rx.base = a.rx.base = b.tx.next = 2
    a.tx.confirmed = 310
    a.events.clear()
    b.grant, b.turn = 0, True
    b.tx.queue.extend(b"FF\r")
    b.place(0)
    transfer(b, a, 0, 17)
    start = now = b.muted
    contact_stub = SimpleNamespace(release_if=lambda *args, **kwargs: None)
    runtime = MercuryRuntime(None, contact=contact_stub, waves=WAVES)
    runtime.state = a
    modem = runtime.attach()
    message = compose("N0CALL", "W1AW", "report", b"text", mid="OWN000000001")
    session = B2FSession("N0CALL", target="W1AW", outbox=[message])
    session.start()
    session.feed(b"[RMS-1.0-B2FHM$]\rW1AW>\r")
    session.feed(b"FS Y\r")
    call = mail_call.MailCall(modem, session, "mercury")
    modem.start(call)
    call.connected = True
    runtime._publish()
    assert session.proposals[0].confirmed and a.tx.queue == b"FQ\r"
    turns = []
    losses = iter((8, 11))

    def steps():
        while True:
            sender, receiver = (a, b) if a.when < b.when else (b, a)
            at = sender.when
            assert at-start < 180
            burst = sender.due(at)
            if sender is a:
                runtime._turn(burst)
                turns.append((at-start, burst.name, bool(burst.seed)))
            yield at
            for deadline in (2, 60, 96):
                if at < start+deadline < at+burst.duration:
                    yield start+deadline
            lost = (sender is a and burst.source is not None and fade in ("data", "stop")
                    or sender is b and not burst.pattern and fade == "answer"
                    or sender is a and not burst.seed and fade == "disconnect" and len(turns) == 2)
            deliver(sender, receiver, burst, at, 11, range(16) if lost else (), None)
            if sender is a and burst.seed and burst.name == CONTROL and fade in ("data", "stop"):
                poll = read_poll(a, burst)
                if poll.kind == 1:
                    reply = f.Control(number=poll.number, snr=11, loss=next(losses), base=2, more=True,
                                      highest=2, hint=True, waiting=1)
                    b.answer = b.short(CONTROL, reply.pack(), b.seed)
                else:
                    b.answer = b.short("PSKC", f.Control(2, number=poll.number, snr=11).pack(), b.seed)
            yield at+burst.duration

    clock = steps()

    def advance(seconds):
        nonlocal now
        now = next(clock)
        runtime._position = round(now*48000)
        runtime._publish()

    monkeypatch.setattr(mail_call, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    stop = {"stop": 96, "stop_during_tx": 2}.get(fade, np.inf)
    mail_call.close(SimpleNamespace(active=False), call, lambda: now-start >= stop, 30)
    assert call.down and call.orderly
    assert call.concluded == (fade in ("clear", "disconnect", "stop_during_tx"))
    assert now-start == pytest.approx(elapsed, abs=.01), turns
    assert [name for _, name, data in turns if data] == ["QAM16N1"]
    assert turns[1][0] == pytest.approx(8.04 if call.concluded else 9.99)


@pytest.mark.parametrize("reply", [False, True])
def test_hang_up_during_tones_keeps_the_data_answer_slot(reply):
    a, b = contact(500, 11, 5)
    a.grant = 0
    a.tx.queue.extend(b"final")
    a.close()
    at = a.when
    burst = a.due(at)
    assert burst.name == NARROW
    a.hang_up(at+15)
    deliver(a, b, burst, at, 11, (), None)
    deadline = a.muted+.9+4.5+.61+MODES[CONTROL].air+.7
    assert a.when == pytest.approx(deadline)
    assert a.state == "linked"
    if reply:
        transfer(b, a, b.when, 11)
        assert not a.pending and a.when == pytest.approx(b.muted+.5)
    assert a.due(a.when-.01) is None
    assert transfer(a, b, a.when).payloads == (f.disconnect(42, 11),)


@pytest.mark.parametrize("size,expected", [(3, "DATAC3"), (800, "DATAN1")])
@pytest.mark.parametrize("grant", [0, 5])
def test_lost_round_uses_a_sturdier_announced_format(size, expected, grant):
    a, b = contact(500, 11, 5)
    a.confirmed = 5
    body = bytes(range(200))*4
    a.tx.queue.extend(body[:size])
    assert transfer(a, b, a.when, drop=(0,)).name == "QAM16N1"
    question = read_poll(a, transfer(a, b, a.when))
    b.answer = bare(b, question, rung=grant, count=int(bool(grant)))
    transfer(b, a, b.when)
    changed = transfer(a, b, a.when)
    assert changed.name == expected and changed.control.name == CONTROL
    report = read_poll(a, changed.control)
    assert (a.ladder[report.own_rung], report.own_count) == (expected, 1)
    assert changed.duration < a.limit
    if size == 3:
        assert ("data_received", body[:size]) in b.events
        transfer(b, a, b.when)
        assert not a.pending
    else:
        assert b.rx.window[0].have


@pytest.mark.parametrize("limit", [9, 30])
def test_short_repairs_follow_the_loss_reports(limit):
    a, b = contact(500, 11, 5)
    a.limit = limit
    a.tx.queue.extend(b"end")
    for loss, expected in ((8, "QAM16N1"), (11, "DATAC3")):
        missed = transfer(a, b, a.when, drop=range(2))
        assert missed.name == expected and missed.duration <= a.limit
        question = read_poll(a, transfer(a, b, a.when))
        assert question.kind == 1
        b.answer = bare(b, question, loss, more=True, waiting=1)
        transfer(b, a, b.when)
    burst = transfer(a, b, a.when)
    assert burst.name == CONTROL
    transfer(b, a, b.when)
    recovery = transfer(a, b, a.when)
    assert recovery.name == "DATAC15" and recovery.duration <= a.limit
    assert ("data_received", b"end") in b.events


def test_a_short_granted_frame_costs_less_than_a_change_with_a_prefix():
    a, b = contact(500, 11, 4)
    a.peer_level = 11
    a.tx.queue.extend(b"end")
    assert transfer(a, b, a.when).name == "DATAN1"
    assert ("data_received", b"end") in b.events


@pytest.mark.parametrize("drop,expected", [((), "QAM16N1"), ((0,), "DATAN1")])
def test_a_partial_receipt_steps_down_only_when_pieces_went_missing(drop, expected):
    a, b = contact(500, 11, 5)
    a.tx.queue.extend(bytes(1200))
    a.count = b.length = 2
    sent = transfer(a, b, a.when, drop=drop)
    assert len(sent.payloads) == 2
    b.answer = bare(b, a, rung=5, count=1)
    transfer(b, a, b.when)
    assert a.pending and transfer(a, b, a.when).name == expected


def test_peer_sign_off_gets_its_receipt_before_disconnect():
    a, b = contact(500, 11, 5)
    b.tx.queue.extend(b"FQ\r")
    transfer(a, b, a.when)
    transfer(b, a, b.when)
    assert ("data_received", b"FQ\r") in a.events
    a.close(sign_off=True)
    receipt = read_poll(a, transfer(a, b, a.when))
    assert receipt.kind == 3 and not b.pending
    assert a.when == pytest.approx(a.muted+.7)
    assert transfer(a, b, a.when).payloads == (f.disconnect(42, 10),)
