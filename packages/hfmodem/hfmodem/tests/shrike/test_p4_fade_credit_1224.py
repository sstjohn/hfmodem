# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from itertools import count
from types import SimpleNamespace

import pytest

from hfmodem.shrike import arq, p4frame
from hfmodem.shrike.p4host import P4Host, P4Outbox
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import LONG_BYTES, P4Turn, Proposal, State
from hfmodem.shrike.staged_p4 import GatewayTurn
from hfmodem.tests.shrike.test_p4_body_credit_turns_1222 import packet
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import carried, lost
from hfmodem.tests.shrike.test_p4turn import FS, IO, word


def station(caller):
    queue = arq.PactorArq(IO())
    queue.state = arq.State.CONNECTED
    turn = (P4Turn if caller else GatewayTurn)(
        P4Outbox(queue), P4Host(), data='long', breakin='stock', managed_application=True)
    turn._opening = turn._opening_source = False
    return turn


def granted(caller, text):
    sender, peer = station(caller), station(not caller)
    sender.outbox.arq.on_host_data(text)
    sender._body(0, 0x40, State.IRS_BREAKIN)
    request = sender.keyed()
    peer._next = Proposal(Kind.WORD, round(.925 * FS), word='V27', state=State.IRS_ANSWER)
    grant = peer.keyed()
    sender._begin_data_turn(round(1.25 * FS), grant_word=grant.word, offered_body=request)
    received = bytearray()
    peer.adapter.host = SimpleNamespace(deliver=received.extend, supervisor=lambda *args: None)
    return sender, peer, received


def read(p):
    at = p.stream_sample
    frame = None
    if p.kind != Kind.SHORT:
        width = LONG_BYTES[p.level] if p.kind == Kind.LONG else 22
        field = p4frame.encode_field(p.payload.ljust(width, b'\x1e'), p4frame.Status.from_byte(p.status))
        frame = p4frame.decode_field(field, data_bytes=width)
    obs = Observation(p.kind, FS, 0, at, at, .758 if frame is None else 3.3, 0., .99,
                      frame=frame, value=p.value, header=p.header, placed=True)
    return RegisteredObservation(obs, Registered.NEW)


def exchange(caller, text, fade):
    sender, peer, received = granted(caller, text)
    ledger = sender.outbox.arq.payload_ledger
    packets, bursts = [], count()
    for _ in range(40):
        p = sender.keyed()
        assert ledger.confirmed <= len(received)
        packets.append(p)
        at = p.stream_sample + round(peer.t[p.kind] * FS)
        if next(bursts) not in fade:
            peer.observe(read(p), now=p.stream_sample)
        if peer.decide(at - peer.lead) is None:
            peer.silence(at - peer.lead, answer_due=at)
        if peer._next is not None:
            reply = peer.keyed()
            assert reply.stream_sample == at, (p, reply)
            if next(bursts) not in fade:
                if reply.kind == Kind.WORD:
                    reg = word(reply.word, at, responds_to=p.stream_sample)
                else:
                    assert reply.kind == Kind.BODY
                    reg = replace(packet(reply.kind, at, reply.payload, reply.status),
                                  responds_to=p.stream_sample)
                sender.observe(reg, now=at + round(reg.observation.duration_s * FS))
        assert text.startswith(received)
        assert ledger.confirmed <= len(received), (fade, p)
        if ledger.confirmed == len(text):
            assert received == text
            return packets
        due = sender._own_slot()
        if sender.decide(due - sender.lead) is None:
            sender.silence(due - sender.lead)
        assert sender._next.stream_sample == due
    pytest.fail(f'undelivered text after {packets}')


@pytest.mark.parametrize('caller', [True, False])
@pytest.mark.parametrize('value', [
    pytest.param(5, id='ws8eoc-1125-1347'),
    pytest.param(45, id='ve3kpg-40-1213-1633'),
    pytest.param(60, id='k4msu-80-1211-0557'),
])
def test_six_silent_short_copies(caller, value):
    sender = station(caller)
    sender.ladder = (value,)
    sender._short(0, 0)
    copies = [sender.keyed()]
    for _ in range(5):
        sender.silence(sender._own_slot() - sender.lead)
        copies.append(sender.keyed())
    assert [(p.stream_sample, p.kind, p.value, p.header, p.repeat) for p in copies] == [
        (i * round(1.25 * FS), Kind.SHORT, value, header, i > 0)
        for i, header in enumerate('ABBBBB')]


@pytest.mark.parametrize('caller', [True, False])
@pytest.mark.parametrize('size', [3, 22, 23, 200])
def test_lost_take_of_v13_keeps_all_six_retries_on_b(caller, size):
    text = bytes(65 + i % 26 for i in range(size))
    packets = exchange(caller, text, range(1, 13))
    assert [(p.value, p.header) for p in packets[:7]] == [(13, 'A')] + [(13, 'B')] * 6
    assert packets[7].value == 60
    assert (packets[8].kind, packets[8].status & 3) == (Kind.LONG, 2)


@pytest.mark.parametrize('caller', [True, False])
@pytest.mark.parametrize('length', range(1, 13))
@pytest.mark.parametrize('size', [3, 22, 23, 200])
def test_fade_at_each_burst(caller, length, size):
    text = bytes(65 + i % 26 for i in range(size))
    clean = exchange(caller, text, ())
    for start in range(2 * len(clean)):
        exchange(caller, text, range(start, start + length))


def answer(sender, name, **changes):
    p = sender.last
    at = p.stream_sample + round(sender.t[p.kind] * FS)
    reg = word(name, at, responds_to=p.stream_sample)
    reg = replace(reg, observation=replace(reg.observation, **changes))
    sender.observe(reg, now=at + round(.25 * FS))
    return reg


@pytest.mark.parametrize('damage', [dict(weak=True), dict(provisional=True), dict(unexpected=True)])
def test_damaged_or_old_word_keeps_v13_on_b(damage):
    sender, _, _ = granted(True, b'abc')
    first = sender.keyed()
    sender.silence(sender._own_slot() - sender.lead)
    assert sender.keyed().header == 'B'
    late = first.stream_sample + round(.925 * FS)
    sender.observe(word('V27', late, responds_to=first.stream_sample), now=sender.last.stream_sample)
    answer(sender, 'V27', **damage)
    sender.silence(sender._own_slot() - sender.lead)
    assert (sender.keyed().value, sender.last.header) == (13, 'B')


@pytest.mark.parametrize('name', ['V27', 'Z27'])
def test_only_the_current_repeat_answer_walks_v13_down(name):
    sender, _, _ = granted(True, b'abc')
    copies = [sender.keyed()]
    for _ in range(3):
        sender.silence(sender._own_slot() - sender.lead)
        copies.append(sender.keyed())
    assert [p.header for p in copies] == list('ABBB')
    third, fourth = copies[2:]
    late = third.stream_sample + round(.925 * FS)
    sender.observe(word(name, late, responds_to=third.stream_sample), now=fourth.stream_sample)
    sender.silence(sender._own_slot() - sender.lead)
    assert (sender.keyed().value, sender.last.header) == (13, 'B')
    answer(sender, name)
    assert (sender.keyed().value, sender.last.header) == (49, 'A')


def test_heard_v27_on_every_copy_reaches_the_chirp():
    sender, _, _ = granted(True, b'abc')
    for value in (13, 49, 53):
        for header in 'AB':
            assert (sender.keyed().value, sender.last.header) == (value, header)
            answer(sender, 'V27')
    p = sender.keyed()
    assert (p.kind, p.status & 3, p.payload) == (Kind.CHIRP, 1, b'abc')
    answer(sender, 'X27')
    assert sender.outbox.arq.payload_ledger.confirmed == 3


@pytest.mark.parametrize('placed', [False, True])
def test_late_take_of_second_v13_advances_once(placed):
    sender, _, _ = granted(True, b'abc')
    sender.keyed()
    answer(sender, 'V27')
    second = sender.keyed()
    at = second.stream_sample + round(.925 * FS)
    if placed:
        head = answer(sender, 'V27', provisional=True, placed=True, symbols_read=20)
    else:
        sender.silence(sender._own_slot() - sender.lead)
    third = sender.keyed()
    assert (third.value, third.header) == ((49, 'A') if placed else (13, 'B'))
    take = word('X27', at, responds_to=second.stream_sample)
    if placed:
        take = replace(take, outcome=Registered.CONTRADICTED, replaced=head.observation,
                       answered=third.stream_sample)
    sender.observe(take, now=third.stream_sample + FS // 25)
    assert sender.keyed().value == 60
    answer(sender, 'U27')
    p = sender.keyed()
    assert (p.kind, p.level, p.status & 3) == (Kind.LONG, 3, 2)
    assert not sender.outbox.arq.payload_ledger.confirmed


@pytest.mark.parametrize('policy', ['repeat', 'ack'])
@pytest.mark.parametrize('provisional', [False, True])
def test_held_u27_still_waits_for_the_announced_long(policy, provisional):
    sender, _, _ = granted(True, b'abc')
    sender.iss_u27 = policy
    sender.keyed()
    answer(sender, 'X27')
    assert sender.keyed().value == 60
    answer(sender, 'U27', provisional=provisional, placed=True, symbols_read=20)
    first = sender.keyed()
    answer(sender, 'U27')
    assert sender.outbox.arq.payload_ledger.confirmed == 0
    repeat = sender.keyed()
    assert repeat.repeat and (repeat.status, repeat.payload) == (first.status, b'abc')
    answer(sender, 'X27')
    assert sender.outbox.arq.payload_ledger.confirmed == 3


def test_duplicate_read_does_not_take_data():
    sender, _, _ = granted(True, b'abc')
    sender.keyed()
    answer(sender, 'X27')
    sender.keyed()
    answer(sender, 'U27')
    p = sender.keyed()
    sender.observe(word('X27', p.stream_sample + round(sender.t[p.kind] * FS),
                        outcome=Registered.DUPLICATE, responds_to=p.stream_sample))
    assert sender.outbox.arq.payload_ledger.confirmed == 0


def test_an_old_word_cannot_take_identical_bytes_after_counter_wrap():
    sender = station(True)
    sender.outbox.arq.on_host_data(b'a' * (7 * LONG_BYTES[3]))
    sender._first_data, sender._heard = False, 'V27'
    sender._data(FS)
    for name in ('X27', 'V27', 'X27', 'V27'):
        p = sender.keyed()
        reg = answer(sender, name)
        if p.status & 3 == 1:
            old, delayed = p, reg
    predecessor = sender.keyed()
    partial = answer(sender, 'X27', provisional=True)
    current = sender.keyed()
    assert (current.status, current.payload) == (old.status, old.payload)
    sender.observe(replace(partial, outcome=Registered.EXPIRED, replaced=partial.observation,
                           answered=current.stream_sample), now=current.stream_sample)
    ledger = sender.outbox.arq.payload_ledger
    assert ledger.confirmed == 4 * len(predecessor.payload)
    sender.observe(replace(delayed, outcome=Registered.EXTENDED), now=current.stream_sample)
    assert ledger.confirmed == 4 * len(predecessor.payload)
    answer(sender, 'V27')
    assert ledger.confirmed == 6 * len(predecessor.payload)


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.CHIRP])
def test_data_numbered_like_a_taken_short(kind):
    sender, peer, received = granted(True, b'abc')
    peer.observe(read(sender.keyed()))
    assert peer.keyed().word == 'X27'
    for at in (2.5, 6.25):
        p = Proposal(kind, round(at * FS), status=0x61, payload=b'abc', level=2)
        peer.observe(read(p))
        assert peer.decide(p.stream_sample + round(peer.t[kind] * FS) - peer.lead)
        assert received == b'abc'
        assert peer.keyed().word == 'V27'


def test_live_fade_from_first_x27_through_six_retries(tmp_path):
    _, caller = carried(tmp_path, ({n: lost for n in range(8, 14)}, {n: lost for n in range(7, 13)}))
    # The sixth caller burst is v13/A. The first long follows seven v13s and v60.
    assert caller[13] - caller[5] == 8 * round(1.25 * FS)
