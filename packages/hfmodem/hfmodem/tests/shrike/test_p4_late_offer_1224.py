# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hfmodem.shrike.arq import State as LinkState
from hfmodem.shrike.p4observation import Registered
from hfmodem.shrike.p4turn import CYCLE, Kind, Proposal, State
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_fade_credit_1224 import read, station
from hfmodem.tests.shrike.test_p4_self_pair_1215 import P4Pair
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, short, word


@pytest.mark.parametrize('queued, times', [
    (None, (6453067, 6633013, 6813015, 6993088, 7173018, 7353087, 7533067, 7713098,
            7893067, 8073027, 8253067, 8433023, 8613023, 8793022, 8973067)),
    ((136, b'return text'), (6453067, 6633013, 6813014, 6993089, 7173019, 7353087, 7533087,
                            7713098, 7893098, 8073026, 8253026, 8433022, 8613023, 8793023, 8973023)),
])
def test_0511_empty_longs(queued, times):
    probe = flights.replay('k4spb', queued=queued, p4_breakin='stock',
                           p4_answer_offset=.925, p4_long_answer_offset=3.425)
    assert [(e['at'], e['kind'], e['word'], e['status']) for e in flights.keyed(probe, 134)] == [
        (at, Kind.BODY, None, 0x40) for at in times]
    assert not [e for e in probe.link_events if e['event'] == 'Refused']


def test_0538_silent_normal_and_peer_ladders(monkeypatch):
    monkeypatch.setitem(flights.CAPTURES, '0538',
                        'onair-20261220T053855045757Z-4e41a16d-a013-4ef0-843f-881574fd2efa')
    probe = flights.replay('0538', p4_breakin='stock',
                           p4_answer_offset=.925, p4_long_answer_offset=3.425)

    def key(e):
        if e['word']:
            return e['word']
        if e['kind'] == Kind.SHORT:
            return f"v{e['value']}/{e['header']}"
        return f"{e['kind']}/0x{e['status']:02x}/{e['header']}"

    assert not [e for e in probe.link_events if e['event'] == 'Refused']
    expected = [
        # The peer's W27 is held through the third copy, so v8 follows it.
        (1801978, 'v8/A'), (1861978, 'v8/B'), (1921978, 'v59/A'), (1981978, 'v58/A'),
        (2041978, 'v58/B'), (2101978, 'long/0x40/new'), (2281978, 'long/0x41/new'),
        (2461978, 'long/0x41/rq'), (2670758, 'V27'), (2730760, 'X27'), (2790767, 'U27'),
        (2970719, 'X27'), (3150764, 'T27'), (3330764, 'body/0x40/A'), (3419573, 'body/0x00/A'),
        (3479573, 'normal/0x01/A'), (3539573, 'normal/0x01/B'), (3599573, 'normal/0x01/B'),
        (3659573, 'v8/A'), (3719573, 'v8/B'), (3779573, 'v59/A'), (3839573, 'v58/A'),
        (3899573, 'v58/B'), (3959573, 'long/0x00/new'), (4139573, 'long/0x61/new'),
        (4319573, 'long/0x62/new'), (4499573, 'long/0x63/new'), (4679573, 'long/0x60/new'),
        (4859573, 'long/0x61/new'), (5039573, 'long/0x62/new'), (5219573, 'long/0x63/new'),
        (5399573, 'long/0x40/new'), (5608382, 'V27'), (5668379, 'X27'), (5728377, 'U27'),
        (5908379, 'body/0x40/A'), (5997180, 'V27'), (6057182, 'X27'), (6117180, 'U27'),
        (6297182, 'X27'), (6477182, 'body/0x40/A'), (6565982, 'V27'), (6625980, 'X27'),
        (6685985, 'T27'), (6745985, 'X27'), (6805985, 'T27'), (6866002, 'body/0x40/A'),
        (6926002, 'body/0x40/A'), (7014783, 'V27'), (7074786, 'X27'), (7134786, 'V27'),
        (7194784, 'T27'), (7254782, 'X27'), (7314780, 'T27'), (7374782, 'X27'), (7434782, 'T27'),
        (7494805, 'body/0x40/A'), (7583592, 'V27'), (7643589, 'X27'), (7703587, 'V27'),
        (7763585, 'T27'), (7823587, 'X27'), (7883585, 'T27'), (7943588, 'X27'), (8003590, 'T27'),
        (8063607, 'body/0x40/A'), (8152380, 'V27'), (8212390, 'X27'), (8272392, 'V27'),
        (8332390, 'T27'), (8392388, 'X27'), (8452390, 'T27'), (8512392, 'X27'), (8572392, 'T27'),
        (8632409, 'body/0x40/A'), (8721190, 'V27'), (8781187, 'X27'), (8841187, 'V27'),
        (8901189, 'T27'), (8961196, 'X27'), (9021194, 'T27'), (9081194, 'X27'), (9141194, 'T27'),
        (9201211, 'body/0x40/A'), (9289985, 'V27'), (9349980, 'X27'), (9409980, 'X27'),
        (9469980, 'X27'), (9529977, 'X27'), (9589977, 'X27'), (9649977, 'X27'), (9710007, 'X27'),
        (9770007, 'X27'), (9830007, 'X27'), (9889992, 'X27'), (9949992, 'X27'), (10009992, 'X27'),
        (10069992, 'X27'), (10130012, 'X27'), (10190000, 'X27'), (10249993, 'X27'),
        (10309991, 'X27'),
    ]
    keyed = flights.keyed(probe, 37.54)
    assert [key(e) for e in keyed] == [k for _, k in expected]
    assert max(abs(e['at'] - at) for e, (at, _) in zip(keyed, expected)) <= FS // 1000


def receiver(caller, register='X27'):
    turn = station(caller)
    turn._next = Proposal(Kind.WORD, FS, word=register, state=State.IRS_ANSWER)
    turn.keyed()
    received = bytearray()
    turn.adapter.host = SimpleNamespace(deliver=received.extend, supervisor=lambda *args: None)
    return turn, received


def answer(turn, due, staged):
    if staged:
        turn.arm(due)
    elif turn.decide(due - turn.lead) is None:
        turn.silence(due - turn.lead, answer_due=due)
    key = turn.keyed()
    assert key.stream_sample == due
    return key


def late(turn, p, staged, lost=False):
    reg = (read(p) if p.kind in (Kind.LONG, Kind.CHIRP)
           else ack_frame(p.stream_sample, p.payload, p.status, p.kind, p.header))
    obs = reg.observation
    due = p.stream_sample + round(turn.t[p.kind] * FS)
    if not lost:
        turn.observe(replace(reg, observation=replace(obs, frame=None, placed=True)), now=p.stream_sample)
    key = answer(turn, due, staged)
    if not lost:
        turn.observe(replace(reg, observation=replace(obs, late_decode=True),
                             outcome=Registered.ENRICHED), now=due + 1)
    return key


@pytest.mark.parametrize('staged', [False, True])
@pytest.mark.parametrize('caller', [False, True])
@pytest.mark.parametrize('kind', [Kind.BODY, Kind.NORMAL, Kind.LONG, Kind.CHIRP])
def test_repeated_empty_offer(staged, caller, kind):
    peer, received = receiver(caller)
    p = Proposal(kind, 2 * FS, status=0x41, level=3)
    first = late(peer, p, staged)
    assert first.word == 'X27'
    copy = replace(p, stream_sample=p.stream_sample + round(CYCLE[kind] * FS), header='B')
    key = late(peer, copy, staged)
    assert (key.kind, key.status, key.payload) == (Kind.BODY, 0x40, b'')
    assert not received


@pytest.mark.parametrize('staged', [False, True])
def test_unread_text_behind_request_holds_word_until_read(staged):
    peer, received = receiver(True)
    offer = Proposal(Kind.LONG, 2 * FS, status=0x42, level=3)
    peer.observe(read(offer), now=offer.stream_sample)
    key = answer(peer, offer.stream_sample + round(peer.t[Kind.LONG] * FS), staged)
    assert (key.kind, key.status) == (Kind.BODY, 0x40)
    cycle = round(CYCLE[Kind.LONG] * FS)
    fresh = replace(offer, stream_sample=offer.stream_sample + cycle,
                    status=0x43, payload=b'new text')
    key = late(peer, fresh, staged)
    assert (key.kind, key.word) == (Kind.WORD, 'X27')
    assert received == fresh.payload
    key = late(peer, replace(fresh, stream_sample=fresh.stream_sample + cycle), staged)
    assert (key.kind, key.status) == (Kind.BODY, 0x40)
    assert received == fresh.payload


@pytest.mark.parametrize('staged', [False, True])
def test_late_copy_of_granted_body_does_not_request_on_next_idle_short(staged):
    peer = station(True)
    at = 2 * FS
    cycle = round(CYCLE[Kind.BODY] * FS)
    frame = ack_frame(at, b'', 0x40, Kind.BODY).observation.frame
    peer._answer_peer_request(at + round(.925 * FS), at)
    peer._next = replace(peer._next, ack_identity=(0x40, frame.data))
    assert peer.keyed().word == 'V27'
    assert late(peer, Proposal(Kind.BODY, at + cycle, status=0x40), staged).word == 'V27'
    for i, value in enumerate((45, 44, 11), 2):
        onset = at + i * cycle
        peer.observe(short(onset, value), now=onset)
        key = answer(peer, onset + round(.925 * FS), staged)
        assert key.kind == Kind.WORD
    assert key.word == 'X27'


def exchange(caller, staged, first, loss=None, *, taken=False):
    sender = station(caller)
    register = 'V27' if taken else 'X27'
    peer, received = receiver(not caller, register)
    queue = sender.outbox.arq
    sender._first_data = False
    sender._heard = register
    sender.state = State.ISS_DATA
    if first:
        queue.on_host_data(first)
    sender._data(2 * FS, kind=Kind.LONG)
    follow = b'next text'
    bursts = []
    for i in range(20):
        p = sender.keyed()
        bursts.append(p)
        if not i:
            queue.on_host_data(follow)
        missing = loss == len(bursts) - 1
        if taken and not missing and peer.last.word == 'V27' and p.payload == first:
            # A taking X27 to a read offer leaves the sender free to use
            # the very next long for bytes queued behind the offer.
            assert p.kind == Kind.LONG and p.payload == first
            peer.observe(read(p), now=p.stream_sample)
            due = p.stream_sample + round(peer.t[p.kind] * FS)
            peer.decide(due - peer.lead)
            peer._next = peer._held_answer.answer
            key = peer.keyed()
            assert key.stream_sample == due and key.word == 'X27'
        elif p.kind == Kind.LONG:
            before = bytes(received)
            key = late(peer, p, staged, lost=missing)
            if p.payload == follow and before == first:
                assert key.kind == Kind.WORD
            if p.payload == follow and before == first + follow:
                if bursts[-2].kind == Kind.BODY:
                    assert loss == len(bursts) - 2 and key.kind == Kind.WORD
                else:
                    assert (key.kind, key.status) == (Kind.BODY, 0x40)
        elif missing and p.kind == Kind.BODY:
            # A missed counter has no answer on the counter's clock.
            due = sender._own_slot()
            if sender.decide(due - sender.lead) is None:
                sender.silence(due - sender.lead)
            continue
        else:
            if not missing:
                reg = (read(p) if p.kind == Kind.SHORT else
                       replace(ack_frame(p.stream_sample, p.payload, p.status, Kind.BODY),
                               responds_to=peer.last.stream_sample))
                peer.observe(reg)
            key = answer(peer, p.stream_sample + round(peer.t[p.kind] * FS), staged)
        bursts.append(key)
        if key.kind == Kind.BODY and p.payload == first:
            assert key.status == 0x40 and received == first and queue.tx_acked_bytes == 0
        elif key.kind == Kind.BODY and p.kind == Kind.LONG:
            assert p.payload and received == first + follow
        if loss != len(bursts) - 1:
            at = key.stream_sample
            reg = (word(key.word, at, responds_to=p.stream_sample) if key.kind == Kind.WORD
                   else replace(ack_frame(at, key.payload, key.status, Kind.BODY),
                                responds_to=p.stream_sample))
            sender.observe(reg, now=at + round(reg.observation.duration_s * FS))
        assert queue.tx_acked_bytes <= len(received)
        assert (first + follow).startswith(received)
        if queue.tx_acked_bytes == len(first + follow):
            assert received == first + follow
            assert queue.tx_acked_bytes == len(received)
            assert not queue.payload_ledger.unconfirmed
            return bursts
        due = (key.stream_sample + round(sender.t[key.kind] * FS)
               if key.kind == Kind.BODY and loss != len(bursts) - 1 else sender._own_slot())
        if sender.decide(due - sender.lead) is None:
            sender.silence(due - sender.lead)
    pytest.fail(f'{loss=} {received=} after {[(k.kind, k.word or k.status) for k in bursts]}')


@pytest.mark.parametrize('staged', [False, True])
@pytest.mark.parametrize('caller', [False, True])
@pytest.mark.parametrize('taken, first', [(False, b'first'), (True, b'first'), (True, b'')])
def test_text_after_offer(staged, caller, taken, first):
    keys = exchange(caller, staged, first, taken=taken)
    assert len(keys) == (6 if taken else 14)
    for loss in range(len(keys)):
        exchange(caller, staged, first, loss, taken=taken)


@pytest.mark.parametrize('side', [0, 1])
def test_one_direction_always_late(side):
    pair = P4Pair(block=4800)
    pair.command(0, 'connect', pair.stations[1].ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == LinkState.CONNECTED and s.p4 for s in pair.stations))
    if side:
        pair.until(lambda: (0, 'P4 ROBUST SHORT v13/A') in pair.labels)
    turn = pair.stations[1-side].p4
    observe, keyed = turn.observe, turn.keyed
    waiting = []

    def delay(reg, *, now=None):
        obs = reg.observation
        if obs.frame is not None:
            waiting.append(reg)
            reg = replace(reg, observation=replace(obs, frame=None))
        observe(reg, now=now)

    def release(at=None):
        p = keyed(at)
        for reg in waiting:
            obs = replace(reg.observation, late_decode=True)
            observe(replace(reg, observation=obs, outcome=Registered.ENRICHED), now=p.stream_sample + 1)
        waiting.clear()
        return p

    turn.observe, turn.keyed = delay, release
    pair.command(side, 'data', bytes(33 + i % 86 for i in range(200)))
    pair.command(1-side, 'data', bytes(119 - i % 86 for i in range(200)))
    pair.until(lambda: all(s.flow().confirmed_original == 200 for s in pair.stations))
    assert pair.received == pair.sources[::-1]
