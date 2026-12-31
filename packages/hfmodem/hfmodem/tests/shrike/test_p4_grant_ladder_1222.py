# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""How a sending turn that starts with our counter body is answered."""
from dataclasses import replace
from functools import cache
import json

import numpy as np
import pytest

from hfmodem.shrike import p4waveforms
from hfmodem.shrike.arq import State as Link
from hfmodem.shrike.p4frame import Frame, Status
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_one_input
from hfmodem.tests.shrike.test_p4_self_pair_1215 import InteropP4Pair, P4Pair
from hfmodem.tests.shrike.test_p4_trial27_1217 import queue_wire
from hfmodem.tests.shrike.test_p4turn import FS, machine, word


@cache
def probe(flight):
    path = require_one_input(OPERATOR_DATA/'captures', f'onair-{flight}*/p4-probe.json')
    return json.loads(path.read_text())


def keyed(flight, at):
    found, = [e for e in probe(flight)['emissions'] if abs(e['audio_start']/FS-at) < .002]
    return bytes.fromhex(found['payload'])


def heard(flight, start, end):
    return [(h['word'], h['onset_sample']) for h in probe(flight)['heard']
            if h['kind'] == Kind.WORD and not h['provisional']
            and start*FS < h['onset_sample'] < end*FS]


def answer(turn, name, partial=False):
    target = turn.last
    offset = 3.425 if target.kind in (Kind.LONG, Kind.CHIRP) else .925
    at = target.stream_sample+round(offset*FS)

    def read(provisional, **registered):
        reg = word(name, at, partial=provisional, extent=None if provisional else .245,
                   responds_to=target.stream_sample, **registered)
        return replace(reg, observation=replace(reg.observation, word_span_supported=not provisional,
                                                symbols_read=20 if provisional else 27))

    early = read(partial)
    turn.observe(early, now=at+round((.215 if partial else .245)*FS))
    if turn._next is None:
        turn.silence(turn._own_slot()-turn.lead)
    following = turn.keyed()
    if partial:
        turn.observe(read(False, outcome=Registered.CONFIRMED, replaced=early.observation,
                          answered=following.stream_sample),
                     now=following.stream_sample+round(.020*FS))
    return following


def counter_turn(wire, at, before=None, **settings):
    turn, queue = machine(role='irs', data='long', normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425,
                          managed_application=True, **settings)
    queue_wire(queue, wire)
    turn._open_receive_epoch(round((at-5)*FS))
    # An earlier sending turn ended in X27.
    turn._plain_heard = 'X27'
    if before is not None:
        before(turn)
    turn._heard = 'Y27'
    turn._counter_body(round(at*FS))
    sent = turn.keyed()
    assert (sent.kind, sent.state, sent.purpose) == (Kind.BODY, State.IRS_BREAKIN, 'counter-body')
    return turn, queue


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('flight, body_at, reply_at, hold', [
    # Both sessions ended in "Login failed": the ;PR: reply in the c1 short
    # was credited by the X27 six cycles after the first T27.
    ('20261213T190249', 35.035, 37.535, (35.9, 43.5)),
    ('20261215T153209', 61.290, 63.790, (62.1, 69.8)),
])
def test_x27_after_a_t27_hold_keeps_the_login_reply(flight, body_at, reply_at, hold, partial):
    assert [name for name, _ in heard(flight, *hold)][-2:] == ['T27', 'X27']
    greeting, reply = keyed(flight, body_at), keyed(flight, reply_at)
    assert reply.startswith(b'PR: ')
    turn, queue = counter_turn(greeting+reply, body_at)
    first = answer(turn, 'T27', partial)
    assert (first.kind, first.status & 3, first.payload) == (Kind.NORMAL, 1, reply)
    assert answer(turn, 'T27', partial).payload == reply
    refused = answer(turn, 'X27', partial)
    assert (refused.kind, refused.value) == (Kind.SHORT, 8)
    assert queue.tx_acked_bytes == len(greeting)
    assert turn.outbox.inflight+bytes(queue._outbuf) == reply


def test_v27_to_a_counter_body_keeps_its_bytes_after_an_earlier_descent():
    # VE3KPG-80 12-20: `FS ++` at 104.942, V27 at 105.868, then an empty
    # body and empty longs; the gateway never had the answer.
    flight = '20261220T054337'
    assert [w for w, _ in heard(flight, 105.8, 106)] == ['V27']
    reply = keyed(flight, 104.942)
    assert reply == b'FS ++\r'
    turn, queue = counter_turn(reply, 104.942, before=lambda turn: turn._take_form(Kind.CHIRP))
    for word_, value in (('V27', 13), ('X27', 60)):
        short = answer(turn, word_)
        assert (short.kind, short.value) == (Kind.SHORT, value)
        assert queue.tx_acked_bytes == 0
    long = answer(turn, 'U27')
    assert (long.kind, long.level, long.payload) == (Kind.LONG, 3, reply)
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('copies', [0, 3])
def test_v27_behind_v27_grants_a_first_data_body(copies, partial):
    # VE3KPG-40 12-15 15:43Z: nine copies of the body from 31.285, each
    # answered V27, so eight of those answers followed V27.
    flight = '20261215T154305'
    assert [w for w, _ in heard(flight, 31.5, 42.5)] == ['V27']*9
    greeting = keyed(flight, 31.285)
    turn, queue = counter_turn(greeting+b'more', 31.285)
    turn._heard = 'V27'
    for _ in range(copies):
        turn._retry_data(turn._own_slot())
        turn.keyed()
    short = answer(turn, 'V27', partial)
    assert (short.kind, short.value, short.header) == (Kind.SHORT, 13, 'A')
    assert queue.tx_acked_bytes == 0


def empty_counter(at):
    turn, queue = machine(role='irs', data='long', normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425, managed_application=True)
    turn._open_receive_epoch(FS)
    turn._next = Proposal(Kind.BODY, round(at*FS), status=0x40, state=State.ISS_GRANT)
    turn.keyed()
    return turn, queue


def hold(turn, name):
    """The next key under `name`, or under nothing heard."""
    target = turn.last
    long = target.kind in (Kind.LONG, Kind.CHIRP)
    due = turn._own_slot()
    if name is not None:
        at = target.stream_sample+round((3.425 if long else .925)*FS)
        reg = word(name, at, extent=.245, responds_to=target.stream_sample)
        turn.observe(reg, now=at+round(.245*FS))
    if turn._next is None:
        turn.silence(due-turn.lead)
    if turn._next is None:
        turn.decide(due-turn.lead)
    return turn.keyed()


def test_v27_to_any_copy_of_an_empty_counter_grants_the_idle_turn():
    # VE3KPG-80 12-20 06:03Z: the counter at 91.240 and four copies each drew
    # V27, its whole read landing behind the next copy.
    flight = '20261220T060352'
    copies = [round(e['audio_start']/FS, 2) for e in probe(flight)['emissions']
              if e.get('kind') == 'body' and 91*FS < e['audio_start'] < 96*FS]
    assert copies == [91.24, 92.49, 93.74, 94.99]
    answers = heard(flight, 92, 96)
    assert [w for w, _ in answers] == ['V27']*4
    turn, _ = empty_counter(91.240)
    first = turn.last
    turn._next = replace(first, stream_sample=turn._own_slot(), repeat=True)
    turn.keyed()
    late = word('V27', answers[0][1], extent=.245, responds_to=first.stream_sample)
    turn.observe(late, now=round(93.319*FS))
    short = turn.keyed()
    assert (short.kind, short.value, short.stream_sample) == (Kind.SHORT, 13, round(93.740*FS))


def test_an_empty_turn_stays_on_the_short_raster():
    # Stock idles 13, 12, 11, 10 and the 0x40 normal short (k0003 1483.060 to
    # 1488.061) and repeats that short (S2 5.610, 6.840).
    turn, _ = empty_counter(91.240)
    assert [hold(turn, 'V27').value for _ in range(2)] == [13]*2
    assert [hold(turn, name).value for name in ('X27', 'T27', 'X27')] == [12, 11, 10]
    offer = hold(turn, 'T27')
    assert (offer.kind, offer.status, offer.payload) == (Kind.NORMAL, 0x40, b'')
    for name in ['V27']*5+[None]*5:
        copy = hold(turn, name)
        assert (copy.kind, copy.status, copy.payload) == (Kind.NORMAL, 0x40, b'')
    assert turn.exhausted_hold is not None
    # Refused, it goes back to the idle short at its counter: VE3KPG-80 12-24
    # 06:18Z kept Z27 over 33 copies.
    back = hold(turn, 'Z27')
    assert (back.kind, back.value) == (Kind.SHORT, 14)


def test_an_empty_turn_nobody_takes_stays_on_its_short():
    # VE3KPG-80 12-20 06:04Z kept V27 under v13 and v49 from 97.490. The normal
    # keyed behind untaken shorts drew Z27 33 times on 12-24 06:18Z.
    turn, queue = empty_counter(91.240)
    assert [hold(turn, 'V27').value for _ in range(12)] == [13]*12
    # The form for queued bytes walks down as it does behind any short.
    queue.on_host_data(b'A'*300)
    keys = [hold(turn, 'V27') for _ in range(4)]
    assert [(p.kind, p.value) for p in keys] == [(Kind.SHORT, v) for v in (49, 49, 53, 53)]


def test_an_empty_long_nobody_takes_goes_back_to_the_offering_short():
    # VE3KPG-80 12-20 06:03Z walked 0x43 from SL4 to the chirp, 111.24-148.4.
    walked = [(e.get('kind'), e['status']) for e in probe('20261220T060352')['emissions']
              if 111*FS < e['audio_start'] < 145*FS]
    assert walked == [('long', 0x43)]*9+[('chirp', 0x43)]
    turn, queue = counter_turn(b'A'*100, 50.)
    for name in ('V27', 'X27', 'U27', 'X27', 'V27'):
        cut = answer(turn, name)
    assert (cut.kind, cut.level, cut.status, cut.payload) == (Kind.LONG, 3, 0x40, b'')
    assert queue.tx_acked_bytes == 100
    assert [hold(turn, 'V27').kind for _ in range(3)] == [Kind.LONG, Kind.LONG, Kind.NORMAL]
    assert turn.last.status == 0x40


def packet(kind, at, data, status, responds_to=None):
    seconds = {Kind.BODY: .796, Kind.NORMAL: .84, Kind.LONG: 3.28}[kind]
    return RegisteredObservation(
        Observation(kind, FS, 0, at, at, seconds, 0, .9, placed=True,
                    frame=Frame(data, Status.from_byte(status), 0)),
        Registered.NEW, responds_to=responds_to)


def ask(wire, kind=Kind.NORMAL, early=0):
    """Our key in the answer slot of an offer, `wire` queued."""
    turn, queue = machine(role='irs', data='long', normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425, managed_application=True)
    turn._opening = False
    turn._open_receive_epoch(FS)
    queue.on_host_data(wire)
    at = 50*FS
    due = at+round((3.425 if kind == Kind.LONG else .925)*FS)
    turn.observe(packet(kind, at, b'F> 12\r', 0x41), now=due-turn.lead-1)
    turn.decide(due-turn.lead-early)
    sent = turn.keyed()
    assert (sent.kind, sent.state, sent.stream_sample) == (Kind.BODY, State.IRS_BREAKIN, due)
    assert (sent.status, sent.payload) == (0x40, b'')
    return turn, queue


MANY = bytes(range(32, 122))*4


@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.LONG])
@pytest.mark.parametrize('early', [FS//1000, 1, -1, -FS//1000])
def test_an_onset_that_moves_under_a_millisecond_keeps_its_slot(kind, early):
    ask(MANY, kind, early)


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.LONG])
@pytest.mark.parametrize('size, opening', [(251, 13), (252, 61), (900, 61)])
def test_a_granted_turn_opens_with_v61_when_the_queue_is_long(size, opening, kind, partial):
    # k0003 1489.910 V27 -> 1490.237 v61 -> 1491.503 c1 long at SL3; the
    # turns with 123 bytes and less open with v13 (1462.187).
    wire = (MANY*3)[:size]
    turn, queue = ask(wire, kind)
    prepared = p4waveforms.reachable_keys(turn)
    first = answer(turn, 'V27', partial)
    assert (first.value, first.header) == (opening, 'A')
    assert p4waveforms.cache_key(Kind.SHORT, value=opening, header='A') in prepared
    if opening == 61:
        long = answer(turn, 'U27', partial)
        assert (long.kind, long.level, long.status & 3) == (Kind.LONG, 3, 1)
        assert long.payload == wire[:69] and long.stream_sample == first.stream_sample+round(1.25*FS)
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('wire', [MANY[:60], MANY])
def test_x27_read_whole_behind_a_keyed_short_credits_the_body_and_the_ladder_runs_on(wire):
    turn, queue = counter_turn(wire, 50.)
    asked = turn.last
    at = asked.stream_sample+round(.925*FS)
    early = word('V27', at, partial=True, responds_to=asked.stream_sample)
    turn.observe(early, now=at+round(.215*FS))
    short = turn.keyed()
    assert short.kind == Kind.SHORT
    turn.observe(word('X27', at, outcome=Registered.CONTRADICTED, replaced=early.observation,
                      answered=short.stream_sample, responds_to=asked.stream_sample, extent=.245),
                 now=short.stream_sample+round(.020*FS))
    assert queue.tx_acked_bytes == len(asked.payload)
    long = answer(turn, 'U27')
    while long.kind == Kind.SHORT:
        long = answer(turn, 'U27')
    assert (long.kind, long.level) == (Kind.LONG, 3)
    assert long.payload == wire[31:31+69]


@pytest.mark.parametrize('partial', [False, True])
def test_an_announced_chirp_goes_empty_when_nothing_is_queued(partial):
    # VE3KPG-80 12-20 06:03Z: v53 at 102.490, U27 at 103.415. The empty normals
    # from 103.740 drew no answer.
    turn, queue = machine(role='irs', data='long', normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425, managed_application=True)
    turn._open_receive_epoch(FS)
    turn._opening = turn._first_data = False
    turn.data_kind, turn.state = Kind.CHIRP, State.ISS_LADDER
    turn._turn_body = Proposal(Kind.BODY, round(96.240*FS), status=0x40, state=State.ISS_GRANT)
    turn._turn_values, turn.index = (53,), 0
    turn._heard = 'V27'
    turn._short(round(102.490*FS), 0)
    turn.keyed()
    fill = answer(turn, 'U27', partial)
    assert (fill.kind, fill.status, fill.payload) == (Kind.CHIRP, 0x41, b'')
    assert fill.stream_sample == round(103.740*FS)
    assert not queue.tx_acked_bytes


class Pair(InteropP4Pair):
    """A linked pair; `cut` buries all but the first 28% of a packet in noise,
    and `lost` silences one."""
    cut = lost = None

    def record(self, i, ack):
        n = len(self.transmissions[i])
        super().record(i, ack)
        for k, tx in enumerate(self.transmissions[i][n:], n):
            if self.cut == (i, round(tx.start_sample/FS, 1)):
                pcm = np.array(tx.pcm)
                clear = round(len(pcm)*.28)
                pcm[clear:] = pcm[clear:]*.35 + np.random.default_rng(3).normal(0, .3, len(pcm)-clear)
                self.transmissions[i][k] = replace(tx, pcm=np.frombuffer(pcm.tobytes()))
                self.cut = None
            elif self.lost == (i, round(tx.start_sample/FS, 1)):
                self.transmissions[i][k] = replace(tx, pcm=np.frombuffer(np.zeros(len(tx.pcm)).tobytes()))
                self.lost = None

    def link(self):
        self.command(0, 'connect', 'N1CALL')
        self.until(lambda: all(s.ptc.arq.state == Link.CONNECTED and s.p4 is not None
                               for s in self.stations))

    def exchange(self, *texts):
        for side, text in texts:
            self.command(side, 'data', text)
        self.until(self.delivered, 60)

    def delivered(self):
        return all(bytes(self.received[1-i]) == bytes(self.sources[i]) for i in (0, 1))


def test_two_stations_holding_bytes_do_not_trade_the_turn_without_end():
    # Row 44: a receiver holding bytes asks over v13, but not once it has given
    # up a turn that moved nothing.
    pair = Pair()
    pair.link()
    pair.exchange((0, MANY[:40]))
    pair.command(0, 'data', MANY[:50])
    pair.command(1, 'data', MANY[:70])
    # The ledger's receiver forgets a body still owed at the next empty request.
    super(P4Pair, pair).until(pair.delivered, 60)


def test_a_request_heard_only_at_its_head_is_answered_at_its_next_copy():
    # Timed from the long before it, our held V27 covered each later copy.
    pair = Pair()
    pair.link()
    pair.cut = 1, 24.2
    pair.exchange((0, MANY[:304]))
    pair.exchange((1, MANY[:40]))
    assert pair.cut is None


def test_a_request_whose_next_copy_is_lost_too_is_still_granted_on_its_raster():
    pair = Pair()
    pair.link()
    pair.exchange((0, MANY[:304]))
    pair.cut, pair.lost = (1, 24.2), (1, 27.9)
    pair.exchange((1, MANY[:40]))
    assert pair.cut is None and pair.lost is None


def test_k4msu_40m_grant_to_134_bytes_with_timely_words():
    # 12-30 57.824 V27, 60.324 X27, Z27 until 70.325 U27. Each
    # announcing short gets both headers before stepping down at c2.
    wire = MANY[:134]
    turn, queue = ask(wire)
    for reply, value, header in (
            ('V27', 13, 'A'), ('V27', 13, 'B'), ('X27', 60, 'A'),
            ('Z27', 60, 'B'), ('Z27', 48, 'A'), ('Z27', 48, 'B'), ('Z27', 52, 'A')):
        p = hold(turn, reply)
        assert (p.kind, p.value, p.header) == (Kind.SHORT, value, header)
        assert queue.tx_acked_bytes == 0

    # 70.650–126.900: a held word leaves the same bytes at the same counter.
    for i, (reply, copies) in enumerate((('U27', 5), ('X27', 3), ('V27', 2),
                                         ('X27', 1), ('V27', 1))):
        for _ in range(copies):
            p = hold(turn, reply)
            assert (p.kind, p.status & 3, p.payload) == (
                Kind.CHIRP, (2+i) % 4, wire[22*i:22*(i+1)])
            assert queue.tx_acked_bytes == 22*i
    p = hold(turn, 'T27')
    assert (p.kind, p.level, p.status, p.payload) == (Kind.LONG, 2, 0x43, wire[110:])
    assert queue.tx_acked_bytes == 110
    at = p.stream_sample+round(3.425*FS)
    turn.observe(word('Y27', at, extent=.8, responds_to=p.stream_sample), now=at+round(.25*FS))
    idle = packet(Kind.BODY, at, b'', 0, p.stream_sample)
    turn.observe(replace(idle, outcome=Registered.ENRICHED), now=at+round(.82*FS))
    assert turn.decide(at+round(.925*FS)-turn.lead).word == 'V27'
    assert queue.tx_acked_bytes == len(wire)


def test_k4msu_idle_0x42_draws_the_request_without_queued_bytes():
    turn, queue = machine(role='irs', data='long', normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425, managed_application=True)
    turn._open_receive_epoch(FS)
    at = round(135.323*FS)
    due = at+round(3.425*FS)
    turn.observe(packet(Kind.LONG, at, b'\x1e'*69, 0x42), now=at+round(3.3*FS))
    turn.decide(due-turn.lead)
    p = turn.keyed()
    for i in range(3):
        assert (p.kind, p.status, p.payload, p.stream_sample) == (
            Kind.BODY, 0x40, b'', due+i*round(3.75*FS))
        if i < 2:
            p = hold(turn, None)
    assert hold(turn, 'V27').value == 13
    assert queue.tx_acked_bytes == 0
