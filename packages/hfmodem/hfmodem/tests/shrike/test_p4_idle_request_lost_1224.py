# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Lost bursts numbered from the request to the last long, including the close."""

from contextlib import ExitStack
from dataclasses import replace
from itertools import combinations, combinations_with_replacement, pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import p4breakintx, p4chirp, p4longtx, p4robusttx
from hfmodem.shrike.arq import State
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import Kind, Proposal, State as TurnState
from hfmodem.shrike.staged_runtime import FS
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_changeover_admission_1203 import replay
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import GREETING, REPLY, paired
from hfmodem.tests.shrike.test_p4_self_pair_1215 import P4Pair
from hfmodem.tests.shrike.test_p4turn import ack_frame, machine, propose_ack, short, word


class FadingPair(P4Pair):
    def __init__(self, sender, lost=(), *, drop=None):
        self.sender, self.lost, self.drop = sender, lost, drop
        self.offer, self.keys = None, []
        super().__init__(block=4800)

    def record(self, side, ack):
        super().record(side, ack)
        if not ack.transmissions or self.stations[side].p4 is None:
            return
        p = self.stations[side].p4._next
        if self.offer is None:
            if side == self.sender and p.kind == Kind.LONG and p.final:
                self.offer = p
            return
        # Drop only the path to the other receiver. The key still commits.
        if len(self.keys) in self.lost or (self.drop and self.drop(side, p)):
            self.transmissions[side].pop()
        self.keys.append((side, p))

    def check_slots(self):
        cycle = round(1.25 * FS)
        peer = 1 - self.sender
        first = self.keys[0][1]
        assert self.offer.status & 0x60 == 0x40 and self.offer.payload
        assert first.stream_sample - self.offer.stream_sample == pytest.approx(
            round(3.425 * FS) + self.delay, abs=FS // 500)
        turns = [e for e in self.stations[peer].p4.link_events
                 if e['event'] == 'turn' and e['at'] > first.stream_sample]
        grant, = turns
        assert grant['word'] == 'V27'
        due = first.stream_sample
        close = CloseLoss(self.sender, ())
        for n, (side, p) in enumerate(self.keys):
            assert p.stream_sample in self.stations[side].p4._emissions
            close.drop(side, p, lost=n in self.lost)
            if side == self.sender and p.kind == Kind.LONG:
                assert (p.status, p.payload) == (self.offer.status, self.offer.payload)
                if n not in self.lost:
                    due += 2 * cycle
            if side == peer and p.stream_sample < grant['at']:
                assert (p.kind, p.status, p.payload, p.stream_sample) == (Kind.BODY, 0x40, b'', due)
                due += cycle
        assert grant['responds_to'] == due - cycle
        assert self.stations[peer].p4._emissions[due].value == 13

        close.check(self.delay)
        goodbye = close.expected[0][1]
        for side in (self.sender, peer):
            keys = [p for i, p in self.keys if i == side and p.kind != Kind.LONG
                    and (side == self.sender or p.stream_sample < goodbye)]
            for prev, p in pairwise(keys):
                if side == peer and p.stream_sample < due:
                    continue
                assert p.stream_sample - prev.stream_sample == pytest.approx(cycle, abs=FS // 200)
            if side == peer:
                assert goodbye - keys[-1].stream_sample == pytest.approx(
                    round(.925 * FS) + self.delay, abs=FS // 200)


def connect(pair):
    caller, callee = pair.stations
    pair.command(0, 'connect', callee.ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.until(lambda: caller.p4 is not None or callee.p4 is not None)
    return caller, callee


def exchange(pair, *, idle=False):
    sender = pair.sender
    caller, callee = connect(pair)
    data = bytes((7*k + k//251) % 256 for k in range(300))
    reply = bytes((255 - 5*k - k//250) % 256 for k in range(180))
    pair.command(0, 'data', data[:256])
    pair.command(0, 'data', data[256:])
    if sender == 1:
        # The callee's opening uses normals. Queue its bytes in the next turn.
        pair.until(lambda: len(pair.received[1]) >= 100)
    pair.command(1, 'data', reply)
    pair.until(lambda: caller.flow().confirmed_original == len(data)
               and callee.flow().confirmed_original == len(reply), seconds=55)
    if idle:
        # An immediate close has only seven bursts from the request through V27.
        pair.until(lambda: any(side == sender and p.word == 'X27' for side, p in pair.keys))
    pair.command(sender, 'close')
    pair.until(lambda: caller.p4.reason and callee.p4.reason, seconds=30)
    return data, reply


@pytest.mark.parametrize('sender', [0, 1], ids=['caller', 'callee'])
@pytest.mark.parametrize('lost', [loss for size in (1, 2) for loss in combinations(range(8), size)],
                         ids=lambda loss: '-'.join(map(str, loss)))
def test_idle_request(sender, lost):
    pair = FadingPair(sender, lost)
    data, reply = exchange(pair, idle=True)
    assert pair.stations[sender].p4.reason == 'close acknowledged'
    assert pair.stations[1-sender].p4.reason == 'peer closed'
    assert pair.received == [reply, data]
    assert max(lost) < len(pair.keys)
    pair.check_slots()


@pytest.mark.parametrize('sender', [0, 1], ids=['caller', 'callee'])
@pytest.mark.parametrize('losses', [1, 7])
def test_empty_request_to_sl4(sender, losses):
    peer = 1 - sender
    pair = FadingPair(sender, range(0, 2 * losses, 2))
    connect(pair)
    if sender == 1:
        # The callee's opening sends normals until the caller takes the turn.
        pair.until(lambda: (0, 'P4 ROBUST SHORT v13/A') in pair.labels)
    data = bytes(range(200))
    source, idle = pair.stations[sender], pair.stations[peer]
    pair.command(sender, 'data', data)
    pair.until(lambda: source.flow().confirmed_original == len(data))
    assert (pair.offer.level, pair.offer.status) == (4, 0x40)
    for n in pair.lost:
        side, request = pair.keys[n]
        assert (side, request.kind, request.status, request.payload) == (peer, Kind.BODY, 0x40, b'')
        side, retry = pair.keys[n + 1]
        assert (side, retry.kind, retry.level, retry.status, retry.payload) == (
            sender, Kind.LONG, 4, 0x40, pair.offer.payload)
    pair.command(sender, 'close')
    pair.until(lambda: source.p4.reason and idle.p4.reason, seconds=30)
    assert (source.p4.reason, idle.p4.reason) == ('close acknowledged', 'peer closed')
    assert pair.received[peer] == data and not pair.received[sender]
    assert source.flow().confirmed_original == len(data)
    pair.check_slots()


CLOSE_BURSTS = ('goodbye', 'X27', 'v37', 'V27')
CLOSE_LOSSES = [loss for size in (1, 2)
                for loss in combinations_with_replacement(CLOSE_BURSTS, size)] + [('V27', 'v37'), ('v37',) * 3]


class CloseLoss:
    def __init__(self, sender, lost):
        self.sender = sender
        self.remaining = list(lost)
        self.expected, self.answers, self.sent = [], [], []
        self.prior, self.unheard = None, []

    def drop(self, side, p, *, lost=False):
        if p is None:
            return False
        if side == self.sender:
            if p.kind == Kind.BODY and p.status & 0x60 == 0x20:
                name, answer = 'goodbye', 'X27'
            elif p.kind == Kind.SHORT and p.value == 37:
                name, answer = 'v37', 'V27'
            else:
                assert not self.sent
                return False
            self.sent.append((name, p.stream_sample))
        elif self.expected:
            self.answers.append((p.word, p.stream_sample))
            name = p.word
        else:
            if self.sent:
                self.unheard.append(p)
            else:
                self.prior = p
            return False
        if self.remaining and name == self.remaining[0]:
            self.remaining.pop(0)
            return True
        if lost:
            return True
        if side == self.sender:
            self.expected.append((answer, p.stream_sample))
        return False

    def check(self, delay):
        assert not self.remaining
        assert self.expected and self.expected[0][0] == 'X27'
        assert [word for word, _ in self.answers] == [word for word, _ in self.expected]
        for (_, at), (_, onset) in zip(self.answers, self.expected):
            assert at - onset == pytest.approx(round(.925 * FS) + delay, abs=FS // 200)


@pytest.mark.parametrize('driver', ['staged', 'live'])
@pytest.mark.parametrize('sender', [0, 1], ids=['caller', 'callee'])
@pytest.mark.parametrize('lost', CLOSE_LOSSES, ids='-'.join)
def test_close_loss(tmp_path, driver, sender, lost):
    fade = CloseLoss(sender, lost)
    all_lost = lost == ('v37',) * 3
    reason = 'close silence' if all_lost else 'close acknowledged'
    if driver == 'staged':
        pair = FadingPair(sender, drop=fade.drop)
        data, reply = exchange(pair)
        assert pair.received == [reply, data]
        assert all(s.p4.state == TurnState.DOWN for s in pair.stations)
        assert pair.stations[sender].p4.reason == reason
        assert pair.stations[1-sender].p4.reason == 'peer closed'
        delay = pair.delay
    else:
        with ExitStack() as stack:
            ended, ours, theirs, host, tx, _ = paired(
                tmp_path, stack, caller_closes=sender == 0, drop=fade.drop)
        for result in ended.values():
            if isinstance(result, BaseException):
                raise result
        assert ours.count(REPLY) == 1 and ours.endswith(REPLY)
        assert theirs == GREETING
        assert host.arq.state == State.LISTENING
        assert ended == {'callee': 0, 'caller': 'peer closed' if sender else reason}
        assert tx.p4_machine.reason == (reason if sender else 'peer closed')
        delay = 0
    fade.check(delay)
    if len(lost) == 1:
        cycle = round(1.25 * FS)
        names = (['goodbye', 'goodbye', 'v37'] if lost[0] in ('goodbye', 'X27')
                 else ['goodbye', 'v37', 'v37'])
        if driver == 'live':
            names.append('v37')
        start = fade.sent[0][1]
        assert fade.sent == [(name, start + n * cycle) for n, name in enumerate(names)]
        # Until the peer hears the goodbye it repeats its preceding short or word.
        prior = fade.prior
        assert [(p.kind, p.value, p.word, p.stream_sample) for p in fade.unheard] == (
            [(prior.kind, prior.value, prior.word, prior.stream_sample + cycle)]
            if lost == ('goodbye',) else [])
    if lost[:2] == ('v37', 'v37'):
        start = fade.expected[0][1]
        assert fade.sent == [('goodbye', start)] + [('v37', start + n * round(1.25 * FS)) for n in (1, 2, 3)]
        assert [word for word, _ in fade.answers] == (
            ['X27'] if all_lost else ['X27', 'V27'])


@pytest.mark.parametrize('kind,value,cycle,word', [
    (Kind.BODY, None, 1.25, 'X27'), (Kind.SHORT, 29, 1.25, 'X27'),
    (Kind.LONG, None, 3.75, 'X27'), (Kind.CHIRP, None, 3.75, 'X27'),
    (Kind.SHORT, 37, 1.25, 'V27')])
@pytest.mark.parametrize('role', ['iss', 'irs'])
def test_quiet_slots_after_answer(kind, value, cycle, word, role):
    turn, _ = machine(role=role, breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    if role == 'iss' and kind == Kind.SHORT:
        propose_ack(turn, ack_frame(FS, b'', 0x20, Kind.BODY))
        assert turn.keyed().word == 'X27'
    for n in range(2):
        at = FS + (n + 1) * round(cycle * FS)
        if kind == Kind.SHORT:
            reg = short(at, value)
            reg = replace(reg, observation=replace(reg.observation, placed=True, header='A'))
        else:
            reg = ack_frame(at, b'', 0x20, kind)
        answer = propose_ack(turn, reg)
        assert (answer.word, answer.stream_sample) == (word, at + round((cycle - .325) * FS))
        turn.keyed()
    slots = 3 * round(cycle / 1.25) if word == 'X27' else 2
    for n in range(1, slots + 1):
        due = answer.stream_sample + n * round(1.25 * FS)
        assert turn.next_raster(due - turn.lead) == due
        assert turn.arm(due) is None
        turn.silence(due - turn.lead, answer_due=due)
        assert turn.decide(due - turn.lead) is None
        assert turn.held_answer(due) is None
        turn.silence(due)
        assert turn.state == (TurnState.IRS_CLOSE if n < slots else TurnState.DOWN)
    assert turn.reason == 'peer closed'


@pytest.mark.parametrize('copies', [(), (1,), (1, 3), (3,)])
def test_live_quiet_slots_after_answer(monkeypatch, copies):
    start = 34 * FS
    cycle = round(1.25 * FS)
    slots = copies[-1] + 3 if copies else 4
    audio = np.random.default_rng(1224).normal(0., .001, start + slots * cycle)
    goodbye = p4breakintx.changeover_packet(b'', 0x20, word_render='stock')
    audio[start:start + len(goodbye)] += goodbye
    for n in copies:
        packet = p4robusttx.robust_short(37)
        at = start + n * cycle
        audio[at:at + len(packet)] += packet
    probe = replay(monkeypatch, audio, start, queued=False).p4_probe
    assert probe.reason == 'peer closed'
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert [e['word'] for e in keys] == ['X27'] + ['V27'] * len(copies)
    assert [e['at'] for e in keys] == pytest.approx(
        [start + n * cycle + round(.925 * FS) for n in (0, *copies)], abs=FS // 200)
    assert [e['at'] for e in probe.link_events if e['event'] == 'Decision'] == pytest.approx(
        [start + n * cycle for n in range(slots)], abs=FS // 200)


@pytest.mark.parametrize('value', [None, 4])
def test_short_after_peer_close_cannot_request_turn(value):
    turn, _ = machine(role='irs', breakin='stock', app_done=True)
    propose_ack(turn, ack_frame(FS, b'', 0x20, Kind.BODY))
    answer = turn.keyed()
    assert answer.word == 'X27'
    cycle = round(1.25 * FS)
    assert propose_ack(turn, short(FS + cycle, value)) is None
    assert not turn._wants_turn(offered=True)
    turn.silence(answer.stream_sample + 2 * cycle)
    assert turn.state == TurnState.IRS_CLOSE
    turn.silence(answer.stream_sample + 3 * cycle)
    assert turn.reason == 'peer closed'


@pytest.mark.parametrize('v37', [True, False])
@pytest.mark.parametrize('slot', [1, 2, 3])
def test_live_noise_after_peer_close(monkeypatch, v37, slot):
    start = 34 * FS
    cycle = round(1.25 * FS)
    rng = np.random.default_rng(5)
    audio = rng.normal(0., .001, start + 8 * cycle)
    goodbye = p4breakintx.changeover_packet(b'', 0x20, word_render='stock')
    audio[start:start + len(goodbye)] += goodbye
    last = start
    words = ['X27']
    if v37:
        last += cycle
        packet = p4robusttx.robust_short(37)
        audio[last:last + len(packet)] += packet
        words.append('V27')
    at = last + slot * cycle
    audio[at:at + FS] += rng.normal(0., .02, FS)
    tx = replay(monkeypatch, audio, start, queued=False)
    keys = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed']
    assert [(e['kind'], e['word']) for e in keys] == [(Kind.WORD, w) for w in words]
    assert tx.p4_probe.reason == 'peer closed'
    assert tx.peer.pos <= last + (4 if v37 else 5) * cycle


@pytest.mark.parametrize('driver', ['staged', 'live'])
@pytest.mark.parametrize('sender', [0, 1], ids=['caller', 'callee'])
def test_third_slot_after_long_goodbye(monkeypatch, driver, sender):
    start = 2 * FS
    cycle = round(1.25 * FS)
    first_short = start + 3 * cycle
    third = first_short + 2 * cycle
    closer, _ = machine(role='irs' if sender else 'iss', breakin='stock')
    closer._next = Proposal(Kind.SHORT, first_short, value=37, state=TurnState.ISS_CLOSE)
    for slot in (1, 2, 3):
        due = first_short + (slot - 1) * cycle
        if slot > 1:
            closer.silence(due - closer.lead)
        packet = closer.keyed()
        assert (packet.value, packet.stream_sample) == (37, due)
    if driver == 'live':
        audio = np.random.default_rng(1224).normal(0., .001, third + 4 * FS)
        for at, wave in [(start, p4longtx.long_packet(b'', 0x20)),
                         (third, p4robusttx.robust_short(packet.value))]:
            audio[at:at + len(wave)] += wave
        probe = replay(monkeypatch, audio, start, queued=False).p4_probe
        assert probe.reason == 'peer closed'
        keys = [e for e in probe.link_events if e['event'] == 'Keyed']
        assert [e['word'] for e in keys] == ['X27', 'V27']
        at = keys[-1]['at']
    else:
        station = P4Pair().stations[1-sender]
        station._last_packet = 0
        station._enter_p4(False)
        turn, _ = machine(role='iss' if sender else 'irs', breakin='stock')
        station.p4 = turn
        first = propose_ack(turn, ack_frame(start, b'', 0x20, Kind.LONG))
        assert first.word == 'X27'
        turn.keyed()
        for slot in (1, 2):
            station.sample = first.stream_sample + slot * cycle - turn.lead
            station._p4_drive()
            assert turn.state == TurnState.IRS_CLOSE and station._pending is None
        reg = short(third, packet.value)
        reg = replace(reg, observation=replace(reg.observation, placed=True, header='A'))
        final = propose_ack(turn, reg)
        assert final.word == 'V27'
        at = turn.keyed().stream_sample
    assert at - third == pytest.approx(round(.925 * FS), abs=FS // 200)
    closer.observe(word('V27', at, responds_to=packet.stream_sample))
    assert closer.reason == 'close acknowledged'


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.CHIRP])
@pytest.mark.parametrize('planned', [False, True])
def test_owed_close_word_waits_for_long(kind, planned):
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    cycle = round(1.25 * FS)
    first = propose_ack(turn, ack_frame(FS, b'', 0x20, kind))
    assert turn.keyed().word == 'X27'
    terminal = propose_ack(turn, short(FS + 3 * cycle, 37))
    assert (terminal.stream_sample, terminal.word) == (first.stream_sample + cycle, 'V27')
    turn.refused('deadline', now=terminal.stream_sample)
    if planned:
        turn.silence(terminal.stream_sample, answer_due=terminal.stream_sample + cycle)
        assert turn.decide(terminal.stream_sample).word == 'V27'

    onset = FS + 4 * cycle
    repeat = ack_frame(onset, b'', 0x20, kind)
    head = replace(repeat.observation, frame=None, provisional=True)
    turn.observe(replace(repeat, observation=head), now=onset + round(.81 * FS))
    for n in (1, 2):
        due = terminal.stream_sample + n * cycle
        assert turn.arm(due) is None
        turn.silence(due - turn.lead, answer_due=due)
        assert turn.decide(due - turn.lead) is None
    turn.observe(repeat, now=onset + round(3.34 * FS))
    due = onset + round(3.425 * FS)
    answer = turn.decide(due - turn.lead)
    assert (answer.stream_sample, answer.word) == (due, 'X27')
    assert turn.keyed() == answer


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.CHIRP])
@pytest.mark.parametrize('plan', ['arm', 'decide'])
def test_unread_head_across_close_limit(kind, plan):
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    cycle = round(1.25 * FS)
    first = propose_ack(turn, ack_frame(FS, b'', 0x20, kind))
    assert turn.keyed().word == 'X27'
    onset = FS + 10 * cycle
    repeat = ack_frame(onset, b'', 0x20, kind)
    head = replace(repeat.observation, frame=None, provisional=True)
    turn.observe(replace(repeat, observation=head), now=onset + round(.81 * FS))
    for n in (8, 9, 10):
        due = first.stream_sample + n * cycle
        if plan == 'arm':
            assert turn.arm(due) is None
        else:
            assert turn.decide(due - turn.lead) is None
        turn.silence(due - turn.lead, answer_due=due)
        assert turn.state == (TurnState.IRS_CLOSE if n < 10 else TurnState.DOWN)
    assert turn.reason == 'peer closed'


def test_recorded_long_goodbye_1216_1945(monkeypatch):
    capture = 'onair-20261216T194544595950Z-ec21e70e-9e5d-4763-a99c-6912ff2209ec'
    monkeypatch.setitem(flights.CAPTURES, capture, capture)
    stock = flights.preset()
    probe = flights.replay(capture, **{k: stock[k] for k in (
        'p4_breakin', 'p4_answer_offset', 'p4_long_answer_offset')})
    start = 9492824
    cycle = round(1.25 * FS)
    assert [(h['onset_sample'], h.get('status')) for h in probe.heard
            if h['onset_sample'] >= start and h['kind'] == Kind.LONG and not h['provisional']] == [
        (start, 0x20)]
    assert any(h['onset_sample'] == start + 3 * cycle and h['kind'] == Kind.LONG
               and h['provisional'] for h in probe.heard)
    assert [(e['at'], e['word']) for e in flights.keyed(probe, start / FS)] == [
        (start + round(3.425 * FS), 'X27')]
    decisions = [(e['at'], e['state']) for e in probe.link_events
                 if e['event'] == 'Decision' and e['at'] > start]
    assert decisions == [(start + n * cycle, TurnState.IRS_CLOSE) for n in (3, 6, 7, 8, 9, 10)]
    assert probe.reason == 'session ceiling'


def goodbye_audio(kind, goodbyes, shorts, length, *, fade=None):
    audio = np.random.default_rng(5).normal(0., .001, length)
    for n, at in enumerate(goodbyes):
        packet = (p4longtx.long_packet(b'', 0x20, repeat=bool(n)) if kind == Kind.LONG else
                  p4chirp.entry_packet(b'', 0x20, repeat=bool(n), rank0_upper=n % 2 == 0))
        if n == 1 and fade is not None:
            packet = packet[:round(fade * FS)]
        audio[at:at + len(packet)] += packet
    for at in shorts:
        packet = p4robusttx.robust_short(37)
        audio[at:at + len(packet)] += packet
    return audio


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.CHIRP])
def test_staged_long_goodbye_repeat(kind):
    pair = P4Pair(block=4800, delay=0)
    station = pair.stations[0]
    station._last_packet = FS
    station._enter_p4(False)
    turn, rx = station.p4, station.p4rx
    turn.opened = True
    start, cycle = rx.clock.next_due, round(1.25 * FS)
    prior = start - round(.325 * FS)
    turn._next = Proposal(Kind.WORD, prior, word='U27', state=TurnState.IRS_ANSWER)
    turn.keyed()
    rx.note_emission(Emission(Kind.WORD, Role.IRS, prior, .244, word='U27'))
    rx.clock.next_due = start
    rx.clock.cycle_s = turn._peer_cycle = 3.75
    station._p4_read_schedule()

    repeat = start + 3 * cycle
    short_at = repeat + 4 * cycle
    audio = goodbye_audio(kind, [start, repeat], [short_at], 20 * FS)
    pair.transmissions[1].append(SimpleNamespace(start_sample=0, end_sample=len(audio), pcm=audio))
    pair.until(lambda: turn.state == TurnState.DOWN, seconds=20)
    assert turn.reason == 'peer closed'
    keys = [(at, p.word) for at, p in turn._emissions.items() if at >= start]
    assert [w for _, w in keys] == ['X27', 'X27', 'V27']
    assert [at for at, _ in keys] == pytest.approx(
        [start + round(3.425 * FS), repeat + round(3.425 * FS), short_at + round(.925 * FS)],
        abs=1 if kind == Kind.CHIRP else 0)


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.CHIRP])
@pytest.mark.parametrize('repeats,copies', [
    (0, (1,)), (0, (2,)), (0, (3,)), (0, (2, 3)), (0, (1, 2)),
    (1, ()), (2, ()), (0, ()), (1, (2,)), (2, (1,))])
def test_live_long_goodbye(monkeypatch, kind, repeats, copies):
    start = 34 * FS
    cycle = round(1.25 * FS)
    goodbyes = [start + n * 3 * cycle for n in range(repeats + 1)]
    end = goodbyes[-1] + round(3.4 * FS)
    shorts = [end + round(.325 * FS) + (n - 1) * cycle for n in copies]
    audio = goodbye_audio(kind, goodbyes, shorts, end + (7 if copies else 11) * cycle)

    def established(rx):
        rx.expected = True

    probe = replay(monkeypatch, audio, start, queued=False, prepare=established).p4_probe
    assert probe.reason == 'peer closed'
    heard = [h['onset_sample'] for h in probe.heard if not h['provisional'] and (
        h['kind'] == kind and h.get('status') == 0x20 or h['kind'] == Kind.SHORT and h['value'] == 37)]
    assert heard == pytest.approx(goodbyes + shorts, abs=1 if kind == Kind.CHIRP else 0)
    expected = [(at + round(3.4 * FS), 'X27') for at in heard[:len(goodbyes)]]
    expected += [(at + round(.926 * FS), 'V27') for at in heard[len(goodbyes):]]
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    assert [(e['at'], e['word']) for e in keys] == expected
    decisions = [e['at'] for e in probe.link_events if e['event'] == 'Decision']
    quiet = copies[0] - 1 if copies else 9
    slots = [heard[len(goodbyes) - 1] + (3 + n) * cycle for n in range(quiet)]
    if shorts:
        slots.extend(range(heard[len(goodbyes)], heard[-1] + 3 * cycle, cycle))
    assert decisions == heard[:len(goodbyes)] + slots
    assert not any(e['event'] in ('KeyGuarantee', 'Refused') for e in probe.link_events)


@pytest.mark.parametrize('kind', [Kind.LONG, Kind.CHIRP])
@pytest.mark.parametrize('fade,third', [(None, True), (0, True), (.9, True), (1.6, True), (0, False)],
                         ids=['whole', 'missing', 'fade-0.9', 'fade-1.6', 'both-lost'])
def test_live_faded_goodbye(monkeypatch, kind, fade, third):
    start, cycle = 34 * FS, round(1.25 * FS)
    second, last = start + 3 * cycle, start + 6 * cycle
    goodbyes = [start, second, last] if third else [start, second]
    shorts = [last + round(3.725 * FS)] if third else []
    audio = goodbye_audio(kind, goodbyes, shorts, start + 16 * cycle, fade=fade)

    def established(rx):
        rx.expected = True

    probe = replay(monkeypatch, audio, start, queued=False, prepare=established).p4_probe
    # The long decoder can recover the faded repeat from the first copy.
    if fade and kind == Kind.CHIRP:
        assert any(h['kind'] == kind and h['provisional'] and abs(h['onset_sample'] - second) <= 1
                   for h in probe.heard)
    if fade == 0 or fade and kind == Kind.CHIRP:
        goodbyes.remove(second)
    heard = [h['onset_sample'] for h in probe.heard if h['kind'] == kind
             and not h['provisional'] and h.get('status') == 0x20]
    assert heard == pytest.approx(goodbyes, abs=1 if kind == Kind.CHIRP else 0)
    expected = [(at + round(3.4 * FS), 'X27') for at in heard]
    if third:
        short, = [h['onset_sample'] for h in probe.heard if h['kind'] == Kind.SHORT
                  and h['value'] == 37 and not h['provisional']]
        assert abs(short - shorts[0]) <= 1
        expected.append((short + round(.926 * FS), 'V27'))
        end = short + 2 * cycle
    else:
        end = start + 11 * cycle
    assert [(e['at'], e['word']) for e in probe.link_events if e['event'] == 'Keyed'] == expected
    decisions = [e for e in probe.link_events if e['event'] == 'Decision']
    assert decisions[-1]['state'] == TurnState.DOWN
    assert decisions[-1]['at'] == end
    assert probe.reason == 'peer closed'
    assert not any(e['event'] in ('KeyGuarantee', 'Refused') for e in probe.link_events)


@pytest.mark.parametrize('loss', ['grant', 'two-grants', 'request', 'covered-head'])
def test_live_idle_request(monkeypatch, loss):
    repeat = loss in ('request', 'covered-head')
    start = 2 * FS
    first = start + round(3.4 * FS)
    slots = [first]
    if loss == 'two-grants':
        slots.append(first + round(1.25 * FS))
    retry = slots[-1] + round((3.75 if repeat else 1.25) * FS)
    slots.append(retry)
    grant = retry + round(.925 * FS)
    audio = np.random.default_rng(1224).normal(0., .001, grant + FS)
    text = b'last packet'
    for n in range(1 + repeat):
        wave = p4longtx.long_packet(text, 0x40, repeat=bool(n))
        if n and loss == 'covered-head':
            wave[:round(.62 * FS)] = 0
        at = start + n * round(3.75 * FS)
        audio[at:at+len(wave)] += wave
    word = p4robusttx.robust_word('V27', word_render='stock')
    audio[grant:grant+len(word)] += word
    events = replay(monkeypatch, audio, start, queued=False).p4_probe.link_events
    keys = [e for e in events if e['event'] == 'Keyed']
    assert [(e['at'], e['kind'], e['status'], e['payload']) for e in keys[:len(slots)]] == [
        (at, Kind.BODY, 0x40, '') for at in slots]
    opening = keys[len(slots)]
    assert (opening['at'], opening['value']) == (retry + round(1.25 * FS), 13)
    assert [e['responds_to'] for e in events if e['event'] == 'turn'] == [retry]
    assert sum(e.get('new_source_bytes', 0) for e in events) == len(text)
