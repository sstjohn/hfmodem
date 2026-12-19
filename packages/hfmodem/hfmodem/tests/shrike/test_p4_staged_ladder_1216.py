# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache

import numpy as np
import pytest

from hfmodem.shrike import onair, p4shorttx
from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.shrike.staged_runtime import FS
from hfmodem.shrike.arq import State
from hfmodem.tests.shrike.test_p4_self_pair_1215 import InteropP4Pair
from hfmodem.tests.shrike.test_p4turn import machine
from hfmodem.tests.shrike import p4_ladder_cells_1215 as cells
from hfmodem.tests.evidence import OPERATOR_DATA, require_input


N30AB = OPERATOR_DATA / 'captures/hfinterop-n30ab-9a3b341'


def n(seconds):
    return round(seconds * FS)


def lane(name):
    return np.memmap(require_input(N30AB / (name + '.f64le')), dtype='<f8', mode='r')


@cache
def replay_counter(tag):
    # Row 33 / A11 IBA/N5BA: taking c1 admits c2; the original source
    # and one-second start distinguish these exact checked fields and slots.
    pair = InteropP4Pair()
    if tag == 'N5BA':
        for i, station in enumerate(pair.stations):
            receive = station.receive
            rng = np.random.default_rng(20261215 + i)
            def noisy(sample, pcm, receive=receive, rng=rng):
                return receive(sample, pcm + rng.normal(0, .12 * 10**(-5/20), len(pcm)))
            station.receive = noisy
    pair.until(lambda: pair.sample >= FS)
    pair.command(0, 'connect', 'N1CALL')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(1, 'data', bytes(reversed(range(256))))
    pair.command(0, 'over')
    pair.until(lambda: pair.sample >= n(9.5), seconds=10)
    transmissions = [(tx.start_sample, label) for tx, (_, label) in
                     zip(pair.transmissions[0], (r for r in pair.labels if r[0] == 0))]
    return pair.stations[0], transmissions, bytes(pair.received[0])


@pytest.mark.parametrize('tag,answer', [('IBA', 441528), ('N5BA', 441528)])
def test_recorded_c1_ack_admits_c2_once_in_the_staged_receiver(tag, answer):
    # Row 33 / A11 B: IBA and N5BA c2 follows the taken c1, not thirty held V27s.
    runtime, transmissions, delivery = replay_counter(tag)
    accepted = [e for e in runtime.p4.link_events if e['event'] == 'source-accept']
    assert [(e['kind'], e['counter'], e['new_source_bytes']) for e in accepted] == [
        (Kind.NORMAL, 1, 40), (Kind.NORMAL, 2, 40)]
    normals = [o for o in runtime.p4rx.observations if o.kind == Kind.NORMAL and o.frame is not None]
    assert [(o.frame.status.byte, o.frame.data) for o in normals] == [
        (1, bytes(range(0xe0, 0xb8, -1))), (2, bytes(range(0xb8, 0x90, -1)))]
    assert transmissions[-2:] == [(answer - n(1.25), 'P4 V27'), (answer, 'P4 X27')]
    assert runtime.p4.acked_counter == 2
    assert runtime.p4rx.acked_counter == 1
    assert not any('status-rejected' in e['event'] for e in runtime.p4rx.hold.events)
    assert delivery == bytes(range(0xff, 0x90, -1))


def test_staged_pair_delivers_b_to_a_past_c2_without_counter_rejections():
    # Row 33 / A11 B: taking each short admits the next counter on the same form.
    pair = InteropP4Pair()
    pair.command(0, 'connect', 'N1CALL')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    payload = bytes(reversed(range(256)))
    pair.command(1, 'data', payload)
    pair.command(0, 'over')
    a, b = pair.stations
    pair.until(lambda: bytes(pair.received[0]) == payload
               and b.flow().confirmed_original == len(payload), seconds=20)
    accepted = [e for e in a.p4.link_events if e['event'] == 'source-accept']
    assert [(e['kind'], e['counter']) for e in accepted[:2]] == [
        (Kind.NORMAL, 1), (Kind.NORMAL, 2)]
    assert not any('status-rejected' in e['event'] for e in a.p4rx.hold.events)


def test_recorded_normal_short_still_registers_and_keeps_the_counter_guard():
    # Row 33 / A11 B: the real IBA c2 short is checked only in c1's receive window.
    runtime, _, _ = replay_counter('IBA')
    checked_short = next(o for o in runtime.p4rx.observations
                         if o.kind == Kind.NORMAL and o.frame is not None
                         and o.frame.status.counter == 2)
    at = checked_short.stream_sample
    origin = at - n(.12)
    pcm = onair._trim_silence(p4shorttx.short_packet(checked_short.frame.data, 2))
    audio = np.r_[np.zeros(n(.12)), pcm, np.zeros(n(.058))].astype(np.float32)
    for counter, checked in ((0, False), (1, True)):
        rx = P4Receiver(FS, admitted=True)
        rx.enable_hold()
        rx.acked_counter = counter
        rx.clock = Clock(Expect.PACKET, at, .33, 1.25, 0.)
        obs = rx._normal(audio, origin)
        assert obs is not None and obs.kind == Kind.NORMAL
        assert (obs.frame is not None) is checked
        reg = rx.register(obs)
        assert reg.outcome == Registered.NEW and reg.observation.kind == Kind.NORMAL
        if checked:
            assert (obs.frame.status.byte, obs.frame.data) == (2, bytes(range(0xb8, 0x90, -1)))
        else:
            assert any(e['event'] == 'status-rejected' and e['status'] == 2 for e in rx.hold.events)


CASES = [
    ('IAB', 87.998125, .300216, '0825e4cdbff0a5241addd97c7a71a249', 0x62),
    ('IAB', 91.748125, .300216, '0825e4cdbff0a5241addd97c7a71a249', 0x62),
    ('IAB', 106.748125, .324243, '4fd21559ce64a83996e9c5fe565f6a22', 0x61),
    ('IAB', 110.498125, .324243, '4fd21559ce64a83996e9c5fe565f6a22', 0x61),
    ('N15AB', 87.998104, .298034, '0825e4cdbff0a5241addd97c7a71a249', 0x62),
    ('N30AB', 87.998104, .300316, '0825e4cdbff0a5241addd97c7a71a249', 0x62),
    ('N30AB', 91.748104, .298252, '0825e4cdbff0a5241addd97c7a71a249', 0x62),
]


@cache
def long_window(tag, seconds):
    at = n(seconds)
    origin = at - n(.12)
    if tag == 'N30AB':
        audio = np.asarray(lane('rx-b')[origin:at + n(3.34)], dtype=np.float32)
    else:
        # Rules 1/2 / A11 C: checked Q/R SL10s own their slots even when
        # their heads also match an unchecked normal short.
        field_at = 87.9485 if seconds < 100 else 106.6985
        repeat = seconds in (91.748125, 110.498125)
        audio = cells.long_window(field_at, 10, repeat=repeat,
                                  snr=15 if tag == 'N15AB' else None)
    rx = P4Receiver(FS, admitted=True)
    rx.enable_hold()
    rx.clock = Clock(Expect.PACKET, at, .33, 3.75, 0.)
    rx.peer_onset = at - n(3.75)
    rx._had_irs_emission = True
    short = rx._normal(audio[:at + n(.84) - origin], origin)
    coherence = rx.normal_coherence
    rx._normal_baseband = None
    long, _ = rx._normal_long(audio, origin, alias=True)
    assert long is not None and long.frame is not None
    tx_at = at - n(.05)
    tx_origin = tx_at - n(.12)
    tx = P4Receiver(FS, admitted=True)
    tx.clock = Clock(Expect.PACKET, tx_at, .33, 3.75, 0.)
    # Rule 3 / A11 C: N30AB carries the same complete keyed field as IAB.
    # Its archived receive lane retains the channel; the in-tree transmitter
    # supplies the independent full-field check at the original transmit slot.
    field_at = 87.9485 if seconds < 100 else 106.6985
    repeat = seconds in (91.748125, 91.748104, 110.498125)
    tx_audio = cells.long_window(field_at, 10, repeat=repeat)
    sent, _ = tx._normal_long(tx_audio, tx_origin, alias=True)
    assert sent is not None and sent.frame == long.frame
    return short, long, coherence


@pytest.mark.parametrize('tag,seconds,coherence,prefix,status', CASES)
def test_checked_sl10_replaces_the_unchecked_short_and_owns_the_long_answer(tag, seconds, coherence, prefix, status):
    # Rules 1/2, row 33 / A11 C: IAB's identity heads cannot displace checked SL10s.
    short, long, measured = long_window(tag, seconds)
    assert measured == pytest.approx(coherence, abs=.00002)
    assert (long.frame.status.byte, len(long.frame.data), long.frame.data[:16]) == (
        status, 2584, bytes.fromhex(prefix))
    rx = P4Receiver(FS, admitted=True)
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    turn._register = 'T27' if status == 0x62 else 'X27'
    previous_word = turn._register
    if measured > .30:
        assert short is not None and short.frame is None and short.kind == Kind.NORMAL
        reg = rx.register(short)
        turn.observe(reg, now=n(seconds + .84))
        assert turn.decide(short.stream_sample + n(.925), peer_present=True) is None
    else:
        assert short is None
    regs = []
    rx._emit(long, regs)
    reg, = regs
    assert reg.outcome == (Registered.CONTRADICTED if short is not None else Registered.NEW)
    assert reg.replaced == short
    assert rx._classification(long.stream_sample) == long
    turn.observe(reg, now=n(seconds + 3.34))
    due = long.stream_sample + n(3.425)
    answer = turn.decide(due - turn.lead)
    assert answer is not None and answer.kind == Kind.WORD
    assert answer.word != previous_word and answer.stream_sample == due
    turn.keyed()
    assert turn.acked_counter == status & 3
    accepted = [e for e in turn.link_events if e['event'] == 'source-accept']
    assert len(accepted) == 1 and accepted[0]['new_source_bytes'] == 2584
    assert rx.register(long).outcome == Registered.DUPLICATE
    assert len(rx.observations) == 1


@pytest.mark.parametrize('guard', ['unchecked', 'provisional', 'weak', 'unexpected'])
def test_an_unchecked_or_ineligible_long_cannot_replace_the_short(guard):
    # Rule 1 / A11 C: only a checked eligible frame can settle the packet's form.
    short, long, _ = long_window('IAB', 87.998125)
    rx = P4Receiver(FS, admitted=True)
    assert rx.register(short).outcome == Registered.NEW
    candidate = replace(long, frame=None) if guard == 'unchecked' else replace(long, **{guard: True})
    assert rx.register(candidate).outcome == Registered.DUPLICATE
    assert rx._classification(long.stream_sample) == short


def test_a_checked_normal_short_cannot_be_displaced_by_another_form():
    # Row 33: a real IBA normal short remains checked evidence of its own form.
    runtime, _, _ = replay_counter('IBA')
    short = next(o for o in runtime.p4rx.observations if o.kind == Kind.NORMAL and o.frame is not None)
    rx = P4Receiver(FS, admitted=True)
    assert rx.register(short).outcome == Registered.NEW
    other = replace(short, kind=Kind.LONG)
    assert rx.register(other).outcome == Registered.DUPLICATE
    assert rx._classification(short.stream_sample) == short
