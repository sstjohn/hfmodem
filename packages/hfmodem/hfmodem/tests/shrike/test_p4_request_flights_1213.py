# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bounded recorded suffixes: request answers and the 18:21Z stale guard.

Seed the flown crossing, so a corrected earlier turn cannot erase the
request or the three refused slots whose evidence these pins exercise.
"""

from dataclasses import replace

import pytest

from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import Kind, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4_request_slots_1213 import long_phase, n
from hfmodem.tests.shrike.test_p4turn import FS, machine

pytestmark = pytest.mark.slow

WS_1615 = 'onair-20261213T161515715537Z-e7f5d3dd-6b8e-4f10-b7df-3545fad94088'
VE_1609 = 'onair-20261213T160953109193Z-bed42b7f-57b5-41b3-955f-22fbe6d9a8cc'
WS_1821 = 'onair-20261213T182105135579Z-087451cc-0cce-4612-bbe7-e4ca63155710-recovered'


def capture_audio(name):
    capture = OPERATOR_DATA / 'captures' / name
    require_input(capture / 'stream.json')
    return tape(capture)


def read_word(rx, audio, at):
    start, end = n(at - .100), n(at + .400)
    records = rx.read_window(audio[start:end], start, whole=True, reacquire=False)
    return next((r for r in records if r.observation.kind == Kind.WORD
                 and r.observation.word == 'V27' and not r.observation.provisional
                 and abs(r.observation.stream_sample - n(at)) < n(.010)), None)


@pytest.mark.parametrize('capture,request_at,answer', [(WS_1615, 51.885, 52.810),
                                                  (VE_1609, 59.389, 60.314)])
def test_row22_row26_the_recorded_v27_answers_our_bare_request_at_plus_925(capture, request_at, answer):
    # Submitted TX and independent witness scans: the old 52.210/59.714
    # receive windows were 600 ms early (rows 22/26, rule 6).
    audio = capture_audio(capture)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.clock = Clock(Expect.PACKET, n(request_at - .925), .330, 3.75, 0.)
    rx.note_emission(Emission(Kind.WORD, Role.IRS, n(request_at), .244, word='Y27'))
    assert rx.clock.expects == Expect.WORD
    assert rx.clock.next_due == n(request_at) + n(.925)
    reg = read_word(rx, audio, answer)
    assert reg is not None
    assert reg.responds_to == n(request_at)
    m, queue = machine(role='irs', data='long', breakin='stock', answer_offset=.925,
                       long_answer_offset=3.425)
    queue.on_host_data(b'proposal')
    long_phase(m)
    m._next = Proposal(Kind.WORD, n(request_at), word='Y27', state=State.IRS_BREAKIN)
    m.keyed()
    assert m._breakin_granted(reg)
    m.observe(reg, now=reg.observation.stream_sample + n(.244))
    due = n(request_at) + n(1.25)
    chosen = m.decide(due - m.lead)
    assert (chosen.kind, chosen.value, chosen.header, chosen.stream_sample) == (
        Kind.SHORT, 13, 'A', due)
    assert m.can_key(chosen)
    assert m.peer_span_fits(chosen, n(.760), n(.100))
    assert queue.tx_acked_bytes == 0


def test_rule1_row46_ws8eoc_1821_keys_every_refused_slot_behind_the_recorded_v27s():
    # The actual flown guard predicted 61.010/64.760/68.510 longs from
    # 38.510 despite the V27s. Keep the flown proposals, not a new turn's grid.
    audio = capture_audio(WS_1821)
    m, _ = machine(role='irs', breakin='stock')
    long_phase(m)
    m._next = Proposal(Kind.WORD, n(56.934833), word='V27', state=State.IRS_ANSWER)
    first = m.keyed()
    assert first.stream_sample == n(56.934833)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    keyed = [first.stream_sample]
    for peer, key in ((57.859687, 61.284687), (61.609521, 65.034521),
                      (65.359542, 68.784542)):
        rx.clock = Clock(Expect.WORD, n(peer), .925, 1.25, 0.)
        reg = read_word(rx, audio, peer)
        assert reg is not None
        m.events.append(reg)
        chosen = Proposal(Kind.WORD, n(key), word='V27', state=State.IRS_ANSWER)
        assert m.peer_span_fits(chosen, 11619, n(.100))
        # Retiring a prediction never grants permission to overlap that word.
        assert not m.peer_span_fits(replace(chosen, stream_sample=n(peer + .100)), 11619, n(.100))
        m._next = chosen
        keyed.append(m.keyed().stream_sample)
    assert keyed == [n(t) for t in (56.934833, 61.284687, 65.034521, 68.784542)]
