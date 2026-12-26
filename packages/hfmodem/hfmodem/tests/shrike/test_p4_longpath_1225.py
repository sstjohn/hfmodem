# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR-4 from the first granted slot, with propagation in both directions."""
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.shrike import onair, p4probe, p4robusttx
from hfmodem.shrike.arq import State
from hfmodem.shrike.p4observation import Kind, Observation, P4Timing
from hfmodem.shrike.p4receiver import Emission, P4Receiver, Role
from hfmodem.shrike.p4slot import SlotDecision
from hfmodem.shrike.staged_runtime import FS
from hfmodem.tests.shrike.test_p4_self_pair_1215 import P4Pair
from hfmodem.tests.shrike.test_staged_runtime import Pair


def test_ordinary_samples():
    for t in (P4Timing(), P4Timing(calling=False)):
        for k in Kind:
            long = k in (Kind.LONG, Kind.CHIRP)
            assert round(t.period(k)*FS) == (180000 if long else 60000)
            assert round(t.ours(k)*FS) == (164400 if long else 44400)
            assert round(t.theirs(k)*FS) == (163344 if long else 44880)
            assert round(t.after_our_word(k)*FS) == round(t.after_their_word(k)*FS) == 15600


@pytest.mark.parametrize('cycle,calling,extra', [
    (1.25, True, 0), (1.25, False, 0), (1.4, False, 0), (1.4, True, .150)])
def test_answer_window(cycle, calling, extra):
    timing = P4Timing(cycle, calling)
    rx = P4Receiver(FS, admitted=True, timing=timing)
    for kind, late in ((Kind.SHORT, .035), (Kind.LONG, .067), (Kind.WORD, .035)):
        role = Role.IRS if kind == Kind.WORD else Role.ISS
        rx.note_emission(Emission(kind, role, FS, .24))
        due = rx.clock.next_due
        assert round(rx.clock.slack_s*FS) == round((late+extra)*FS)
        for edge, outside in ((-round(.035*FS), -1), (round((late+extra)*FS), 1)):
            at = due + edge
            obs = Observation(Kind.BODY, FS, 0, at, at, .8, 0., 1.)
            assert rx._response_target(obs) == FS
            assert rx._response_target(replace(obs, stream_sample=at+outside)) is None
        rx.new_call()


def test_offset_defaults_follow_the_call():
    parser = onair.build_parser()
    args = parser.parse_args([])
    assert p4probe.answer_offsets(args, P4Timing(1.4)) == pytest.approx((1.075, 3.875))
    assert p4probe.answer_offsets(args, P4Timing(1.4, False)) == (.925, 3.425)
    trial = parser.parse_args(['--p4-answer-offset', '.925', '--p4-long-answer-offset', '3.4'])
    assert p4probe.answer_offsets(trial, P4Timing(1.4)) == (.925, 3.4)


def test_first_packet_after_word_can_arrive_late():
    rx = P4Receiver(FS, admitted=True, timing=P4Timing(1.4), cfo_hz=0.)
    rx.note_emission(Emission(Kind.WORD, Role.IRS, 0, .24, word='X27'))
    at = round((.325 + .140)*FS)
    pcm = np.r_[np.zeros(at), p4robusttx.robust_short(7), np.zeros(FS//10)]
    reg, = rx.read_window(pcm, 0, whole=True)
    assert reg.responds_to == 0 and reg.observation.value == 7
    assert abs(reg.observation.stream_sample - at) <= round(.002*FS)


def granted_pair(delay):
    pair = P4Pair(delay=delay, settle_samples=0, ptt_tail_samples=0, receive_guard_samples=0)
    for i, station in enumerate(pair.stations):
        station.ptc.arq.connect_variant = 'longpath'
        station.ptc.arq.state = State.CONNECTED
        station._last_packet = FS//10 + delay - round(1.4*FS)
        station._enter_p4(i == 0)
        view, _ = SlotDecision.fork(station.p4)
        assert view.timing is station.p4rx.timing is station.p4.timing
        assert station.p4.timing == P4Timing(1.4, i == 0)
    return pair


def check_raster(pair):
    caller, called = pair.stations
    long = (Kind.CHIRP, Kind.LONG)
    keys = pair.transmissions[0]
    expected = FS//10
    assert keys[0].key_sample == expected
    for first, following in zip(keys, keys[1:]):
        ours = caller.p4._emissions[first.start_sample]
        peer, = [p for at, p in called.p4._emissions.items()
                 if first.start_sample < at < following.start_sample]
        # An answering packet takes the turn. Both packet-to-answer
        # intervals then precede the caller's next key.
        if peer.kind == Kind.WORD:
            step = 4.2 if ours.kind in long else 1.4
        elif ours.kind == Kind.WORD:
            step = 4.2 if peer.kind in long else 1.4
        else:
            step = (3.425 if ours.kind in long else .925) + (3.875 if peer.kind in long else 1.075)
        expected += round(step*FS)
        assert abs(following.key_sample - expected) <= round(.002*FS)


@pytest.mark.parametrize('ms', [0, 15, 40, 70])
def test_longpath_pair(ms):
    pair = granted_pair(ms*FS//1000)
    # The ordinary pair's ACK ledger assumes a 3.425 s answer at both ends.
    for side, payload in ((0, b'hello\r'), (0, b'Calling over the long path.\r'*48),
                          (1, b'answer\r'), (1, b'Your signal is clear here.\r'*48),
                          (0, b'73\r')):
        pair.command(side, 'data', payload)
        Pair.until(pair, lambda: bytes(pair.received[1-side]) == bytes(pair.sources[side])
                   and pair.stations[side].flow().confirmed_original == len(pair.sources[side]),
                   seconds=120)
    pair.command(0, 'close')
    Pair.until(pair, lambda: all(s.ptc.arq.state == State.DISCONNECTED for s in pair.stations), seconds=90)
    assert pair.stations[0].ptc.arq.goodbye_acked
    assert pair.stations[1].p4.reason == 'peer closed'
    check_raster(pair)
    for i, station in enumerate(pair.stations):
        assert pair.received[1-i] == pair.sources[i]
        flow = station.flow()
        assert flow.accepted_original == flow.confirmed_original == len(pair.sources[i])
        assert flow.host_pending_original == flow.native_pending_original == 0
        assert {Kind.LONG, Kind.WORD, Kind.BODY} <= {p.kind for p in station.p4._emissions.values()}
        for own in pair.transmissions[i]:
            for peer in pair.transmissions[1-i]:
                assert (own.unkey_sample <= peer.start_sample + pair.delay
                        or peer.end_sample + pair.delay <= own.key_sample)
