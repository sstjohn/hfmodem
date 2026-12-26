# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The 2026-12-12 80 m flights replayed: K4MSU 02:35Z and WS8EOC 02:38Z.

Both gateways granted our request with V27 0.925 s after its onset and kept
keying V27 every 1.25 s while they waited for the first packet, 35 times at
K4MSU. The granted side keys 0.32-0.33 s after the V27 (k0003 1462.187,
1474.961; S2 9.032), so its packets stand on V27 + 0.325 + 1.25 k. On air we
read the grant after its slot and keyed nothing, or V27, there."""

import json
from contextlib import contextmanager
from functools import cache
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import p4longrates
from hfmodem.shrike.p4host import P4Host
from hfmodem.shrike.p4observation import Observation
from hfmodem.shrike.p4receiver import P4Receiver
from hfmodem.shrike.p4turn import Kind, P4Turn, PeerWatch, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed
from hfmodem.tests.shrike.test_p4_close_refused_0930 import answered, granted
from hfmodem.tests.shrike.test_p4_flights_1211 import keyed
from hfmodem.tests.shrike.test_p4_owed_slots_1210 import BASE, FS

pytestmark = pytest.mark.slow

# The head of the mail client's proposal, as the flights keyed it in chirps,
# queued once the prompt had been read.
PROPOSAL = bytes.fromhex('3b46573a20573953534a0d5b5061742d312e302e302d')
FLIGHTS = {
    # On air the c2 copies at 44.764 and 46.014 were read after their answer
    # slots, and the request answered the third copy at 47.264.
    'k4msu-80-1212': (62, dict(queued=(44.3, PROPOSAL),
                               unread_normal_at=(round(44.764 * FS), round(46.014 * FS)))),
    'ws8eoc-80-1212': (140, dict(queued=(100.5, PROPOSAL))),
}
REQUEST = {'k4msu-80-1212': 48.189, 'ws8eoc-80-1212': 103.186}
# Padded packets the flights acknowledged with the proposal queued: K4MSU
# 02:35Z c1 at 43.514 ("K4MSU >" and padding) at 44.439, and K4MSU 04:44Z
# long c2 at 134.757 (">" and padding) at 138.182.
AS_FLOWN = {'k4msu-80-1212': (44.439,), 'k4msu-80-1212-0444': (138.182,)}
GRANT = {name: at + .925 for name, at in REQUEST.items()}


@contextmanager
def unasked(*instants):
    """The flight's own decisions at `instants`: it acknowledged a padded
    packet there, so the replay holds the queue back from those decisions
    and the gateway's later bursts answer the keys they answered on air."""
    decide = P4Turn.decide

    def deciding(machine, now, **kwargs):
        if not any(0 <= round(at * FS) - now <= FS * 2 // 5 for at in instants):
            return decide(machine, now, **kwargs)
        allow, machine.allow_breakin = machine.allow_breakin, False
        try:
            return decide(machine, now, **kwargs)
        finally:
            machine.allow_breakin = allow

    with patch.object(P4Turn, 'decide', deciding):
        yield


class Slow:
    """Every read costs `ms` while the tape is between `start` and `end`."""

    def __init__(self, start, end, ms):
        self.start, self.end, self.ms, self.stream = start, end, ms, None

    def __mul__(self, fs):
        late = self.start <= self.stream.pos / fs <= self.end
        return (self.ms / 1000 if late else BASE) * fs


@cache
def flown(name, slow=False):
    seconds, options = FLIGHTS[name]
    grant = GRANT[name]
    # A read of 70 ms over the grant's end puts its decision past the slot.
    cost = Slow(grant + .09, grant + .34, 70) if slow else BASE
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    with patch.dict(owed.FLIGHTS, {name: seconds}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}), \
            unasked(*AS_FLOWN.get(name, ())):
        return owed.replay(name, cost, **options)


def sent(probe, name):
    return [(s, e) for s, e in keyed(probe) if s > REQUEST[name]]


@pytest.mark.parametrize('slow', [False, True])
@pytest.mark.parametrize('name', FLIGHTS)
def test_the_v27_grant_draws_v13_on_its_raster_and_no_word(name, slow):
    probe = flown(name, slow)
    request = next(e for s, e in keyed(probe) if abs(s - REQUEST[name]) < .002)
    assert (request['kind'], request['status']) == (Kind.BODY, 0x40)
    turn = next(e for e in probe.link_events if e['event'] == 'turn')
    assert turn['at'] / FS == pytest.approx(GRANT[name], abs=.005)
    after = sent(probe, name)
    first, packet = after[0]
    # Class B, row 26 / rule 1, WS8EOC 12-12 02:38Z: the 104.111
    # V27 leaves admission to 104.436 despite the 70 ms read.
    missed = slow and name == 'k4msu-80-1212'
    assert first == pytest.approx(GRANT[name] + .325 + 1.25 * missed, abs=.002)
    if slow and name == 'ws8eoc-80-1212':
        admission, = [e for e in probe.link_events
                      if e['event'] == 'KeyAdmission' and e['at'] == packet['at']]
        assert admission['now_sample'] <= admission['admission_at']
    assert (packet['kind'], packet['value'], packet['header']) == (Kind.SHORT, 13, 'A')
    assert not [s for s, e in after if e['kind'] == Kind.WORD]


def test_ws8eoc_rungs_answered_with_the_granting_v27_walk_down_to_chirps():
    # On air v13 went eight times and v49 four, each drawing the gateway's
    # V27 again. A sender that hears the word it last heard has had no
    # answer: v13 A and B, v49 A and B, v53 A, then chirps on the 3.75 s
    # raster from v53/B's first sample + 1.256 (row 3, mon
    # 4005.717/4006.949); both v53 headers key without their first 46 samples.
    after = sent(flown('ws8eoc-80-1212'), 'ws8eoc-80-1212')
    shorts = [(e['value'], e['header']) for s, e in after if e['kind'] == Kind.SHORT][:6]
    assert shorts == [(13, 'A'), (13, 'B'), (49, 'A'), (49, 'B'), (53, 'A'), (53, 'B')]
    v53 = next(s for s, e in after if e['kind'] == Kind.SHORT and (e['value'], e['header']) == (53, 'B'))
    chirps = [(s, e) for s, e in after if e['kind'] == Kind.CHIRP]
    assert len(chirps) >= 5
    assert all(s == pytest.approx(v53 - 46/FS + 1.256 + 3.75 * i, abs=.002)
               for i, (s, _) in enumerate(chirps))
    # Rule 6: these 20 bytes empty the queue, as k0047's final 0x42 chirps do.
    assert all((e['status'], bytes.fromhex(e['payload'])) == (0x41, PROPOSAL) for _, e in chirps)


# K4MSU 04:44Z and WS8EOC 04:48Z, flown on the tip before these rules. At
# K4MSU the gateway granted our second request at 146.607; the read cost the
# first packet its slot, X27 took v13/A at 149.107, and our read of that word
# came after the key, so v13/B went again. The gateway then asked for the turn
# with Y27 + a 0x40 body at 150.357 and we keyed v60 into it. WS8EOC sent fill
# at 27.262 without the offer bit; we asked, and then stood silent
# under 35 V27s from 30.361.
LATER = {'k4msu-80-1212-0444': (160, dict(queued=(134.6, PROPOSAL))),
         'ws8eoc-80-1212-0448': (45, dict(queued=(26.9, PROPOSAL)))}
K4MSU_GRANT, K4MSU_REQUEST = 146.607, 150.357


class Spans:
    """Reads cost `ms` while the tape is inside one of `spans`, else BASE."""

    def __init__(self, *spans):
        self.spans, self.stream = spans, None

    def __mul__(self, fs):
        at = self.stream.pos / fs
        return next((ms / 1000 for start, end, ms in self.spans if start <= at <= end), BASE) * fs


@cache
def later(name, flown_costs=False):
    seconds, options = LATER[name]
    # Long reads far slower than a word's, as on the station computer.
    cost = Spans((120, 141, 70)) if flown_costs else BASE
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    with patch.dict(owed.FLIGHTS, {name: seconds}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}), \
            unasked(*AS_FLOWN.get(name, ())):
        return owed.replay(name, cost, **options)


@pytest.mark.parametrize('flown_costs', [False, True])
def test_k4msu_0444_a_changed_word_advances_the_granted_ladder(flown_costs):
    after = [(s, e) for s, e in keyed(later('k4msu-80-1212-0444', flown_costs)) if s > 146]
    shorts = [(s, e['value'], e['header']) for s, e in after if e['kind'] == Kind.SHORT]
    assert shorts[0][0] == pytest.approx(K4MSU_GRANT + .325, abs=.002)
    assert shorts[0][1:] == (13, 'A')
    # X27 at 149.107 took the v13 keyed before it: the tapes go on to v60.
    assert next((v, h) for s, v, h in shorts if s == pytest.approx(149.432, abs=.002)) == (60, 'A')


def test_k4msu_0444_the_gateways_request_is_granted_with_v27():
    after = [(s, e) for s, e in keyed(later('k4msu-80-1212-0444')) if s > K4MSU_REQUEST]
    assert after[0][0] == pytest.approx(K4MSU_REQUEST + .925, abs=.002)
    # Class B / rows 25/44, w0913 521.836: the renewed Y27
    # behind our ladder gets V27 even while our source is waiting.
    grant = after[0][1]
    assert (grant['kind'], grant['word'], grant.get('payload', '')) == (Kind.WORD, 'V27', '')


def test_ws8eoc_0448_fill_without_the_offer_bit_draws_the_request():
    # The flight asked here and the V27 run from 30.361 was the grant.
    probe = later('ws8eoc-80-1212-0448')
    answer = next(e for s, e in keyed(probe) if s == pytest.approx(28.187, abs=.002))
    assert (answer['kind'], answer['status']) == (Kind.BODY, 0x40)


def test_ws8eoc_0448_a_standing_v27_run_draws_v13_on_its_raster():
    # The gateway keyed V27 every 1.25 s from 30.361 to 72.861, 35 copies.
    probe = later('ws8eoc-80-1212-0448')
    shorts = [(s, e) for s, e in keyed(probe) if s > 30 and e['kind'] != Kind.WORD]
    at, first = shorts[0]
    assert (first['kind'], first['value'], first['header']) == (Kind.SHORT, 13, 'A')
    assert (at - 30.361 - .325) % 1.25 == pytest.approx(0, abs=.003)


# On air the gateway's request at 150.357 was read only as a head, and the
# ladder went on: v60/B at 150.682 into its body. From 151.607 it keyed v37
# every 1.25 s in the answer slots of our rungs, the closing short, which
# draws V27 at +0.925 on every tape (k0003 1540.461, w0913 524.336, k0006
# 1626.136, S1 115.480, S2 121.480, S5b 36.920). With that request left
# unread the replay keys the ladder as the air did. v37/A follows our own
# burst by 0.17 s and does not read on the station lane.
V37 = [152.857 + 1.25 * k for k in range(16)]


@cache
def closed_by_v37():
    word = P4Receiver._word

    def unread(receiver, audio, origin, **kwargs):
        if abs(receiver.clock.next_due - K4MSU_REQUEST * FS) < FS // 50:
            return None
        return word(receiver, audio, origin, **kwargs)

    seconds, options = LATER['k4msu-80-1212-0444']
    with patch.dict(LATER, {'k4msu-80-1212-0444': (177, options)}), \
            patch.object(P4Receiver, '_word', unread):
        return later.__wrapped__('k4msu-80-1212-0444')


def test_k4msu_0444_each_v37_in_a_rungs_answer_slot_draws_one_v27():
    probe = closed_by_v37()
    after = [(s, e) for s, e in keyed(probe) if s > 150]
    # K4MSU-80 12-20 06:32Z v60 holds through silence, 12-11 05:57Z keeps B.
    assert [s for s, _ in after[:2]] == pytest.approx([150.682, 151.932], abs=.002)
    assert [(e['kind'], e['value'], e['header']) for s, e in after[:2]] == [
        (Kind.SHORT, 60, 'B'), (Kind.SHORT, 60, 'B')]
    answers = after[2:]
    # Nothing of ours keys into a v37 we read: every key is its answer.
    assert [s for s, e in answers] == pytest.approx([at + .925 for at in V37], abs=.002)
    assert all(e['kind'] == Kind.WORD and e['state'] == 'IRS_CLOSE' for s, e in answers)
    assert answers[0][1]['word'] == 'V27'
    # An unread onset at 174.115 holds the second listening slot open until
    # the recording ends.
    assert probe.reason == 'session ceiling'


@cache
def early(ms):
    # Reads made slow from 31.6 s put the answer owed at 31.934 to v13/A
    # (31.009) a few ms behind its deadline; on air it was 1.5 ms late.
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    with patch.dict(owed.FLIGHTS, {'k4msu-80-1212-0444': 36}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}):
        return owed.replay('k4msu-80-1212-0444', Spans((31.6, 31.95, ms)), queued=(134.6, PROPOSAL))


@pytest.mark.parametrize('ms', [42, 44])
def test_k4msu_0444_an_owed_answer_a_few_ms_late_is_keyed(ms):
    # 6.4 and 10.4 ms late. SCS answers start 0.919-0.937 s after the
    # packet, 12 ms past 0.925.
    answer = [(s, e) for s, e in keyed(early(ms)) if 31.9 < s < 32]
    assert len(answer) == 1 and answer[0][1]['kind'] == Kind.WORD


def test_k4msu_0444_an_answer_later_than_any_scs_answer_is_not_keyed():
    probe = early(46)  # 14.4 ms late
    # Class B / row 13, k0003 1456.911: Rule 3 makes this c0 copy
    # readable before 30.684, so it earns X27. The original late-v13
    # refusal and its physical deadline below are unchanged.
    held, = [e for s, e in keyed(probe) if s == pytest.approx(30.684, abs=.002)]
    assert held['word'] == 'X27'
    read, = [e for e in probe.link_events if e['event'] == 'Keyed'
             and e['at'] / FS == pytest.approx(30.684, abs=.002)]
    assert read['ack_identity'] is not None and read['current_slot_accepted']
    assert any(h['kind'] == Kind.BODY and h.get('crc_ok')
               and h['onset_sample']/FS == pytest.approx(29.759, abs=.002)
               and h['received_at_sample'] < read['at'] for h in probe.heard)
    assert not [s for s, e in keyed(probe) if 31.9 < s < 32]
    assert [e for e in probe.link_events
            if e['event'] == 'Refused' and e['at'] / FS == pytest.approx(31.934, abs=.002)]


def test_a_decoded_peer_word_ends_the_long_an_unheard_burst_left_expected():
    rx = P4Receiver(FS, admitted=True, breakin=True)
    held = round(28.512 * FS)
    rx.sync_peer_watch(PeerWatch(held, round(3.75 * FS), 2., 1))
    rx.peer_watch.answer_candidates = ((held, round(3.75 * FS)),)
    rx.peer_watch.clock.cycle_s = 3.75
    v27 = round(30.361 * FS)
    rx._emit(Observation(Kind.WORD, FS, 0, v27, v27, .246, 2., .27, word='V27',
                         symbols_read=27), [])
    watch = rx.peer_watch
    assert watch.answer_candidates == ((v27, round(1.25 * FS)),)
    assert watch.clock.cycle_s == 1.25
    assert (watch.clock.next_due - v27) % round(1.25 * FS) == 0


@cache
def stale_long_grid():
    seconds, options = LATER['ws8eoc-80-1212-0448']
    with patch.dict(LATER, {'ws8eoc-80-1212-0448': (60, options)}):
        return later.__wrapped__('ws8eoc-80-1212-0448')


def test_ws8eoc_0448_v27s_a_cycle_apart_end_the_long_grid_of_an_unheard_burst():
    # The gateway keyed V27 every 1.25 s from 30.361. On air every decision
    # from 33.187 expected a long from 28.512 on a 3.75 s grid, and 29 keys
    # were refused.
    probe = stale_long_grid()
    assert [(e['kind'], e['status']) for s, e in keyed(probe) if s == pytest.approx(28.187, abs=.002)] \
        == [(Kind.BODY, 0x40)]
    refused = [e['at'] / FS for e in probe.link_events if e['event'] == 'Refused' and 31 < e['at'] / FS < 59]
    assert not refused
    # Row 26: 30.361's V27 answers the replay's repeated request at 29.437.
    # G2 takes that direct grant without waiting for the second V27.
    assert [(e['kind'], e['status']) for s, e in keyed(probe)
            if s == pytest.approx(29.437, abs=.002)] == [(Kind.BODY, 0x40)]
    after = [(s, e) for s, e in keyed(probe) if 30 < s < 59]
    at, first = after[0]
    assert at == pytest.approx(30.361 + .325, abs=.003)
    assert (first['kind'], first['value'], first['header']) == (Kind.SHORT, 13, 'A')
    assert not [s for s, e in after if e['kind'] == Kind.WORD or e['kind'] == Kind.BODY]


# K4MSU 07:27Z. Our request at 76.937 drew the gateway's counter-request at
# 77.859 and our data body went at 78.784. The gateway did not read it and
# asked again at 79.109, under our key; from 80.959 it stood on V27 every
# 1.25 s. On air the slots from 80.034 to 83.784 went empty and the body went
# again at 85.034, behind four V27s never registered.
BODY = bytes.fromhex('3b46573a20573953534a0d5b5061742d312e302e302d423246484d245d0d3b')
FIRST_BODY, FIRST_V27 = 78.784, 80.959


@cache
def k4msu_0727():
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    with patch.dict(owed.FLIGHTS, {'k4msu-80-1212-0727': 140}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}):
        # The mail client's first block, queued before the offer at 73.512.
        return owed.replay('k4msu-80-1212-0727', BASE, queued=(74.0, BODY))


def test_k4msu_0727_an_ungranted_counter_body_repeats_the_request():
    # Class B, rows 22/28/30: k0003 1460.011 -> 1460.937
    # still waits for V27. K4MSU 77.859 is a counter, not that grant.
    after = [(s, e) for s, e in keyed(k4msu_0727()) if s > 78]
    (at, body), (slot, request) = after[:2]
    assert at == pytest.approx(FIRST_BODY, abs=.002)
    assert (body['kind'], body['status'], bytes.fromhex(body['payload'])) == (Kind.BODY, 0, BODY)
    assert slot == pytest.approx(FIRST_BODY + 1.25, abs=.002)
    assert body['state'] == State.IRS_BREAKIN
    assert (request['kind'], request['status'], request['payload'], request['state']) == (
        Kind.BODY, 0x40, '', State.IRS_BREAKIN)


def test_k4msu_0727_the_v27_behind_our_first_body_draws_v13_and_no_body():
    # Class B, rows 22/26/28: V27 at 80.959 grants the outstanding
    # request; its first rung is A (k0003 1461.861 -> 1462.187).
    probe = k4msu_0727()
    after = [(s, e) for s, e in keyed(probe) if s > FIRST_V27]
    at, rung = after[0]
    assert at == pytest.approx(FIRST_V27 + .325, abs=.002)
    assert (rung['kind'], rung['value'], rung['header']) == (Kind.SHORT, 13, 'A')
    assert not [s for s, e in after if e['kind'] == Kind.BODY and e['status'] == 0]
    read = {round(e['at'] / FS, 1) for e in probe.link_events if e['event'] == 'IssAck'}
    assert {82.2, 83.5, 84.7} <= read


@cache
def k4msu_0727_slow():
    # Reads 70 ms long over two chirp decisions put them past their
    # deadline, as on air at 107.209 and 114.708 (17-19 ms late).
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    with patch.dict(owed.FLIGHTS, {'k4msu-80-1212-0727': 112}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}):
        return owed.replay('k4msu-80-1212-0727', Spans((93.3, 93.76, 70), (100.8, 101.26, 70)),
                           queued=(74.0, BODY))


def test_k4msu_0727_a_late_read_costs_no_chirp_slot():
    # Chirps repeat every 3.75 s with no gap (o0802 1723.666 on, mon
    # 4008.223-4015.725); a read that ends past the decision keys the repeat
    # it left the machine holding.
    chirps = [s for s, e in keyed(k4msu_0727_slow()) if e['kind'] == Kind.CHIRP]
    assert len(chirps) >= 6
    assert all(b - a == pytest.approx(3.75, abs=.002) for a, b in zip(chirps, chirps[1:]))


def test_k4msu_0727_closing_v37_repeats_on_b():
    # v37 follows only the word that takes the 0x20 body, which this tape's U27
    # run never does, so the exchange is scripted.
    m, _ = granted('none')
    answered(m, 'V27')
    m._requeue()
    m._body(m._own_slot(), 0x20, State.ISS_CLOSE)
    m.keyed()
    shorts = [answered(m, 'X27')]
    while m.state == State.ISS_CLOSE:
        m.silence(shorts[-1].stream_sample + round(1.25 * FS) - m.lead)
        if m.state == State.ISS_CLOSE:
            shorts.append(m.keyed())
    assert {p.value for p in shorts} == {37}
    closing = [p.header for p in shorts]
    assert closing == ['A', 'B', 'B']


def test_k4msu_0727_only_v27_grants_the_counter_request():
    # Class B, rows 22/26/28: the 77.859 counter permits our
    # 78.784 body; V27 at 80.959 grants the sending turn.
    turns = [e for e in k4msu_0727().link_events if e['event'] == 'turn']
    assert turns and (turns[0]['word'], turns[0]['at']/FS) == ('V27', pytest.approx(80.959, abs=.002))


# K4MSU 12:52Z and WS8EOC 12:59Z. The host's stream: the proposal, queued
# before the gateway's offer at 71.008, and the message once FS Y was read
# at 103.651. On air the proposal's tail went again at 89.383, 125.582 and
# 138.082 after the gateway had taken it.
def host_stream(name):
    capture = OPERATOR_DATA / 'captures' / flights.CAPTURES[name]
    recorded = json.loads(require_input(capture / 'p4-probe.json').read_text())
    longs = [bytes.fromhex(e['payload']) for e in recorded['emissions']
             if e.get('kind') == 'long' and e.get('payload')]
    proposal = longs[0] + longs[1]
    message, last = b'', None
    for payload in longs[2:]:
        if payload != last:
            message += payload
        last = payload
    tail = longs[1]
    assert message.startswith(tail)
    return proposal, message[len(tail):]


@cache
def k4msu_1252(seconds=110, cost=BASE):
    proposal, message = host_stream('k4msu-80-1212-1252')
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    delivered, feed = [], P4Host._feed

    def deliver(host, field):
        payload = feed(host, field)
        delivered.append(payload)
        return payload

    with patch.dict(owed.FLIGHTS, {'k4msu-80-1212-1252': seconds}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}), \
            patch.object(P4Host, '_feed', deliver):
        probe = owed.replay('k4msu-80-1212-1252', cost,
                            queue=((70.0, proposal), (104.5, message)))
    return probe, b''.join(delivered)


def test_k4msu_1252_the_y27_body_after_our_offer_takes_the_long_and_the_turn():
    # Our long c3 0x43 at 85.033 carried the offer bit. The gateway's Y27 +
    # data body at 88.458 took it and the turn; the offerer answers a data
    # body with V27 at +0.925 and keys nothing of its own (k0003 1468.437 ->
    # 1471.861, 1477.460 -> 1480.887; data bodies drew V27 at 1461.861 and
    # 1474.634). On air we read only its head, kept the long's bytes queued
    # and keyed them again in a body at 89.383.
    probe, delivered = k4msu_1252()
    ack = next(e for e in probe.link_events if e['event'] == 'IssAck'
               and e['at'] / FS == pytest.approx(88.458, abs=.003))
    assert ack['verdict'] == 'ack'
    assert b';PM: W9SSJ 4QPLKVUTFSPY 561 sau' in delivered
    after = [(s, e) for s, e in keyed(probe) if 85.1 < s < 91]
    assert after and after[0][0] == pytest.approx(89.383, abs=.002)
    assert (after[0][1]['kind'], after[0][1]['word']) == (Kind.WORD, 'V27')
    assert not [s for s, e in after if e['kind'] == Kind.BODY]


def test_k4msu_1252_no_proposal_byte_goes_twice():
    proposal, _ = host_stream('k4msu-80-1212-1252')
    probe, _ = k4msu_1252()
    sent_after = [bytes.fromhex(e['payload']) for s, e in keyed(probe) if s > 85.1 and e.get('payload')]
    assert not [p for p in sent_after if p and p in proposal or b'FC EM' in p]


@pytest.fixture(autouse=True)
def cold_permutation_cache(monkeypatch):
    # These replays must not depend on this machine's SL6-10 permutation
    # cache: with it cold the speed ladder tops out at SL5, as on any host
    # that has not prewarmed.
    monkeypatch.setattr(p4longrates, 'available', lambda level: level == 5)


@cache
def k4msu_1252_as_flown(seconds=230):
    # The flight's own path to 89.383: the Y27 body at 88.458 unread and the
    # long it answered kept, so the gateway's later bursts answer the keys
    # they answered on air.
    after = P4Receiver._body
    receive_y27 = getattr(P4Turn, '_receive_y27', None)

    def recorded_prefix(machine, reg):
        # Class B / captured 88.458 -> 89.383 counter prelude:
        # the suffix answers that old BODY, not the new row-25 V27.
        if abs(reg.observation.stream_sample-round(88.458*FS)) < FS//50:
            return
        return receive_y27(machine, reg) if receive_y27 is not None else None

    def unread(receiver, head, frame, *args, **kwargs):
        if abs(head.stream_sample - round(88.458 * FS)) < FS // 50:
            return None
        return after(receiver, head, frame, *args, **kwargs)

    # The flight kept SL3 c2 under U27 at 134.007 and 137.756, and the gateway
    # took its third copy; every later word answers that path.
    with patch.object(P4Turn, '_offer_taken', lambda machine, obs: False), \
            patch.object(P4Turn, '_request_takes', lambda machine, obs: False), \
            patch.object(P4Turn, '_held_u27_lowers', lambda machine, word, at: False), \
            patch.object(P4Turn, '_receive_y27', recorded_prefix, create=True), \
            patch.object(P4Receiver, '_body', unread):
        return k4msu_1252.__wrapped__(seconds)


def test_k4msu_1252_a_plain_word_to_our_last_long_draws_fill_offering_the_turn():
    # Class B, S2 63-86: the old unconditional post-T plain takes made
    # this counterfactual suffix finish at 164.332 in SL5. Opposite V
    # now retains the trial source; empty-trial lowering is inference.
    probe, _ = k4msu_1252_as_flown()
    tail = host_stream('k4msu-80-1212-1252')[1][-30:]
    final = [(s, e) for s, e in keyed(probe, Kind.LONG)
             if s > 180 and e['status'] & 0x60 == 0x40 and e.get('payload')]
    assert [s for s, _ in final] == pytest.approx([190.582, 194.332, 198.082], abs=.002)
    assert [(e['level'], e['status'], bytes.fromhex(e['payload'])) for _, e in final] == [
        (4, 0x42, tail), (4, 0x42, tail), (3, 0x42, tail)]
    after = [(s, e) for s, e in keyed(probe) if s > 199]
    assert all(not bytes.fromhex(e.get('payload') or '') for _, e in after)
    assert [(e['kind'], e['level'], e['status']) for _, e in after[:3]] == [
        (Kind.LONG, 3, 0x43), (Kind.LONG, 4, 0x40), (Kind.LONG, 4, 0x40)]
    # Z27 at 216.504 leaves the empty offer's c0 untaken. The idle short
    # at c0 is v14 (S5a 13.538), held under Z27 and silence.
    assert [s for s, _ in after[3:]] == pytest.approx(
        [213.082 + 1.25*k for k in range(14)], abs=.002)
    assert [(e['kind'], e['value'], e['status']) for _, e in after[3:]] == (
        [(Kind.NORMAL, None, 0x40)]*4 + [(Kind.SHORT, 14, 0)]*10)
    assert any(e['event'] == 'IssAck' and e['word'] == 'V27'
               and e['at']/FS == pytest.approx(212.754, abs=.003)
               and e['verdict'] == 'refused' for e in probe.link_events)


def test_k4msu_1252_a_second_t27_to_a_long_draws_the_same_bytes_again():
    # The same word twice running leaves the packet untaken, T27 included:
    # S2 67.460 NL c1 under a repeated T27 went again bit-identical at 71.210,
    # and every repeated T27 on tape (k0003 1517.738, S2 5.610) drew a re-send.
    probe, _ = k4msu_1252_as_flown()
    longs = [e for s, e in keyed(probe, Kind.LONG) if s > 140]
    at = {e['at'] for e in longs}
    again = [e['responds_to'] for e in probe.link_events if e['event'] == 'IssAck'
             and e['word'] == e['heard'] == 'T27' and e['responds_to'] in at]
    assert again
    for sent_at in again:
        before = next(e for e in longs if e['at'] == sent_at)
        after = next(e for e in longs if e['at'] > sent_at)
        assert (after['status'], after['payload']) == (before['status'], before['payload'])


# WS8EOC 40 m 14:33Z. The gateway offered at 31.009 and 32.259; our requests
# went at 33.184 and 36.934, and it answered the second with its own Y27 +
# body at 37.859, status 0x00 fill. On air we keyed V27 there and gave the
# turn back with our proposal queued.
@cache
def ws8eoc_1433(seconds=44):
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    with patch.dict(owed.FLIGHTS, {'ws8eoc-40-1212-1433': seconds}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}):
        return owed.replay('ws8eoc-40-1212-1433', BASE, queued=(32.5, BODY))


def test_ws8eoc_1433_the_counter_body_after_our_request_draws_our_data_body():
    # After our request the peer's Y27 + body is its counter whatever its
    # status; the requester's data body goes 0.925 s after it (k0003
    # 1460.937).
    probe = ws8eoc_1433()
    after = [(s, e) for s, e in keyed(probe) if 33 < s < 40]
    requests = [s for s, e in after if e['kind'] == Kind.BODY and e['status'] == 0x40]
    assert requests[0] == pytest.approx(33.184, abs=.002)
    assert requests[-1] == pytest.approx(36.934, abs=.002)
    at, body = next((s, e) for s, e in after if s > 37.9)
    assert at == pytest.approx(37.859 + .925, abs=.002)
    assert (body['kind'], body['status'], bytes.fromhex(body['payload'])) == (Kind.BODY, 0, BODY)


# WS8EOC 40 m 14:28Z. The gateway's c3 at 18.511 carried "CMS via WS8EOC >"
# and padding, status 0x03. The flight acknowledged it with X27 at 19.436 and
# every repeat after with a word, and the gateway repeated it to the end.
@cache
def ws8eoc_1428(seconds=24):
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    with patch.dict(owed.FLIGHTS, {'ws8eoc-40-1212-1428': seconds}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}):
        return owed.replay('ws8eoc-40-1212-1428', BASE, queued=(18.6, PROPOSAL))


def test_ws8eoc_1428_the_part_filled_packet_draws_the_request():
    probe = ws8eoc_1428()
    at, request = next((s, e) for s, e in keyed(probe) if s > 19)
    assert at == pytest.approx(18.511 + .925, abs=.002)
    assert (request['kind'], request['status'], request['state']) == (Kind.BODY, 0x40, 'IRS_BREAKIN')
