# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The 2026-12-12 40 m flights at 19:01Z (WS8EOC), 19:03Z (K4MSU) and 19:08Z
(VE3KPG), replayed."""

from contextlib import ExitStack
from dataclasses import replace
from functools import cache
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import p4frame, p4waveforms
from hfmodem.shrike.p4observation import Observation
from hfmodem.shrike.p4turn import CloseContext, Kind, P4Turn, Proposal, State
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed
from hfmodem.tests.shrike import test_p4_v27_turn_1204 as turn_1204
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.tests.shrike.test_p4_offered_turn_1128 import step
from hfmodem.tests.shrike.test_p4_client_turn_1125 import SID, STOCK, answer, client, hear, hear_body, \
    request_after_normal
from hfmodem.tests.shrike.test_p4_flights_1211 import keyed
from hfmodem.tests.shrike.test_p4_owed_slots_1210 import BASE, FS
from hfmodem.shrike.p4receiver import P4Receiver
from hfmodem.tests.shrike.test_p4turn import machine, word

CAPTURES = {
    'ws8eoc-40-1212-1901': 'onair-20261212T190110210869Z-0da439ba-41e8-4d95-9071-5a3865e523da',
    'k4msu-40-1212-1903': 'onair-20261212T190347824269Z-23b5197c-cfd2-4a4a-910f-4dafd158050d',
    've3kpg-40-1212-1908': 'onair-20261212T190814998104Z-5999cf50-376c-4613-8aea-d0583175f85b',
    've3kpg-40-1212-1932': 'onair-20261212T193212675406Z-e24b668d-cde5-4bc4-85a8-7ae0e938016e',
    've3kpg-40-1212-1939': 'onair-20261212T193912931533Z-ea8805f4-eefe-4254-9693-51b86f34e324',
    'ws8eoc-40-1212-2131': 'onair-20261212T213104884694Z-dc8fe810-65eb-4bc6-ae8d-dc707551aae2',
    'ws8eoc-40-1212-2111': 'onair-20261212T211143953620Z-62d9c043-1a30-41be-a9e0-294038fc9a12',
}
# The client's turn as its log has it; the flight keyed its first 31 bytes.
PROPOSAL = (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 77363389\r; WS8EOC DE W9SSJ (EN63BC)\r'
            b'FC EM 2A919RF7NL3Y 575 427 0\rF> BF\r')
VE3KPG = (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 55069318\r; VE3KPG DE W9SSJ (EN63BC)\r'
          b'FC EM HM6B6DXPB5P7 575 429 0\rF> 9B\r')
WS8EOC_2131 = (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 33628738\r; WS8EOC DE W9SSJ (EN63BC)\r'
               b'FC EM GOWERV6GXABW 575 429 0\rF> 3F\r')
# 19:32Z logged only the 31 bytes it keyed; the turn is 19:08Z's form.
QUEUE = {'ws8eoc-40-1212-1901': ((29.5, PROPOSAL),), 've3kpg-40-1212-1908': ((52.0, VE3KPG),),
         've3kpg-40-1212-1932': ((42.0, VE3KPG),), 've3kpg-40-1212-1939': ((50.5, VE3KPG),),
         'ws8eoc-40-1212-2131': ((15.0, WS8EOC_2131),)}


def n(seconds):
    return round(seconds * FS)


class Station:
    """The station computer's clock: each waveform render costs what it costs
    there (one cycle's preparation ran 376 ms at WS8EOC 19:01Z 44.07), a key
    returns 87 ms after its audio ends (PTT 0.885 s for 0.798 s), each read
    costs `read` and from link second `after` captured audio arrives `lag`
    behind the clock."""
    MS = {'robust_long': 6.5, 'entry_packet': 6.8}
    TAIL = .087

    def __init__(self, read=BASE, lag=0., after=0.):
        self.stream, self.read, self.lag, self.after = None, read, lag, after

    def __mul__(self, fs):
        return self.read * fs

    def patches(self):
        def charged(module, name):
            build = getattr(module, name)

            def render(*args, **kwargs):
                if self.stream is not None:
                    self.stream.wall = self.stream.sample_now() + n(self.MS.get(name, 1.6) / 1000)
                return build(*args, **kwargs)
            return patch.object(module, name, render)

        transmit = flights.Tx._tx

        def keyed(tx, audio, what):
            transmit(tx, audio, what)
            tx.peer.wall = max(tx.peer.wall, tx.tx_end + n(self.TAIL))
        take = flights.Stream.take_until

        def behind(stream, end):
            part = take(stream, end)
            if stream.pos >= n(self.after):
                stream.wall = max(stream.wall, stream.pos + n(self.lag))
            return part
        return [patch.object(flights.Stream, 'take_until', behind),
                charged(p4waveforms.p4robustlongtx, 'robust_long'),
                charged(p4waveforms.p4chirp, 'entry_packet'),
                charged(p4waveforms.p4robusttx, 'robust_short'),
                charged(p4waveforms.p4shorttx, 'short_packet'),
                charged(p4waveforms.p4breakintx, 'changeover_packet'),
                patch.object(flights.Tx, '_tx', keyed)]


@cache
def flown(name, seconds, cost=BASE):
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0, False,
                        30., round(30 * FS / 1000), 'replay lead', '', '', 7.)
    preset = flights.preset
    with patch.dict(flights.CAPTURES, CAPTURES), patch.dict(owed.FLIGHTS, {name: seconds}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'preset', lambda: {**preset(), 'tx_timing_plan': plan}), \
            ExitStack() as stack:
        for charge in (cost.patches() if isinstance(cost, Station) else ()):
            stack.enter_context(charge)
        return owed.replay(name, cost, queue=QUEUE.get(name))


def sent(probe, start=0., end=1e9):
    return [(s, e) for s, e in keyed(probe) if start <= s < end]


@pytest.mark.slow
def test_ws8eoc_1901_waveform_renders_cost_no_slot():
    # On air a 399 ms render before the reads cost the answer at 32.539 and the
    # held word at 33.188; at 44.07 one of 376 ms cost the slot at 44.387.
    probe = flown('ws8eoc-40-1212-1901', 46, Station())
    decisions = [e for e in probe.link_events if e['event'] == 'Decision' and e['at'] > n(29)]
    assert decisions
    assert not [e for e in decisions if e['missed_slots']]
    assert not [e for e in probe.link_events if e['event'] == 'Refused' and e['reason'] == 'deadline']
    assert sum(e['work_ms'].get('prepare_idle', 0) for e in decisions) > 300


@pytest.mark.slow
def test_ws8eoc_1901_requests_across_our_refused_keys_are_answered_in_their_slots():
    # The gateway's bodies at 34.112 and 40.962 each crossed a key of ours that
    # was refused. Rule 1: each draws its answer at +0.925.
    probe = flown('ws8eoc-40-1212-1901', 46, Station())
    refused = [e['at'] for e in probe.link_events if e['event'] == 'Refused']
    assert abs(refused[0] - n(33.789)) <= 48
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    for asked in (34.112, 35.362):
        key, = [e for e in keys if abs(e['at'] - n(asked + .925)) <= 48]
        assert (key['kind'], key['word']) == (Kind.WORD, 'V27')
    # Row 28: 40.962 is the 38.464 counter again, on its own slots. It never
    # heard our body at 39.389, which goes again; on air the body in answer to
    # the next repeat (43.137) drew X27 at 44.062.
    first, again = [next(e for s, e in sent(probe) if abs(s - at) < .002)
                    for at in (39.389, 40.962 + .925)]
    assert first['payload'] and (first['kind'], first['status'], first['payload']) == (
        again['kind'], again['status'], again['payload'])


@pytest.mark.parametrize('name,seconds,answers', [
    ('ve3kpg-40-1212-1939', 125, [3.424, 3.424, 3.424, 3.424, 3.425]),
    ('ve3kpg-40-1212-1908', 110, [3.422, 3.422])], ids=['long', 'chirp'])
def test_answers_40_ms_later_are_read_and_cost_no_slot(name, seconds, answers, monkeypatch):
    def long_class(probe):
        return [s for s, e in keyed(probe) if e['kind'] in (Kind.LONG, Kind.CHIRP)]

    near = flown(name, seconds, .03)
    first = long_class(near)[0]
    tape = owed.tape

    def distant(*args, **kwargs):
        # The gateway moves 40 ms away while our first long is on the air.
        audio, at = tape(*args, **kwargs), n(first + 1)
        return np.concatenate((audio[:at], np.zeros(n(.040), audio.dtype), audio[at:]))
    monkeypatch.setattr(owed, 'tape', distant)
    far = flown.__wrapped__(name, seconds, .03)
    sent_at = long_class(far)
    assert sent_at == long_class(near)
    read = [h['onset_sample']/FS-s for s in sent_at for h in far.heard
            if h['kind'] == Kind.WORD and not h['provisional'] and 3.3 < h['onset_sample']/FS-s < 3.6]
    assert read == pytest.approx([a+.040 for a in answers], abs=.002)
    assert not owed.unkeyed(far)
    assert not [e for e in far.link_events if e['event'] == 'Refused']


def first_body(ack_word, *, partial=False):
    """Our first body answering the gateway's 0x40 counter, and
    `ack_word` 0.925 s after it."""
    m, a, rx = client(data='long')
    request_after_normal(m, rx)
    grant = n(1460)
    hear_body(m, rx, grant, b'', 0x40)
    body = answer(m, rx, grant)
    obs = word(ack_word, body.stream_sample + n(.925), partial=partial,
               responds_to=None).observation
    obs = replace(obs, symbols_read=20 if partial else 27)
    hear(m, rx, obs)
    return m, a, body


def test_x27_to_our_first_body_draws_the_next_bytes_in_a_normal_short_at_c1():
    # k0003 1456.911 body, X27 1457.837, NS c1 1458.161; S1 109.549 -> 110.800;
    # B1 22:51.217; W 59:52.177 -> 59:53.427: the next counter, the next bytes,
    # 1.250 s after the body.
    m, a, body = first_body('X27')
    # Rows 22/28: the counter permits this body; X27 is the taking word.
    assert (body.kind, body.status, body.state) == (Kind.BODY, 0, State.IRS_BREAKIN)
    p = m.decide(body.stream_sample + n(1.25) - m.lead)
    assert (p.kind, p.state, p.status & 3, p.header) == (Kind.NORMAL, State.ISS_DATA, 1, 'A')
    assert p.stream_sample == body.stream_sample + n(1.25)
    assert p.payload == SID[len(body.payload):len(body.payload) + 40]
    assert a.tx_acked_bytes == len(body.payload)


def test_a_provisional_x27_keys_the_normal_short_ahead_of_its_whole_read():
    m, _, body = first_body('X27', partial=True)
    p = m._next
    assert (p.kind, p.status & 3, p.stream_sample) == (Kind.NORMAL, 1, body.stream_sample + n(1.25))


def test_v27_to_our_first_body_draws_v13_and_the_bytes_again_behind_the_ladder():
    # Class B / row 14: k0003 1460.937 body, V27 grant at 1461.861,
    # v13 at 1462.187; the long replays its prefix (1473.710 -> 1477.460).
    m, a, body = first_body('V27')
    p = m.decide(body.stream_sample + n(1.25) - m.lead)
    assert (p.kind, p.state, p.value) == (Kind.SHORT, State.ISS_LADDER, 13)
    assert a.tx_acked_bytes == 0
    for answer_word in ('X27', 'U27'):
        sent = m.keyed(p.stream_sample)
        onset = sent.stream_sample+n(.925)
        m.observe(word(answer_word, onset, extent=.245,
                       responds_to=sent.stream_sample), now=onset+n(.245))
        p = m.decide(sent.stream_sample+n(1.25)-m.lead)
    assert (p.kind, p.status & 3, p.payload) == (Kind.LONG, 2, SID)
    assert p.payload.startswith(body.payload)
    assert a.tx_acked_bytes == 0
    sent = m.keyed(p.stream_sample)
    onset = sent.stream_sample+n(3.425)
    m.observe(word('X27', onset, extent=.245,
                   responds_to=sent.stream_sample), now=onset+n(.245))
    assert a.tx_acked_bytes == len(SID)


@pytest.mark.slow
def test_ve3kpg_1908_v27_to_our_bare_y27_is_the_grant_and_v13_follows_it():
    # VE3KPG's long c3 at 49.767 (no offer bit) drew our Y27 at 53.192; its V27
    # at 54.118 granted it and stood on that raster. The granted side keys
    # v13/A 0.317-0.331 s after the V27 and a short every 1.25 s from there
    # (k0003 1462.187, 1474.961; S2 9.032).
    probe = flown('ve3kpg-40-1212-1908', 62)
    request = next(e for s, e in sent(probe, 53.1, 53.3))
    assert (request['kind'], request['word']) == (Kind.WORD, 'Y27')
    turn = next(e for e in probe.link_events if e['event'] == 'turn' and e['at'] > n(53))
    assert turn['at'] / FS == pytest.approx(54.118, abs=.005)
    after = sent(probe, 53.3, 60.5)
    assert [s for s, _ in after] == pytest.approx([54.118 + .325 + 1.25 * k for k in range(5)], abs=.003)
    assert (after[0][1]['kind'], after[0][1]['value'], after[0][1]['header']) == (Kind.SHORT, 13, 'A')
    assert all(e['kind'] == Kind.SHORT for _, e in after)


@pytest.mark.slow
def test_ve3kpg_1908_a_late_read_word_never_costs_the_repeat_its_slot():
    # On air the captured audio ran 19-23 ms behind the clock: U27 to each chirp
    # ended 83 ms before our next slot and was read too late to key it, so the
    # chirp went every 7.5 s (79.442 ... 116.942 skipped) and the close's v37
    # every 2.5 s (123.192 ... 133.192 skipped). Long-class packets go every
    # 3.750 s, shorts every 1.250 s; the repeat is committed on time.
    decide = P4Turn.decide

    def closing(machine, now, **kwargs):
        # Row 34 keeps the taped U27 peer up past seven chirps. Request
        # an operator close explicitly to retain the v37 timing proof.
        if now >= n(88) and machine.operator_close_requested is None:
            machine.finish_application(now, operator=True)
        return decide(machine, now, **kwargs)

    with patch.object(P4Turn, 'decide', closing):
        probe = flown('ve3kpg-40-1212-1908', 100, Station(lag=.040, after=62))
    chirps = [s for s, e in sent(probe, 60, 100) if e['kind'] == Kind.CHIRP]
    closing = [(s, e) for s, e in sent(probe, 60, 100) if e['state'] == State.ISS_CLOSE]
    close = [s for s, _ in closing]
    # Row 3's v53/B shifts this replay off the flown 19:08Z long phase.
    # No changed word takes the 0x20 body (row 2), so it goes again in every slot
    # and v37 never follows (row 49 keys v37 to the word that takes it).
    assert len(chirps) >= 5
    assert len(closing) >= 7 and all(
        (e['kind'], e['status'] & 0x60) == (Kind.BODY, 0x20) for _, e in closing)
    # The gateway's U27 is the one it held through the chirps: no new word.
    assert {h['word'] for h in probe.heard if h['kind'] == Kind.WORD and h['word'] is not None
            and not h['provisional'] and close[0] * FS <= h['onset_sample']} == {'U27'}
    assert np.diff(chirps) == pytest.approx([3.75] * (len(chirps) - 1), abs=.003)
    assert np.diff(close) == pytest.approx([1.25] * (len(close) - 1), abs=.003)


def _walk_to_the_long(m, p, words):
    for w in words:
        m.keyed(p.stream_sample)
        m.observe(word(w, p.stream_sample + n(.925), responds_to=p.stream_sample),
                  now=p.stream_sample + n(1.2) - m.lead)
        p = m.decide(p.stream_sample + n(1.25) - m.lead)
    return p


def test_t27_to_our_body_takes_it_and_steps_the_next_bytes_up_a_form():
    # Class B, row 15 / rule 4: no SCS sender tape covers body T27. Taped T27
    # to a short-class packet draws the next short form up (k0003 1486.810
    # -> 1488.061, S2 4.362 -> 5.610): S1 88.680's SL6 above row 13's SL5.
    # VE3KPG-40 12-17 15:36Z and 12-18 16:42Z never read the long.
    m, a, body = first_body('T27')
    assert a.tx_acked_bytes == len(body.payload)
    p = m.decide(body.stream_sample + n(1.25) - m.lead)
    assert (p.kind, p.level, p.stream_sample) == (Kind.NORMAL, 6, body.stream_sample + n(1.25))
    assert p.status & 3 == 1 and p.payload == SID[31:31 + 84]
    first = p
    # Row 2: an unchanged T27 repeats the short on B (S2 5.610 -> 6.840).
    p = _walk_to_the_long(m, p, ('T27',))
    assert (p.kind, p.level, p.status, p.payload, p.header) == (
        Kind.NORMAL, 6, first.status, first.payload, 'B')
    assert p.repeat and p.stream_sample == first.stream_sample + n(1.25)
    assert a.tx_acked_bytes == len(body.payload)


def test_t27_again_to_our_normal_short_repeats_it_once_then_lowers_it():
    # Rule 3, S2 5.610: a repeated T27 takes nothing. Row 17 has no
    # changed-T27 SCS tape; the keyable short ceiling is the normal short.
    # Stock keys a form twice, then lowers it at its counter (S2
    # 67.460-74.960); a normal short's descent is announced behind v8.
    m, a, body = first_body('X27')
    p = m.decide(body.stream_sample + n(1.25) - m.lead)
    assert (p.kind, p.status & 3, p.payload) == (Kind.NORMAL, 1, SID[31:])
    m._heard = 'T27'
    p = _walk_to_the_long(m, p, ('T27',))
    assert (p.kind, p.level, p.status, p.payload) == (Kind.NORMAL, None, 0x41, SID[31:])
    assert p.header == 'B' and p.repeat
    p = _walk_to_the_long(m, p, ('T27',))
    assert (p.kind, p.value, p.header, p.repeat) == (Kind.SHORT, 8, 'A', False)
    assert a.tx_acked_bytes == len(body.payload) and m.counter == 1


@pytest.mark.slow
def test_ve3kpg_1932_t27_to_our_body_draws_the_next_form_at_body_plus_1250():
    # Our body at 45.041 into VE3KPG's Y27 + fill grant drew T27 at 45.967; the
    # flight selected nothing and keyed none of 46.291-50.041 while the gateway
    # stood T27 every 1.25 s (47.217, 48.465, 49.717).
    # Class B, row 15 / rule 4: that T27 asked for the next form up. Taped T27
    # to a short-class packet draws the next short form (k0003 1486.810 ->
    # 1488.061, S2 4.362 -> 5.610): S1 88.680's SL6 above row 13's SL5.
    # VE3KPG-40 12-17 15:36Z and 12-18 16:42Z never read the long.
    probe = flown('ve3kpg-40-1212-1932', 48)
    (_, body), (at, nxt) = sent(probe, 45, 46.5)
    assert (body['kind'], body['status'], body['payload']) == (Kind.BODY, 0, VE3KPG[:31].hex())
    assert at == pytest.approx(45.041 + 1.25, abs=.003)
    assert (nxt['kind'], nxt['level'], nxt['status']) == (Kind.NORMAL, 6, 0x41)
    assert bytes.fromhex(nxt['payload']) == VE3KPG[31:]
    ack = next(e for e in probe.link_events if e['event'] == 'IssAck' and e['at'] > n(45.9))
    assert (ack['word'], ack['verdict']) == ('T27', 'ack')


def test_a_v27_run_behind_our_close_with_bytes_queued_hands_us_the_turn():
    # VE3KPG-40 12-12 19:32Z: our chirps refused twice, the close at 70.041
    # requeued the mail and the gateway took the turn; behind our request it
    # stood V27 every 1.25 s from 81.566 to the end of the link and we keyed
    # V27 back to each. Bytes queued, the run is the turn: v13/A 0.325 s
    # after the V27.
    m, a, rx = turn_1204.after_control(ready=True)
    turn_1204.first_word(m, rx)
    m.close_context = CloseContext('data refused twice by Z27', False, bytes(m.outbox.arq._outbuf),
                                   m.outbox.inflight, m.last.stream_sample, m._wall_clock(),
                                   m.last.stream_sample + n(60))
    turn_1204.hear_v27(m, rx, turn_1204.META['local_words'][1])
    due = m.last.stream_sample + n(1.25)
    short = turn_1204.key(m, rx, due)
    assert (short.kind, short.value, short.header, short.stream_sample) == (Kind.SHORT, 13, 'A', due)
    assert m.close_context is None and not m.app_done


def test_a_whole_t27_read_behind_a_keyed_fill_long_settles_without_lending_bytes():
    # VE3KPG-40 12-12 19:39Z: T27 at 70.367 took our last long (0x40), the
    # fill long c1 0x41 keyed at 74.443 on the provisional T27 at 74.116, and
    # the whole read behind the key ended the session: a fill lends no bytes.
    m, a, rx = client(data='long')
    request_after_normal(m, rx)
    grant = n(1460)
    hear_body(m, rx, grant, b'', 0x40)
    p = answer(m, rx, grant)
    for answer_word in ('V27', 'X27', 'U27'):
        p = step(m, rx, answer_word, p)
    # Class B / row 14: V27 grants, and the long replays the body prefix
    # from byte zero (k0003 1473.710 -> 1477.460).
    assert a.tx_acked_bytes == 0
    assert (p.kind, p.status & 0x40, p.payload) == (Kind.LONG, 0x40, SID)
    onset = p.stream_sample + n(3.424)
    hear(m, rx, word('T27', onset, partial=True, responds_to=None).observation)
    fill = m.decide(onset + n(.15))
    assert (fill.kind, fill.status, fill.payload, fill.stream_sample) == (
        Kind.LONG, 0x40 | (p.status + 1) & 3, b'', p.stream_sample + n(3.75))
    m.keyed(fill.stream_sample)
    rx.note_emission(Emission(fill.kind, Role.ISS, fill.stream_sample, 3.28))
    whole = rx.register(word('T27', onset, extent=.245, responds_to=None).observation)
    m.observe(whole, now=fill.stream_sample + n(.1))
    assert a.tx_acked_bytes == len(SID)
    due = fill.stream_sample + n(3.75)
    m.silence(due - m.lead)
    again = m.decide(due - m.lead)
    assert (again.kind, again.status, again.payload, again.stream_sample) == (
        Kind.LONG, fill.status, b'', due)


@pytest.mark.slow
def test_a_fault_choosing_a_packet_repeats_the_last_one_and_the_link_runs_on():
    decide, fired = P4Turn.decide, []

    def faulty(m, now):
        if not fired and now > n(57) and m.last is not None and m.last.kind == Kind.SHORT:
            fired.append(m.last)
            raise ValueError('field capacity must be positive')
        return decide(m, now)
    with patch.object(P4Turn, 'decide', faulty):
        probe = flown('ve3kpg-40-1212-1908', 63)
    assert fired
    fault = next(e for e in probe.link_events if e['event'] == 'slot-fault')
    at, again = next((s, e) for s, e in sent(probe) if s * FS > fault['at'])
    assert (again['kind'], again['value']) == (Kind.SHORT, fired[0].value)
    assert at == pytest.approx(fired[0].stream_sample / FS + 1.25, abs=.003)
    assert sent(probe, at + .1)


@pytest.mark.slow
def test_ve3kpg_1939_u27_read_past_the_decision_draws_the_long_behind_v60():
    # U27 to our v60 at 54.443 was read 20 ms past the decision for 55.693;
    # the slot keyed v60 again and so did five more while the gateway kept
    # its long raster (U27 at 59.117, 62.867). On tape the long follows the
    # announcing short 1.250 s behind it (k0003 1463.437 -> 1464.688).
    probe = flown('ve3kpg-40-1212-1939', 62, Station(lag=.035, after=50))
    rung = [s for s, e in sent(probe, 53, 62) if e['kind'] == Kind.SHORT and e['value'] == 60]
    longs = [s for s, e in sent(probe, 53, 62) if e['kind'] == Kind.LONG]
    assert rung == pytest.approx([54.443], abs=.003)
    assert longs == pytest.approx([55.693, 59.443], abs=.003)


def test_k4msu_1935_a_failed_client_still_answers_the_packet_it_owes():
    # K4MSU-40 12-12 19:35Z: the greeting's normal c0 at 27.264 (CRC valid)
    # came after c2; the mail client failed on the counter gap while the
    # answer was owed, and 28.189 went unkeyed. The link answers every packet
    # it received; the failure is carried out in its own turn.
    m, _ = machine(role='irs', data='long', managed_application=True, prekey_lead=.025, **STOCK)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    onset = n(27.264)
    data = bytes.fromhex('4232465749484a4d245d0d3b50513a2032363431313230330d434d5320766961204b344d5355203e')
    frame = p4frame.decode_field(p4frame.encode_field(data, p4frame.Status.from_byte(0)), data_bytes=40)
    hear(m, rx, Observation(Kind.NORMAL, FS, 0, onset, onset, .798, 0., .68, frame=frame))
    m.finish_application(onset + n(.82), 'lost part of the gateway greeting (counter gap)')
    due = onset + round(m.t[Kind.NORMAL] * FS)
    p = m.decide(due - m.lead)
    assert (p.kind, p.state, p.stream_sample) == (Kind.WORD, State.IRS_ANSWER, due)


def test_the_packet_that_empties_the_queue_offers_the_turn_and_a_plain_word_keeps_it():
    # The last data packet carries the offer bit (k0003 robust long 0x43, S2
    # 0x41). VE3KPG 19:56Z keyed it 0x02 and then empty normals 0x03, 0x03,
    # 0x00. A plain word to the offer leaves us the turn and the idle rungs:
    # v13, 12, 11, 10 behind a c0 packet (k0003 1482.737 V27 -> 1483.060).
    # A short carries the next counter, so a c1 packet is followed by v12.
    m, a, body = first_body('X27')
    p = m.decide(body.stream_sample + n(1.25) - m.lead)
    assert (p.kind, p.status, p.payload) == (Kind.NORMAL, 0x41, SID[31:])
    m.keyed(p.stream_sample)
    m.observe(word('V27', p.stream_sample + n(.925), responds_to=p.stream_sample),
              now=p.stream_sample + n(1.2) - m.lead)
    nxt = m.decide(p.stream_sample + n(1.25) - m.lead)
    assert (nxt.kind, nxt.value, nxt.stream_sample) == (Kind.SHORT, 12, p.stream_sample + n(1.25))
    assert a.tx_acked_bytes == len(SID)


def test_t27_to_a_long_draws_the_next_bytes_one_form_up_and_again_holds_them():
    # S2 22.460, 44.960, 86.210: T27 to an SF-16 long, the next bytes in SF8.
    # S2 67.460: T27 again, the same packet again. SL4 is the top we key.
    # Class B, S2 63-86: the old X -> T -> T -> V take was our guess;
    # opposite V refuses c2, then changed T takes its smaller source cut.
    m, a = machine(data='long')
    data = bytes(np.random.default_rng(1912).integers(ord('A'), ord('Z') + 1, 600, dtype=np.uint8))
    a.on_host_data(data)
    m._first_data = False
    m._data(0)
    p = m.keyed()
    assert (p.kind, p.level, p.payload) == (Kind.LONG, 3, data[:69])
    sent = []
    for w in ('X27', 'T27', 'T27', 'V27', 'T27'):
        m.observe(word(w, p.stream_sample + n(3.425), responds_to=p.stream_sample),
                  now=p.stream_sample + n(3.675))
        p = m.keyed()
        sent.append((p.level, data.index(p.payload), p.stream_sample))
    assert [(level, start) for level, start, _ in sent] == [
        (3, 69), (4, 138), (4, 138), (3, 138), (4, 207)]
    assert a.tx_acked_bytes == 207 and m.counter == 3
    assert m.outbox.inflight + bytes(a._outbuf) == data[207:]
    assert all(b - a_ == n(3.75) for (_, _, a_), (_, _, b) in zip(sent, sent[1:]))


@pytest.mark.parametrize('provisional', [True, False])
def test_ws8eoc_2034_v27_behind_a_word_after_our_request_draws_v13_in_that_cycle(provisional):
    # WS8EOC-40 12-12 20:34Z: request 18.186, our V27 20.686 to a normal whose
    # check failed, the gateway's V27 21.610. v13/A was owed at 21.936 and
    # went only at 24.436; the gateway then stood V27 to every rung until v53
    # and we fell to chirps. VE3KPG 19:39Z keyed v13 at 53.19 behind 52.87.
    m, a, rx = client(data='long')
    request = request_after_normal(m, rx)
    assert (request.kind, request.status) == (Kind.BODY, 0x40)
    ours = request.stream_sample + n(2.5)
    m._next = Proposal(Kind.WORD, ours, word='V27', state=State.IRS_BREAKIN)
    m.keyed(ours)
    grant = ours + n(.924)
    hear(m, rx, word('V27', grant, partial=provisional, responds_to=None).observation)
    p = m.decide(grant + n(.325) - m.lead)
    assert p is not None and (p.kind, p.value, p.header) == (Kind.SHORT, 13, 'A')
    assert abs(p.stream_sample - (grant + n(.325))) <= n(.003)


@pytest.mark.parametrize('checked', [False, True])
def test_k4msu_1903_an_unchecked_long_20_ms_off_the_raster_leaves_it(checked):
    # K4MSU-40 12-12 19:03Z: the long confirmed at 103.527 without a check sat
    # 20 ms behind the gateway's raster; placing the clock on it put our
    # answers on 110.702 ... 121.952, into the gateway's next longs, and the
    # guard refused every one. A checked long still places it.
    from dataclasses import replace
    from hfmodem.shrike.p4receiver import Clock, Expect
    from hfmodem.tests.shrike.test_p4_part_a_1011 import packet
    rx = P4Receiver(FS, admitted=True)
    due = n(103.507)
    rx.clock = Clock(Expect.PACKET, due, .330, 3.75, 0.)
    obs = packet(due + n(.020), Kind.LONG, 0x62, b'\x1e' * 40).observation
    rx._emit(obs if checked else replace(obs, frame=None), [])
    assert rx.clock.next_due == (due + n(.020) if checked else due)


def test_row30_our_request_goes_again_when_the_peers_next_normal_is_unread_at_the_decision():
    # VE3KPG-40 12-12 21:08Z: after our request at 43.191 the gateway keyed a
    # normal every 1.250 s from 44.126; each check failed or was still being
    # read when its answer fell due, and thirteen slots went unkeyed.
    m, a, rx = client(data='long')
    request = request_after_normal(m, rx)
    assert m.state == State.IRS_BREAKIN
    due = request.stream_sample + n(1.25)
    p = m.held_answer(due)
    assert (p.kind, p.status, p.payload, p.stream_sample) == (Kind.BODY, 0x40, b'', due)


def test_row44_a_peer_rung_clear_of_our_answer_slot_hands_it_the_turn_and_draws_our_word():
    # WS8EOC-40 12-12 21:11Z: the gateway's Y27 to our v38 at 12.260 had its
    # body unread; from 17.260 it keyed v13/B every 1.250 s to past 58 and we,
    # still on our ladder, keyed nothing.
    from hfmodem.shrike.p4receiver import Registered, RegisteredObservation
    m, _ = machine()
    m.seed_opening([dict(audio_start=0, value=7)], [], values=(7, 38))
    m.observe(word('X27', n(.92), responds_to=0))
    m.decide(n(1.25) - m.lead)
    v38 = m.keyed()
    m.observe(word('Y27', v38.stream_sample + n(.925), responds_to=v38.stream_sample))
    m._repeat()
    assert (m._next.value, m._next.header) == (38, 'B')
    m._next = None
    for k, expected in enumerate(('X27', 'X27')):
        at = v38.stream_sample + n(6. + 1.25*k)
        rung = Observation(Kind.SHORT, FS, 0, at, at, .76, 0., .7, value=13, header='B', placed=True)
        m.observe(RegisteredObservation(rung, Registered.NEW, responds_to=None), now=at + n(.8))
        assert m.state == State.IRS_ANSWER
        assert (m._next.kind, m._next.word) == (Kind.WORD, expected)
        assert abs(m._next.stream_sample - (at + n(.925))) <= n(.01)


@pytest.mark.parametrize('copy_keyed', [False, True])
def test_row14_v27_to_our_first_body_draws_v13_not_another_copy(copy_keyed):
    # k0003 1460.937 body, V27 1461.861, v13 1462.187. K4MSU-40 12-12 20:30Z
    # keyed its armed copy at 43.140 with V27 42.813 unread, then nine more
    # copies to nine V27s.
    from hfmodem.shrike.p4receiver import Registered
    m, a, rx = client(data='long')
    request_after_normal(m, rx)
    grant = n(1460)
    hear_body(m, rx, grant, b'\x1e' * 31, 0x00)
    body = answer(m, rx, grant)
    at = body.stream_sample
    m._repeat()
    copy = m._next
    assert (copy.kind, copy.stream_sample) == (Kind.BODY, at + n(1.25))
    if copy_keyed:
        m.keyed(copy.stream_sample)
    early = word('V27', at + n(.925), partial=True, responds_to=at)
    early = replace(early, observation=replace(early.observation, symbols_read=20))
    m.observe(early, now=at + n(1.3 if copy_keyed else .95))
    whole = word('V27', at + n(.925), outcome=Registered.CONFIRMED,
                 replaced=early.observation, responds_to=at)
    whole = replace(whole, observation=replace(whole.observation, symbols_read=27))
    m.observe(whole, now=at + n(1.35 if copy_keyed else 1.))
    if copy_keyed:
        following = word('V27', at + n(2.175), partial=True, responds_to=copy.stream_sample)
        following = replace(following, observation=replace(following.observation, symbols_read=20))
        m.observe(following, now=at + n(2.19))
    due = at + n(2.5 if copy_keyed else 1.25)
    p = m.decide(due - m.lead)
    assert (p.kind, p.value, p.header, p.stream_sample) == (Kind.SHORT, 13, 'A', due)


@pytest.mark.slow
def test_rule1_the_packet_after_a_taken_chirp_keys_3750_ms_after_our_last_chirp():
    # Rows 25/44 grant the request behind v60 at 62.861 with V27. The flight
    # countered instead. Resume at its v52 with the body and normal short taken.
    keyed_spans = owed.keyed_spans

    def from_v52(capture, recorded):
        spans = keyed_spans(capture, recorded)
        recorded['emissions'] = [e for e in recorded['emissions'] if e.get('value') == 52]
        return spans

    def announced(turn, emissions, observations, *, values):
        short, = emissions
        turn.data_kind, turn.ladder = Kind.CHIRP, (short['value'],)
        turn.counter, turn._first_data = 2, False
        turn.start(short['audio_start'])
        turn.keyed()

    name = 'ws8eoc-40-1212-2131'
    with patch.object(owed, 'keyed_spans', from_v52), \
            patch.object(P4Turn, 'seed_opening', announced), \
            patch.dict(QUEUE, {name: ((90., WS8EOC_2131[31+40:]),)}):
        probe = flown(name, 112, Station())

    # WS8EOC-40 12-12 21:31Z: X27 at 94.697 took our chirp; the next proposal
    # sat at 96.294, 1.250 s behind the chirp of 95.044, and from there every
    # slot was refused for 37 s while the gateway keyed X27 eleven times.
    taken, = [e for e in probe.link_events if e['event'] == 'IssAck' and n(94) < e['at'] < n(95)]
    assert (taken['word'], taken['verdict']) == ('X27', 'ack')
    chirps = [e['at'] for e in probe.link_events
              if e['event'] == 'Keyed' and e.get('kind') == Kind.CHIRP and e['at'] > n(94)]
    assert len(chirps) >= 4
    assert abs(chirps[0] - taken['responds_to'] - n(3.75)) <= n(.005)
    assert all(abs(b - a - n(3.75)) <= n(.005) for a, b in zip(chirps, chirps[1:]))
    assert not owed.unkeyed(probe)
    assert not [e for e in probe.link_events if e['event'] in ('KeyGuarantee', 'Refused') and e['at'] > n(94)]


def test_rule1_a_refused_packet_keys_in_the_next_slot_of_our_own_raster():
    from dataclasses import replace
    m, a = machine(data='long')
    a.on_host_data(b'ABCDEFGHIJ' * 30)
    m._first_data = False
    m._data(0)
    p = m.keyed()
    assert p.kind == Kind.LONG
    m._next = replace(p, stream_sample=p.stream_sample + n(1.25))
    m.refused('deadline', now=p.stream_sample + n(1.3))
    assert m._next.stream_sample == p.stream_sample + n(3.75)
    m.refused('deadline', now=p.stream_sample + n(3.8))
    assert m._next.stream_sample == p.stream_sample + n(7.5)


def test_row23_a_data_body_that_empties_the_queue_goes_without_the_offer_bit_and_the_fill_after_carries_it():
    # Every offer on tape rides a long or a normal short; 0x40 on a body is
    # the request. The gateways ended their turns with a fill at counter + 1
    # carrying the bit, repeated until asked (K4MSU-80 12-12 12:52Z
    # 67.258 -> 71.008 0x41; WS8EOC-40 14:23Z 151.608 -> 162.858 0x43).
    m, a = machine(role='irs', data='body', prekey_lead=.025, **STOCK)
    a.on_host_data(b'FF\r')
    m.first_body = False
    rx = P4Receiver(FS, admitted=True, breakin=True)
    request_after_normal(m, rx)
    grant = n(1460)
    hear_body(m, rx, grant, b'', 0x40)
    p = answer(m, rx, grant)
    assert (p.kind, p.status, p.payload) == (Kind.BODY, 0x00, b'FF\r')
    sent = []
    for w in ('X27', 'V27', 'V27'):
        obs = word(w, p.stream_sample + n(.925), responds_to=None).observation
        hear(m, rx, replace(obs, symbols_read=27))
        p = m.decide(p.stream_sample + n(1.25) - m.lead)
        m.keyed(p.stream_sample)
        sent.append((p.kind, p.status, p.payload, p.header))
    assert sent[0] == (Kind.NORMAL, 0x41, b'', 'A')
    assert all((kind, status & 0x40, payload) == (Kind.NORMAL, 0x40, b'') for kind, status, payload, _ in sent)


def test_row44_ws8eoc_2111_the_gateways_rungs_draw_our_word_every_slot():
    # WS8EOC-40 12-12 21:11Z: from 17.260 the gateway keyed v13/B every
    # 1.250 s and our ladder keyed nothing to past 58 s.
    probe = flown('ws8eoc-40-1212-2111', 30, Station())
    words = [e['at'] for e in probe.link_events
             if e['event'] == 'Keyed' and e.get('kind') == Kind.WORD and e['at'] > n(19)]
    assert words and words[0] <= n(19.5)
    assert all(abs(b - a - n(1.25)) <= n(.005) for a, b in zip(words, words[1:]))
    assert words[-1] >= n(29)
