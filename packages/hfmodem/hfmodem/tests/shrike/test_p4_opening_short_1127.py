# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextlib import ExitStack
from dataclasses import replace
import json

import pytest

from hfmodem.shrike import p4turn
from hfmodem.shrike.p4receiver import Emission, Kind, P4Receiver, Registered, Role
from hfmodem.shrike.p4turn import State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4turn import FS, body, machine, word


CYCLE = round(1.25 * FS)
FLIGHTS = {
    'flight2': 'onair-20261127T175241482382Z-e5a13196-5564-4405-9436-dbbb257fe23f',
    'flight4': 'onair-20261127T180308579219Z-878b2c0e-f607-4b72-b505-c5b3447348d4',
    'ea105bc8': 'onair-20261127T214630298355Z-ea105bc8-4fee-4ffa-81a6-81c311c67810',
    '16a2e7e8': 'onair-20261126T224134668063Z-16a2e7e8-6007-46b4-a781-cda189708fec',
}


def assert_x27_finished(onsets, words):
    words = list(words)
    assert words
    overlaps = [(onset, at, duration) for onset in onsets for at, duration in words
                if at <= onset < at + round(duration * FS)]
    assert not overlaps, overlaps


@pytest.mark.parametrize('flight', FLIGHTS)
def test_recorded_x27_opening_keys_each_available_slot_until_timeout(monkeypatch, flight):
    capture = FLIGHTS[flight]
    recorded = json.loads(require_input(
        OPERATOR_DATA / 'captures' / capture / 'p4-probe.json').read_text())
    monkeypatch.setitem(tapes.CAPTURES, flight, capture)
    config = recorded['config']
    options = {name: config[name] for name in (
        'p4_data', 'p4_breakin', 'p4_answer_offset', 'p4_train_policy')}
    probe = tapes.replay(flight, **options)
    v7 = probe.emissions[0]['audio_start']
    assert probe.emissions[0]['value'] == 7
    opening = next(e for e in probe.emissions if e.get('value') == 38)
    root = opening['audio_start']
    assert abs(root - v7 - CYCLE) <= FS // 200
    # The X27 that took v7 came again to every v38, so no v38 was taken and no
    # opening wait began (mon 3942.599: the same word again repeats v38).
    keys = [e for e in tapes.keyed(probe) if root <= e['at']]
    decisions = [e for e in probe.link_events if e['event'] == 'Decision'
                 and root < (e['proposed_at'] or 0) <= keys[-1]['at']]
    assert len(decisions) == len(keys) - 1 and len(keys) > 10
    assert all(e['missed_slots'] == 0 for e in probe.link_events
               if e['event'] == 'Decision' and v7 <= e['nominal_due'] <= keys[-1]['at'])
    assert all(e['proposed_at'] is not None for e in decisions)
    assert [e['at'] for e in keys[1:]] == [e['proposed_at'] for e in decisions]
    assert all(abs(e['at'] - root - i * CYCLE) <= FS // 200
               for i, e in enumerate(keys))
    assert all(abs(e['at'] - v7 - (i + 1) * CYCLE) <= FS // 200
               for i, e in enumerate(keys))
    assert_x27_finished([e['at'] for e in keys], (
        (h['onset_sample'], max(.240, h.get('extent_s') or 0.))
        for h in recorded['heard'] + probe.heard if h.get('word') == 'X27'))
    assert all(abs(b['at'] - a['at'] - CYCLE) <= FS // 200
               for a, b in zip(keys, keys[1:]))
    assert all((e['kind'], e['value'], e['status'], e.get('payload', '')) == (
        Kind.SHORT, 38, 0, '') for e in keys)
    # Copies of a robust short alternate A and B (K4MSU-80 12-11 11.308, 12.558).
    assert [e['header'] for e in keys] == ['AB'[i % 2] for i in range(len(keys))]
    if flight == 'ea105bc8':
        assert round(root / FS, 3) == 23.807
        assert round(keys[1]['at'] / FS, 3) == 25.057
        partial = next(h for h in probe.heard if h.get('word') == 'X27'
                       and h['provisional'] and h['responds_to'] == root)
        confirmed = next(h for h in probe.heard if h.get('word') == 'X27'
                         and h['outcome'] == 'confirmed' and h['responds_to'] == root)
        assert (partial['received_at_sample'] <= decisions[0]['decision_at']
                < confirmed['received_at_sample'])
    assert probe.reason == 'session ceiling'


def test_a6dbde1e_opening_headers_match_live_v7_and_v38():
    from hfmodem.tests.shrike.test_p4_client_turn_1125 import k4msu_1125

    capture = 'onair-20261125T150545547960Z-a6dbde1e-617e-4937-aee5-935e52dafd73'
    recorded = json.loads(require_input(
        OPERATOR_DATA / 'captures' / capture / 'p4-probe.json').read_text())
    _, probe = k4msu_1125()
    live = [e for e in recorded['emissions'] if e.get('value') in (7, 38)]
    assert [(e['value'], e['header']) for e in live] == (
        [(7, 'A')] + [(7, 'B')] * 6 + [(38, 'A')] + [(38, 'B')] * 8)
    # T27 to every v7 until the X27 at 38.507: v7 goes again until then, and
    # copies alternate their header.
    replayed = [e for e in probe.emissions if e.get('value') in (7, 38)]
    assert [(e['audio_start'], e['value'], e['header']) for e in replayed] == [
        (e['audio_start'], e['value'], 'AB'[sum(p['value'] == e['value'] for p in live[:i]) % 2])
        for i, e in enumerate(live)]


@pytest.mark.parametrize('policy', ['repeat', 'passive'])
@pytest.mark.parametrize('onset_s', [.920, .924, .950, .959, .970])
@pytest.mark.parametrize('partial', [False, True])
def test_opening_shorts_keep_v7_raster_and_follow_x27_end(policy, onset_s, partial):
    m, _ = machine(train_policy=policy, breakin='stock', answer_offset=.926, prekey_lead=.025, wall_clock=lambda: 0.)
    m.seed_opening([dict(audio_start=0, value=7)], [], values=(7, 38))
    words, keys = [], []
    for slot in range(1, 11):
        at = (slot - 1) * CYCLE + round(onset_s * FS)
        reg = word('X27', at, partial=partial, responds_to=m.last.stream_sample)
        words.append((at, reg.observation.duration_s))
        m.observe(reg, now=at + round((.180 if partial else .245) * FS))
        due = slot * CYCLE
        proposal = m.decide(due - m.lead)
        assert proposal is not None and m.can_key(proposal)
        assert (proposal.stream_sample, proposal.kind, proposal.value, proposal.header) == (
            due, Kind.SHORT, 38, 'AB'[(slot - 1) % 2])
        keys.append(m.keyed().stream_sample)
    assert_x27_finished(keys, words)


@pytest.mark.parametrize('policy', ['repeat', 'passive'])
@pytest.mark.parametrize('value', [7, 38])
@pytest.mark.parametrize('onset_s', [.975, .990])
@pytest.mark.parametrize('partial', [False, True])
def test_unassociated_x27_opening_keeps_raster_and_later_answer_advances(
        policy, value, onset_s, partial):
    m, _ = machine(train_policy=policy, breakin='stock', answer_offset=.926, prekey_lead=.025, wall_clock=lambda: 0.)
    m.seed_opening([dict(audio_start=0, value=value)], [], values=(7, 38))
    m.index = (7, 38).index(value)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.enable_hold()
    rx.note_emission(Emission(Kind.SHORT, Role.ISS, 0, .758))
    for slot in range(1, 7):
        due = slot * CYCLE
        if slot in (1, 2, 4, 5):
            at = m.last.stream_sample + round((onset_s if slot < 4 else .935) * FS)
            reg = rx.register(word('X27', at, partial=partial if slot < 4 else False).observation)
            assert reg.responds_to == (None if slot < 4 else m.last.stream_sample)
            m.observe(reg, now=at + round((.180 if slot < 4 and partial else .245) * FS))
        m.silence(due - m.lead, answer_due=due)
        proposal = m.decide(due - m.lead)
        assert proposal is not None and m.can_key(proposal)
        assert (proposal.stream_sample, proposal.kind, proposal.value, proposal.header) == (
            due, Kind.SHORT, value if slot < 4 else 38,
            'AB'[(slot - (4 if value == 7 and slot >= 4 else 0)) % 2])
        sent = m.keyed()
        rx.note_emission(Emission(Kind.SHORT, Role.ISS, sent.stream_sample, .758))
        assert m.state == State.ISS_LADDER
    # The X27 that took v7 again to v38 repeats it (mon 3942.599).
    assert m.index == 1 and m._opening_wait == m._opening_repeat == (value == 38)


@pytest.mark.parametrize('policy', ['repeat', 'passive'])
@pytest.mark.parametrize('value', [7, 38])
@pytest.mark.parametrize(('onset_s', 'registered'), [
    pytest.param(.975, True, id='x27_registered_unassociated'),
    pytest.param(.990, False, id='x27_not_registered'),
])
def test_driver_opening_keeps_raster_and_later_associated_x27_advances(
        monkeypatch, policy, value, onset_s, registered):
    import numpy as np
    from hfmodem.shrike import onair
    from hfmodem.tests.shrike import p4_stock_peer as stock
    from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx

    audio = np.zeros(18 * FS)
    for slot, offset in ((0, onset_s), (1, onset_s), (3, .935), (4, .935)):
        at = slot * CYCLE + round(offset * FS)
        wave = stock.word('X27')
        audio[at:at + len(wave)] = wave
    stream = Stream(audio)
    stream.pos = stream.wall = round(.758 * FS)
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = 1796, 128, 144
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions[0]['value'] = value
    tx.p4_probe.values = (7, 38) if value == 7 else (38,)
    vars(tx.p4_link_options).update(p4_breakin='stock', p4_answer_offset=.926, p4_train_policy=policy, p4_link_timeout=18.)
    rx = tx.sessrx.p4
    for name, cost in (('read_partial', .003), ('read_window', .004)):
        read = getattr(rx, name)

        def timed(*args, _read=read, _cost=cost, **kwargs):
            result = _read(*args, **kwargs)
            stream.wall = stream.sample_now() + round(_cost * FS)
            return result

        monkeypatch.setattr(rx, name, timed)
    transmit = tx._tx

    def emit(audio, what):
        transmit(audio, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)

    monkeypatch.setattr(tx, '_tx', emit)
    with ExitStack() as stack:
        tapes.declared(stack, stream)
        onair._run_p4_link(tx, stream, onair._MasterGrid(
            0, CYCLE, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    probe = tx.p4_probe
    keys = [e for e in tapes.keyed(probe) if e['at'] <= 6 * CYCLE]
    assert [e['at'] for e in keys] == list(range(CYCLE, 7 * CYCLE, CYCLE))
    assert [(e['kind'], e['value'], e['header']) for e in keys] == [
        (Kind.SHORT, value if slot < 4 else 38,
         'AB'[(slot - (4 if value == 7 and slot >= 4 else 0)) % 2]) for slot in range(1, 7)]
    decisions = [e for e in probe.link_events if e['event'] == 'Decision'
                 and e['nominal_due'] <= 6 * CYCLE]
    assert len(decisions) == 6 and all(e['missed_slots'] == 0 for e in decisions)
    assert [e['proposed_at'] for e in decisions] == [e['at'] for e in keys]
    early = [h for h in probe.heard
             if h.get('word') == 'X27' and h['onset_sample'] < 3 * CYCLE]
    if registered:
        for slot in (0, 1):
            at = slot * CYCLE + round(onset_s * FS)
            assert any(abs(h['onset_sample'] - at) <= FS // 200 for h in early)
        assert all(h['responds_to'] is None for h in early)
    else:
        assert not early
    assert any(h.get('word') == 'X27' and not h['provisional']
               and h.get('responds_to') == 3 * CYCLE for h in probe.heard)


def test_driver_opening_repeat_keys_before_late_x27_confirmation(monkeypatch):
    import numpy as np
    from hfmodem.shrike import onair
    from hfmodem.tests.shrike import p4_stock_peer as stock
    from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx

    audio = np.zeros(14 * FS)
    late = CYCLE + round(.969 * FS)
    for onset in (round(.920 * FS), late):
        wave = stock.word('X27')
        audio[onset:onset + len(wave)] = wave
    stream = Stream(audio)
    stream.pos = stream.wall = round(.758 * FS)
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = 1796, 128, 144
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions[0]['value'] = 38
    tx.p4_probe.values = (38,)
    vars(tx.p4_link_options).update(p4_breakin='stock', p4_answer_offset=.926, p4_train_policy='repeat', p4_link_timeout=13.)
    rx = tx.sessrx.p4
    register = rx.register

    def weak_partial(obs):
        if obs.word == 'X27' and obs.provisional and obs.stream_sample >= CYCLE:
            obs = replace(obs, weak=True)
        return register(obs)

    monkeypatch.setattr(rx, 'register', weak_partial)
    for name, cost in (('read_partial', .003), ('read_window', .004)):
        read = getattr(rx, name)

        def timed(*args, _read=read, _cost=cost, **kwargs):
            result = _read(*args, **kwargs)
            stream.wall = stream.sample_now() + round(_cost * FS)
            return result

        monkeypatch.setattr(rx, name, timed)
    transmit = tx._tx

    def emit(audio, what):
        transmit(audio, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)

    monkeypatch.setattr(tx, '_tx', emit)
    with ExitStack() as stack:
        tapes.declared(stack, stream)
        onair._run_p4_link(tx, stream, onair._MasterGrid(
            0, CYCLE, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    probe = tx.p4_probe
    decisions = [e for e in probe.link_events if e['event'] == 'Decision'
                 and e['proposed_at'] is not None]
    # Class B / standing rule (27e2193dd), N5TW 12-16 21:17Z: the ten-slot
    # opening wait is no stock link-loss limit and closes nothing; only the
    # driver's undecoded-slot count (621dd2763) or a typed timeout ends it.
    # The repeats key every slot until the typed 13 s timeout.
    assert len(decisions) == 11 and all(e['missed_slots'] == 0 for e in decisions)
    assert [e['at'] for e in tapes.keyed(probe)] == list(range(CYCLE, 12 * CYCLE, CYCLE))
    assert any(e['event'] == 'armed-repeat' and e['at'] == 2 * CYCLE
               for e in probe.link_events)
    decision = next(e for e in decisions if e['nominal_due'] == 2 * CYCLE)
    partial = next(h for h in probe.heard if h.get('word') == 'X27'
                   and h['provisional'] and h['responds_to'] == CYCLE)
    confirmed = next(h for h in probe.heard if h.get('word') == 'X27'
                     and h['outcome'] == 'confirmed' and h['responds_to'] == CYCLE)
    assert partial['weak']
    assert partial['received_at_sample'] <= decision['decision_at']
    assert partial['onset_sample'] + round(.245 * FS) > decision['decision_at']
    assert confirmed['received_at_sample'] > 2 * CYCLE
    assert probe.reason == 'session ceiling'


@pytest.mark.parametrize('state,kind', [
    (State.ISS_LADDER, Kind.SHORT), (State.ISS_LADDER, Kind.BODY), (State.ISS_DATA, Kind.BODY),
    (State.ISS_DATA_ACK, Kind.NORMAL), (State.ISS_HOLD, Kind.NORMAL),
    (State.ISS_HANDBACK, Kind.NORMAL), (State.ISS_GRANT, Kind.BODY), (State.ISS_CLOSE, Kind.BODY),
    (State.IRS_BREAKIN, Kind.WORD),
])
@pytest.mark.parametrize('opening', [False, True])
def test_a_late_word_never_moves_our_next_slot(state, kind, opening):
    """k0003 and S2: a sender's packets are one cycle apart wherever the
    other station's word fell."""
    m, _ = machine()
    m._opening = opening
    m.state = state
    m.last = p4turn.Proposal(kind, 0, value=38 if kind == Kind.SHORT else None,
                            word='Y27' if kind == Kind.WORD else None, state=state)
    m.observe(word('X27', round(.959 * FS), responds_to=0), now=round(1.21 * FS))
    assert m.next_raster(round(1.21 * FS) - m.lead) == CYCLE


def test_stock_ky2d_n9vc_opening_keeps_recorded_key_time():
    from hfmodem.tests.shrike.test_p4_bare_y27_0929 import k0003

    base = 1454.5
    audio = k0003(base, 1456.)
    v7 = round((1454.736903 - base) * FS)
    v38 = round((1455.986861 - base) * FS)
    m, _ = machine(breakin='stock', answer_offset=.926,
                   prekey_lead=.025, wall_clock=lambda: 0.)
    m.seed_opening([dict(audio_start=v7, value=7)], [], values=(7, 38))
    rx = P4Receiver(FS, admitted=True, cfo_hz=3., breakin=True)
    rx.enable_hold()
    rx.expected_words = m.expected_words()
    rx.note_emission(Emission(Kind.SHORT, Role.ISS, v7, .758))
    start, end = v7 + round(.880 * FS), v7 + round(1.200 * FS)
    regs = rx.read_window(audio[start:end], start, whole=True)
    answers = [r.observation for r in regs if r.observation.word == 'X27']
    assert answers and any(not o.provisional for o in answers)
    assert all(abs(o.stream_sample - v7 - round(.924 * FS)) <= FS // 200
               for o in answers)
    for reg in regs:
        m.observe(reg, now=end)
    proposal = m.decide(v7 + CYCLE - m.lead)
    assert proposal is not None and m.can_key(proposal)
    assert (proposal.kind, proposal.value) == (Kind.SHORT, 38)
    assert abs(proposal.stream_sample - v38) <= FS // 200
    keyed = m.keyed()
    assert_x27_finished([keyed.stream_sample], (
        (o.stream_sample, max(o.duration_s, o.extent_s or 0.)) for o in answers))


@pytest.mark.parametrize('policy', ['repeat', 'passive'])
@pytest.mark.parametrize('resolution', [Registered.CONFIRMED, Registered.CONTRADICTED,
                                     Registered.EXPIRED])
def test_selected_opening_repeat_survives_receiver_x27_resolution(policy, resolution):
    m, _ = machine(train_policy=policy, breakin='stock', answer_offset=.926, prekey_lead=.049, wall_clock=lambda: 0.,
                   managed_application=True)
    m.seed_opening([dict(audio_start=0, value=38)], [], values=(38,))
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.note_emission(Emission(Kind.SHORT, Role.ISS, 0, .758, train=True,
                              train_words=frozenset(('X27', 'Z27', 'Y27'))))
    at = round(.920 * FS)
    partial = rx.register(word('X27', at, partial=True).observation)
    assert partial.outcome == Registered.NEW
    assert (partial.responds_to, partial.response_slot) == (0, 0)
    m.observe(partial, now=at + round(.245 * FS))
    assert m._opening_wait and m._opening_repeat
    assert m.lead == 2352
    keys = []
    for slot in range(1, 10):
        due = slot * CYCLE
        now = due - m.lead
        proposal = m.decide(now)
        assert proposal is not None and m.can_key(proposal)
        assert (proposal.stream_sample, proposal.kind, proposal.value,
                proposal.header, proposal.repeat) == (due, Kind.SHORT, 38, 'AB'[slot % 2], True)
        if slot == 1:
            if resolution == Registered.EXPIRED:
                rx.expire_hold_words({at})
                resolved = rx.registrations[-1]
            else:
                name = 'Z27' if resolution == Registered.CONTRADICTED else 'X27'
                resolved = rx.register(word(name, at + 2).observation)
                assert resolved.response_slot == 0
            assert resolved.outcome == resolution
            assert resolved.replaced is partial.observation and resolved.responds_to == 0
            m.observe(resolved, now=now + 1)
            assert m.decide(now + 1) is proposal and m.can_key(proposal)
        sent = m.keyed()
        keys.append(sent.stream_sample)
        assert not m.can_key(proposal)
        assert m._next is None
        rx.note_emission(Emission(Kind.SHORT, Role.ISS, sent.stream_sample, .758,
                                  train=True, train_root=0,
                                  train_words=frozenset(('X27', 'Z27', 'Y27'))))
    assert keys == list(range(CYCLE, 10 * CYCLE, CYCLE))


@pytest.mark.parametrize('policy', ['repeat', 'passive'])
@pytest.mark.parametrize('header', ['A', 'B'])
@pytest.mark.parametrize('resolution', [Registered.CONFIRMED, Registered.CONTRADICTED,
                                     Registered.EXPIRED])
@pytest.mark.parametrize('resolve_after_key', [False, True])
def test_provisional_x27_opening_repeats_keep_raster_after_resolution(
        policy, header, resolution, resolve_after_key):
    m, arq = machine(train_policy=policy, breakin='stock', answer_offset=.926, prekey_lead=.049, wall_clock=lambda: 0.,
                     managed_application=True)
    arq.on_host_data(b'queued mail')
    m.seed_opening([dict(audio_start=0, value=38, header=header)], [], values=(38,))
    at = round(.920 * FS)
    partial = word('X27', at, partial=True, responds_to=0)
    m.observe(partial, now=at + round(.245 * FS))
    # The first word to the seeded v38 takes it, and the wait runs from there.
    deadline = m._opening_end, m._opening_wall_end
    resolved = word('Z27' if resolution == Registered.CONTRADICTED else 'X27', at + 2,
                    partial=resolution == Registered.EXPIRED, outcome=resolution,
                    replaced=partial.observation, answered=CYCLE if resolve_after_key else None,
                    responds_to=0)
    keys = []
    for slot in range(1, 10):
        due = slot * CYCLE
        now = due - m.lead
        proposal = m.decide(now)
        assert proposal is not None and m.can_key(proposal)
        assert (proposal.stream_sample, proposal.kind, proposal.value, proposal.repeat) == (
            due, Kind.SHORT, 38, True)
        assert proposal.header == (header if slot % 2 == 0 else 'AB'[header == 'A'])
        assert m.decide(now) is proposal
        if slot == 1 and not resolve_after_key:
            m.observe(resolved, now=now + 1)
            assert m.decide(now + 1) is proposal and m.can_key(proposal)
        keys.append(m.keyed())
        assert not m.can_key(proposal)
        if slot == 1 and resolve_after_key:
            m.observe(resolved, now=due + 1)
        assert m._next is None and m._waiting_ack is None
        assert (m._opening_end, m._opening_wall_end) == deadline
        assert m.outbox.inflight == b'' and arq._buffer_raw == len(b'queued mail')
    assert [p.stream_sample for p in keys] == list(range(CYCLE, 10 * CYCLE, CYCLE))
    assert m.decide(deadline[0] - m.lead) is None
    # Class B / standing rule (27e2193dd), N5TW 12-16 21:17Z: the ten-slot
    # opening wait is no stock link-loss limit and closes nothing; only the
    # driver's undecoded-slot count (621dd2763) or a typed timeout ends it.
    # The rung goes on in the next slot (rows 34/46).
    proposal = m.decide(deadline[0])
    assert (proposal.stream_sample, proposal.kind, proposal.value, proposal.repeat) == (
        deadline[0] + CYCLE, Kind.SHORT, 38, True)
    assert m.state == State.ISS_LADDER and m.reason is None and m.close_context is None


@pytest.mark.parametrize('policy', ['repeat', 'passive'])
@pytest.mark.parametrize('header', ['A', 'B'])
@pytest.mark.parametrize('ending', ['body', 'sample', 'wall', 'session'])
@pytest.mark.parametrize('responses', [False, True])
def test_x27_opening_repeats_alternate_their_header_until_body_or_deadline(policy, header, ending, responses):
    wall = [0.]
    m, arq = machine(data='body', train_policy=policy, wall_clock=lambda: wall[0],
                     session_end=8 * CYCLE if ending == 'session' else None)
    arq.on_host_data(b'queued mail')
    m.seed_opening([dict(audio_start=0, value=38, header=header)], [], values=(38,))
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.note_emission(Emission(Kind.SHORT, Role.ISS, 0, .758, train=True,
                              train_words=frozenset(('X27', 'Z27', 'Y27'))))
    at = round(.935 * FS)
    m.observe(rx.register(word('X27', at).observation), now=at + round(.24 * FS))
    deadline = first = m._opening_end
    m._opening_wall_end = wall_end = deadline / FS
    keys = []
    for slot in range(1, 10 if ending == 'sample' else 5):
        due = slot * CYCLE
        now = due - m.lead
        if responses and slot > 1 and slot % 2:
            at = m.last.stream_sample + round(.935 * FS)
            # An answered copy carries the wait ten slots past itself (K4MSU-80
            # 12-11 06:37Z answered every v38).
            if ending != 'session':
                deadline = m.last.stream_sample + 11 * CYCLE
            wall_end = max(wall_end, wall[0] + 10 * 1.25)
            m.observe(rx.register(word('X27', at).observation), now=now)
        if slot % 2:
            m.silence(now, answer_due=due)
        proposal = m.decide(now)
        assert proposal is not None and m.can_key(proposal)
        assert (proposal.stream_sample, proposal.kind, proposal.value, proposal.repeat) == (
            due, Kind.SHORT, 38, True)
        assert proposal.header == (header if slot % 2 == 0 else 'AB'[header == 'A'])
        keys.append(m.keyed())
        rx.note_emission(Emission(Kind.SHORT, Role.ISS, due, .758, train=True,
                                  train_root=0, train_words=frozenset(('X27', 'Z27', 'Y27'))))
        assert m._opening_end == max(deadline, first) and m._opening_wall_end == wall_end
        assert m.outbox.inflight == b'' and arq._buffer_raw == len(b'queued mail')
    deadline = max(deadline, first)
    if ending == 'body':
        due = keys[-1].stream_sample
        at = due + round(.935 * FS)
        m.observe(rx.register(word('Y27', at).observation), now=at + round(.24 * FS))
        m.observe(rx.register(body(at, b'greeting').observation), now=at + round(.8 * FS))
        proposal = m.decide(at + round(.920 * FS) - m.lead)
        assert proposal is not None and proposal.kind == Kind.WORD
        assert proposal.word == 'X27' and not m._opening_wait
        assert proposal.state == State.IRS_ANSWER
    else:
        now = deadline
        if ending == 'wall':
            wall[0] = deadline / FS
            now = keys[-1].stream_sample + 1
        proposal = m.decide(now)
        # Class B / standing rule (27e2193dd), N5TW 12-16 21:17Z: the ten-slot
        # opening wait is no stock link-loss limit and closes nothing; only the
        # driver's undecoded-slot count (621dd2763) or a typed timeout ends it.
        # The rung goes on in the next slot (rows 34/46).
        assert (proposal.stream_sample, proposal.kind, proposal.value, proposal.repeat) == (
            keys[-1].stream_sample + CYCLE if ending == 'wall' else deadline + CYCLE,
            Kind.SHORT, 38, True)
        assert m.can_key(proposal)
        assert m.state == State.ISS_LADDER and m.reason is None and m.close_context is None


def test_opening_short_admission_rechecks_wall_deadline():
    wall = [0.]
    m, _ = machine(wall_clock=lambda: wall[0])
    m.seed_opening([dict(audio_start=0, value=38)], [], values=(38,))
    at = round(.935 * FS)
    m.observe(word('X27', at, responds_to=0), now=at + round(.24 * FS))
    proposal = m.decide(CYCLE - m.lead)
    assert proposal is not None and m.can_key(proposal)
    m._opening_wall_end = 12.5
    wall[0] = 12.5
    # Class B / standing rule (27e2193dd), N5TW 12-16 21:17Z: the ten-slot
    # opening wait is no stock link-loss limit and closes nothing; only the
    # driver's undecoded-slot count (621dd2763) or a typed timeout ends it.
    assert m.can_key(proposal)
    assert m.state == State.ISS_LADDER and m.reason is None and m.close_context is None


def test_passive_opening_z27_then_x27_starts_short_repeats():
    m, _ = machine(train_policy='passive')
    m.seed_opening([dict(audio_start=0, value=38)], [], values=(38,))
    rx = P4Receiver(FS, admitted=True)
    rx.note_emission(Emission(Kind.SHORT, Role.ISS, 0, .758, train=True,
                              train_words=frozenset(('X27', 'Z27', 'Y27'))))
    at = round(.935 * FS)
    m.observe(rx.register(word('Z27', at).observation), now=at + round(.24 * FS))
    assert m._opening_wait and m.decide(CYCLE - m.lead) is None
    at += CYCLE
    m.observe(rx.register(word('X27', at).observation), now=at + round(.24 * FS))
    proposal = m.decide(2 * CYCLE - m.lead)
    assert proposal is not None
    assert (proposal.kind, proposal.value, proposal.header) == (Kind.SHORT, 38, 'B')
    # The Z27 answered the v38, so the wait runs ten slots past it.
    assert m._opening_end == 11 * CYCLE


@pytest.mark.parametrize('incoming', ['y27', 'body'])
def test_greeting_withdraws_selected_opening_short(incoming):
    m, _ = machine()
    m.seed_opening([dict(audio_start=0, value=38)], [], values=(38,))
    at = round(.935 * FS)
    m.observe(word('X27', at, responds_to=0), now=at + round(.24 * FS))
    proposal = m.decide(CYCLE - m.lead)
    assert proposal is not None
    m.keyed()
    proposal = m.decide(2 * CYCLE - m.lead)
    assert proposal is not None and m.can_key(proposal)
    at += CYCLE
    observation = (word('Y27', at, partial=True, responds_to=CYCLE)
                   if incoming == 'y27' else body(at, b'greeting'))
    m.observe(observation, now=2 * CYCLE - m.lead)
    assert m._next is None and not m.can_key(proposal)
    assert m.decide(2 * CYCLE - m.lead) is None

