# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Rows 41/42: stock answer decisions with explicit physical-copy evidence.

The replay twins supply the real IRS's unread/taken outcome, not the witness
CRC outcome. Synthetic fields below are labelled; a witness diagnostic alone
never supplies repeat_of. Existing sender twins retain the taped recut bytes.
"""
from dataclasses import replace
import json

import numpy as np
import pytest
from types import SimpleNamespace

from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import P4Receiver
from hfmodem.shrike.p4turn import State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_reference_twins_1208 as stock
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine


def n(t):
    return round(t*FS)


def packet(at, *, kind=Kind.LONG, sf8=True, frame=None, repeat_of=None):
    return Observation(kind, FS, 0, n(at), n(at), 3.28 if kind == Kind.LONG else .805,
        0., .7, frame=frame, placed=True, provisional=frame is None,
        sf8=sf8 and kind == Kind.LONG, repeat_of=None if repeat_of is None else n(repeat_of),
        speedlevel='SL4-long' if sf8 else '3',
        form=('robust-long/SL4' if sf8 else 'robust-long') if kind == Kind.LONG else 'normal-short')


def answer(turn, obs, *, key=True):
    due = obs.stream_sample+n(3.425 if obs.kind in (Kind.LONG, Kind.CHIRP) else .925)
    turn.observe(RegisteredObservation(obs, Registered.NEW), now=due-turn.lead-1)
    proposal = turn.decide(due-turn.lead)
    assert proposal is not None and proposal.stream_sample == due
    if key:
        turn.keyed()
    return proposal


def irs(register='X27', **options):
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425, **options)
    turn._register = register
    turn.delivered = []
    turn.adapter.host = SimpleNamespace(deliver=turn.delivered.append, supervisor=lambda *args: None)
    return turn, queue


@pytest.mark.parametrize('at,again,register', [(33.707, 37.457, 'V27'), (93.707, 97.457, 'X27')])
def test_s2_recovered_sf8_repeat_takes_with_w27_once(at, again, register):
    # S2 W40.8849 / W100.8825. Synthetic transparent source: the first
    # W-answered field is witness-unread, so do not invent its taped bytes.
    turn, _ = irs(register)
    frame = ack_frame(n(at), b'recovered SF8', 1, Kind.LONG).observation.frame
    assert answer(turn, packet(at)).word == register
    taking = answer(turn, packet(again, frame=frame, repeat_of=at))
    assert taking.word == 'W27' and taking.ack_identity == (frame.status.byte, frame.data)
    assert b''.join(turn.delivered) == b'recovered SF8'
    for i in range(1, 4):
        assert answer(turn, packet(again+3.75*i, frame=frame)).word == 'W27'
        assert b''.join(turn.delivered) == b'recovered SF8'


@pytest.mark.parametrize('kind,at,again,register', [
    (Kind.LONG, 74.957, 78.712, 'X27'),
    (Kind.NORMAL, 90.850, 92.100, 'X27'),
    (Kind.LONG, 176.883750, 180.633750, 'X27'),
])
def test_stock_second_copy_refusal_has_no_credit(kind, at, again, register):
    # S2 Z82.1316; S1 Z93.030; ff447d40 Z184.057292. The receiver
    # outcome is refusal even where the independent witness has a good CRC.
    turn, _ = irs(register)
    first = packet(at, kind=kind)
    assert answer(turn, first).word == register
    refusal = answer(turn, packet(again, kind=kind, repeat_of=at))
    assert refusal.word == 'Z27'
    assert (refusal.ack_identity, refusal.accepted_target, refusal.current_slot_accepted) == (None, None, False)
    assert turn.acked_counter is None and turn._last_ack is None
    assert b''.join(turn.delivered) == b'' and turn.state == State.IRS_ANSWER


@pytest.mark.parametrize('kind,sf8', [(Kind.LONG, False), (Kind.NORMAL, False)])
def test_one_untaken_non_sf8_copy_recovers_with_plain_word(kind, sf8):
    turn, _ = irs()
    answer(turn, packet(10., kind=kind, sf8=sf8))
    frame = ack_frame(n(10.), b'mild miss', 1, kind).observation.frame
    taking = answer(turn, packet(13.75 if kind == Kind.LONG else 11.25,
        kind=kind, sf8=sf8, frame=frame, repeat_of=10.))
    assert taking.word == 'V27' and b''.join(turn.delivered) == b'mild miss'


@pytest.mark.parametrize('register,kind', [('U27', Kind.LONG), ('W27', Kind.NORMAL)])
def test_stock_held_long_u_and_repeated_w_guards(register, kind):
    # mon 3954.80/3958.55/3962.30; f4739c08. T27 holds only one unread
    # copy (S2 70.882 T, 74.632 X): test_p4_trial_refusal_1220.
    turn, _ = irs(register)
    cycle = 3.75 if kind == Kind.LONG else 1.25
    for i in range(4):
        assert answer(turn, packet(10.+cycle*i, kind=kind,
            repeat_of=10.+cycle*(i-1) if i else None)).word == register
    assert b''.join(turn.delivered) == b''


@pytest.mark.parametrize('change', ['no-proof', 'form', 'gap', 'carrier', 'unplaced', 'weak', 'unexpected', 'epoch', 'generation', 'not-keyed'])
def test_refusal_requires_current_physical_repeat_and_actual_first_hold(change):
    turn, _ = irs()
    answer(turn, packet(10.), key=change != 'not-keyed')
    second = packet(13.75, repeat_of=10.)
    if change == 'no-proof': second = replace(second, repeat_of=None)
    if change == 'form': second = replace(second, sf8=False, form='robust-long')
    if change == 'gap': second = replace(second, stream_sample=n(17.5))
    if change == 'carrier':
        # Carrier mismatch must be rejected by the frontend's copy proof.
        second = replace(second, repeat_of=None, cfo_hz=20.)
    if change == 'unplaced': second = replace(second, placed=False)
    if change == 'weak': second = replace(second, weak=True)
    if change == 'unexpected': second = replace(second, unexpected=True)
    if change == 'epoch': turn._open_receive_epoch(n(12.))
    if change == 'generation': turn._peer_generation += 1
    if change == 'unexpected':
        turn.observe(RegisteredObservation(second, Registered.NEW), now=second.stream_sample+n(3.28))
        assert turn.decide(second.stream_sample+n(3.425)-turn.lead) is None
    else:
        # Row 42: an unread copy on the raster needs no identity under X27.
        refused = change in ('no-proof', 'form', 'carrier')
        assert answer(turn, second).word == ('Z27' if refused else 'X27')
    assert b''.join(turn.delivered) == b''


def test_k4msu_unreadable_step_up_is_refused_on_its_second_copy():
    # K4MSU-80 12-19 02:42Z: c3 0x03 taken with X27 at 114.108, then no long
    # on the sender's raster read a CRC; 16 X27 repeats ended the link.
    # Onsets and placement as the reader registered them (nothing at
    # 121.608, 129.108 or 144.108; the shorts between are left out).
    turn, _ = irs('V27')
    taken = ack_frame(n(114.108), b'FS Y\r', 3, Kind.LONG).observation.frame
    assert answer(turn, packet(114.108, sf8=False, frame=taken)).word == 'X27'
    for at, placed in ((117.858, False), (125.358, True), (140.340, True), (147.858, True)):
        assert answer(turn, replace(packet(at, sf8=False), placed=placed)).word == 'X27'
    refusal = answer(turn, packet(151.625, sf8=False))
    assert refusal.word == 'Z27' and refusal.purpose == 'refuse-form'
    assert (refusal.ack_identity, refusal.current_slot_accepted) == (None, False)
    # Row 34: unread slots repeat the register, now Z27.
    for at in (155.375, 159.125):
        assert answer(turn, packet(at, sf8=False)).word == 'Z27'
    assert turn.held_answer(n(162.875+3.425)).word == 'Z27'
    assert b''.join(turn.delivered) == b'FS Y\r'


@pytest.mark.parametrize('header,word', [('A', 'X27'), ('B', 'Z27')])
def test_unread_normal_on_header_a_is_a_new_packet_not_a_copy(header, word):
    # WS8EOC-80 04:48Z 26.013 A -> 27.263 B: a repeat goes on B.
    turn, _ = irs()
    answer(turn, replace(packet(26.013, kind=Kind.NORMAL), header='A'))
    assert answer(turn, replace(packet(27.263, kind=Kind.NORMAL), header=header)).word == word


def test_clean_sf8_longs_never_request_down():
    turn, _ = irs()
    for i in range(6):
        obs = ack_frame(n(10.+i*3.75), bytes([65+i])*30, i%4, Kind.LONG)
        taking = answer(turn, packet(10.+i*3.75, frame=obs.observation.frame))
        assert taking.word not in ('W27', 'Z27')
    assert b''.join(turn.delivered) == b''.join(bytes([65+i])*30 for i in range(6))


def test_chirp_floor_never_refuses_from_repeat_counts():
    turn, _ = irs()
    for i in range(5):
        obs = replace(packet(10.+3.75*i, repeat_of=10.+3.75*(i-1) if i else None),
                      kind=Kind.CHIRP, sf8=False, form='chirp')
        assert answer(turn, obs).word == 'X27'


@pytest.mark.parametrize('change', ['same', 'data', 'one-bit', 'status', 'raster', 'carrier', 'capture-gap', 'generation', 'header-a', 'region'])
def test_frontend_repeat_evidence_checks_raw_copies(change):
    rx = P4Receiver(FS, admitted=True)
    first = packet(10.)
    raw = np.where(np.arange(128)%3, 4., -4.)
    regions = (('systematic', 0, 96), ('parity', 96, 128))
    def models(fields): return (('4', fields, regions, ()),)
    assert rx._copy_evidence(first, models(raw)).repeat_of is None
    second = packet(13.75)
    fields = raw.copy()
    if change == 'data': fields[:60] *= -1
    if change == 'one-bit': fields[10] *= -1
    if change == 'status': fields[80:88] *= -1
    if change == 'region': fields[96:] *= -1
    if change == 'raster': second = replace(second, stream_sample=n(17.5))
    if change == 'carrier': second = replace(second, cfo_hz=2.)
    if change == 'capture-gap': rx.capture_gaps.append((n(11.), n(11.1)))
    if change == 'generation': rx.invalidate_long_phase()
    if change == 'header-a':
        first = replace(first, kind=Kind.NORMAL, form='normal-short', sf8=False, duration_s=.805)
        rx._copy_evidence(first, models(raw))
        second = replace(first, stream_sample=n(11.25), header='A')
    result = rx._copy_evidence(second, models(fields))
    assert result.repeat_of == (first.stream_sample if change == 'same' else None)
    # Polling a physical copy twice cannot manufacture another copy.
    assert rx._copy_evidence(second, models(fields)).repeat_of == result.repeat_of


def test_s1_refused_normal_bytes_reappear_after_two_control_counters():
    rows = stock.tape('s1-1002')
    first = next(r for r in rows if r['t'] == 90.85)
    second = next(r for r in rows if r['t'] == 92.1)
    lower = next(r for r in rows if r['t'] == 95.849)
    assert first['payload_hex'] == second['payload_hex']
    assert bytes.fromhex(lower['payload_hex']).startswith(bytes.fromhex(first['payload_hex']))
    assert (first['counter'], lower['counter']) == (1, 3)
    assert [(r['value'], r['t']) for r in rows if r['kind'] == 'short' and 93 < r['t'] < 95] == [(8, 93.35), (59, 94.6)]


def test_primary_ws8eoc_diagnostics_cannot_become_repeat_proof():
    from hfmodem.shrike import p4frame
    root = OPERATOR_DATA / 'captures'
    capture = root/'onair-20261218T020112382990Z-14b8a2b8-9e3b-4557-b656-2c5e6087d8cf'
    probe = json.loads(require_input(capture/'p4-probe.json').read_text())
    # The CRC-valid tail at 71.010 separates 67.260 and 78.510. They
    # cannot be called two consecutive copies of an outstanding packet.
    def recorded(at):
        row = next(h for h in probe['heard'] if h.get('crc_ok') and not h.get('provisional')
                   and abs(h['onset_sample']/FS-at) < .001)
        data = bytes.fromhex(row['data'])
        frame = p4frame.decode_field(p4frame.encode_field(data,
            p4frame.Status.from_byte(row['status'])), data_bytes=len(data))
        assert frame is not None
        return frame
    turn, queue = irs('V27', data='long')
    for at, expected in ((37.259875, 'X27'), (41.009813, 'T27')):
        assert answer(turn, packet(at, sf8=False, frame=recorded(at))).word == expected
    # S2 70.882-74.632: the second trial copy draws the opposite of
    # the saved plain word (here X27). The next unread pair draws Z27.
    for i, expected in enumerate(['T27', 'V27', 'V27'] + ['Z27']*4):
        held = answer(turn, packet(44.759813+3.75*i))
        assert held.word == expected and held.ack_identity is None
        assert not held.current_slot_accepted
    queue.on_host_data(b'our queued application reply')
    frame = recorded(71.009813)
    assert frame.status.byte == 0 and b'CMS via WS8EOC >\r' in frame.data
    assert answer(turn, packet(71.009813, frame=frame)).word == 'Y27'
    obs = packet(78.509813)
    due = obs.stream_sample+n(3.425)
    turn.observe(RegisteredObservation(obs, Registered.NEW), now=due-turn.lead-1)
    selected = turn.decide(due-turn.lead)
    # The grant/watch raster is outside this decision twin. Its unread
    # packet cannot replace the outstanding turn request with a down word.
    assert selected is None or selected.word == 'Y27'
    assert turn.state == State.IRS_BREAKIN and turn._register == 'Z27'


def test_primary_failure_slots_refuse_second_copy_when_identity_is_verified():
    # Decision twin at the requested nominal slots. Unlike the retained live
    # diagnostics, these observations explicitly supply independent physical
    # repeat proof; this does not claim that the recording proves that identity.
    turn, _ = irs('T27')
    assert answer(turn, packet(63.509813)).word == 'T27'
    second = replace(packet(67.259813, repeat_of=63.509813), coherence=.337)
    refusal = answer(turn, second)
    assert refusal.word == 'Z27' and refusal.ack_identity is None
    clean = ack_frame(n(71.009813), b'CMS via WS8EOC >\r', 0, Kind.LONG)
    taking = answer(turn, packet(71.009813, frame=clean.observation.frame))
    assert taking.word == 'X27'
    assert answer(turn, packet(74.759813)).word == 'X27'
    second = replace(packet(78.509813, repeat_of=74.759813), coherence=.562)
    refusal = answer(turn, second)
    assert refusal.word == 'Z27' and refusal.ack_identity is None
    assert b''.join(turn.delivered) == b'CMS via WS8EOC >\r'


@pytest.mark.parametrize('take', [False, True])
def test_sf8_engine_channel_evidence_reaches_the_answer_policy(take):
    from hfmodem.shrike import p4frame, p4longdecode
    frame = p4frame.decode_field(p4frame.encode_field(b'engine repeat'.ljust(141, b'\x1e'),
        p4frame.Status.from_byte(1)), data_bytes=141)
    geometry = p4longdecode.geometry(4)
    coded = p4longdecode.codeword(frame, geometry)
    fields = (1-2.*coded)*4.
    rx = P4Receiver(FS, admitted=True)
    turn, _ = irs()
    for at in (10., 13.75):
        member = p4longdecode.LongMember(geometry, fields)
        entry = rx._start_long((n(at), 0., 'sf8'), (member,), packet(at))
        obs = entry['obs']
        assert obs.repeat_of == (None if at == 10. else n(10.))
        # The first copy is untaken at this IRS. The independent ideal
        # channel model is identity evidence, never a surrogate CRC credit.
        if take and at == 13.75:
            decoded = entry['search'].advance().frame
            assert decoded == frame
            obs = replace(obs, frame=decoded, provisional=False)
        proposal = answer(turn, obs)
        assert proposal.word == ('X27' if at == 10. else 'W27' if take else 'Z27')
    assert b''.join(turn.delivered) == (b'engine repeat' if take else b'')


@pytest.mark.parametrize('name,us,start,first,second,register,expected,kind', [
    ('s1-1002', 'VA3ZTF', 90.8, 90.85, 92.1, 'X27', 'Z27', Kind.NORMAL),
    ('s2-1128', 'B', 74.9, 74.96, 78.7118, 'X27', 'Z27', Kind.LONG),
    ('s2-1128', 'B', 33.65, 33.707, 37.457, 'V27', 'W27', Kind.LONG),
    ('s2-1128', 'B', 93.65, 93.707, 97.457, 'X27', 'W27', Kind.LONG),
])
def test_stock_answer_replay_twins(monkeypatch, name, us, start, first, second, register, expected, kind):
    rows = [dict(r) for r in stock.tape(name)]
    if expected == 'W27':
        # The retained timeline omits these peer copies. Fill the measured
        # onsets/form/outcomes from P4-DOWN-1218, using synthetic source.
        # This is an IRS decision twin, not a claim to recover untaped bytes.
        rows = [r for r in rows if not (r['side'] != us and first-.1 < r['t'] < second+.1)]
        for at in (first, second):
            rows.append(dict(t=at, side='A', kind='long', form='sf8', status=1,
                payload_hex=b'twin source'.ljust(141, b'\x1e').hex(), read=True))
        rows.sort(key=lambda r:r['t'])
    monkeypatch.setattr(stock, 'tape', lambda selected: rows)
    original = P4Receiver.register
    origin = start-2.
    def register_copy(rx, obs):
        at = obs.stream_sample/FS+origin
        if obs.kind == kind and (abs(at-first) < .005 or abs(at-second) < .005):
            unread = abs(at-first) < .005 or expected == 'Z27'
            obs = replace(obs, frame=None if unread else obs.frame,
                provisional=unread, placed=True,
                sf8=kind == Kind.LONG,
                form='robust-long/SL4' if kind == Kind.LONG else 'normal-short',
                repeat_of=n(first-origin) if abs(at-second) < .005 else None)
        return original(rx, obs)
    monkeypatch.setattr(P4Receiver, 'register', register_copy)
    def prime(turn, at): turn._register = register
    delivered = []
    end = second+3.6 if kind == Kind.LONG else 99.4
    keys = stock.twin(name, us, start, end,
        prime=prime, data='none', role='irs',
        host=SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None))
    words = [k for k in keys if k.kind == 'word']
    assert [k.word for k in words[:2]] == [register, expected]
    assert [k.t for k in words[:2]] == pytest.approx(
        [first+(3.425 if kind == Kind.LONG else .925), second+(3.425 if kind == Kind.LONG else .925)], abs=.005)
    if kind == Kind.NORMAL:
        # CUTCOUNT / S1: refusal credits nothing; v8/c2 and v59/c3
        # are controls, then the same source is taken as SF8/c3 (0x03).
        assert [k.word for k in words] == ['X27', 'Z27', 'X27', 'U27', 'X27']
        assert [k.t for k in words[2:]] == pytest.approx([94.275, 95.525, 99.274], abs=.005)
        lower = next(r for r in rows if r['t'] == 95.849)
        assert lower['status'] == 3
        assert b''.join(delivered) == bytes.fromhex(lower['payload_hex']).rstrip(b'\x1e')
    else:
        assert len(words) == 2
    assert not keys.refused


def test_taking_an_offered_recovery_keeps_the_turn_request():
    turn, queue = machine(role='irs', data='long', breakin='stock',
        answer_offset=.925, long_answer_offset=3.425)
    turn._register = 'X27'
    queue.on_host_data(b'our queued reply')
    assert answer(turn, packet(10.)).word == 'X27'
    frame = ack_frame(n(13.75), b'offer', 0x41, Kind.LONG).observation.frame
    proposal = answer(turn, packet(13.75, frame=frame, repeat_of=10.))
    assert (proposal.kind, proposal.status, proposal.state) == (Kind.BODY, 0x40, State.IRS_BREAKIN)


def test_ff447d40_pin_retains_the_preceding_t_trial_and_x_recovery():
    from hfmodem.tests.shrike.test_p4_ws8eoc_0048_1216 import recording
    probe, _, _ = recording()
    rows = [e for e in probe['emissions'] if e.get('kind') == Kind.LONG
            and 169 < e['audio_start']/FS < 181]
    assert len(rows) == 4
    assert [e['level'] for e in rows] == [3]*4
    assert [e['status'] for e in rows] == [0x60, 0x60, 0x61, 0x61]
    assert rows[0]['payload'] == rows[1]['payload'] and rows[2]['payload'] == rows[3]['payload']
    heard = [next(h for h in probe['heard'] if h.get('responds_to') == e['audio_start']
                  and h['kind'] == Kind.WORD and not h['provisional'])['word'] for e in rows]
    assert heard == ['T27', 'X27', 'X27', 'Z27']
    turn, _ = irs('T27')
    assert answer(turn, packet(rows[0]['audio_start']/FS, sf8=False)).word == 'T27'
    # The taped X recovers the preceding T trial; it is not another T up.
    from hfmodem.shrike.p4turn import Proposal
    turn._next = Proposal(Kind.WORD, rows[1]['audio_start']+n(3.425),
                          word='X27', state=State.IRS_ANSWER)
    turn.keyed()
    first, second = (e['audio_start']/FS for e in rows[2:])
    assert answer(turn, packet(first, sf8=False)).word == 'X27'
    refusal = answer(turn, packet(second, sf8=False, repeat_of=first))
    assert refusal.word == 'Z27' and refusal.ack_identity is None


@pytest.mark.parametrize('take,expected', [(False, 'Z27'), (True, 'W27')])
def test_verified_sf8_repeat_can_end_a_held_t_trial(take, expected):
    # The requested row-41/42 rule also applies after T once actual copy
    # identity is established. This is distinct from the tape's unverified
    # held-T failures; no numerical decoder diagnostic can enter this path.
    turn, _ = irs('T27')
    assert answer(turn, packet(10.)).word == 'T27'
    frame = ack_frame(n(13.75), b'checked repeat', 1, Kind.LONG).observation.frame if take else None
    proposal = answer(turn, packet(13.75, frame=frame, repeat_of=10.))
    assert proposal.word == expected
    assert b''.join(turn.delivered) == (b'checked repeat' if take else b'')


@pytest.mark.parametrize('take', [False, True])
def test_selected_word_drives_exactly_one_sender_step_and_the_right_source(take):
    from hfmodem.shrike import p4frame
    from hfmodem.tests.shrike.test_p4_trial27_1217 import respond
    sender, queue = machine(data='long', long_level=4, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425)
    source = b'A'*141+b'B'*200+b'C'*100
    queue.on_host_data(source)
    sender._first_data = False
    sender.counter, sender._heard, sender._plain_heard = 1, 'X27', 'X27'
    sender._data(n(10.))
    sender.keyed()
    receiver, _ = irs()
    held = answer(receiver, packet(10.))
    repeated = respond(sender, held.word, 13.425, False)
    assert repeated.stream_sample == n(13.75) and repeated.payload == source[:141]
    frame = p4frame.decode_field(p4frame.encode_field(repeated.payload,
        p4frame.Status.from_byte(repeated.status)), data_bytes=141) if take else None
    selected = answer(receiver, packet(13.75, frame=frame, repeat_of=10.))
    following = respond(sender, selected.word, 17.175, False)
    assert following.kind == Kind.LONG and following.level == 3
    assert following.stream_sample == n(17.5)
    assert (following.status & 3, following.payload, queue.tx_acked_bytes) == (
        (2, source[141:210], 141) if take else (1, source[:69], 0))
    assert b''.join(receiver.delivered) == (source[:141] if take else b'')


def test_a_retained_old_receipt_cannot_credit_the_refused_packet():
    turn, _ = irs()
    prior = ack_frame(n(6.25), b'prior source', 0, Kind.LONG).observation.frame
    taken = answer(turn, packet(6.25, frame=prior))
    assert taken.word == 'V27'
    held = answer(turn, packet(10.))
    assert held.word == 'V27' and not held.current_slot_accepted
    refusal = answer(turn, packet(13.75, repeat_of=10.))
    assert refusal.word == 'Z27' and refusal.ack_identity is None
    assert turn.acked_counter == 0 and turn._last_ack[0] == (prior.status.byte, prior.data)
    assert b''.join(turn.delivered) == b'prior source'


@pytest.mark.parametrize('level', [3, 4, 5])
def test_complete_long_frontend_carries_raw_repeat_proof_to_irs(monkeypatch, level):
    from hfmodem.core import wav
    from hfmodem.shrike import p4longtx
    from hfmodem.shrike.p4receiver import Clock, Expect
    from hfmodem.tests.evidence import CAPTURES
    rx = P4Receiver(FS, admitted=True, cfo_hz=0.)
    rx.expected = True
    rx.enable_hold()
    # Simulate this IRS not taking either copy; retain the actual placement,
    # demapping, regions and physical-copy comparison of submitted audio.
    monkeypatch.setattr(rx, '_advance_long', lambda entry: None)
    turn, _ = irs()
    previous = None
    for at, repeat in ((10., False), (13.75, True)):
        if level < 5:
            # Replay one complete recorded physical field twice, retaining
            # its measured RF tail. Native SF8's finite synthesis pulse ends
            # before the live reader's RF-tail guard (staged_p4._Receiver).
            name, onset, cfo = (('onair-0929-0121', 2688057, 1.54) if level == 3
                                else ('onair-1002-2154', 3528586, .69))
            window = wav.read(require_input(CAPTURES/name/'stream.flac'), FS,
                              start=onset-n(.1), stop=onset+n(3.4))
        else:
            wave = p4longtx.long_packet(b'physical repeat', 1, fs=FS, repeat=repeat)
            window = np.r_[np.zeros(n(.1)), wave, np.zeros(n(.1))]
            cfo = 0.
        rx.clock = Clock(Expect.PACKET, n(at), .33, 3.75, cfo)
        origin = n(at)-n(.1)
        obs = (rx._sf8_long(window, origin) if level == 4 else
               rx._normal_long(window, origin)[0] if level == 5 else
               rx._packet(window, origin, long_fallback=True))
        assert obs is not None and obs.frame is None and obs.placed, rx.live_events
        assert obs.repeat_of == previous
        assert answer(turn, obs).word == ('X27' if previous is None else 'Z27')
        previous = obs.stream_sample
    assert turn.acked_counter is None and not turn.delivered


def test_normal_frontend_carries_raw_repeat_proof_without_a_second_demap(monkeypatch):
    from hfmodem.shrike import p4shortlevels, p4shorttx
    from hfmodem.shrike.p4receiver import Clock, Expect
    rx = P4Receiver(FS, admitted=True, cfo_hz=0.)
    rx.enable_hold()
    monkeypatch.setattr(rx.hold, '_normal_decode', lambda *args: None)
    monkeypatch.setattr(p4shortlevels.ShortDecode, 'decode', lambda *args: None)
    calls = []
    candidates = p4shortlevels.candidates
    def demap(*args, **kwargs):
        calls.append(1)
        return candidates(*args, **kwargs)
    monkeypatch.setattr(p4shortlevels, 'candidates', demap)
    turn, _ = irs()
    previous = None
    for at, header in ((10., 'A'), (11.25, 'B')):
        wave = p4shorttx.short_packet(b'normal repeat', 1, fs=FS, header=header)
        window = np.r_[np.zeros(n(.05)), wave, np.zeros(n(.1))]
        rx.clock = Clock(Expect.PACKET, n(at), .33, 1.25, 0.)
        obs = rx._normal(window, n(at)-n(.05))
        assert obs is not None and obs.frame is None
        assert obs.repeat_of == previous
        assert answer(turn, obs).word == ('X27' if previous is None else 'Z27')
        previous = obs.stream_sample
    assert len(calls) == 2 and not turn.delivered


def test_unread_lower_forms_keep_one_step_refusals_without_taking_source():
    from hfmodem.tests.shrike.test_p4_trial27_1217 import respond
    sender, queue = machine(data='long', long_level=4, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425)
    source = b'unchanged outstanding source'*20
    queue.on_host_data(source)
    sender._first_data = False
    sender._heard = 'X27'
    sender._data(n(10.))
    sender.keyed()
    receiver, _ = irs()
    held = answer(receiver, packet(10.))
    respond(sender, held.word, 13.425, False)
    refusal = answer(receiver, packet(13.75, repeat_of=10.))
    for word_at, expected in ((17.175, 3), (24.675, 2), (32.175, Kind.CHIRP)):
        assert refusal.word == 'Z27' and refusal.ack_identity is None
        lower = respond(sender, refusal.word, word_at, False)
        assert (lower.kind == Kind.CHIRP if expected == Kind.CHIRP else lower.level == expected)
        assert lower.status & 3 == 0 and source.startswith(lower.payload)
        assert queue.tx_acked_bytes == 0
        if expected != Kind.CHIRP:
            # Our receiver holds Z27 on the first unread copy of each form,
            # and the sender keys it again before lowering (S3 1.850-4.350).
            first = lower.stream_sample/FS
            held = answer(receiver, packet(first, sf8=False))
            again = respond(sender, held.word, word_at + 3.75, False)
            assert held.word == 'Z27' and again.repeat and again.payload == lower.payload
            refusal = answer(receiver, packet(first + 3.75, sf8=False, repeat_of=first))
    assert not receiver.delivered


def _w27_normal_sender(row, heard, tail=b'new bytes after the taken repeat'*8):
    from hfmodem.tests.shrike.test_p4_cutcount_1218 import seed
    turn, queue, source, tail = seed(row, tail=tail)
    turn._heard = turn._plain_heard = heard
    if row['kind'] == 'normal':
        turn.data_kind = Kind.NORMAL
    return turn, queue, source, tail


def _keyed_from(turn, prepared, packet):
    from hfmodem.shrike import p4waveforms
    assert p4waveforms.cache_key(packet.kind, word=packet.word, value=packet.value,
        payload=packet.payload, status=packet.status, level=packet.level, header=packet.header,
        repeat=packet.repeat, chirp_slot=packet.chirp_slot) in prepared


@pytest.mark.parametrize('partial', [False, True])
def test_ve3kpg_0559_w27_takes_c3_once_and_cuts_new_bytes_through_the_sl4_pair(partial):
    # VE3KPG-80 12-18 05:59:26Z: c3 normal 184.992 held X27, its repeat
    # 186.242 drew W27 187.166; the flown new c0 normal 187.492 drew Z27.
    # Row 10 takes once and lowers at counter +1; row 12's pair is the
    # only stock way from a normal short to SL4 (S1 93.350, 94.600).
    from hfmodem.shrike import p4waveforms
    from hfmodem.tests.shrike.test_p4_cutcount_1218 import answer as reply, row_at
    first = row_at('20261218T055926', 186.242)
    assert (first['kind'], first['status'], first.get('level')) == ('normal', 3, None)
    turn, queue, source, tail = _w27_normal_sender(first, 'X27')
    prepared = p4waveforms.reachable_keys(turn)
    entry = reply(turn, 'W27', partial)
    assert (entry.kind, entry.value, entry.header) == (Kind.SHORT, 10, 'A')
    assert entry.stream_sample == first['audio_start']+round(1.25*FS)
    _keyed_from(turn, prepared, entry)
    assert queue.tx_acked_bytes == len(source) and not turn.outbox.inflight
    prepared = p4waveforms.reachable_keys(turn)
    announce = reply(turn, 'X27', partial)
    assert (announce.kind, announce.value, announce.header) == (Kind.SHORT, 57, 'A')
    _keyed_from(turn, prepared, announce)
    prepared = p4waveforms.reachable_keys(turn)
    cut = reply(turn, 'U27', partial)
    assert (cut.kind, cut.level, cut.status & 3, cut.payload) == (Kind.LONG, 4, 1, tail[:141])
    assert cut.stream_sample-entry.stream_sample == round(2.5*FS)
    _keyed_from(turn, prepared, cut)
    assert queue.tx_acked_bytes == len(source)
    following = reply(turn, 'X27', partial)
    assert (following.kind, following.level, following.status & 3) == (Kind.LONG, 4, 2)
    assert queue.tx_acked_bytes == len(source)+141
    assert following.payload and tail[141:].startswith(following.payload)


@pytest.mark.parametrize('counter', range(4))
@pytest.mark.parametrize('heard', ['X27', 'V27'])
def test_w27_normal_pair_uses_the_next_counter_for_any_taken_counter(counter, heard):
    # Row 10's counter +1 is the pair's first short; the SL4 long carries
    # the announcer's counter, as row 12 does. Either plain word before W.
    from hfmodem.tests.shrike.test_p4_cutcount_1218 import answer as reply, row_at
    row = dict(row_at('20261218T055926', 186.242), status=counter)
    turn, queue, source, tail = _w27_normal_sender(row, heard)
    entry = reply(turn, 'W27')
    assert entry.kind == Kind.SHORT and (2-entry.value) % 4 == (counter+1) % 4
    assert reply(turn, 'X27').value == 56+(2-(counter+2)) % 4
    cut = reply(turn, 'U27')
    assert (cut.kind, cut.level, cut.status & 3, cut.payload) == (Kind.LONG, 4, (counter+2) % 4, tail[:141])
    assert reply(turn, 'X27').status & 3 == (counter+3) % 4
    assert queue.tx_acked_bytes == len(source)+141


def test_w27_to_a_normal_with_nothing_queued_keys_no_lower_form_announcement():
    # Nothing waits behind the taken packet: there are no next bytes to lower.
    from hfmodem.tests.shrike.test_p4_cutcount_1218 import answer as reply, row_at
    row = row_at('20261218T055926', 186.242)
    turn, queue, source, _ = _w27_normal_sender(row, 'X27', tail=b'')
    following = reply(turn, 'W27')
    assert following.kind == Kind.NORMAL and not following.payload
    assert queue.tx_acked_bytes == len(source)


def test_w27_to_an_sl4_long_still_steps_directly_at_counter_plus_one():
    # Row 10 itself (S2 37.460 -> 41.207): no shorts between long forms.
    from hfmodem.tests.shrike.test_p4_cutcount_1218 import answer as reply
    row = dict(kind='long', level=4, status=1, audio_start=round(37.457*FS),
               payload=(b'S2 SF8 c1 field '*9)[:141].hex())
    turn, queue, source, tail = _w27_normal_sender(row, 'V27')
    cut = reply(turn, 'W27')
    assert (cut.kind, cut.level, cut.status & 3, cut.payload) == (Kind.LONG, 3, 2, tail[:69])
    assert cut.stream_sample == round((37.457+3.75)*FS)
    assert queue.tx_acked_bytes == len(source)
