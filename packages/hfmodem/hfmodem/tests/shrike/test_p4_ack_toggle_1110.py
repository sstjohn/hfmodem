# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
import json

import pytest

from hfmodem.shrike import p4frame
from hfmodem.shrike.p4receiver import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import State
from hfmodem.tests.evidence import OPERATOR_DATA, RECORD, require_input
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, body, machine, propose_ack, word


ARMS = [
    ('captures/onair-1002-2150', None,
     {('long', 0x61): 'X27', ('long', 0x62): 'V27'}),
    ('data/evidence/c527a46bc33eedd369387af8c946aeca8d5e469585eeb318edc3371bb019a10b', None,
     {('long', 0x62): 'X27', ('long', 0x03): 'X27'}),
    ('captures/onair-0930-2206', None,
     {('chirp', 0x61): 'X27', ('chirp', 0x62): 'V27'}),
    ('captures/onair-0929-2243', None,
     {('long', 0x61): 'X27', ('long', 0x62): 'V27'}),
    ('captures/onair-0929-0939', None,
     {('body', 0): 'X27', ('normal', 1): 'V27', ('normal', 2): 'X27'}),
    ('data/evidence/c1fa02eea632671a6d99d813f7382761e1be2c3f29ffa2a2d78be131aeab124a', 289*FS,
     {('body', 0): 'X27', ('normal', 0x61): 'V27', ('long', 0x63): 'X27',
      ('long', 0x60): 'V27', ('chirp', 0x60): 'V27', ('chirp', 0x61): 'X27',
      ('chirp', 0xe2): 'T27', ('chirp', 0x63): 'X27',
      # Row 38: the 10-27 06:43Z idle rungs now draw T27 by position
      # (k0003 1485.237/1487.737), changing the register for this suffix.
      ('chirp', 0x00): 'X27', ('chirp', 0x41): 'T27', ('chirp', 0x42): 'X27'}),
]


def registrations(path, end):
    if path.startswith('data/evidence/'):
        path = str(require_input(path))
    stem = path.removeprefix('operator-data/')
    probe = OPERATOR_DATA / stem / 'p4-probe.json'
    if stem == path or not probe.is_file():
        probe = RECORD / stem / 'p4-probe.json'
    require_input(probe)
    copies = {}
    for row in json.loads(probe.read_text())['heard']:
        counted = (row['kind'] in ('body', 'normal', 'long', 'chirp')
                   and row.get('status') is not None and row.get('data') is not None)
        control = row['kind'] == 'short' and row.get('value') is not None
        if (counted or control) and (end is None or row['onset_sample'] < end):
            copies[round(row['onset_sample']/FS, 1)] = row
    return sorted(copies.values(), key=lambda row: row['onset_sample'])


def registered(row):
    kind, at = Kind(row['kind']), row['onset_sample']
    obs = replace(body(at).observation, kind=kind, frame=None,
                  header=row.get('header') or 'A', value=row.get('value'),
                  speedlevel=row.get('speedlevel'), sf8=row.get('sf8', False))
    if row.get('status') is not None:
        data = bytes.fromhex(row['data'])
        frame = p4frame.decode_field(p4frame.encode_field(
            data, p4frame.Status.from_byte(row['status'])), data_bytes=len(data))
        assert frame is not None and frame.data == data
        obs = replace(obs, frame=frame)
    return RegisteredObservation(obs, Registered.NEW)


def recorded_answer(turn, reg):
    obs = reg.observation
    phase = turn._announced_phase
    if phase is not None and turn._announcing_repeat(obs):
        # Class B, rows 4/35b/36, rule 1: VE3KPG-40 12-12 19:39Z,
        # K4MSU-80 12:52Z and WS8EOC-40 14:23Z omit intervening short slots.
        short_due = obs.stream_sample + round(turn.t[Kind.SHORT]*FS)
        first = phase.onset + round(turn.t[phase.kind]*FS)
        due = first + round((short_due-first)/phase.cycle)*phase.cycle
        owned = abs(due-short_due) <= round(.035*FS)
        turn.observe(reg, now=obs.stream_sample)
        reply = turn.decide((due if owned else short_due)-turn.lead)
        if not owned:
            assert reply is None
            return None
        assert reply is not None and (reply.word, reply.stream_sample) == ('U27', due)
        return reply
    reply = propose_ack(turn, reg)
    assert reply is not None
    return reply


@pytest.mark.parametrize('path,end,expected', ARMS, ids=[r[0].split('/')[-1] for r in ARMS])
def test_recorded_packets(path, end, expected):
    turn, _ = machine(role='irs')
    first = {}
    last_identity, taking_word, last_chirp = None, None, None
    for row in registrations(path, end):
        register = turn._register
        reg = registered(row)
        reply = recorded_answer(turn, reg)
        if reply is None:
            continue
        if row['kind'] != 'short':
            # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: a sender
            # repeating the same field still needs its first taking word.
            identity = reg.observation.frame.status.byte, reg.observation.frame.data
            # A new chirp in the slot behind a read one asks up (WS8EOC-80
            # 12-17 05:26Z, T27 at 121.612).
            second = (row['kind'] == 'chirp' and last_chirp is not None and taking_word != 'T27'
                      and abs(row['onset_sample'] - last_chirp - 3.75*FS) < .035*FS)
            word = (taking_word if identity == last_identity else 'T27' if second else
                    'V27' if register == 'X27' else 'X27')
            assert reply.word == word, row
            last_identity, taking_word = identity, reply.word
            last_chirp = row['onset_sample'] if row['kind'] == 'chirp' else None
        first.setdefault((row['kind'], row.get('status')), reply.word)
        turn.keyed()
    assert {key: first.get(key) for key in expected} == expected
    if '233501' in path:
        from hfmodem.tests.shrike.test_p4_late_long_ack_1010 import DATA_62, DATA_03
        fields = {r['status']: bytes.fromhex(r['data']) for r in registrations(path, end)
                  if r['kind'] == 'long'}
        assert fields == {0x62: DATA_62, 0x03: DATA_03}


def short(at, value=13):
    obs = replace(body(at).observation, kind=Kind.SHORT, frame=None, value=value, header='A')
    return RegisteredObservation(obs, Registered.NEW)


def key_packet(turn, at, status, kind=Kind.NORMAL, **tags):
    reg = ack_frame(at, b'packet', status, kind)
    reg = replace(reg, observation=replace(reg.observation, **tags))
    answer = propose_ack(turn, reg)
    assert answer is not None
    turn.keyed()
    return answer


def test_unread_mid_chain_repeats_word():
    # Nothing decoded keys the register again (k0078b V27 x30, mon 4001-4006).
    turn, _ = machine(role='irs')
    key_packet(turn, FS, 0)
    key_packet(turn, 300000, 1)
    at = 480000
    unread = replace(body(at).observation, kind=Kind.NORMAL, frame=None)
    turn.observe(RegisteredObservation(unread, Registered.NEW))
    reply = turn.decide(at+round(.92*FS)-turn.lead)
    assert reply.word == 'V27'
    turn.keyed()
    assert turn._register == 'V27'


@pytest.mark.parametrize('kind,tags', [
    (Kind.BODY, {}), (Kind.LONG, {}), (Kind.NORMAL, {}), (Kind.CHIRP, {}),
    (Kind.LONG, {'speedlevel': 'SL5-long'}),
])
@pytest.mark.parametrize('control,control_answer', [
    (7, 'X27'), (13, 'X27'), (38, 'X27'), (49, 'U27'), (59, 'U27'),
])
def test_unread_after_mid_chain_control_rekeys_the_control_answer(kind, tags, control, control_answer):
    """An unread packet after a control answer keys that answer again, and the
    next packet read draws a word other than it (k0049 1650-1654, S2 3.112)."""
    turn, _ = machine(role='irs')
    assert key_packet(turn, FS, 1, kind, **tags).word == 'X27'
    second = 'T27' if kind == Kind.CHIRP else 'V27'
    assert key_packet(turn, 200000, 2, kind, **tags).word == second
    reg = short(turn.last.stream_sample + round(.330*FS), control)
    reg = replace(reg, observation=replace(reg.observation, placed=True),
                  responds_to=turn.last.stream_sample)
    assert propose_ack(turn, reg).word == control_answer
    turn.keyed()
    phase = turn._announced_phase if control >= 48 and kind in (Kind.BODY, Kind.NORMAL) else None
    # Class B, rows 4/34/35b/36, rule 1: VE3KPG-40 12-12 19:39Z,
    # K4MSU-80 12:52Z and WS8EOC-40 14:23Z retain the long answer raster.
    at = phase.onset if phase is not None else 480000
    unread = replace(body(at).observation, kind=kind, frame=None, **tags)
    due = at + round(turn.t[phase.kind if phase is not None else kind]*FS)
    turn.observe(RegisteredObservation(unread, Registered.NEW), now=due-turn.lead)
    answer = turn.decide(due-turn.lead)
    if answer is None:
        turn.silence(due-turn.lead, answer_due=due)
        answer = turn.decide(due-turn.lead)
    assert answer.word == control_answer and not answer.current_slot_accepted
    turn.keyed()
    assert turn._register == control_answer
    assert key_packet(turn, 700000, 3, kind, **tags).word == (
        'V27' if control_answer == 'X27' else 'X27')


@pytest.mark.parametrize('control', [7, 13, 38, 49, 59])
def test_unread_control_repeat_keeps_held_control_answer(control):
    turn, _ = machine(role='irs')
    assert key_packet(turn, FS, 1).word == 'X27'
    assert key_packet(turn, 200000, 2).word == 'V27'
    accepted = propose_ack(turn, short(350000, control))
    # S1 94.600: a short from 48 up draws U27, v49 included.
    assert accepted.word == ('U27' if control >= 48 else 'X27')
    assert accepted.peer_control == control
    turn.keyed()
    held = turn._held_answer
    due = turn.last.stream_sample + round(1.25*FS)
    turn.silence(due-turn.lead, answer_due=due)
    answer = turn.decide(due-turn.lead)
    assert answer.word == accepted.word and answer.peer_control == control
    assert answer.purpose is None and answer.ack_identity is None
    assert not answer.current_slot_accepted
    turn.keyed()
    assert turn._register == accepted.word and turn._held_answer == held


@pytest.mark.parametrize('held_state,register', [
    ('none', 'V27'), ('epoch', 'X27'), ('generation', 'X27')])
def test_unread_long_keys_the_register(held_state, register):
    # V27 at link-up is the register (w0913 493.5, k0054a 137.0).
    turn, _ = machine(role='irs')
    if held_state != 'none':
        assert propose_ack(turn, short(FS)).word == 'X27'
        turn.keyed()
        if held_state == 'epoch':
            turn._receive_epoch += 1
        else:
            turn._peer_generation += 1
    at = 480000
    unread = replace(body(at).observation, kind=Kind.LONG, frame=None)
    due = at + round(turn.t[Kind.LONG]*FS)
    turn.observe(RegisteredObservation(unread, Registered.NEW), now=due-turn.lead)
    answer = turn.decide(due-turn.lead)
    assert answer.word == register
    assert answer.ack_identity is None and not answer.current_slot_accepted
    turn.keyed()
    assert turn._register == register


def test_refused_key_records_nothing():
    turn, _ = machine(role='irs')
    assert propose_ack(turn, ack_frame(FS, b'unkeyed', 1)).word == 'X27'
    turn.refused('deadline')
    assert turn._register == 'V27'
    assert key_packet(turn, 300000, 2).word == 'X27'


@pytest.mark.parametrize('heard,answer', [(None, 'V27'), ('X27', 'V27'), ('V27', 'X27'), ('V27', 'V27')])
def test_iss_hold_counted_idle_and_handback_seed(heard, answer):
    """A word other than the last heard takes the idle; V27 again is a handback
    (S2 10.282, k0003 1526.161)."""
    turn, _ = machine(data='body')
    turn._heard = heard
    turn._idle(FS)
    idle = turn.keyed()
    at = idle.stream_sample+round(.935*FS)
    # Unassociated and weak words do not commit the idle or seed a handback.
    turn.observe(word(answer, at-400, responds_to=None))
    assert turn._acked_idle is None
    weak = word(answer, at-200, responds_to=idle.stream_sample)
    turn.observe(replace(weak, observation=replace(weak.observation, weak=True)))
    assert turn._acked_idle is None
    turn.observe(word(answer, at, responds_to=idle.stream_sample))
    if answer == heard:
        offer = turn.decide(at+round(.30*FS))
        assert (offer.kind, offer.state) == (Kind.BODY, State.ISS_HANDBACK)
        assert turn._acked_idle is None and turn.counter == 0
        turn.keyed()
        turn.observe(word('X27', offer.stream_sample+round(.935*FS),
                          responds_to=offer.stream_sample))
        assert offer.status == 0x41 and turn.counter == 2
    else:
        assert turn._acked_idle == idle.stream_sample
        assert turn._heard == answer and turn.counter == 1
        assert not any(e['event'] == 'handback-offer' for e in turn.link_events)


def test_decoded_ws8eoc_normal_long_tag_and_word():
    from hfmodem.shrike import session
    from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
    path = 'data/evidence/3c5f457b5a36d082130d44e12581f28f2607d35348c608cd153cf1e608e59688'
    audio_path = require_input(RECORD / path / 'stream.flac')
    require_input(audio_path)
    row = next(r for r in registrations(path, None) if r['kind'] == 'long')
    at, cfo = row['onset_sample'], row['cfo_hz']
    origin = at-24000
    audio = session.load_wav(str(audio_path), FS)[origin:at+round(3.7*FS)]
    rx = P4Receiver(FS, admitted=True, cfo_hz=cfo, breakin=True)
    rx.enable_hold()
    rx.clock = Clock(Expect.PACKET, at, .330, 3.75, cfo)
    # The real normal-long lattice selects the tag, even before the CRC read.
    observed, coherence = rx._normal_long(audio, origin)
    assert coherence > .6 and observed.frame is not None
    assert observed.speedlevel == 'SL5-long' and not observed.sf8
    assert observed.frame.status.byte == row['status'] == 2
    assert observed.frame.data == bytes.fromhex(row['data']) and len(observed.frame.data) == 203
    turn, _ = machine(role='irs')
    assert key_packet(turn, FS, 1, Kind.LONG, speedlevel='SL5-long').word == 'X27'
    # A long draws the plain words as any packet does (k0003 1491.503).
    answer = propose_ack(turn, RegisteredObservation(observed, Registered.NEW))
    assert answer.word == 'V27'
    turn.keyed()
    assert key_packet(turn, at+240000, 3, Kind.LONG, speedlevel='3').word == 'X27'


@pytest.mark.parametrize('rejection', ['unread', 'provisional', 'weak', 'unexpected', 'refused'])
def test_k4spb_late_chirp_rejected_copy_does_not_advance(rejection):
    rows = registrations(ARMS[-1][0], 289*FS)
    turn, _ = machine(role='irs')
    for row in rows:
        if row['onset_sample'] >= 238*FS:
            break
        if recorded_answer(turn, registered(row)) is not None:
            turn.keyed()
    register = turn._register
    row = next(r for r in rows if r['kind'] == 'chirp'
               and abs(r['onset_sample']/FS-272.26) < .02)
    reg = registered(row)
    if rejection != 'refused':
        changes = {'frame': None} if rejection == 'unread' else {rejection: True}
        reg = replace(reg, observation=replace(reg.observation, **changes))
    answer = propose_ack(turn, reg)
    assert turn._register == register
    if rejection == 'refused':
        assert answer.word == ('V27' if register == 'X27' else 'X27')
        turn.refused('deadline')
    elif answer is not None:
        assert not answer.current_slot_accepted
        turn.keyed()
    assert turn._register == register


def test_recorded_empty_slot_after_k4spb_probes_keys_the_register():
    turn, _ = machine(role='irs')
    rows = registrations(ARMS[-1][0], 289*FS)
    for row in rows:
        if row['onset_sample'] >= 238*FS:
            break
        if recorded_answer(turn, registered(row)) is not None:
            turn.keyed()
    register = turn._register
    due = 250*FS
    turn.silence(due-turn.lead, answer_due=due)
    answer = turn.decide(due-turn.lead)
    assert answer is not None and answer.word == register
    assert answer.ack_identity is None and not answer.current_slot_accepted
    turn.keyed()
    assert turn._register == register
    c0 = next(r for r in rows if r['kind'] == 'chirp' and r['status'] == 0x00
              and abs(r['onset_sample']/FS-272.26) < .02)
    assert propose_ack(turn, registered(c0)).word == ('V27' if register == 'X27' else 'X27')


def test_unread_greeting_at_link_up_keys_v27():
    # V27 to an opening body is the negative acknowledgement (w0913 493.5, k0054a 137.0).
    turn, _ = machine(role='irs')
    rows = registrations('data/evidence/f894bf9fdec6487f22742aae1f23655887ebd27d8a1c020feb49cae6da391e7b', None)
    greeting = registered(next(r for r in rows if r['kind'] == 'body'))
    at = greeting.observation.stream_sample
    due = at + 44160
    turn.observe(replace(greeting, observation=replace(greeting.observation, frame=None)),
                 now=due-turn.lead)
    proposal = turn.decide(due-turn.lead)
    assert proposal is not None and proposal.word == 'V27'
    assert proposal.ack_identity is None and not proposal.current_slot_accepted
    turn.keyed()
    assert turn._register == 'V27'
    assert key_packet(turn, at+180000, 0, Kind.BODY).word == 'X27'


def test_held_u27_survives_recorded_unread_refinement():
    # U27 to v53 is held while its long is unread (o0802 1722.410).
    rows = registrations('data/evidence/f894bf9fdec6487f22742aae1f23655887ebd27d8a1c020feb49cae6da391e7b', None)
    control = next(r for r in rows if r['kind'] == 'short' and r['value'] == 53)
    turn, _ = machine(role='irs')
    assert propose_ack(turn, registered(control)).word == 'U27'
    turn.keyed()
    at = control['onset_sample'] + 60000
    due = at + 163200
    unread = replace(body(at).observation, kind=Kind.CHIRP, frame=None)
    turn.observe(RegisteredObservation(unread, Registered.NEW), now=due-turn.lead)
    proposal = turn.decide(due-turn.lead)
    assert proposal is not None and proposal.word == 'U27'
    assert proposal.purpose == 'repeat-request' and proposal.peer_control is None
    turn.observe(RegisteredObservation(unread, Registered.ENRICHED), now=due-turn.lead+1)
    assert turn.can_key(proposal) and turn.decide(due-turn.lead+1) is not None
    turn.keyed()
    assert turn._register == 'U27'


def test_recorded_body_bytes_keep_iss_phase_without_ladder():
    rows = registrations(ARMS[-1][0], 289*FS)
    payload = bytes.fromhex(next(r['data'] for r in rows if r['kind'] == 'body'))
    turn, arq = machine(data='body')
    arq.on_host_data(payload + b'next field')
    turn._begin_data_turn(0)
    sent = turn.keyed()
    assert sent.kind == Kind.BODY and sent.status == 0 and sent.payload == payload
    at = sent.stream_sample + 44160
    turn.observe(word('X27', at, responds_to=sent.stream_sample))
    assert turn._heard == 'X27'
    turn._after_ladder(300000)
    normal = turn.keyed()
    assert normal.kind == Kind.NORMAL and normal.status & 3 == 1
    # X27 again repeats the packet; U27 to data repeats too (k0003 1526.161).
    for repeated in ('X27', 'U27'):
        assert not turn._data_ack(word(repeated, 344160).observation)
    turn.observe(word('V27', 344160, responds_to=normal.stream_sample))
    assert arq.tx_acked_bytes == len(payload) + len(b'next field')
