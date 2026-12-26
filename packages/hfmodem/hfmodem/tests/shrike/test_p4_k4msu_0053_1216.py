# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json

import pytest

from hfmodem.shrike import compress, p4rx, p4sf8rx
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4_bare_y27_0929 import k0003
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4turn import FS, machine, word
from hfmodem.tests.shrike.test_p4turn_long_1110 import taking
from hfmodem.tests.shrike.ledger import Packet, Word, committed

CAPTURE = 'onair-20261216T005315583384Z-9634f787-8d5e-4e5c-8314-3be2dcecd963'
BODY = 5427968
LONG = 6207968
PREFIX = b'\x01/W9SSJ PACTOR test via K4MSU 2'


@cache
def recording():
    capture = OPERATOR_DATA / 'captures' / CAPTURE
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    return probe, tape(capture), tape(capture, 'submitted-tx.json')


@cache
def submitted():
    probe, _, audio = recording()
    rows = [e for e in probe['emissions'] if e['audio_start'] == BODY
            or LONG <= e['audio_start'] <= 7107968]
    fields = []
    for row in rows:
        at = row['output_enqueue_sample']
        if row['level'] == 4:
            origin = at - n(.1)
            recovered = p4rx.recover_robust(
                p4rx.audio_to_baseband(audio[origin:at + n(3.4)], FS),
                reference_start=8000, spread_factor=8, data_symbols=696,
                timing_offsets=range(-64, 65), cfo_hz=(0.,))
            assert recovered.coherence > .98
            decoded = p4sf8rx.decode_symbols(recovered.symbols)
            assert decoded is not None and decoded.frame is not None
            frame = decoded.frame
        else:
            frame = decode(audio, at, Kind(row['kind']),
                           previous=(row['status'] - 1) % 4).frame
        field = source_payload(frame.status, frame.data)
        assert (frame.status.byte, field) == (row['status'], bytes.fromhex(row['payload']))
        fields.append(field)
    assert fields[0] == PREFIX and fields[1].startswith(PREFIX)
    return rows, fields


@cache
def replies():
    probe, audio, _ = recording()
    result = []
    for row in probe['heard']:
        if (row['kind'] != Kind.WORD or row['provisional']
                or row['outcome'] == 'extended'
                or not n(112) < row['onset_sample'] < n(152)):
            continue
        obs = read_word(audio, row['onset_sample'], row['cfo_hz'])
        assert obs.word == row['word'] and obs.score > .98
        result.append((row, replace(obs, stream_sample=row['onset_sample'])))
    return result


def taken(keys, words):
    previous, fields = 'Y27', []
    for row, obs in words:
        packet = keys.get(row['responds_to'])
        if (obs.word != previous and obs.word in ('X27', 'V27', 'T27', 'W27', 'Y27')
                and packet is not None and packet.payload):
            fields.append(packet.payload)
        previous = obs.word
    return b''.join(fields)


def test_submitted_body_and_longs_show_the_taken_31_byte_prefix_twice():
    rows, fields = submitted()
    words = replies()
    assert [(row['onset_sample'], obs.word) for row, obs in words[:4]] == [
        (5383568, 'Y27'), (5472367, 'X27'), (5532362, 'X27'), (5592358, 'Z27')]
    assert [(row['responds_to'], obs.word) for row, obs in words
            if LONG <= row['responds_to'] <= 7107968] == [
        (6207968, 'X27'), (6387968, 'T27'), (6567968, 'X27'),
        (6747968, 'T27'), (6927968, 'X27'), (7107968, 'Y27')]
    keys = {row['audio_start']: Proposal(Kind(row['kind']), row['audio_start'], payload=field)
            for row, field in zip(rows, fields)}
    message = b''.join(fields[1:])
    assert taken(keys, words) == PREFIX + message
    assert message.startswith(b'\x01/W9SSJ PACTOR test via K4MSU 2026-12-16 0053z\x000\x00')


def replay_prefix():
    """Captured row-13 suffix, ending at the first changed refusal control."""
    probe, audio, _ = recording()
    _, fields = submitted()
    message = b''.join(fields[1:])
    turn, queue = machine(data='long', normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425, prekey_lead=.025)
    queue.on_host_data(compress.Supervisor().feed(message))
    assert bytes(queue._outbuf) == message
    turn._first_data = False
    turn._heard = 'X27'
    turn._short(5339183, 1)
    turn.keyed()
    body_row = next(h for h in probe['heard'] if h['kind'] == Kind.BODY
                    and h['onset_sample'] == 5383568)
    request = replace(decode(audio, 5383568, Kind.BODY, body_row['cfo_hz']),
                      stream_sample=5383568)
    whole = {row['responds_to']: obs for row, obs in replies()}
    events = []
    for row in probe['heard']:
        if not n(112) < row['onset_sample'] < n(152):
            continue
        if row['kind'] == Kind.BODY and row['onset_sample'] == 5383568:
            obs = request
        elif row['kind'] == Kind.WORD and row['outcome'] != 'extended':
            obs = replace(whole[row['responds_to']], stream_sample=row['onset_sample'],
                          word=row['word'], provisional=row['provisional'])
        else:
            continue
        # A turn begins on a request read before the slot it is answered in.
        at = BODY - turn.lead - 1 if obs is request else row['received_at_sample']
        events.append((at, 'rx', row, obs))
    events += [(e['audio_start'] - turn.lead, 'tx', e, None) for e in probe['emissions']
               if BODY <= e['audio_start'] <= 7107968]
    keys, heads = {}, {}
    for at, side, row, obs in sorted(events, key=lambda e: e[0]):
        if side == 'rx':
            old = heads.get(row['responds_to'])
            reg = RegisteredObservation(obs, Registered(row['outcome']),
                replaced=old if row['outcome'] == 'confirmed' else None,
                responds_to=row['responds_to'],
                answered=turn.last.stream_sample if old is not None
                and turn.last.stream_sample > obs.stream_sample else None)
            if obs.provisional:
                heads[row['responds_to']] = obs
            turn.observe(reg, now=at)
        else:
            proposal = turn.decide(at)
            if row['audio_start'] == BODY:
                # Class B / rows 25/44, rule 3: the renewed Y27 behind
                # our announcing short now earns V27. This fixed-tape
                # row-13 suffix explicitly seeds the captured counter instead
                # of predicting the gateway's reply to that changed grant.
                assert (proposal.kind, proposal.word, proposal.stream_sample) == (
                    Kind.WORD, 'V27', BODY)
                assert queue.tx_acked_bytes == 0
                assert (turn.outbox.inflight or b'')+bytes(queue._outbuf) == message
                turn._begin_data_turn(BODY)
                turn._train_initial_data = False
                turn._next = replace(turn._next, current_slot=request.stream_sample)
                proposal = turn._next
                assert proposal.payload == fields[0] == PREFIX
            if proposal is None and turn._own_slot() == row['audio_start']:
                turn.silence(at)
                proposal = turn.decide(at)
            if proposal is not None and proposal.stream_sample == row['audio_start']:
                keys[proposal.stream_sample] = turn.keyed()
                if proposal.kind == Kind.SHORT and proposal.value == 8:
                    # Class B / CUTCOUNT, S1 row 12: the provisional
                    # normal refusal now keys v8 before the old BODY/SL2
                    # restart. Its later fixed-tape answers addressed that
                    # old restart, so the test continues as an S1 twin.
                    return turn, queue, keys, message
    pytest.fail('recorded prefix did not reach the normal-refusal v8 boundary')


@cache
def replay():
    # Rows 13/22, rule 3: K4MSU's taking X27 retires the counter body's bytes.
    # Class B / CUTCOUNT: replay the captured prefix through NORMAL/Z,
    # then use S1's v8/X, v59/U, SF8/c3 exchange on the corrected raster.
    # The old 129.333 SL2 restart and its fixed peer answers no longer
    # describe our emissions. Keep the complete source/settlement reference.
    turn, queue, keys, message = replay_prefix()
    assert keys[BODY].purpose is None and keys[BODY].payload == PREFIX
    following = keys[BODY + n(1.25)]
    assert (following.kind, following.status, following.payload) == (
        Kind.NORMAL, 1, message[31:71])
    repeated = keys[BODY + n(2.5)]
    assert (repeated.kind, repeated.status, repeated.payload, repeated.header) == (
        following.kind, following.status, following.payload, 'B')
    entry = keys[BODY + n(3.75)]
    assert (entry.kind, entry.value, entry.header) == (Kind.SHORT, 8, 'A')
    assert queue.tx_acked_bytes == 31
    assert turn.outbox.inflight + bytes(queue._outbuf) == message[31:]
    answers = list(replies()[:4])
    row, obs = answers[-1]
    assert obs.word == 'Z27' and row['responds_to'] == repeated.stream_sample

    def check_source():
        # Independent taking-word ledger: source must always be either
        # delivered once or retained, including while controls own no loan.
        sent, _ = committed([Packet.proposal(p) for p in keys.values()],
            [Word(o.stream_sample, o.word, r['responds_to']) for r, o in answers],
            previous='Y27')
        assert sent == message[:len(sent)]
        assert len(sent) == queue.tx_acked_bytes
        assert queue._p4_lent == turn.outbox.inflight
        assert sent + turn.outbox.inflight + bytes(queue._outbuf) == message

    check_source()
    turn.observe(RegisteredObservation(obs, Registered.CONFIRMED,
        responds_to=row['responds_to'], answered=entry.stream_sample), now=row['received_at_sample'])
    check_source()

    def answer(name):
        target = turn.last
        at = target.stream_sample + n(3.425 if target.kind == Kind.LONG else .925)
        reg = word(name, at, responds_to=target.stream_sample)
        answers.append(({'responds_to': target.stream_sample,
                         'provenance': 'S1 normal-refusal twin; not K4MSU tape'},
                        reg.observation))
        turn.observe(reg, now=at+n(.245))
        check_source()
        packet = turn.keyed()
        keys[packet.stream_sample] = packet
        check_source()
        return packet

    announce = answer('X27')
    assert (announce.kind, announce.value, announce.stream_sample) == (
        Kind.SHORT, 59, entry.stream_sample+n(1.25))
    long = answer('U27')
    assert (long.kind, long.level, long.status, long.stream_sample) == (
        Kind.LONG, 4, 3, entry.stream_sample+n(2.5))
    assert long.payload == message[31:172] and queue.tx_acked_bytes == 31
    for _ in range(1 + len(message)//141):
        if not turn.outbox.inflight:
            break
        answer(taking(turn))
    assert taken(keys, answers) == message
    assert queue.tx_acked_bytes == len(message)
    assert not turn.outbox.inflight and not queue._outbuf
    assert not [e for e in turn.link_events if e['event'] == 'answer-deferred'
                and e['at'] == 5383568]
    return turn, queue, keys, message, answers


def test_recorded_prefix_retains_every_refused_byte_at_the_replay_boundary():
    turn, queue, keys, message = replay_prefix()
    sent, _ = committed([Packet.proposal(p) for p in keys.values()],
        [Word(o.stream_sample, o.word, r['responds_to']) for r, o in replies()],
        previous='Y27')
    assert len(message) == 492
    assert sent == message[:31] == PREFIX
    assert queue.tx_acked_bytes == 31
    assert not turn.outbox.inflight and not queue._p4_lent
    assert bytes(queue._outbuf) == message[31:]
    assert len(queue._outbuf) == 461


def test_row13_taking_x27_keeps_only_the_untaken_suffix_through_the_long_restart():
    turn, queue, keys, message, answers = replay()
    assert taken(keys, answers) == message
    assert queue.tx_acked_bytes == len(message) == 492
    assert not turn.outbox.inflight and not queue._outbuf


@pytest.mark.parametrize('partial', [False, True])
def test_row14_stock_k0003_v27_body_replays_its_prefix_after_the_ladder(partial):
    # Row 14 / rule 7: k0003's V27 body answer leaves its prefix in the c2 long.
    start = 1459.5
    audio = k0003(start, 1465.7)
    body = decode(audio, n(1460.937 - start), Kind.BODY, 3.)
    field = source_payload(body.frame.status, body.frame.data)
    word = read_word(audio, n(1461.861 - start), 3.)
    assert word.word == 'V27' and field
    turn, queue = machine(data='long', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425)
    queue.on_host_data(compress.Supervisor().feed(field))
    turn._heard = 'Y27'
    turn._data(body.stream_sample, State.ISS_DATA_ACK, Kind.BODY)
    first = turn.keyed()
    assert first.payload == field
    short = heard(turn, word, partial)
    assert short.kind == Kind.SHORT and short.value == 13
    for at, expected in ((1463.111, 'X27'), (1464.361, 'U27')):
        word = read_word(audio, n(at - start), 3.)
        assert word.word == expected
        following = heard(turn, word, False)
    assert following.kind == Kind.LONG and following.status & 3 == 2
    assert following.payload == field and queue.tx_acked_bytes == 0
