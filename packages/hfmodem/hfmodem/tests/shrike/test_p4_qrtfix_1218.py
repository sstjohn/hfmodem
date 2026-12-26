# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Rows 47–51: VE3KPG's checked terminal short owns the final V27 key."""
from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.core import wav
from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import compress, onair, p4frame, p4oracle
from hfmodem.shrike.operator_qrt import OperatorQrt, QrtStop
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_ack_expiry_0927 import assert_peer_close
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4turn import machine, body, short, word

FS = 48000
RECORD = 'onair-20261218T015200554311Z-c1ea17c2-40a9-48d4-9521-6ecc35b7ed5a'
REFUSAL_RECORD = 'onair-20261218T025547770579Z-7bed8843-c12a-4ac8-b607-e733b63882ec'
ONSET, DUE, COMPLETED, PUBLISHED, ADMISSION = 15070064, 15114464, 15110953, 15111304, 15111548


def capture_dir(record=RECORD):
    return OPERATOR_DATA / 'captures' / record


@cache
def recording():
    p = capture_dir()
    probe = json.loads(require_input(p / 'p4-probe.json').read_text())
    source = require_input(next(p.glob('stream-*.flac')))
    with source.open('rb') as stream, wav.decoded(stream) as decoded:
        rate, audio = wavfile.read(decoded)
    assert rate == FS and audio.dtype == np.int16
    return probe, audio.astype(np.float32)/32768.


def registration(row):
    kind = Kind(row['kind'])
    frame = None
    if row.get('crc_ok'):
        data = bytes.fromhex(row['data'])
        frame = p4frame.decode_field(p4frame.encode_field(data,
            p4frame.Status.from_byte(row['status'])), data_bytes=len(data))
    obs = Observation(kind, FS, 0, row['onset_sample'], row['onset_sample'],
        .758 if kind == Kind.SHORT else .796 if kind == Kind.BODY else 3.28,
        row['cfo_hz'], row['coherence'], frame=frame, value=row.get('value'),
        header=row.get('header'), word=row.get('word'), placed=row['placed'],
        provisional=row['provisional'], walsh_peak=row.get('walsh_peak'),
        weak=row.get('weak', False), unexpected=row.get('unexpected', False),
        score=row.get('score'))
    return RegisteredObservation(obs, Registered(row['outcome']), responds_to=row['responds_to'])


def terminal():
    probe, _ = recording()
    row = next(h for h in probe['heard'] if h.get('value') == 37 and not h['provisional'])
    return registration(row)


def test_recorded_pcm_is_the_checked_terminal_v37():
    _, audio = recording()
    origin = ONSET-n(.1)
    decoded = p4oracle.robust_at(audio[origin:ONSET+n(.86)], FS, .1,
                                terminal().observation.cfo_hz)
    assert (decoded['p4_value'], decoded['p4_hdr'], decoded['p4_walsh_peak']) == (37, 'A', 64)
    assert abs(origin+decoded['first_chip']-ONSET) <= 3


def suffix():
    """Replay checked FQ, counter, grant and idle controls, never seed IRS_CLOSE."""
    probe, _ = recording()
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925,
        long_answer_offset=3.425, prekey_lead=.079, managed_application=True)
    turn._opening = False
    turn._next = None
    turn._open_receive_epoch(14501284)
    turn._next = Proposal(Kind.WORD, 14485732, word='U27', state=State.IRS_ANSWER)
    turn.keyed()
    for row in probe['heard']:
        if not 14501284 <= row['onset_sample'] < ONSET or row['provisional']:
            continue
        reg = registration(row)
        turn.observe(reg, now=row['received_at_sample'])
        if reg.observation.kind == Kind.WORD:
            continue
        due = row['onset_sample'] + n(3.425 if row['kind'] == 'long' else .925)
        answer = turn.arm(due, now=max(row['received_at_sample'], due-turn.lead))
        assert answer is not None, (row['kind'], row['onset_sample'], turn.state,
                                   turn._next, turn.pending, turn._deferred)
        turn.keyed()
        if row['kind'] == 'long':
            turn.finish_application(due+n(.25))
    assert turn.state == State.IRS_ANSWER
    return turn, queue


@pytest.mark.parametrize('register', ['X27', 'V27'])
@pytest.mark.parametrize('app_done', [False, True])
@pytest.mark.parametrize('staged', [False, True])
def test_recorded_direct_v37_commits_terminal_v27_then_ends(register, app_done, staged):
    # VE3KPG 12-18, 313.959667 -> 314.884667. The checked read
    # finishes 281 samples past planning but 595 before physical admission.
    turn, queue = suffix()
    turn._register, turn.app_done = register, app_done
    source = b'queued source stays unacknowledged'
    queue.on_host_data(source)
    assert COMPLETED == DUE-turn.lead+281 and PUBLISHED < ADMISSION
    if staged:
        assert turn.arm(DUE) is not None
        partial = replace(terminal().observation, provisional=True)
        answer = turn.replace(DUE, [(RegisteredObservation(partial, Registered.NEW), ONSET+n(.75)),
            (terminal(), COMPLETED)], now=PUBLISHED, publishable=lambda: True)
    else:
        turn.observe(terminal(), now=COMPLETED)
        answer = turn.decide(PUBLISHED)
    assert (answer.kind, answer.word, answer.state, answer.stream_sample) == (
        Kind.WORD, 'V27', State.IRS_CLOSE, DUE)
    assert turn.peer_close_keyed is None
    turn.keyed()
    assert turn.peer_close_keyed == DUE
    assert_peer_close(turn, DUE+n(1.25)-turn.lead, answer_due=DUE+n(1.25))
    assert (turn.state, turn.reason) == (State.DOWN, 'peer closed')
    assert turn.decide(n(336.134667)) is None
    assert not any(p.kind == Kind.BODY and p.status == 0x20 for p in turn._emissions.values())
    assert bytes(queue._outbuf) == source and queue.tx_acked_bytes == 0


@pytest.mark.parametrize('state', [State.IRS_ANSWER, State.IRS_YIELD, State.IRS_BREAKIN, State.IRS_CLOSE])
def test_every_irs_state_takes_checked_terminal_short(state):
    turn, _ = suffix()
    turn.state = state
    turn.observe(terminal(), now=ONSET+n(.84))
    assert (turn._next.word, turn._next.state) == ('V27', State.IRS_CLOSE)


@pytest.mark.parametrize('staged', [False, True])
def test_checked_v37_replaces_a_different_provisional_short(staged):
    turn, _ = suffix()
    old = replace(terminal().observation, value=25, provisional=True)
    partial = RegisteredObservation(old, Registered.NEW)
    checked = replace(terminal(), outcome=Registered.CONTRADICTED, replaced=old)
    if staged:
        turn.arm(DUE)
        answer = turn.replace(DUE, [(partial, ONSET+n(.75)), (checked, COMPLETED)],
                              now=PUBLISHED, publishable=lambda: True)
    else:
        turn.observe(partial, now=ONSET+n(.75))
        turn.observe(checked, now=COMPLETED)
        answer = turn.decide(PUBLISHED)
    assert (answer.word, answer.state, answer.stream_sample) == ('V27', State.IRS_CLOSE, DUE)
    turn.keyed()
    assert_peer_close(turn, DUE+n(1.25)-turn.lead)
    assert turn.peer_close_keyed == DUE and turn.reason == 'peer closed'


@pytest.mark.parametrize('operator', [False, True])
@pytest.mark.parametrize('keyed_ahead', [False, True])
def test_close_cancels_a_provisional_data_advance_before_its_late_ack(operator, keyed_ahead):
    turn, queue = machine(data='body')
    queue.on_host_data(b'A'*80)
    turn._data(0)
    sent = turn.keyed()
    partial = word('X27', n(.920), partial=True, responds_to=sent.stream_sample)
    turn.observe(partial, now=n(1.130))
    assert turn._data_ahead is not None
    if keyed_ahead:
        turn.keyed()
        assert turn.state == State.ISS_DATA
    now = max(partial.observation.stream_sample+n(.215), turn.last.stream_sample+n(.85))
    if operator:
        turn.finish_application(now, operator=True)
        expected = turn._next
        assert (expected.kind, expected.status) == (Kind.BODY, 0x22 if keyed_ahead else 0x21)
    else:
        at = turn.last.stream_sample+n(.925)
        reg = terminal()
        turn.observe(replace(reg, observation=replace(reg.observation,
            stream_sample=at, first_chip=at)), now=at+n(.84))
        expected = turn._next
        assert expected.purpose == 'peer-close'
        now = at+n(.85)
    assert turn._data_ahead is None
    turn.observe(replace(partial, outcome=Registered.CONFIRMED,
        observation=replace(partial.observation, provisional=False),
        replaced=partial.observation), now=now)
    assert turn._next == expected and queue.tx_acked_bytes == 0
    assert bytes(queue._outbuf) == b'A'*80 and not turn.outbox.inflight
    turn.keyed()
    if not operator:
        assert_peer_close(turn, expected.stream_sample+n(1.25)-turn.lead)
        assert turn.reason == 'peer closed'


def test_peer_close_cancels_an_older_provisional_ladder_exit():
    turn, _ = suffix()
    old = replace(terminal().observation, kind=Kind.WORD, value=None, word='U27',
                  stream_sample=ONSET-n(1.25), first_chip=ONSET-n(1.25), provisional=True)
    turn._ladder_exit = (old.stream_sample, old.word, dict(state=State.ISS_LADDER))
    turn.observe(terminal(), now=COMPLETED)
    expected = turn._next
    turn.observe(RegisteredObservation(replace(old, provisional=False), Registered.CONFIRMED,
                                      replaced=old), now=PUBLISHED)
    assert turn._next == expected and turn.state == State.IRS_CLOSE
    turn.keyed()
    assert_peer_close(turn, DUE+n(1.25)-turn.lead)
    assert turn.reason == 'peer closed'


@pytest.mark.parametrize('state', [State.ISS_LADDER, State.ISS_DATA, State.ISS_DATA_ACK])
def test_sending_state_terminal_short_still_gets_v27(state):
    # Row 51, k0003 1540.461 and S2 121.480: the existing
    # sending-answer-slot close remains the same transaction.
    turn, _ = machine(breakin='stock', answer_offset=.925)
    turn._opening = False
    turn._next = Proposal(Kind.SHORT, FS, value=13, state=state)
    turn.keyed()
    reg = terminal()
    obs = replace(reg.observation, stream_sample=FS+n(.925), first_chip=FS+n(.925))
    turn.observe(replace(reg, observation=obs), now=FS+n(1.765))
    answer = turn.decide(FS+n(1.85)-turn.lead)
    assert (answer.word, answer.state) == ('V27', State.IRS_CLOSE)
    turn.keyed()
    assert_peer_close(turn, answer.stream_sample+n(1.25)-turn.lead)
    assert turn.reason == 'peer closed'


@pytest.mark.parametrize('iss_slot', [False, True])
def test_peer_close_reply_owns_the_physical_slot_across_the_old_word_clock(iss_slot):
    # K4MSU 04:44Z: v37 is heard in a ladder's WORD lane. Its
    # +0.925 reply must replace the old +0.315/next-ISS calculation.
    turn, _ = machine(breakin='stock', answer_offset=.925)
    turn._opening = False
    turn._next = Proposal(Kind.SHORT, FS, value=13, state=State.ISS_LADDER)
    turn.keyed()
    at = FS+n(.925)
    reg = terminal()
    turn.observe(replace(reg, observation=replace(reg.observation,
        stream_sample=at, first_chip=at)), now=at+n(.80))
    due = at+n(.925)
    assert onair._p4_link_due(turn, [], at, .315, at+n(.81), turn.lead, iss_slot) == due
    assert onair._p4_iss_due(turn, at+n(.81), turn.lead) == due


def test_a_following_idle_rung_cannot_reopen_the_keyed_peer_close():
    turn, _ = suffix()
    turn.observe(terminal(), now=COMPLETED)
    turn.keyed()
    turn.observe(short(ONSET+n(1.25), 4), now=ONSET+n(2.09))
    turn.silence(ONSET+n(2.12))
    assert (turn.state, turn.reason) == (State.DOWN, 'peer closed')
    assert turn.decide(ONSET+n(2.12)) is None


@pytest.mark.parametrize('stage', ['before-decode', 'pending', 'armed', 'backlog', 'keyed', 'down'])
def test_ctrl_g_joins_peer_close_without_replacing_owed_answer(stage):
    turn, _ = suffix()
    tx = SimpleNamespace(live=SimpleNamespace(pos=ONSET+n(.84)), settle=.037)
    tx.live.sample_now = lambda: tx.live.pos
    qrt = OperatorQrt(tx, 'W9SSJ', clock=lambda: tx.live.pos/FS)
    if stage == 'before-decode':
        qrt.request(watchdog=False)
        qrt.service(turn=turn)
    if stage in ('armed', 'backlog'):
        turn.arm(DUE)
        turn.replace(DUE, [(terminal(), COMPLETED)], now=PUBLISHED, publishable=lambda: True)
        if stage == 'backlog':
            turn.cancel_slot(replay=False)
    else:
        turn.observe(terminal(), now=COMPLETED)
    if stage in ('keyed', 'down'):
        turn.keyed()
    if stage == 'down':
        assert_peer_close(turn, DUE+n(1.25)-turn.lead)
    selected = None if stage == 'backlog' else turn.decide(PUBLISHED)
    qrt.request(watchdog=False)
    deadline = qrt.sample, qrt.wall
    qrt.service(turn=turn)
    if stage == 'backlog':
        assert turn.decide(PUBLISHED).purpose == 'peer-close'
    else:
        assert turn.decide(PUBLISHED) is selected
    qrt.request(watchdog=False)
    assert (qrt.sample, qrt.wall) == deadline
    if stage not in ('keyed', 'down'):
        turn.keyed()
    if stage != 'down':
        assert_peer_close(turn, DUE+n(1.25)-turn.lead)
    assert turn.reason == 'peer closed' and turn.peer_close_keyed == DUE
    assert not any(p.kind == Kind.BODY and p.status == 0x20 for p in turn._emissions.values())


def test_refused_terminal_answer_is_still_owed_and_cannot_finish_cleanly():
    turn, _ = suffix()
    turn.observe(terminal(), now=COMPLETED)
    turn.refused('deadline', now=DUE)
    assert turn.peer_close_keyed is None and turn.state != State.DOWN
    due = DUE+n(1.25)
    turn.silence(due-turn.lead, answer_due=due)
    answer = turn.decide(due-turn.lead)
    assert (answer.word, answer.state, answer.stream_sample) == ('V27', State.IRS_CLOSE, due)
    turn.keyed()
    assert_peer_close(turn, due+n(1.25)-turn.lead)
    assert turn.reason == 'peer closed' and turn.peer_close_keyed == due


def test_refused_staged_terminal_replays_its_observation_into_the_next_slot():
    turn, _ = suffix()
    turn.arm(DUE)
    answer = turn.replace(DUE, [(terminal(), COMPLETED)], now=PUBLISHED,
                          publishable=lambda: True)
    assert answer.purpose == 'peer-close'
    # The driver's refusal contract retains observations without committing
    # any of the speculative turn/source effects.
    turn.cancel_slot(replay=False)
    turn._refused_due = DUE+1
    assert turn.peer_close_keyed is None and turn.state == State.IRS_ANSWER
    due = DUE+n(1.25)
    turn.arm(due)
    answer = turn.replace(due, now=due-turn.lead, publishable=lambda: True)
    assert (answer.word, answer.state, answer.stream_sample) == ('V27', State.IRS_CLOSE, due)
    turn.keyed()
    assert_peer_close(turn, due+n(1.25)-turn.lead)
    assert turn.reason == 'peer closed' and turn.peer_close_keyed == due


@pytest.mark.parametrize('change,outcome', [({'provisional': True}, Registered.NEW),
    ({'weak': True}, Registered.NEW), ({'unexpected': True}, Registered.NEW),
    ({'placed': False}, Registered.NEW), ({}, Registered.EXPIRED),
    ({}, Registered.DUPLICATE), ({'value': 25}, Registered.NEW), ({'value': 45}, Registered.NEW)])
def test_unchecked_or_ordinary_short_is_not_terminal(change, outcome):
    turn, _ = suffix()
    reg = terminal()
    turn.observe(replace(reg, observation=replace(reg.observation, **change), outcome=outcome),
                 now=ONSET+n(.84))
    assert turn._peer_close_reply is None and turn.peer_close_keyed is None


@pytest.mark.parametrize('status', [0x20, 0x22])
@pytest.mark.parametrize('lost', [0, 2])
def test_close_status_packet_still_keys_x27_then_terminal_v27(status, lost):
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925)
    turn._opening = False
    turn.observe(body(FS, data=b'', status=status), now=FS+n(.84))
    first = turn.decide(FS+n(.925)-turn.lead)
    assert (first.word, first.state) == ('X27', State.IRS_CLOSE)
    turn.silence(first.stream_sample-turn.lead)
    assert turn._next == first and turn._next.state == State.IRS_CLOSE
    turn.keyed()
    for slot in range(1, lost + 1):
        at = first.stream_sample + slot*n(1.25) - turn.lead
        turn.silence(at)
        assert turn.state == State.IRS_CLOSE and turn.decide(at) is None
    onset = FS + (lost+1)*n(1.25)
    reg = short(onset, 37)
    turn.observe(replace(reg, observation=replace(reg.observation, placed=True, header='A')),
                 now=onset+n(.84))
    final = turn.decide(onset+n(.925)-turn.lead)
    assert (final.word, final.state) == ('V27', State.IRS_CLOSE)
    turn.keyed()
    assert_peer_close(turn, final.stream_sample+n(1.25)-turn.lead)
    assert turn.peer_close_keyed == onset+n(.925) and turn.reason == 'peer closed'


@pytest.mark.parametrize('app_done', [False, True])
@pytest.mark.parametrize('operator_request', [False, True])
def test_s2_stock_v29_x27_v37_v27_close(app_done, operator_request):
    # Row 50/51 stock PCM transcript: S2 120.230 -> X27 121.1619,
    # 121.480 -> V27 122.412. v29 begins a close, but cannot finish it.
    path = Path(__file__).with_name('fixtures')/'p4-reference-twins'/'s2-1128.json'
    rows = json.loads(require_input(path).read_text())
    sequence = [r for r in rows if 120.23 <= r['t'] <= 122.412]
    assert [(r['kind'], r.get('value', r.get('word'))) for r in sequence] == [
        ('short', 29), ('word', 'X27'), ('short', 37), ('word', 'V27')]
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925,
                      managed_application=True, app_done=app_done)
    turn._opening = False
    turn._next = Proposal(Kind.WORD, n(119.91), word='V27', state=State.IRS_ANSWER)
    turn.keyed()
    for row in (sequence[0], sequence[2]):
        at = n(row['t'])
        obs = Observation(Kind.SHORT, FS, 0, at, at, .758, 0., .99,
                          value=row['value'], header=row['header'], placed=True)
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=at+n(.84))
        if operator_request:
            turn.finish_application(at+n(.85), operator=True)
        answer = turn.decide(at+n(.925)-turn.lead)
        assert (answer.word, answer.state) == (
            'X27' if row['value'] == 29 else 'V27', State.IRS_CLOSE)
        turn.keyed()
        if row['value'] == 29:
            assert turn.peer_close_keyed is None
            turn.silence(at+n(1.1))
            assert turn.state != State.DOWN
    assert_peer_close(turn, answer.stream_sample+n(1.25)-turn.lead)
    assert turn.reason == 'peer closed' and turn.peer_close_keyed == at+n(.925)
    assert not any(p.kind == Kind.BODY for p in turn._emissions.values())


def test_new_local_close_discards_fifteen_old_silent_cycles_and_confirms():
    turn, queue = suffix()
    turn._peer_emission_at = 0
    tx = SimpleNamespace(live=SimpleNamespace(pos=n(334.8)), settle=.037)
    tx.live.sample_now = lambda: tx.live.pos
    qrt = OperatorQrt(tx, 'W9SSJ', clock=lambda: tx.live.pos/FS)
    qrt.request(watchdog=False)
    qrt.service(turn=turn)
    close = turn.decide(turn._next.stream_sample-turn.lead)
    assert (close.kind, close.status) == (Kind.BODY, 0x20)
    turn.keyed()
    rx = P4Receiver(FS, admitted=True)
    rx.restart_silence(16)
    assert not onair._p4_peer_silent(turn, rx, close.stream_sample-n(2.175))
    assert rx.silent_cycles == 0 and turn.state == State.ISS_CLOSE
    at = close.stream_sample+n(.925)
    turn.observe(word('X27', at, responds_to=close.stream_sample), now=at+n(.25))
    turn.silence(at+n(.25))
    final = turn.decide(close.stream_sample+n(1.25)-turn.lead)
    assert final.value == 37
    turn.keyed()
    at = final.stream_sample+n(.925)
    turn.observe(word('V27', at, responds_to=final.stream_sample), now=at+n(.25))
    assert turn.reason == 'close acknowledged' and at-qrt.sample < n(30.)


@pytest.mark.parametrize('old_cycle', [False, True])
def test_new_local_close_counts_its_own_first_through_sixteenth_miss(old_cycle):
    turn, _ = suffix()
    turn._peer_emission_at = 0
    turn.finish_application(n(334.8), operator=True)
    close = turn.keyed()
    rx = P4Receiver(FS, admitted=True)
    rx.restart_silence(16)
    if old_cycle:
        assert not onair._p4_peer_silent(turn, rx, close.stream_sample-n(.325))
        assert rx.silent_cycles == 0
    for count in range(1, 17):
        rx.restart_silence(rx.silent_cycles + 1)
        assert onair._p4_peer_silent(turn, rx,
            close.stream_sample+n(.925+1.25*(count-1))) == (count == 16)
        assert rx.silent_cycles == count


def test_operator_request_in_a_local_irs_close_is_still_a_new_local_close():
    # Row 47's operator-authorized 0x20 must not be suppressed by an
    # earlier local application's request-for-turn state, which is also
    # called IRS_CLOSE. It has no checked peer-close evidence.
    turn, _ = suffix()
    turn.state = State.IRS_CLOSE
    turn._closing_failure = True
    turn.finish_application(n(334.8), operator=True)
    answer = turn.decide(turn._next.stream_sample-turn.lead)
    assert (answer.kind, answer.status, answer.state) == (Kind.BODY, 0x20, State.ISS_CLOSE)


def refused_chirp(outcome=Registered.CONFIRMED):
    """The 02:55Z flight's last c2 chirp and its checked Z27, read only."""
    path = capture_dir(REFUSAL_RECORD)
    probe = json.loads(require_input(path/'p4-probe.json').read_text())
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 6239545)
    refused = next(h for h in probe['heard'] if h['onset_sample'] == 6403918
                   and not h['provisional'])
    close_reply = next(h for h in probe['heard'] if h['onset_sample'] == 6463918
                      and not h['provisional'])
    assert (entry['kind'], entry['status'], refused['word'], close_reply['word']) == (
        'chirp', 0x62, 'Z27', 'Z27')
    turn, queue = machine(data='chirp', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425)
    source = bytes.fromhex(entry['payload'])
    queue.on_host_data(compress.Supervisor().feed(source))
    turn._opening = False
    turn._next = Proposal(Kind.CHIRP, entry['audio_start'], payload=turn.outbox.transfer(22),
                          status=entry['status'], state=State.ISS_DATA)
    assert turn.outbox.inflight == source
    turn.keyed()
    reg = registration(refused)
    if outcome == Registered.CONTRADICTED:
        reg = replace(reg, outcome=outcome,
                      replaced=replace(reg.observation, word='X27', provisional=True))
    turn.observe(reg, now=refused['received_at_sample'])
    assert turn._refused_data_end == len(source) and queue.tx_acked_bytes == 0
    return turn, queue, source, refused['received_at_sample']+n(.01)


def test_checked_z27_correcting_a_provisional_take_still_defers_operator_close():
    turn, queue, source, requested = refused_chirp(Registered.CONTRADICTED)
    turn.finish_application(requested, operator=True)
    assert turn.close_held and turn.outbox.inflight == source
    assert queue.tx_acked_bytes == 0 and turn.close_context is None


def test_recorded_pcm_refuses_the_chirp_and_the_bypassing_close_body():
    path = capture_dir(REFUSAL_RECORD)
    probe = json.loads(require_input(path/'p4-probe.json').read_text())
    source = require_input(next(path.glob('stream-*.flac')))
    with source.open('rb') as stream, wav.decoded(stream) as decoded:
        rate, audio = wavfile.read(decoded)
    assert rate == FS and audio.dtype == np.int16
    audio = audio.astype(np.float32)/32768.
    for onset in (6403918, 6463918):
        row = next(h for h in probe['heard'] if h['onset_sample'] == onset
                   and not h['provisional'])
        assert read_word(audio, onset, row['cfo_hz']).word == 'Z27'


@pytest.mark.parametrize('accepted', [False, True])
@pytest.mark.parametrize('staged', [False, True])
def test_recorded_outstanding_refusal_is_resolved_before_operator_close(accepted, staged):
    # S1 93.350 / S2 82.470 resolve refused source in a lower form.
    # VE3KPG 12-18 134.664958 keeps Z27 over our bypassing 0x20.
    turn, queue, source, requested = refused_chirp()
    unsent = b'keep these queued after the refused packet'
    queue.on_host_data(unsent)
    tx = SimpleNamespace(live=SimpleNamespace(pos=requested), settle=.037)
    tx.live.sample_now = lambda: tx.live.pos
    qrt = OperatorQrt(tx, 'W9SSJ', clock=lambda: tx.live.pos/FS)
    if staged:
        assert turn.arm(turn._next.stream_sample) is not None
    qrt.request(watchdog=False)
    qrt.service(turn=turn)
    assert turn.close_held and turn.close_context is None
    retry = turn.decide(turn._next.stream_sample-turn.lead)
    assert (retry.kind, retry.status, retry.payload) == (Kind.CHIRP, 0x62, source)
    turn.keyed()
    if not accepted:
        tx.live.pos = qrt.sample+n(qrt.protocol_s)+1
        with pytest.raises(QrtStop):
            qrt.check()
        assert not qrt.confirmed and turn.operator_close_keyed is None
        assert queue.tx_acked_bytes == 0 and turn.outbox.inflight == source
        return
    at = retry.stream_sample+n(3.425)
    turn.observe(word('X27', at, responds_to=retry.stream_sample), now=at+n(.25))
    close = turn.decide(at+n(.25))
    assert queue.tx_acked_bytes == len(source)
    assert (close.kind, close.status, close.payload) == (Kind.BODY, 0x23, b'')
    assert close.stream_sample == retry.stream_sample+n(3.75)
    assert bytes(queue._outbuf) == unsent and not turn.outbox.inflight
    assert turn.operator_close_requested == requested
    turn.keyed()
    at = close.stream_sample+n(.925)
    turn.observe(word('X27', at, responds_to=close.stream_sample), now=at+n(.25))
    turn.silence(at+n(.25))
    final = turn.decide(close.stream_sample+n(1.25)-turn.lead)
    assert final.value == 37
    turn.keyed()
    at = final.stream_sample+n(.925)
    turn.observe(word('V27', at, responds_to=final.stream_sample), now=at+n(.25))
    assert turn.reason == 'close acknowledged' and at-qrt.sample < n(30.)


def test_new_local_close_replaces_a_pre_request_armed_word():
    turn, _ = suffix()
    assert turn.arm(DUE) is not None
    turn.finish_application(PUBLISHED, operator=True)
    close = turn.decide(PUBLISHED)
    assert (close.kind, close.status, close.state) == (Kind.BODY, 0x20, State.ISS_CLOSE)
    turn.keyed()
    assert turn.operator_close_requested == PUBLISHED
    assert turn.operator_close_keyed == close.stream_sample


def test_s2_refused_source_tail_still_defers_close_after_the_first_lower_cut_is_taken():
    rows = json.loads(require_input(Path(__file__).with_name('fixtures')/'p4-reference-twins'/
                                    's2-1128.json').read_text())
    packet = next(r for r in rows if r['t'] == 78.7118)
    lower = next(r for r in rows if r['t'] == 82.47)
    source = bytes.fromhex(packet['payload_hex'])
    assert bytes.fromhex(lower['payload_hex']) == source[:69]
    turn, queue = machine(data='long', long_level=4, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(compress.Supervisor().feed(source))
    turn._opening = False
    turn._next = Proposal(Kind.LONG, n(packet['t']), status=packet['status'],
        payload=turn.outbox.transfer(141), level=4, state=State.ISS_DATA)
    first = turn.keyed()
    # 78.712 is the second SF8 copy; 74.960 drew X27
    turn.data_repeats, turn._data_packet = 1, replace(
        turn._data_packet, stream_sample=turn._data_packet.stream_sample - n(3.75))
    at = n(82.1316)
    turn.observe(word('Z27', at, responds_to=first.stream_sample), now=at+n(.25))
    turn.finish_application(at+n(.26), operator=True)
    cut = turn.decide(at+n(.26))
    assert (cut.kind, cut.level, cut.payload) == (Kind.LONG, 3, source[:69])
    assert turn._refused_data_end == len(source) == 141
    turn.keyed()
    at = cut.stream_sample+n(3.425)
    turn.observe(word('X27', at, responds_to=cut.stream_sample), now=at+n(.25))
    following = turn.decide(at+n(.25))
    assert queue.tx_acked_bytes == 69 and turn.close_held
    assert following.kind == Kind.LONG and following.payload == source[69:138]
    assert turn.close_context is None and turn.operator_close_keyed is None


@pytest.mark.parametrize('operator_request', [False, True])
def test_driver_recorded_peer_close_keys_v27_stops_and_identifies(operator_request, tmp_path, capsys):
    probe, audio = recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 15054467)
    run, initialize = onair._run_p4_link, P4Turn.__init__
    result = {}
    plan = TxTimingPlan('fixture', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
        False, 30., n(.030), 'replay lead', '', '', 7.)

    def replay_suffix(tx, stream, raster):
        stream.audio = audio.copy()
        for e in probe['emissions']:
            stream.audio[max(0,e['audio_start']-2532):e['audio_end']] = 0
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.live = stream
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = -.9196699223170852
        qrt = tx._operator_qrt = OperatorQrt(tx, 'W9SSJ', clock=lambda: stream.sample_now()/FS)
        result.update(qrt=qrt, stream=stream)
        seeded, _ = suffix()

        def init(turn, *args, **kwargs):
            initialize(turn, *args, **{**kwargs, 'prekey_lead': .079})
            # Retain the real suffix's receive/control history with the driver's host.
            for name, value in vars(seeded).items():
                if name not in ('adapter', 'outbox', 'session_end', 'session_wall_end'):
                    setattr(turn, name, value)
            rx.note_emission(Emission(Kind.WORD, Role.IRS, entry['audio_start'], .244, word='X27'))
            rx.clock = Clock(Expect.PACKET, ONSET, .33, 1.25, rx.cfo_hz)
            result['turn'] = turn

        key = P4Turn.keyed
        def keyed(turn, *args, **kwargs):
            if operator_request and turn.decision_view._next.purpose == 'peer-close':
                qrt.request(watchdog=False)
                qrt.service(turn=turn)
            return key(turn, *args, **kwargs)
        with patch.object(P4Turn, '__init__', init), patch.object(P4Turn, 'keyed', keyed):
            return run(tx, stream, raster)

    with patch.dict(flights.CAPTURES, {'qrtfix': str(capture_dir())}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args: []), \
            patch.object(onair, '_run_p4_link', replay_suffix):
        replay = flights.replay('qrtfix', queue=(), p4_breakin='stock', p4_answer_offset=.925,
            p4_long_answer_offset=3.425, tx_timing_plan=plan)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed' and e['at'] >= ONSET]
    assert [(e['kind'], e['word']) for e in keys] == [(Kind.WORD, 'V27')]
    assert abs(keys[0]['at']-DUE) <= 3
    assert replay.reason == 'peer closed' and replay.peer_close_keyed == keys[0]['at']
    assert result['qrt'].confirmed
    from hfmodem.tests.shrike.test_identify import transmitter
    from hfmodem.tests.kestrel.test_station_id import _decode
    real, _, _ = transmitter(tmp_path)
    real.live.audio = np.zeros(n(400.), np.float32)
    real.live.limit = len(real.live.audio)
    real.live.pos = real.live.now = real.live.floor = result['stream'].pos
    real.aim(onair._MasterGrid(real.live.pos+n(.25), n(1.25), 0,
        packet_n=n(.758), cs_n=n(.244), d_max_n=n(.1)), 0)
    real.identify('W9SSJ')
    assert _decode(real.live.sent[-1], onair.cwid.WPM) == 'W9SSJ'
    if operator_request:
        result['qrt'].report()
    assert capsys.readouterr().out.count('closed cleanly') == 1
