# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Opt-in robust LONG ACK selection on accepted, keyed source packets."""

from dataclasses import replace

import pytest

import numpy as np

from hfmodem.shrike import onair, p4breakintx, p4chirp, p4oracle, p4robustrx, p4turn, session
from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.shrike.p4receiver import Kind, Registered, RegisteredObservation
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack
from hfmodem.tests.evidence import CAPTURES


def opening(turn):
    reply = propose_ack(turn, ack_frame(FS, b'opening', 0, Kind.BODY))
    assert reply.word == 'X27'
    turn.keyed()


def test_k4msu_c1_then_33_c2_copies():
    # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: every decoded
    # copy still needs the word that took its first copy.
    turn, _ = machine(role='irs')
    opening(turn)
    c1 = ack_frame(300000, b'first packet', 0x61, Kind.LONG)
    first = propose_ack(turn, c1)
    assert first.word == 'V27'
    turn.keyed()
    words = []
    for i in range(33):
        c2 = ack_frame(480000 + i * 180000, b'second packet', 0x62, Kind.LONG,
                       header='A' if i % 2 == 0 else 'B')
        reply = propose_ack(turn, c2)
        assert reply.stream_sample == c2.observation.stream_sample + round(3.4 * FS)
        words.append(reply.word)
        turn.keyed()
    assert words == ['X27'] * 33
    assert turn.acked_counter == 2
    assert turn.adapter.result.duplicate


def test_long_refusal_unread_and_status_do_not_advance_history():
    turn, _ = machine(role='irs')
    opening(turn)
    propose_ack(turn, ack_frame(300000, b'first packet', 0x61, Kind.LONG))
    turn.keyed()
    c2 = ack_frame(480000, b'second packet', 0x62, Kind.LONG)
    assert propose_ack(turn, c2).word == 'X27'
    turn.refused('deadline')
    assert turn._register == 'V27' and turn.acked_counter == 1
    unread = replace(c2.observation, stream_sample=660000, frame=None)
    turn.observe(RegisteredObservation(unread, Registered.NEW), now=660000)
    assert turn._register == 'V27' and turn.acked_counter == 1
    turn.adapter.terminal = False
    turn.observe(ack_frame(840000, b'wrong status', 0x82, Kind.LONG), now=840000)
    assert turn._register == 'V27' and turn.acked_counter == 1
    assert propose_ack(turn, ack_frame(1020000, b'second packet', 0x62, Kind.LONG,
                                       header='B')).word == 'X27'
    turn.keyed()
    assert turn._register == 'X27' and turn.acked_counter == 2


def test_late_long_keeps_history_until_deferred_answer_is_keyed():
    turn, _ = machine(role='irs', prekey_lead=.049)
    opening(turn)
    propose_ack(turn, ack_frame(300000, b'first packet', 0x61, Kind.LONG))
    turn.keyed()
    c2 = ack_frame(3528420, b'second packet', 0x62, Kind.LONG)
    due = c2.observation.stream_sample + round(3.4 * FS)
    cutoff = due - turn.lead
    assert due == 3691620 and cutoff == 3689268
    turn.observe(c2, now=cutoff + 146)
    current = turn.decide(cutoff + 146)
    assert current.word == 'X27' and current.stream_sample == due
    turn.refused('deadline')
    assert turn._deferred is not None
    assert turn._register == 'V27' and turn.acked_counter == 1
    later = due + round(3.75 * FS)
    # WHY row 34, WS8EOC-80 12-17 14:14:47Z
    # 472.155 -> 479.330: this generated history control needs a checked
    # same c2 in the later slot before its retained X27 may advance history.
    turn.observe(ack_frame(c2.observation.stream_sample + round(3.75 * FS),
        b'second packet', 0x62, Kind.LONG, header='B'), now=later - turn.lead)
    reply = turn.decide(later - turn.lead)
    assert reply.word == 'X27' and reply.stream_sample == later
    assert reply.current_slot_accepted
    assert turn._register == 'V27' and turn.acked_counter == 1
    turn.keyed()
    assert turn._register == 'X27' and turn.acked_counter == 2


@pytest.mark.parametrize('replay_counter', [1, 2])
def test_distinct_long_identity_does_not_advance_without_key(replay_counter):
    turn, _ = machine(role='irs')
    opening(turn)
    c1 = ack_frame(300000, b'first packet', 0x61, Kind.LONG)
    assert propose_ack(turn, c1).word == 'V27'
    turn.keyed()
    c2 = ack_frame(480000, b'second packet', 0x62, Kind.LONG)
    assert propose_ack(turn, c2).word == 'X27'
    turn.refused('deadline')
    assert turn._register == 'V27' and turn.acked_counter == 1
    # Class B / rows 1/6, rule 4, N5TRS 12-16 22:00Z: refusing our
    # answer does not undo source already read. The old c2 -> c1 fixture
    # invented a gap; only the actual c2 repeat can take the next answer.
    repeat = propose_ack(turn, ack_frame(660000,
                                         b'first packet' if replay_counter == 1 else b'second packet',
                                         0x60 | replay_counter, Kind.LONG, header='B'))
    if replay_counter == 1:
        # Row 34: the gapped c1 still draws an answer, the held V27,
        # taking nothing.
        assert (repeat.kind, repeat.word, repeat.state, repeat.stream_sample,
                repeat.current_slot_accepted) == (
            Kind.WORD, 'V27', State.IRS_ANSWER, 660000 + round(3.4 * FS), False)
        assert turn.adapter.failure == ('P4 receive gap: c3, c0 missing between '
                                        'c2 and c1; message incomplete')
        turn.keyed()
        assert turn._register == 'V27' and turn.acked_counter == 1
        assert turn.close_context is None
        return
    assert turn.adapter.failure is None
    assert repeat.word == 'X27'
    turn.keyed()
    assert turn._register == 'X27' and turn.acked_counter == 2


def test_ve3kpg_normal_c1_copies_alternate_words():
    # Class B / rule 3, rows 1-2, KB5LZK 05:33Z: identical short-class
    # copies keep V27, as do the long copies at WS8EOC 12-17 14:14:47Z.
    turn, _ = machine(role='irs')
    opening(turn)
    words = []
    for i in range(6):
        reply = propose_ack(turn, ack_frame(300000 + i * 60000, b'normal c1', 0x01,
                                            header='A' if i % 2 == 0 else 'B'))
        words.append(reply.word)
        turn.keyed()
    assert words == ['V27'] * 6


def test_k4msu_recorded_long_crc_and_identity():
    path = CAPTURES / 'onair-1002-2150/stream.flac'
    if not path.exists():
        pytest.skip('K4MSU recording absent')
    audio = session.load_wav(str(path), FS)
    frames = []
    for at in (1008369, 1188446, 1368444, 1548442):
        crop = audio[at-4800:at+round(3.4*FS)]
        coherence, symbols, _ = p4oracle.placed_despread(crop, FS, .1, 2.434, count=373)
        decoded = p4robustrx.decode_symbols(symbols)
        assert coherence > .5 and decoded is not None and decoded.speedlevel == 3
        frames.append(decoded.frame)
    assert [frame.status.byte for frame in frames] == [0x61, 0x61, 0x62, 0x62]
    assert frames[0].data == frames[1].data
    assert frames[2].data == frames[3].data
    assert frames[0].data != frames[2].data


def test_refused_chirp_does_not_advance_either_selection_history():
    turn, _ = machine(role='irs')
    first = propose_ack(turn, ack_frame(FS, b'first chirp', 0x61, Kind.CHIRP))
    assert first.word == 'X27'
    assert turn._last_ack is None and turn._register == 'V27'
    turn.refused('deadline')
    assert turn._last_ack is None and turn._register == 'V27'
    second = propose_ack(turn, ack_frame(300000, b'different chirp', 0x62, Kind.CHIRP))
    assert second.word == 'X27'
    turn.keyed()
    assert turn._last_ack[0] == second.ack_identity
    assert turn._register == 'X27'
    # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: retain the take.
    repeat = propose_ack(turn, ack_frame(480000, b'different chirp', 0x62, Kind.CHIRP,
                                        header='B'))
    assert repeat.word == 'X27'
    turn.keyed()
    third = propose_ack(turn, ack_frame(660000, b'third chirp', 0x63, Kind.CHIRP))
    assert third.word == 'T27'


def test_keyed_shared_packet_history_across_body_chirp_long_and_normal():
    turn, _ = machine(role='irs')
    opening(turn)
    for i, (kind, status, expected) in enumerate([
        (Kind.CHIRP, 0x61, 'V27'), (Kind.LONG, 0x62, 'X27'),
        (Kind.NORMAL, 0x03, 'V27'), (Kind.CHIRP, 0x60, 'X27')]):
        reg = ack_frame(300000+i*180000, f'packet {i}'.encode(), status, kind)
        before = turn._register
        reply = propose_ack(turn, reg)
        assert reply.word == expected and turn._register == before
        turn.keyed()
        assert turn._register == expected


def test_long_form_change_from_opening_is_v27_x27_x27():
    # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: new c2 changes
    # the taking word; its repeat keeps it.
    turn, _ = machine(role='irs')
    opening(turn)
    words = []
    for i, status in enumerate((0x61, 0x62, 0x62)):
        reply = propose_ack(turn, ack_frame(300000+i*180000,
                                            b'c1' if i == 0 else b'c2', status, Kind.LONG))
        words.append(reply.word)
        turn.keyed()
    assert words == ['V27', 'X27', 'X27']


def test_history_neutral_repeat_request_preserves_late_long_deferred_answer():
    turn, _ = machine(role='irs', prekey_lead=.049)
    opening(turn)
    propose_ack(turn, ack_frame(300000, b'first packet', 0x61, Kind.LONG))
    turn.keyed()
    c2 = ack_frame(3528420, b'second packet', 0x62, Kind.LONG)
    due = 3691620
    turn.observe(c2, now=3689414)
    assert turn.decide(3689414).stream_sample == due
    turn.refused('deadline')
    deferred = turn._deferred
    assert deferred[1]['due'] == due+round(3.75*FS)
    before = (turn._register, turn.acked_counter, turn._last_ack, turn.first_body)
    turn._next = Proposal(Kind.WORD, due, word='V27', state=State.IRS_ANSWER,
                          current_slot_accepted=False)
    request = turn.keyed()
    assert request.ack_identity is None and request.ack_reason is None
    assert turn._deferred == deferred
    assert (turn._register, turn.acked_counter, turn._last_ack, turn.first_body) == before
    # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
    # this synthetic history control must verify the answering slot's c2
    # before the retained X27 can advance its ACK history.
    cycle = round(3.75*FS)
    turn.observe(replace(c2, observation=replace(c2.observation,
        stream_sample=c2.observation.stream_sample+cycle)), now=due+cycle-turn.lead)
    reply = turn.decide(due+cycle-turn.lead)
    assert reply.current_slot_accepted
    assert reply.word == 'X27' and reply.ack_identity == (0x62, c2.observation.frame.data)
    turn.keyed()
    assert turn.acked_counter == 2 and turn._register == 'X27'


@pytest.mark.parametrize('delta', [0, 1, 100])
@pytest.mark.parametrize('kind,status,first_word', [
    (Kind.BODY, 0, 'X27'), (Kind.NORMAL, 0x61, 'X27'),
    (Kind.LONG, 0x61, 'X27'), (Kind.CHIRP, 0x61, 'X27'),
])
def test_physical_key_shift_keeps_admitted_family_history_and_repeats(
        delta, kind, status, first_word):
    turn, _ = machine(role='irs')
    first = propose_ack(turn, ack_frame(FS, b'first packet', status, kind))
    assert first.word == first_word
    assert turn._register == 'V27' and turn._last_ack is None
    keyed = turn.keyed(first.stream_sample+delta)
    assert keyed.stream_sample == first.stream_sample+delta
    assert turn._register == first_word
    assert turn._last_ack[0] == first.ack_identity
    # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z and KB5LZK
    # 05:33Z: physical key shifts do not change the taking word.
    repeat = propose_ack(turn, ack_frame(300000, b'first packet', status, kind, header='B'))
    repeated_word = 'X27'
    assert repeat.word == repeated_word
    turn.keyed(repeat.stream_sample+delta)
    assert turn._register == repeated_word and turn._last_ack[0] == first.ack_identity
    next_packet = propose_ack(turn, ack_frame(480000, b'different packet', 0x62, Kind.CHIRP))
    # The second distinct chirp in a row asks up (WS8EOC 12-17 05:26Z 121.612).
    assert next_packet.word == ('T27' if kind == Kind.CHIRP else 'V27')
    assert turn._register == repeated_word
    turn.keyed(next_packet.stream_sample+delta)
    assert turn._last_ack[0] == next_packet.ack_identity
    assert turn._register == next_packet.word


@pytest.mark.parametrize('delta', [0, 1, 100])
@pytest.mark.parametrize('case', ['refused', 'identity', 'generation', 'epoch', 'control'])
def test_physical_key_shift_does_not_credit_unrelated_admission_metadata(delta, case):
    turn, _ = machine(role='irs')
    reply = propose_ack(turn, ack_frame(FS, b'admitted packet', 0x61, Kind.CHIRP))
    if case == 'refused':
        turn.refused('deadline')
        with pytest.raises(RuntimeError, match='no proposal'):
            turn.keyed(reply.stream_sample+delta)
    elif case == 'epoch':
        turn._receive_epoch += 1
        with pytest.raises(RuntimeError, match='stale receive answer'):
            turn.keyed(reply.stream_sample+delta)
    else:
        if case == 'identity':
            turn._next = replace(reply, ack_identity=(0x62, b'unrelated source'))
        elif case == 'generation':
            turn._peer_generation += 1
        else:
            turn._next = Proposal(Kind.WORD, reply.stream_sample, word='X27',
                                  state=State.IRS_ANSWER, current_slot_accepted=False)
        turn.keyed(reply.stream_sample+delta)
    # The register is the word last keyed, whatever that key acknowledged.
    assert turn._register == ('V27' if case in ('refused', 'epoch') else 'X27')


@pytest.mark.parametrize('delta', [0, 1, 100])
def test_driver_records_shifted_body_and_chirp_keys_using_actual_writer_sample(monkeypatch, delta):
    audio = np.zeros(15*FS, np.float32)
    body_at = round(.923*FS)
    body = p4breakintx.changeover_packet(b'opening', 0)
    audio[body_at:body_at+len(body)] = body
    for i, (payload, status) in enumerate([(b'first chirp', 0x61),
                                          (b'first chirp', 0x61),
                                          (b'next chirp', 0x62)]):
        wave = p4chirp.entry_packet(payload, status)
        at = round((2.173+3.75*i)*FS)+delta
        audio[at:at+len(wave)] = wave
    stream = Stream(audio)
    tx = Tx(stream)
    tx.p4_link_options.p4_data = 'chirp'
    tx.p4_link_options.p4_link_timeout = 14.5
    machines = []
    keyed_history = []
    constructor = p4turn.P4Turn

    def tracked(*args, **kwargs):
        result = constructor(*args, **kwargs)
        machines.append(result)
        key = result.keyed

        def observed(at=None):
            sent = key(at)
            keyed_history.append((sent, result._register, result._last_ack))
            return sent

        result.keyed = observed
        return result

    key = tx._tx

    def shifted(audio, what):
        key(audio, what)
        tx.tx_audio_start += delta
        tx.tx_end += delta
        stream.pos = tx.tx_end

    monkeypatch.setattr(p4turn, 'P4Turn', tracked)
    monkeypatch.setattr(tx, '_tx', shifted)
    onair._run_p4_link(tx, stream, onair._MasterGrid(
        0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    emitted = tx.p4_probe.emissions[1:]
    # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: the c1 copy
    # retains V27; the new c2, a second clean chirp, takes T27 (WS8EOC
    # 12-17 05:26Z 121.612).
    assert [e['word'] for e in emitted] == ['X27', 'V27', 'V27', 'T27']
    assert all(e['keyed_at'] == e['audio_start'] == e['proposed_at']+delta for e in emitted)
    assert not [e for e in tx.p4_probe.link_events if e['event'] == 'Refused']
    turn, = machines
    assert turn._register == 'T27'
    assert keyed_history[-1][1] == keyed_history[-1][2][1].word == 'T27'
    assert [sent.stream_sample for sent, _, _ in keyed_history] == [
        e['audio_start'] for e in emitted]


def test_ws8eoc_1108_c1_c2_c2_answers_v27_x27_x27():
    # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: the 11-08
    # 23:33Z c2 copy retains X27; a repeat does not establish receipt.
    turn, _ = machine(role='irs')
    opening(turn)
    words = []
    for at, status, data in [
        (70.996, 0x61, b'RMS Trimode 1.4.4.0\r\nW9SSJ has 108 daily'),
        (74.746, 0x62, b' minutes remaining with WS8EOC (EN72QQ)\r'),
        (78.496, 0x62, b' minutes remaining with WS8EOC (EN72QQ)\r'),
    ]:
        words.append(propose_ack(turn, ack_frame(round(at*FS), data, status, Kind.LONG)).word)
        turn.keyed()
    assert words == ['V27', 'X27', 'X27']
    assert turn.acked_counter == 2
    assert [(e['word'], e['counter']) for e in turn.link_events
            if e['event'] == 'acked-repeat'] == [('X27', 2)]
