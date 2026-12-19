# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import compress, onair, p4waveforms
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Emission, Expect, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, PeerPhase, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_k4msu_0528_1216 import COPIED
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, pending_tape, read_word
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORD = 'onair-20261216T052459037329Z-04ab58a9-f352-4c85-8878-62d0e23884f4'


@cache
def recording():
    capture = OPERATOR_DATA / 'captures' / RECORD
    if not capture.exists():
        capture = COPIED / RECORD
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        return probe, arms.tape(capture), arms.tape(capture, 'submitted-tx.json')


def emission(at):
    row = min(recording()[0]['emissions'], key=lambda e: abs(e['audio_start'] - n(at)))
    assert abs(row['audio_start'] - n(at)) < n(.003)
    return row


@cache
def sent(at):
    row = emission(at)
    packet = decode(recording()[2], row['output_enqueue_sample'], Kind.LONG,
                    previous=(row['status'] - 1) % 4)
    assert (packet.frame.status.byte, source_payload(packet.frame.status, packet.frame.data),
            int(packet.speedlevel)) == (row['status'], bytes.fromhex(row['payload']), row['level'])
    return row, packet


@cache
def long_at(at):
    audio = recording()[1]
    onset, origin = n(at), n(at) - n(.1)
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.enable_hold()
    rx._had_irs_emission = True
    rx.clock = Clock(Expect.PACKET, onset, .330, 3.75, -2.42)
    packet, _ = rx._long(audio[origin:onset + n(3.4)], origin, fallback=True)
    assert packet is not None and packet.kind == Kind.LONG
    assert abs(packet.stream_sample - onset) < n(.003)
    return packet


def sending(at):
    row, packet = sent(at)
    payload = source_payload(packet.frame.status, packet.frame.data)
    # Rule 3: these are the submitted outstanding bytes, with no acceptance
    # inferred from the gateway's later Z27 refusals (WS8EOC 05:24Z).
    raw = compress.Supervisor().feed(payload)
    assert compress.transparent(raw) == payload
    turn, queue = machine(data='long', long_level=row['level'], breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    queue.on_host_data(raw)
    assert turn.outbox.transfer(len(payload)) == payload
    turn.counter, turn._first_data, turn._heard = row['status'] & 3, False, 'W27'
    turn._next = Proposal(Kind.LONG, row['audio_start'], payload=payload, status=row['status'],
                          state=State.ISS_DATA, level=row['level'])
    return turn, queue, turn.keyed()


def answer(at, provisional=False):
    row = next(h for h in recording()[0]['heard'] if h['kind'] == Kind.WORD
               and h['provisional'] == provisional and abs(h['onset_sample'] - n(at)) < n(.003))
    obs = read_word(recording()[1], row['onset_sample'], row['cfo_hz'])
    assert obs.word == row['word']
    return row, replace(obs, stream_sample=row['onset_sample'], provisional=provisional)


@pytest.mark.parametrize('at,word_at,kind,level,size', [
    (109.390354, 112.815, Kind.LONG, 2, 40),
    (116.890354, 120.315, Kind.CHIRP, None, 22),
])
@pytest.mark.parametrize('confirmation', ['before', 'after', 'contradicted', 'expired'])
def test_row11_provisional_z27_selects_the_next_lower_form_without_taking_bytes(
        at, word_at, kind, level, size, confirmation):
    # Row 11 / rule 3, WS8EOC-80 112.815/120.315; S2 78.712->82.470.
    # Provisional withdrawal is local policy without stock disagreement tape;
    # the adjacent SL3/SL2/chirp forms follow N9VC seg-0029 921.869-944.400.
    turn, queue, first = sending(at)
    # the Z27 a form gives way to answers its second copy (S2 78.712)
    turn.data_repeats, turn._data_packet = 1, replace(
        turn._data_packet, stream_sample=turn._data_packet.stream_sample - n(3.75))
    head_row, head = answer(word_at, True)
    whole_row, whole = answer(word_at)
    turn._repeat()
    reachable = p4waveforms.reachable_keys(turn)
    turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=first.stream_sample),
                 now=head_row['received_at_sample'])
    proposal = turn.decide(first.stream_sample + n(3.75) - turn.lead)
    assert (proposal.stream_sample, proposal.kind, proposal.level, proposal.status,
            proposal.payload, proposal.repeat) == (
        first.stream_sample + n(3.75), kind, level, first.status, first.payload[:size], False)
    assert p4waveforms.cache_key(proposal.kind, payload=proposal.payload, status=proposal.status,
                                level=proposal.level, repeat=proposal.repeat,
                                chirp_slot=proposal.chirp_slot) in reachable
    assert queue.tx_acked_bytes == 0 and turn.outbox.inflight == first.payload
    keyed = turn.keyed() if confirmation == 'after' else None
    outcome = Registered.CONFIRMED
    if confirmation == 'contradicted':
        # Row 7's unchanged W27 is the non-taking neighbour of Z27.
        whole = replace(whole, word='W27')
        outcome = Registered.CONTRADICTED
    elif confirmation == 'expired':
        outcome = Registered.EXPIRED
    turn.observe(RegisteredObservation(whole, outcome, replaced=head,
                 answered=keyed.stream_sample if keyed else None, responds_to=first.stream_sample),
                 now=whole_row['received_at_sample'] if keyed else first.stream_sample+n(3.67))
    if keyed is None:
        if turn._next is None:
            turn.silence(first.stream_sample+n(3.75)-turn.lead)
        keyed = turn.keyed()
    if confirmation in ('contradicted', 'expired'):
        assert (keyed.kind, keyed.level, keyed.status, keyed.payload, keyed.repeat) == (
            first.kind, first.level, first.status, first.payload, True)
    else:
        assert (keyed.kind, keyed.level, keyed.status, keyed.payload) == (
            kind, level, first.status, first.payload[:size])
        assert turn.outbox.inflight == keyed.payload
    assert queue.tx_acked_bytes == 0 and turn.counter == first.status & 3
    assert turn.outbox.inflight + bytes(queue._outbuf) == first.payload
    assert turn.close_context is None
    if confirmation == 'after' and kind == Kind.CHIRP:
        # Row 7: the first retry keeps marker 9 and the long raster;
        # N9VC seg-0029 supplies the long-to-chirp cadence extension.
        turn.silence(keyed.stream_sample+n(3.75)-turn.lead)
        retry = turn.keyed()
        assert (retry.kind, retry.status, retry.payload, retry.repeat, retry.chirp_slot) == (
            Kind.CHIRP, keyed.status, keyed.payload, True, 1)
        assert retry.stream_sample == keyed.stream_sample+n(3.75)
        assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('unread', [15, 16])
def test_rows7_11_refused_chirp_keeps_its_bytes_and_counter(unread):
    # Rows 7/11/22/34/46, WS8EOC-80 05:24Z: 127.814 and 135.314
    # refuse chirps; 141.564 is an empty Y27 request. The September close
    # after two Z27s has no stock tape; twelve-copy exhaustion is local policy.
    turn, queue, _ = sending(116.890354)
    # the Z27 a form gives way to answers its second copy (S2 78.712)
    turn.data_repeats, turn._data_packet = 1, replace(
        turn._data_packet, stream_sample=turn._data_packet.stream_sample - n(3.75))
    _, refused = answer(120.315)
    turn.observe(RegisteredObservation(refused, Registered.NEW, responds_to=turn.last.stream_sample),
                 now=refused.stream_sample+n(.245))
    chirp = turn.keyed()
    assert (chirp.kind, chirp.status, chirp.payload) == (
        Kind.CHIRP, 0x62, bytes.fromhex(emission(124.390354)['payload']))
    turn.unread = unread
    for at in (124.064, 127.814, 135.314):
        _, word = answer(at)
        while turn.last.stream_sample+n(3.75) < word.stream_sample:
            turn.silence(turn._own_slot()-turn.lead)
            turn.keyed()
        target = turn.last.stream_sample
        turn.observe(RegisteredObservation(word, Registered.NEW, responds_to=target),
                     now=word.stream_sample+n(.245))
        retry = turn.keyed()
        assert (retry.kind, retry.status, retry.payload, retry.repeat) == (
            Kind.CHIRP, chirp.status, chirp.payload, True)
        assert retry.stream_sample == target+n(3.75)
        assert turn.close_context is None and queue.tx_acked_bytes == 0
    assert turn.outbox.inflight == chirp.payload
    assert turn.outbox.inflight + bytes(queue._outbuf) == bytes.fromhex(emission(116.890354)['payload'])
    assert turn.unread == unread and turn.close_context is None


@pytest.mark.parametrize('queued', [False, True])
def test_row22_empty_request_still_grants_or_counters(queued):
    # Row 22, WS8EOC-80 141.564: the request decision is isolated here;
    # its taped onset follows our flown close, not a counterfactual chirp.
    # K4MSU-80 05:28Z 100.356 supplies the neighbouring offered-data control.
    request = decode(recording()[1], n(141.564), Kind.BODY, -2.02564)
    assert request.frame.status.byte == 0 and request.frame.data == b'\x1e'*31
    turn, queue = machine(data='long', breakin='stock', answer_offset=.925)
    # Class B / row 22: the isolated helper call formerly invented an
    # offered turn with no preceding key. Supply that synthetic offered
    # LONG explicitly; rows 25/44's renewed-request helper always grants.
    turn._next = Proposal(Kind.LONG, request.stream_sample-n(3.425),
        status=0x40, state=State.ISS_DATA, level=3, final=True)
    offered = turn.keyed()
    if queued:
        queue.on_host_data(b'FS Y\r')
    due = request.stream_sample+n(.925)
    turn.observe(RegisteredObservation(request, Registered.NEW,
        responds_to=offered.stream_sample), now=request.stream_sample+n(.81))
    proposal = turn.decide(due-turn.lead)
    if queued:
        assert (proposal.kind, proposal.status, proposal.payload, proposal.state) == (
            Kind.BODY, 0x40, b'', State.ISS_GRANT)
        assert bytes(queue._outbuf) == b'FS Y\r' and not turn.outbox.inflight
    else:
        assert (proposal.kind, proposal.word, proposal.purpose) == (Kind.WORD, 'V27', 'peer-grant')
    assert proposal.stream_sample == due and turn.close_context is None
    assert queue.tx_acked_bytes == 0



@pytest.mark.parametrize('skipped', [False, True])
@pytest.mark.parametrize('queued', [False, True])
@pytest.mark.parametrize('path', ['decision', 'held', 'slot'])
def test_row43_late_offer_keeps_its_request_through_a_missed_deferred_slot(skipped, queued, path):
    # Row 43, k0003 1468.437->1471.861 / data 1488.986;
    # WS8EOC-80 77.865's checked 0x43 arrived after the 85.040 key.
    # Its fill commits no source and cannot turn into V27 or bare Y27.
    obs = replace(long_at(77.865354), late_decode=True)
    assert obs.frame.status.byte == 0x43 and obs.frame.data == b'\x1e'*69
    turn, queue = machine(role='irs', data='long', managed_application=True,
        breakin='stock', answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    turn._register = 'X27'
    turn._next = Proposal(Kind.WORD, emission(85.040354)['audio_start'], word='X27',
                          state=State.IRS_ANSWER)
    turn.keyed()
    if queued:
        queue.on_host_data(b'queued message')
    turn.observe(RegisteredObservation(obs, Registered.NEW), now=n(85.1))
    deferred = turn._deferred[1]['due']
    assert deferred/FS == pytest.approx(88.789792, abs=.002)
    due = deferred + (n(3.75) if skipped else 0)
    proposal = (turn.decide(due-turn.lead) if path == 'decision' else
                turn.held_answer(due) if path == 'held' else turn.hold_slot(due))
    assert proposal.kind == Kind.BODY and proposal.stream_sample == due
    assert (proposal.status, proposal.payload) == ((0, b'queued message') if queued else (0x40, b''))
    turn._next = proposal
    turn.keyed()
    assert queue.tx_acked_bytes == 0 and turn.close_context is None
    assert not [e for e in turn.link_events if e['event'] == 'source-accept'
                and e.get('new_source_bytes')]


@pytest.mark.parametrize('at', [66.615354, 85.365354])
def test_rule1_long_answer_due_does_not_roll_when_read_crosses_the_planning_instant(at):
    # Rule 1 / rows 34/43: the skipped 70.040/88.790 answers caused
    # the following 70.365 offer to go unvisited in WS8EOC-80 05:24Z.
    turn, queue = machine(role='irs', data='long', breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079)
    queue.on_host_data(b'queued message')
    onset = n(at)
    turn.peer_phase = PeerPhase(onset, Kind.LONG, n(3.75), turn._peer_generation, ('captured long',))
    due = onset+n(3.425)
    for charge in (-.001, .001, .020):
        assert onair._p4_link_due(turn, {}, onset, 3.425, due-turn.lead+n(charge),
                                  turn.lead, False) == due
    # Rows 33/45: the preceding FS Y is non-offering, and may draw X27.
    fsy = long_at(62.865979)
    assert (fsy.frame.status.byte, source_payload(fsy.frame.status, fsy.frame.data)) == (2, b'FS Y\r')
    offer = long_at(70.365354)
    assert offer.frame.status.byte == 0x43 and offer.frame.data == b'\x1e'*69


def test_rule1_driver_services_the_70365_offer_after_a_read_crosses_planning():
    # Rule 1 / rows 34/43, WS8EOC-80 66.615->70.040,70.365->73.790.
    # The 48.955 ms work charge crosses planning while the held X27 can
    # still key. Later tape is not a reply to the counterfactual request.
    probe, audio, _ = recording()
    entry = emission(66.290354)
    onset, due, end = n(66.615354), n(70.040354), n(74.1)
    run, init = onair._run_p4_link, P4Turn.__init__
    charged = []
    leads = []
    visited = []
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
                        False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:end]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = -2.42

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **kwargs)
            leads.append(turn.lead)
            turn.outbox.arq.on_host_data(b'queued message')
            turn._register = 'X27'
            turn._next = Proposal(Kind.WORD, entry['audio_start'], word='X27',
                                  state=State.IRS_ANSWER)
            turn.keyed()
            turn.peer_phase = PeerPhase(onset, Kind.LONG, n(3.75), turn._peer_generation,
                                       ('captured long',))
            turn._peer_cycle = 3.75
            rx.note_emission(Emission(Kind.WORD, Role.IRS, entry['audio_start'], .244, word='X27'))
            rx.clock = Clock(Expect.PACKET, onset, .330, 3.75, -2.42)

        for name in ('read_partial', 'read_window'):
            original = getattr(rx, name)

            def completed(*args, _read=original, **kwargs):
                at = rx.clock.next_due if rx.clock else None
                visited.append(at)
                result = _read(*args, **kwargs)
                if (at is not None and abs(at-onset) < n(.003) and not charged
                        and stream.sample_now() >= due-n(.200)):
                    stream.wall = stream.sample_now()+n(.048955)
                    charged.append(stream.wall)
                return result

            setattr(rx, name, completed)
        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    with patch.dict(flights.CAPTURES, {'ws0524': str(COPIED / RECORD)}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args: [
                (e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]), \
            patch.object(onair, '_run_p4_link', suffix):
        replayed = flights.replay('ws0524', queue=(), p4_data='long', p4_breakin='stock',
            p4_long_level=3, p4_answer_offset=.925, p4_long_answer_offset=3.425,
            tx_timing_plan=plan)
    assert len(charged) == 1 and due-leads[0] < charged[0] < due-1476
    assert any(at is not None and abs(at-n(70.365354)) < n(.003) for at in visited)
    keys = [e for e in replayed.link_events if e['event'] == 'Keyed']
    held = next(e for e in keys if abs(e['at']-due) < n(.003))
    assert (held['kind'], held['word']) == (Kind.WORD, 'X27')
    request = next(e for e in keys if abs(e['at']-n(73.790354)) < n(.003))
    assert request['kind'] == Kind.BODY and request['status'] == 0x40
    assert not [e for e in replayed.link_events if e['event'] == 'slot-fault']


@pytest.mark.parametrize('at,kind,level,size', [
    (109.390354, Kind.LONG, 2, 40), (116.890354, Kind.CHIRP, None, 22),
])
def test_row11_driver_keys_the_lower_form_on_the_provisional_refusal(at, kind, level, size):
    # Row 11 / rule 3, WS8EOC-80 112.815/120.315: the full word
    # followed the key in flight; its provisional Z27 must select that slot.
    # Subsequent captured replies answer the flown form, not this lower copy.
    probe, audio, _ = recording()
    entry, packet = sent(at)
    payload = source_payload(packet.frame.status, packet.frame.data)
    run, init = onair._run_p4_link, P4Turn.__init__
    due, end = entry['audio_start']+n(3.75), entry['audio_start']+n(4.1)
    turns = []
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
                        False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:end]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = -2.42

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **kwargs)
            turns.append(turn)
            turn.outbox.arq.on_host_data(compress.Supervisor().feed(payload))
            assert turn.outbox.transfer(len(payload)) == payload
            turn.counter, turn._first_data, turn._heard = 2, False, 'W27'
            turn._next = Proposal(Kind.LONG, entry['audio_start'], payload=payload,
                                  status=entry['status'], state=State.ISS_DATA, level=entry['level'])
            turn.keyed()
            rx.note_emission(Emission(Kind.LONG, Role.ISS, entry['audio_start'], 3.282))
            rx.clock = Clock(Expect.WORD, entry['audio_start']+n(3.425), 3.425, 3.75, -2.42)

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    with patch.dict(flights.CAPTURES, {'ws0524z': str(COPIED / RECORD)}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args: [
                (e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]), \
            patch.object(onair, '_run_p4_link', suffix):
        replayed = flights.replay('ws0524z', queue=(), p4_data='long', p4_breakin='stock',
            p4_long_level=entry['level'], p4_answer_offset=.925, p4_long_answer_offset=3.425,
            tx_timing_plan=plan)
    keys = [e for e in replayed.link_events if e['event'] == 'Keyed']
    assert len(keys) == 1
    assert (keys[0]['at'], keys[0]['kind'], keys[0]['level'], keys[0]['status'],
            keys[0]['payload']) == (due, kind, level, 0x62, payload[:size].hex())
    assert any(h['word'] == 'Z27' and h['provisional'] for h in replayed.heard)
    assert turns[0].outbox.arq.tx_acked_bytes == 0 and turns[0].close_context is None
