# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
import json
from functools import cache
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hfmodem.shrike import onair
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import Kind, P4Turn, Proposal, State
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import preset
from hfmodem.tests.shrike.test_p4_ws8eoc_1209 import keyed_spans
from hfmodem.tests.shrike.test_p4_client_turn_1125 import (
    GREETING, answer, client, hear_body, request_after_normal,
)
from hfmodem.tests.shrike.test_p4turn import (
    FS, Registered, ack_frame, body, machine, propose_ack, short, word,
)


def n(seconds):
    return round(seconds * FS)


@pytest.mark.parametrize('status', [0x00, 0x01, 0x02, 0x03, 0x40, 0x41, 0x42, 0x43])
@pytest.mark.parametrize('read_at', ['before_decision', 'after_decision', 'after_retry'])
def test_row28_a_checked_counter_delivers_its_data_once_even_after_our_decision(status, read_at):
    # Rows 22/28: VE3KPG-40 18:15Z, 46.564 FS Y was checked only
    # after our 47.489 request retry; k0003 1460.011 -> 1460.937.
    turn, _, receiver = client()
    hear_body(turn, receiver, n(10), GREETING, 0)
    answer(turn, receiver, n(10))
    request = request_after_normal(turn, receiver)
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    onset = request.stream_sample + n(.924)
    due = onset + n(turn.t[Kind.BODY])
    head = receiver.register(word('Y27', onset, partial=True, responds_to=None).observation)
    turn.observe(head, now=onset + n(.25))
    if read_at != 'before_decision':
        turn.decide(due - turn.lead)
    if read_at == 'after_retry':
        turn._body(due, 0x40, State.IRS_BREAKIN)
        retry = turn.keyed()
        receiver.note_emission(Emission(Kind.BODY, Role.ISS, retry.stream_sample, .796,
                                        packet_reply=True))
        assert turn._receive_boundary > onset
    # The CRC-valid 46.564 body includes a whole Y27 head; a partial
    # head alone must never admit source (rows 22/28).
    assert delivered == []
    receiver.register(replace(head.observation, provisional=False))
    checked = receiver.register(body(onset, b'FS Y\r', status).observation)
    assert checked.outcome == Registered.ENRICHED
    assert checked.responds_to == request.stream_sample
    now = due + n(.8) if read_at == 'after_retry' else (
        due + 1 if read_at == 'after_decision' else due - turn.lead - 1)
    turn.observe(checked, now=now)
    assert delivered == [b'FS Y\r']
    turn.observe(checked, now=now + 1)
    turn.observe(replace(checked, outcome=Registered.DUPLICATE), now=now + 2)
    assert delivered == [b'FS Y\r']
    if read_at == 'before_decision':
        following = turn.decide(due - turn.lead)
        assert (following.kind, following.status, following.payload, following.stream_sample) == (
            Kind.BODY, 0, turn.outbox.inflight, due)
        assert following.payload


def test_row28_counter_retries_do_not_redeliver_across_fill_or_offer_bit_changes():
    turn, _, receiver = client()
    hear_body(turn, receiver, n(10), GREETING, 0)
    answer(turn, receiver, n(10))
    request = request_after_normal(turn, receiver)
    onset = request.stream_sample + n(.924)
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    for i, (payload, status) in enumerate(((b'FS Y\r', 0), (b'', 0), (b'FS Y\r', 0x40))):
        if i:
            turn._body(onset + n(turn.t[Kind.BODY]), 0x40, State.IRS_BREAKIN)
            request = turn.keyed()
            receiver.note_emission(Emission(Kind.BODY, Role.ISS, request.stream_sample, .796,
                                            packet_reply=True))
            onset = request.stream_sample + n(.924)
        receiver.register(word('Y27', onset, extent=.8, responds_to=None).observation)
        checked = receiver.register(body(onset, payload, status).observation)
        assert checked.outcome == Registered.ENRICHED
        turn.observe(checked, now=onset + n(.81))
        assert delivered == [b'FS Y\r']


def test_row28_a_second_counter_retries_the_ungranted_data_without_credit():
    # k0003 1534.261 -> 1535.188 draws another counter; VE3KPG's
    # 48.414 fill counter precedes its V27 grant at 50.265.
    turn, queue, receiver = client()
    request_after_normal(turn, receiver)
    source = bytes(queue._outbuf)
    for payload in (b'FS Y\r', b''):
        onset = turn.last.stream_sample + n(.925)
        hear_body(turn, receiver, onset, payload, 0)
        proposal = answer(turn, receiver, onset)
        assert (proposal.kind, proposal.status, proposal.payload, proposal.stream_sample) == (
            Kind.BODY, 0, source[:31], onset + n(turn.t[Kind.BODY]))
        assert queue.tx_acked_bytes == 0
        assert queue._buffer_raw == len(source)



@pytest.mark.parametrize('group', range(12))
@pytest.mark.parametrize('first', range(4))
def test_row38_t27_follows_position_in_every_idle_group(group, first):
    # Row 38, k0003 1483.060-1487.737; S2 4.360 (third),
    # S5a 18.538 (fourth). Third's tie and untaped groups are inferred.
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925)
    words = []
    for position in range(4):
        value = group * 4 + (first - position) % 4
        proposal = propose_ack(turn, short(n(10 + position * 1.25), value))
        assert proposal.stream_sample == n(10 + position * 1.25 + .925)
        words.append(proposal.word)
        turn.keyed()
    assert words == ['X27', 'T27', 'X27', 'T27']


def test_row38_repeated_rungs_do_not_advance_position_and_a_new_group_resets_it():
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925)
    values = (14, 14, 13, 13, 12, 15, 5, 7, 33, 32)
    words = []
    for i, value in enumerate(values):
        registered = short(n(10 + i * 1.25), value)
        turn.observe(replace(registered, observation=replace(
            registered.observation, provisional=True)), now=registered.observation.stream_sample)
        proposal = propose_ack(turn, replace(registered, outcome=Registered.CONFIRMED))
        words.append(proposal.word)
        turn.keyed()
    # Class B, row 35b / W05 v45/B and KB5LZK 05:33Z: an unchanged
    # rung retains its taking word; per-copy alternation had no authority.
    assert words == ['X27', 'X27', 'T27', 'T27', 'X27', 'T27', 'X27', 'T27', 'X27', 'T27']


def test_row38_interleaved_idle_groups_keep_their_own_positions():
    # VE3KPG alternates groups on both the 19:56Z and 18:15Z flights.
    # Extending row 38 to these groups is inferred; resetting on every
    # switch would leave the receiver keying only X27/V27 indefinitely.
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925)
    words = []
    for i, value in enumerate((1, 33, 0, 32, 3, 35, 2, 34)):
        proposal = propose_ack(turn, short(n(10 + i * 1.25), value))
        words.append(proposal.word)
        turn.keyed()
    assert words == ['X27', 'V27', 'T27', 'X27', 'T27', 'X27', 'T27', 'X27']


NAME = 've3kpg-40-1213-1815'
CAPTURE = 'onair-20261213T181527629305Z-84d1d93f-9be3-4e4c-8ed5-c0474eb924eb-recovered'
PROPOSAL = (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;'
            b'PR: 67962370\r; VE3KPG DE W9SSJ (EN63BC)\r'
            b'FC EM 0QXMNVO9GU9T 575 430 0\rF> 55\r')


@cache
def flown(segment):
    recorded = json.loads(require_input(OPERATOR_DATA / 'captures' / CAPTURE / 'p4-probe.json').read_text())
    fields = [bytes.fromhex(e['payload']) for e in recorded['emissions'] if e.get('payload')]
    assert b''.join(field for i, field in enumerate(fields) if not i or field != fields[i-1]) == PROPOSAL
    at = 45.640 if segment == 'counter' else 54.940
    entry = next(e for e in recorded['emissions'] if abs(e['audio_start'] / FS - at) < .003)
    delivered = []
    tx_type, run = flights.Tx, onair._run_p4_link

    def transmitter(stream):
        tx = tx_type(stream)
        tx.p4_link_host.deliver = delivered.append
        return tx

    def suffix(tx, stream, raster):
        # The proposal ended at 41.290. Seed the flown request for row 28,
        # and the flown 54.940 grant for row 38: corrected earlier keys
        # cannot establish the fixed tape's counterfactual response.
        receiver = tx.sessrx.p4
        stream.pos = stream.wall = entry['audio_end']
        if segment == 'counter':
            stream.audio = stream.audio[:n(47.8)]
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        receiver.new_call()
        receiver.cfo_hz = next(h['cfo_hz'] for h in recorded['heard']
                              if h['kind'] == Kind.BODY and abs(h['onset_sample'] - n(46.564)) < n(.003))
        init = P4Turn.__init__

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **kwargs)
            turn._open_receive_epoch(n(44.715 if segment == 'counter' else 54.015))
            if segment == 'counter':
                turn._body(entry['audio_start'], 0x40, State.IRS_BREAKIN)
            else:
                turn._next = Proposal(Kind.WORD, entry['audio_start'], word='V27', state=State.IRS_ANSWER)
            packet = turn.keyed()
            receiver.note_emission(Emission(packet.kind,
                Role.ISS if packet.kind == Kind.BODY else Role.IRS,
                packet.stream_sample, .796 if packet.kind == Kind.BODY else .244,
                packet_reply=packet.kind == Kind.BODY, word=packet.word))

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    options = {k: v for k, v in preset().items()
               if k in ('p4_breakin', 'p4_answer_offset', 'p4_long_answer_offset')}
    with patch.dict(flights.CAPTURES, {NAME: CAPTURE}), patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'own_transmissions', keyed_spans), \
            patch.object(flights, 'Tx', transmitter), patch.object(onair, '_run_p4_link', suffix):
        probe = flights.replay(NAME, read_partial=.003, read_window=.003, queue=(), **options)
    probe.host_delivery = delivered
    return probe


@pytest.mark.slow
def test_row28_ve3kpg_1815_fs_y_reaches_the_host_exactly_once():
    # Flight log 1216-1244: Y27 46.564, head-only decision 46.575,
    # request retry 47.489, checked 0x00 FS Y held without delivery.
    probe = flown('counter')
    assert any(h['kind'] == Kind.BODY and h.get('crc_ok')
               and bytes.fromhex(h.get('data', '')).startswith(b'FS Y\r')
               and abs(h['onset_sample'] - n(46.564)) < n(.003) for h in probe.heard)
    assert b''.join(probe.host_delivery).count(b'FS Y\r') == 1
    assert not [e for e in probe.link_events if e['event'] == 'KeyGuarantee'
                and abs(e['at'] - n(46.564)) < n(.035)]


@pytest.mark.slow
def test_row38_ve3kpg_1815_never_answers_only_plain_words_for_more_than_one_group_cycle():
    # Rows 19/38: X27/V27 kept the taped peer in its idle groups from
    # 55.265 through 141 s. After our first T27 this open-loop tape
    # establishes our answers, not how the gateway would have moved.
    probe = flown('idle')
    rungs = sorted({(h['onset_sample'], h['value']) for h in probe.heard
                    if h['kind'] == Kind.SHORT and not h['provisional']
                    and not h['weak'] and not h['unexpected']
                    and h['outcome'] in ('new', 'confirmed', 'enriched')
                    and h['value'] is not None and h['value'] < 48
                    and h['onset_sample'] >= n(55)})
    keys = [e for e in probe.link_events if e['event'] == 'Keyed']
    terminal = next(onset for onset, value in rungs if value == 37)
    assert terminal == pytest.approx(n(92.762917), abs=2)
    assert any(e['kind'] == Kind.WORD and e['word'] == 'V27'
               and e['state'] == State.IRS_CLOSE
               and abs(e['at'] - terminal - n(.925)) < n(.035) for e in keys)
    assert probe.reason == 'peer closed'
    # QRTFIX / row 51: the checked v37 at 92.763 closes this replay.
    # Later rungs on the fixed tape cannot reopen the completed link.
    assert not any(e['at'] > terminal + n(1.25) for e in keys)
    rungs = [(onset, value) for onset, value in rungs if onset < terminal]
    plain_run, longest, answered, steps, previous = 0, 0, 0, 0, None
    for onset, value in rungs:
        if previous is not None and (value == previous[1] or onset - previous[0] < n(.1)):
            continue
        reply = next((e for e in keys if abs(e['at'] - onset - n(.925)) < n(.035)), None)
        assert reply is not None, (onset / FS, value, probe.reason)
        previous = onset, value
        answered += 1
        if reply['kind'] == Kind.WORD and reply['word'] in ('X27', 'V27'):
            plain_run += 1
            longest = max(longest, plain_run)
        else:
            plain_run = 0
            steps += reply['kind'] == Kind.WORD and reply['word'] == 'T27'
    assert answered == 6  # Six distinct idle steps precede the taped v37.
    assert steps > 0
    assert longest <= 4


def test_ws8eoc_v13_copies_keep_x27_across_missed_answers():
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925)
    for i in range(10):
        at = n(102.826 + 1.25*i)
        reg = short(at, 13)
        p = propose_ack(turn, replace(reg, observation=replace(
            reg.observation, header='B' if i else 'A', placed=True)))
        assert (p.stream_sample, p.word, p.current_slot) == (at+n(.925), 'X27', at)
        if i in (3, 8, 9):
            turn.keyed()
        else:
            turn.refused('deadline')
    assert propose_ack(turn, short(n(115.326), 49)).word == 'U27'
    assert queue.tx_acked_bytes == 0


def test_k4msu_idle_shorts_lead_to_a_normal_offer():
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925)
    for at, value, copies, expected in (
            (152.172, 45, 2, 'X27'), (154.672, 44, 4, 'T27'),
            (159.672, 11, 3, 'X27'), (163.422, 42, 2, 'V27'),
            (165.922, 9, 5, 'T27')):
        for i in range(copies):
            if value == 9 and i == 3:
                continue
            onset = n(at+1.25*i)
            p = propose_ack(turn, short(onset, value))
            assert (p.stream_sample, p.word) == (onset+n(.925), expected)
            turn.keyed()
    p = propose_ack(turn, ack_frame(n(173.422), b'', 0x41, header='B'))
    assert (p.kind, p.status, p.payload) == (Kind.BODY, 0x40, b'')
