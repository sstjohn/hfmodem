# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

import pytest

from hfmodem.shrike import p4waveforms
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import KeyedAhead, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_oneside_1217 as oneside
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_bare_y27_0929 import k0003
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4_longgrid2_1215 import lane
from hfmodem.tests.shrike.test_p4turn import FS, body, machine, word

RECORDS = {
    'kb33': 'onair-20261217T143336929794Z-7682a338-417c-4b1e-863e-1fd446c1bbc9',
    'kb36': 'onair-20261217T143627664189Z-79341087-ff81-417b-a6ce-2a5b10bd3042',
    'k429': 'onair-20261217T142956874885Z-87f9b9e5-fddb-41a3-8cbe-0fcb0dc9dcb9',
    'ws09': 'onair-20261217T150923959370Z-46642946-6f22-4fc3-ab77-28b693fa1ffa',
}


@cache
def recording(name):
    path = OPERATOR_DATA / 'captures' / RECORDS[name]
    probe = json.loads(require_input(path / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', lane):
        return probe, arms.tape(path), arms.tape(path, 'submitted-tx.json')


def sender(**kwargs):
    return machine(data='long', long_level=3, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.079,
        managed_application=True, **kwargs)


def answer(turn, obs, *, delay=.245):
    turn.observe(RegisteredObservation(obs, Registered.NEW,
        responds_to=turn.last.stream_sample), now=obs.stream_sample+n(delay))
    due = turn._own_slot()
    if turn._next is None:
        turn.silence(due-turn.lead, answer_due=due)
    return turn.keyed()


@pytest.mark.parametrize('name,at,read', [('kb33', 38.491979, True), ('kb36', 20.99125, False)])
def test_opening_y27_owns_irs_before_body_decode_and_keeps_its_raster(name, at, read):
    # Rules 3/4, k0003 1456.911 and w0913 493.456; KB5LZK's
    # read 14:33Z c0 takes X27; unread 14:36Z c0 repeats V27 as IRS.
    probe, audio, _ = recording(name)
    row = next(h for h in probe['heard'] if h.get('word') == 'Y27'
        and not h['provisional'] and abs(h['onset_sample']/FS-at) < .01)
    head = replace(read_word(audio, row['onset_sample'], row['cfo_hz']), extent_s=.80)
    turn, queue = sender()
    turn._opening = True
    turn._next = Proposal(Kind.SHORT, head.stream_sample-n(.925), value=38,
                          state=State.ISS_LADDER)
    turn.keyed()
    turn.observe(RegisteredObservation(head, Registered.NEW,
        responds_to=turn.last.stream_sample), now=head.stream_sample+n(.26))
    assert turn.state == State.IRS_ANSWER
    assert turn.ladder == turn._payload_ladder
    assert turn.peer_phase.onset == head.stream_sample and turn.peer_phase.cycle == n(1.25)
    if read:
        body = decode(audio, head.stream_sample, Kind.BODY, row['cfo_hz'])
        assert source_payload(body.frame.status, body.frame.data) == b'RMS Trimode 1.4.4.0 KB5LZK at t'
        turn.observe(RegisteredObservation(body, Registered.ENRICHED, replaced=head), now=head.stream_sample+n(.81))
        head = body
    due = head.stream_sample+n(.925)
    proposal = turn.decide(due-turn.lead)
    assert (proposal.kind, proposal.word, proposal.state, proposal.stream_sample) == (
        Kind.WORD, 'X27' if read else 'V27', State.IRS_ANSWER, due), (turn.pending, turn._deferred, proposal)
    turn.keyed()
    if not read:
        turn.silence(due+n(1.25)-turn.lead, answer_due=due+n(1.25))
        assert (turn._next.kind, turn._next.word, turn._next.state) == (Kind.WORD, 'V27', State.IRS_ANSWER)
    assert queue.tx_acked_bytes == 0


def test_k4msu_renewed_request_behind_v49_grants_even_with_fs_waiting():
    # Rows 25/44, w0913 521.836/k0006 1622.386; K4MSU 97.808.
    probe, audio, _ = recording('k429')
    row = next(h for h in probe['heard'] if h['kind'] == Kind.BODY
        and h.get('crc_ok') and abs(h['onset_sample']/FS-97.80754) < .01)
    obs = decode(audio, row['onset_sample'], Kind.BODY, row['cfo_hz'])
    assert obs.frame.status.byte == 0x40
    turn, queue = sender()
    queue.on_host_data(b'FS +\r')
    turn._next = Proposal(Kind.SHORT, obs.stream_sample-n(.925), value=49, state=State.ISS_LADDER)
    turn.keyed()
    turn.observe(RegisteredObservation(obs, Registered.ENRICHED,
        responds_to=turn.last.stream_sample), now=obs.stream_sample+n(.81))
    assert turn.state == State.IRS_ANSWER
    due = obs.stream_sample+n(.925)
    proposal = turn.decide(due-turn.lead)
    assert (proposal.kind, proposal.word, proposal.stream_sample) == (Kind.WORD, 'V27', due)
    assert queue.tx_acked_bytes == 0 and turn.outbox.inflight == b''
    assert bytes(queue._outbuf) == b'FS +\r'


@pytest.mark.parametrize('name', ['k4msu', 'ws8eoc'])
def test_recorded_counter_remains_irs_until_a_word_grants(name):
    # Rows 22/28: K4MSU 14:27Z and WS8EOC 12-15 23:19Z controls.
    oneside.test_recorded_counter_body_never_grants_a_sending_turn(name)


@pytest.mark.parametrize('refused', [False, True])
@pytest.mark.parametrize('reply', [None, 'Z27'])
def test_refused_fs_body_retains_prefix_behind_v53(refused, reply):
    # Row 16 B1 22:35.217/Z27/v53/chirp; K4MSU's 54 c0 FS bodies.
    probe, audio, tx = recording('k429')
    rows = [e for e in probe['emissions'] if e.get('kind') == Kind.BODY and e.get('payload', '').startswith('4653202b0d')]
    assert len(rows) == 54 and {e['status'] for e in rows} == {0}
    first = rows[0]
    body = decode(tx, first['output_enqueue_sample'], Kind.BODY)
    source = source_payload(body.frame.status, body.frame.data)
    assert source == b'FS +\r'
    turn, queue = machine(data='body', breakin='stock', answer_offset=.925,
        long_answer_offset=3.425, managed_application=True)
    queue.on_host_data(source)
    turn._begin_data_turn(first['audio_start'])
    turn.keyed()
    turn._heard = 'V27'
    if refused:
        row = next(h for h in probe['heard'] if h.get('word') == 'Z27' and not h['provisional'])
        obs = replace(read_word(audio, row['onset_sample'], row['cfo_hz']),
                      stream_sample=turn.last.stream_sample+n(.925))
        packet = answer(turn, obs)
    else:
        for _ in range(3):
            turn._repeat()
            packet = turn.keyed()
    assert (packet.kind, packet.value) == (Kind.SHORT, 53)
    turn._repeat()
    assert turn.keyed().header == 'B'
    # K4MSU-80 12-19 22:43Z: silence keeps v53 on B.
    due = turn._own_slot()
    turn._repeat(heard=reply)
    chirp = turn.keyed()
    assert chirp.stream_sample == due
    if reply is None:
        assert (chirp.kind, chirp.value, chirp.header) == (Kind.SHORT, 53, 'B')
        assert not turn.outbox.inflight and bytes(queue._outbuf) == source
        assert queue.tx_acked_bytes == 0
        return
    assert (chirp.kind, chirp.status & 3, chirp.payload) == (Kind.CHIRP, 1, source)
    assert queue.tx_acked_bytes == 0 and turn.outbox.inflight == source


@pytest.mark.parametrize('form', ['body', 'long', 'chirp'])
def test_ws8eoc_unchanged_v27_holds_thirty_idle_shorts_before_the_normal_offer(form):
    # WS8EOC 15:09Z supplies the held V27 for all three configured forms.
    probe, audio, _ = recording('ws09')
    row = next(h for h in probe['heard'] if h.get('word') == 'V27'
        and not h['provisional'] and h['onset_sample']/FS > 135)
    obs = read_word(audio, row['onset_sample'], row['cfo_hz'])
    turn, queue = machine(data=form, breakin='stock', answer_offset=.925,
        long_answer_offset=3.425, managed_application=True)
    turn._heard = 'V27'
    turn._idle_turn(0, Proposal(Kind.BODY, -60000, status=0x40))
    check_idle_offer(turn, queue, turn.keyed(), obs)


def check_idle_offer(turn, queue, first, obs):
    # VE3KPG-80 12-24 06:18Z refused 33 premature normals. K4MSU-80
    # 12-11 05:57Z v60 keeps B on every copy after the first.
    assert obs.word == 'V27'
    packet = first
    for i in range(30):
        assert (packet.kind, packet.value, packet.header, turn.repeats) == (
            Kind.SHORT, 13, 'B' if i else 'A', i)
        assert packet.stream_sample == first.stream_sample+i*n(1.25)
        assert queue.tx_acked_bytes == 0
        packet = answer(turn, replace(obs, stream_sample=packet.stream_sample+n(.925)))
    assert (packet.kind, packet.status, packet.payload, packet.purpose, turn.repeats) == (
        Kind.NORMAL, 0x41, b'', 'fill', 0)
    assert packet.stream_sample == first.stream_sample+30*n(1.25)
    assert packet.header == 'A' and queue.tx_acked_bytes == 0
    return packet


def test_stock_loaded_chirp_walks_a_b_through_v53_to_its_retained_source():
    # Rows 3/46, o0802 1716.160–1723.666: the stock loaded
    # sender reaches chirp after v53/B, unlike the legacy 1001 entry.
    turn, queue = machine(data='chirp', breakin='stock', answer_offset=.925,
        long_answer_offset=3.425, managed_application=True)
    source = b'loaded chirp source'
    queue.on_host_data(source)
    turn._heard = 'V27'
    turn._next = Proposal(Kind.SHORT, 0, value=13, state=State.ISS_LADDER)
    keys = [turn.keyed()]
    for _ in range(6):
        turn._repeat(heard='V27')
        keys.append(turn.keyed())
    assert [(p.value, p.header) for p in keys[:6]] == [
        (13, 'A'), (13, 'B'), (49, 'A'), (49, 'B'), (53, 'A'), (53, 'B')]
    assert (keys[-1].kind, keys[-1].status, keys[-1].payload) == (Kind.CHIRP, 0x41, source)
    assert queue.tx_acked_bytes == 0 and turn.outbox.inflight == source


@pytest.mark.parametrize('held', ['X27', 'V27', None])
@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.LONG])
def test_unchanged_data_words_and_silence_take_nothing(held, kind):
    turn, queue = sender()
    source = b'unchanged source prefix'
    queue.on_host_data(source)
    turn.outbox.transfer(len(source))
    turn._first_data = False
    turn._heard = held
    turn._next = Proposal(kind, 0, status=2, payload=source,
        level=3 if kind == Kind.LONG else None, state=State.ISS_DATA)
    turn.keyed()
    for _ in range(3):
        turn._repeat(heard=held)
        packet = turn.keyed()
    if kind == Kind.LONG:
        assert (packet.kind, packet.level, packet.status & 3, packet.payload) == (
            Kind.LONG, 3, 2, source)
        assert turn.counter == 0
    else:
        if held is None:
            assert (packet.kind, packet.status, packet.header, packet.payload) == (
                Kind.NORMAL, 2, 'B', source)
            assert turn.outbox.inflight == source and not queue._outbuf
            packet = answer(turn, word('Z27', packet.stream_sample+n(.925)).observation)
        # Row 12: a normal short goes down behind v11 (c3) and v58.
        assert (packet.kind, packet.value, packet.header) == (Kind.SHORT, 11, 'A')
        assert turn.outbox.inflight+bytes(queue._outbuf) == source
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('offer', [False, True])
def test_empty_normals_are_counted_and_descend_without_borrowing_new_source(offer):
    # FAILDOWN / audit 4; rows 18/22, k0003 1488.061 empty normal.
    turn, queue = sender()
    turn._idle(0, offer=offer)
    turn.keyed()
    queue.on_host_data(b'new bytes wait')
    assert turn._data_packet is not None
    for _ in range(3):
        turn._repeat()
        packet = turn.keyed()
    # Row 12: the empty normal goes down behind its first short, as data does.
    assert packet.kind == Kind.SHORT and 8 <= packet.value <= 11 and packet.header == 'A'
    assert bytes(queue._outbuf) == b'new bytes wait' and queue.tx_acked_bytes == 0


@pytest.mark.parametrize('kind,level', [(Kind.NORMAL,None), (Kind.LONG,3), (Kind.LONG,2)])
@pytest.mark.parametrize('held', [None, 'T27'])
def test_expired_successor_repeats_in_its_form_and_preserves_both_loans(kind, level, held):
    # FAILDOWN / audit 5, rows 7/11; no tape gives speculative-loan timing.
    turn, queue = sender()
    predecessor, successor = b'predecessor', b'successor bytes kept'
    queue.on_host_data(predecessor+successor)
    turn.outbox.transfer(len(predecessor))
    old = Proposal(Kind.BODY, 0, status=0, payload=predecessor, state=State.ISS_DATA)
    turn._next = old
    turn.keyed()
    packet = Proposal(kind, 60000, status=1, payload=successor, state=State.ISS_DATA, level=level)
    turn._next = packet
    turn._data_ahead = KeyedAhead(44400, 'X27', packet, old, 0)
    turn.keyed()
    turn._data_ahead = replace(turn._data_ahead, expired=True)
    turn._heard = held
    for _ in range(3):
        reachable = p4waveforms.reachable_keys(turn)
        turn._repeat(heard=held)
        packet = turn.keyed()
        assert p4waveforms.cache_key(packet.kind, payload=packet.payload, status=packet.status,
            level=packet.level, repeat=packet.repeat, chirp_slot=packet.chirp_slot, header=packet.header) in reachable
    # Rows 2/7: neither a held word nor silence lowers the keyed successor.
    assert (packet.kind, packet.level, packet.status & 3) == (kind, level, 1)
    assert packet.payload == successor
    assert turn._data_packet is old and turn._data_ahead.expired
    assert turn.outbox.inflight == predecessor and bytes(queue._outbuf) == successor
    assert queue.tx_acked_bytes == 0


def test_stock_k0003_idle_turn_and_negotiating_counter_controls():
    # Rows 18–22/26/28/29: both k0003 counter exchanges remain word-granted.
    oneside.test_row29_v27_from_the_requester_grants_the_countering_station()
    start = 1482.
    audio = k0003(start, 1489.)
    turn, queue = sender()
    turn._idle_turn(n(1483.060-start), Proposal(Kind.BODY, 0, status=0x40))
    keys = [turn.keyed()]
    for at in (1483.986, 1485.237, 1486.486, 1487.737):
        obs = read_word(audio, n(at-start), 3.)
        keys.append(answer(turn, obs, delay=.240))
    assert [p.stream_sample for p in keys] == [n(1483.060-start)+i*n(1.25) for i in range(5)]
    assert [(p.kind,p.value) for p in keys] == [(Kind.SHORT,v) for v in (13,12,11,10)]+[(Kind.NORMAL,None)]
    assert (keys[-1].status, keys[-1].payload) == (0x40,b'')
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('read', [False, True])
def test_request_to_the_empty_turns_normal_offer_draws_v27(read):
    # Rows 18–22/26, k0003 1488.061 -> 1488.986 -> 1489.910: the confirmed
    # Y27 makes us IRS, and its empty 0x40 request, read or not, takes the
    # offered turn with V27; a counter body would leave both stations ISS.
    turn, queue = sender()
    turn._idle_turn(0, Proposal(Kind.BODY, -n(1.25), status=0x40))
    keys = [turn.keyed()]
    for taking in ('X27', 'T27', 'X27', 'T27'):
        keys.append(answer(turn, word(taking, turn.last.stream_sample+n(.925)).observation))
    offer = keys[-1]
    assert (offer.kind, offer.status, offer.payload) == (Kind.NORMAL, 0x40, b'')
    at = offer.stream_sample+n(.925)
    head = word('Y27', at, extent=.8, responds_to=offer.stream_sample)
    turn.observe(head, now=at+n(.26))
    assert turn.state == State.IRS_ANSWER
    if read:
        request = replace(body(at, b'', 0x40), replaced=head.observation,
                          responds_to=offer.stream_sample)
        turn.observe(request, now=at+n(.81))
    proposal = turn.decide(at+n(.925)-turn.lead)
    assert (proposal.kind, proposal.word, proposal.purpose, proposal.stream_sample) == (
        Kind.WORD, 'V27', 'peer-grant', at+n(.925))
    assert queue.tx_acked_bytes == 0


@pytest.mark.parametrize('name,at', [('kb33',45.341938), ('ws09',135.)])
def test_recorded_receiver_run_recovery_offers_an_empty_normal(name, at):
    # Rows 18/26/46: KB5LZK 14:33Z's incomplete greeting and
    # WS8EOC 15:09Z must return an empty turn through a normal offer.
    probe, audio, _ = recording(name)
    rows = [h for h in probe['heard'] if h.get('word') == 'V27'
        and not h['provisional'] and h['onset_sample']/FS >= at-.005]
    first = rows[0]
    obs = read_word(audio, first['onset_sample'], first['cfo_hz'])
    turn, queue = sender(role='irs')
    turn.allow_breakin = False
    turn._open_receive_epoch(obs.stream_sample-n(1.25))
    turn._next = Proposal(Kind.WORD, obs.stream_sample-n(.925), word='V27',
        state=State.IRS_ANSWER, purpose='repeat-request', current_slot_accepted=False)
    held = turn.keyed()
    turn.observe(RegisteredObservation(obs, Registered.NEW,
        responds_to=held.stream_sample), now=obs.stream_sample+n(.245))
    turn._next = Proposal(Kind.WORD, held.stream_sample+n(1.25), word='V27',
        state=State.IRS_ANSWER, purpose='repeat-request', current_slot_accepted=False)
    held = turn.keyed()
    # Keep the taped word identity and the established short answer raster.
    following = next(h for h in rows if h['onset_sample'] > first['onset_sample']+n(1.2))
    obs = replace(read_word(audio, following['onset_sample'], following['cfo_hz']),
        stream_sample=held.stream_sample+n(.925))
    turn.observe(RegisteredObservation(obs, Registered.NEW,
        responds_to=held.stream_sample), now=obs.stream_sample+n(.245))
    packet = turn.decide(held.stream_sample+n(1.25)-turn.lead)
    assert (packet.kind,packet.value) == (Kind.SHORT,13)
    check_idle_offer(turn, queue, turn.keyed(), obs)


def test_stock_k0003_1459_counter_request_control():
    # Rows 22/26/28: the read-only tape includes the granting V27.
    oneside.test_row28_counter_body_waits_for_its_v27_take_before_v13(False, 'none')




@pytest.mark.parametrize('partial_cost', [.003,.240])
def test_kb5lzk_unread_opening_driver_keeps_the_packet_clock(partial_cost):
    # Rules 3/4, KB5LZK 14:36Z 20.991: V27 must not restore
    # the ISS word clock after the confirmed Y27 has made us IRS.
    from hfmodem.core.rigs import TxTimingPlan
    from hfmodem.shrike import onair
    from hfmodem.shrike.p4receiver import Emission, Expect, Role
    from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights

    probe, audio, _ = recording('kb36')
    path = OPERATOR_DATA / 'captures' / RECORDS['kb36']
    entry = next(e for e in probe['emissions'] if e.get('kind') == Kind.SHORT and e.get('value') == 38)
    run, init = onair._run_p4_link, type(sender()[0]).__init__
    receivers = []
    plan = TxTimingPlan('ftdx10', 'replay', 7., 'rig-profile', 'replay', 'generic',
        336, 0, False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:n(22.7)]
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        receivers.append(rx)

        def seeded(turn, *args, **kwargs):
            init(turn, *args, **{**kwargs, 'prekey_lead': .079})
            turn.seed_opening([entry], [], values=(7,38))
            rx.note_emission(Emission(Kind.SHORT, Role.ISS, entry['audio_start'], .758))
        from hfmodem.shrike.p4turn import P4Turn
        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    with patch.dict(flights.CAPTURES, {'rolerule': str(path)}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args:
                [(entry['audio_start']-2532, entry['audio_end'])]), \
            patch.object(onair, '_run_p4_link', suffix):
        replay = flights.replay('rolerule', queue=(), read_partial=partial_cost, p4_breakin='stock', p4_data='long',
            p4_answer_offset=.925, p4_long_answer_offset=3.425, tx_timing_plan=plan)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed' and e['at'] > entry['audio_start']]
    assert keys and (keys[0]['kind'],keys[0]['word'],keys[0]['state']) == (Kind.WORD,'V27',State.IRS_ANSWER)
    assert keys[0]['at']/FS == pytest.approx(21.916,abs=.004)
    assert receivers[0].clock.expects == Expect.PACKET and receivers[0].clock.cycle_s == 1.25
    residual = (receivers[0].clock.next_due-n(20.99125)+n(.625)) % n(1.25)-n(.625)
    assert abs(residual) <= n(.004)


@pytest.mark.parametrize('kind', [Kind.BODY,Kind.NORMAL,Kind.LONG])
def test_held_t27_on_loaded_data_keeps_the_coordinator_exception(kind):
    # S2 67.460 / FAILDOWN exception: held T27 on data keeps its form.
    turn, queue = sender()
    source = b'T27 stays at the requested form'
    queue.on_host_data(source)
    turn.outbox.transfer(len(source))
    turn._first_data = False
    turn._heard = 'T27'
    turn._next = Proposal(kind,0,status=2,payload=source,
        level=3 if kind == Kind.LONG else None,state=State.ISS_DATA)
    first = turn.keyed()
    for _ in range(10):
        turn._repeat(heard='T27')
        packet = turn.keyed()
        assert (packet.kind,packet.level,packet.status,packet.payload) == (
            first.kind,first.level,first.status,first.payload)
    assert queue.tx_acked_bytes == 0 and turn.exhausted_hold is None


@pytest.mark.parametrize('kind,level', [(Kind.NORMAL,None),(Kind.LONG,3)])
def test_expired_successor_recut_settles_both_loans_exactly_once(kind,level):
    # Rules 3/4 / rows 7/11; speculative confirmation timing is local policy.
    turn, queue = sender()
    predecessor, successor = b'old body', b'next source bytes'
    queue.on_host_data(predecessor+successor)
    turn.outbox.transfer(len(predecessor))
    old = Proposal(Kind.BODY,0,status=0,payload=predecessor,state=State.ISS_DATA)
    turn._next = old
    turn.keyed()
    packet = Proposal(kind,60000,status=1,payload=successor,state=State.ISS_DATA,level=level)
    turn._next = packet
    turn._data_ahead = KeyedAhead(44400,'X27',packet,old,0)
    turn.keyed()
    turn._data_ahead = replace(turn._data_ahead,expired=True)
    for _ in range(3):
        turn._repeat()
        packet = turn.keyed()
    obs = word('V27',packet.stream_sample+n(3.425),responds_to=packet.stream_sample)
    turn.observe(obs,now=obs.observation.stream_sample+n(.245))
    assert queue.tx_acked_bytes == len(predecessor+successor)
    assert turn.counter == 2 and not turn.outbox.inflight and not queue._outbuf
    turn.observe(obs,now=obs.observation.stream_sample+n(.25))
    assert queue.tx_acked_bytes == len(predecessor+successor) and turn.counter == 2


@pytest.mark.parametrize('reply', [None, 'Z27'])
def test_body_refusal_recuts_only_the_prefix_and_keeps_its_suffix_queued(reply):
    # Row 16 B1 v53/chirp: the refused BODY prefix remains outstanding.
    turn, queue = sender()
    source = bytes(range(65,96))+b'waiting suffix'
    queue.on_host_data(source)
    turn._begin_data_turn(0)
    body = turn.keyed()
    assert body.payload == source[:31]
    turn.observe(word('Z27',n(.925),responds_to=0),now=n(1.17))
    assert turn.keyed().value == 53
    turn._repeat()
    assert turn.keyed().header == 'B'
    # K4MSU-80 12-19 22:43Z: silence keeps v53 on B.
    due = turn._own_slot()
    turn._repeat(heard=reply)
    chirp = turn.keyed()
    assert chirp.stream_sample == due
    if reply is None:
        assert (chirp.kind, chirp.value, chirp.header) == (Kind.SHORT, 53, 'B')
        assert not turn.outbox.inflight and bytes(queue._outbuf) == source
        assert queue.tx_acked_bytes == 0
        return
    assert (chirp.kind,chirp.status,chirp.payload) == (Kind.CHIRP,0x61,source[:22])
    assert turn.outbox.inflight+bytes(queue._outbuf) == source
    assert queue.tx_acked_bytes == 0 and turn.counter == 1


def test_ws8eoc_empty_body_grant_starts_idle_then_normal_offer():
    # Rows 18/26, k0003 1483.060–1488.061; WS8EOC 15:09Z
    # 126.833–131.833 empty BODY copies are not an empty sending turn.
    probe, audio, tx = recording('ws09')
    rows = [e for e in probe['emissions'] if e.get('kind') == Kind.BODY
        and e.get('status') == 0x40 and 126.7 < e['audio_start']/FS < 132.]
    assert [e['audio_start'] for e in rows] == [6087985,6267985,6327985]
    for row in rows:
        body = decode(tx,row['output_enqueue_sample'],Kind.BODY)
        assert body.frame.status.byte == 0x40 and not source_payload(body.frame.status,body.frame.data)
    reply = next(h for h in probe['heard'] if h.get('word') == 'V27'
        and not h['provisional'] and 131.4 < h['onset_sample']/FS < 131.6)
    obs = read_word(audio,reply['onset_sample'],reply['cfo_hz'])
    turn, queue = sender()
    turn._next = Proposal(Kind.BODY,obs.stream_sample-n(.925),status=0x40,state=State.ISS_GRANT)
    turn.keyed()
    turn.observe(RegisteredObservation(obs,Registered.NEW,responds_to=turn.last.stream_sample),
        now=obs.stream_sample+n(.245))
    packet = turn.keyed()
    assert (packet.kind,packet.value,packet.header) == (Kind.SHORT,13,'A')
    offer = check_idle_offer(turn, queue, packet, obs)
    # VE3KPG-80 12-24 06:18Z: three refused offers return to the idle short at c1.
    for i in range(1, 4):
        at = turn.last.stream_sample+n(.925)
        turn.observe(word('Z27', at, responds_to=turn.last.stream_sample), now=at+n(.245))
        due = offer.stream_sample+i*n(1.25)
        turn.silence(due-turn.lead, answer_due=due)
        assert turn.decide(due-turn.lead).stream_sample == due
        packet = turn.keyed()
        assert packet.stream_sample == due and queue.tx_acked_bytes == 0
        if i < 3:
            assert (packet.kind, packet.status, packet.payload, packet.header) == (
                Kind.NORMAL, 0x41, b'', 'B')
    assert (packet.kind, packet.value, packet.header) == (Kind.SHORT, 13, 'A')


@pytest.mark.parametrize('kind', [Kind.BODY, Kind.NORMAL])
@pytest.mark.parametrize('associated', [False, True])
@pytest.mark.parametrize('status', [0x00, 0x20, None])
def test_irs_transfer_holds_the_in_slot_short_class_offer(kind, associated, status):
    # K4MSU-80 12-24 05:56Z: Y27 in the answer slot can also start a close.
    turn, queue = sender()
    source = b'qualified offer source'
    queue.on_host_data(source)
    assert turn.outbox.transfer(len(source)) == source
    turn._next = Proposal(kind, 0, status=0x40, payload=source,
                          state=State.ISS_DATA, final=True)
    sent = turn.keyed()
    head = word('Y27', n(.925), extent=.8).observation
    turn.observe(RegisteredObservation(head, Registered.NEW,
        responds_to=sent.stream_sample if associated else None), now=n(1.185))
    assert turn.state == State.IRS_ANSWER
    assert queue.tx_acked_bytes == 0 and turn.outbox.held == source
    assert not turn.outbox.inflight and not queue._outbuf
    tail = b'later bytes'
    queue.on_host_data(tail)
    if status is None:
        turn.link_down('capture ended')
    else:
        turn.observe(replace(body(head.stream_sample, b'', status), replaced=head,
                             responds_to=sent.stream_sample if associated else None), now=n(1.735))
    assert queue.tx_acked_bytes == (len(source) if status == 0 else 0)
    assert bytes(queue._outbuf) == (tail if status == 0 else source+tail)
    assert not turn.outbox.inflight and not turn.outbox.held
