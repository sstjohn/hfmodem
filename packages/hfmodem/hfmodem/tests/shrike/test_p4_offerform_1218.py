# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The turn's offer rides the form the sender is in.

Gateway senders offer where their run stands: N5TRS-20 12-16 22:00Z 433.371
SL8 0x42 (475 bytes and fill), WS8EOC-80 12-17 14:14Z 479.655 SL6 0x63 then
490.905 SL6 0x41 fill, VE3KPG-40 11-25 14:00Z 82.262 and WS8EOC-40 12-05
18:26Z 66.006 SL5 0x43 fill, WS8EOC-80 11-06 04:53Z 37.258 SL4 0x43 fill;
k0003's caller ended its normal-long run at 1521.488 and drew Y27. Rule 6's
SL3 and SL2 offers come from turns that never left the robust long (v60/v48
entries) or were asked down first (S2 97.46 W27, S3 Z27, S4 Z27)."""
import pytest

from hfmodem.shrike import p4waveforms
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.shrike.test_p4_cutcount_1218 import answer, reachable, row_at, seed
from hfmodem.tests.shrike.test_p4_step_down_1208 import answer as step
from hfmodem.tests.shrike.test_p4_trial27_1217 import queue_wire
from hfmodem.tests.shrike.test_p4turn import FS, Registered, RegisteredObservation, body as request_body, machine, word

VE3KPG = '20261218T154602'


def sending(text, **knobs):
    m, a = machine(breakin='stock', **knobs)
    a.on_host_data(text)
    m.start(0)
    return m, a, m.keyed()


def ask(turn):
    """K4MSU-80 12-24 05:56Z uses Y27 for requests and closes."""
    sent = turn.last
    head = word('Y27', sent.stream_sample + round(3.425*FS), extent=.8).observation
    turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=sent.stream_sample),
                 now=head.stream_sample + round(.26*FS))
    return head


def test_record_offered_in_normal_longs():
    c1, c2 = row_at(VE3KPG, 45.042042), row_at(VE3KPG, 52.542042)
    assert (c1['kind'], c1['level'], c1['status'], len(c1['payload'])//2) == ('long', 5, 0x41, 78)
    assert (c2['kind'], c2['level'], c2['status'], c2['payload']) == ('long', 5, 0x42, '')


@pytest.mark.parametrize('partial', [False, True])
def test_ve3kpg_fc_proposal_after_body_t27_offers_in_one_sl6_normal_short(partial):
    # Class B, row 15: the flight's c1 SL5 long went unread (VE3KPG-40 12-17
    # 15:36Z, 12-18 16:42Z); T27 to a short draws the next short form (k0003
    # 1486.810, S2 4.362), S1 88.680's SL6. The 78-byte field fits it, so c1
    # carries the offer bit (rule 6 normal-short offers: k0003 1458.161 c1
    # 0x41) and the same T27 repeats it on B (S2 5.610 -> 6.840).
    body, c1 = row_at(VE3KPG, 43.792042), row_at(VE3KPG, 45.042042)
    source = bytes.fromhex(c1['payload'])
    turn, queue, first, _ = seed(body, tail=source)
    turn._first_data, turn._heard, turn._plain_heard = True, 'Y27', None
    keys = p4waveforms.reachable_keys(turn)
    offer = answer(turn, 'T27', partial)
    assert (offer.kind, offer.level, offer.status, offer.payload, offer.final) == (
        Kind.NORMAL, 6, 0x41, source, True)
    assert offer.stream_sample == body['audio_start'] + round(1.25*FS)
    reachable(turn, offer, keys)
    again = answer(turn, 'T27', partial)
    assert (again.kind, again.level, again.status, again.payload, again.header, again.repeat) == (
        Kind.NORMAL, 6, 0x41, source, 'B', True)
    assert queue.tx_acked_bytes == len(first)
    # K4MSU-80 12-24 05:56Z: the request body resolves the Y27.
    head = word('Y27', again.stream_sample + round(.925*FS), extent=.8).observation
    turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=again.stream_sample),
                 now=head.stream_sample + round(.26*FS))
    assert queue.tx_acked_bytes == len(first) and turn.outbox.held == source
    assert not turn.outbox.inflight and not queue._outbuf
    turn.observe(RegisteredObservation(request_body(head.stream_sample, b'').observation,
                 Registered.ENRICHED, replaced=head, responds_to=again.stream_sample),
                 now=head.stream_sample + round(.81*FS))
    assert queue.tx_acked_bytes == len(first) + len(source) and not turn.outbox.held


def final_from(row):
    source = bytes.fromhex(row['payload'])
    assert row['kind'] == 'long' and row['level'] >= 4 and row['status'] == 0x42
    turn, queue = machine(data='long', long_level=4, normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    turn.long_level = row['level']
    queue_wire(queue, source)
    turn._first_data, turn.counter, turn._heard, turn._plain_heard = False, 2, 'V27', None
    turn.state = State.ISS_DATA
    turn.last = Proposal(Kind.LONG, row['audio_start'] - round(3.75*FS), status=0x61,
                         level=row['level'], state=State.ISS_DATA)
    turn._data(row['audio_start'])
    return turn, queue, source, turn.keyed()


def test_ve3kpg_80_sl4_final_offers_in_sl4():
    # VE3KPG-80 12-18 05:55:22Z keyed its 37-byte final c2 0x42 in SL4.
    turn, queue, source, offer = final_from(row_at('20261218T055522', 41.290687))
    assert len(source) == 37
    assert (offer.kind, offer.level, offer.status, offer.payload) == (Kind.LONG, 4, 0x42, source)


def test_ws8eoc_80_sl6_final_offers_in_sl6():
    # WS8EOC-80 12-18 06:08:14Z keyed its 469-byte final c2 0x42 in SL6.
    turn, queue, source, offer = final_from(row_at('20261218T060814', 133.036208))
    assert (offer.kind, offer.level, offer.status, offer.payload) == (Kind.LONG, 6, 0x42, source)


@pytest.mark.parametrize('partial', [False, True])
def test_k4msu_t27_step_carries_the_last_bytes_and_offer_in_sl5(partial):
    # K4MSU-80 12-19 01:55Z: SL4 c2 0x62 at 458.131 left 97 bytes; T27 asked
    # up. The cut went SL5 0x63 with 28 bytes, then an unasked SL3 0x40 with
    # 69 that K4MSU held (X27) and refused (Z27). Stock keys them all in SL5.
    c2 = {'kind': 'long', 'level': 4, 'status': 0x62, 'payload': (b'c2' * 70 + b'!').hex(),
          'audio_start': round(458.131*FS)}
    tail = bytes(range(0x20, 0x81))
    turn, queue, first, _ = seed(c2, tail=tail)
    turn._heard = 'X27'
    offer = answer(turn, 'T27', partial)
    assert (offer.kind, offer.level, offer.status, offer.payload, offer.final) == (
        Kind.LONG, 5, 0x43, tail, True)
    assert queue.tx_acked_bytes == len(first)
    fill = answer(turn, 'X27', partial)
    assert (fill.kind, fill.level, fill.status, fill.payload, fill.purpose) == (
        Kind.LONG, 5, 0x40, b'', 'fill')
    assert queue.tx_acked_bytes == len(first) + len(tail)
    ask(turn)
    assert turn.state == State.IRS_ANSWER


def test_granted_short_final_goes_v13_v60_then_an_sl3_offer():
    # k0003 1474.961-1477.460: v13 c1 (X27), v60 c2 (U27), SL3 c2 0x42 'FS YY'.
    m, a, v13 = sending(b'FF\r', data='long')
    assert v13.value == 13
    assert step(m, 'X27').value == 60
    offer = step(m, 'U27')
    assert (offer.kind, offer.level, offer.status & 0x60, offer.payload) == (Kind.LONG, 3, 0x40, b'FF\r')


def test_s3_refused_v60_offers_the_final_in_sl2():
    # S3 0.610-5.600: v13 X27, v60/A Z27, v60/B Z27, v48 U27, SL2 c2 0x42, Y27.
    m, a, v13 = sending(b'FF\r', data='long')
    assert (step(m, 'X27').value, step(m, 'Z27').value, step(m, 'Z27').value) == (60, 60, 48)
    offer = step(m, 'U27')
    assert (offer.kind, offer.level, offer.status, offer.payload) == (Kind.LONG, 2, 0x42, b'FF\r')
    head = ask(m)
    assert a.tx_acked_bytes == 0 and m.outbox.held == b'FF\r'
    assert not m.outbox.inflight and not a._outbuf
    m.observe(RegisteredObservation(request_body(head.stream_sample, b'').observation,
              Registered.ENRICHED, replaced=head, responds_to=offer.stream_sample),
              now=head.stream_sample + round(.81*FS))
    assert a.tx_acked_bytes == 3 and not m.outbox.held


def test_long_data_runs_stay_0x6x_and_offer_in_their_form():
    text = bytes(range(0x30, 0x7b)) * 6
    m, a, _ = sending(text, data='long', long_level=4)
    packet = step(m, 'X27')
    while packet.kind == Kind.SHORT:
        packet = step(m, 'U27')
    cuts = [packet]
    while not cuts[-1].final and len(cuts) < 12:
        cuts.append(step(m, 'X27' if len(cuts) % 2 else 'V27'))
    *run, offer = cuts
    assert all(p.level == 4 and p.status & 0x60 == 0x60 for p in run)
    assert offer.level == 4 and offer.status & 0x60 == 0x40
    assert b''.join(p.payload for p in cuts) == text
