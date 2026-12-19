# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import onair, p4waveforms
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, pending_tape, read_word
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4turn import FS, machine

CAPTURES = {
    'ws2223': ('onair-20261215T222307388771Z-8377a962-2441-4eb2-b16d-d7cba6c9f063', 15., 24.),
    've1532': ('onair-20261215T153209283667Z-5e2a9cc8-c307-4973-b950-d30a9edd133c', 61., 71.),
    'ws1529': ('onair-20261215T152958042248Z-ac782725-2e54-4b6c-9ce3-efc8e7642693', 21., 26.),
}
CHALLENGES = {'ws2223': b'PR: 00529381\r', 've1532': b'PR: 28637334\r',
              'ws1529': b'PR: 84579094\r'}


@cache
def recording(name):
    record, start, end = CAPTURES[name]
    capture = OPERATOR_DATA / 'captures' / record
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        audio, submitted = arms.tape(capture), arms.tape(capture, 'submitted-tx.json')
    rows = [e for e in probe['emissions'] if n(start) < e['audio_start'] < n(end)
            and e.get('payload')]
    return probe, audio, submitted, rows


def decode(audio, at, kind, cfo=0., *, previous=None):
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.enable_hold()
    rx._had_irs_emission = True
    rx.acked_counter = previous
    long = kind == Kind.LONG
    rx.clock = Clock(Expect.WORD if kind == Kind.BODY else Expect.PACKET,
                     at, .925 if kind == Kind.BODY else .33, 3.75 if long else 1.25, cfo)
    origin = at - n(.1)
    regs = rx.read_window(audio[origin:at + n(3.4 if long else .88)], origin,
                          whole=True, reacquire=False, long_fallback=long)
    packet, = [r.observation for r in regs if r.observation.frame is not None]
    assert packet.kind == kind and abs(packet.stream_sample - at) < n(.003)
    return packet


@cache
def login(name):
    _, _, submitted, rows = recording(name)
    fields = []
    for row in rows:
        obs = decode(submitted, row['output_enqueue_sample'], Kind(row['kind']),
                     previous=(row['status'] - 1) % 4)
        field = source_payload(obs.frame.status, obs.frame.data)
        assert (obs.frame.status.byte, field) == (row['status'], bytes.fromhex(row['payload']))
        if not fields or field != fields[-1]:
            fields.append(field)
    assert len(fields) == 3
    assert fields[0] == b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;'
    assert fields[1].startswith(CHALLENGES[name]) and fields[2].startswith(b'FC EM ')
    return b''.join(fields)


def answer_row(name, packet, *, partial=False):
    probe, audio, _, _ = recording(name)
    row = next(h for h in probe['heard'] if h['kind'] == Kind.WORD
               and h.get('responds_to') == packet['audio_start']
               and h['provisional'] == partial)
    obs = read_word(audio, row['onset_sample'], row['cfo_hz'])
    assert obs.word == row['word'] and obs.score > .98
    return row, obs


@pytest.mark.parametrize('name', ['ws2223', 've1532'])
@pytest.mark.parametrize('options', [(), ('--no-p4-normal-long',)])
@pytest.mark.parametrize('partial', [False, True])
def test_rule4_body_t27_keys_the_challenge_in_the_sl6_normal_short(name, options, partial):
    # Class B, row 15 / rule 4: no SCS sender tape covers body T27; taped T27
    # to a short-class packet draws the next short form up on the 1.250 s
    # raster (k0003 1486.810 -> 1488.061, S2 4.362 -> 5.610), never a long.
    # Above the body's SL5 continuation (row 13) that is S1 88.680's SL6
    # short. VE3KPG-40 12-17 15:36Z and 12-18 16:42Z never read the long.
    # Later answers in these recordings are to the flown SL5 shorts.
    _, _, _, rows = recording(name)
    source = login(name)
    args = onair.build_parser().parse_args(options)
    turn, queue = machine(data='long', long_level=3, normal_long=args.p4_normal_long,
                          breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(source)
    turn._heard = 'Y27'
    turn._data(rows[0]['audio_start'], kind=Kind.BODY)
    first = turn.keyed()
    assert (first.kind, first.status, first.payload) == (Kind.BODY, 0, source[:31])
    reachable = p4waveforms.reachable_keys(turn)
    row, obs = answer_row(name, rows[0], partial=partial)
    assert obs.word == 'T27'
    if partial:
        head = replace(obs, stream_sample=row['onset_sample'], provisional=True)
        reg = RegisteredObservation(head, Registered.NEW, responds_to=first.stream_sample)
        turn.observe(reg, now=row['received_at_sample'])
        proposal = turn.decide(first.stream_sample + n(1.25) - turn.lead)
        assert proposal is not None and queue.tx_acked_bytes == 0
        assert turn.gateway_packet_due(proposal.stream_sample, n(.84)) is None
        following = turn.keyed()
        whole_row, whole = answer_row(name, rows[0])
        turn.observe(RegisteredObservation(whole, Registered.CONFIRMED, replaced=head,
                     answered=following.stream_sample, responds_to=first.stream_sample),
                     now=whole_row['received_at_sample'])
    else:
        following = heard(turn, obs, False)
    c1 = source[31:115]
    status = 1 if len(source) > 115 else 0x41
    assert (following.kind, following.level, following.status, following.payload,
            following.repeat) == (Kind.NORMAL, 6, status, c1, False)
    assert following.stream_sample == first.stream_sample + n(1.25)
    assert following.payload.startswith(CHALLENGES[name])
    assert queue.tx_acked_bytes == 31 and turn.outbox.inflight == c1
    assert turn.data_kind == Kind.NORMAL and turn.normal_level == 6
    key = p4waveforms.cache_key(Kind.NORMAL, payload=c1, status=status, level=6)
    assert key in reachable
    wave = p4waveforms.render(p4waveforms.Waveforms('stock'), key, FS)
    assert np.isfinite(wave).all()
    rx = P4Receiver(FS, admitted=True)
    rx.enable_hold()
    rx.clock = Clock(Expect.PACKET, n(.1), .33, 1.25, 0.)
    received = rx._normal(np.r_[np.zeros(n(.1)), wave, np.zeros(n(.1))], 0)
    assert received is not None and received.form == 'normal-short/SL6'
    frame = received.frame
    assert len(frame.data) == 84
    assert (frame.status.byte, source_payload(frame.status, frame.data)) == (status, c1)


@pytest.mark.parametrize('partial', [False, True])
def test_row13_x27_to_the_delivered_flight_body_keeps_the_normal_short(partial):
    # Row 13: WS8EOC-40 15:29Z took the login with X27; FS Y and FF followed.
    _, _, _, rows = recording('ws1529')
    source = login('ws1529')
    turn, queue = machine(data='long', normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(source)
    turn._heard = 'Y27'
    turn._data(rows[0]['audio_start'], kind=Kind.BODY)
    first = turn.keyed()
    _, obs = answer_row('ws1529', rows[0])
    assert obs.word == 'X27'
    following = heard(turn, obs, partial)
    assert (following.kind, following.level, following.status, following.payload) == (
        Kind.NORMAL, None, 1, source[31:71])
    assert following.stream_sample == first.stream_sample + n(1.25)
    assert queue.tx_acked_bytes == 31


@pytest.mark.parametrize('level', [4, 5])
def test_row7_unchanged_t27_keeps_the_packet_in_the_requested_form(level):
    # Row 7 / rule 3: a repeated T27 takes no bytes and leaves the chosen
    # form alone. This seeded suffix does not predict the corrected peer reply.
    probe, audio, _, rows = recording('ws2223')
    source = login('ws2223')[31:]
    first_normal = rows[1]
    turn, queue = machine(data='long', long_level=4, normal_long=level == 5,
                          breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    turn.long_level = level
    queue.on_host_data(source)
    turn._first_data = False
    turn._heard = 'T27'
    turn.counter = 1
    turn._data(first_normal['audio_start'])
    first = turn.keyed()
    at = first.stream_sample + n(3.425)
    row = next(h for h in probe['heard'] if h['kind'] == Kind.WORD
               and not h['provisional'] and abs(h['onset_sample'] - at) < n(.003))
    obs = read_word(audio, row['onset_sample'], row['cfo_hz'])
    assert obs.word == 'T27'
    following = heard(turn, obs, False)
    # The suffix fits the chosen form, so it goes whole as the turn's offer.
    assert (first.kind, first.payload) == (Kind.LONG, source)
    assert (following.kind, following.level, following.status, following.payload, following.repeat) == (
        Kind.LONG, level, first.status, source, True)
    assert following.stream_sample == first.stream_sample + n(3.75)
    assert queue.tx_acked_bytes == 0 and turn.outbox.inflight == source


@pytest.mark.parametrize('name,count', [('ws2223', 6), ('ve1532', 6)])
def test_recorded_t27_run_ends_in_x27_but_gateway_reports_no_challenge_response(name, count):
    probe, audio, _, rows = recording(name)
    login(name)
    slots = [h for h in probe['heard'] if h['kind'] == Kind.WORD and not h['provisional']
             and rows[0]['audio_start'] < h['onset_sample'] < rows[-1]['audio_start']]
    words = [read_word(audio, h['onset_sample'], h['cfo_hz']).word for h in slots]
    assert words == ['T27'] * count + ['X27']
    start, end = (32., 34.) if name == 'ws2223' else (80., 89.)
    packets = [h for h in probe['heard'] if h['kind'] in (Kind.BODY, Kind.LONG)
               and not h['provisional'] and n(start) < h['onset_sample'] < n(end)]
    fields = []
    for row in packets:
        obs = decode(audio, row['onset_sample'], Kind(row['kind']), row['cfo_hz'])
        field = source_payload(obs.frame.status, obs.frame.data)
        if not fields or field != fields[-1]:
            fields.append(field)
    text = b''.join(fields)
    assert text.startswith(b'*** [2] Login failed - no respo')
    if name == 've1532':
        assert text == b'*** [2] Login failed - no response to challenge - Disconnecting (98.124.54.160)\r'
