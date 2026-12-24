# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-80 12-18 07:12Z: each BODY's 31 bytes reach the host once.

Twice the peer broke in with Y27 and a c0 BODY that we read only after
the V27 its head drew had keyed, announced a long form, and restarted that
source from byte zero in its first long: the PM at 42.219 in a c2 long at
47.218, and the binary head of `Fwd: lorem test 2` at 74.670 in a c1 long
at 78.418. Neither BODY owned the restart, so both heads reached the host
twice, and the second broke B2 at the 93.418 c0: `expected STX or EOT,
got byte 0x7c`.

The replay keys our own decisions on the recorded slots, holding the
recorded word where they differ (one slot, 45.643, is our existing v60
answer), and feeds every recorded packet decoded from the tape at its
recorded arrival.
"""
from dataclasses import replace
from functools import cache
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hfmodem.shrike import compress, p4oracle
from hfmodem.shrike.p4credit import ReceiptContext, SourceReceipt
from hfmodem.shrike.p4host import P4Host, source_payload
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, pending_tape, read_word
from hfmodem.tests.shrike.test_p4turn import FS, machine
from hfmodem.winlink import session

CAPTURE = 'onair-20261218T071156369187Z-d92535f5-b6cd-4a16-9f8c-57ebcf350ba0'
PM = (b';PM: W9SSJ DIHBEY6IC3P3 4330 saul.stjohn@gmail.com Fwd: lorem test 2\r'
      b'FC EM DIHBEY6IC3P3 11751 4330 0\rF> 12\r')
HEAD = bytes.fromhex('01144677643a206c6f72656d2074657374203200300002fa2f2ce72d0000ec')
# Independently reassembled from every CRC-valid long field of the run
# (P4-STAYUP-1218 section 3): one head, 3,690 host bytes.
STREAM_SHA256 = '2096317e5b9b99f7e14184e048a7aaa67f952aa049fd5b1c2671cc73c870312e'


@cache
def recording():
    capture = OPERATOR_DATA / 'captures' / CAPTURE
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        audio = arms.tape(capture)
    return probe, audio


def packet(audio, row):
    at, kind = row['onset_sample'], Kind(row['kind'])
    previous = (row['status'] - 1) & 3
    try:
        return decode(audio, at, kind, row['cfo_hz'], previous=previous)
    except ValueError:
        # 42.219's BODY decoded live only at the refine stage.
        rx = P4Receiver(FS, admitted=True, breakin=True)
        rx.enable_hold()
        rx._had_irs_emission, rx.acked_counter = True, previous
        rx.clock = Clock(Expect.WORD, at, .925, 1.25, row['cfo_hz'])
        rx.read_window(audio[at - n(.1):at + n(.88)], at - n(.1), whole=True, reacquire=False)
        obs, = [r.observation for r in rx.refine(deadline=float('inf'))
                if r.observation.frame is not None]
        return obs


@cache
def observation(index):
    probe, audio = recording()
    row = probe['heard'][index]
    kind, at = Kind(row['kind']), row['onset_sample']
    if kind in (Kind.BODY, Kind.LONG):
        if not row.get('crc_ok'):
            return None
        obs = packet(audio, row)
        assert (obs.frame.status.byte, obs.frame.data.hex()) == (row['status'], row['data'])
    elif kind == Kind.WORD:
        if row['provisional'] or row['outcome'] == 'extended':
            return None
        obs = read_word(audio, at, row['cfo_hz'])
        assert obs.word == row['word']
    elif kind == Kind.SHORT:
        if row['provisional']:
            return None
        origin = at - n(.1)
        d = p4oracle.robust_at(audio[origin:at + n(.86)], FS, .1, row['cfo_hz'])
        assert (d['p4_value'], d['p4_hdr']) == (row['value'], row['header'])
        obs = Observation(Kind.SHORT, FS, origin, d['first_chip'], at, .76, row['cfo_hz'],
                          d['coherence'], header=d['p4_hdr'], value=d['p4_value'],
                          walsh_peak=d['p4_walsh_peak'])
    else:
        return None
    return replace(obs, stream_sample=at)


def replay(start, end, seed):
    """Our turn from `seed`'s key, against the tape's packets in [start, end) s."""
    probe, _ = recording()
    turn, queue = machine(data='long', normal_long=True, breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425, prekey_lead=.025, managed_application=True)
    turn._first_data = turn._opening = turn._opening_source = False
    emission = next(e for e in probe['emissions'] if e['audio_start'] == seed)
    if emission['kind'] == Kind.NORMAL:
        queue.on_host_data(bytes.fromhex(emission['payload']))
        turn.counter = emission['status'] & 3
        turn._receive_epoch = 1
        turn._data(seed, kind=Kind.NORMAL)
    else:
        turn._receive_epoch = 2
        turn.state = State.ISS_LADDER
        turn._next = Proposal(Kind.SHORT, seed, value=emission['value'],
                              header=emission['header'], state=State.ISS_LADDER)
    sent = turn.keyed()
    assert (sent.kind, sent.status, sent.value) == (
        emission['kind'], emission['status'], emission['value'])
    chunks, effects, forced = [], [], []
    turn.adapter.host = SimpleNamespace(deliver=chunks.append, supervisor=lambda *args: None)
    events = [(row['received_at_sample'], 'rx', row, i) for i, row in enumerate(probe['heard'])
              if n(start) < row['onset_sample'] < n(end)]
    events += [(e['audio_start'] - turn.lead, 'tx', e, None) for e in probe['emissions']
               if seed < e['audio_start'] < n(end)]
    for at, side, row, index in sorted(events, key=lambda e: e[0]):
        if side == 'rx':
            obs = observation(index)
            if obs is None:
                continue
            before = len(b''.join(chunks))
            turn.observe(RegisteredObservation(obs, Registered(row['outcome']),
                                               responds_to=row['responds_to']), now=at)
            if obs.frame is not None:
                effects.append((obs, len(b''.join(chunks)) - before, turn.adapter.result))
            continue
        proposal = turn.decide(at)
        if proposal is None and turn._own_slot() == row['audio_start']:
            turn.silence(at)
            proposal = turn.decide(at)
        if proposal is None or proposal.stream_sample != row['audio_start']:
            continue
        if proposal.kind == Kind.WORD and proposal.word != row['word']:
            forced.append((row['audio_start'], proposal.word, row['word']))
            turn._next = replace(proposal, word=row['word'])
        turn.keyed()
    assert turn.application_failure is None
    return b''.join(chunks), effects, forced


def b2(*fields):
    s = session.B2FSession('W9SSJ', target='VE3KPG')
    s._state = session._THEIR_TURN
    for field in fields:
        for i in range(len(field)):
            s.feed(field[i:i + 1])
            assert not s.failure, (i, s.failure)
    return s


@cache
def pm():
    return replay(42.1, 60., 1982043)


@cache
def binary(end):
    return replay(74.6, end, 3539652)


def test_pm_body_and_its_c2_restart_reach_the_host_once():
    delivered, effects, forced = pm()
    assert delivered == PM
    assert forced == [(2190841, 'U27', 'X27')]
    body, first = [(o, size, r) for o, size, r in effects][:2]
    assert (body[0].kind, body[1]) == (Kind.BODY, 31)
    assert (first[0].kind, first[0].frame.status.byte, first[1]) == (Kind.LONG, 0x62, 38)
    assert (first[2].committed_credit, first[2].replayed_source_bytes) == (31, 31)


def test_binary_head_reaches_b2_once_through_the_flights_failing_c0():
    delivered, effects, forced = binary(101.)
    assert delivered.startswith(HEAD) and delivered.count(HEAD) == 1
    assert {(ours, flown) for _, ours, flown in forced} <= {('V27', 'X27')}
    # Host bytes per packet: the c1 long delivers its 38 new source bytes
    # past the credited head (two are escapes); 93.418's c0 is the flight's
    # failure point and now continues the singly headed stream.
    assert [(round(o.stream_sample / FS, 3), o.frame.status.byte, size, r.committed_credit)
            for o, size, r in effects] == [
        (74.67, 0x00, 31, 0), (78.418, 0x61, 36, 31), (82.168, 0x61, 0, 31),
        (85.92, 0x62, 69, 0), (89.668, 0x63, 69, 0), (93.418, 0x60, 140, 0),
        (97.17, 0x60, 0, 0), (100.92, 0x61, 0, 0)]
    s = b2(pm()[0], delivered)
    assert s.stage == 'receiving'


def test_whole_binary_run_equals_its_independent_reassembly():
    delivered, _, forced = binary(412.5)
    # The saved-word rule answers the flight's read up-trials with V27 where
    # the flight keyed X27; the replay keeps the flight's word so the peer's
    # recorded continuation still applies.
    assert forced and {(ours, flown) for _, ours, flown in forced} == {('V27', 'X27')}
    assert len(delivered) == 3690 and delivered.count(HEAD) == 1
    assert hashlib.sha256(delivered).hexdigest() == STREAM_SHA256
    assert b2(pm()[0], delivered).stage == 'receiving'


@pytest.mark.parametrize('announced', [False, True])
def test_c1_long_restart_needs_its_announced_body_receipt(announced):
    probe, audio = recording()
    rows = {r['onset_sample']: r for r in probe['heard']
            if r.get('crc_ok') and r['kind'] in ('body', 'long')}
    body = packet(audio, rows[3584153]).frame
    long = packet(audio, rows[3764070]).frame
    assert (body.status.counter, long.status.counter) == (0, 1)
    chunks = []
    host = P4Host(SimpleNamespace(deliver=chunks.append, supervisor=lambda *args: None))
    receipt = SourceReceipt(3, (Kind.BODY, 3584153), (body.status.byte, body.data))
    host.accept(body, receipt_context=ReceiptContext(None, Kind.BODY))
    host.candidate(receipt, source_payload(body.status, body.data), 'body')
    whole = compress.Supervisor().feed(source_payload(long.status, long.data))
    host.accept(long, body_long=announced, counted=True,
                receipt_context=ReceiptContext(receipt, Kind.LONG))
    assert host.last_credit == (31 if announced else 0)
    delivered = b''.join(chunks)
    assert delivered == (whole if announced else HEAD + whole)
    assert delivered.count(HEAD) == (1 if announced else 2)


@pytest.mark.parametrize('offset', [.925, .925 + 1.25])
def test_body_read_after_a_held_v27_owns_its_restart(offset):
    # 07:12Z live: the slot's V27 was the driver's held register ("V27
    # again", purpose repeat-request), not decide's grant. Rule 7 ties the
    # restart to the BODY, not to the word or slot that answered it.
    probe, audio = recording()
    row = next(r for r in probe['heard'] if r['kind'] == 'body' and r.get('crc_ok')
               and r['onset_sample'] == 3584153)
    body = replace(packet(audio, row), stream_sample=3584153)
    turn, _ = machine(breakin='stock', answer_offset=.925, long_answer_offset=3.425,
                      prekey_lead=.025, managed_application=True)
    turn._opening = turn._opening_source = False
    turn.state = State.IRS_ANSWER
    turn._next = Proposal(Kind.WORD, 3584153 + n(offset), word='V27',
                          state=State.IRS_ANSWER, purpose='repeat-request')
    turn.keyed()
    chunks = []
    turn.adapter.host = SimpleNamespace(deliver=chunks.append, supervisor=lambda *args: None)
    turn.observe(RegisteredObservation(body, Registered.ENRICHED, responds_to=row['responds_to']),
                 now=3584153 + n(offset + .3))
    assert b''.join(chunks) == HEAD
    assert turn._receipt is not None
    assert turn.adapter._receipts[turn._receipt].live
