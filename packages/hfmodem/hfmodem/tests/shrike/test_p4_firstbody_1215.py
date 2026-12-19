# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfhost.recordings import extents
from hfmodem.shrike import compress
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import FS, n, read_word
from hfmodem.tests.shrike.test_p4turn import machine

COPIED = FLIGHT_RECORDS
RECORDS = {
    'ws8eoc': ('flights-1456', 'onair-20261216T145638861942Z-3b2dd9a0-5ab0-4fb7-9496-4cdf30a0414f'),
    'kb5lzk': ('flights-0525', 'onair-20261216T053312489999Z-bdb8dcd0-a2a3-4f18-b381-a776d06ec3a6'),
}
EXCHANGES = [
    ('ws8eoc', 7., 13., 5, 'X27'),
    ('ws8eoc', 106., 112., 5, 'V27'),
    ('ws8eoc', 155., 160., 4, 'V27'),
    ('kb5lzk', 29., 35., 4, 'X27'),
]


def complete_pending(capture, metadata):
    parts = []
    for name in metadata['segments']:
        stem = Path(name).stem
        held = require_input(capture / f'.{stem}.pending.wav')
        journals = [p for p in (capture / f'{stem}.extents',
                                capture / f'.{stem}.pending.extents') if p.exists()]
        # WS8EOC 14:56Z: the retained pending journal ends at 86 s;
        # the completed journal covers both later request exchanges.
        journal = max((extents(p, held) for p in journals),
                      key=lambda j: max(first + count for first, count, _ in j.runs))
        assert journal.rate == FS
        raw = held.read_bytes()
        parts += [(first, np.frombuffer(raw, '<i2', count=count,
                    offset=journal.payload + 2 * offset))
                  for first, count, offset in journal.runs]
    audio = np.zeros(max(first + len(pcm) for first, pcm in parts), np.float32)
    for first, pcm in parts:
        audio[first:first + len(pcm)] = pcm / 32768.
    return audio


@cache
def recording(name):
    folder, record = RECORDS[name]
    capture = OPERATOR_DATA / 'captures' / record
    if not capture.exists():
        capture = COPIED / folder / record
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', complete_pending):
        return probe, arms.tape(capture), arms.tape(capture, 'submitted-tx.json')


@cache
def packets(name, start, end):
    probe, audio, _ = recording(name)
    result = []
    for row in probe['heard']:
        at = row['onset_sample']
        if not row.get('crc_ok') or not n(start) < at < n(end):
            continue
        obs = decode(audio, at, Kind(row['kind']), row['cfo_hz'],
                     previous=(row['status'] - 1) % 4)
        assert (obs.frame.status.byte, obs.frame.data) == (
            row['status'], bytes.fromhex(row['data']))
        result.append((replace(obs, stream_sample=at), row))
    return result


def seeded(name, first):
    probe, _, submitted = recording(name)
    turn, queue = machine(breakin='stock', data='long', answer_offset=.925,
                          long_answer_offset=3.425, prekey_lead=.079)
    preceding = [e for e in probe['emissions'] if e['audio_start'] < first.stream_sample]
    sent = preceding[-1]
    if sent.get('kind', Kind.SHORT) == Kind.SHORT:
        turn.seed_opening(preceding, [], values=(7, 38))
        payload = b''
    else:
        obs = decode(submitted, sent['output_enqueue_sample'], Kind.LONG,
                     previous=(sent['status'] - 1) % 4)
        payload = bytes.fromhex(sent['payload'])
        assert (obs.frame.status.byte, source_payload(obs.frame.status, obs.frame.data)) == (
            sent['status'], payload)
        raw = compress.Supervisor().feed(payload)
        assert compress.transparent(raw) == payload
        queue.on_host_data(raw)
        assert turn.outbox.transfer(len(payload)) == payload
        turn._first_data = False
        turn.counter = sent['status'] & 3
        turn._heard = next(h['word'] for h in reversed(probe['heard'])
                           if h['kind'] == Kind.WORD and not h['provisional']
                           and h['onset_sample'] < sent['audio_start'])
        turn._next = Proposal(Kind.LONG, sent['audio_start'], status=sent['status'],
                              payload=payload, level=sent['level'], final=True,
                              state=State.ISS_DATA)
        turn.keyed()
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    return turn, queue, delivered, payload


@pytest.mark.parametrize('name,start,end,copies,word', EXCHANGES)
def test_rows13_22_first_answer_and_checked_body_copies(name, start, end, copies, word):
    frames = packets(name, start, end)
    assert len(frames) == copies and all(o.kind == Kind.BODY for o, _ in frames)
    first = frames[0][0]
    assert all(o.frame == first.frame for o, _ in frames)
    turn, queue, delivered, payload = seeded(name, first)
    # Row 13 / k0003 1456.911 -> 1457.837: opening data draws X27.
    # Row 22 / k0003 1488.986 -> 1489.911: Y27 to our offer draws V27.
    # These 12-16 flights already keyed those words; no stock tape says
    # a Y27 prefix alone needs an additional grant or a parity reversal.
    for i, (obs, _) in enumerate(frames):
        due = obs.stream_sample + n(.925)
        head = read_word(recording(name)[1], obs.stream_sample, obs.cfo_hz)
        assert head.word == 'Y27'
        head = replace(head, stream_sample=obs.stream_sample)
        responds_to = turn.last.stream_sample
        turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=responds_to),
                     now=obs.stream_sample+n(.26))
        turn.observe(RegisteredObservation(obs, Registered.ENRICHED,
                     replaced=head, responds_to=responds_to), now=due-turn.lead-1)
        answer = turn.decide(due-turn.lead)
        assert (answer.kind, answer.word, answer.stream_sample) == (Kind.WORD, word, due)
        if i == 0 and payload:
            assert answer.purpose == 'peer-grant'
        turn.keyed()
        # Row 35b: KB5LZK c0 and WS8EOC's checked copies keep the
        # first word; row 34 also keeps it in an unread opportunity.
        assert turn.hold_slot(due+n(1.25)).word == word
        assert turn.state == State.IRS_ANSWER
    assert b''.join(delivered) == source_payload(first.frame.status, first.frame.data)
    assert queue.tx_acked_bytes == len(payload)


@pytest.mark.parametrize('name,start,end,copies,word', EXCHANGES)
def test_submitted_words_match_the_first_answer_and_their_neighbours(name, start, end, copies, word):
    probe, _, submitted = recording(name)
    frames = packets(name, start, end)
    sent = []
    for obs, _ in frames:
        due = obs.stream_sample+n(.925)
        emission = min(probe['emissions'], key=lambda e: abs(e['audio_start']-due))
        at = emission['output_enqueue_sample']
        actual = read_word(submitted, at, 0.)
        sent.append(actual.word)
        assert actual.word == emission['word']
        assert emission['proposed_at'] == due
        assert emission['audio_start']/FS == pytest.approx(due/FS, abs=.012)
        assert (emission['audio_start']-at) == 2532
        # Rule 1: enqueue includes the recorded 30 ms calibrated lead;
        # it is not an independent RF-onset measurement.
        assert actual.stream_sample/FS == pytest.approx(at/FS-.0009583, abs=.0001)
        assert actual.cfo_hz == pytest.approx(3.65 if actual.word == 'X27' else -1.45, abs=.01)
        rms = np.sqrt(np.mean(submitted[at+n(.025):at+n(.210)]**2))
        assert rms == pytest.approx(.3124 if actual.word == 'X27' else .3133, abs=.002)
    # KB5LZK's flown flips are context, not the row-35b required reply.
    assert sent == (['X27', 'V27', 'X27', 'V27'] if name == 'kb5lzk' else [word]*copies)


@pytest.mark.parametrize('name,start,end,copies', [('kb5lzk', 35., 39., 3),
                                               ('ws8eoc', 13., 15.5, 2)])
def test_row35b_following_normal_copies_keep_their_first_taking_word(name, start, end, copies):
    frames = packets(name, start, end)
    assert len(frames) == copies
    assert all(o.kind == Kind.NORMAL and o.frame.status.counter == 1 for o, _ in frames)
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925, prekey_lead=.079)
    turn._next = Proposal(Kind.WORD, frames[0][0].stream_sample-n(.325),
                          word='X27', state=State.IRS_ANSWER)
    turn.keyed()
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    for obs, _ in frames:
        due = obs.stream_sample+n(.925)
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=due-turn.lead-1)
        answer = turn.decide(due-turn.lead)
        # Row 35b / KB5LZK 35.992 c1 and its B copies: one taking
        # V27, retained for every checked short-class repeat.
        assert (answer.word, answer.stream_sample) == ('V27', due)
        turn.keyed()
    assert delivered == [source_payload(frames[0][0].frame.status, frames[0][0].frame.data)]
    assert queue.tx_acked_bytes == 0
