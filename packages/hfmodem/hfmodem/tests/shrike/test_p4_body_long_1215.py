# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike.p4credit import ReceiptContext, SourceReceipt
from hfmodem.shrike.p4host import P4Host, source_payload
from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_late_answer_1215 import pending_tape
from hfmodem.tests.shrike.test_p4turn import FS, machine

CAPTURES = {
    'ws8eoc': 'onair-20261215T202118549735Z-d7c7f7a1-d80a-45ca-afd6-6a26dceb3202',
    'k4msu': 'onair-20261215T202851268476Z-846a7bfb-76f8-4984-b455-6c53057e4301',
}
PM = b';PM: W9SSJ 69NWV6236KKU 1698 saul.stjohn@gmail.com Fwd: lorem!\r'
EXPECTED = {
    'ws8eoc': PM + (b'*** Protocol error - inbound checksum does not match - '
                    b'Disconnecting (50.218.129.235)\r'),
    'k4msu': PM + b'FS Y\r',
}
GREETING = (b'RMS Trimode 1.4.4.0 Welcome to K4MSU Winlink Gateway at Murray State '
            b'University\r\nW9SSJ has 111 daily minutes remaining with K4MSU (EM56UO)'
            b'\r[WL2K-5.0-B2FWIHJM$]\r;PQ: 72571964\rCMS via K4MSU >\r')


def n(seconds):
    return round(seconds * FS)


@cache
def recording(name):
    capture = OPERATOR_DATA / 'captures' / CAPTURES[name]
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(arms, '_lane_tape', pending_tape):
        audio = arms.tape(capture)
        submitted = arms.tape(capture, 'submitted-tx.json')
    return probe, audio, submitted


@cache
def received(name, start, end):
    probe, audio, _ = recording(name)
    slots = {}
    for row in probe['heard']:
        at = row['onset_sample']
        if not n(start) < at < n(end):
            continue
        key = round(at / FS / .03)
        if (key not in slots or row.get('crc_ok') or row['kind'] == Kind.BODY
                or not row.get('provisional') and not slots[key].get('crc_ok')):
            slots[key] = row
    tasks = [(h['onset_sample'], Kind(h['kind']), h.get('cfo_hz') or -3.)
             for h in slots.values()]
    if name == 'k4msu' and start > 100:
        # K4MSU 20:28Z: the first three PM longs have unread fields; the
        # 149.707 RQ is the first source-bearing c2 we may accept (row 14).
        tasks = [t for t in tasks if not n(138) < t[0] < n(150)]
        tasks += [(n(t), Kind.LONG, -3.)
                  for t in (138.456667, 142.207250, 145.957083, 149.707021)]
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.enable_hold()
    result, seen = [], set()
    for at, kind, cfo in sorted(tasks):
        if kind == Kind.WORD and any(abs(at - a) < n(.02) and k == Kind.BODY
                                     for a, k, _ in tasks):
            continue
        long = kind == Kind.LONG
        rx.clock = Clock(Expect.WORD if kind in (Kind.WORD, Kind.BODY) else Expect.PACKET,
                         at, .925, 3.75 if long else 1.25, cfo)
        origin = at - n(.08)
        regs = rx.read_window(audio[origin:at + n(3.38 if long else .86)], origin,
                              whole=True, reacquire=False, long_fallback=long)
        for reg in regs:
            obs = reg.observation
            if obs.provisional or obs.weak:
                continue
            identity = (obs.stream_sample, obs.kind, obs.word,
                        (obs.frame.status.byte, obs.frame.data) if obs.frame else obs.value)
            if identity in seen:
                continue
            seen.add(identity)
            original = min((h for h in probe['heard'] if h['kind'] == obs.kind),
                           key=lambda h: abs(h['onset_sample'] - obs.stream_sample))
            result.append(replace(reg, outcome=Registered.ENRICHED if obs.kind == Kind.BODY
                                  else Registered.NEW, responds_to=original.get('responds_to')))
    return result


def replay(name, *, opening=False):
    probe, _, submitted = recording(name)
    turn, queue = machine(role='irs' if opening else 'iss', data='long', long_level=3,
                          normal_long=True, breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425, prekey_lead=.025)
    if opening:
        entry = (probe['emissions'][0] if name == 'ws8eoc' else
                 next(e for e in probe['emissions'] if e.get('value') == 38))
        turn.seed_opening([entry], [])
        start, end = (13., 26.) if name == 'ws8eoc' else (21., 94.)
    else:
        entry = min(probe['emissions'], key=lambda e: abs(e['audio_start'] - n(
            41.285792 if name == 'ws8eoc' else 110.033375)))
        queue.on_host_data(bytes.fromhex(entry['payload']))
        turn.long_level = entry['level']
        turn._first_data = False
        turn.counter = entry['status'] & 3
        turn._heard = 'T27' if name == 'ws8eoc' else 'X27'
        turn._receive_epoch = 1
        turn._opening_source = False
        turn._data(entry['audio_start'])
        sent = turn.keyed()
        assert (sent.status, sent.payload) == (entry['status'], bytes.fromhex(entry['payload']))
        start, end = (44., 73.) if name == 'ws8eoc' else (113., 153.)
    assert np.any(submitted[entry['audio_start'] - n(.06):entry['audio_end']])
    chunks, effects = [], []
    turn.adapter.host = SimpleNamespace(deliver=chunks.append, supervisor=lambda *args: None)
    tasks = [(r.observation.stream_sample + n(
        3.28 if r.observation.kind == Kind.LONG else .81 if r.observation.kind == Kind.BODY
        else .76 if r.observation.kind == Kind.SHORT else .244), 'rx', r)
        for r in received(name, start, end)]
    tasks += [(e['audio_start'], 'tx', e) for e in probe['emissions']
              if n(start) < e['audio_start'] < n(end)]
    for at, side, value in sorted(tasks, key=lambda t: t[0]):
        if side == 'rx':
            before = len(b''.join(chunks))
            turn.observe(value, now=at)
            if value.observation.frame is not None:
                effects.append((value.observation, len(b''.join(chunks)) - before,
                                turn.adapter.result))
        else:
            chosen = turn.decide(at - turn.lead)
            if chosen is not None and chosen.kind == value['kind']:
                chosen = replace(chosen, stream_sample=at, word=value.get('word'))
            else:
                chosen = Proposal(Kind(value['kind']), at, word=value.get('word'),
                                  state=State.IRS_ANSWER)
            turn._next = chosen
            turn.keyed()
    return turn, b''.join(chunks), effects


@pytest.mark.parametrize('name', CAPTURES)
def test_row14_pm_body_and_first_readable_long_deliver_exactly_once(name):
    turn, delivered, effects = replay(name)
    assert delivered == EXPECTED[name]
    assert delivered.count(PM[:31]) == 1
    bodies = [(o, size) for o, size, _ in effects if o.kind == Kind.BODY]
    assert [size for _, size in bodies] == [31, 0]
    longs = [(o, size, result) for o, size, result in effects
             if o.kind == Kind.LONG and o.frame is not None]
    first, size, result = longs[0]
    assert first.frame.status.byte == (0x62 if name == 'ws8eoc' else 0x02)
    assert first.frame.status.counter == 2
    assert size == (38 if name == 'ws8eoc' else 37)
    assert (result.committed_credit, result.replayed_source_bytes, result.new_source_bytes) == (
        31, 31, size)
    assert turn._receipt is None
    if name == 'ws8eoc':
        assert [size for _, size, _ in longs] == [38, 69, 0, 0, 11, 0]
    else:
        assert len(source_payload(first.frame.status, first.frame.data)) == 68


def test_row14_k4msu_greeting_and_same_long_repeats_deliver_exactly_once():
    _, delivered, effects = replay('k4msu', opening=True)
    assert delivered == GREETING and len(delivered) == 190
    longs = [(size, result.committed_credit) for o, size, result in effects if o.kind == Kind.LONG]
    assert longs == [(38, 31), (0, 0), (69, 0)] + [(0, 0)] * 5 + [(52, 0), (0, 0)]


def test_row13_ws8eoc_body_to_c1_normal_keeps_all_new_source():
    _, delivered, effects = replay('ws8eoc', opening=True)
    fields = [source_payload(o.frame.status, o.frame.data) for o, size, _ in effects if size]
    assert delivered == b''.join(fields)
    assert delivered.startswith(b'RMS Trimode 1.4.4.0\r\nW9SSJ has 115 daily minutes')
    assert all(result.committed_credit == 0 for _, _, result in effects)
    assert next(o for o, _, _ in effects if o.kind == Kind.NORMAL).frame.status.counter == 1


def test_row14_different_long_head_delivers_whole_and_reports_mismatch():
    body = next(r.observation.frame for r in received('ws8eoc', 13., 26.)
                if r.observation.kind == Kind.BODY)
    long = next(r.observation.frame for r in received('ws8eoc', 44., 73.)
                if r.observation.kind == Kind.LONG and r.observation.frame is not None)
    chunks = []
    host = P4Host(SimpleNamespace(deliver=chunks.append, supervisor=lambda *args: None))
    receipt = SourceReceipt(1, (Kind.BODY, n(13.511)), (body.status.byte, body.data))
    host.accept(body, receipt_context=ReceiptContext(None, Kind.BODY))
    host.candidate(receipt, source_payload(body.status, body.data), 'opening')
    context = ReceiptContext(receipt, Kind.LONG)
    expected = source_payload(long.status, long.data)
    assert host.accept(long, body_long=True, counted=True, receipt_context=context) == expected
    assert host.result.reason == 'BODY-to-long prefix mismatch' and host.last_credit == 0
    assert host.accept(long, body_long=True, counted=True, receipt_context=context) is None
    assert b''.join(chunks) == source_payload(body.status, body.data) + expected
    host.end_epoch(1, 'new turn')
    assert host.accept(long, counted=True, receipt_context=ReceiptContext(None, Kind.LONG)) == expected


@pytest.mark.parametrize('announced', [False, True])
@pytest.mark.parametrize('provenance', ['opening', 'body'])
def test_row14_c2_credit_requires_its_announced_body_receipt(announced, provenance):
    start, end = (21., 94.) if provenance == 'opening' else (113., 153.)
    frames = [r.observation for r in received('k4msu', start, end)
              if r.observation.frame is not None]
    body = next(o.frame for o in frames if o.kind == Kind.BODY)
    long = next(o.frame for o in frames if o.kind == Kind.LONG)
    receipt = SourceReceipt(1, (Kind.BODY, frames[0].stream_sample), (body.status.byte, body.data))
    host = P4Host()
    assert host.accept(body, receipt_context=ReceiptContext(None, Kind.BODY)) == body.data
    host.candidate(receipt, body.data, provenance)
    expected = source_payload(long.status, long.data)
    assert host.accept(long, opening_prefix=body.data if provenance == 'opening' else None,
                       body_long=announced, counted=True,
                       receipt_context=ReceiptContext(receipt, Kind.LONG)) == (
        expected[31:] if announced else expected)
    assert host.last_credit == (31 if announced else 0)
    assert host.arm(receipt) == 'spent'

