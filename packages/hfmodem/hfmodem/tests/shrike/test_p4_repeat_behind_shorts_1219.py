# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""N5TW-20 12-19 15:16Z: a body's bytes reach the host once.

The gateway's c0 body (31 bytes of its banner) was taken with X27, then it
keyed v5/A, v52/A and v52/B, and a c2 chirp carrying the body's first 22
bytes. Shorts after a body re-send its bytes from byte 0 in the form they
announce (rule 7; WS8EOC-80 12-11 04:29Z did the same behind v5 with a c1
chirp). The chirp was delivered as new source, and the banner reached the
mail session twice.
"""
from functools import cache
from types import SimpleNamespace

import pytest

from hfmodem.shrike import p4chirp, p4chirprx, p4frame
from hfmodem.shrike.p4credit import ReceiptContext, SourceReceipt
from hfmodem.shrike.p4host import P4Host
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.shrike import test_p4_body_long_1215 as body_long
from hfmodem.tests.shrike.test_p4turn import FS, machine

NAME = 'n5tw-1219'
CAPTURE = 'onair-20261219T151610520125Z-87621b40-8736-465c-a2a8-e1498e691924'
BODY = b'RMS Trimode 1.4.4.10\r\nW9SSJ has'
n = body_long.n


@cache
def replay():
    """Our opening turn from the v38 key to 43 s, against the tape's packets."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(body_long.CAPTURES, NAME, CAPTURE)
        probe, audio, _ = body_long.recording(NAME)
        regs = body_long.received(NAME, 22.6, 43.)
    for row in probe['heard']:
        if row['kind'] == Kind.CHIRP and row.get('crc_ok') and row['onset_sample'] < n(43.):
            at = row['onset_sample']
            frame = p4chirprx.decode_packet(audio, fs=FS, start_sample=at,
                                            frequency_offset=-1.3).frame
            assert frame.data.hex() == row['data']
            obs = Observation(Kind.CHIRP, FS, at, 0, at, p4chirp.PACKET_S, -1.3, 0., frame=frame)
            regs.append(RegisteredObservation(obs, Registered.NEW, responds_to=row['responds_to']))
    turn, _ = machine(role='irs', data='long', long_level=3, normal_long=True, breakin='stock',
                      answer_offset=.925, long_answer_offset=3.425, prekey_lead=.025)
    turn.seed_opening([next(e for e in probe['emissions'] if e.get('value') == 38)], [])
    chunks, effects = [], []
    turn.adapter.host = SimpleNamespace(deliver=chunks.append, supervisor=lambda *a: None)
    span = {Kind.CHIRP: 3.28, Kind.BODY: .81, Kind.SHORT: .76}
    tasks = [(r.observation.stream_sample + n(span.get(r.observation.kind, .244)), 'rx', r)
             for r in regs]
    tasks += [(e['audio_start'], 'tx', e) for e in probe['emissions']
              if n(22.6) < e['audio_start'] < n(43.)]
    for at, side, value in sorted(tasks, key=lambda t: t[0]):
        if side == 'rx':
            before = len(b''.join(chunks))
            turn.observe(value, now=at)
            if value.observation.frame is not None:
                effects.append((value.observation, len(b''.join(chunks)) - before,
                                turn.adapter.result))
            continue
        turn.decide(at - turn.lead)
        turn._next = Proposal(Kind.WORD, at, word=value['word'], state=State.IRS_ANSWER)
        turn.keyed()
    return b''.join(chunks), effects


def test_n5tw_c2_chirp_behind_v5_and_v52_repeats_the_body():
    delivered, effects = replay()
    assert delivered == BODY
    rows = [(round(o.stream_sample / FS, 3), o.kind, o.frame.status.byte, size)
            for o, size, _ in effects]
    assert rows == [(23.532, Kind.BODY, 0x00, 31), (24.782, Kind.BODY, 0x00, 0),
                    (32.288, Kind.CHIRP, 0x62, 0), (36.036, Kind.CHIRP, 0x62, 0),
                    (39.783, Kind.CHIRP, 0x62, 0)]
    chirp = effects[2][2]
    assert (chirp.state, chirp.cursor, chirp.expected_counter, chirp.reason) == (
        'matching', 22, 3, None)


def frame(data, status):
    return p4frame.decode_field(p4frame.encode_field(data, p4frame.Status.from_byte(status)),
                                data_bytes=len(data))


def opened(*shorts):
    chunks = []
    host = P4Host(SimpleNamespace(deliver=chunks.append, supervisor=lambda *a: None))
    body = frame(BODY, 0)
    receipt = SourceReceipt(1, (Kind.BODY, FS), (body.status.byte, body.data))
    host.accept(body, receipt_context=ReceiptContext(receipt, Kind.BODY))
    host.candidate(receipt, BODY, 'opening')
    for counter in shorts:
        host.peer_short(counter)
    return host, receipt, chunks


def test_chirp_at_the_last_shorts_counter_matches_the_body_and_its_tail_completes_it():
    host, receipt, chunks = opened(1, 2)
    context = ReceiptContext(receipt, Kind.CHIRP)
    assert host.accept(frame(BODY[:22], 0x62), receipt_context=context) == b''
    assert host.accept(frame(BODY[22:] + b' 120', 0x63), receipt_context=context) == b' 120'
    assert host.last_credit == 31
    assert b''.join(chunks) == BODY + b' 120'


def test_a_body_prefix_at_another_counter_behind_shorts_is_never_delivered():
    host, receipt, chunks = opened(2)
    context = ReceiptContext(receipt, Kind.CHIRP)
    assert host.accept(frame(BODY[:22], 0x61), receipt_context=context) == b''
    assert host.result.duplicate and host.result.replayed_source_bytes == 22
    assert b''.join(chunks) == BODY


def test_a_matched_repeat_ending_early_releases_nothing():
    host, receipt, chunks = opened(1, 2)
    host.accept(frame(BODY[:22], 0x62), receipt_context=ReceiptContext(receipt, Kind.CHIRP))
    host.end_epoch(1, 'our turn')
    assert b''.join(chunks) == BODY


@pytest.mark.parametrize('kind', [Kind.NORMAL, Kind.LONG])
def test_a_packet_restarting_the_body_behind_shorts_delivers_only_its_tail(kind):
    host, receipt, chunks = opened(2)
    long = frame(BODY + b' 120 daily minutes', 0x02)
    assert host.accept(long, counted=True,
                       receipt_context=ReceiptContext(receipt, kind)) == b' 120 daily minutes'
    assert b''.join(chunks) == BODY + b' 120 daily minutes'


def test_without_shorts_an_unarmed_body_prefix_is_new_source():
    host, receipt, chunks = opened()
    assert host.accept(frame(BODY[:22], 0x61),
                       receipt_context=ReceiptContext(receipt, Kind.CHIRP)) == BODY[:22]
    assert b''.join(chunks) == BODY + BODY[:22]
