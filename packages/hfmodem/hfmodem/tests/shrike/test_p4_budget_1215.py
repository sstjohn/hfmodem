# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfhost.recordings import extents
from hfmodem.shrike import onair, p4chirprx, p4frame, p4oracle, p4robustlongtx, p4robustrx
from hfmodem.shrike.p4observation import Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Kind, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as flights
from hfmodem.tests.shrike.test_p4turn import FS, machine

K1535 = 'onair-20261215T153530205361Z-e41cf062-9793-4ff7-b582-d962160e6863'
K1549 = 'onair-20261215T154953449020Z-ee526c05-1c02-4a68-846f-9a63255b16db'
TAIL = b'ZFEA 572 429 0\rF> 62\r'
CYCLE = round(3.750 * FS)


def pending(capture, metadata):
    parts = []
    for name in metadata['segments']:
        stem = Path(name).stem
        held = require_input(capture / f'.{stem}.pending.wav')
        journal = capture / f'.{stem}.pending.extents'
        if not journal.exists():
            journal = capture / f'{stem}.extents'
        j = extents(require_input(journal), held)
        assert j.rate == FS
        raw = held.read_bytes()
        parts += [(first, np.frombuffer(raw, '<i2', count=count,
                   offset=j.payload + 2 * offset)) for first, count, offset in j.runs]
    audio = np.zeros(max(first + len(pcm) for first, pcm in parts), np.float32)
    for first, pcm in parts:
        audio[first:first + len(pcm)] = pcm / 32768.
    return audio


@cache
def recording(name):
    capture = OPERATOR_DATA / 'captures' / name
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    with patch.object(flights, '_lane_tape', pending):
        rx = flights.tape(capture)
        tx = flights.tape(capture, 'submitted-tx.json')
    nonzero = np.flatnonzero(tx)
    runs = np.split(nonzero, np.flatnonzero(np.diff(nonzero) > FS // 100) + 1)
    bursts = [(int(r[0]), int(r[-1] + 1)) for r in runs if r.size]
    return probe, rx, tx, bursts


def long_field(audio, at):
    origin = max(0, at - round(.1 * FS))
    coherence, symbols, _ = p4oracle.placed_despread(
        audio[origin:at + round(3.4 * FS)], FS, (at - origin) / FS, 0, count=373)
    assert symbols is not None and coherence > .95
    decoded = p4robustrx.decode_symbols(symbols, iterations=2)
    assert decoded is not None and decoded.frame is not None and decoded.speedlevel == 2
    h = symbols[decoded.field_start - 20:decoded.field_start]
    scores = {key: abs(np.vdot(ref, h)) / np.sqrt(np.vdot(ref, ref).real * np.vdot(h, h).real)
              for key in (2, 'RQ') for ref in (p4robustlongtx.header_symbols(key),)}
    return decoded.frame, max(scores, key=scores.get)


def chirp_field(audio, at):
    origin = max(0, at - round(.08 * FS))
    x = audio[origin:at + round(3.4 * FS)]
    header = p4chirprx.acquire_header(x, fs=FS, nominal_sample=at - origin)
    assert header is not None and header.score > .99
    decoded = p4chirprx.decode_packet(x, fs=FS, start_sample=header.start_sample)
    assert decoded is not None
    return decoded


@cache
def words(name, start, end):
    probe, audio, _, _ = recording(name)
    hints = sorted((h for h in probe['heard'] if h['kind'] == Kind.WORD
                    and start * FS < h['onset_sample'] < end * FS), key=lambda h: h['onset_sample'])
    result = []
    for h in hints:
        at = h['onset_sample']
        if result and abs(at - result[-1].stream_sample) < FS // 10:
            continue
        origin = max(0, at - round(.08 * FS))
        obs = p4oracle.word_at(audio[origin:at + round(.84 * FS)], FS, origin,
            (at - origin) / FS, cfo_hz=h.get('cfo_hz') or 0, slack_s=.035,
            whole=True, expected_words=('X27', 'V27', 'T27', 'U27', 'Y27', 'Z27', 'W27'),
            reacquire=True)
        assert obs is not None and obs.word == h['word'] and obs.score > .85
        assert not obs.provisional and not obs.weak
        result.append(obs)
    return result


def answer(m, obs):
    now = obs.stream_sample + round(.250 * FS)
    m.observe(RegisteredObservation(obs, Registered.NEW, responds_to=m.last.stream_sample), now=now)
    m.silence(now)
    packet = m.decide(now)
    assert packet is not None
    assert packet.stream_sample == m.last.stream_sample + CYCLE
    return m.keyed()


def sender(name, first, heard):
    probe, _, tx, bursts = recording(name)
    emission = next(e for e in probe['emissions'] if abs(e['audio_start']/FS - first) < .01)
    onset, _ = min(bursts, key=lambda b: abs(b[0] - emission['audio_start']))
    field, header = long_field(tx, onset)
    assert header == 2
    source = field.data.rstrip(b'\x1e')
    m, arq = machine(data='long', long_level=2, breakin='stock',
                     answer_offset=.925, long_answer_offset=3.425)
    arq.on_host_data(source)
    m._first_data = False
    m.counter = field.status.counter
    m._heard = heard
    m._data(emission['audio_start'])
    packet = m.keyed()
    assert packet.payload == source and packet.status == field.status.byte
    return m, arq


def exhausted_1535():
    m, arq = sender(K1535, 141.294458, 'V27')
    for obs in words(K1535, 144, 239):
        assert obs.word == 'V27'
        packet = answer(m, obs)
        repeats, budget = m.retry_budget()
        assert 0 <= repeats < budget and m.repeats < budget
        assert packet.status == 0x40 and packet.payload == TAIL
        assert m.counter == 0 and arq.tx_acked_bytes == 0
        assert m.outbox.inflight == TAIL and m.close_context is None
    # Class B, FAILDOWN, rows 7/11, rule 4 / k0029:
    # three per form and thirty at chirp replace the untaped twelve-copy
    # guess; the floor continuation extends beyond K4MSU 15:35Z's tape.
    while m.data_repeats < 29:
        answer(m, replace(obs, stream_sample=m.last.stream_sample + round(3.425 * FS)))
    return m, arq


def test_k4msu_1535_submitted_and_received_c0_forms_preserve_the_exact_field():
    # Rows 7/43, K4MSU 15:35Z: both forms offer the same final source bytes.
    probe, rx, tx, bursts = recording(K1535)
    selected = [e for e in probe['emissions'] if e.get('kind') in (Kind.LONG, Kind.CHIRP)
                and e['audio_start'] > 141 * FS]
    assert len(selected) == 26
    for i, emission in enumerate(selected):
        nominal = emission['audio_start']
        submitted, end = min(bursts, key=lambda b: abs(b[0] - nominal))
        for audio, at in ((tx, submitted), (rx, nominal)):
            if i < 12:
                field, header = long_field(audio, at)
                assert header == (2 if i == 0 else 'RQ')
                assert field.data == TAIL.ljust(40, b'\x1e') and field.crc == 0x25DF
            else:
                decoded = chirp_field(audio, at)
                field = decoded.frame
                assert decoded.marker == (8 if i == 12 else 9)
                assert decoded.rank0_upper == bool((i - 12) % 2)
                assert field.data == TAIL + b'\x1e' and field.crc == 0xA5A3
            assert field.status.byte == 0x40 and field.status.counter == 0
            assert p4frame.decode_field(p4frame.encode_field(field.data, field.status),
                                       data_bytes=len(field.data)) == field
        assert (end - submitted)/FS == pytest.approx(3.282125 if i < 12 else 3.3075, abs=.0001)
        if i:
            assert nominal - selected[i - 1]['audio_start'] == CYCLE


def test_k4msu_1535_descends_after_three_and_exhausts_thirty_at_the_floor():
    # Class B, FAILDOWN, rows 7/11 and k0029:
    # the former twelve-copy budget and its deadline were untaped policy.
    m, _ = exhausted_1535()
    held = m.exhausted_hold
    assert held is not None and held.word == m._heard == 'V27'
    assert (held.packet.kind, held.packet.status, held.packet.payload) == (Kind.CHIRP, 0x40, TAIL)
    assert held.at == round(261.2944583333333 * FS)
    assert m.retry_budget() == (29, 30)
    events = [e for e in m.link_events if e['event'] == 'exhausted-hold']
    assert len(events) == 1 and events[0]['at'] == held.at
    end = len(recording(K1535)[1])
    m.silence(end)
    assert m.state == State.ISS_DATA and m.exhausted_hold is held
    assert m.reason is None and m.close_context is None


def fill_1549():
    # Rows 6/7: T27 74.108 repeats; X27 77.859 takes c0 exactly once.
    m, arq = sender(K1549, 70.689625, 'T27')
    source = m.outbox.inflight
    observed = words(K1549, 74, 108)
    assert [o.word for o in observed] == ['T27'] + ['X27'] * 9
    for i, obs in enumerate(observed):
        packet = answer(m, obs)
        assert arq.tx_acked_bytes == (0 if i == 0 else len(source))
        # Class B, rows 7/11, rule 4 / k0029:
        # K4MSU 15:49Z's empty c1 keeps its bytes/counter through descent.
        assert (packet.kind, packet.level) == ((Kind.LONG, 2) if i < 4 else (Kind.CHIRP, None))
        assert packet.status == (0x40 if i == 0 else 0x41)
        assert packet.payload == (source if i == 0 else b'')
        assert (packet.purpose == 'fill') == (i > 0)
        assert m.retry_budget()[0] < 12 and m.close_context is None
    return m, arq


def test_k4msu_1549_changed_x27_commits_once_and_unchanged_x27_holds_fill():
    fill_1549()


def test_k4msu_1549_fill_policy_continuation_cannot_renew_the_budget():
    m, arq = fill_1549()
    committed = arq.tx_acked_bytes
    obs = words(K1549, 104, 108)[-1]
    # Class B, FAILDOWN, rows 7/11 / k0029: the
    # untaped twelve-copy guess becomes three per form, thirty at the floor;
    # this continuation extends beyond K4MSU 15:49Z's interrupted ninth fill.
    for _ in range(30):
        packet = answer(m, replace(obs, stream_sample=m.last.stream_sample + round(3.425 * FS)))
        assert packet.status == 0x41 and packet.payload == b'' and packet.purpose == 'fill'
        assert m.counter == 1 and arq.tx_acked_bytes == committed
        assert m.retry_budget()[0] < m.retry_budget()[1]
        assert m.repeats < m.retry_budget()[1] and m.close_context is None
    assert m.exhausted_hold is not None and m.exhausted_hold.word == 'X27'
    assert m.last.kind == Kind.CHIRP and m.retry_budget() == (29, 30)
    assert len([e for e in m.link_events if e['event'] == 'step-down']) == 1
    assert len([e for e in m.link_events if e['event'] == 'exhausted-hold']) == 1


def test_same_t27_keys_the_long_twice_then_holds_its_prefix_at_the_chirp():
    # Row 7/rule 3: K4MSU 15:49Z's repeated T27 does not ask another form up.
    # Stock keys a form twice before lowering it at its counter (S2
    # 67.460-74.960, S3 1.850-4.350, camp seg-0029); the chirp is the floor.
    m, arq = sender(K1549, 70.689625, 'T27')
    obs = words(K1549, 74, 75)[0]
    source = m.outbox.inflight
    for i in range(35):
        packet = answer(m, replace(obs, stream_sample=m.last.stream_sample + round(3.425 * FS)))
        assert (packet.kind, packet.level, packet.status, packet.payload) == (
            (Kind.LONG, 2, 0x40, source) if i == 0 else (Kind.CHIRP, None, 0x00, source[:22]))
        assert m.retry_budget()[0] < 30 and arq.tx_acked_bytes == 0
    assert m.close_context is None


def test_exhausted_hold_changed_word_commits_once_and_twenty_second_silence_uses_existing_end():
    m, arq = exhausted_1535()
    # Rule 3 control: the earlier taped X27 is a changed answer to held V27.
    obs = words(K1535, 129, 130)[0]
    packet = answer(m, replace(obs, stream_sample=m.last.stream_sample + round(3.425 * FS)))
    assert arq.tx_acked_bytes == len(TAIL) and m.counter == 1
    assert m.exhausted_hold is None and packet.status == 0x41
    again = answer(m, replace(obs, stream_sample=m.last.stream_sample + round(3.425 * FS)))
    assert again.status == 0x41 and arq.tx_acked_bytes == len(TAIL)

    m, arq = exhausted_1535()
    receiver = SimpleNamespace(live_onsets=[], live_events=[])
    boundary = m._peer_emission_at + 20 * FS
    # Audit #6-8 / QUIET: the stock sixteen no-decode cycles bind even
    # before the old twenty-second recent-carrier exemption expires.
    assert m.peer_recent(boundary - 1)
    assert not onair._p4_peer_silent(m, receiver, 15, boundary - 1)
    assert onair._p4_peer_silent(m, receiver, 16, boundary - 1)
    assert not onair._p4_peer_silent(m, receiver, 15, boundary)
    assert onair._p4_peer_silent(m, receiver, 16, boundary)
    m._next = None
    m._repeat(boundary)
    # Class B / row 2, K4MSU 15:35Z and standing rule: the former
    # post-budget 0x20 was unbacked policy; link loss belongs to the cycle gate.
    assert (m._next.kind, m._next.status, m._next.payload, m._next.state) == (
        Kind.CHIRP, 0x40, TAIL, State.ISS_DATA)
    assert m.exhausted_hold is not None and m.close_context is None
    assert m.outbox.inflight == TAIL
    assert arq.tx_acked_bytes == 0


def test_exhausted_hold_yields_to_the_recorded_request_and_body():
    # Rows 22/43: a captured Y27 request/body takes an offering packet.
    m, arq = exhausted_1535()
    probe, _, audio, bursts = recording(K1549)
    emission = next(e for e in probe['emissions'] if e.get('kind') == Kind.BODY
                    and 41 * FS < e['audio_start'] < 42 * FS)
    onset, _ = min(bursts, key=lambda b: abs(b[0] - emission['audio_start']))
    origin = onset - round(.08 * FS)
    x = audio[origin:onset + round(.86 * FS)]
    head = p4oracle.word_at(x, FS, origin, (onset - origin) / FS,
                            cfo_hz=0., whole=True, expected_words=('Y27',), reacquire=True)
    assert head is not None and head.word == 'Y27' and head.score > .99
    field = p4oracle.body_after(x, FS, origin, head)
    assert field is not None and field.status.byte == 0x40 and field.data == b'\x1e' * 31
    assert field.crc == 0x62E8
    at = m.last.stream_sample + round(3.425 * FS)
    request = replace(head, stream_sample=at, origin=at, first_chip=at, after=at, extent_s=.8)
    m.observe(RegisteredObservation(request, Registered.NEW, responds_to=m.last.stream_sample),
              now=at + round(.25 * FS))
    assert m.exhausted_hold is None
    body = replace(request, kind=Kind.BODY, word=None, frame=field, duration_s=.8)
    reg = RegisteredObservation(body, Registered.ENRICHED, responds_to=m.last.stream_sample)
    m.observe(reg, now=at + round(.81 * FS))
    assert m.exhausted_hold is None and arq.tx_acked_bytes == len(TAIL)
    following = m.decide(at + round(.925 * FS) - m.lead)
    assert following is not None and following.stream_sample == at + round(.925 * FS)
    m.keyed()
    assert m.state in (State.IRS_ANSWER, State.ISS_GRANT) and m.close_context is None
    m.observe(replace(reg, outcome=Registered.DUPLICATE), now=at + FS)
    assert arq.tx_acked_bytes == len(TAIL)
