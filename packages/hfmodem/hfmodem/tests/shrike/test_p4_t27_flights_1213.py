# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recorded answer slots replayed from the packet they answered on air."""

from dataclasses import replace
import json

import pytest

from hfmodem.shrike import p4oracle
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4turn import FS, machine

VE3KPG = 'onair-20261213T150519058503Z-a4166fce-9ab2-40a8-863f-d982a12d39ea'
WS8EOC = 'onair-20261213T152101562247Z-93c326b7-ad6b-47c2-8297-0515560da9bf-recovered'
PROPOSAL = (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 79104399\r'
            b'; WS8EOC DE W9SSJ (EN63BC)\rFC EM NUU7C42KJ61D 575 427 0\rF> B2\r')


def recorded_words(capture, onsets, names):
    audio = tape(OPERATOR_DATA / 'captures' / capture)
    for onset, name in zip(onsets, names):
        origin = round((onset - .08) * FS)
        obs = p4oracle.word_at(audio[origin:round((onset + .85) * FS)], FS,
            origin, onset - origin / FS, cfo_hz=-1., slack_s=.035,
            whole=True, expected_words=('X27', 'V27', 'T27', 'U27', 'Y27', 'Z27', 'W27'),
            reacquire=True)
        assert obs is not None and obs.word == name
        assert not obs.provisional and not obs.weak and obs.score > .90
        yield obs


def heard(m, obs, partial):
    target = m.last
    before = m.outbox.arq.tx_acked_bytes
    if partial:
        head = replace(obs, provisional=True, placed=True, symbols_read=20)
        m.observe(RegisteredObservation(head, Registered.NEW, responds_to=target.stream_sample),
                  now=obs.stream_sample + round(.215 * FS))
        if m._next is None:
            m.silence(m._own_slot() - m.lead)
        following = m.keyed()
        assert m.outbox.arq.tx_acked_bytes == before
        m.observe(RegisteredObservation(obs, Registered.CONFIRMED, replaced=head,
                  answered=following.stream_sample, responds_to=target.stream_sample),
                  now=following.stream_sample + round(.020 * FS))
    else:
        m.observe(RegisteredObservation(obs, Registered.NEW, responds_to=target.stream_sample),
                  now=obs.stream_sample + round(.250 * FS))
        if m._next is None:
            m.silence(m._own_slot() - m.lead)
        following = m.keyed()
    return following


@pytest.mark.parametrize('partial', [False, True])
def test_ve3kpg_1505_t27_to_the_body_never_keys_a_robust_rung_or_chirp(partial):
    # Class B, row 15 / rule 4: no SCS sender tape covers body T27. Taped
    # T27 to a short-class packet draws the next short form up (k0003
    # 1486.810 -> 1488.061, S2 4.362 -> 5.610): S1 88.680's SL6 short above
    # row 13's SL5. VE3KPG-40 12-17 15:36Z and 12-18 16:42Z never read the
    # long. Later taped words answer the flown rungs, not the SL6 short.
    capture = OPERATOR_DATA / 'captures' / VE3KPG
    recorded = json.loads(require_input(capture / 'p4-probe.json').read_text())
    first = next(e for e in recorded['emissions'] if 64.9 < e['audio_start'] / FS < 65)
    rest = next(e for e in recorded['emissions']
                if e.get('kind') == Kind.CHIRP and e['audio_start'] > first['audio_start'])
    source = bytes.fromhex(first['payload']) + bytes.fromhex(rest['payload'])
    assert len(source) == 53
    m, arq = machine(data='long', normal_long=True, breakin='stock',
                     answer_offset=.925, long_answer_offset=3.425)
    arq.on_host_data(source)
    m._heard = 'V27'
    m._data(first['audio_start'], kind=Kind.BODY)
    packet = m.keyed()
    assert (packet.kind, packet.status, packet.payload) == (Kind.BODY, 0, source[:31])
    words = list(recorded_words(VE3KPG,
        (65.862, 67.112, 68.362, 69.612, 70.862, 72.112), ('T27',) * 6))
    assert len(words) == 6
    obs = words[0]
    previous = packet
    packet = heard(m, obs, partial)
    assert (packet.kind, packet.level, packet.status, packet.payload, packet.repeat) == (
        Kind.NORMAL, 6, 0x41, source[31:], False)
    assert packet.stream_sample == previous.stream_sample + round(1.25 * FS)
    assert arq.tx_acked_bytes == 31 and m.outbox.inflight == source[31:]
    assert all(p.kind in (Kind.BODY, Kind.NORMAL) for p in m._emissions.values())


@pytest.mark.parametrize('partial', [False, True])
def test_ws8eoc_1521_trial_rejection_inference_retains_c3_source(partial):
    # Class B, S2 63-86 provenance: the former changed-V take was our
    # guess. Saved X -> T -> T -> V rejects the trial. Chirp -> SL2
    # and this gateway flight's trial interpretation are inference.
    m, arq = machine(data='chirp', breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    arq.on_host_data(PROPOSAL)
    m._first_data = False
    m._heard = 'U27'
    m.counter = 1
    m._data(round(31.93902083333333 * FS))
    packet = m.keyed()
    committed = b''
    deltas = []
    for i, obs in enumerate(recorded_words(WS8EOC,
            (35.358, 39.108, 42.858, 46.608, 50.358),
            ('X27', 'T27', 'T27', 'V27', 'X27'))):
        target = packet
        before = arq.tx_acked_bytes
        packet = heard(m, obs, partial)
        delta = arq.tx_acked_bytes - before
        assert delta == (len(target.payload) if i in (0, 1, 4) else 0)
        if delta:
            committed += target.payload
        deltas.append(delta)
        assert committed == PROPOSAL[:arq.tx_acked_bytes]
        assert packet.stream_sample == target.stream_sample + round(3.75 * FS)
        if i == 1:
            assert (packet.kind, packet.level, packet.status, packet.payload, packet.repeat) == (
                Kind.LONG, 2, 0x63, PROPOSAL[44:84], False)
        if i == 2:
            assert (packet.kind, packet.level, packet.status, packet.payload, packet.repeat) == (
                Kind.LONG, 2, target.status, target.payload, True)
        if i == 3:
            assert (packet.kind, packet.status, packet.payload, packet.repeat) == (
                Kind.CHIRP, 0x63, PROPOSAL[44:66], False)
            assert m.counter == 3
    assert deltas == [22, 22, 0, 0, 22]
    assert committed == PROPOSAL[:66] and arq.tx_acked_bytes == 66
    assert packet.kind == Kind.CHIRP and packet.payload == PROPOSAL[66:88]
    assert packet.status & 3 == m.counter == 0


@pytest.mark.parametrize('partial', [False, True])
def test_k4msu_1617_trial_rejection_inference_retains_c3_source(partial):
    # Class B, S2 63-86 provenance: the former changed-V credit was our
    # guess. T27 takes c2; held T repeats c3; opposite V rejects c3.
    # Applying the trial rule to this chirp -> SL2 flight is inference.
    capture = 'onair-20261213T161750902300Z-c0b01377-047b-4bd6-b725-10f8f56a59de'
    recorded = json.loads(require_input(OPERATOR_DATA / 'captures' / capture / 'p4-probe.json').read_text())
    fields = [bytes.fromhex(e['payload']) for e in recorded['emissions'] if e.get('payload')]
    source = b''.join(field for i, field in enumerate(fields) if not i or field != fields[i-1])
    assert source == (b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 49438922\r'
                      b'; K4MSU DE W9SSJ (EN63BC)\rFC EM 4TCHXBYPUH5X 572 427 0\rF> 4D\r')
    m, arq = machine(data='chirp', breakin='stock', answer_offset=.925, long_answer_offset=3.425)
    arq.on_host_data(source)
    m._first_data = False
    m._heard = 'U27'
    m.counter = 1
    m._data(3273103)
    packet = m.keyed()
    committed = b''
    for i, obs in enumerate(recorded_words(capture,
            (71.610, 75.360, 79.110, 82.860), ('X27', 'T27', 'T27', 'V27'))):
        target, before = packet, arq.tx_acked_bytes
        packet = heard(m, obs, partial)
        delta = arq.tx_acked_bytes - before
        assert delta == (len(target.payload) if i in (0, 1) else 0)
        if delta:
            committed += target.payload
        assert committed == source[:arq.tx_acked_bytes]
        assert packet.stream_sample == target.stream_sample + round(3.75 * FS)
        if i == 1:
            assert (packet.kind, packet.level, packet.status, packet.payload, packet.repeat) == (
                Kind.LONG, 2, 0x63, source[44:84], False)
        if i == 2:
            assert (packet.kind, packet.level, packet.status, packet.payload, packet.repeat) == (
                Kind.LONG, 2, target.status, target.payload, True)
        if i == 3:
            assert (packet.kind, packet.status, packet.payload, packet.repeat) == (
                Kind.CHIRP, 0x63, source[44:66], False)
            assert m.counter == 3
    assert committed == source[:44] and arq.tx_acked_bytes == 44
    assert m.outbox.inflight + bytes(arq._outbuf) == source[44:]
