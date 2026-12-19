# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""ISS-ACK-RULE: 0117/0127 repeated X27, 0058 seed, and counted packet form."""
import json

import numpy as np
import pytest

from hfmodem.shrike import onair, p4shorttx, p4words
from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import CYCLE as CYCLES, P4Turn, State
from hfmodem.tests.shrike.test_p4turn import FS, machine, word
from hfmodem.tests.shrike.test_p4_data_turn_0930 import CYCLE, T, receive, sending
from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
from hfmodem.tests.shrike.test_p4_breakin_v27_0929 import GRID
from hfmodem.tests.evidence import CAPTURES


@pytest.mark.parametrize('heard', [None, 'X27', 'V27'])
def test_iss_word_different_from_the_last_heard_takes_the_packet(heard):
    # k0003 1526.161 V27 then 1527.411 X27 to v13; S2 37.460 W27 and 63.720 T27
    # take SF8 packets.
    for counter in range(4):
        for name in ('X27', 'V27', 'T27', 'W27', 'U27', 'Z27', 'Y27'):
            m, a = machine(data='body')
            a.on_host_data(b'packet')
            m.counter = counter
            m._first_data = False   # V27 acks a turn's first body (test_p4_ack_rule_1121)
            m._data(0)
            m.keyed()
            m._heard = heard
            m.observe(word(name, T, responds_to=0), now=T+12000)
            accepted = name in ('X27', 'V27', 'T27', 'W27') and name != heard
            assert a._buffer_raw == (0 if accepted else 6), (counter, name)
            if name == 'Z27':
                # A refused normal short goes again behind the short one
                # counter past it: v8 behind c1 (S1 93.350).
                assert (m._next.value, m.outbox.inflight) == (8 + (1 - counter) % 4, b'')
                continue
            assert m.counter == (counter+accepted) % 4, (counter, name)
            assert m.outbox.inflight == (b'' if accepted else b'packet')


def test_0058_v27_to_the_first_body_delivers_counter_zero():
    # Re-anchored 11-21: V27 to a turn's first body is the ack, as stock k0003
    # 1460.934 (test_p4_ack_rule_1121).
    m, a = sending(b'proposal'*15)
    original = a._buffer_raw
    first = m.last
    m.observe(word('V27', first.stream_sample+T, responds_to=first.stream_sample),
              now=first.stream_sample+T+12000)
    assert m.counter == 1 and a._buffer_raw < original
    p = m.decide(first.stream_sample+CYCLE-m.lead)
    assert p is None or p.payload != first.payload


def test_0058_v27_seed_never_delivers_a_later_packet():
    m, a = sending(b'proposal'*15)
    m._first_data = False
    m._heard = 'V27'
    original = a._buffer_raw
    first = m.last
    # Class B, row 16 B1 22:35.217 and FAILDOWN (41930659e, 0b56f8fc8):
    # unchanged V27 is still a keying peer, but three BODY copies spend
    # the form (v53 A/B, then chirp c1), never the source.
    forms = [(Kind.BODY, None, 'A')]*2 + [(Kind.SHORT, 53, 'A'), (Kind.SHORT, 53, 'B')]
    for kind, value, header in forms + [(Kind.CHIRP, None, 'A')]*36:
        last = m.last
        m.observe(word('V27', last.stream_sample+T, responds_to=last.stream_sample),
                  now=last.stream_sample+T+12000)
        assert a._buffer_raw == original and a.tx_acked_bytes == 0
        assert m.state != State.ISS_HOLD
        due = last.stream_sample+round(CYCLES[last.kind]*FS)
        p = m.decide(due-m.lead)
        assert (p.kind, p.value, p.header, p.stream_sample) == (kind, value, header, due)
        if kind == Kind.BODY:
            assert (p.payload, p.status, p.state) == (first.payload, 0, State.ISS_DATA)
        elif kind == Kind.CHIRP:
            assert (p.payload, p.status & 3, p.state) == (first.payload[:22], 1, State.ISS_DATA)
        m.keyed()
    # Class B / standing rule, N5TW 21:17Z (27e2193dd): sixteen silent
    # cycles no longer close; the chirp stays owed on its own slot.
    for i in range(16):
        due = m.last.stream_sample+round(3.75*FS)
        m.silence(due-m.lead)
        p = m.decide(due-m.lead)
        assert p is not None and p.stream_sample == due
        assert a._buffer_raw == original and a.tx_acked_bytes == 0
        assert (p.kind, p.payload, p.state) == (Kind.CHIRP, first.payload[:22], State.ISS_DATA)
        m.keyed()
    assert m.close_context is None


def test_two_z27_refusals_keep_the_configured_body_without_committing():
    # Class B / row 16 B1 22:35.217 -> Z27 -> v53 -> chirp c1:
    # the old BODY-only retention was our policy. Refusal spends no source.
    m, a = sending()
    body = m.last
    refusal = word('Z27', body.stream_sample+T, responds_to=body.stream_sample)
    m.observe(refusal, now=body.stream_sample+T+12000)
    p = m._next
    assert (p.kind, p.value, p.header, p.stream_sample) == (
        Kind.SHORT, 53, 'A', body.stream_sample+CYCLE)
    m.observe(word('Z27', body.stream_sample+T, responds_to=body.stream_sample,
                   outcome=Registered.DUPLICATE))
    assert m._next is p
    assert a._buffer_raw == 6 and a.tx_acked_bytes == 0
    assert (m.outbox.inflight or b'')+bytes(a._outbuf) == b'F> 3B\r'
    for header in ('B', None):
        previous = m.keyed()
        m.observe(word('Z27', previous.stream_sample+T, responds_to=previous.stream_sample),
                  now=previous.stream_sample+T+12000)
        p = m.decide(previous.stream_sample+CYCLE-m.lead)
        if header is not None:
            assert (p.kind, p.value, p.header) == (Kind.SHORT, 53, header)
        else:
            assert (p.kind, p.status & 3, p.payload) == (Kind.CHIRP, 1, b'F> 3B\r')
        assert a._buffer_raw == 6 and a.tx_acked_bytes == 0
        assert (m.outbox.inflight or b'')+bytes(a._outbuf) == b'F> 3B\r'
        assert m.close_context is None


@pytest.mark.parametrize('answered', [False, True])
def test_late_repeated_word_never_commits(answered):
    m, a = sending()
    m._first_data = False   # V27 acks a turn's first body (test_p4_ack_rule_1121)
    m._heard = 'V27'
    early = word('V27', T, partial=True, responds_to=0)
    m.observe(early)
    if answered:
        m.silence(CYCLE-m.lead)
        if m._next is not None:
            m.keyed()
    m.observe(word('V27', T, outcome=Registered.CONFIRMED, replaced=early.observation,
                   answered=CYCLE if answered else None, responds_to=0), now=CYCLE+100)
    assert m.counter == 0 and a._buffer_raw == 6 and m.outbox.inflight == b'F> 3B\r'


def test_body_then_normals_wrap_counter_and_restart_next_turn():
    m, a = sending(bytes(range(32, 122))*3)
    sent = []
    for i in range(6):
        p = m.last
        sent.append(p)
        assert p.kind == (Kind.BODY if i == 0 else Kind.NORMAL)
        assert p.status == i % 4
        assert len(p.payload) == (31 if i == 0 else 40)
        m.observe(word('V27' if i & 1 else 'X27', p.stream_sample+T,
                       responds_to=p.stream_sample), now=p.stream_sample+T+12000)
        m.keyed()
    # A checked empty reply takes the peer's turn; later grant starts ours at 0.
    p = receive(m, m.last.stream_sample+T, responds_to=m.last.stream_sample)
    assert p.state == State.ISS_GRANT
    m.keyed()
    receive(m, p.stream_sample+T, b'FS Y\r')
    m.keyed()
    a.on_host_data(b'next turn')
    m._body(m.last.stream_sample+CYCLE, 0x40, State.IRS_BREAKIN)
    request = m.keyed()
    p = receive(m, request.stream_sample+T, responds_to=request.stream_sample)
    assert (p.kind, p.status) == (Kind.BODY, 0)


@pytest.mark.parametrize('arm', ['0117', '0127'])
def test_recorded_x27_repeat_through_real_iss_data_driver(monkeypatch, arm):
    capture = CAPTURES/f'onair-0930-{arm}'
    if not (capture/'stream.flac').exists():
        pytest.skip(f'local {arm} recording absent')
    probe = json.loads((capture/'p4-probe.json').read_text())
    recorded = onair.session.load_wav(str(capture/'stream.flac'), FS)
    bodies = [e for e in probe['emissions'] if e.get('payload')]
    first = bodies[0]['audio_start']
    request = next(e['audio_start'] for e in probe['emissions'] if e.get('status') == 0x40)
    # Keep the grant, both X27s and first Z27; answer the c1 retry at +3 cycles
    # with a scripted V27, so the continuation must finally send counter 2.
    cutoff = first+3*CYCLE
    audio = np.zeros(first+7*CYCLE)
    audio[:cutoff] = recorded[:cutoff]
    for e in probe['emissions']:
        audio[e['audio_start']:min(e['audio_end'], len(audio))] = 0
    stream = Stream(audio)
    stream.pos = request+38286
    tx = Tx(stream)
    tx.settle = .044
    tx.p4_probe.emissions.clear()
    tx.p4_probe.handoff_audio = stream.pos-FS, audio[stream.pos-FS:stream.pos].copy()
    tx.p4_link_options.p4_data = 'body'

    tx.p4_link_options.p4_link_timeout = 9
    tx.p4_link_host.arq.on_host_data(b''.join(bytes.fromhex(e['payload']) for e in bodies[:3])+b'end'*30)
    rx = tx.sessrx.p4
    # The old seed was the recorded X27's absolute word reference.
    rx.cfo_hz = 4.-p4words.CARRIER_HZ['X27']
    init = P4Turn.__init__
    def begin(turn, *args, **kw):
        init(turn, *args, **{**kw, 'role': 'irs'})
        turn._body(request, 0x40, State.IRS_BREAKIN)
        turn.keyed()
        rx.note_emission(Emission(Kind.BODY, Role.ISS, request, 38286/FS))
    monkeypatch.setattr(P4Turn, '__init__', begin)
    transmit = tx._tx
    waves, sent, shorts = [], [], []
    def transmit_audio(wave, label):
        waves.append(wave.copy())
        transmit(wave, label)
        stream.pos = tx.tx_end
    tx._tx = transmit_audio
    keyed = P4Turn.keyed
    def peer(turn, at=None):
        prev = turn.last
        p = keyed(turn, at)
        if p.payload:
            sent.append(p)
            if p.kind == Kind.NORMAL:
                # Stock keys header B on every copy after a packet's first.
                again = prev is not None and prev.kind == Kind.NORMAL and prev.status == p.status
                np.testing.assert_array_equal(waves[-1], p4shorttx.short_packet(p.payload, p.status, header="B" if again else "A"))
        elif p.kind == Kind.SHORT:
            shorts.append(p)
        return p
    monkeypatch.setattr(P4Turn, 'keyed', peer)
    onair._run_p4_link(tx, stream, GRID)
    assert [(p.kind, p.status) for p in sent] == [(Kind.BODY, 0), (Kind.NORMAL, 1), (Kind.NORMAL, 1)]
    assert sent[1].payload == sent[2].payload
    # The gateway's third word is Z27. A stock sender does not key the short a
    # third time: VE3KPG went on to v8 in its next slot (S1 93.350).
    assert shorts[0].value == 8 and abs(shorts[0].stream_sample-(first+3*CYCLE)) < FS//1000
    assert [p.stream_sample-sent[0].stream_sample for p in sent+shorts[:1]] == [i*CYCLE for i in range(4)]


def replay_data_turn(monkeypatch, arm, counter, index):
    capture = CAPTURES/f'onair-0930-{arm}'
    if not (capture/'stream.flac').exists():
        pytest.skip(f'local {arm} recording absent')
    probe = json.loads((capture/'p4-probe.json').read_text())
    audio = onair.session.load_wav(str(capture/'stream.flac'), FS)
    field = [e for e in probe['emissions'] if e.get('payload')][index]
    start = field['audio_start']
    payload = bytes.fromhex(field['payload'])
    for e in probe['emissions']:
        audio[e['audio_start']:e['audio_end']] = 0
    stream = Stream(audio)
    stream.pos = start+38286
    tx = Tx(stream)
    tx.settle = .044
    tx.p4_probe.emissions.clear()
    tx.p4_probe.handoff_audio = stream.pos-FS, audio[stream.pos-FS:stream.pos].copy()
    tx.p4_link_options.p4_data = 'body'

    tx.p4_link_options.p4_link_timeout = 15
    tx.p4_link_host.arq.on_host_data(payload)
    rx = tx.sessrx.p4
    rx.cfo_hz = 4.
    init, keyed = P4Turn.__init__, P4Turn.keyed
    turns, sent = [], []
    def begin(turn, *args, **kw):
        init(turn, *args, **kw)
        turns.append(turn)
        turn.counter = counter
        turn._data(start)
        turn.keyed()
        rx.note_emission(Emission(Kind.BODY, Role.ISS, start, 38286/FS))
    monkeypatch.setattr(P4Turn, '__init__', begin)
    def track(turn, at=None):
        p = keyed(turn, at)
        sent.append(p)
        return p
    monkeypatch.setattr(P4Turn, 'keyed', track)
    transmit = tx._tx
    def transmit_audio(wave, label):
        transmit(wave, label)
        stream.pos = tx.tx_end
    tx._tx = transmit_audio
    onair._run_p4_link(tx, stream, GRID)
    return turns[0], tx, sent, payload


def test_0058_v27_to_the_recorded_first_body_settles_it_once(monkeypatch):
    # Re-anchored 11-21 (test_p4_ack_rule_1121): the gateway's V27 at 39.095
    # acks c0, where the old rule resent it eight times and closed unsettled.
    m, tx, sent, payload = replay_data_turn(monkeypatch, '0058', 0, 0)
    assert [p.payload for p in sent if p.payload] == [payload]
    assert tx.p4_link_host.arq._buffer_raw == 0
    after = sent[1]
    assert (after.kind, after.state, after.status) == (Kind.NORMAL, State.ISS_HOLD, 1)
    # Standing rule (27e2193dd): with no application end there is no close;
    # the drained sender hands the turn back and holds it to the replay's end.
    assert not any(p.state == State.ISS_CLOSE for p in sent)
    assert (sent[2].kind, sent[2].state, sent[2].status) == (Kind.BODY, State.ISS_HANDBACK, 0x40)
    assert m.state == State.DOWN and m.reason == 'session ceiling'
    assert sum(r.get('word') == 'V27' and not r['provisional'] for r in tx.p4_probe.heard) >= 2


@pytest.mark.parametrize('arm,counter,index,reply', [('0117', 2, 2, 'Z27')])
def test_recorded_refusals_keep_data_owned_without_settlement(monkeypatch, arm, counter, index, reply):
    # Class B / row 16 B1 22:35.217 -> Z27 -> v53 -> chirp c1:
    # this c2 BODY refusal advances only the announcing counter to c3;
    # the old nine-copy BODY policy had no stock authority.
    m, tx, sent, payload = replay_data_turn(monkeypatch, arm, counter, index)
    start = sent[0].stream_sample
    assert m.counter == (counter+1) % 4
    assert tx.p4_link_host.arq._buffer_raw == len(payload)
    assert tx.p4_link_host.arq.tx_acked_bytes == 0
    assert (m.outbox.inflight or b'')+bytes(tx.p4_link_host.arq._outbuf) == payload
    assert (sent[0].kind, sent[0].status, sent[0].payload) == (Kind.BODY, counter, payload)
    assert [(p.kind, p.value, p.header) for p in sent[1:3]] == [
        (Kind.SHORT, 55, 'A'), (Kind.SHORT, 55, 'B')]
    assert len(sent) == 5
    assert all(p.kind == Kind.CHIRP and p.status & 3 == (counter+1) % 4
               and p.payload == payload[:22] for p in sent[3:])
    # Keyed shorts retain their nominal keys; the omitted 46 samples
    # leave a +60242 first-chirp transition, then exact 180000 samples.
    assert [p.stream_sample-start for p in sent] == [
        0, CYCLE, 2*CYCLE, 3*CYCLE+242, 6*CYCLE+242]
    assert not any(p.state == State.ISS_HOLD for p in sent)
    assert sum(r.get('word') == reply and not r['provisional'] for r in tx.p4_probe.heard) >= 2
    assert m.close_context is None and m.reason == 'capture ended'


@pytest.mark.parametrize('speculative', [False, True])
def test_deferred_iss_data_ack_resolution_requires_a_changed_word(speculative):
    m, a = machine(data='long')
    a.on_host_data(b'packet')
    m._first_data = False   # V27 acks a turn's first body (test_p4_ack_rule_1121)
    m._heard = 'V27'
    m._data(0, State.ISS_DATA_ACK, Kind.BODY)
    m.keyed()
    early = word('X27' if speculative else 'V27', T, partial=True, responds_to=0)
    m.observe(early)
    if speculative:
        m.keyed()
    m.observe(word('V27', T, outcome=Registered.CONTRADICTED,
                   replaced=early.observation, answered=CYCLE, responds_to=0), now=CYCLE+100)
    assert m.counter == 0 and a._buffer_raw == 6 and m.outbox.inflight == b'packet'


def test_hold_seed_and_wrong_parity_idle_do_not_advance():
    m, _ = sending()
    m.observe(word('X27', T, responds_to=0), now=T+12000)
    idle = m.keyed()
    m.observe(word('V27', idle.stream_sample+T, responds_to=None), now=idle.stream_sample+T+12000)
    assert m.counter == 1
    m.observe(word('X27', idle.stream_sample+T+1, responds_to=idle.stream_sample),
              now=idle.stream_sample+T+12001)
    assert m.counter == 1
