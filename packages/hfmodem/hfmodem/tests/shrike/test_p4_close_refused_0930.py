# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The K4MSU 1512 and WS8EOC 1509 turns of 2026-09-30: a heard refusal is not silence.

Both arms sent the first data body after the grant, drew X27, sent counter 1
as a normal frame, drew X27 then Z27 twice, closed with 0x20 and short v37,
drew Z27 to every copy, and ended "close silence" while the gateway was still
keying Z27 on its raster (data/evidence/c16d3282ca5dbdb9f16ba2cff00f35b014418678d41d7ec1869656074c328f12/stream.flac 41.591-52.191 s,
data/evidence/aaf1c10a8481045867e1c6ac2138bf4b75ba293fa3c93b429dd7caeeb77fde13/witness.wav 41.54-62.16 s).
"""

import json
from dataclasses import replace
import numpy as np
import pytest

from hfmodem.tests.evidence import RECORD as REPO, require_input
from hfmodem.shrike.p4receiver import Kind
from hfmodem.shrike.p4observation import Registered
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4turn import FS, body, machine, word

GRANT = 1996368          # K4MSU's Y27 + idle 0x40 body at 41.591 s
BLOCK = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 16377127\r; K4MSU DE W9SSJ (EN63bc)\rFC EM IFBGN8NOCJZA 619 464 0\rF> 67\r'


def granted(ladder):
    m, a = machine(role="irs", data="body" if ladder == "none" else ladder)
    a.on_host_data(BLOCK)
    m._body(GRANT - round(.93 * FS), 0x40, State.IRS_BREAKIN)
    request = m.keyed()
    m.observe(word("Y27", GRANT, extent=0.8, responds_to=request.stream_sample))
    m.observe(body(GRANT, b"", 0x40))
    c0 = m.decide(GRANT + round(.846 * FS))
    assert c0.kind == Kind.BODY and c0.status == 0 and c0.payload.startswith(b';FW: W9SSJ')
    return m, m.keyed()


def answered(m, name):
    at = m.last.stream_sample + round((3.4 if m.last.kind == Kind.CHIRP else .93) * FS)
    m.observe(word(name, at, responds_to=m.last.stream_sample), now=at + round(.24 * FS))
    decision = at + round(.256 * FS)
    if m.decide(decision) is None:
        m.silence(decision)
        if m.decide(decision) is None:
            return None
    return m.keyed()


def refused_in_every_form(m):
    assert answered(m, "Z27").value == 8
    assert answered(m, "X27").value == 59
    assert answered(m, "U27").level == 4
    # The first Z27 lowers the announced long, and each lower form goes twice.
    assert [(p.level, p.repeat) for p in (answered(m, "Z27") for _ in range(4))] == [
        (3, False), (3, True), (2, False), (2, True)]
    # Class B, row 11 / rule 4, S2 78.712->82.470, for WS8EOC-80 12-16
    # 00:48Z. No stock refused-SL2 tape supports v55:
    # the lower-form copy keeps the counter, source and long raster.
    sl2 = m.last
    chirp = answered(m, "Z27")
    assert (chirp.kind, chirp.status & 3, chirp.payload) == (
        Kind.CHIRP, sl2.status & 3, sl2.payload[:22])
    assert chirp.stream_sample == sl2.stream_sample + round(3.75 * FS)
    assert m.outbox.arq.tx_acked_bytes == 31
    assert answered(m, "Z27").kind == Kind.CHIRP
    return answered(m, "Z27")


def test_k4msu_1512_refused_lowest_form_keeps_its_source():
    # Class B: rows 7/11/22/34/46, WS8EOC-80 12-16 05:24Z.
    # The September two-Z27 close had no stock tape authority.
    m, c0 = granted("none")
    c1 = answered(m, "X27")
    assert c1.kind == Kind.NORMAL and c1.status == 1 and c1.payload.startswith(b'PR: 16377127')
    assert answered(m, "X27").payload == c1.payload
    chirp = refused_in_every_form(m)
    # Class B / CUTCOUNT: S1's 0x01 normal becomes protocol-0 c3
    # behind v8/v59; camp k0029's prefix chirp also stays protocol 0.
    # Changing physical form must not manufacture the old 0x60 class.
    assert (chirp.kind, chirp.status, m.state) == (Kind.CHIRP, 0x03, State.ISS_DATA)
    # Class B, FAILDOWN, rows 7/34:
    # thirty is the floor policy; the former twelve had no stock count.
    for _ in range(27):
        retry = answered(m, "Z27")
        assert (retry.kind, retry.status, retry.payload) == (chirp.kind, chirp.status, chirp.payload)
        assert retry.stream_sample == chirp.stream_sample + round(3.75 * FS)
        chirp = retry
    assert m.close_context is None and m.exhausted_hold is not None
    assert m.retry_budget() == (29, 30)
    assert m.outbox.arq.tx_acked_bytes == len(c0.payload)
    assert m.outbox.inflight + bytes(m.outbox.arq._outbuf) == BLOCK[len(c0.payload):]


def test_unanswered_close_body_goes_again_then_ends_in_silence():
    # Rows 48/49: with no X27 the close body goes again, never v37.
    m, a = machine(app_done=True)
    m._data(0)
    m.keyed()
    for _ in range(2):
        m.silence(FS)
        assert m.keyed().status == 0x20
    m.silence(FS)
    assert m.state == State.DOWN and m.reason == "close silence"


def test_v27_change_to_closing_body_allows_v27_to_v37():
    m, _ = granted('none')
    answered(m, 'X27')
    refused_in_every_form(m)
    # Class B, rows 7/11/34/46: refusals cannot initiate a close.
    # Row 49's X27 -> v37 control uses an explicitly requested close.
    m._requeue()
    m._body(m._own_slot(), 0x20, State.ISS_CLOSE)
    close = m.keyed()
    # Z27 took none of the forms numbered 1.
    assert close.status == 0x21
    assert answered(m, 'V27').value == 37
    # V27 took the body, so X27 is the word that takes v37.
    assert answered(m, 'X27') is None
    assert m.reason == 'close acknowledged'


@pytest.mark.parametrize('body_answer', ['X27', None, 'V27'])
def test_odd_counter_ack_does_not_hold_v27_through_close(body_answer):
    """k0003: 0x20 at 1539.207, X27, v37 at 1540.455, V27 at 1541.383.

    That close opened its sender's turn; behind two packets it is c2. Rows 48/49:
    a close body left unanswered, or answered V27, goes again before v37.
    """
    m, a = machine(data='body', app_done=True)
    a.on_host_data(b'A'*32)
    m._begin_data_turn(round(1536.707*FS))
    m.keyed()
    c1 = answered(m, 'X27')
    assert c1.kind == Kind.NORMAL and c1.status == 1
    close = answered(m, 'V27')
    assert close.status == 0x22 and close.stream_sample == round(1539.207*FS)
    assert not m.outbox.queued and not m.outbox.inflight
    if body_answer:
        m.observe(word(body_answer, close.stream_sample+round(.928*FS),
                       responds_to=close.stream_sample))
    m.silence(round(1540.455*FS)-m.lead)
    if body_answer != 'X27':
        again = m.keyed(at=round(1540.455*FS))
        assert (again.kind, again.status) == (Kind.BODY, 0x22)
        return
    short = m.keyed(at=round(1540.455*FS))
    assert short.kind == Kind.SHORT and short.value == 37
    m.observe(word('V27', round(1541.383*FS), responds_to=short.stream_sample))
    assert m.state == State.DOWN and m.reason == 'close acknowledged'


@pytest.mark.parametrize('name', ['X27', 'Z27', 'U27', 'T27'])
def test_unassociated_non_v27_close_words_are_refusals(name):
    """The 1512/1509 refusal stream still counts if association is missing."""
    m, _ = machine(app_done=True)
    m._data(0)
    m.keyed()
    # Rows 48/49: an unassociated word takes nothing, so the body goes again.
    bodies = 0
    for _ in range(10):
        at = m.last.stream_sample+round(.935*FS)
        m.observe(word(name, at, responds_to=None))
        m.silence(at+round(.256*FS))
        if m.state != State.DOWN:
            assert m.keyed().status == 0x20
            bodies += 1
        else:
            break
    assert m.state == State.DOWN and bodies == 7 and m.reason == 'close refused'


def test_changed_stream_can_confirm_the_previous_v37_after_a_repeat_keyed():
    m, h, _ = held_close_2028()
    m.observe(word('X27', h['onset_sample'], responds_to=m.last.stream_sample))
    m.silence(h['onset_sample']+round(.256*FS))
    first = m.keyed()
    m.silence(first.stream_sample+60000-m.lead)
    assert m.keyed().value == 37
    m.observe(word('V27', first.stream_sample+round(.935*FS), responds_to=first.stream_sample))
    assert m.reason == 'close acknowledged'


def test_two_refusals_keep_the_lowest_form_without_restarting_the_ladder():
    # Class B: rows 7/11/22/34/46, WS8EOC-80 12-16 05:24Z.
    # Neither the September ladder restart nor its two-Z27 close had stock tape.
    m, c0 = granted("chirp")
    assert answered(m, "V27").value == 13
    assert answered(m, "X27").value == 49
    assert answered(m, "U27").value == 53
    chirp = answered(m, "U27")
    assert (chirp.kind, chirp.status, len(chirp.payload)) == (Kind.CHIRP, 0x61, 22)
    # Class B, FAILDOWN, rows 7/34:
    # keep the refusal/source checks at the new thirty-copy floor bound.
    for _ in range(29):
        retry = answered(m, "Z27")
        assert (retry.kind, retry.status, retry.payload, m.state) == (
            Kind.CHIRP, 0x61, chirp.payload, State.ISS_DATA)
        assert retry.stream_sample == chirp.stream_sample + round(3.75 * FS)
        chirp = retry
    assert m.reason != "data refused twice by Z27" and m.close_context is None
    assert m.counter == 1 and m.outbox.inflight == chirp.payload
    assert m.outbox.inflight + bytes(m.outbox.arq._outbuf) == BLOCK
    assert m.outbox.arq.tx_acked_bytes == 0 and m.exhausted_hold is not None
    assert m.retry_budget() == (29, 30)


@pytest.mark.parametrize("name", ["V27", "U27"])
def test_word_yield_repeats_until_an_explicit_close_after_the_peer_changes_word(name):
    m, a = machine(role="irs", data="body")
    a.on_host_data(BLOCK)
    m._body(0, 0x40, State.IRS_BREAKIN)
    m.keyed()
    c0 = answered(m, "V27")
    assert (c0.kind, c0.status) == (Kind.BODY, 0x40)
    assert answered(m, name).payload == c0.payload
    # Class B / row 16, B1 BODY -> v53 -> chirp, and FAILDOWN:
    # unchanged words retain source while the BODY spends its three copies.
    copies = []
    for _ in range(38):
        retry = answered(m, name)
        copies.append(retry)
    assert (copies[0].kind,copies[0].status,copies[0].payload) == (c0.kind,c0.status,c0.payload)
    # Row 4: U27 takes the announcing short immediately; V27
    # leaves its A/B descent owed before the same retained chirp cut.
    shorts = [(Kind.SHORT,53,'A')] + ([(Kind.SHORT,53,'B')] if name == 'V27' else [])
    assert [(p.kind,p.value,p.header) for p in copies[1:1+len(shorts)]] == shorts
    assert all((p.kind,p.status,p.payload) == (Kind.CHIRP,0x61,BLOCK[:22])
               for p in copies[1+len(shorts):])
    assert m.outbox.inflight + bytes(a._outbuf) == BLOCK and a.tx_acked_bytes == 0
    assert m.state == State.ISS_DATA and m.close_context is None
    assert m.reason != 'retry budget exhausted'
    # The close proof is still row 49, k0003 1540.461; request it explicitly.
    m._requeue()
    m._body(m._own_slot(), 0x20, State.ISS_CLOSE)
    close = m.keyed()
    assert (close.kind, close.status, m.state) == (Kind.BODY, 0x22, State.ISS_CLOSE)
    short = answered(m, "X27")
    assert short.kind == Kind.SHORT and short.value == 37
    assert answered(m, "V27") is None
    assert m.state == State.DOWN and m.reason == "close acknowledged"
    assert m.counter == 1 and bytes(a._outbuf) == BLOCK

def test_ws8eoc_1509_witness_names_the_word_that_answered_our_first_body():
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from hfmodem.shrike import p4oracle
    cap = REPO / 'captures/onair-0930-1510'
    require_input(cap / 'witness.wav')
    rate = json.loads((cap / 'witness.json').read_text())['sample_rate']
    t0, t1 = 43.0, 50.2
    _, pcm = wavfile.read(cap / 'witness.wav', mmap=True)
    x = np.asarray(pcm[int(t0 * rate):int(t1 * rate)], np.float64) / 32768
    x, fs = resample_poly(x, 4, 1), round(4 * rate)
    heard = [p4oracle.read_burst(x, t - t0, 0.28, fs) for t in (43.38, 44.64, 45.90, 47.14, 48.40, 49.64)]
    assert [r['word'] for r in heard] == ['W27'] * 6
    assert min(r['word_score'] for r in heard) > 0.95


def held_close_2028():
    """Replay the captured BODY prefix and seed its recorded close."""
    probe = json.loads(require_input(REPO / 'captures/onair-0930-2028/p4-probe.json').read_text())
    heard = [h for h in probe['heard'] if h['word'] == 'V27'
             and h['outcome'] == 'confirmed' and not h['provisional']]
    assert len(heard) == 5
    rows = [e for e in probe['emissions'] if e.get('payload')]
    assert len(rows) == 2
    payload = bytes.fromhex(rows[0]['payload'])
    assert all(e['payload'] == rows[0]['payload'] and e['status'] == 0x40 for e in rows)
    close = next(e for e in probe['emissions'] if e.get('status') == 0x20)
    v37 = next(e for e in probe['emissions'] if e.get('value') == 37)
    m, a = machine(role='irs', data='body')
    a.on_host_data(payload)
    m._body(heard[0]['responds_to'], 0x40, State.IRS_BREAKIN)
    m.keyed()
    # Class B / row 16: BODY now descends before the old eight-copy
    # model. Preserve only the actual 1651906/1711906 data prefix here;
    # 1771906/1831906 are this capture's close BODY and first v37.
    for index, h in enumerate(heard[:3]):
        assert m.last.stream_sample == h['responds_to']
        at = h['onset_sample']
        m.observe(word('V27', at, responds_to=h['responds_to']), now=at+round(.24*FS))
        now = at+round(.256*FS)
        if index == 2:
            m._requeue()
            m._body(close['audio_start'], 0x20, State.ISS_CLOSE)
        elif m.decide(now) is None:
            m.silence(now)
        p = m.keyed()
        if index < 2:
            assert (p.stream_sample,p.status,p.payload) == (
                rows[index]['audio_start'],rows[index]['status'],payload)
        else:
            # The capture's c0 body repeated the number of the BODY before it.
            assert (p.stream_sample,p.status) == (close['audio_start'],0x21)
    h = heard[3]
    assert m.last.stream_sample == h['responds_to']
    at = h['onset_sample']
    m.observe(word('V27',at,responds_to=h['responds_to']),now=at+round(.24*FS))
    if m.decide(at+round(.256*FS)) is None:
        m.silence(at+round(.256*FS))
    first = m.keyed()
    assert (first.stream_sample,first.value,m.state) == (v37['audio_start'],37,State.ISS_CLOSE)
    assert bytes(a._outbuf) == payload and a.tx_acked_bytes == 0
    assert m.last.stream_sample == heard[4]['responds_to']
    return m, heard[4], probe


@pytest.mark.parametrize('late', [False, True])
def test_2028_held_v27_does_not_acknowledge_close(late):
    m, h, probe = held_close_2028()
    if late:
        # The flight had already keyed its second v37, one cycle on, before confirmation.
        cycle = probe['emissions'][-1]['audio_start'] - probe['emissions'][-2]['audio_start']
        m.silence(m.last.stream_sample+cycle-m.lead)
        assert m.keyed().value == 37
    m.observe(word('V27', h['onset_sample'], responds_to=h['responds_to']),
              now=h['received_at_sample'])
    assert m.state == State.ISS_CLOSE and m.reason != 'close acknowledged'
    assert m._close_refusals


@pytest.mark.parametrize('invalid', [None, 'provisional', 'weak', 'unexpected',
                                   'expired', 'duplicate', 'unassociated', 'off-slot', 'stale'])
def test_close_needs_a_demonstrable_change_in_the_held_word(invalid):
    m, h, _ = held_close_2028()
    at = h['onset_sample']
    change = word('X27', at, responds_to=m.last.stream_sample)
    if invalid in ('provisional', 'weak', 'unexpected'):
        change = replace(change, observation=replace(change.observation, **{invalid: True}))
    elif invalid in ('expired', 'duplicate'):
        change = replace(change, outcome=Registered(invalid))
    elif invalid == 'unassociated':
        change = replace(change, responds_to=None)
    elif invalid == 'off-slot':
        change = replace(change, observation=replace(change.observation, stream_sample=at+FS//5))
    elif invalid == 'stale':
        change = word('X27', at-3*60000, responds_to=m.last.stream_sample-3*60000)
    m.observe(change)
    m.silence(at+round(.256*FS))
    p = m.keyed()
    assert p.value == 37
    m.observe(word('V27', p.stream_sample+round(.935*FS), responds_to=p.stream_sample))
    if invalid is None:
        assert m.state == State.DOWN and m.reason == 'close acknowledged'
    else:
        assert m.state == State.ISS_CLOSE


@pytest.mark.parametrize('invalid', ['provisional', 'weak', 'unexpected', 'expired',
                                   'duplicate', 'unassociated', 'off-slot', 'wrong-short'])
def test_changed_word_still_needs_a_valid_answer_to_v37(invalid):
    m, h, _ = held_close_2028()
    m.observe(word('X27', h['onset_sample'], responds_to=m.last.stream_sample))
    m.silence(h['onset_sample']+round(.256*FS))
    p = m.keyed()
    reg = word('V27', p.stream_sample+round(.935*FS), responds_to=p.stream_sample)
    if invalid in ('provisional', 'weak', 'unexpected'):
        reg = replace(reg, observation=replace(reg.observation, **{invalid: True}))
    elif invalid in ('expired', 'duplicate'):
        reg = replace(reg, outcome=Registered(invalid))
    elif invalid == 'unassociated':
        reg = replace(reg, responds_to=None)
    elif invalid == 'off-slot':
        reg = replace(reg, observation=replace(reg.observation, stream_sample=p.stream_sample+FS//2))
    else:
        m._emissions[p.stream_sample] = replace(p, value=13)
    m.observe(reg)
    assert m.state == State.ISS_CLOSE


def test_2028_witness_keeps_v27_then_retakes_the_turn_after_our_last_key():
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from hfmodem.shrike import p4oracle
    cap = REPO / 'captures/onair-0930-2028'
    require_input(cap/'witness.wav')
    rate = json.loads(require_input(cap/'witness.json').read_text())['sample_rate']
    _, pcm = wavfile.read(cap/'witness.wav', mmap=True)
    origin = 37
    x = resample_poly(np.asarray(pcm[int(origin*rate):], np.float64)/32768, 4, 1)
    times = (37.975, 39.225, 40.475, 41.725, 42.975, 45.48, 46.73, 47.98)
    heard = [p4oracle.read_burst(x, t-origin, .28, round(4*rate)) for t in times]
    assert [r['word'] for r in heard] == ['V27']*5 + ['Y27']*3
    assert min(r['word_score'] for r in heard) > .95
    probe = json.loads((cap/'p4-probe.json').read_text())
    # Greeting and our X27/V27 keys independently place witness = stream + 3.88 s.
    last_key = probe['emissions'][-1]['audio_start']/FS + 3.88
    assert 2 < times[-3]-last_key < 2.3
    assert 4.5 < times[-1]-last_key < 4.8
