# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""D1: o0802, 2206, 2153 and 2213, plus bounded scripted continuations."""
from hfmodem.tests.evidence import optional_path as evidence_path
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.tests.evidence import CAPTURES, require_input
from hfmodem.core import wav
from hfmodem.shrike import onair, p4chirp, p4chirprx, p4oracle, p4robusttx, p4words
from hfmodem.shrike.p4receiver import P4Receiver
from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.shrike.p4turn import P4Turn, State
from hfmodem.tests.shrike.corpora import n9vc_0802
from hfmodem.tests.shrike.test_p4turn import machine, word, FS

ROOT = Path(__file__).resolve().parents[5]
SHORT = round(1.25*FS)
LONG = round(3.75*FS)
MAIL = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 48753069\r'


def answer(m, name):
    at = m.last.stream_sample + round((3.4 if m.last.kind == Kind.CHIRP else .92)*FS)
    m.observe(word(name, at, responds_to=m.last.stream_sample), now=at+round(.245*FS))
    return m.keyed()


def silence(m):
    due = m.last.stream_sample + SHORT
    m.silence(due-m.lead)
    return m.keyed()


def ladder(**kwargs):
    m, a = machine(data='chirp', **kwargs)
    a.on_host_data(MAIL)
    m.start(0)
    m.keyed()
    return m, a


def admitted(m):
    # k0003 1474.961 X27 to v13; S3 4.350 and o0802 1722.410 U27 to v48 and v53.
    assert answer(m, 'X27').value == 49
    assert answer(m, 'U27').value == 53
    return answer(m, 'U27')


@pytest.mark.parametrize('name', [None, 'Z27'])
def test_o0802_unanswered_walk_has_one_b_then_steps(name):
    m, _ = ladder()
    sent = [m.last]
    for _ in range(4):
        sent.append(silence(m) if name is None else answer(m, name))
    assert [(p.value, p.header) for p in sent] == [(13, 'A'), (13, 'B'), (49, 'A'), (49, 'B'), (53, 'A')]
    # Copies of a robust short alternate A and B (K4MSU-80 12-11 11.308,
    # 12.558: v38/B twice running drew no greeting).
    for header in 'BAB':
        p = silence(m)
        assert (p.value, p.header) == (53, header)
    for p in sent:
        audio = p4robusttx.robust_short(p.value, p.header)
        r = p4oracle.robust_at(audio, FS, 0, 0)
        assert (r['p4_value'], r['p4_walsh_peak'], r['p4_hdr']) == (p.value, 64, p.header)


@pytest.mark.parametrize('names', [('U27', 'U27'), ('V27', 'U27')])
def test_only_final_value_admits_chirp_in_next_short_slot(names):
    m, _ = ladder()
    assert answer(m, 'X27').value == 49
    assert answer(m, names[0]).value == 53
    at = m.last.stream_sample
    p = answer(m, names[1])
    assert (p.kind, p.status, p.payload, p.stream_sample) == (Kind.CHIRP, 0x61, MAIL[:22], at+SHORT)
    assert m.state == State.ISS_DATA
    assert m.next_raster(p.stream_sample+round(3.4*FS)) == p.stream_sample+LONG


def test_a_plain_take_of_the_final_value_announces_the_chirp_a_counter_on():
    # Row 1: X27 takes v53 itself; the chirp waits for U27 to its announcer
    # (row 4, o0802 1722.410).
    m, _ = ladder()
    assert answer(m, 'X27').value == 49
    assert answer(m, 'V27').value == 53
    p = answer(m, 'X27')
    assert (p.kind, p.value, p.header) == (Kind.SHORT, 52, 'A')
    at = p.stream_sample
    p = answer(m, 'U27')
    assert (p.kind, p.status, p.payload, p.stream_sample) == (Kind.CHIRP, 0x62, MAIL[:22], at+SHORT)


# The word that took v49 heard again leaves v53 unread (mon 4005.717).
@pytest.mark.parametrize('name', ['V27', 'Z27'])
def test_final_value_rejects_other_words_and_alternates_its_header(name):
    m, _ = ladder()
    answer(m, 'X27')
    answer(m, 'V27')
    for header in 'BAB':
        p = answer(m, name)
        assert (p.kind, p.value, p.header) == (Kind.SHORT, 53, header)


def test_row06_chirp_counter_payload_repeat_and_slot_are_independent():
    m, a = ladder(breakin='stock')
    first = admitted(m)
    original = a._buffer_raw
    p = answer(m, 'U27')
    assert (p.status, p.payload, p.repeat, p.chirp_slot) == (0x61, first.payload, True, 1)
    assert a._buffer_raw == original
    # An unkeyed slot still changes the physical lane parity.
    m.silence(p.stream_sample+LONG-m.lead)
    m.refused('deadline')
    p = m.keyed()
    assert p.chirp_slot == 3 and p.repeat
    p = answer(m, 'X27')
    # Rule 6: k0047 1013.242 / 1040.091 offers on the final data chirp.
    assert (p.status, p.payload, p.repeat, p.chirp_slot) == (0x42, MAIL[22:], False, 4)
    assert a._buffer_raw == original-22
    assert answer(m, 'X27').repeat
    fill = answer(m, 'V27')
    # Row 23 has no SCS plain-word-to-offer tape; stock keeps the long-class form.
    assert (fill.kind, fill.status, fill.payload, fill.repeat, fill.chirp_slot) == (
        Kind.CHIRP, 0x43, b'', False, 6)
    assert fill.stream_sample == p.stream_sample + 2*LONG
    assert a._buffer_raw == 0
    for p in (first, p):
        r = p4chirprx.decode_packet(p4chirp.entry_packet(p.payload, p.status,
            repeat=p.repeat, rank0_upper=bool(p.chirp_slot % 2)))
        assert r is not None and r.frame.status.byte == p.status


def test_row06_expired_chirp_ack_keeps_bytes_and_uses_the_current_physical_slot():
    # Row 6 keys ahead on the provisional word; no tape has an expired read.
    # Row 7 keeps the unacknowledged bytes and retries on the next physical slot.
    m, a = ladder()
    first = admitted(m)
    onset = first.stream_sample + round(3.4*FS)
    early = word('X27', onset, partial=True, responds_to=first.stream_sample)
    m.observe(early, now=onset+round(.210*FS))
    ahead = m.keyed()
    assert (ahead.stream_sample, ahead.status, ahead.payload, ahead.repeat, ahead.chirp_slot) == (
        first.stream_sample+LONG, 0x42, MAIL[22:], False, 1)
    m.observe(word('X27', onset, outcome=Registered.EXPIRED, replaced=early.observation,
                   answered=ahead.stream_sample, responds_to=first.stream_sample),
              now=ahead.stream_sample+round(.010*FS))
    assert a._buffer_raw == len(MAIL) and m.outbox.inflight == first.payload
    m.silence(ahead.stream_sample+LONG-m.lead)
    p = m.keyed()
    # Class B / row 7, rule 3, 2b249479/949ba5b8: the keyed successor owns
    # the retry while both loans remain unsettled; no stock expiry tape exists.
    assert (p.stream_sample, p.status, p.payload, p.repeat, p.chirp_slot) == (
        first.stream_sample+2*LONG, ahead.status, ahead.payload, True, 2)


def test_2213_scripted_continuation_uses_only_unacked_bytes():
    audio = wav.read(require_input(CAPTURES/'onair-0930-2213/stream.flac'), FS)
    # The measured 1 Hz is X27's carrier; word_at takes the body reference.
    ack = p4oracle.word_at(audio, FS, 0, 32.194,
                           cfo_hz=1.-p4words.CARRIER_HZ['X27'])
    assert ack is not None and ack.word == 'X27'
    m, a = machine(data='chirp')
    a.on_host_data(MAIL)
    m._begin_data_turn(round(31.264*FS), State.ISS_DATA_ACK)
    c0 = m.keyed()
    m.observe(word(ack.word, ack.stream_sample, responds_to=c0.stream_sample))
    # X27 takes the first body, and the bytes after it go at c1 in a normal
    # short 1.250 s behind it (S1 109.549 -> 110.800, k0003 1456.911 -> 1458.161).
    c1 = m.keyed()
    assert (c1.kind, c1.stream_sample, c1.status & 3) == (Kind.NORMAL, c0.stream_sample+SHORT, 1)
    assert c1.payload.rstrip(b'\x1e') == MAIL[31:]
    assert a._buffer_raw == len(MAIL)-31
    # The same X27 again leaves c1 unread: it goes again on B (S2 10.282).
    again = answer(m, 'X27')
    assert (again.kind, again.header, again.payload) == (Kind.NORMAL, 'B', c1.payload)
    answer(m, 'V27')
    assert a._buffer_raw == 0


@pytest.mark.parametrize('word_yield', [False, True])
def test_chirp_z27_keeps_the_lowest_form_for_both_turn_forms(word_yield):
    # Class B: rows 7/11/22/34/46, WS8EOC-80 12-16 05:24Z.
    # Neither the September ladder restart nor its two-Z27 close had stock tape.
    m, a = ladder()
    m._word_yield = word_yield
    p = admitted(m)
    status = 0x60 if word_yield else 0x61
    assert (p.kind, p.status, p.payload) == (Kind.CHIRP, status, MAIL[:22])
    for _ in range(29):
        retry = answer(m, 'Z27')
        assert (retry.kind, retry.status, retry.payload, retry.repeat, m.state) == (
            Kind.CHIRP, status, p.payload, True, State.ISS_DATA)
        assert retry.stream_sample == p.stream_sample + LONG
        p = retry
    assert m.close_context is None and m.exhausted_hold is not None
    assert m.outbox.inflight == MAIL[:22] and a.tx_acked_bytes == 0
    assert a._buffer_raw == len(MAIL) and m.retry_budget() == (29, 30)


@lru_cache(None)
def stock_chirps():
    fs, raw = n9vc_0802()
    return (hilbert(raw.astype(float))*np.exp(-2j*np.pi*400*np.arange(len(raw))/fs)).real


@pytest.mark.parametrize('slot,marker,upper', [(0, 8, False), (1, 9, True), (2, 9, False)])
def test_o0802_render_matches_crc_marker_lanes_and_word_timing(slot, marker, upper):
    audio = stock_chirps()
    # Nominal waveform starts; matched header peaks are about 6 ms later.
    h = p4chirprx.acquire_header(audio, nominal_sample=round((6.660+slot*3.75)*FS))
    assert h is not None
    stock = p4chirprx.decode_packet(audio, start_sample=h.start_sample)
    assert stock is not None and (stock.marker, stock.rank0_upper) == (marker, upper)
    rendered = p4chirp.entry_packet(stock.frame.data, stock.frame.status.byte,
        repeat=slot > 0, rank0_upper=upper)
    ours = p4chirprx.decode_packet(rendered)
    assert ours is not None and ours.frame == stock.frame
    assert (ours.marker, ours.rank0_upper) == (stock.marker, stock.rank0_upper)
    assert len(rendered) == round(3.3075*FS)
    _, symbols, at = p4oracle.placed_despread(audio, FS, 6.330, -8., count=27)
    assert p4words.match(symbols)[0] == 'U27'
    assert abs(6.660-at/FS-.330) < .005


@pytest.mark.parametrize('at,repeat,upper', [(39.750, False, False), (43.502, True, True), (54.750, True, False)])
def test_2206_marker_is_repeat_flag_not_lane_order(at, repeat, upper):
    path = CAPTURES/'onair-0930-2206/stream.flac'
    require_input(path)
    audio = wav.read(path, FS)
    h = p4chirprx.acquire_header(audio, nominal_sample=round(at*FS), frequency_offset=.44)
    assert h is not None
    stock = p4chirprx.decode_packet(audio, start_sample=h.start_sample, frequency_offset=.44)
    assert stock is not None and (stock.marker, stock.rank0_upper) == (8+repeat, upper)
    ours = p4chirprx.decode_packet(p4chirp.entry_packet(stock.frame.data,
        stock.frame.status.byte, repeat=repeat, rank0_upper=upper))
    assert ours is not None and ours.frame == stock.frame
    assert (ours.marker, ours.rank0_upper) == (stock.marker, stock.rank0_upper)


def witness_words(capture):
    require_input(capture/'witness.wav')
    helpers = runpy.run_path(str(require_input(ROOT/'tools/witness_align.py')))
    _at_48k, witness_rate = helpers['_at_48k'], helpers['witness_rate']
    path = capture/'witness.wav'
    x = _at_48k(path, witness_rate(path, 11999.0))
    placed_words = []
    for when, word_cfo, name in ((47.194, 7., 'Z27'), (48.444, 1., 'U27')):
        cfo = word_cfo-p4words.CARRIER_HZ.get(name, 0.)
        o = p4oracle.word_at(x, FS, 0, when+3.7384, cfo_hz=cfo, slack_s=.035)
        assert o is not None and o.word == name and o.score > .90
        early = p4oracle.word_at(x[:round((when+3.7384+.215)*FS)], FS, 0,
            when+3.7384, cfo_hz=cfo, slack_s=.035, provisional=True)
        assert early is not None and early.word == name and not early.weak
        placed_words.append((round((o.stream_sample/FS-3.7384)*FS), o, early))
    return placed_words


def replay(monkeypatch, arm, *, witness=False):
    capture = CAPTURES/f'onair-0930-{arm}'
    require_input(capture/'stream.flac')
    require_input(capture/'p4-probe.json')
    require_input(evidence_path('data/evidence/98d4aa1beb609dcbe604db5ccb86b24d44e1ce9c8bd56947afb68f0da1784490/drive.py'))
    probe = json.loads((capture/'p4-probe.json').read_text())
    opening = probe['emissions'][0]
    request = next(e for e in probe['emissions'] if e.get('status') == 0x40)
    # Repeated bodies are one outstanding host field, not additional mail.
    fields = list(dict.fromkeys(e['payload'] for e in probe['emissions'] if e.get('payload')))
    payload = b''.join(bytes.fromhex(x) for x in fields)
    run, keyed = onair._run_p4_link, P4Turn.keyed
    sent, turns, waves = [], [], []
    def track(m, at=None):
        p = keyed(m, at)
        sent.append(p)
        if p.kind == Kind.CHIRP:
            decoded = p4chirprx.decode_packet(waves[-1])
            assert decoded is not None
            assert decoded.frame.status.byte == p.status
            assert decoded.frame.data[:len(p.payload)] == p.payload
            assert decoded.marker == 8+int(p.repeat)
            assert decoded.rank0_upper == bool(p.chirp_slot % 2)
        return p
    monkeypatch.setattr(P4Turn, 'keyed', track)
    def drive(tx, stream, raster):
        tx.p4_link_options.p4_data = 'chirp'
        tx.p4_link_options.p4_data = 'chirp'
        tx.p4_probe.emissions = [opening.copy()]
        take, transmit = stream.take_until, tx._tx
        queued = False
        def feed(end):
            nonlocal queued
            if not queued and end >= request['audio_start']-round(1.3*FS):
                tx.p4_link_host.arq.on_host_data(payload)
                queued = True
            return take(end)
        def tx_audio(audio, what):
            waves.append(audio.copy())
            transmit(audio, what)
        stream.take_until, tx._tx = feed, tx_audio
        run(tx, stream, raster)
        turns.append(tx)
    monkeypatch.setattr(onair, '_run_p4_link', drive)
    if witness:
        # 2153's stream misses 48.444 even on a placed carrier read. Register
        # the independently decoded witness word on the measured stream clock.
        placed_words = witness_words(capture)
        read = P4Receiver._word
        def placed(rx, audio, origin, **kw):
            provisional = kw.get('provisional', False)
            for at, full, early in placed_words:
                o = early if provisional else full
                span = .210 if provisional else .245
                if abs(rx.clock.next_due-at) < round(.035*FS) and origin+len(audio) >= at+round(span*FS):
                    return replace(o, origin=origin, stream_sample=at, first_chip=at-origin,
                                   provisional=provisional, unexpected=False)
            return read(rx, audio, origin, **kw)
        monkeypatch.setattr(P4Receiver, '_word', placed)
    monkeypatch.setattr(sys, 'argv', ['drive.py', str(capture/'stream.flac'),
        str(opening['audio_start'] % SHORT), str(opening['audio_start']), '1',
        str(opening['audio_end']/FS), '65'])
    runpy.run_path(str(evidence_path('data/evidence/98d4aa1beb609dcbe604db5ccb86b24d44e1ce9c8bd56947afb68f0da1784490/drive.py')), run_name='__main__')
    return sent, turns[0]


def test_2153_witness_u27_admits_crc_valid_data_in_driver(monkeypatch):
    key = P4Turn.keyed
    sent, tx = replay(monkeypatch, '2153', witness=True)
    shorts = [p for p in sent if p.kind == Kind.SHORT and p.value in (13, 49, 53)]
    assert [(p.value, p.header) for p in shorts[:5]] == [(13, 'A'), (13, 'B'), (49, 'A'), (49, 'B'), (53, 'A')]
    first = next(p for p in sent if p.kind == Kind.CHIRP)
    # BODY readiness permits c0 before the ladder; fixed tape then admits
    # earlier with X27. Neither that key nor the old witness key is universal.
    c0 = [p for p in sent[:sent.index(shorts[0])]
          if p.kind == Kind.BODY and p.status == 0]
    assert c0 and all(p.state == State.ISS_DATA_ACK and p.payload == MAIL[:31] for p in c0)
    events = tx.p4_probe.link_events
    assert not [e for e in events if e['event'] == 'Refused'
                and e['kind'] == Kind.BODY and e['reason'] == 'waveform not prepared']
    # The unanswered c0 gives way to v13 a slot after it (o0802
    # 1716.160-1717.410), so the gateway's T27, flown behind our next key,
    # now answers the v53 repeat. A plain word takes that short alone (rows
    # 1/16, KB2PCN-8 12-19 14:50Z): v52 announces the chirp again one counter
    # on, and the tape's held T27 leaves the A/B walk to key it.
    walk = sent[:sent.index(first)][-3:]
    assert [(p.kind, p.value, p.header) for p in walk] == [
        (Kind.SHORT, 53, 'B'), (Kind.SHORT, 52, 'A'), (Kind.SHORT, 52, 'B')]
    final = walk[0]
    full = next(h for h in tx.p4_probe.heard
                if h['responds_to'] == final.stream_sample and not h['provisional']
                and h['word'] in ('T27', 'U27', 'X27', 'V27') and not h['weak'] and not h['unexpected'])
    slot = final.stream_sample+SHORT
    assert walk[1].stream_sample == slot
    decision = next(e for e in events if e['event'] == 'Decision'
                    and e['at'] >= full['onset_sample']
                    and e['proposed_at'] == slot)
    # The answer is decided no later than the whole read of the word, which
    # the scripted chirp below need not wait for (WS8EOC-80 12-12 02:38Z).
    assert decision['now_sample'] <= full['received_at_sample']
    assert decision['scheduled_at'] == slot
    # The chirp keys 1.256 s behind its announcing short, as on tape.
    slot = walk[2].stream_sample+SHORT
    assert first.stream_sample == slot+onair.P4_CHIRP_DELAY_N
    emission = next(e for e in tx.p4_probe.emissions if e.get('status') == 0x62)
    assert (emission['proposed_at'], emission['keyed_at']) == (slot, first.stream_sample)
    assert first.status == 0x62 and first.payload == MAIL[:22]
    assert first.state == State.ISS_DATA
    assert tx.p4_probe.reason != 'retry budget exhausted'

    # The fixed tape cannot answer our earlier changed emission. Independently
    # pin its witness U27 with a scripted final-v53 prefix on the same clock.
    at, full, early = witness_words(CAPTURES/'onair-0930-2153')[-1]
    from hfmodem.shrike.p4observation import Registered, RegisteredObservation
    m, a = machine(data='chirp')
    a.on_host_data(MAIL)
    m.start(at-round(.930*FS)-2*SHORT)
    assert key(m).value == 13
    for value, name in ((49, 'X27'), (53, 'U27')):
        onset = m.last.stream_sample+round(.920*FS)
        m.observe(word(name, onset, responds_to=m.last.stream_sample),
                  now=onset+round(.245*FS))
        final = key(m)
        assert final.value == value
    original_pending_key = final.stream_sample+SHORT
    for obs, outcome, span in ((early, Registered.NEW, .210),
                               (full, Registered.CONFIRMED, .245)):
        obs = replace(obs, stream_sample=at, unexpected=False)
        m.observe(RegisteredObservation(obs, outcome, responds_to=final.stream_sample),
                  now=at+round(span*FS))
        # The chirp is proposed on the partial read and stands on the full one.
        assert m._next is not None and m._next.kind == Kind.CHIRP
    proposal = m._next
    assert proposal is not None and proposal.kind == Kind.CHIRP
    assert proposal.stream_sample == original_pending_key
    first = key(m)
    assert first.stream_sample == original_pending_key
    assert first.status == 0x61 and first.payload == MAIL[:22]


def test_2213_granted_c0_x27_draws_a_c1_normal_short_in_driver(monkeypatch):
    """The gateway's X27 at 32.194 takes c0: the bytes after it go at c1 in a
    normal short (S1 110.800, k0003 1458.161); its X27 again leaves c1 unread
    (S2 10.282), and Z27 to the normal short draws v8 (S1 93.350)."""
    sent, _ = replay(monkeypatch, '2213')
    c0 = next(p for p in sent if p.kind == Kind.BODY and p.status == 0 and p.payload)
    c1, again, v8 = sent[sent.index(c0)+1:sent.index(c0)+4]
    assert abs(c1.stream_sample/FS-32.514) < .010
    assert [(p.kind, p.header, p.status, p.value) for p in (c1, again, v8)] == [
        (Kind.NORMAL, 'A', 1, None), (Kind.NORMAL, 'B', 1, None), (Kind.SHORT, 'A', 0, 8)]
    assert c1.payload == again.payload
