# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The stock client's turn entry, as two clients keyed it on tape.

Rows 22/28/26, k0003: N9VC offered a c1 0x41 normal; KY2D requested
at 1459.087, N9VC countered at 1460.011, KY2D sent its data body at
1460.937, and N9VC granted V27 at 1461.861 before v13 at 1462.187.
The counter body alone never grants the sending turn. The same ran after an
0x42 robust-long, KY2D's request 3.427 after it.

VA3ZTF with VE3KPG (Trimode 1.4.4.0), 10-02 22:15Z: VE3KPG offered with a c0
0x40 robust-long at 99.600 and VA3ZTF's Y27 body went out 3.431 later.

The registry and turn machine are real; the observations sit at the tape's
instants."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Emission, P4Receiver, Role
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4turn import FS, body, machine, word
from hfmodem.tests.shrike.test_p4_part_a_1011 import packet

SID = b'[BPQ-6.0.24.1-B2FIHJM$]\rFC EM TJKYEJMWHHJW 1234 567 0\r'
MS = FS // 1000
GREETING = b'[BPQ-6.0.25.1-B2FWIHJM$]\r\rde N9'


def at(seconds):
    return round(seconds * FS)


# Tape timing stays explicit when the station default changes.
T = {Kind.SHORT: .926, Kind.BODY: .926, Kind.NORMAL: .926, Kind.LONG: 3.4, Kind.CHIRP: 3.4}
STOCK = dict(answer_offset=.926, long_answer_offset=3.4, breakin='stock')
STOCK_LINK = {f'p4_{name}': value for name, value in STOCK.items()}


def client(**kwargs):
    m, a = machine(**{'role': 'irs', 'data': 'body', 'prekey_lead': .025, **STOCK, **kwargs})
    a.on_host_data(SID)
    m.first_body = False
    return m, a, P4Receiver(FS, admitted=True, breakin=True)


def hear(m, rx, observation):
    r = rx.register(observation)
    kind = observation.kind
    m.observe(r, now=observation.stream_sample + round(m.t.get(kind, .30) * FS) - m.lead)
    return r


def hear_body(m, rx, onset, data, status):
    m.observe(rx.register(word('Y27', onset, extent=.8, responds_to=None).observation),
              now=onset + 12000)
    return hear(m, rx, body(onset, data, status).observation)


def answer(m, rx, onset):
    """Decide at the answer instant for a packet heard at `onset`, and key it."""
    kind = m.pending[onset]['body'].kind
    p = m.decide(onset + round(m.t[kind] * FS) - m.lead)
    assert p is not None and m.can_key(p)
    m.keyed(p.stream_sample)
    rx.note_emission(Emission(p.kind, Role.ISS if p.kind != Kind.WORD else Role.IRS,
                              p.stream_sample, .796 if p.kind == Kind.BODY else .244,
                              packet_reply=p.kind == Kind.BODY))
    return p


def request_after_normal(m, rx):
    offer = at(1458.150)
    hear(m, rx, packet(offer, Kind.NORMAL, 0x41, b'VC>\r'.ljust(128, b'\x1e')).observation)
    return answer(m, rx, offer)


def test_ky2d_asks_for_the_offered_turn_with_an_idle_body_at_its_answer_instant():
    m, _, rx = client()
    p = request_after_normal(m, rx)
    assert (p.kind, p.status, p.payload, p.state) == (Kind.BODY, 0x40, b'', State.IRS_BREAKIN)
    assert abs(p.stream_sample - at(1459.076)) <= MS


def test_ky2d_counter_body_waits_for_v27_before_v13():
    m, a, rx = client(data='long')
    request_after_normal(m, rx)
    grant = at(1460.000)
    hear_body(m, rx, grant, b'', 0x40)
    p = answer(m, rx, grant)
    assert (p.kind, p.status, p.payload) == (Kind.BODY, 0, SID[:31])
    assert p.state == State.IRS_BREAKIN
    assert not any(e['event'] == 'turn' for e in m.link_events)
    assert abs(p.stream_sample - at(1460.926)) <= MS
    ack = at(1461.850)
    hear(m, rx, word('V27', ack, extent=.245, responds_to=None).observation)
    after = m.decide(ack + round(.300 * FS))
    assert (after.kind, after.value, after.state) == (Kind.SHORT, 13, State.ISS_LADDER)
    assert after.stream_sample == p.stream_sample + at(1.25)
    # Class B / row 14: k0003 1461.861 grants v13; the first long
    # replays this body's prefix from byte zero (1473.710 -> 1477.460).
    assert a.tx_acked_bytes == 0
    assert [e['word'] for e in m.link_events if e['event'] == 'turn'] == ['V27']


def test_our_turn_keys_on_our_own_raster():
    m, _, rx = client(data='long')
    request_after_normal(m, rx)
    grant = at(1460.000)
    hear_body(m, rx, grant, b'', 0x40)
    first = answer(m, rx, grant)
    ack = at(1461.850)
    hear(m, rx, word('V27', ack, extent=.245, responds_to=None).observation)
    assert m.decide(ack + round(.300 * FS)).stream_sample == first.stream_sample + at(1.25)


@pytest.mark.parametrize('breakin', ['stock', 'body'])
def test_a_v27_to_our_offered_request_grants_both_entries(breakin):
    m, _, rx = client(breakin=breakin, data='long')
    request = request_after_normal(m, rx)
    hear(m, rx, word('V27', request.stream_sample + at(.924), extent=.245,
                     responds_to=None).observation)
    if breakin == 'stock':
        assert m._next.kind == Kind.SHORT and m._next.value == 13
    else:
        assert m._next.kind == Kind.BODY and m._next.payload
    assert any(e['event'] == 'turn' for e in m.link_events)


@pytest.mark.parametrize('breakin,granted', [('stock', False), ('body', True)])
def test_a_v27_to_our_grant_body_grants_only_under_the_old_entry(breakin, granted):
    m, _, rx = client(breakin=breakin)
    m._body(at(10), 0x40, State.ISS_GRANT)
    request = m.keyed()
    rx.note_emission(Emission(Kind.BODY, Role.ISS, request.stream_sample, .796,
                              packet_reply=True))
    hear(m, rx, word('V27', request.stream_sample + at(.924), responds_to=None).observation)
    assert any(e['event'] == 'turn' for e in m.link_events) == granted
    assert bool(m._next and m._next.payload) == granted


@pytest.mark.parametrize('kind', [None, Kind.BODY, Kind.NORMAL, Kind.LONG])
def test_an_unread_grant_after_our_body_request_gets_an_answer(kind):
    m, _, rx = client()
    request = request_after_normal(m, rx)
    onset = request.stream_sample + at(.924)
    hear(m, rx, word('Y27', onset, extent=.8, responds_to=None).observation)
    if kind is not None:
        unread = replace(body(onset).observation, kind=kind, frame=None)
        hear(m, rx, unread)
    due = onset + round(m.t[kind or Kind.BODY] * FS)
    p = m.decide(due - m.lead)
    assert p is not None and m.can_key(p)
    # Row 28: a Y27 head alone is the counter; the bytes that wait answer it.
    assert (p.kind, p.status, p.state, p.stream_sample) == (
        Kind.BODY, 0 if kind is None else 0x40, State.IRS_BREAKIN, due)
    assert not any(e['event'] == 'turn' for e in m.link_events)


@pytest.mark.parametrize('answer_state', ['pending', 'selected', 'deferred'])
@pytest.mark.parametrize('grant_delay', [-MS, MS])
def test_an_unread_stock_grant_does_not_preempt_its_answer(answer_state, grant_delay):
    m, _, rx = client()
    request = request_after_normal(m, rx)
    onset = request.stream_sample + at(.924)
    due = onset + round(m.t[Kind.BODY] * FS)
    grant_onset = onset + grant_delay
    hear_body(m, rx, grant_onset, b'', 0x40)
    assert m.pending[grant_onset]['accepted']
    grant_due = grant_onset + round(m.t[Kind.BODY] * FS)
    if answer_state == 'selected':
        m._counter_body(grant_due)
        m._decided.add(grant_onset)
    elif answer_state == 'deferred':
        pending = m.pending[grant_onset]
        m._defer(grant_onset, pending, grant_due)
        onset += at(1.25)
        due += at(1.25)
        grant_due += at(1.25)
    unread = dict(word=word('Y27', onset, extent=.8, responds_to=None).observation,
                  accepted=False, text=False)
    m.pending = {onset: unread, **m.pending}
    decision = due - m.lead
    p = m.decide(decision)
    if p is None:
        m.silence(decision, answer_due=due)
        p = m.decide(decision)
    assert p is not None and m.can_key(p)
    # Rows 28/30, WS8EOC 19:02Z 16.610 -> missed 17.535: an old
    # counter cannot grant data in a later slot without a fresh counter.
    retry = answer_state == 'deferred'
    expected = (Kind.BODY, *((0x40, State.IRS_BREAKIN, b'') if retry else
                             (0, State.IRS_BREAKIN, SID[:31])), grant_due)
    assert (p.kind, p.status, p.state, p.payload, p.stream_sample) == expected
    assert m.keyed(p.stream_sample) == p
    if retry:
        hear(m, rx, word('Y27', onset + at(1.25), extent=.8,
                         responds_to=None).observation)
        due += at(1.25)
        decision = due - m.lead
        p = m.decide(decision)
        if p is None:
            m.silence(decision, answer_due=due)
            p = m.decide(decision)
        assert p is not None and m.can_key(p)
        # Rows 28/30: our unanswered data body goes again on the read
        # counter's raster (2327 120.024 -> 121.274).
        again = ((0, due + grant_delay) if answer_state == 'pending' else (0x40, due))
        assert (p.kind, p.status, p.state, p.stream_sample) == (
            Kind.BODY, again[0], State.IRS_BREAKIN, again[1])
        assert m.keyed(p.stream_sample) == p
    if answer_state == 'deferred':
        rx.note_emission(Emission(p.kind, Role.ISS, p.stream_sample, .796, packet_reply=True))
        fresh = p.stream_sample + at(.924)
        hear_body(m, rx, fresh, b'', 0x40)
        data = answer(m, rx, fresh)
        assert (data.kind, data.status, data.state, data.payload, data.stream_sample) == (
            Kind.BODY, 0, State.IRS_BREAKIN, SID[:31], fresh + round(m.t[Kind.BODY] * FS))
        assert m.outbox.arq.tx_acked_bytes == 0
    assert not any(e['event'] == 'turn' for e in m.link_events)


@pytest.mark.parametrize('answer_state', ['unread', 'deferred'])
def test_another_slot_does_not_silence_an_unread_stock_grant(answer_state):
    m, _, rx = client()
    request = request_after_normal(m, rx)
    onset = request.stream_sample + at(.924)
    due = onset + round(m.t[Kind.BODY] * FS)
    if answer_state == 'deferred':
        grant_onset = onset + MS
        hear_body(m, rx, grant_onset, b'', 0x40)
        m._defer(grant_onset, m.pending[grant_onset], due + MS)
    else:
        hear(m, rx, word('Y27', onset + at(1.25), extent=.8,
                         responds_to=None).observation)
    unread = dict(word=word('Y27', onset, extent=.8, responds_to=None).observation,
                  accepted=False, text=False)
    m.pending = {onset: unread, **m.pending}
    p = m.decide(due - m.lead)
    assert p is not None and m.can_key(p)
    assert (p.kind, p.status, p.state, p.payload, p.stream_sample) == (
        Kind.BODY, 0, State.IRS_BREAKIN, SID[:31], due)


@pytest.mark.parametrize('state', [State.IRS_BREAKIN, State.ISS_GRANT])
@pytest.mark.parametrize('status', [0x40, 0x41, 0x42, 0x43])
def test_only_a_c0_idle_body_grants_the_stock_turn(state, status):
    # After our request, any fill body is the peer's counter (WS8EOC-40
    # 12-12 14:33Z 37.859, status 0x00); after a grant body only c0 is.
    m, _, rx = client()
    request_after_normal(m, rx)
    if state == State.ISS_GRANT:
        m._body(m.last.stream_sample + at(1.25), 0x40, state)
        request = m.keyed()
        rx.note_emission(Emission(Kind.BODY, Role.ISS, request.stream_sample, .796,
                                  packet_reply=True))
    onset = m.last.stream_sample + at(.924)
    hear_body(m, rx, onset, b'', status)
    p = answer(m, rx, onset)
    assert bool(p.payload) == (status == 0x40 or state == State.IRS_BREAKIN)
    if status == 0x40:
        assert (p.kind, p.status, p.payload) == (Kind.BODY, 0, SID[:31])


@pytest.mark.parametrize('breakin', ['stock', 'body'])
def test_a_held_v27_run_with_ladder_entry_hands_the_stock_turn_over(breakin):
    m, a, rx = client(breakin=breakin, turn_entry='ladder')
    # A full greeting body draws a word (k0003 1456.911 X27); a padded one
    # draws the request while bytes wait.
    hear_body(m, rx, at(10), GREETING, 0)
    held = answer(m, rx, at(10))
    assert held.kind == Kind.WORD and held.word != 'Y27'
    copies = 2 if breakin == 'stock' else 24
    for n in range(copies):
        onset = held.stream_sample + at(.924 + n * 1.25)
        hear(m, rx, word('V27', onset, extent=.243, responds_to=None).observation)
        if n < copies - 1:
            assert not any(e['event'] == 'peer-v27-run-exit' for e in m.link_events)
    assert a.tx_acked_bytes == 0 and not m.app_done and m.close_context is None
    if breakin == 'stock':
        # Two V27s behind our words hand us the turn: no tape shows a request
        # there (WS8EOC-80 12-12 04:48Z, 35 V27s unanswered; K4MSU-80 12-11
        # 23:26Z), and the granted side keys 0.325 s after the V27.
        assert any(e['event'] == 'turn' for e in m.link_events)
        data = m.decide(m._next.stream_sample - m.lead)
        assert data is not None and m.can_key(data)
        assert data.stream_sample == held.stream_sample + at(2.5)
        assert data.kind == Kind.NORMAL and data.payload == SID[:len(data.payload)]
        assert a.tx_acked_bytes == 0
        return
    exit, = [e for e in m.link_events if e['event'] == 'peer-v27-run-exit']
    assert (exit['copies'], exit['action']) == (24, 'turn')
    assert any(e['event'] == 'turn' for e in m.link_events)


@pytest.mark.parametrize('extent', [None, .230])
def test_unqualified_v27_words_do_not_supply_standing_run_evidence(extent):
    m, a, rx = client(turn_entry='ladder')
    hear_body(m, rx, at(10), b'gateway greeting\r', 0)
    held = answer(m, rx, at(10))
    for n in range(24):
        onset = held.stream_sample + at(.924 + n * 1.25)
        hear(m, rx, word('V27', onset, extent=extent, responds_to=None).observation)
    assert not any(e['event'] in ('peer-v27-run-exit', 'turn') for e in m.link_events)
    assert not m._held_v27_run
    assert m._next is None or m._next.control_run is None
    assert not m.app_done and m.close_context is None and a.tx_acked_bytes == 0


# Under the default entry this was pinned ungranted until K4MSU-80 12-11
# 23:26Z stood V27 for 34 s behind our repeat words: two V27s behind words of
# ours are a grant on tape (`P4Turn._standing_v27_turn`).
@pytest.mark.parametrize('breakin,granted', [('stock', True), ('body', True)])
@pytest.mark.parametrize('extent', [None, .796])
def test_an_opening_recovery_v27_run_grants_the_turn(breakin, granted, extent):
    m, a = machine(data='body', prekey_lead=.025, **{**STOCK, 'breakin': breakin})
    a.on_host_data(SID)
    m.seed_opening([dict(audio_start=at(8), value=7),
                    dict(audio_start=at(9.25), value=38)], [], values=(7, 38))
    onset = at(10)
    due = onset + round(m.t[Kind.BODY] * FS)
    m.observe(word('Y27', onset, extent=extent, responds_to=m.last.stream_sample),
              now=due - m.lead)
    p = m.decide(due - m.lead)
    assert p is not None and m.can_key(p) and p.purpose == 'repeat-request'
    m.keyed(p.stream_sample)
    assert m._repeating_opening_breakin() or m._owes_opening_answer()
    for n in range(2):
        onset = p.stream_sample + at(.924 + n * 1.25)
        m.observe(word('V27', onset, responds_to=p.stream_sample), now=onset + at(.3))
    assert any(e['event'] == 'turn' for e in m.link_events) == granted
    assert bool(m._next and m._next.payload) == granted
    assert m._opening == (not granted)


def test_a_normal_offer_after_our_request_is_asked_again_not_taken():
    m, _, rx = client()
    request = request_after_normal(m, rx)
    offer = request.stream_sample + at(.924)
    hear(m, rx, packet(offer, Kind.NORMAL, 0x42, b'\x1e' * 128).observation)
    p = answer(m, rx, offer)
    assert (p.kind, p.status, p.state) == (Kind.BODY, 0x40, State.IRS_BREAKIN)


def long_offer(m, rx, onset, status):
    hear(m, rx, packet(onset, Kind.LONG, status, b'\x1e' * 40).observation)
    return m.decide(onset + round(T[Kind.LONG] * FS) - m.lead)


@pytest.mark.parametrize('offer_kind', [Kind.NORMAL, Kind.LONG])
@pytest.mark.parametrize('late', [False, True], ids=['before_answer', 'late_confirmation'])
def test_a_late_stock_body_grant_survives_our_unread_request_retry(offer_kind, late):
    m, _, rx = client()
    offer = at(71.027)
    hear(m, rx, packet(offer, offer_kind, 0x43,
                      b'\x1e' * (128 if offer_kind == Kind.NORMAL else 40)).observation)
    m.decide(offer + at(m.t[offer_kind]) - m.lead)
    request = m.keyed()
    rx.note_emission(Emission(Kind.BODY, Role.ISS, request.stream_sample, .796,
                              packet_reply=True))
    onset = request.stream_sample + at(.948)
    hear(m, rx, word('Y27', onset, extent=.8, responds_to=None).observation)
    due = onset + round(m.t[Kind.BODY] * FS)
    retry = m.decide(due - m.lead)
    # Row 28: off a long crossing the unread counter draws the waiting bytes.
    assert (retry.kind, retry.status, retry.state) == (
        Kind.BODY, 0x40 if offer_kind == Kind.LONG else 0, State.IRS_BREAKIN)
    # Class B, row 28 / K4MSU-80 12-17 303.079 (5f7dd64d1): a full Y27
    # counter to our keyed body owns its +0.925 answer, off the old long
    # crossing's grid as well as on the short path.
    assert retry.stream_sample == due and m.can_key(retry)
    if late:
        # Preserve the actual late-grant/own-key race.
        m.keyed()
        rx.note_emission(Emission(Kind.BODY, Role.ISS, retry.stream_sample, .796,
                                  packet_reply=True))
    grant = rx.register(body(onset, b'', 0x40).observation)
    assert grant.responds_to == request.stream_sample
    now = due + at(.1) if late else due - m.lead + MS
    m.observe(grant, now=now)
    assert (m._deferred is not None) == late
    answer_due = due + at(1.25) if late else due
    p = m.decide(max(now, answer_due - m.lead))
    if late:
        # Rows 28/30, WS8EOC 19:02Z: the missed counter slot asks again;
        # a fresh counter permits these same unacknowledged bytes as a request.
        assert p is not None
        if not m.can_key(p):
            m.refused('deadline', now=max(now, answer_due - m.lead))
            p = m._next
        assert p is not None and m.can_key(p)
        # Off a long crossing the retry already carried the bytes; unanswered,
        # that body goes again (rows 28/30, 2327 120.024 -> 121.274).
        assert (p.kind, p.status, p.state, p.payload) == (
            (Kind.BODY, 0x40, State.IRS_BREAKIN, b'') if offer_kind == Kind.LONG
            else (Kind.BODY, 0, State.IRS_BREAKIN, SID[:31]))
        m.keyed(p.stream_sample)
        rx.note_emission(Emission(p.kind, Role.ISS, p.stream_sample, .796, packet_reply=True))
        fresh = p.stream_sample + at(.924)
        hear_body(m, rx, fresh, b'', 0x40)
        answer_due = fresh + round(m.t[Kind.BODY] * FS)
        p = m.decide(answer_due - m.lead)
    assert p is not None and m.can_key(p)
    assert (p.kind, p.status, p.state, p.payload, p.stream_sample) == (
        Kind.BODY, 0, State.IRS_BREAKIN, SID[:31], answer_due)
    assert m.outbox.arq.tx_acked_bytes == 0
    assert not any(e['event'] == 'turn' for e in m.link_events)


@pytest.mark.parametrize('onset,status', [(99.600, 0x40), (1529.899, 0x42)])
def test_a_long_offering_the_turn_is_answered_with_the_body_request(onset, status):
    m, _, rx = client()
    p = long_offer(m, rx, at(onset), status)
    assert (p.kind, p.status, p.state) == (Kind.BODY, 0x40, State.IRS_BREAKIN)
    assert p.stream_sample == at(onset) + at(T[Kind.LONG])
    assert m.peer_span_fits(p, at(.796), at(.1))


@pytest.mark.parametrize('onset,status,stock', [(99.600, 0x40, 103.031), (1529.899, 0x42, 1533.326)])
def test_stock_long_answer_offset_keys_where_va3ztf_and_ky2d_did(onset, status, stock):
    m, _, rx = client(long_answer_offset=3.43)
    hear(m, rx, packet(at(onset), Kind.LONG, status, b'\x1e' * 40).observation)
    p = m.decide(at(onset) + at(3.43) - m.lead)
    assert abs(p.stream_sample - at(stock)) <= 4 * MS


def test_old_entry_asks_a_long_peer_with_a_bare_y27():
    m, _, rx = client(breakin='body')
    p = long_offer(m, rx, at(99.600), 0x40)
    assert (p.kind, p.word, p.state) == (Kind.WORD, 'Y27', State.IRS_BREAKIN)
    request = m.keyed()
    rx.note_emission(Emission(Kind.WORD, Role.ISS, request.stream_sample, .244))
    grant = request.stream_sample + at(.924)
    hear(m, rx, word('V27', grant, extent=.245, responds_to=None).observation)
    assert any(e['event'] == 'turn' and e['at'] == grant for e in m.link_events)
    assert m._next is not None and m._next.payload == SID[:31]


def test_a_long_that_does_not_offer_keeps_its_span_protected():
    m, _, rx = client()
    hear(m, rx, packet(at(99.600), Kind.LONG, 0x02, b'data' * 10).observation)
    p = m.decide(at(99.600) + round(T[Kind.LONG] * FS) - m.lead)
    assert p.kind == Kind.WORD and p.state == State.IRS_ANSWER
    m.keyed(p.stream_sample)
    request = replace(p, kind=Kind.BODY, word=None, status=0x40, state=State.IRS_BREAKIN)
    assert not m.peer_span_fits(request, at(.796), at(.1))


@pytest.mark.parametrize('managed', [False, True])
def test_k0003_long_offer_request_and_grant_from_the_tape(managed):
    from hfmodem.shrike.p4observation import Registered, RegisteredObservation
    from hfmodem.shrike.p4receiver import Clock, Expect
    from hfmodem.tests.shrike.test_p4_bare_y27_0929 import k0003
    base = 1529.406
    audio = k0003(base, 1536.)
    r = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=3.)
    r.enable_hold()
    r.clock = Clock(Expect.PACKET, FS//2, .330, 3.75, 3.)
    long = r._packet(audio[:round((1533.23-base)*FS)], 0)
    assert long.kind == Kind.LONG and long.frame.status.byte == 0x42
    m, _, _ = client(managed_application=managed)
    m.observe(RegisteredObservation(long, Registered.NEW), now=long.stream_sample+round(3.31*FS))
    p = m.decide(long.stream_sample + round(T[Kind.LONG]*FS) - m.lead)
    assert (p.kind, p.status, p.state) == (Kind.BODY, 0x40, State.IRS_BREAKIN)
    # KY2D's own request sits 27 ms later on the tape; our capture is muted
    # while we key, so its span reads as silence.
    ours = round((1533.326-base)*FS)
    audio[ours:ours+round(.80*FS)] = 0
    m.keyed(p.stream_sample)
    r.note_emission(Emission(Kind.BODY, Role.ISS, p.stream_sample, .796, packet_reply=True))
    origin, end = ours+round(.80*FS), round((1535.10-base)*FS)
    for reg in r.read_window(audio[origin:end], origin, whole=True):
        m.observe(reg, now=end)
    grant = next(o for o in r.observations if o.kind == Kind.BODY and o.frame is not None)
    # Our receiver places N9VC's bodies 12 ms after the session tool does
    # (1534.249 there), as test_k0003_bare_y27_draws_the_grant reads them.
    assert grant.frame.status.byte == 0x40 and abs(grant.stream_sample-round((1534.261-base)*FS)) <= MS
    data = m.decide(grant.stream_sample + round(T[Kind.BODY]*FS) - m.lead)
    assert (data.kind, data.status, data.payload) == (Kind.BODY, 0, SID[:31])
    assert data.stream_sample == grant.stream_sample + round(T[Kind.BODY]*FS)


GATEWAYS = {
    # N9VC (BPQ 6.0.25.1), k0003: offers with a c1 0x41 normal 0.324 after
    # our word, counters the request, then grants the negotiating body V27.
    'bpq': dict(greeting=b'[BPQ-6.0.25.1-B2FWIHJM$]\r', offer='normal', turnaround=.324,
                answer=.924, first_ack='V27'),
    # VE3KPG (Trimode 1.4.4.0), 10-02 22:15Z: offers with a c0 0x40 robust-long
    # 0.320 after our word and answers 0.919 after our packets.
    'trimode': dict(greeting=b'RMS Trimode 1.4.4.0\r\n', offer='long', turnaround=.320,
                    answer=.919, first_ack='X27'),
}


def replica(monkeypatch, gateway):
    """A stock gateway keyed against our link driver: greeting, offer, grant
    of our body request, then one ack word per data body."""
    import numpy as np
    from hfmodem.shrike import onair, p4robustlongtx
    from hfmodem.shrike.p4turn import P4Turn
    from hfmodem.tests.shrike import p4_stock_peer as stock
    from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
    from hfmodem.shrike import p4hold, p4longnative, p4receiver
    peer = GATEWAYS[gateway]
    stream = Stream(np.zeros(24 * FS))
    # Decode deadlines run on the stream's clock, so a slow host decodes the
    # same slots as a fast one. The native LONG engine reads the OS clock.
    now = lambda: stream.sample_now() / FS
    for module in (onair.time, p4receiver, p4hold):
        monkeypatch.setattr(module, 'monotonic', now)
    monkeypatch.setattr(onair.time, 'perf_counter', now)
    monkeypatch.setattr(p4longnative, 'backend', None)
    initialize = P4Turn.__init__
    monkeypatch.setattr(P4Turn, '__init__',
                        lambda self, *a, **kw: initialize(self, *a, **{'wall_clock': now, **kw}))
    tx = Tx(stream)
    if tx.sessrx.p4.hold is not None:
        monkeypatch.setattr(tx.sessrx.p4.hold, 'now', now)
    vars(tx.p4_link_options).update(STOCK_LINK)
    tx.p4_link_options.p4_data = 'body'
    tx.p4_link_options.p4_link_timeout = 22
    tx.p4_link_host.arq.on_host_data(SID)
    heard = []

    def place(onset, kind, wave, **what):
        stream.audio[onset:onset + len(wave)] = wave
        heard.append(dict(at=onset, kind=kind, **what))

    place(round(.923 * FS), 'body', stock.body(peer['greeting'], 0), status=0)
    acks = iter([peer['first_ack'], 'X27' if peer['first_ack'] == 'V27' else 'V27'] * 8)
    acked = {}
    keyed = P4Turn.keyed

    def answer(machine, at=None):
        p = keyed(machine, at)
        onset = p.stream_sample
        if p.kind == Kind.WORD and not any(h['kind'] != 'body' for h in heard):
            offer = onset + round(peer['turnaround'] * FS)
            if peer['offer'] == 'normal':
                place(offer, 'normal', stock.normal(b'VC>\r', 0x41), status=0x41)
            else:
                place(offer, 'long', p4robustlongtx.robust_long(b'', 0x40, 3), status=0x40)
        elif p.kind == Kind.BODY and p.status == 0x40 and p.state == State.IRS_BREAKIN:
            place(onset + round(peer['answer'] * FS), 'body', stock.body(b'', 0x40), status=0x40)
        elif p.payload:
            if p.payload not in acked:
                acked[p.payload] = next(acks)
            name = acked[p.payload]
            place(onset + round(peer['answer'] * FS), 'word', stock.word(name), word=name)
        return p

    monkeypatch.setattr(P4Turn, 'keyed', answer)
    onair._run_p4_link(tx, stream, onair._MasterGrid(
        0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    ours = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed']
    return tx, heard, ours


@pytest.mark.parametrize('gateway', sorted(GATEWAYS))
def test_stock_gateway_grants_our_body_request_and_takes_our_data(monkeypatch, gateway):
    tx, _, ours = replica(monkeypatch, gateway)
    heard = [h for h in tx.p4_probe.heard if not h['provisional']]
    offer = next(h for h in heard if h['kind'] in ('normal', 'long') and h.get('status', 0) & 0x40)
    request = next(e for e in ours if e['kind'] == 'body')
    assert (request['status'], request['state']) == (0x40, 'IRS_BREAKIN')
    assert request['at'] == offer['onset_sample'] + round(T[Kind(offer['kind'])] * FS)
    grant = next(h for h in heard if h['kind'] == 'body' and h['onset_sample'] > request['at'])
    assert grant['status'] == 0x40
    data = [e for e in ours if e['at'] > grant['onset_sample'] and e.get('payload')]
    assert data[0]['at'] == grant['onset_sample'] + round(T[Kind.BODY] * FS)
    assert (data[0]['kind'], data[0]['status']) == ('body', 0)
    assert bytes.fromhex(data[0]['payload']) == SID[:31]
    assert any(h['kind'] == 'word' and h['onset_sample'] > data[0]['at'] for h in heard)
    assert data[1]['at'] == data[0]['at'] + round(1.25 * FS)
    # Rows 13–14: this explicit body-mode policy has no ladder; the
    # robust ladder's V27 prefix replay is pinned separately above.
    assert data[0]['state'] == State.IRS_BREAKIN
    grant_word = next(h for h in heard if h['kind'] == 'word'
                      and h['onset_sample'] > data[0]['at'])
    assert grant_word['word'] == GATEWAYS[gateway]['first_ack']
    assert bytes.fromhex(data[1]['payload']) == SID[31:]
    assert tx.p4_link_host.arq.tx_acked_bytes == len(SID)
    assert [(e['at'], e['word']) for e in tx.p4_probe.link_events if e['event'] == 'turn'] == [
        (grant_word['onset_sample'], grant_word['word'])]


@pytest.mark.parametrize('extra,expected', [
    ((), ('stock', .925, 3.425)),
    (('--p4-breakin', 'body', '--p4-answer-offset', '0.920', '--p4-long-answer-offset', '3.43'),
     ('body', .920, 3.43)),
])
def test_entry_flags_reach_the_link_options(monkeypatch, extra, expected):
    from hfmodem.tests.shrike.test_p4_mail_0927 import options
    got = options(monkeypatch, *extra)
    assert (got.p4_breakin, got.p4_answer_offset, got.p4_long_answer_offset) == expected


def k4msu_1125(**options):
    """K4MSU 40 m 11-25 15:05Z (a6dbde1e), flown under --p4-breakin body:
    its c3 0x43 long at 71.002 offered the turn, our bare Y27 at 74.402
    drew V27 at 75.350, that V27 was taken as the grant, and the ;FW body
    went out eight times, each copy answered V27."""
    from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as slots
    slots.CAPTURES['k4msu-1125'] = 'onair-20261125T150545547960Z-a6dbde1e-617e-4937-aee5-935e52dafd73'
    # a6dbde1e/p4-probe.json: live v7 30.057708, T27 to each v7 until the X27
    # at 38.507, so v7 goes again until then and v38 at 38.807708. This
    # tape's opening receive clock is 1064 samples ahead; the IRS receive
    # clock stays as declared.
    # The live mail client queued its proposal at 15:07:25Z, after the 58.50 normal.
    probe = slots.replay('k4msu-1125', opening_rx_offset=1064 / FS,
                         queued=(60.5, b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;'),
                         **{**STOCK_LINK, **options})
    opening = next(e for e in probe.emissions if e.get('value') == 38)
    assert abs(opening['audio_start'] - at(38.808)) <= 5 * MS
    return slots, probe


def test_k4msu_taken_long_request_repeat_keeps_its_y27():
    # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: queued mail
    # does not change the Y27 that took K4MSU's c2 at 59.777.
    from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as slots
    tape = slots.tape
    with patch.object(slots, 'tape', lambda path: tape(path)[:at(67.25)]):
        slots, probe = k4msu_1125()
    copies = [h for h in probe.heard if h['kind'] == 'long' and h.get('status') == 2
              and not h['provisional']]
    assert len(copies) == 2 and copies[0]['data'] == copies[1]['data']
    assert abs(copies[0]['onset_sample'] - at(59.777)) <= 30 * MS
    assert abs(copies[1]['onset_sample'] - at(63.526)) <= 30 * MS
    keys = slots.keyed(probe, 62.)
    assert [(e['kind'], e['word'], e['state']) for e in keys] == [
        ('word', 'Y27', 'IRS_BREAKIN'), ('word', 'Y27', 'IRS_BREAKIN')]
    assert [e['at'] for e in keys] == [
        h['onset_sample'] + round(T[Kind.LONG] * FS) for h in copies]
    assert keys[1]['accepted_target'] == copies[1]['onset_sample']


@pytest.mark.parametrize('options', [{}, dict(p4_breakin='body', p4_answer_offset=.926)],
                         ids=['stock', 'body'])
def test_k4msu_v27_grants_a_request_that_went_again(options):
    # Read at its first copy, the 0x43 long draws our request at 70.677, which
    # the peer misses as it does here: it repeats the long, and its V27 at
    # 75.350 answers the request's second copy.
    slots, probe = k4msu_1125(**options)
    asked = slots.keyed(probe, 70., 75.)
    assert [round(e['at']/FS, 2) for e in asked] == [70.68, 74.43]
    assert all(e['state'] == 'IRS_BREAKIN' for e in asked)
    turn, = [e for e in probe.link_events if e['event'] == 'turn' and e['at'] < at(80.)]
    assert turn['word'] == 'V27' and abs(turn['at']/FS - 75.35) < .05
    assert turn['responds_to'] == asked[-1]['at']


def test_k4msu_old_entry_still_takes_the_v27_as_the_grant():
    # The peer's V27 at 75.350 answers the Y27 we keyed at 74.402, to its second
    # 0x43 long. The first, at 67.277, went unread live and drew a repeat request.
    # It reads today, and Y27 goes 3.75 s before the peer on this tape heard one.
    # Noise at four times its level keeps it unread.
    from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as slots
    tape = slots.tape

    def unread_live(path):
        audio = tape(path).copy()
        copy = audio[at(67.25):at(70.60)]
        noise = np.random.default_rng(1125).normal(0, 4*np.std(copy), len(copy))
        copy[:] = np.clip(copy+noise, -32767, 32767)
        return audio
    with patch.object(slots, 'tape', unread_live):
        slots, probe = k4msu_1125(p4_breakin='body', p4_answer_offset=.926)
    decoded = [round(h['onset_sample']/FS, 1) for h in probe.heard
               if h['kind'] == 'long' and h.get('status') == 0x43 and not h['provisional']]
    assert decoded == [71.0]
    turn = next((e for e in probe.link_events if e['event'] == 'turn'), None)
    assert turn is not None, (probe.reason, probe.heard[-5:], slots.keyed(probe)[-3:])
    # Live it registered at 75.350; the replay's declared clock reads it 30 ms on.
    assert turn['word'] == 'V27' and abs(turn['at'] / FS - 75.35) < .05
