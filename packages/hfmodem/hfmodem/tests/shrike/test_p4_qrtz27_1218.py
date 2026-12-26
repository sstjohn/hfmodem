# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ctrl-G under the peer's Z27: resolve the refusal first, then close (rows 47–51)."""
from types import SimpleNamespace

import pytest

from hfmodem.shrike.operator_qrt import OperatorQrt, QrtStop
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4_cutcount_1218 import recording, row_at, seed
from hfmodem.tests.shrike.test_p4_emptyz_1218 import C1, VE3KPG
from hfmodem.tests.shrike.test_p4_qrtfix_1218 import refused_chirp
from hfmodem.tests.shrike.test_p4turn import FS, word

# VE3KPG-40 12-18 15:46Z: the 0x20 bodies keyed after Ctrl-G under the open
# refusal of the empty c2 offer.
CLOSES = (78.792042, 81.292042, 82.542042, 86.292042, 87.542042, 88.792042)


def n(seconds):
    return round(seconds*FS)


def test_record_close_bodies_that_bypassed_the_refusal_each_drew_z27():
    probe = recording(VE3KPG)[1]
    bodies = [row_at(VE3KPG, t) for t in CLOSES]
    assert [(b['kind'], b['status'], b['payload']) for b in bodies] == [('body', 0x20, '')]*6
    answers = {}
    for h in probe['heard']:
        if h.get('kind') == 'word' and not h['provisional'] and h['outcome'] != 'extended':
            answers.setdefault(h['responds_to'], set()).add(
                (h['word'], h['onset_sample']-h['responds_to']))
    drawn = [answers.get(b['audio_start']) for b in bodies]
    # Rule 2: the peer's previous word again is "nothing taken", at +0.925.
    assert all(d is None or {w for w, _ in d} == {'Z27'} for d in drawn)
    assert sum(d is not None for d in drawn) == 5
    assert all(abs(lag-n(.925)) < n(.01) for d in drawn if d for _, lag in d)


def refused_offer():
    """Replay c1 (T27, X27), the empty c2 offer, and its Z27, unkeyed after."""
    turn, queue, source, _ = seed(row_at(VE3KPG, C1), tail=b'')
    turn._heard = 'T27'
    for name in ('T27', 'X27'):
        sent = turn.last
        at = sent.stream_sample+n(3.425)
        turn.observe(word(name, at, responds_to=sent.stream_sample), now=at+n(.25))
        if turn._next is None:
            turn.silence(turn._own_slot()-turn.lead)
        turn.keyed()
    fill = turn.last
    assert (fill.kind, fill.status, fill.payload, fill.purpose) == (Kind.LONG, 0x42, b'', 'fill')
    at = fill.stream_sample+n(3.425)
    turn.observe(word('Z27', at, responds_to=fill.stream_sample), now=at+n(.25))
    return turn, queue, fill, at+n(.26)


def operator(turn, at):
    tx = SimpleNamespace(live=SimpleNamespace(pos=at), settle=.037)
    tx.live.sample_now = lambda: tx.live.pos
    qrt = OperatorQrt(tx, 'W9SSJ', clock=lambda: tx.live.pos/FS)
    qrt.request(watchdog=False)
    qrt.service(turn=turn)
    return tx, qrt


def key_turn_back(turn, fill, now):
    back = turn.decide(now)
    if back is None:
        turn.silence(now)
        back = turn.decide(now)
    assert (back.kind, back.status, back.payload, back.state) == (
        Kind.NORMAL, 0x42, b'', State.ISS_HOLD)
    assert back.stream_sample == fill.stream_sample+n(3.75)
    turn.keyed()
    return back


def test_ctrl_g_under_a_refused_empty_offer_keys_the_turn_back_not_a_bypassing_close():
    turn, _, fill, now = refused_offer()
    operator(turn, now)
    assert turn.close_held and turn.close_context is None
    key_turn_back(turn, fill, now)
    assert turn.operator_close_keyed is None


def test_peer_taking_the_turn_back_draws_the_receiver_close():
    # Row 43 then row 47: the peer asks on the offer; as receiver we key
    # Y27 + 0x20 in its answer slot, never on our own raster.
    turn, _, fill, now = refused_offer()
    operator(turn, now)
    back = key_turn_back(turn, fill, now)
    at = back.stream_sample+n(.925)
    turn.observe(word('Y27', at, responds_to=back.stream_sample, extent=.8),
                 now=at+n(.26))
    assert turn.state not in (State.ISS_HOLD, State.ISS_CLOSE)
    close = turn.decide(at+n(.26))
    assert (close.kind, close.status, close.payload, close.state) == (
        Kind.BODY, 0x20, b'', State.ISS_CLOSE)
    assert not turn.close_held


def test_x27_to_the_turn_back_resolves_the_refusal_and_the_close_completes():
    # Rows 48/49/51: 0x20 draws X27, v37 1.250 s later draws V27.
    turn, _, fill, now = refused_offer()
    _, qrt = operator(turn, now)
    back = key_turn_back(turn, fill, now)
    at = back.stream_sample+n(.925)
    turn.observe(word('X27', at, responds_to=back.stream_sample), now=at+n(.2))
    close = turn.decide(back.stream_sample+n(1.25)-turn.lead)
    assert (close.kind, close.status, close.state) == (Kind.BODY, 0x23, State.ISS_CLOSE)
    assert close.stream_sample == back.stream_sample+n(1.25)
    turn.keyed()
    at = close.stream_sample+n(.925)
    turn.observe(word('X27', at, responds_to=close.stream_sample), now=at+n(.25))
    turn.silence(at+n(.25))
    final = turn.decide(close.stream_sample+n(1.25)-turn.lead)
    assert (final.kind, final.value) == (Kind.SHORT, 37)
    turn.keyed()
    at = final.stream_sample+n(.925)
    turn.observe(word('V27', at, responds_to=final.stream_sample), now=at+n(.25))
    assert turn.reason == 'close acknowledged' and at-qrt.sample < n(30.)


def test_z27_held_through_the_turn_back_stops_locally_with_an_honest_line(capsys):
    turn, _, fill, now = refused_offer()
    tx, qrt = operator(turn, now)
    back = key_turn_back(turn, fill, now)
    at = back.stream_sample+n(.925)
    turn.observe(word('Z27', at, responds_to=back.stream_sample), now=at+n(.25))
    assert turn.close_held
    following = turn.decide(at+n(.26))
    assert following is None or not (following.kind == Kind.BODY and following.status == 0x20)
    tx.live.pos = qrt.sample+n(qrt.protocol_s)+1
    with pytest.raises(QrtStop):
        qrt.check()
    qrt.report()
    qrt.report()
    out = capsys.readouterr().out
    assert out.count('QRT never keyed: the peer kept refusing our last packet (Z27)') == 1
    assert out.count('QRT not confirmed in 30 s; stopped locally') == 1
    assert tx.live.pos-qrt.sample < n(30.)


def test_ctrl_g_before_any_refusal_still_closes_at_once():
    turn, _, source, _ = seed(row_at(VE3KPG, C1), tail=b'')
    sent = turn.last
    at = sent.stream_sample+n(3.425)
    turn.observe(word('X27', at, responds_to=sent.stream_sample), now=at+n(.25))
    operator(turn, at+n(.26))
    close = turn.decide(at+n(.26))
    assert (close.kind, close.status, close.state) == (Kind.BODY, 0x22, State.ISS_CLOSE)
    assert not turn.close_held


def test_refused_source_turn_passing_to_the_peer_draws_the_receiver_close():
    # 02:55Z c2 chirp under Z27; the refusal is pending when the peer takes
    # the turn. Row 47: the receiver's close is Y27 + 0x20 in its answer slot.
    turn, queue, source, requested = refused_chirp()
    operator(turn, requested)
    assert turn.close_held
    retry = turn.decide(turn._next.stream_sample-turn.lead)
    assert (retry.kind, retry.payload) == (Kind.CHIRP, source)
    turn.keyed()
    turn.state = State.IRS_ANSWER
    close = turn.decide(retry.stream_sample+n(3.5))
    assert (close.kind, close.status, close.state) == (Kind.BODY, 0x20, State.ISS_CLOSE)
    assert not turn.close_held and queue.tx_acked_bytes == 0
