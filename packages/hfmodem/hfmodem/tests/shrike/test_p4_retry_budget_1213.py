# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import onair
from hfmodem.shrike.p4observation import Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import NO_DECODE_REASON
from hfmodem.shrike.p4turn import CYCLE, Kind, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed
from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
from hfmodem.tests.shrike.test_p4turn import FS, machine, word


@pytest.mark.parametrize('kind', [Kind.WORD, Kind.SHORT, Kind.NORMAL, Kind.BODY, Kind.LONG, Kind.CHIRP])
def test_row34_a_peer_still_keying_keeps_the_link_up_past_the_retry_budget(kind):
    # Row 34, k0078b 1605.36: V27 x30; D repeats chirps x12 then idle
    # x27 over 142.5 s. An unread emission still means the peer is keying.
    turn, _ = machine(data='chirp', ladder_values=(7,))
    turn._short(0, 0)
    turn.keyed()
    # Class B, rows 3/18/46 and FAILDOWN: the held turn descends
    # from A/B to an empty normal offer and then to its chirp floor.
    for _ in range(60):
        at = turn.last.stream_sample + round(.925 * FS)
        emission = replace(word('V27', at).observation, kind=kind, word=None,
                           provisional=True)
        turn.observe(RegisteredObservation(emission, Registered.NEW), now=at)
        turn._next = None
        turn._repeat()
        assert turn.state != State.DOWN and turn.close_context is None
        repeated = turn.decide(at)
        assert repeated is not None and repeated.stream_sample == turn.last.stream_sample + round(CYCLE[turn.last.kind] * FS)
        turn.keyed()
    assert turn.last.kind == Kind.CHIRP and turn.last.payload == b''
    assert turn.retry_budget() == (29, 30) and turn.exhausted_hold is not None


def test_row46_a_v27_run_from_the_peer_never_ends_the_link():
    # Row 46: mon 4000.717-4008.223 walks down under V27; k0078b
    # keys V27 x30. K4MSU-40 15:12Z still keys at 41.610-45.360 s.
    turn, queue = machine(data='chirp')
    queue.on_host_data(b'proposal still queued')
    turn._data(0)
    first = turn.keyed()
    turn._heard = 'V27'
    for _ in range(40):
        at = turn.last.stream_sample + round(3.425 * FS)
        turn.observe(word('V27', at, responds_to=turn.last.stream_sample), now=at + round(.25 * FS))
        turn.silence(at + round(.25 * FS))
        repeated = turn.decide(at + round(.25 * FS))
        assert repeated is not None
        assert (repeated.kind, repeated.status, repeated.payload) == (first.kind, first.status, first.payload)
        assert repeated.stream_sample == turn.last.stream_sample + round(3.75 * FS)
        turn.keyed()
        assert turn.state == State.ISS_DATA and turn.close_context is None
    assert turn.outbox.inflight == first.payload


@pytest.mark.parametrize('state,kind,value,budget', [
    # Policy: unlimited stock requests extends row 30's two taped requests;
    # 30/12 repeats use k0078b V27 x30 / D chirps x12 as patience bounds.
    # Four-cycle grant/hand-back preserves the onair-1001-2104 legacy hold.
    (State.ISS_GRANT, Kind.BODY, None, 4),
    (State.IRS_BREAKIN, Kind.BODY, None, float('inf')),
    (State.ISS_HANDBACK, Kind.BODY, None, 4),
    (State.ISS_LADDER, Kind.SHORT, 49, 30),
    (State.ISS_LADDER, Kind.SHORT, 7, 30),
    # Class B, FAILDOWN / row 16 B1 and row 11 S2 82.470:
    # above-floor data gets three copies; chirp retains the floor bound.
    (State.ISS_DATA, Kind.BODY, None, 3),
    (State.ISS_DATA, Kind.NORMAL, None, 3),
    (State.ISS_DATA, Kind.CHIRP, None, 30),
    (State.ISS_DATA, Kind.LONG, None, 3),
    (State.ISS_CLOSE, Kind.SHORT, 37, 8),
])
def test_repeat_budgets_cover_the_stock_runs(state, kind, value, budget):
    turn, _ = machine(breakin='stock')
    turn.start(0)
    turn.last = replace(turn.keyed(), kind=kind, value=value)
    turn.state = state
    # The test holds the selected form, not start()'s unrelated idle normal.
    turn._data_packet = turn.last if state == State.ISS_DATA else None
    assert turn.retry_budget()[1] == budget


def test_slot_energy_protects_the_link_for_exactly_sixteen_short_cycles():
    # Sixteen no-decode cycles close even when carrier is still recent.
    turn, _ = machine()
    receiver = SimpleNamespace(live_onsets=[], live_events=[
        dict(event='peer extent', at=FS, reason='burst'),
        dict(event='peer extent', at=2 * FS, reason='unheard'),
    ])
    assert not onair._p4_peer_silent(turn, receiver, 15, 21 * FS - 1)
    assert onair._p4_peer_silent(turn, receiver, 16, 21 * FS - 1)
    assert onair._p4_peer_silent(turn, receiver, 16, 21 * FS)
    assert not onair._p4_peer_silent(turn, receiver, 15, 21 * FS)


def test_slot_energy_keeps_an_exhausted_sender_keying():
    turn, _ = machine(data='chirp', ladder_values=(7,))
    turn._short(0, 0)
    turn.keyed()
    turn.repeats = 40
    receiver = SimpleNamespace(live_onsets=[], live_events=[
        dict(event='peer extent', at=round(.925 * FS), reason='burst')])
    onair._p4_peer_activity(turn, receiver)
    turn._repeat()
    assert turn.state != State.DOWN
    assert turn.keyed().stream_sample == round(1.25 * FS)


@pytest.mark.parametrize('managed', [False, True])
@pytest.mark.parametrize('expiry', ['silence', 'timer'])
def test_a_keying_peer_does_not_extend_the_four_cycle_handback_hold(managed, expiry):
    # Class B / row 18 and standing rule: onair-1001-2104's old
    # four-cycle close was our own policy, without a stock closing tape.
    turn, _ = machine(data='body', managed_application=managed)
    turn._body(0, 0x40, State.ISS_HANDBACK)
    turn.keyed()
    assert turn._hold_until == round(4 * 1.25 * FS)
    for _ in range(3):
        at = turn.last.stream_sample + round(.925 * FS)
        turn.peer_emitted(at)
        turn.silence(at + round(.25 * FS))
        repeated = turn.decide(at + round(.25 * FS))
        assert repeated is not None and repeated.state == State.ISS_HANDBACK
        assert repeated.stream_sample == turn.last.stream_sample + round(1.25 * FS)
        turn.keyed()
        assert turn.close_context is None
    at = turn.last.stream_sample + round(.925 * FS)
    turn.peer_emitted(at)
    if expiry == 'silence':
        turn.silence(at + round(.25 * FS))
    following = turn.decide(at + round(.25 * FS))
    assert following is not None and following.stream_sample == round(4 * 1.25 * FS)
    assert (following.kind, following.status, following.payload, following.state) == (
        Kind.NORMAL, 0, b'', State.ISS_HOLD)
    assert turn.close_context is None


def test_silence_still_ends_a_link_with_a_silent_peer():
    stream = Stream(np.zeros(60 * FS))
    stream.pos = round(.758 * FS)
    tx = Tx(stream)
    tx.p4_link_options.p4_link_timeout = 60
    onair._run_p4_link(tx, stream, onair._MasterGrid(
        0, round(1.25 * FS), 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    assert tx.p4_probe.reason == NO_DECODE_REASON
    decisions = [e for e in tx.p4_probe.link_events if e['event'] == 'Decision']
    assert len(decisions) == 16
    assert decisions[-1]['at'] < round(21 * FS)


def test_k4msu_1512_is_still_up_at_40993():
    # K4MSU-40 12-13 15:12Z: V27 at 40.362, then four more at
    # 41.610-45.360; the flight's retry-budget link-down at 40.993 is false.
    name = 'k4msu-40-1213-1512'
    capture = 'onair-20261213T151245347083Z-3984e006-ae2f-4be1-b017-77c7fb258963'
    with patch.dict(flights.CAPTURES, {name: capture}), patch.dict(owed.FLIGHTS, {name: 46}), \
            patch.dict(flights._cache, clear=True):
        probe = owed.replay(name, owed.BASE)
    decisions = [e for e in probe.link_events if e['event'] == 'Decision']
    assert any(e['at'] >= round(40.993 * FS) and e['state'] != State.DOWN for e in decisions)
    assert probe.reason != 'retry budget exhausted'
    assert all(e['state'] != State.DOWN for e in decisions if e['at'] <= round(40.993 * FS))

    # The fresh decoder can read a different greeting. Replay the flight's
    # actual unread branch too: eight v7 keys after the 31.009 Y27, then
    # DOWN at 40.993 despite that emission being less than 20 s old.
    recorded = json.loads(require_input(OPERATOR_DATA / 'captures' / capture / 'p4-probe.json').read_text())
    failed = next(e for e in recorded['link_events']
                  if e['event'] == 'Decision' and e['reason'] == 'retry budget exhausted')
    peer = max(recorded['heard'], key=lambda h: h['onset_sample'])
    tail = [e for e in recorded['emissions']
            if e.get('kind') == Kind.SHORT and peer['onset_sample'] < e['audio_start'] < failed['at']]
    assert failed['at'] == 1967643 and len(tail) == 8
    turn, _ = machine(data='long')
    turn.seed_opening(tail, [], values=recorded['config']['p4_opening'])
    turn.repeats = len(tail) - 1
    turn._peer_emission_at = peer['onset_sample']
    turn._repeat(failed['at'])
    assert turn.state != State.DOWN
    assert turn.decide(failed['at']).stream_sample == tail[-1]['audio_start'] + round(1.25 * FS)
