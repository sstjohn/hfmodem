# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""KB5LZK's emitted CS4, old SL1 repeat, then unread SL2-long windows.

The fixture preserves capture ordering; bytes are synthetic. No post-CS5 peer
response is claimed from a flight in which no CS5 was actually transmitted.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, placement, rxfront, spec
from hfmodem.tests import evidence
from hfmodem.tests.shrike.p3_reply_support import arm_reply, emit_reply, receiving
from hfmodem.tests.shrike.test_v27_arq_emission_opportunity import linked

FIXTURE = Path(__file__).with_name('fixtures') / 'p3-unread-stepdown-1205.json'
CASE = json.loads(evidence.require_input(FIXTURE, allow_module_level=True).read_text())


def packet(a, sl=1, seq=0):
    status = seq | (spec.STATUS_LONG_CYCLE if a.cycle_long else 0)
    a.on_rx_packet(sl, b'synthetic received bytes', status, True,
                   protocol=spec.Protocol.PACTOR3, cycle_long=a.cycle_long)


def trial(*, sl=1, threshold=6, hold='held', seq=0):
    a, io = linked(repeat_gear=0)
    a.cfg.p3_speed_up_after = 1
    a.cfg.p3_max_down = threshold
    a.cfg.p3_maxdown_hold = hold
    packet(a, sl, seq)
    assert io.pending == arq.CS_SPEED_UP
    io.emit()
    a.cfg.p3_speed_up_after = 1000
    return a, io


def complete(a, *, available=True, ticks=1, occupied=False, source=None):
    token = a.begin_receive_opportunity()
    op = a._receive_opportunity
    op.recovery_available = available
    op.occupied = occupied
    op.elapsed_ticks = ticks
    a.qualify_peer(token, a._link_generation, source)
    a.finish_receive_opportunity(token)
    return op


def reply(a, io):
    # The driver answers from the last completed window, then finishes its
    # current opportunity after all readers. Use physical parity as PtcHost does.
    io.send_cs(a._p3_error_reply(count=False))
    io.emit()
    return io.emissions[-1]


def ledger(a):
    return (a.rx_seq, a.rx_progress, a.tx_seq, a.tx_acked_bytes,
            bytes(a._outbuf), a._buffer_raw, a.payload_ledger.wire_pending,
            a.payload_ledger.confirmed)


def test_recorded_long_order_answers_every_slot_and_changes_to_cs5(tmp_path):
    s, tx, live, grid = receiving(tmp_path)
    live.limit = 150 * onair.FS  # Thirty long cycles exceed the short bench's 60 s.
    a = s.host.arq
    a._reset_rx_seq()
    a.cfg.speed_up = 'auto'
    a.cfg.p3_speed_up_after = len(CASE['accepted'])
    a.cfg.repeat_gear = 0
    a.cfg.long_cycle = a.cycle_long = True
    grid.regear(True)
    # Grid translated to the bench's smaller time origin; exact recorded slot
    # numbers and three-base-slot spacing are retained.
    grid.anchor -= CASE['climb']['slot'] * grid.slot_n
    for index, row in enumerate(CASE['accepted']):
        slot = CASE['climb']['slot'] - (2-index)*CASE['cycle_ticks']
        arm_reply(tx, live, grid, slot)
        packet(a, **row)
        word = emit_reply(tx, live)
    assert word + 1 == CASE['climb']['cs']
    arm_reply(tx, live, grid, CASE['old_duplicate']['slot'])
    packet(a, sl=1, seq=0)
    # The first unchanged old packet is the one bounded ordinary CS4 retry.
    assert emit_reply(tx, live) == arq.CS_SPEED_UP
    assert a._p3_climb_from == 1
    a.on_host_data(b'pending outbound bytes')
    before = ledger(a)
    words, slots = [], []
    for n in range(CASE['unread']['count']):
        slot = CASE['unread']['first_slot'] + n*CASE['cycle_ticks']
        token = a.begin_receive_opportunity()
        a.qualify_peer(token, a._link_generation, None)
        arm_reply(tx, live, grid, slot)
        words.append(emit_reply(tx, live))
        slots.append(tx.slots_used[-1])
        # The indexed capture's single hole is much later than the threshold.
        head = CASE['first_unread_header_sample_approx'] + n*180000
        available = not head <= CASE['capture_hole_sample'] < head + 180000
        op = a._receive_opportunity
        op.recovery_available, op.elapsed_ticks = available, 3
        a.finish_receive_opportunity(token)
        assert not op.occupied and not op.crc and not op.qualified
        assert ledger(a) == before
        assert a._p3_rx_errors == n+1 and not a._qrt_pending
        assert a.role == arq.IRS and a.state == arq.State.CONNECTED
    # MAXDown 5: the IRS answers its fifth consecutive failure with CS5.
    assert words == [arq.CS_ACK]*4 + [arq.CS_NAK]*26
    assert slots == list(range(187, 277, 3))
    first_down = words.index(arq.CS_NAK)
    assert (CASE['unread']['first_tx'] + first_down, slots[first_down]) == (115, 199)
    assert a._p3_crc_wait_ticks == 90 and a._dark_windows == 30


@pytest.mark.parametrize('sl', [1, 2, 4])
@pytest.mark.parametrize('seq', range(4))
@pytest.mark.parametrize('threshold', [2, 6, 9])
def test_unread_count_uses_maxdown_and_preserves_parity_and_bytes(sl, seq, threshold):
    a, io = trial(sl=sl, seq=seq, threshold=threshold)
    a.on_host_data(b'queued bytes')
    before = ledger(a)
    for n in range(threshold):
        assert reply(a, io) == (arq.CS_SPEED_UP if n == 0 else seq % 2)
        complete(a)
        assert a._p3_unread_windows == n+1
    assert reply(a, io) == arq.CS_NAK
    assert ledger(a) == before and a._p3_rx_errors == threshold
    assert not a._qrt_pending and a.state == arq.State.CONNECTED


@pytest.mark.parametrize('sl,seq,settled', [(1, 0, True), (1, 1, True), (2, 0, True)])
def test_valid_duplicate_resets_count_but_only_progress_settles_trial(sl, seq, settled):
    a, io = trial()
    for _ in range(5):
        complete(a)
    packet(a, sl, seq)
    io.emit()
    assert a._p3_unread_windows == 0
    assert (a._p3_climb_from is None) == settled
    for _ in range(5):
        complete(a)
        assert reply(a, io) != arq.CS_NAK
    complete(a)
    assert (reply(a, io) == arq.CS_NAK) == (sl > 1 or seq == 0)


@pytest.mark.parametrize('hold', ['held', 'once'])
def test_refused_and_superseded_cs5_keeps_pending_recovery(hold):
    a, io = trial(hold=hold)
    for _ in range(6):
        complete(a)
    io.refuse = True
    io.send_cs(a._p3_error_reply(count=False))
    assert io.pending is None and a._p3_unread_maxdown
    io.refuse = False
    io.send_cs(a._p3_error_reply(count=False))
    io.send_cs(arq.CS_REQUEST)  # Replaced in the queue, never a CS5 emission.
    io.emit()
    assert a._p3_unread_maxdown and not a._p3_unread_down_sent
    assert reply(a, io) == arq.CS_NAK
    assert a._p3_unread_down_sent
    assert a._p3_unread_maxdown
    assert reply(a, io) == arq.CS_NAK


@pytest.mark.parametrize('outcome', ['refused', 'superseded'])
def test_unemitted_cs4_never_arms_recovery(outcome):
    a, io = linked(repeat_gear=0)
    a.cfg.p3_speed_up_after = 1
    io.refuse = outcome == 'refused'
    packet(a)
    if outcome == 'superseded':
        io.send_cs(arq.CS_REQUEST)
        io.emit()
    io.refuse = False
    for _ in range(8):
        complete(a)
    assert a._p3_climb_from is None and a._p3_rx_errors == 8
    assert reply(a, io) == arq.CS_ACK


def test_repeat_policy_cs4_emissions_do_not_restart_unread_budget():
    a, io = trial()
    for _ in range(6):
        a.on_cs_emitted(arq.CS_SPEED_UP)
        complete(a)
    assert reply(a, io) == arq.CS_NAK


@pytest.mark.parametrize('available', [False, True])
def test_presence_reader_crc_breaks_unread_run_without_delivering_bytes(available):
    a, io = trial()
    for _ in range(5):
        complete(a)
    before = ledger(a)
    complete(a, source='tracked SL1 CRC', available=available)
    assert a._p3_unread_windows == 0 and ledger(a) == before
    assert a._p3_climb_from is None  # The bounded request expired before this CRC.
    for _ in range(5):
        complete(a)
        assert reply(a, io) == arq.CS_ACK
    complete(a)
    assert reply(a, io) == arq.CS_NAK


def test_held_cs5_requests_one_level_at_a_time_and_peer_stops_at_floor():
    from hfmodem.tests.shrike.p3_arq_support import control
    from hfmodem.tests.shrike.test_p3_trial_integrity_1126 import _sender

    a, io = trial(sl=4)
    peer, seam = _sender(b'abc', sl=5, seq=1)
    for _ in range(6):
        complete(a)
    # P3-DESC-1217: the sender reduces on CS5 numbers 1, 6, 11 and 16;
    # receiver-side failure accounting remains this lane's unchanged control.
    for expected in [4] * 5 + [3] * 5 + [2] * 5 + [1] * 2:
        assert reply(a, io) == arq.CS_NAK
        control(peer, 5)
        assert peer.arq.speed_level == expected
        assert seam.frames[-1] == (expected, 1, b'abc')
        assert peer.arq.tx_seq == 1 and peer.arq.tx_acked_bytes == 0
        assert peer.arq.payload_ledger.wire_pending == 3
    packet(a, sl=1, seq=0)
    io.emit()
    assert a._p3_climb_from is None and not a.p3_maxdown
    assert reply(a, io) == arq.CS_ACK


@pytest.mark.parametrize('transition', ['_take_link', '_give_link', '_enter_connected'])
def test_roles_and_connections_cancel_trial_recovery(transition):
    a, io = trial()
    for _ in range(5):
        complete(a)
    getattr(a, transition)()
    complete(a)
    assert a._p3_rx_errors == (1 if a.role == arq.IRS else 0)
    assert not a._p3_unread_maxdown


def test_only_cancelled_and_stale_tokens_skip_receive_accounting():
    a, io = trial()
    token = a.begin_receive_opportunity()
    a._receive_opportunity.recovery_available = True
    a.cancel_receive_opportunity(token)
    complete(a, available=False, ticks=7)
    assert a._p3_rx_errors == 7
    token = a.begin_receive_opportunity()
    a._receive_opportunity.recovery_available = True
    a._receive_opportunity.generation -= 1
    a.finish_receive_opportunity(token)
    assert a._p3_rx_errors == 7
    complete(a, ticks=7)
    assert a._p3_rx_errors == 14  # Every crossed short DATA cycle counts once.


def test_emitting_cs4_does_not_erase_the_failed_opportunity():
    a, io = linked(repeat_gear=0)
    a._p3_rx_sl = 1
    token = a.begin_receive_opportunity()
    a._receive_opportunity.recovery_available = True
    a.on_cs_emitted(arq.CS_SPEED_UP)
    a.finish_receive_opportunity(token)
    assert a._p3_rx_errors == 1


def test_confirmed_floor_returns_to_on_grid_repeats(tmp_path):
    s, tx, live, grid = receiving(tmp_path)
    a = s.host.arq
    a._reset_rx_seq()
    a.cfg.speed_up = 'auto'
    a.cfg.p3_speed_up_after = 1
    arm_reply(tx, live, grid, 2)
    packet(a, seq=2)
    assert emit_reply(tx, live) == arq.CS_SPEED_UP
    for _ in range(6):
        complete(a)
    arm_reply(tx, live, grid, 3)
    assert emit_reply(tx, live) == arq.CS_NAK
    a.cfg.speed_up = 'hold'
    arm_reply(tx, live, grid, 4)
    packet(a, seq=2)  # Read the same counter at the floor after our CS5.
    assert emit_reply(tx, live) == arq.CS_ACK
    before = ledger(a)
    for slot in range(5, 15):
        token = a.begin_receive_opportunity()
        a.qualify_peer(token, a._link_generation, None)
        arm_reply(tx, live, grid, slot)
        assert emit_reply(tx, live) == arq.CS_ACK
        a.finish_receive_opportunity(token)
        assert ledger(a) == before and not a._qrt_pending
    assert a._p3_climb_from is None and a._p3_rx_errors == 10


@pytest.mark.parametrize('damage', ['none', 'head', 'tail', 'old', 'empty',
                                   'capture', 'gap', 'key', 'generation', 'iss'])
@pytest.mark.parametrize('long_cycle', [False, True])
def test_driver_marks_only_complete_current_input_available(damage, long_cycle):
    a, io = trial()
    token = a.begin_receive_opportunity()
    op = a._receive_opportunity
    cycle = 180000 if long_cycle else 60000
    row = 600000
    path = (placement.LONG_PATHS if long_cycle else placement.SPEED_PATHS)[1]
    rx = SimpleNamespace(host=SimpleNamespace(arq=a, protocol=spec.Protocol.PACTOR3),
        _p3_presence_form=(a._link_generation, 1), _p3_row0=row,
        _p3_cycle_n=cycle, _p3_presence_gaps=(), _p3_repeat_changeover=False,
        _p3_span=rxfront._frame_span(path), _p3_prekey_crc=None,
        _p3_delivered_at=None, P3_WIDEBAND_RESERVE_S=0.,
        _p3_acquisition_fits=lambda _: False)
    grid = SimpleNamespace(boundary=lambda _: row+cycle-1, _p3_peer=None)
    tx = SimpleNamespace(live=SimpleNamespace(lost=0), slot=1, keyings=(),
                         tx_key_up=None, tx_audio_start=None, tx_end=None)
    begin, end = onair._p3_frame_extent(rx, row)
    origin, stop = begin, end
    if damage == 'head':
        origin += 1
    elif damage == 'tail':
        stop -= 1
    elif damage == 'old':
        origin -= cycle
        stop -= cycle
    elif damage == 'empty':
        stop = origin
    elif damage == 'capture':
        tx.live.lost = 1
    elif damage == 'gap':
        rx._p3_presence_gaps = [(begin+100, begin+101)]
    elif damage == 'key':
        tx.keyings = [(begin+100, begin+101)]
    elif damage == 'generation':
        rx._p3_presence_form = (a._link_generation-1, 1)
    elif damage == 'iss':
        a.role = arq.ISS
    onair._p3_qualify_presence(rx, grid, tx, np.zeros(stop-origin, np.float32), origin)
    assert op.recovery_available == (damage == 'none')
    a.finish_receive_opportunity(token)
    assert a._p3_rx_errors == (0 if damage == 'iss' else 1)
    assert not op.occupied and not op.qualified
