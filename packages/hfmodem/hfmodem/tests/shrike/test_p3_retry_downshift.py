# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bound WS8EOC's recorded SL3 repeat train without settling unacked bytes."""
import hashlib
import json
from pathlib import Path

import pytest

from hfmodem.shrike import arq, p3acquire, rxfront, spec
from hfmodem.tests.shrike.test_tx_gear_hold import BODY, control, sender

FIXTURE = Path(__file__).with_name('fixtures') / 'ws8eoc-speed-0920'


def at_sl3(plain=True):
    """A trial one level up acknowledged by CS4: SL3 from an SL2 reached plainly
    (counter 2), or SL4 from the SL3 the turn opens on behind the break-in's
    CS4, that opening acknowledged by its own CS2 (counter 3)."""
    host, seam = sender(enabled=False)
    if plain:
        host.arq.speed_level = 2
        host.arq._inflight.sl = 2
        control(host, 1)
    else:
        control(host, 4)
        control(host, 2)
    control(host, 4)  # The level accepted; next packet one level up.
    return host, seam


def assert_pending(host, seq=2, credited=23):
    a = host.arq
    assert a.tx_seq == seq
    assert a._buffer_raw == len(BODY) - credited
    assert a._inflight.payload + bytes(a._outbuf) == BODY[credited:]


def test_recorded_ws8eoc_controls_repeat_the_opening_trial_until_cs2_credits_it():
    if not (FIXTURE / 'controls.json').is_file():
        pytest.skip(f'optional recording metadata is not included: {FIXTURE}')
    meta = json.loads((FIXTURE / 'controls.json').read_text())
    path = FIXTURE / 'controls.wav'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['sha256']
    audio = rxfront.load_wav(str(path))
    host, seam = sender(enabled=False)
    n = meta['window_samples']
    for i, row in enumerate(meta['controls']):
        cut = p3acquire.compensate(audio[i*n:(i+1)*n], meta['offset_hz'])
        ev = rxfront.SyncedRx().control_signal_at(cut, meta['local_phase'])
        assert ev is not None and ev.cs + 1 == row['cs']
        host.on_rx_event(ev)
        if i < 2:
            # The second CS4 asks for the opening trial again and credits nothing.
            assert_pending(host, seq=1, credited=0)
        else:
            assert_pending(host, credited=59)
    assert [sl for sl, _, _ in seam.frames] == [3] * 8
    assert [status & 3 for _, status, _ in seam.frames] == [1]*2 + [2]*6
    assert seam.frames[0] == seam.frames[1]
    assert [len(data) for _, _, data in seam.frames] == [59] * 8
    assert host.arq.state == arq.State.CONNECTED


@pytest.mark.parametrize('answered', [True, False])
def test_refused_slots_do_not_spend_either_levels_transmit_budget(answered):
    host, seam = at_sl3()
    a = host.arq
    seam.refuse = True
    for _ in range(4):
        a._on_nak(False, answered=answered)
    assert a.speed_level == 3 and a._inflight.sent_at_level == 1
    seam.refuse = False
    a._on_nak(False, answered=answered)
    assert a.speed_level == 3 and a._inflight.sent_at_level == 2
    seam.refuse = True
    for _ in range(4):
        a._on_nak(False, answered=answered)
    assert a.speed_level == 2 and a._inflight.sent_sl == 3
    assert len(a._inflight.payload) == 59
    assert_pending(host)
    seam.refuse = False
    a._on_nak(False, answered=answered)
    if answered:
        assert a._inflight.sent_sl == 2 and a._inflight.sent_at_level == 1
        assert len(a._inflight.payload) == 23
    else:
        # The peer may have read the field, so it stays whole at its own level.
        assert a._inflight.sent_sl == 3 and len(a._inflight.payload) == 59
    assert_pending(host)


def test_ack_resets_budget_and_settles_only_the_smaller_transmitted_field():
    host, seam = at_sl3()
    for _ in range(3):
        control(host, 2)
    assert host.arq.speed_level == 2
    control(host, 1)  # ACK for counter 2; the next packet is counter 3.
    assert host.arq.tx_seq == 3 and host.arq._inflight.sent_at_level == 1
    assert host.arq._buffer_raw == len(BODY) - 46
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == BODY[46:]
    for _ in range(2):
        control(host, 1)  # Request for counter 3.
    assert seam.frames[-1][0] == 2
    control(host, 1)
    assert seam.frames[-1][0] == 2  # ACK established SL2: no trial remains.


@pytest.mark.parametrize("repeats", [0, 1])
def test_explicit_cs5_drops_immediately_but_never_twice(repeats):
    host, seam = at_sl3()
    for _ in range(repeats):
        control(host, 2)
    control(host, 5)
    assert seam.frames[-1][0] == 2 and host.arq._inflight.sent_at_level == 1
    # P3-DESC-1217: four more CS5s request copies here; the sixth descends.
    for _ in range(4):
        control(host, 5)
        assert seam.frames[-1][0] == 2
        assert_pending(host)
    control(host, 5)
    assert seam.frames[-1][0] == 1
    assert_pending(host)


@pytest.mark.parametrize('long_cycle', [False, True])
def test_real_renderer_downshift_preserves_clock_counter_and_queued_suffix(long_cycle):
    from hfmodem.tests.shrike.test_long_sl1 import PAYLOAD, linked, row

    host, tx = linked(sl=1, long=long_cycle)
    a = host.arq
    a.on_host_data(PAYLOAD)
    ticks = 3 if long_cycle else 1
    host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)
    accepted = len(a._inflight.payload)
    a.on_rx_cs(arq.CS_SPEED_UP)
    seq = a.tx_seq
    for _ in range(2):
        a.on_rx_cs(arq.CS_REQUEST)
    assert a.speed_level == 1 and a.tx_seq == seq
    assert a.cycle_long == long_cycle
    assert a._buffer_raw == len(PAYLOAD) - accepted
    row('trial-fallback', host, tx, PAYLOAD[accepted:])
    assert len(a._inflight.payload) == (36 if long_cycle else 5)
    assert f"pkt {len(a._inflight.payload)}B" in tx.frames[-1][0]


@pytest.mark.parametrize('minimum', [1, 2])
def test_repeated_requests_respect_configured_minimum(minimum):
    host, seam = sender(enabled=False)
    control(host, 4)  # the break-in accepted; the opening SL3 trial, counter 1.
    host.arq.cfg.min_sl = minimum
    for _ in range(26):
        control(host, 1)
    # Class B P3-DESC-1217: MAXTry returns the SL3 opening to SL2; further
    # established repeats wait for CS5 rather than six-copy local descents.
    assert host.arq.speed_level == 2 and host.arq.tx_seq == 1
    control(host, 5)
    assert host.arq.speed_level == minimum and host.arq.tx_seq == 1
    assert min(sl for sl, _, _ in seam.frames) == minimum


@pytest.mark.parametrize('excluded', ['p2', 'entry', 'breakin', 'qrt'])
def test_policy_only_changes_ordinary_p3_trials(excluded):
    host, _ = at_sl3()
    a = host.arq
    if excluded == 'p2':
        host.protocol = spec.Protocol.PACTOR2
    elif excluded == 'qrt':
        a._inflight.status |= spec.STATUS_QRT
    else:
        setattr(a._inflight, excluded, True)
    for _ in range(6):
        a._on_nak(False)
    assert a.speed_level == 3


@pytest.mark.parametrize('attempts', [1, 2, 9])
@pytest.mark.parametrize('plain', [True, False])
def test_maxtry_counts_total_keyed_attempts(attempts, plain):
    host, seam = at_sl3(plain)
    host.arq.cfg.p3_max_try = attempts
    seq = host.arq.tx_seq
    request = 2 - (seq & 1)
    top = 3 if plain else 4
    lower = [top - 1] * (seq - 1)
    for _ in range(attempts - 1):
        control(host, request)
    assert [sl for sl, _, _ in seam.frames] == lower + [top]*attempts
    control(host, request)
    assert host.arq.speed_level == top - 1
    for _ in range(10):
        control(host, request)
    # Class B P3-DESC-1217: only the peer's CS5 takes the next rung.
    assert host.arq.speed_level == top - 1
    control(host, 5)
    assert host.arq.speed_level == top - 2 and host.arq._inflight.trial_from is None
    assert_pending(host, seq, (23 if plain else 59) * len(lower))


def test_acknowledged_trial_establishes_speed_and_next_cs4_starts_new_trial():
    host, seam = at_sl3()
    control(host, 1)  # ACK the first SL3 packet, counter 2.
    assert host.arq.tx_seq == 3 and host.arq._inflight.trial_from is None
    for _ in range(8):
        control(host, 1)  # Request repeat of established counter 3 at SL3.
    assert host.arq.speed_level == 3
    control(host, 5)  # Class B P3-DESC-1217: no unsolicited six-repeat descent.
    assert host.arq.speed_level == 2
    control(host, 4)
    assert host.arq.speed_level == 3 and host.arq._inflight.trial_from == 2
    # CS5 restarted the phase: c0 now requests with CS1, acknowledges CS2.
    control(host, 1)
    control(host, 1)
    assert host.arq.speed_level == 2 and host.arq.tx_seq == 0


def test_refused_first_trial_packet_has_not_spent_an_attempt():
    host, seam = sender(enabled=False)
    host.arq.speed_level = 2
    host.arq._inflight.sl = 2
    control(host, 1)
    seam.refuse = True
    control(host, 4)
    for _ in range(6):
        control(host, 2)
    assert host.arq.speed_level == 3 and host.arq._inflight.sent_at_level == 0
    seam.refuse = False
    control(host, 2)
    control(host, 2)
    assert host.arq.speed_level == 3 and host.arq._inflight.sent_at_level == 2
    control(host, 2)
    assert host.arq.speed_level == 2
    assert_pending(host)
