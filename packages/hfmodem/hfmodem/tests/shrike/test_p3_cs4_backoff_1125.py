# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Failed CS4 trials must not spend the same short clean run indefinitely."""
import types

import pytest

from hfmodem.shrike import arq, spec
from hfmodem.tests.shrike.p3_arq_support import linked


def receiver(sl=1):
    fsm, io = linked(deferred=False)
    io.protocol, io.app = spec.Protocol.PACTOR3, types.SimpleNamespace()
    fsm.speed_level = sl
    fsm.cfg.p3_speed_up_after = 3  # Explicit cadence override; default is now two.
    return fsm, io


def packet(fsm, io, sl, *, good=True, flags=0, seq=None):
    if seq is None:
        seq = fsm._expected_seq
    before = len(io.controls)
    fsm.on_rx_packet(sl, b'abc', seq | flags, good,
                     protocol=spec.Protocol.PACTOR3, cycle_long=False)
    assert len(io.controls) == before + 1
    return io.controls[-1]


def clean_run(fsm, io, sl, count):
    words = [packet(fsm, io, sl) for _ in range(count)]
    assert words == [arq.CS_ACK] * (count - 1) + [arq.CS_SPEED_UP]
    assert fsm._p3_climb_from == sl


def failed_trial(fsm, io, sl):
    assert fsm._p3_climb_from == sl
    packet(fsm, io, sl + 1, good=False)
    assert fsm._p3_climb_from == sl
    assert packet(fsm, io, sl) == arq.CS_ACK


def backed_off(fsm, io, sl):
    clean_run(fsm, io, sl, 3)
    failed_trial(fsm, io, sl)
    # The fallback already supplied the first clean packet of the re-ask run.
    clean_run(fsm, io, sl, 2)
    failed_trial(fsm, io, sl)
    clean_run(fsm, io, sl, 5)


@pytest.mark.parametrize('policy', ['current', 'stock'])
def test_reasks_after_failed_trials_require_3_6_12_clean_packets(policy):
    fsm, io = receiver()
    fsm.cfg.p3_speed_policy = policy
    backed_off(fsm, io, 1)
    failed_trial(fsm, io, 1)
    clean_run(fsm, io, 1, 11)


def test_successful_climb_resets_backoff():
    fsm, io = receiver()
    backed_off(fsm, io, 1)
    clean_run(fsm, io, 2, 3)
    failed_trial(fsm, io, 2)
    clean_run(fsm, io, 2, 2)


@pytest.mark.parametrize('first_seq', range(4))
def test_old_level_duplicates_preserve_the_delayed_trial_ack(first_seq):
    """KB5LZK 12-03 05:50Z: CS4, two SL1 repeats, then SL2 asking long."""
    fsm, io = receiver()
    fsm._expected_seq = first_seq
    clean_run(fsm, io, 1, 3)
    delivered = bytes(io.delivered)
    for _ in range(2):
        assert packet(fsm, io, 1, seq=fsm.rx_seq) == arq.CS_ACK
    assert bytes(io.delivered) == delivered
    assert fsm._p3_climb_from == 1 and not fsm._p3_climb_tried
    assert packet(fsm, io, 2, flags=spec.STATUS_LONG_CYCLE) == arq.CS_ACK
    assert fsm.cycle_request is None and not fsm.cycle_long
    assert fsm._p3_climb_from is None
    assert packet(fsm, io, 2, flags=spec.STATUS_LONG_CYCLE) == arq.CS_CYCLE_TOG
    assert fsm.cycle_request is True


def test_fall_to_another_level_preserves_failed_acquisition_history():
    fsm, io = receiver(2)
    backed_off(fsm, io, 2)
    packet(fsm, io, 3, good=False)
    assert packet(fsm, io, 1) == arq.CS_ACK
    assert (fsm._p3_cs4_backoff_sl, fsm._p3_cs4_failures) == (2, 3)
    clean_run(fsm, io, 1, 11)  # The fallback supplied the first fresh credit.


@pytest.mark.parametrize('repeated', [False, True])
def test_end_of_turn_never_draws_cs4(repeated):
    fsm, io = receiver()
    fsm.cfg.repeat_gear = 2 if repeated else 0
    if not repeated:
        assert [packet(fsm, io, 1) for _ in range(2)] == [arq.CS_ACK] * 2
    seq = fsm._expected_seq
    assert packet(fsm, io, 1, flags=spec.STATUS_CHANGEOVER, seq=seq) == arq.CS_ACK
    if repeated:
        for _ in range(4):
            assert packet(fsm, io, 1, flags=spec.STATUS_CHANGEOVER, seq=seq) == arq.CS_ACK
    assert not fsm._breakin_pending
    assert fsm._p3_climb_from is None


def test_climbs_without_failures_keep_the_configured_clean_run():
    fsm, io = receiver()
    fsm.cfg.p3_speed_up_after = 4
    clean_run(fsm, io, 1, 4)
    clean_run(fsm, io, 2, 4)
    clean_run(fsm, io, 3, 4)
    failed_trial(fsm, io, 3)
    clean_run(fsm, io, 3, 3)
    failed_trial(fsm, io, 3)
    clean_run(fsm, io, 3, 7)


def test_ignored_asks_expire_and_need_fresh_clean_evidence():
    fsm, io = receiver()
    fsm.cfg.repeat_gear = 2
    clean_run(fsm, io, 1, 3)
    for failure, delay in ((1, 3), (2, 6), (3, 12)):
        seq = fsm.rx_seq
        assert [packet(fsm, io, 1, seq=seq) for _ in range(3)] == [arq.CS_ACK]*3
        assert fsm._p3_climb_from is None and fsm._p3_cs4_failures == failure
        clean_run(fsm, io, 1, delay)


def test_repeat_gear_cannot_bypass_failed_trial_backoff():
    fsm, io = receiver()
    fsm.cfg.repeat_gear = 2
    backed_off(fsm, io, 1)
    failed_trial(fsm, io, 1)
    seq = fsm._expected_seq
    assert packet(fsm, io, 1, seq=seq) == arq.CS_ACK
    assert fsm._p3_cs4_failures == 3
    for _ in range(12):
        assert packet(fsm, io, 1, seq=seq) == arq.CS_ACK
    assert fsm._clean_run == 2  # Duplicates supplied no credit and erased none.
    clean_run(fsm, io, 1, 10)


def test_unread_changeover_preserves_peer_stint_backoff():
    fsm, io = receiver()
    backed_off(fsm, io, 1)
    failed_trial(fsm, io, 1)
    assert packet(fsm, io, 1) == arq.CS_ACK
    assert fsm._p3_cs4_failures == 3
    fsm.on_host_breakin()
    fsm.on_rx_packet(1, b'abc', fsm._expected_seq, True,
                     protocol=spec.Protocol.PACTOR3, cycle_long=False)
    fsm.on_cycle()
    assert fsm.role == arq.ISS and fsm.unconfirmed_breakin
    for _ in range(fsm.cfg.p3_breakin_tries):
        fsm.on_cycle()
    assert fsm.role == arq.IRS
    assert (fsm._p3_cs4_backoff_sl, fsm._p3_cs4_failures) == (1, 3)
    assert packet(fsm, io, 1) == arq.CS_ACK
    clean_run(fsm, io, 1, 12)
