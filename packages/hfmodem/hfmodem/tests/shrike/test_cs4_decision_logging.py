# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Decoded CS4 is an observation; only ARQ can report the speed decision."""
import pytest

from hfmodem.shrike import arq, spec, traffic
from hfmodem.tests.shrike.p3_arq_support import control, sender


@pytest.mark.parametrize('decision', ['empty', 'qrt-keyed', 'qrt-unkeyed', 'climb', 'repeat'])
def test_rx_cs4_reports_the_actual_arq_decision(decision):
    host, seam = sender(enabled=False)
    fsm = host.arq
    fsm.cfg.p3_cs4_parity = decision == 'repeat'
    if decision == 'empty':
        fsm._outbuf.clear()
        fsm._inflight.breakin = False
    elif decision.startswith('qrt'):
        fsm._inflight.status |= spec.STATUS_QRT
        if decision == 'qrt-keyed':
            fsm._qrt_keyed = fsm._inflight
    elif decision == 'repeat':
        fsm._inflight.breakin = False
    packet = fsm._inflight
    observation = traffic.TrafficLog().control('RX', arq.CS_SPEED_UP, fsm)
    before = len(host.log_lines)
    control(host, 4)
    lines = '\n'.join(observation + host.log_lines[before:])
    assert 'increase TX data speed' not in lines
    if decision == 'empty':
        assert 'queue 0 B, staying at SL1' in lines
        assert fsm.speed_level == 1
    elif decision.startswith('qrt'):
        assert 'RX CS4 ignored: QRT in flight; staying at SL1' in lines
        assert fsm.speed_level == 1 and fsm._inflight is packet
        assert seam.frames == []
    elif decision == 'repeat':
        assert 'is no acknowledgement -> repeat' in lines
        assert fsm.speed_level == 1 and fsm._inflight is packet
    else:
        # The CS4 answers our changeover, so the turn opens at SL3.
        assert 'peer asked for the next level -> SL3' in lines
        assert fsm.speed_level == 3 and fsm._inflight.trial_from == 2
