# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A read's CPU accounting must not become a scheduling clock."""

import numpy as np
import pytest

from hfmodem.shrike import onair, p4breakintx
from hfmodem.shrike.p4receiver import P4Receiver
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx


def test_read_reports_wait_separately_without_changing_bytes_or_decisions(monkeypatch, capsys):
    audio = np.zeros(5 * FS)
    onset = round(.923 * FS)
    body = p4breakintx.changeover_packet(b'hello', 0)
    audio[onset:onset + len(body)] = body
    original = P4Receiver.read_partial
    outcomes = []
    for cpu_cost in (.003, .010):
        wall, cpu = [0.], [0.]

        def read(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            wall[0] += .010
            cpu[0] += cpu_cost
            return result

        with monkeypatch.context() as patch:
            patch.setattr(onair.time, 'perf_counter', lambda: wall[0])
            patch.setattr(onair.time, 'thread_time', lambda: cpu[0])
            patch.setattr(P4Receiver, 'read_partial', read)
            stream = Stream(audio)
            tx = Tx(stream)
            tx.p4_link_options.p4_rx_timing_trace = True
            delivered = []
            tx.p4_link_host.deliver = delivered.append
            onair._run_p4_link(tx, stream, onair._MasterGrid(
                0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
        decisions = [row for row in tx.p4_probe.link_events if row['event'] == 'Decision']
        reads = [row for row in decisions if row['work_ms'].get('read_partial')]
        assert reads
        for row in reads:
            assert row['work_cpu_ms']['read_partial'] == pytest.approx(
                row['work_ms']['read_partial'] * cpu_cost / .010)
            assert row['work_wait_ms']['read_partial'] == pytest.approx(
                row['work_ms']['read_partial'] - row['work_cpu_ms']['read_partial'])
        spans = [row for row in tx.p4_probe.timing_trace if row['stage'] == 'read_partial']
        assert spans and all(row['thread_cpu_s'] == pytest.approx(cpu_cost) for row in spans)
        outcomes.append((delivered, tx.p4_probe.emissions,
                         [(r['at'], r['proposed_at'], r['reason']) for r in decisions]))
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][0] == [b'hello']
    output = capsys.readouterr().out
    assert 'read_partial_cpu=3.0ms read_partial_wait=7.0ms' in output
    assert 'read_partial_cpu=10.0ms read_partial_wait=0.0ms' in output
