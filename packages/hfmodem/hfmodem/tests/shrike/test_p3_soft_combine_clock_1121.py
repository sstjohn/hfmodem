# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The held-field search pays for its lag before the next DAC notice."""
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p3rx, placement, rx, rxfront
from hfmodem.tests.shrike.p3_cycle_support import scene


@pytest.mark.wall_clock
def test_slow_trellis_cuts_and_resumes_in_live_hold_loop(tmp_path, monkeypatch, capsys):
    s, tx, grid, live = scene(tmp_path, monkeypatch, old_long=True, allow_long=True)
    r, a = s.rx, s.host.arq
    period = 180000
    answer = round(onair.P3_COMB_LONG_REPLY_S * onair.FS)
    row = grid.boundary(0) - answer + 4320
    a.cfg.speed_up = 'hold'
    a.cfg.p3_max_down = 30
    a._rx_seen, a._expected_seq, a._p3_rx_sl = True, 2, 2
    r._p3_row0, r._p3_cycle_n = row - period, period
    r._p3_delivered_at = row - 2 * period
    r._p3_clock_role = arq.IRS
    r.sync.packet_level = 2
    r._p3_span = rxfront._frame_span(placement.LONG_PATHS[2])
    grid.sessrx = r
    tx.p4_probe = None
    live.flush_to(grid.boundary(0) - 9000)
    reads, snapshots, keyed = [], [], []
    search = p3rx.ProjectedMemory.search
    cycle = r.new_cycle
    render = tx._render_p3_control

    def search_trace(memory, *args, **kwargs):
        before = memory._pending[0] if memory._pending else None
        result = search(memory, *args, **kwargs)
        snapshots.append((before, memory._pending[0] if memory._pending else None,
                          memory.trials, memory.cut))
        return result

    def decode(cells, path):
        reads.append(np.asarray(cells).copy())
        live.spend(round(.045 * onair.FS))
        return b'', False

    def sweep(audio):
        if keyed and not r._tracked_only:
            live.spend(round(.300 * onair.FS))

    def next_cycle():
        cycle()
        if len(keyed) >= 6:
            a.on_host_abort()

    def emitted(word, **kwargs):
        before = tx.n
        target = tx.key_instant(grid, tx.slot)
        got = render(word, **kwargs)
        if tx.n != before:
            if not keyed:
                r._p3_row0 = tx.tx_audio_start - answer + 4320
                r._p3_delivered_at = r._p3_row0 - period
                r.p3_combine.clear()
            keyed.append((tx.tx_audio_start, target))
        return got

    monkeypatch.setattr(onair.time, 'perf_counter', lambda: live.now / onair.FS)
    monkeypatch.setattr(rx, 'decode_frame_softs', decode)
    monkeypatch.setattr(p3rx.ProjectedMemory, 'search', search_trace)
    monkeypatch.setattr(r, 'deep_scan', sweep)
    monkeypatch.setattr(r, 'new_cycle', next_cycle)
    monkeypatch.setattr(tx, '_render_p3_control', emitted)
    monkeypatch.setattr(a, 'on_host_connect', lambda *args: None)
    monkeypatch.setattr(onair, '_MasterGrid', lambda *args, **kwargs: grid)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *args, **kwargs: None)
    monkeypatch.setattr(onair, '_read_ahead', lambda *args, **kwargs: None)
    for name in ('feed', 'upgrade_scan', 'flush', 'acquire_ahead'):
        monkeypatch.setattr(r, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(r, 'control_signal_in', lambda *args, **kwargs: (None, None))
    args = onair.build_parser().parse_args(['--mycall', 'W9SSJ', '--hold', '8'])
    identity = SimpleNamespace(cw_call='W9SSJ', closing_required=lambda *args, **kwargs: False)
    onair._drive_session(args, tx=tx, host=s.host, sessrx=r, live=live, rig=None,
                         dx='RECORDED', reply=None, outdir=tmp_path, identity=identity)
    output = capsys.readouterr().out
    hold_output = output.split('** CONNECTED', 1)[-1]
    assert len(keyed) >= 4 and all(actual == target for actual, target in keyed)
    assert reads and any(cut for _, _, _, cut in snapshots), (snapshots, output)
    assert any(previous[1] is current[0] and previous[1] is not None
               for previous, current in zip(snapshots, snapshots[1:]))
    assert 'past the DAC\'s notice' not in output
    assert 'BEHIND_THE_GRID' not in output
    assert 'BEHIND THE GRID' not in hold_output, hold_output
    assert '[p3 timing]' in output and 'combine=' in output and 'combine(hyp,cut)=' in output
