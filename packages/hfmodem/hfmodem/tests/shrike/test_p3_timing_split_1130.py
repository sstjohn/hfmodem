# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Control compute excludes synchronous TX, and hold totals include the tail."""
import builtins
import re
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, spec
from hfmodem.tests.shrike.p3_cycle_support import scene


def test_control_accounts_synchronous_sink_delay(tmp_path, monkeypatch):
    s, tx, grid, live = scene(tmp_path, monkeypatch)
    monkeypatch.setattr(onair.time, 'perf_counter', lambda: live.now / onair.FS)
    s.rx._p3_stage_ms = {}
    live.flush_to(grid.boundary(0) - 10000)
    sink = live.transmit
    waits = []

    def delayed_sink(*args, **kwargs):
        start = live.now
        result = sink(*args, **kwargs)
        live.spend(960)  # 20 ms synchronous hardware completion delay.
        waits.append((live.now - start) / onair.FS * 1000)
        return result

    def control(*args):
        live.spend(240)  # 5 ms of control computation, outside hardware calls.
        tx._send_p3_control(arq.CS_ACK)
        return None, None

    monkeypatch.setattr(live, 'transmit', delayed_sink)
    monkeypatch.setattr(s.rx, 'control_signal_in', control)
    onair._read_held_window(live, grid, tx, s.rx, 0, np.zeros(0), live.pos)
    assert waits and waits[0] >= 20
    emit = s.rx._p3_control_emit_wait_ms
    total = sum(s.rx._p3_stage_ms['control'])
    assert emit >= waits[0]
    assert total - emit == pytest.approx(5, abs=.001)
    # A TX outside the measured control read must not contaminate its split.
    before = emit
    tx.aim(grid, 1)
    tx._send_p3_control(arq.CS_ACK)
    assert s.rx._p3_control_emit_wait_ms == before


@pytest.mark.parametrize('protocol', [spec.Protocol.PACTOR1, spec.Protocol.PACTOR3])
def test_hold_logs_split_backlog_and_complete_tail(tmp_path, monkeypatch, capsys,
                                                  protocol):
    s, tx, grid, live = scene(tmp_path, monkeypatch)
    monkeypatch.setattr(onair.time, 'perf_counter', lambda: live.now / onair.FS)
    s.host.protocol = grid.protocol = protocol
    tx.p4_probe = None
    live.flush_to(grid.boundary(0) - 9000)
    cycle = s.rx.new_cycle
    cycles = []
    printed = []
    original_print = builtins.print

    def observed_print(*args, **kwargs):
        line = str(args[0]) if args else ''
        if ' timing] ' in line:
            printed.append((line, live.now, max(0, live.samples - live.pos)))
        original_print(*args, **kwargs)

    monkeypatch.setattr(builtins, 'print', observed_print)

    def next_cycle():
        cycle()
        cycles.append(live.now)
        if len(cycles) >= 3:
            s.host.arq.on_host_abort()

    def control(*args):
        live.spend(240)
        return None, None

    monkeypatch.setattr(s.rx, 'new_cycle', next_cycle)
    monkeypatch.setattr(s.host.arq, 'on_host_connect', lambda *args: None)
    monkeypatch.setattr(onair, '_MasterGrid', lambda *args, **kwargs: grid)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *args, **kwargs: None)
    monkeypatch.setattr(onair, '_read_ahead', lambda *args, **kwargs: None)
    for name in ('feed', 'deep_scan', 'upgrade_scan', 'acquire_ahead'):
        monkeypatch.setattr(s.rx, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(s.rx, 'flush', lambda: live.spend(1440))  # 30 ms after print.
    monkeypatch.setattr(s.rx, 'control_signal_in', control)
    args = onair.build_parser().parse_args(['--mycall', 'W9SSJ', '--hold', '4'])
    identity = SimpleNamespace(cw_call='W9SSJ', closing_required=lambda *a, **kw: False)
    onair._drive_session(args, tx=tx, host=s.host, sessrx=s.rx, live=live,
                         rig=None, dx='RECORDED', reply=None, outdir=tmp_path, identity=identity)
    output = capsys.readouterr().out
    tag = 'p1' if protocol == spec.Protocol.PACTOR1 else 'p3'
    holds = re.findall(rf'\[{tag} timing\] hold (\d+),.*', output)
    assert holds, output
    for line in output.splitlines():
        if f'[{tag} timing] hold ' in line:
            fields = {key: sum(map(float, value.split('+'))) for key, value in
                      re.findall(r'(control|compute|emit_wait)=([\d.+]+)ms', line)}
            assert fields.keys() == {'control', 'compute', 'emit_wait'}, line
            assert fields['compute'] + fields['emit_wait'] == pytest.approx(fields['control'], abs=.03)
            entry = re.search(r'backlog_entry=(\d+) samples \(([\d.]+)ms\)', line)
            assert entry, line
            assert float(entry[2]) == pytest.approx(int(entry[1]) / onair.FS * 1000, abs=.01)
    posts = re.findall(rf'\[{tag} timing\] post hold (\d+); total=([\d.]+)ms; '
                       r'backlog_exit=(\d+) samples \(([\d.]+)ms\)', output)
    assert [row[0] for row in posts] == holds
    for _, total, backlog, ms in posts:
        assert float(total) >= 30
        assert float(ms) == pytest.approx(int(backlog) / onair.FS * 1000, abs=.01)
    post_times = [(now, backlog) for line, now, backlog in printed if '] post hold ' in line]
    # The first new_cycle belongs to connection setup, before hold entry.
    for start, (_, total, backlog, _), (end, expected_backlog) in zip(
            cycles[1:], posts, post_times):
        assert float(total) == pytest.approx((end - start) / onair.FS * 1000, abs=.01)
        assert int(backlog) == expected_backlog
    for (line, before_tail, _), (_, after_tail, _) in zip(printed[::2], printed[1::2]):
        assert '] hold ' in line
        assert after_tail - before_tail >= 1440


def test_capture_backlog_uses_driver_cursor_and_discard_floor():
    live = SimpleNamespace(samples=1000, pos=400, _floor=500)
    assert onair._capture_backlog(live) == 500
    live.pos = 700  # Includes the unconsumed tail of a partially read block.
    assert onair._capture_backlog(live) == 300
    live.pos = 1100
    assert onair._capture_backlog(live) == 0
    assert onair._capture_backlog(None) == 0


def test_nested_emission_waits_count_once():
    clock = [0.0]
    rx = SimpleNamespace(_p3_control_timing=True, _p3_control_emit_wait_ms=0.0)

    def inner():
        clock[0] += .010
        return 'inner'

    def outer():
        clock[0] += .005
        return onair._p3_emit_wait(rx, inner)

    real = onair.time.perf_counter
    onair.time.perf_counter = lambda: clock[0]
    try:
        assert onair._p3_emit_wait(rx, outer) == 'inner'
    finally:
        onair.time.perf_counter = real
    assert rx._p3_control_emit_wait_ms == pytest.approx(15)
    assert rx._p3_control_timing


def test_held_window_without_a_timed_hold_sets_no_flag():
    rx = SimpleNamespace(host=SimpleNamespace(protocol=spec.Protocol.PACTOR3), cs_seen=False)
    raster = SimpleNamespace(sending=False)
    onair._read_held_window(None, raster, None, rx, 0, np.zeros(0), 0)
    assert not hasattr(rx, '_p3_control_timing')


class _AnswersEverything:
    """A receiver fake whose every missing attribute is a callable."""

    def __getattr__(self, name):
        return lambda *a, **k: None


def test_emission_wait_passes_through_a_receiver_that_answers_everything():
    rx = _AnswersEverything()
    assert onair._p3_emit_wait(rx, lambda x: x + 1, 1) == 2
    assert '_p3_control_emit_wait_ms' not in vars(rx)
    assert '_p3_control_timing' not in vars(rx)


def test_emission_wait_never_raises_on_a_non_numeric_counter():
    rx = SimpleNamespace(_p3_control_timing=True, _p3_control_emit_wait_ms=lambda: None)
    assert onair._p3_emit_wait(rx, lambda: 'sent') == 'sent'
    assert isinstance(rx._p3_control_emit_wait_ms, float)
