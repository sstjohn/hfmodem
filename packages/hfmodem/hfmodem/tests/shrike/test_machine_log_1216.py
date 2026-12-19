# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import inspect
import os
import subprocess
from unittest.mock import Mock

import pytest

from hfmodem.shrike import onair


@pytest.mark.parametrize('platform,result,thermal', [
    ('darwin', '2026-12-16 10:00:00\nNote: No thermal warning level has been recorded\n'
     'Note: No performance warning level has been recorded\n  CPU_Speed_Limit = 80\n',
     '"Note: No thermal warning level has been recorded '
     'Note: No performance warning level has been recorded CPU_Speed_Limit = 80"'),
    ('darwin', subprocess.CalledProcessError(1, 'pmset'), 'unavailable'),
    ('darwin', subprocess.TimeoutExpired('pmset', 1), 'unavailable'),
    ('darwin', OSError('pmset unavailable'), 'unavailable'),
    ('darwin', '', 'unavailable'),
    ('linux', None, 'unavailable'),
])
def test_machine_log_format_and_thermal_failures(
        monkeypatch, capsys, machine_thermal_probe, platform, result, thermal):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, result, ''))
    if isinstance(result, Exception):
        run.side_effect = result
    for phase in ('start', 'end'):
        with monkeypatch.context() as patch:
            wall = iter((10., 10.003, 25.5))
            cpu = iter((2., 2.0025, 2.25))
            patch.setattr(onair.sys, 'platform', platform)
            patch.setattr(onair.subprocess, 'run', run)
            patch.setattr(onair, '_machine_thermal', machine_thermal_probe)
            patch.setattr(onair.time, 'perf_counter', lambda: next(wall))
            patch.setattr(onair.time, 'thread_time', lambda: next(cpu))
            patch.setattr(onair.os, 'getloadavg', lambda: (1.02, .98, .91))
            patch.setattr(onair.os, 'times', lambda: os.times_result((12., .5, 0., 0., 0.)))
            onair._log_machine(phase, 1.)
        assert capsys.readouterr().out == (
            f'[machine] phase={phase} thermal={thermal} load=1.02,0.98,0.91 '
            'speed_probe_us=3000.0 speed_probe_cpu_us=2500.0 '
            'proc_cpu_s=12.500 main_cpu_s=2.250 wall_s=24.500\n')
    if platform == 'darwin':
        assert run.call_count == 2
        run.assert_called_with(['/usr/bin/pmset', '-g', 'therm'],
                               capture_output=True, text=True, check=True, timeout=1.)
    else:
        run.assert_not_called()


@pytest.mark.parametrize('phase', ['start', 'end'])
def test_hermetic_machine_log_does_not_launch_pmset(monkeypatch, capsys, phase):
    run = Mock(side_effect=AssertionError('hermetic diagnostics must not launch pmset'))
    monkeypatch.setattr(onair.sys, 'platform', 'darwin')
    monkeypatch.setattr(onair.subprocess, 'run', run)
    onair._log_machine(phase, onair.time.perf_counter())
    run.assert_not_called()
    assert capsys.readouterr().out.startswith(
        f'[machine] phase={phase} thermal=unavailable load=')


def test_machine_probe_is_outside_the_live_link():
    arm = inspect.getsource(inspect.unwrap(onair._run))
    assert arm.index("_log_machine('start', arm_started)") < arm.index('_LiveInput(')
    link = inspect.getsource(inspect.unwrap(onair._run_p4_link))
    summary = link.index('print(f"    [p4 decode budget] {summary}"')
    end = link.index("_log_machine('end', machine_started)")
    assert summary < end < link.index('event="Stopped"')
    assert link.count('_log_machine(') == arm.count('_log_machine(') == 1
