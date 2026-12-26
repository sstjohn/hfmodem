# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recorded packets read before their answers are due on a computer several times slower."""
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import pytest

from hfmodem.tests import slowclock
from hfmodem.tests.timing import TimingMiss

HERE = Path(__file__).parent


@pytest.mark.skipif(slowclock.ENV not in os.environ, reason='run by the test below')
def test_the_clock_stands_still():
    before = time.monotonic(), time.perf_counter(), time.thread_time()
    sum(range(200_000))
    assert (time.monotonic(), time.perf_counter(), time.thread_time()) == before


def test_the_command_line_slows_the_clock():
    done = subprocess.run([sys.executable, '-m', slowclock.PLUGIN, '0', '-q',
                           f'{__file__}::test_the_clock_stands_still'],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and '1 passed' in done.stdout, done.stdout + done.stderr


@pytest.mark.wall_clock
@pytest.mark.parametrize('factor,selection', [
    (4, 'test_p3_soft_combine_1121.py::test_recorded_stall_replays'),
    (4, 'test_p4_long_replay_1111.py::test_recorded_downloads_reach_real_driver'),
    (4, 'test_p4_higher_profiles_1215.py::test_driver_answers_a_higher_long_in_its_slot'),
], ids=['p3-stalls', 'p4-longs', 'p4-higher-longs'])
def test_packets_are_answered_in_time_on_a_slower_computer(factor, selection):
    argv, env = slowclock.command(factor, '-q', str(HERE / selection))
    done = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=600)
    if done.returncode == 1:
        raise TimingMiss(done.stdout[-4000:])
    # A file that skips as a whole leaves pytest nothing to select, which it calls a usage error.
    absent = done.returncode == 4 and re.search(r'\b\d+ skipped', done.stdout)
    assert done.returncode == 0 or absent, done.stdout + done.stderr
    if not re.search(r'\b\d+ passed', done.stdout):
        pytest.skip('recordings absent')
