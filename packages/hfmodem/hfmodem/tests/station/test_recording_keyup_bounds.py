# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Key-up timing classification without a recording session or real waits."""
import math

import pytest

from hfmodem.tests.station import test_recording_keyups as keyups
from hfmodem.tests.timing import TimingMiss


PERIOD_MS = keyups.BLOCK / keyups.RATE * 1e3


def _result(push_ms, cpu_ms=0.):
    return dict(errors=[], callback_syncs=0, missed_keyups=0, barriers_unfinished=0,
                pass_writes_max=3, drops=0, push_max_ms=push_ms, push_max_cpu_ms=cpu_ms,
                push_slowest=dict(wall_ms=push_ms, cpu_ms=cpu_ms), callback_policy='fake')


@pytest.mark.parametrize('push_ms,cpu_ms,which', [
    (PERIOD_MS, 0., 'push wall'), (1.5 * PERIOD_MS, 0., 'push wall'),
    (0.5, 1.0, 'push CPU'), (0.5, 1.5, 'push CPU'),
])
def test_a_slow_push_raises_timing_miss(tmp_path, monkeypatch, push_ms, cpu_ms, which):
    monkeypatch.setattr(keyups, 'run', lambda *args, **kwargs: _result(push_ms, cpu_ms))
    assert any(mark.name == 'wall_clock'
               for mark in keyups.test_a_slow_disk_never_reaches_a_keyup.pytestmark)
    with pytest.raises(TimingMiss, match=which):
        keyups.test_a_slow_disk_never_reaches_a_keyup(
            tmp_path, lambda *args: None, 'everything', {})


@pytest.mark.parametrize('push_ms,cpu_ms', [
    (0.5, 0.5), (math.nextafter(PERIOD_MS, -math.inf), math.nextafter(1.0, -math.inf)),
])
def test_a_push_inside_both_bounds_passes(push_ms, cpu_ms):
    keyups.check(_result(push_ms, cpu_ms))


def test_a_missed_keyup_raises_timing_miss():
    result = _result(0.5, 0.5)
    result['missed_keyups'] = 1
    with pytest.raises(TimingMiss, match='missed keyups'):
        keyups.check(result)


@pytest.mark.parametrize('field,value', [
    ('errors', ['write failed']), ('callback_syncs', 1),
    ('barriers_unfinished', 1), ('pass_writes_max', 4), ('drops', 1),
])
def test_non_timing_failures_remain_plain_assertions(field, value):
    result = _result(1.5)
    result[field] = value
    with pytest.raises(AssertionError) as failed:
        keyups.check(result)
    assert type(failed.value) is AssertionError
