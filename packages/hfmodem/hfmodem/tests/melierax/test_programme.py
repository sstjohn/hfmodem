# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import datetime as dt

import numpy as np
import pytest
from scipy import signal

from hfmodem.core import cwid
from hfmodem.melierax import frame, programme as T
from hfmodem.melierax.reader import Reader

UTC = dt.timezone.utc
START = dt.datetime(2026, 12, 7, 20, 55, 13, tzinfo=UTC)


@pytest.mark.parametrize("day,flags", [
    ((2026, 3, 7), (False, False)), ((2026, 3, 8), (False, True)), ((2026, 3, 9), (True, True)),
    ((2026, 10, 31), (True, True)), ((2026, 11, 1), (True, False)), ((2026, 11, 2), (False, False)),
    ((2027, 3, 14), (False, True)), ((2027, 11, 7), (True, False))])
def test_daylight_saving_follows_the_us_rule(day, flags):
    assert frame.daylight(dt.date(*day)) == flags


@pytest.mark.parametrize("longest_s", [12, 28, 58, 170])
def test_stretches_fit_the_key_and_break_only_on_a_short_pulse_outside_the_call(longest_s):
    stop = dt.datetime(2026, 12, 7, 21, 5, tzinfo=UTC)
    overs = list(T.overs(START, stop, longest_s, "W1AW"))
    assert all(T.LEAD_S + n <= longest_s for _, n in overs)
    assert overs[-1][0] + dt.timedelta(seconds=overs[-1][1]) == stop
    for (a, n), (b, _) in zip(overs, overs[1:]):
        last = a + dt.timedelta(seconds=int(n))
        assert b - last == T.SECOND
        assert frame.symbols(last)[last.second] == "zero"
        assert not T.CALL_AT_S <= last.second < T.call_ends("W1AW")


def test_the_signal_stays_inside_its_declared_span():
    x = T.over(dt.datetime(2026, 12, 7, 20, 59, 40, tzinfo=UTC), 60, call="W1AW")
    hz, power = signal.welch(x, T.RATE, nperseg=T.RATE)
    sidebands = np.abs(hz - T.CARRIER_HZ) > 5
    outside = (hz < T.SPAN_HZ[0]) | (hz > T.SPAN_HZ[1])
    assert power[outside].sum() < 0.0025 * power[sidebands].sum()


def test_the_call_is_sent_once_a_minute_between_the_ticks():
    x = T.minute(START.replace(second=0), call="W1AW")[T.CALL_AT_S * T.RATE:][:14 * T.RATE]
    key = cwid.audio("W1AW", fs=T.RATE, amplitude=1.0)
    x = x[:len(key)]
    assert np.dot(x, key) / np.dot(key, key) == pytest.approx(0.4, abs=0.05)


@pytest.mark.parametrize("start", [
    START, dt.datetime(2027, 12, 31, 23, 58, 40, tzinfo=UTC),
    dt.datetime(2028, 2, 28, 23, 58, 50, tzinfo=UTC), dt.datetime(2026, 7, 4, 3, 59, 0, tzinfo=UTC)])
def test_the_reader_reads_it(start):
    fixes = _read(T.over(start, 150, call="W1AW"))
    assert fixes[-1].confirmed and fixes[-1].station == "WWV"
    for f in fixes:
        assert abs((f.utc - start).total_seconds() + T.LEAD_S - f.sample / T.RATE) < 0.001
    assert fixes[0].dst == ("daylight" if start.month == 7 else "standard")


def _read(x):
    reader = Reader(T.RATE)
    return [f for at in range(0, len(x), 6000) for f in reader.push(x[at:at + 6000])]
