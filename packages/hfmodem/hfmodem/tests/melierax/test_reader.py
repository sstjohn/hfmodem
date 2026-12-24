# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The WWV reader against rendered minutes, through a receiver, noise and fading."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from hfmodem.melierax.reader import Reader
from hfmodem.tests.melierax import wwv_signal as S

START = dt.datetime(2026, 12, 7, 20, 55, 13, 250000, tzinfo=S.UTC)


def heard(x, fs=12000):
    reader = Reader(fs)
    return [f for i in range(0, len(x), 5000) for f in reader.push(x[i:i + 5000])]


def error_ms(fix, start, fs=12000):
    return ((fix.utc - start).total_seconds() - fix.sample / fs) * 1e3


def test_the_code_puts_a_known_minute_on_the_right_seconds():
    sent = S.symbols(dt.datetime(2026, 12, 7, 20, 56), dut1=-1)
    assert [s for s, k in enumerate(sent) if k == "one"] == [
        5, 6, 11, 12, 15, 17, 26, 30, 37, 40, 41, 52, 56]
    assert [s for s, k in enumerate(sent) if k == "mark"] == [9, 19, 29, 39, 49, 59]
    assert sent[0] == "hole"


@pytest.mark.parametrize("carrier_hz", [1500.0, 1003.4, 1612.0, None])
def test_two_readings_agree_on_the_date_and_the_second(carrier_hz):
    fixes = heard(S.receive(S.audio(START, 150), snr_db=20, carrier_hz=carrier_hz, fs=12000))
    assert [f.confirmed for f in fixes] == [False, True]
    for fix in fixes:
        assert abs(error_ms(fix, START)) < 0.5
        assert fix.station == "WWV" and fix.dut1 == -0.1 and not fix.leap_warning


def test_the_card_rate_stream_is_timed_through_its_filters():
    fixes = heard(S.receive(S.audio(START, 80), snr_db=20), 48000)
    assert abs(error_ms(fixes[0], START, 48000)) < 0.5


def test_hawaii_is_told_by_its_ticks():
    fixes = heard(S.receive(S.audio(START, 80, station="WWVH", dut1=3, dst=(1, 1), leap=True),
                            snr_db=20, fs=12000))
    assert fixes[0].station == "WWVH" and fixes[0].dut1 == 0.3
    assert fixes[0].dst == "daylight" and fixes[0].leap_warning


@pytest.mark.parametrize("start", [dt.datetime(2026, 12, 31, 23, 59, 20, tzinfo=S.UTC),
                                   dt.datetime(2028, 12, 31, 23, 59, 20, tzinfo=S.UTC),
                                   dt.datetime(2028, 12, 30, 23, 59, 20, tzinfo=S.UTC),
                                   dt.datetime(2028, 2, 28, 23, 58, 50, tzinfo=S.UTC)])
def test_midnight_carries_the_date(start):
    fixes = heard(S.receive(S.audio(start, 150), snr_db=20, fs=12000))
    assert fixes[-1].confirmed
    assert all(abs(error_ms(f, start)) < 0.5 for f in fixes)


@pytest.mark.parametrize("ppm", [-90, 90])
def test_a_card_off_rate_keeps_the_second(ppm):
    x = S.receive(S.audio(START, 150), snr_db=20, ppm=ppm, fs=12000)
    fixes = heard(x)
    assert fixes[-1].confirmed
    for f in fixes:
        assert abs((f.utc - START).total_seconds() * (1 + ppm * 1e-6) - f.sample / 12000) < 5e-4
        assert f.period / 12000 == pytest.approx(1 + ppm * 1e-6, abs=2e-5)


def test_fading_on_two_paths_moves_the_second_less_than_the_paths_differ():
    x = S.receive(S.audio(START, 360), snr_db=20, fade=(0.002, 1.0), fs=12000,
                  rng=np.random.default_rng(5))
    fixes = heard(x)
    assert any(f.confirmed for f in fixes)
    assert all(-3 < error_ms(f, START) < 1 for f in fixes)


@pytest.mark.parametrize("carrier", [False, True])
def test_noise_is_never_a_time(carrier):
    rng = np.random.default_rng(7)
    n = 12000 * 1200
    x = 0.1 * rng.normal(size=n)
    if carrier:
        x += 0.3 * (1 + 0.5 * rng.normal(size=n)) * np.cos(2 * np.pi * 1500 / 12000 * np.arange(n))
    assert heard(x) == []


def test_silence_is_never_a_time():
    assert not heard(np.zeros(12000 * 100))
    x = S.receive(S.audio(START, 80), snr_db=20, fs=12000)
    fixes = heard(np.r_[np.zeros(12000 * 60), x, np.zeros(12000 * 100)])
    assert len(fixes) == 1
    assert abs(error_ms(fixes[0], START - dt.timedelta(seconds=60))) < 0.5


def test_readings_that_disagree_are_not_confirmed():
    later = START + dt.timedelta(minutes=7)
    a = S.receive(S.audio(START, 75), snr_db=20, fs=12000)
    b = S.receive(S.audio(later, 80), snr_db=20, fs=12000)
    first, second = heard(np.r_[a, b])
    assert abs(error_ms(first, START)) < 0.5
    assert abs(error_ms(second, later) + 75e3) < 0.5
    assert not (first.confirmed or second.confirmed)


def test_a_radio_tuned_after_the_start_is_followed():
    rng = np.random.default_rng(3)
    other = 0.2 * np.cos(2 * np.pi * 900 / 12000 * np.arange(12000 * 60)) + 0.05 * rng.normal(size=12000 * 60)
    x = S.receive(S.audio(START, 90), snr_db=20, fs=12000)
    fixes = heard(np.r_[other, x])
    assert fixes and abs(error_ms(fixes[0], START) + 60e3) < 0.5


def test_the_latest_second_is_inside_the_audio_read():
    fix = heard(S.receive(S.audio(START, 80), snr_db=20, fs=12000))[0]
    utc, sample = fix.latest
    assert fix.end - fix.period < sample <= fix.end
    assert abs((utc - START).total_seconds() - sample / 12000) < 5e-4
