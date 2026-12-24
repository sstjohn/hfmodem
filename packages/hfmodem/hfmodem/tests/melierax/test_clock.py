# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Setting a clock from rendered WWV audio, with the clock and the card both stand-ins."""
from __future__ import annotations

import datetime as dt
import subprocess
import time
from types import SimpleNamespace

import pytest

from hfmodem import cli
from hfmodem.core.audio import Block
from hfmodem.melierax import clock as R
from hfmodem.tests.melierax import wwv_signal as S

START = dt.datetime(2026, 12, 7, 20, 55, 13, tzinfo=S.UTC)
SECONDS = 150


class Card:
    """`x` as a converter would have delivered it, ending now."""

    def __init__(self, x, lost=None):
        self.x, self.lost, self.closed = x, lost, False
        self.began = time.monotonic() - len(x) / 48000

    def subscribe(self, lane):
        self.lane = lane
        return lane

    def open(self):
        for n in range(0, len(self.x), 4800):
            if n != self.lost:
                self.lane.push(Block(self.began + n / 48000, n, self.x[n:n + 4800]))

    def alive(self):
        pass

    def close(self):
        self.closed = True


class Clock:
    def __init__(self, card, start, error):
        self.card, self.start, self.error = card, start.timestamp(), error
        self.steps, self.saved = [], 0
        self.rtc = "/dev/rtc1"

    def now(self):
        return self.start + time.monotonic() - self.card.began + self.error

    def step(self, seconds):
        self.steps.append(seconds)
        self.error += seconds

    def save(self):
        self.saved += 1


@pytest.fixture(scope="module")
def tape():
    return S.receive(S.audio(START, SECONDS), snr_db=20)


@pytest.mark.parametrize("error", [-4e6, -37.2, 0.4])
def test_the_clock_is_set_to_the_millisecond(tape, error):
    card = Card(tape)
    clock = Clock(card, START, error)
    assert R.listen(card, clock=clock, write=True, say=lambda _: None) == pytest.approx(-error, abs=2e-3)
    assert abs(clock.error) < 2e-3
    assert len(clock.steps) == clock.saved == 1 and card.closed


def test_without_set_the_clock_is_only_read(tape):
    card, said = Card(tape), []
    clock = Clock(card, START, -5.0)
    R.listen(card, clock=clock, say=said.append)
    assert clock.steps == [] and clock.saved == 0
    assert "5.00" in said[-1] and "behind" in said[-1]


def test_travel_and_audio_delay_are_added(tape):
    card = Card(tape)
    clock = Clock(card, START, 0.0)
    off = R.listen(card, clock=clock, grid="EN63", delay_s=0.040, say=lambda _: None)
    assert off == pytest.approx(0.040 + R.travel_s("WWV", "EN63"), abs=2e-3)


def test_one_reading_sets_nothing(tape):
    card = Card(tape[:80 * 48000])
    clock = Clock(card, START, -5.0)
    with pytest.raises(R.ClockError, match="no two readings"):
        R.listen(card, clock=clock, write=True, limit_s=79, say=lambda _: None)
    assert clock.steps == [] and card.closed


def test_a_lost_block_starts_the_reading_over(tape):
    card = Card(tape, lost=70 * 48000)
    clock = Clock(card, START, -5.0)
    with pytest.raises(R.ClockError, match="no two readings"):
        R.listen(card, clock=clock, write=True, limit_s=145, say=lambda _: None)
    assert clock.steps == []


def test_an_old_date_is_a_recording_and_sets_nothing():
    old = dt.datetime(2021, 8, 10, 15, 28, 8, tzinfo=S.UTC)
    card = Card(S.receive(S.audio(old, SECONDS), snr_db=20))
    clock = Clock(card, old, -5.0)
    with pytest.raises(R.ClockError, match="2021"):
        R.listen(card, clock=clock, write=True, say=lambda _: None)
    assert clock.steps == []


def test_travel_time_from_milwaukee():
    assert R.travel_s("WWV", "EN63") == pytest.approx(5.4e-3, abs=0.5e-3)
    assert R.travel_s("WWVH", "EN63bb") == pytest.approx(23e-3, abs=1.5e-3)
    assert R.travel_s(None, "EN63") == R.travel_s("WWV", "") == 0
    with pytest.raises(R.ClockError):
        R.place("63EN")


def test_the_battery_clock_is_written_in_utc(monkeypatch):
    ran = []
    monkeypatch.setattr(subprocess, "run",
                        lambda argv, **_: ran.append(argv) or SimpleNamespace(returncode=0, stderr=""))
    R.SystemClock().save()
    R.SystemClock("/dev/rtc1").save()
    assert ran == [["hwclock", "-w", "-u", "-f", "/dev/rtc1"]]


def test_a_missing_hwclock_says_which_clock_was_set(monkeypatch):
    def missing(argv, **_):
        raise FileNotFoundError(2, "No such file or directory", argv[0])
    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(R.ClockError, match="the clock is set, but /dev/rtc1 is not: .*hwclock"):
        R.SystemClock("/dev/rtc1").save()


def test_a_mistyped_locator_is_named_before_any_device_is_opened(monkeypatch, capsys):
    from hfmodem.core import devices
    monkeypatch.delenv("HFMODEM_STATION", raising=False)
    monkeypatch.setattr(devices, "find_device", lambda *_, **__: pytest.fail("device looked up"))
    assert cli.main(["clock", "--device", "x", "--grid", "ZZ99"]) == 1
    assert "'ZZ99' is not a 4 or 6 character locator" in capsys.readouterr().err


def test_setting_without_the_right_to_says_so(monkeypatch):
    def refuse(*_):
        raise PermissionError
    monkeypatch.setattr(time, "clock_settime", refuse, raising=False)
    with pytest.raises(R.ClockError, match="root"):
        R.SystemClock().step(1.0)


def test_the_radio_itself_opens_stereo_and_saves_to_its_battery_clock(tape, tmp_path, monkeypatch):
    from hfmodem.core import audio, claim, devices
    station = tmp_path / "station.toml"
    station.write_text('schema = 1\n[station]\ntransmit = false\ngrid = "EN63"\ncontrol = "local"\n'
                       'regulatory = "unregulated"\nbecause = "receive only"\n'
                       '[audio.chains.x6100_onboard]\ninput = "hw:0,0"\n')
    monkeypatch.setenv("HFMODEM_RIG", "x6100_onboard")
    monkeypatch.setattr(claim, "audio_nodes", lambda *_, **__: ())
    monkeypatch.setattr(devices, "find_device", lambda name, *_, **__: name)
    card, opened, clocks = Card(tape), [], []
    monkeypatch.setattr(audio, "StationAudio", lambda **how: opened.append(how) or card)

    def clock(rtc):
        clocks.append(Clock(card, START, -5.0))
        clocks[-1].rtc = rtc
        return clocks[-1]

    monkeypatch.setattr(R, "SystemClock", clock)
    assert cli.main(["clock", str(station), "--set"]) == 0
    assert opened == [dict(input_device="hw:0,0", output_device=None, channels=2)]
    assert clocks[0].rtc == "/dev/rtc1" and clocks[0].saved == 1
    assert clocks[0].error == pytest.approx(R.travel_s("WWV", "EN63"), abs=2e-3)


def test_a_recording_cannot_set_the_clock(capsys):
    assert cli.main(["clock", "--wav", "x.wav", "--set"]) == 2
    assert "recording" in capsys.readouterr().err
