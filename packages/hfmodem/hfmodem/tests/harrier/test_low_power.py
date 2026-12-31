# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""WSPR and FT8 below the radio's lowest power, and what a slow beacon mode is held to."""
from collections import deque
from contextlib import nullcontext
from dataclasses import replace
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfhost.waits import sleep_until
from hfmodem.core import config
from hfmodem.core.audio import BurstDamaged, ReplayAudio
from hfmodem.core.config import ConfigError, LowPower
from hfmodem.core.levels import dithered
from hfmodem.core.rig import RigError
from hfmodem.harrier import station_runtime as W
from hfmodem.harrier.slot import FT8, OHFD, WSPR
from hfmodem.station import power, process
from hfmodem.station.arbiter import LIVE, Refused, TxRequest
from hfmodem.tests.harrier import test_station_runtime as runtime_tests
from hfmodem.tests.harrier.test_station_runtime import RATE, Bench, configuration, taken

#: 1 W at −65 dBFS at the codec, on a 100 W radio at 5 W.
ROW = LowPower(band_m=20, setting_w=5, one_watt_dbfs=-65, most_w=4.8, least_w=.1, volume_db=-37,
               output="none", date="2026-12-27")


def low(clamp=None, rows=(ROW,), **rig):
    cfg = configuration(centre_hz=14095600 + 1500, power_clamp_w=clamp, **rig)
    return replace(cfg, rig=replace(cfg.rig, cat="rigctld"), low_power=tuple(rows))


def test_an_unmeasured_windows_output_does_not_suggest_the_drive_test():
    from hfmodem.core.audio_endpoints import Endpoint
    cfg = low(rows=())
    output = Endpoint(17, "K4 TX Audio", "out", "tx", "", 48000, 2).selector()
    with pytest.raises(RigError, match="cannot measure low power on Windows"):
        power.measured(replace(cfg, audio=replace(cfg.audio, output=output)), .1, 20)


class Radio:
    """CAT whose power goes from `least` to 100 W. It notes whatever it is asked while keyed."""

    def __init__(self, rig, least=5., scale=100.):
        self.rig, self.watts, self.least, self.scale = rig, 40., least, scale
        self.freq, self.clock, self.while_keyed, self.set = rig.dial, lambda: 0, [], []

    def mode(self):
        return SimpleNamespace(mode="PKTUSB", passband_hz=3000)

    def command(self, line):
        if self.rig.keyed:
            self.while_keyed.append(line)
        return f"{self.watts / self.scale}"

    def set_power(self, watts):
        if self.rig.keyed:
            self.while_keyed.append(watts)
        self.set.append(watts)
        self.watts = max(self.least, watts)


@pytest.fixture
def flown(monkeypatch, tmp_path):
    """`fly` on the replay card and a radio with CAT; what it said and that radio."""
    taken(monkeypatch, tmp_path)
    volume = SimpleNamespace(db=-37.)
    monkeypatch.setattr(power.volume, "output_db", lambda device: volume.db)
    open_rig, radios = process.Station.open_rig, []

    def run(cfg, session, mode=WSPR, *, radio=None, **kw):
        def opened(self, **more):
            rig = open_rig(self, **more)
            rig.cat, rig.operations = Radio(rig, **(radio or {})), SimpleNamespace(lease=nullcontext)
            radios.append(rig.cat)
            return rig
        monkeypatch.setattr(process.Station, "open_rig", opened)
        said = []
        code = W.fly(cfg, None, mode, session, dial_hz=None, say=said.append, **kw)
        return code, said, radios[-1]
    run.volume, run.radios = volume, radios
    return run


def keyed_peak(air, *, mode=WSPR, seconds=.2):
    """The peak that a short piece at the session's level leaves at."""
    audio = air._lowered(np.sin(np.arange(round(seconds * RATE)) / 5).astype(np.float32))
    air.station.arbiter.submit(TxRequest(LIVE, 0, protocol=mode.name, audio=audio,
                                         emission=W.emission(mode, air.station.rig.dial(), 1500, air.watts)))
    return float(np.max(np.abs(air.station.audio.transmitted[-1][1])))


@pytest.mark.parametrize("watts, dbm", [(.1, 20), (.2, 23), (.5, 27), (1, 30), (2, 33), (5, 37)])
def test_the_message_says_the_power_that_is_really_expected(flown, watts, dbm):
    seen = []

    def session(air):
        seen.append(W.beacons(air.call, "FN42", air.watts)[0])
        if air.low:
            seen.append(keyed_peak(air))
    code, said, radio = flown(low(), session, watts=watts)
    assert code == 0 and seen[0] == f"K1ABC FN42 {dbm}"
    if watts < 5:
        # The codec's level is the peak and the output volume together.
        assert 20 * math.log10(seen[1]) - 37 == pytest.approx(-65 + 10 * math.log10(watts), abs=.3)
        assert any(f"expected {config.spell_power(watts)}" in line for line in said)
    assert radio.set[0] == 5 and radio.watts == 40 and not radio.while_keyed


def test_a_volume_changed_since_it_was_measured_is_allowed_for_and_said(flown):
    flown.volume.db = -30.
    peaks = []
    _, said, _ = flown(low(), lambda air: peaks.append(keyed_peak(air)), watts=.1)
    assert 20 * math.log10(peaks[0]) - 30 == pytest.approx(-75, abs=.3)
    assert any("was -37.0 dB when low power was measured" in line for line in said)


@pytest.mark.parametrize("db, why", [(None, "not be known"), (-90., "too low"), (3., "too faint")])
def test_nothing_is_sent_at_a_volume_that_cannot_give_the_power(flown, db, why):
    flown.volume.db = db
    with pytest.raises(RigError, match=why):
        flown(low(), keyed_peak, watts=.1)
    assert flown.radios[0].watts == 40


@pytest.mark.parametrize("rows, watts, why", [
    ((), .1, "rig drive --low-power"), ([replace(ROW, band_m=40)], .1, "put the radio on 20 m"),
    ([replace(ROW, output="Other card")], .1, "rig drive --low-power"),
    ([ROW], .01, "measured good down to 100 mW"), ([replace(ROW, most_w=3)], 4, "3 W or less")])
def test_a_power_nobody_measured_is_not_made_up(flown, rows, watts, why):
    with pytest.raises(RigError, match=why):
        flown(low(rows=rows), lambda air: pytest.fail("sent"), watts=watts)
    assert not flown.radios[0].set


def test_a_radio_that_stays_above_its_lowest_setting_sends_nothing(flown):
    with pytest.raises(RigError, match="did not go to 5 W"):
        flown(low(), lambda air: pytest.fail("sent"), watts=.1, radio=dict(least=20.))
    with pytest.raises(RigError, match="WSPR is sent at 5 W here"):
        flown(low(), lambda air: pytest.fail("sent"), radio=dict(least=20.))


def test_finer_settings_of_the_radio_come_first(flown):
    levels = []
    _, _, radio = flown(low(max_watts=10), lambda air: levels.append((air.low, air.watts)), watts=.5,
                        radio=dict(least=0., scale=10.))
    assert levels == [(False, .5)] and radio.set[0] == .5


@pytest.mark.parametrize("when", ["before the level", "after the level", "keyed"])
def test_the_power_goes_back_after_a_stop_at_any_point(flown, when, capsys):
    def session(air):
        station = air.station

        def stop():
            station._signal(2, None)
            assert sleep_until(lambda: station.arbiter._closed and station._stop.is_set(), time.monotonic() + 10)
        if when == "keyed":
            key = station.rig.key

            def down(*args, **kw):
                token = key(*args, **kw)
                stop()
                return token
            station.rig.key = down
        elif when == "after the level":
            air._lowered(np.zeros(10, np.float32))
            stop()
        else:
            stop()
        try:
            keyed_peak(air, seconds=12)
        except Refused as error:
            raise RigError(str(error)) from error
    code, _, radio = flown(low(), session, watts=.1)
    assert code == 130 and radio.watts == 40 and not radio.while_keyed
    assert "the radio is back on 40 W" in capsys.readouterr().out


def test_an_error_puts_the_power_back_too(flown):
    def session(air):
        raise RigError("the tuner did not verify")
    with pytest.raises(RigError, match="tuner"):
        flown(low(), session, watts=.1)
    assert flown.radios[0].watts == 40


@pytest.mark.parametrize("mode", [WSPR, *OHFD])
def test_no_cw_identification_follows_a_beacon_even_one_cut_short(flown, monkeypatch, mode):
    keyed = []

    def session(air):
        key = air.station.rig.key
        monkeypatch.setattr(air.station.rig, "key", lambda *a, why, **kw: keyed.append(why) or key(*a, why=why, **kw))
        air.station.audio.blocksize, air.station.is_ready = 480, True
        keyed_peak(air, mode=mode)
    assert flown(low(), session, mode, watts=.2)[0] == 0
    assert keyed == [f"{mode.name} transmit"]


def test_ft8_goes_low_by_the_same_way(flown):
    peaks = []
    _, _, radio = flown(low(), lambda air: peaks.append(keyed_peak(air, mode=FT8)), FT8, watts=.2)
    assert 20 * math.log10(peaks[0]) - 37 == pytest.approx(-72, abs=.3) and radio.watts == 40


@pytest.mark.parametrize("asked, declared, clamp, own, watts, said", [
    (None, None, None, 5., 5., ""), (None, 40, None, 5., 5., ""), (None, 2, None, 5., 2, ""),
    (None, 40, 3, 5., 3, ""), (20, None, None, 5., 5., "beacon_clamp_w"), (20, None, 3, 5., 3, "power_clamp_w"),
    (20, None, None, 30., 20, ""), (.1, None, None, 5., .1, "")])
def test_a_slow_beacon_mode_has_a_power_limit_of_its_own(asked, declared, clamp, own, watts, said):
    cfg = configuration(power_w=declared, power_clamp_w=clamp, beacon_clamp_w=own)
    found, warning = W.power_for(cfg, WSPR, asked)
    assert found == watts and said in warning and bool(said) == bool(warning)


def test_the_limit_of_the_beacon_modes_is_not_for_ft8():
    cfg = configuration(power_w=40, beacon_clamp_w=5)
    assert W.power_for(cfg, FT8) == (40, "") and W.power_for(cfg, FT8, 30) == (30, "")


def test_wspr_keys_past_the_key_limit_that_every_other_mode_keeps():
    b = Bench(dial=14095600, max_key_s=30)
    try:
        keys, key = [], b.rig.key

        def noted(*args, **kw):
            keys.append(key(*args, **kw))
            return keys[-1]
        b.rig.key = noted
        air = b.on(WSPR, watts=5)
        assert air.send("K1ABC FN42 37", air.next_slot(), 1500)
        settle = b.cfg.rig.ptt.settle_s
        assert keys[0].deadline == pytest.approx(WSPR.duration_s + settle + W.OVER_S)
        with pytest.raises(Refused, match="max_key_s"):
            b.arbiter.submit(TxRequest(LIVE, 9, protocol="ft8", audio=np.ones(40 * RATE, np.float32),
                                       emission=W.emission(FT8, 14074000, 1200, 5)))
        with pytest.raises(Refused, match="own limit"):
            b.arbiter.submit(TxRequest(LIVE, 9, protocol="wspr", audio=np.ones(6 * RATE, np.float32), key_limit_s=5,
                                       emission=W.emission(WSPR, 14095600, 1500, 5)))
        ft8 = b.on(FT8)
        assert ft8.send("CQ K1ABC FN42", ft8.next_slot(), 1200) and keys[-1].deadline < 20
    finally:
        b.arbiter.close()


class BusyComputer(ReplayAudio):
    """The card whose second burst has a hole in it."""

    def arm_burst(self, audio, at, *, gaps_ok=False, **kw):
        self.gaps_ok, self.tx_lost_s = gaps_ok, None
        return super().arm_burst(audio, at, **kw)

    def finish_burst(self):
        end = super().finish_burst()
        if len(self.transmitted) == 2:
            if not self.gaps_ok:
                raise BurstDamaged("an output underrun while the burst was in flight")
            self.tx_lost_s = .024
        return end


@pytest.mark.parametrize("mode, dial", [(WSPR, 14095600), (OHFD[0], 14085000), (FT8, 14074000)])
def test_a_gap_in_the_audio_ends_neither_the_transmission_nor_the_series(monkeypatch, mode, dial):
    monkeypatch.setattr(runtime_tests, "ReplayAudio", BusyComputer)
    b = Bench(dial=dial, max_key_s=30)
    try:
        air = b.on(mode, watts=5)
        texts = W.introductions(mode, air.call, "FN42", 5)
        assert W.series(air, texts, sum(mode.usual_hz) / 2, times=3, every=round(2 * mode.period_s / mode.slot_s),
                        heard=b.said.append) == 3
        starts = [at / RATE for at, _ in b.audio.transmitted]
        assert np.diff(starts) == pytest.approx([2 * mode.period_s] * 2, abs=.01)
        assert not b.rig.keyed and not b.rig.retired
        assert [line for line in b.said if "busy" in str(line)] == [
            "the computer was busy: 24 ms of audio lost while sending"]
        with pytest.raises(BurstDamaged):
            b.audio.transmitted.pop()
            b.audio.transmitted.pop()
            b.arbiter.submit(TxRequest(LIVE, 9, protocol=mode.name, audio=np.ones(480, np.float32),
                                       emission=W.emission(mode, dial, sum(mode.usual_hz) / 2, 5)))
        assert not b.rig.keyed
    finally:
        b.arbiter.close()


def test_what_the_audio_reports_goes_to_the_log_and_not_the_screen(flown, capsys):
    kept = []

    def session(air):
        air.station.audio.notices = deque(["input overflow at sample 35299840: air lost"])
        air.station._report_advisories()
        kept.extend(air.station.details)
    flown(low(), session, watts=5)
    assert kept == ["input overflow at sample 35299840: air lost"] and "overflow" not in capsys.readouterr().out


def test_the_slotted_modes_take_a_longer_block(monkeypatch):
    monkeypatch.setattr(W.os, "name", "posix")
    cfg = configuration()
    assert W.unhurried(cfg, W.FT8).audio.blocksize == 960
    assert W.unhurried(cfg, WSPR).audio.blocksize == W.BLOCK >= .05 * RATE and cfg.audio.blocksize == 128
    monkeypatch.setattr(W.os, "name", "nt")
    assert W.unhurried(cfg, WSPR).audio.blocksize == 128


def test_the_ordinary_station_file_is_enough_for_wspr():
    for mode in (WSPR, *OHFD):
        W.check(configuration(max_key_s=30), mode, 5)
    with pytest.raises(RigError, match="held to 60 s"):
        W.check_key_limit(WSPR, 30, .04, 60)


def test_dither_keeps_a_faint_tone_clear_of_the_steps():
    drive = 10 ** (power.LEAST_PEAK_DBFS / 20)
    tone = np.sin(2 * np.pi * 1500 * np.arange(RATE) / RATE).astype(np.float32)
    played = np.round(dithered(tone, drive) * drive * 32768)
    spectrum = np.abs(np.fft.rfft(played)) ** 2
    signal = spectrum[1500]
    spectrum[1500] = 0
    assert 10 * math.log10(signal / spectrum[200:2900].sum()) > 20
    assert 10 * math.log10(signal / spectrum.max()) > 40


def test_measurements_are_read_from_the_station_file():
    raw = dict(schema=1, station=dict(control="local", regulatory="unregulated", because="no radio"),
               rig=dict(beacon_clamp_w=.2), audio=dict(low_power=[dict(
                   band_m=20, setting_w=5.0, one_watt_dbfs=-65.0, most_w=4.8, least_w=.1, volume_db=-37.0,
                   output="none", date="2026-12-27")]))
    cfg = config.parse(raw, environ={})
    assert cfg.low_power == (ROW,) and cfg.rig.beacon_clamp_w == .2 and cfg.lowest_power_w == 5
    raw["audio"]["low_power"][0]["least_w"] = 0
    with pytest.raises(ConfigError, match="low_power"):
        config.parse(raw, environ={})


@pytest.mark.parametrize("watts, text", [(.1, "100 mW"), (.001, "1 mW"), (1, "1 W"), (2.5, "2.5 W"), (100, "100 W")])
def test_power_is_spelled_in_milliwatts_below_a_watt(watts, text):
    assert config.spell_power(watts) == text
