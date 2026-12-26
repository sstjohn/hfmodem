# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The whole send path against the replay card and its virtual rig."""
import datetime as dt
from dataclasses import replace
from argparse import Namespace
from threading import Event

import numpy as np
import pytest

from hfmodem.core import config
from hfmodem.core.audio import ReplayAudio
from hfmodem.core.virtualrig import VirtualRig
from hfmodem.melierax import programme, station_runtime as W
from hfmodem.melierax.reader import Reader
from hfmodem.station import process
from hfmodem.station.arbiter import Identity, TxArbiter

UTC = dt.timezone.utc
START = dt.datetime(2026, 12, 31, 23, 58, 20, 400000, tzinfo=UTC)


def configuration(**rig):
    return config.StationConfig(
        station=config.Station(mycall="W1AW", transmit=True, id_mode="cw", control="local",
                               regulatory="unregulated",
                               regulatory_settings={"because": "no radio"}),
        rig=config.Rig(cat="none", **rig), audio=config.Audio(input="none", output="none"),
        protocols={})


class Bench:
    def __init__(self, max_key_s=30.0, late=()):
        self.cfg = configuration(max_key_s=max_key_s)
        self.audio = ReplayAudio(np.zeros(1, np.float32), blocksize=128)
        self.rig = VirtualRig(self.audio, centre_hz=7101500, max_key_s=max_key_s)
        self.rig.arm()
        self.identity = Identity("W1AW", interval_s=60)
        self.arbiter = TxArbiter(self.audio, self.rig, drive=0.6, identity=self.identity)
        self._stop = Event()
        self.keyed = []
        key = self.rig.key

        def watched(emission, **kw):
            self.keyed.append((emission, kw["duration_s"] + kw["settle_s"]))
            return key(emission, **kw)
        self.rig.key = watched

    def clock(self):
        return START.timestamp() + self.audio.samples / 48000

    def air(self):
        end = max(at + len(x) for at, x in self.audio.transmitted)
        out = np.zeros(end, np.float32)
        for at, x in self.audio.transmitted:
            out[at:at + len(x)] += x
        return out


def read(x):
    reader = Reader(48000)
    return [f for at in range(0, len(x), 48000) for f in reader.push(x[at:at + 48000])]


@pytest.mark.parametrize("max_key_s", [30.0, 60.0, 180.0])
def test_what_goes_out_reads_back_as_the_time_it_went_out(max_key_s):
    bench = Bench(max_key_s)
    sent = W.send(bench, minutes=3, call="W1AW", clock=bench.clock, say=lambda line: None)
    assert sent == len(bench.keyed) and all(s < max_key_s for _, s in bench.keyed)
    e = bench.keyed[0][0]
    assert (e.dial_hz, e.audio_lo_hz, e.audio_hi_hz) == (7100000, 300, 2700)
    fixes = read(bench.air())
    assert fixes[-1].confirmed and fixes[-1].utc.year == 2027
    for f in fixes:
        assert abs((f.utc - START).total_seconds() - f.sample / 48000) < 0.001
    bench.arbiter.close()


def test_the_call_in_the_signal_identifies_the_station():
    bench = Bench(180.0)
    bench.identity.interval_s = 0
    W.send(bench, minutes=6, call="W1AW", clock=bench.clock, say=lambda line: None)
    assert bench.arbiter.sent == len(bench.keyed) > 1 and not bench.identity.due
    bench.arbiter.close()


def test_a_stretch_that_cannot_be_met_is_skipped_and_the_rest_stays_on_time(monkeypatch):
    bench = Bench()
    submit, calls = bench.arbiter.submit, []

    def slow(request):
        calls.append(request)
        if len(calls) == 2:
            bench.audio.wait_until(request.at + 100)
        return submit(request)
    monkeypatch.setattr(bench.arbiter, "submit", slow)
    W.send(bench, minutes=3, call="W1AW", clock=bench.clock, say=lambda line: None)
    assert bench.arbiter.sent == len(calls) - 1
    fixes = read(bench.air())
    assert fixes[-1].confirmed
    for f in fixes:
        assert abs((f.utc - START).total_seconds() - f.sample / 48000) < 0.001
    bench.arbiter.close()


@pytest.mark.parametrize("begin,seconds,yes", [
    ((23, 58, 20), 38.25, True), ((23, 58, 20), 26.25, False), ((23, 58, 47), 60, False),
    ((23, 58, 47), 70, True), ((23, 59, 46), 14, True)])
def test_a_stretch_names_us_when_it_carries_the_whole_call(begin, seconds, yes):
    assert W.names_us(dt.datetime(2026, 12, 31, *begin, tzinfo=UTC), seconds, "W1AW") is yes


@pytest.mark.parametrize("mode", ["cw", "mode"])
def test_the_station_sends_with_no_protocol_open(monkeypatch, tmp_path, mode):
    from hfmodem.core import native_capabilities
    monkeypatch.setattr(native_capabilities, "require_station", lambda: {})
    monkeypatch.setenv("HFMODEM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(process.Station, "_install_signals", lambda self: None)
    init = process.Station.__init__
    monkeypatch.setattr(process.Station, "__init__", lambda self, cfg, **kw: init(
        self, cfg, replay=np.zeros(1), **kw))
    heard = []
    monkeypatch.setattr(W, "send", lambda station, **kw: heard.append((station, kw)))
    cfg = configuration(centre_hz=7101500)
    cfg = replace(cfg, station=replace(cfg.station, id_mode=mode))
    assert W.fly(cfg, None, Namespace(freq=None, minutes=2), say=heard.append) == 0
    line, (station, kw) = heard
    assert line == "dial 7100.0 kHz USB, carrier 7101.5 kHz"
    assert kw["call"] == "W1AW" and station.state == "observing"
    assert station.closing_cwid


def test_a_receive_only_station_says_so(tmp_path, capsys):
    path = tmp_path / "station.toml"
    path.write_text("""schema = 1
[station]
mycall = "W1AW"
transmit = false
control = "local"
regulatory = "unregulated"
because = "receive only"
""")
    assert W.run(Namespace(file=path, wav=None, freq=None, minutes=1)) == 1
    assert "transmit is disabled" in capsys.readouterr().err


def test_a_rendered_file_starts_on_a_minute(tmp_path):
    from hfmodem.core import wav
    start = dt.datetime(2028, 2, 29, 12, 0, tzinfo=UTC)
    W.render(tmp_path / "t.wav", minutes=2, call="", drive=0.6, start=start)
    x = wav.read(tmp_path / "t.wav", 48000)
    assert len(x) == 48000 * (120 + programme.LEAD_S)
    fixes = read(x)
    assert abs((fixes[0].utc - start).total_seconds() + programme.LEAD_S - fixes[0].sample / 48000) < 0.001
