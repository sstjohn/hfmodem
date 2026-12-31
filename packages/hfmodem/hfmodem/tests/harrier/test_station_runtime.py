# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Sending in slots against the replay card and its virtual rig."""
from contextlib import nullcontext
from dataclasses import replace
from threading import Event
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfhost.waits import sleep_until
from hfmodem.core import config
from hfmodem.core.audio import BurstInvalidated, ReplayAudio
from hfmodem.core.rig import RigError
from hfmodem.core.virtualrig import VirtualRig
from hfmodem.harrier import station_runtime as W
from hfmodem.harrier.slot import FT8, MODES, OHFD, WSPR, Heard, decode, pack, render
from hfmodem.station import process
from hfmodem.station.arbiter import LIVE, Identity, Refused, TxArbiter, TxRequest
from hfmodem.tests.core.test_x6100_pc_process import fake_daemon as fake_daemon
from hfmodem.tests.harrier.channel import add, noise

RATE = 48000
#: A whole two-minute slot, and so a whole FT8 one.
EPOCH = 1_800_000_000


def configuration(call="K1ABC", transmit=True, **rig):
    return config.StationConfig(
        station=config.Station(mycall=call, grid="FN42ab", transmit=transmit, id_mode="cw", control="local",
                               regulatory="unregulated", regulatory_settings={"because": "no radio"}),
        rig=config.Rig(cat="none", **rig), audio=config.Audio(input="none", output="none"), protocols={})


class Bench:
    """A station whose clock is its card: sample 0 comes `lead_s` before a slot begins."""

    def __init__(self, *, band=None, lead_s=4.0, max_key_s=140.0, call="K1ABC", dial=14074000):
        self.cfg = configuration(call, max_key_s=max_key_s)
        self.audio = ReplayAudio(np.zeros(1, np.float32) if band is None else band, blocksize=480)
        self.rig = VirtualRig(self.audio, centre_hz=dial + 1500, max_key_s=max_key_s)
        self.rig.arm()
        self.identity = Identity(call, interval_s=60)
        self.arbiter = TxArbiter(self.audio, self.rig, drive=0.6, identity=self.identity)
        self._stop = Event()
        self.lead_s, self.said = lead_s, []

    def clock(self):
        return EPOCH - self.lead_s + self.audio.samples / RATE

    def on(self, mode, **kw):
        return W.OnAir(self, mode, clock=self.clock, say=self.said.append, **kw)

    def sent(self, mode):
        """What went out, slot by slot, as a receiver with a right clock decodes it."""
        out = []
        for at, x in self.audio.transmitted:
            slot = int((EPOCH - self.lead_s + at / RATE) // mode.slot_s)
            audio = np.zeros(round(mode.slot_s * RATE), np.float32)
            start = at - round((slot * mode.slot_s - EPOCH + self.lead_s) * RATE)
            audio[start:start + len(x)] = x
            audio += 1e-4 * noise(np.random.default_rng(1), mode.slot_s, RATE)
            [h] = decode(mode, audio, RATE, slot=slot * mode.slot_s)
            out.append(h)
        return out


@pytest.fixture
def bench():
    made = []

    def make(**kw):
        made.append(Bench(**kw))
        return made[-1]
    yield make
    for b in made:
        b.arbiter.close()


def test_an_ft8_series_goes_out_in_its_slots_and_ends(bench):
    b = bench()
    air = b.on(FT8)
    assert W.series(air, [W.cq("K1ABC", "FN42ab")], 1200, times=2, every=2, heard=b.said.append) == 2
    sent = b.sent(FT8)
    assert [h.message for h in sent] == ["CQ K1ABC FN42"] * 2
    assert [h.slot - EPOCH for h in sent] == [0, 30]
    assert all(abs(h.dt_s) < 0.02 and abs(h.offset_hz - 1200) < 0.5 for h in sent)
    assert not b.identity.unnamed


def test_a_wspr_transmission_says_the_stations_power(bench):
    b = bench(dial=14095600)
    air = b.on(WSPR, watts=5)
    W.series(air, W.beacons(air.call, "FN42ab", air.watts), 1510, times=1, every=5, heard=b.said.append)
    [h] = b.sent(WSPR)
    assert (h.message, h.slot) == ("K1ABC FN42 37", EPOCH) and abs(h.dt_s) < 0.05


def test_those_heard_between_transmissions_are_reported(bench):
    band = noise(np.random.default_rng(5), 34, RATE)
    add(band, render(FT8, pack(FT8, "CQ W9XYZ EN37"), 900, RATE).audio, 4 + 15 + 0.7, 0, RATE)
    b = bench(band=0.05 * band)
    heard = []
    W.series(b.on(FT8), ["CQ K1ABC FN42"], 1200, times=1, every=2, heard=heard.append)
    assert [(h.message, h.slot - EPOCH, h.dial_hz) for h in heard] == [("CQ W9XYZ EN37", 15, 14074000)]
    assert abs(heard[0].dt_s - 0.2) < 0.05


def test_a_late_start_keeps_its_place_in_the_slot_and_a_hopeless_one_is_left(bench):
    b = bench(lead_s=-1.0)
    air = b.on(FT8)
    assert air.send("CQ K1ABC FN42", EPOCH // 15, 1200)
    [h] = b.sent(FT8)
    assert abs(h.dt_s) < 0.05 and len(b.audio.transmitted[0][1]) < 12 * RATE
    assert not air.send("CQ K1ABC FN42", EPOCH // 15, 1200) and "too late" in b.said[-1]


def test_a_message_that_hashes_our_call_leaves_an_identification_owed(bench):
    b = bench(call="PJ4/K1ABC")
    air = b.on(FT8)
    air.send("W9XYZ <PJ4/K1ABC> -11", air.next_slot(), 1200)
    assert b.identity.unnamed
    air.send("CQ PJ4/K1ABC", air.next_slot(), 1200)
    assert not b.identity.unnamed


@pytest.mark.parametrize("call,grid,watts,texts", [
    ("K1ABC", "FN42ab", 5, ["K1ABC FN42 37"]), ("K1ABC", "fn42", 40, ["K1ABC FN42 47"]),
    ("PJ4/K1ABC", "FK52ud", 5, ["PJ4/K1ABC 37", "<PJ4/K1ABC> FK52UD 37"]),
    ("PJ4/K1ABC", "FK52", 5, ["PJ4/K1ABC 37"])])
def test_the_beacon_messages(call, grid, watts, texts):
    assert W.beacons(call, grid, watts) == texts
    assert all(pack(WSPR, t) for t in texts)


def test_the_key_limit_names_the_setting_to_change():
    W.check(configuration(max_key_s=30), FT8, None)
    with pytest.raises(RigError, match=r"\[rig\] max_key_s is 10. Set it to 20"):
        W.check(configuration(max_key_s=10), FT8, 5)
    with pytest.raises(RigError, match="transmit"):
        W.check(configuration(transmit=False), FT8, None)


def test_the_usual_dial_is_one_the_profile_allows():
    cfg = config.StationConfig(
        station=config.Station(mycall="K1ABC", control="local", regulatory="part97",
                               regulatory_settings={"licence": "general"}),
        rig=config.Rig(cat="none"), audio=config.Audio(), protocols={})
    assert W.dial_for(WSPR, 60, cfg, 5) == 5364700
    assert W.dial_for(WSPR, 40, cfg, 5) == 7038600
    with pytest.raises(ValueError, match="no usual dial"):
        W.dial_for(WSPR, 11, cfg, 5)


def test_a_wrong_clock_is_put_right_and_an_unchecked_one_is_said():
    said, now, mono = [], [100.0], [7.0]
    clock = W.Clock(lambda: now[0], lambda: mono[0])
    clock.check("example.test", say=said.append, ask=lambda server: (1.8, 0.02))
    assert clock() == 101.8 and "1.80 s slow" in said[0] and "hfmodem clock --set" in said[0]
    now[0], mono[0] = 111.8, 17.0       # ten seconds on, and set right meanwhile
    assert clock() == pytest.approx(111.8)
    clock.check("example.test", say=said.append, ask=lambda server: (0.03, 0.02))
    assert clock() == 111.8
    clock.check("example.test", say=said.append, ask=lambda server: None)
    assert "not checked" in said[-1]


def test_the_station_is_taken_and_handed_back(monkeypatch, tmp_path):
    from hfmodem.core import native_capabilities
    monkeypatch.setattr(native_capabilities, "require_station", lambda: {})
    monkeypatch.setenv("HFMODEM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(process.Station, "_install_signals", lambda self: None)
    init = process.Station.__init__
    monkeypatch.setattr(process.Station, "__init__", lambda self, cfg, **kw: init(self, cfg, replay=np.zeros(1), **kw))
    seen, said = [], []
    cfg = configuration(centre_hz=14075500, max_key_s=140)
    assert W.fly(cfg, None, WSPR, seen.append, dial_hz=None, watts=5, say=said.append) == 0
    assert any("set the radio to 5 W yourself" in line for line in said)
    assert (seen[0].dial_hz, seen[0].watts, seen[0].call) == (14074000, 5, "K1ABC")
    assert seen[0].station.state == "observing" and not seen[0].station.closing_cwid


def taken(monkeypatch, tmp_path):
    from hfmodem.core import native_capabilities
    monkeypatch.setattr(native_capabilities, "require_station", lambda: {})
    monkeypatch.setenv("HFMODEM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(process.Station, "_install_signals", lambda self: None)
    init = process.Station.__init__
    monkeypatch.setattr(process.Station, "__init__",
                        lambda self, cfg, **kw: init(self, cfg, replay=np.zeros(600 * RATE, np.float32), **kw))


@pytest.mark.parametrize("mode", ["cw", "mode", "none"])
def test_errand_identifies_unnamed_output(monkeypatch, tmp_path, mode):
    from hfmodem.station import errand
    taken(monkeypatch, tmp_path)
    cfg = configuration(centre_hz=14075500, max_key_s=140)
    cfg = replace(cfg, station=replace(cfg.station, id_mode=mode))
    stations = []

    def work(station):
        station.arbiter.identity.note_transmitted()
        stations.append(station)

    assert errand.run(cfg, None, work) == 0
    assert stations[0].closing_cwid is (mode != "none")


@pytest.mark.posix_only('fake rigctld under the POSIX supervisor')
@pytest.mark.parametrize('ending', ['done', 'error', 'stop', 'hear', 'put back'])
def test_errand_owns_its_tuning_daemon(monkeypatch, tmp_path, fake_daemon, ending):
    from hfmodem.core import claim, native_capabilities
    from hfmodem.station import errand, reconnect
    from hfmodem.tests.core.fakerig import FakePtt
    from hfmodem.tests.core.test_cat_lines import station
    cfg = station(f'port = {fake_daemon.port}', ptt=f'port = "{tmp_path}/ptt"', cat_port=fake_daemon.endpoint)
    cfg = replace(cfg, station=configuration().station)
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('HAMLIB_BIN', str(tmp_path))
    monkeypatch.setattr(native_capabilities, 'require_station', lambda: {})
    monkeypatch.setattr(reconnect, 'attach', lambda station: None)
    monkeypatch.setattr(process.Station, '_install_signals', lambda self: None)
    monkeypatch.setattr(process.Station, 'open_audio', lambda self: setattr(self, 'audio', ReplayAudio(np.zeros(1))))
    line = FakePtt()
    line.open = lambda: None
    monkeypatch.setattr(process.keying, 'line', lambda cfg: line)
    monkeypatch.setattr(process.Rig, 'arm', lambda self, **kw: None)
    children = []

    def work(owner):
        assert owner.rig.dial() == 7100000
        children.append(owner._rigctld)
        assert children[0].alive()
        if ending == 'error':
            raise RigError('errand failed')
        if ending == 'stop':
            owner._signal(2, None)

    if ending == 'hear':
        assert W.hear(cfg, None, FT8, lambda air: work(air.station)) == 0
    elif ending == 'put back':
        monkeypatch.setattr(process.Station, 'borrow', lambda self, found: work(self))
        assert errand.put_back(cfg, None, object()) == 0
    elif ending == 'error':
        with pytest.raises(RigError, match='errand failed'):
            errand.run(cfg, None, work)
    else:
        assert errand.run(cfg, None, work) == (130 if ending == 'stop' else 0)
    assert not children[0].alive()
    assert '--set-conf=ptt_type=None' in fake_daemon.records()[0]['argv']
    claim.release(claim.acquire('test', 'next'))


@pytest.mark.parametrize("when", ["during a transmission", "during the closing identification"])
def test_a_stop_unkeys_at_once_and_nothing_is_keyed_after_it(monkeypatch, tmp_path, when):
    taken(monkeypatch, tmp_path)
    keyed, ended, stations = [], [], []

    def stopping(key):
        def down(emission, *, why, **kw):
            keyed.append(why)
            if (why == "ident transmit") == (when != "during a transmission"):
                token = key(emission, why=why, **kw)
                stations[0]._signal(2, None)
                assert sleep_until(lambda: stations[0].arbiter._closed, time.monotonic() + 10)
                return token
            return key(emission, why=why, **kw)
        return down

    def send(station):
        station.arbiter.submit(TxRequest(LIVE, 0, protocol="ft8", audio=np.zeros(12 * RATE, np.float32),
                                         emission=W.emission(FT8, station.rig.dial(), 1200, 5)))

    def session(air):
        stations.append(air.station)
        air.station.rig.key = stopping(air.station.rig.key)
        air.station.audio.blocksize, air.station.is_ready = 480, True
        if when == "during a transmission":
            with pytest.raises(BurstInvalidated):
                send(air.station)
            with pytest.raises(Refused, match="closed"):
                send(air.station)
            ended.append(True)
        else:
            air.station.arbiter.identity.note_transmitted()
    assert W.fly(configuration(centre_hz=14075500, max_key_s=140), None, FT8, session, dial_hz=None,
                 say=lambda line: None) == 130
    assert keyed == (["ft8 transmit"] if when == "during a transmission" else ["ident transmit"])
    assert ended == ([True] if when == "during a transmission" else []) and not stations[0].rig


class Radio:
    """CAT for the virtual rig: it holds a mode and a power, and says when it is set while keyed."""

    def __init__(self, rig):
        self.rig, self.name, self.watts = rig, "LSB", 85
        self.freq, self.clock, self.set_while_keyed = rig.dial, lambda: 0, False

    def mode(self):
        return SimpleNamespace(mode=self.name, passband_hz=2400)

    def set_mode(self, mode, width):
        self.name, self.set_while_keyed = mode, self.set_while_keyed or self.rig.keyed
        return True

    def read(self, command, prefix):
        return f"{int(self.watts):03d}"

    def set_power(self, watts):
        self.watts, self.set_while_keyed = watts, self.set_while_keyed or self.rig.keyed


@pytest.mark.parametrize("ending", ["done", "stop", "error", "a contact follows", "stop before a contact"])
def test_a_borrowed_radio_goes_back_as_it_was_found(monkeypatch, tmp_path, capsys, ending):
    from hfmodem.station import errand
    taken(monkeypatch, tmp_path)
    radios, asked, open_rig = [], [], process.Station.open_rig

    def opened(self, **kw):
        rig = open_rig(self, **kw)
        rig.cat, rig.operations = Radio(rig), SimpleNamespace(lease=nullcontext)
        radios.append(rig.cat)
        return rig
    monkeypatch.setattr(process.Station, "open_rig", opened)

    def work(station):
        station.rig.tune(14036000 + 1500)
        station.rig.cat.set_mode("PKTUSB", 0)
        station.rig.cat.set_power(20)
        if ending == "error":
            raise RigError("the tuner did not verify")
        if ending.startswith("stop"):
            key = station.rig.key

            def down(*args, **kw):
                token = key(*args, **kw)
                station._signal(2, None)
                assert sleep_until(lambda: station.arbiter._closed, time.monotonic() + 10)
                return token
            station.rig.key = down
            station.arbiter.submit(TxRequest(LIVE, 0, protocol="ft8", audio=np.zeros(12 * RATE, np.float32),
                                             emission=W.emission(FT8, station.rig.dial(), 1200, 5)))

    def run():
        cfg = configuration(centre_hz=3701500, max_key_s=140)
        cfg = replace(cfg, rig=replace(cfg.rig, cat="yaesu"))
        return errand.run(cfg, None, work, hand_on=lambda found, stopped: asked.append((stopped, radios[0].rig.keyed))
                          or not stopped and "contact" in ending)
    if ending == "error":
        with pytest.raises(RigError, match="tuner"):
            run()
    else:
        assert run() == (130 if ending.startswith("stop") else 0)
    [radio] = radios
    now = radio.freq(), radio.name, radio.watts
    assert now == ((14036000, "PKTUSB", 20) if ending == "a contact follows" else (3700000, "LSB", 85))
    assert ("3700 kHz, LSB, 85 W, as it was found" in capsys.readouterr().out) == (ending != "a contact follows")
    assert not radio.set_while_keyed and asked == [(ending.startswith("stop"), False)]


@pytest.mark.parametrize("signals", [1, 2])
def test_a_second_stop_cuts_the_putting_back_short_and_the_run_still_returns(monkeypatch, tmp_path, capsys, signals):
    from hfmodem.station import errand
    taken(monkeypatch, tmp_path)
    order, stations, open_rig = [], [], process.Station.open_rig

    def opened(self, **kw):
        rig = open_rig(self, **kw)
        rig.cat, rig.operations = Radio(rig), SimpleNamespace(lease=nullcontext)
        rig.panic = lambda *a: order.append("panic")
        stations.append(self)
        return rig
    monkeypatch.setattr(process.Station, "open_rig", opened)

    def work(station):
        station.rig.tune(14036000 + 1500)
        tune = station.rig.tune

        def back(centre):
            order.append("back")
            tune(centre)
            for _ in range(signals):
                station._signal(2, None)
                assert sleep_until(lambda: station._signal_seen == station._signals, time.monotonic() + 10)
        station.rig.tune = back
    cfg = configuration(centre_hz=3701500, max_key_s=140)
    cfg = replace(cfg, rig=replace(cfg.rig, cat="yaesu"))
    assert errand.run(cfg, None, work, hand_on=lambda found, stopped: order.append("kept")) == 130
    out = capsys.readouterr().out
    assert order == ["kept", "back"]
    assert ("RADIO NOT RESTORED" in out and "stopped before it was done" in out) == (signals == 2)
    assert ("the radio is back on" in out) == (signals == 1)


def test_a_radio_that_may_still_be_keyed_is_not_set_and_that_is_said(capsys):
    from hfmodem.station.borrowed import Found
    station = process.Station(configuration(), replay=np.zeros(4800, np.float32))
    station.found, station.hand_on = Found(3700000, "LSB", 0, 85), lambda found, stopped: False
    station._put_back("arbiter: still sending")
    assert "RADIO NOT RESTORED: it was found on 3700 kHz, LSB, 85 W (arbiter: still sending)" in capsys.readouterr().out


def test_the_power_stated_is_within_the_clamp(monkeypatch, tmp_path):
    from hfmodem.core import native_capabilities
    monkeypatch.setattr(native_capabilities, "require_station", lambda: {})
    monkeypatch.setenv("HFMODEM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(process.Station, "_install_signals", lambda self: None)
    init = process.Station.__init__
    monkeypatch.setattr(process.Station, "__init__", lambda self, cfg, **kw: init(self, cfg, replay=np.zeros(1), **kw))
    seen, said = [], []
    W.fly(configuration(centre_hz=14075500, max_key_s=140, power_clamp_w=40), None, FT8, seen.append,
          dial_hz=None, watts=100, say=said.append)
    assert seen[0].watts == 40 and any("40 W station clamp" in line for line in said)


def test_a_message_that_only_just_fits_is_marked():
    line = [W.spell(W.Heard("wspr", EPOCH, "K1ABC FN42 37", 0, "K1ABC", "", "FN42", -28, 1500, 0.1, sure=s))
            for s in (True, False)]
    assert line[1] == line[0] + "  ?"


@pytest.mark.parametrize("changes,told", [
    ({}, ("K1ABC", 14075500, EPOCH, "FT8", "FN42", -12)),
    (dict(sure=False), None), (dict(dial_hz=None), None),
    (dict(message="<K1ABC> FK52UD 37"), None), (dict(call="", message="TNX BOB"), None)])
def test_only_sure_messages_that_spell_their_sender_are_reported(changes, told):
    h = W.Heard("ft8", EPOCH, "CQ K1ABC FN42", 0, "K1ABC", "CQ", "FN42", -12, 1500, 0.1, dial_hz=14074000)
    s = W.spot(replace(h, **changes))
    assert (s and (s.call, s.frequency_hz, s.received_at, s.mode, s.grid, s.snr_db)) == told


def test_a_dial_moved_by_hand_leaves_what_was_heard_without_a_frequency():
    band = np.zeros(RATE * 40, np.float32)
    x = render(FT8, pack(FT8, "CQ W9XYZ EN37"), 900, RATE).audio
    band[round(4.5 * RATE):round(4.5 * RATE) + len(x)] = 0.1 * x
    b = Bench(band=band)
    air, heard = b.on(FT8), []
    b.rig.dial = lambda: 7074000
    air.until(EPOCH + 16, heard.append)
    [h] = heard
    assert h.call == "W9XYZ" and h.dial_hz is None and air.dial_hz == 7074000
    assert any("7074 kHz" in line for line in b.said)


def test_a_sounding_names_us_on_each_band_and_listens_there():
    band = np.zeros(RATE * 170, np.float32)
    x = render(FT8, pack(FT8, "CQ W9XYZ EN37"), 900, RATE).audio
    band[round(4.5 * RATE):round(4.5 * RATE) + len(x)] = 0.1 * x
    b = Bench(band=band)
    air, heard, dials = b.on(FT8), [], []

    def tune(dial_hz):
        dials.append(dial_hz)
        b.rig.dial = lambda: dial_hz
        air.moved()
    air.tune = tune
    sent, ended = {}, {}
    W.sounding(air, {40: 7074000, 20: 14074000}, None, heard=heard.append, sent=sent, ended=ended, whole=set())
    assert not ended
    assert dials == [7074000, 14074000] and [h.message for h in heard] == ["CQ W9XYZ EN37"]
    assert heard[0].band_m == 40
    out = b.sent(FT8)
    assert [h.message for h in out] == ["CQ K1ABC FN42"] * 4
    assert [h.slot for h in out] == [*sent[40], *sent[20]]
    assert all(abs(h.offset_hz - 900) > 100 for h in out[:2])


def test_a_wspr_sounding_is_one_transmission_and_a_slot_of_listening():
    b = Bench()
    air = b.on(WSPR, watts=5)
    air.tune = lambda dial_hz: air.moved()
    sent = {}
    W.sounding(air, {20: 14095600}, None, heard=lambda h: None, sent=sent, ended={}, whole=set())
    assert sent == {20: [EPOCH]}
    assert [h.message for h in b.sent(WSPR)] == ["K1ABC FN42 37"] and b.clock() > EPOCH + 230


@pytest.mark.parametrize("bursts", [0, 1])
def test_a_dial_turned_by_hand_ends_that_band_and_credits_it_with_nothing(bursts):
    b = Bench(dial=7074000)
    air, sent, ended, dials = b.on(FT8), {}, {}, []

    def tune(dial_hz):
        dials.append(dial_hz)
        b.rig.dial = lambda: 14030000 if dials == [7074000] and len(b.audio.transmitted) >= bursts else dial_hz
        air.dial_hz = dial_hz
    air.tune = tune
    W.sounding(air, {40: 7074000, 30: 10136000}, None, heard=lambda h: None, sent=sent, ended=ended, whole=set())
    assert sent[40] == [] and "moved to 14030 kHz" in ended[40]
    assert len(sent[30]) == 2 and len(b.audio.transmitted) == bursts + 2 and 30 not in ended


def test_listening_hears_whole_slots_on_each_band_and_sends_nothing():
    band = np.zeros(RATE * 170, np.float32)
    x = render(FT8, pack(FT8, "CQ W9XYZ EN37"), 900, RATE).audio
    band[round(4.5 * RATE):round(4.5 * RATE) + len(x)] = 0.1 * x
    b = Bench(band=band)
    air, heard, began, ended = b.on(FT8), [], {}, {}

    def tune(dial_hz):
        b.rig.dial = lambda: dial_hz
        air.moved()
    air.tune = tune
    W.listening(air, {40: 7074000, 20: 14074000}, 2, heard=heard.append, began=began, ended=ended)
    assert [(h.message, h.band_m) for h in heard] == [("CQ W9XYZ EN37", 40)]
    assert began[40] % 15 == 0 and began[20] >= began[40] + 30 and not ended
    assert not b.audio.transmitted


def test_a_station_that_only_listens_never_has_a_transmitter(monkeypatch, tmp_path):
    from hfmodem.core import native_capabilities
    monkeypatch.setattr(native_capabilities, "require_station", lambda: {})
    monkeypatch.setenv("HFMODEM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(process.Station, "_install_signals", lambda self: None)
    init = process.Station.__init__
    monkeypatch.setattr(process.Station, "__init__", lambda self, cfg, **kw: init(self, cfg, replay=np.zeros(1), **kw))
    seen, tuned = [], []
    monkeypatch.setattr("hfmodem.station.tuning.tune", lambda station, hz, **kw: tuned.append(hz))

    def session(air):
        seen.append((air.station.arbiter, air.station.cfg.station.transmit))
        air.tune(7074000)
    assert W.hear(configuration(centre_hz=14075500), None, FT8, session, say=lambda line: None) == 0
    assert seen == [(None, False)] and tuned == [7074000]


class Choosing(W.Turns):
    """Leaves out `refused`, and leaves the band `leaving` once `air` has it."""

    def __init__(self, refused=(), leaving=None):
        self.refused, self.leaving, self.asked = refused, leaving, []

    def next(self, band_m):
        self.asked.append(band_m)
        return band_m not in self.refused

    def left(self, band_m):
        return "skipped by the operator" if band_m == self.leaving else ""


@pytest.mark.parametrize("choice, transmitted", [(dict(refused=[40]), {20: 2}), (dict(leaving=40), {20: 2})])
def test_a_band_that_is_skipped_is_not_sent_on_and_the_next_one_is(choice, transmitted):
    b = Bench()
    air, sent, ended = b.on(FT8), {}, {}
    air.tune = lambda dial_hz: air.moved()
    turns = Choosing(**choice)
    W.sounding(air, {40: 7074000, 20: 14074000}, None, heard=lambda h: None, sent=sent, ended=ended, whole=set(), turns=turns)
    assert turns.asked == [40, 20] and {band: len(at) for band, at in sent.items() if at} == transmitted
    assert len(b.audio.transmitted) == 2 and turns.halt == air.halt


def test_a_band_skipped_while_it_is_sent_on_goes_off_the_air_and_the_next_is_sounded():
    b = Bench()
    air, sent, ended, turns = b.on(FT8), {}, {}, Choosing()
    b.stop_transmit = lambda: None
    air.tune = lambda dial_hz: air.moved()
    send = air.send

    def cut(text, slot, hz, **more):
        if turns.asked == [40]:
            turns.leaving = 40
            turns.halt()
        return send(text, slot, hz, **more)
    air.send, whole = cut, set()
    W.sounding(air, {40: 7074000, 20: 14074000}, None, heard=lambda h: None, sent=sent, ended=ended, whole=whole, turns=turns)
    assert sent[40] == [] and "skipped" in ended[40] and len(sent[20]) == 2 and len(b.audio.transmitted) == 2
    assert whole == {20}


@pytest.mark.parametrize("moved_s", [9 * 3600, -3600])
@pytest.mark.parametrize("when", ["while listening", "after the call was handed over"])
def test_nothing_is_keyed_after_the_clock_moves(moved_s, when):
    b, off = Bench(), [0.0]
    air = W.OnAir(b, FT8, clock=lambda: b.clock() + off[0], say=b.said.append)
    air.tune = lambda dial_hz: air.moved()
    turns, sent, ended = Choosing(), {}, {}
    turns.left = lambda band_m: "the clock moved" if off[0] else ""
    submit, listen = b.arbiter.submit, air.listen

    def handed(request):
        if when != "while listening":
            off[0] = moved_s
        return submit(request)

    def heard():
        if when == "while listening" and b.audio.samples > 2 * RATE:
            off[0] = moved_s
        return listen()
    b.arbiter.submit, air.listen = handed, heard
    W.sounding(air, {40: 7074000}, None, heard=lambda h: None, sent=sent, ended=ended, whole=set(), turns=turns)
    assert b.audio.transmitted == [] and sent[40] == [] and ended[40] == "cut short: the clock moved"
    assert b.audio.samples < 60 * RATE


def test_a_call_cut_short_by_a_stop_is_known():
    b = Bench()
    air, sent, ended, key = b.on(FT8), {}, {}, b.rig.key
    air.tune = lambda dial_hz: air.moved()

    def down(*args, **kw):
        token = key(*args, **kw)
        b._stop.set()
        b.arbiter.revoke()
        return token
    b.rig.key = down
    with pytest.raises(BurstInvalidated):
        W.sounding(air, {40: 7074000, 20: 14074000}, None, heard=lambda h: None, sent=sent, ended=ended, whole=set())
    assert len(sent[40]) == 1 and list(sent) == [40] and ended == {40: W.CUT}


def test_a_first_call_cut_off_by_a_skip_is_kept_and_is_not_whole():
    b, turns = Bench(), Choosing()
    air, sent, ended, whole, key = b.on(FT8), {}, {}, set(), b.rig.key
    air.tune = lambda dial_hz: air.moved()

    def down(*args, **kw):
        token = key(*args, **kw)
        if turns.asked == [40]:
            turns.leaving = 40
            b.arbiter.revoke()
        return token
    b.rig.key = down
    W.sounding(air, {40: 7074000, 20: 14074000}, None, heard=lambda h: None, sent=sent, ended=ended, whole=whole,
               turns=turns)
    assert len(sent[40]) == 1 and "cut short" in ended[40] and len(sent[20]) == 2 and whole == {20}


OHFD30 = MODES["ohfd30"]


def test_an_ohfd_series_begins_at_any_second_and_counts_itself(bench):
    b = bench(dial=14085000, lead_s=3.3)
    air = b.on(OHFD30, watts=5)
    texts = W.introductions(OHFD30, air.call, "FN42ab", air.watts)
    assert W.series(air, texts, 2570, times=2, every=40, heard=b.said.append) == 2
    (one, x), (two, _) = b.audio.transmitted
    assert (two - one) / RATE == pytest.approx(40, abs=0.01) and one / RATE < 5
    assert len(x) == round(OHFD30.duration_s * RATE)
    quiet = 1e-4 * noise(np.random.default_rng(1), OHFD30.duration_s, RATE)
    heard = [decode(OHFD30, quiet + y, RATE)[0] for _, y in b.audio.transmitted]
    assert [h.message for h in heard] == ["K1ABC FN42AB 37dBm", "K1ABC FN42AB 37dBm #1"]
    assert not b.identity.unnamed


def test_a_listener_is_told_of_received_audio_and_never_while_it_sends(bench):
    b = bench(band=np.zeros(95 * RATE, np.float32), dial=14085000)
    air, times = b.on(OHFD30), []
    air.listened = lambda: times.append(b.audio.samples)
    W.series(air, ["K1ABC"], 2600, times=1, every=60, heard=b.said.append)
    [(at, sent)] = b.audio.transmitted
    assert min(times) < at and max(times) > at + len(sent) + 20 * RATE
    assert not any(at < t < at + len(sent) for t in times)


def test_a_late_ohfd_start_loses_none_of_the_transmission(bench):
    b = bench(dial=14085000, lead_s=-0.8)
    assert b.on(OHFD30).send("K1ABC", EPOCH, 2570)
    [(_, x)] = b.audio.transmitted
    assert len(x) == round(OHFD30.duration_s * RATE)


def test_another_ohfd_beacon_is_heard_after_ours(bench):
    band = noise(np.random.default_rng(5), 100, RATE)
    add(band, render(MODES["ohfd60"], pack(MODES["ohfd60"], "W9XYZ EN37AB"), 2540, RATE).audio, 35, -10, RATE)
    b = bench(band=0.05 * band, dial=14085000)
    heard = []
    W.series(b.on(MODES["ohfd60"]), ["K1ABC"], 2600, times=0, every=5, heard=heard.append)
    air = b.on(MODES["ohfd60"])
    air.until(b.clock() + 99, heard.append)
    [h] = heard
    assert (h.mode, h.message, h.dial_hz) == ("ohfd60", "W9XYZ EN37AB", 14085000)
    assert h.slot - EPOCH == pytest.approx(31, abs=0.1) and "OHFD60" in W.spell(h)
    told = W.spot(h)
    assert (told.call, told.mode, told.grid) == ("W9XYZ", "OHFD60", "EN37AB")


@pytest.mark.parametrize("call,grid,watts,first", [
    ("K1ABC", "FN42ab12", 5, "K1ABC FN42AB 37dBm"), ("K1ABC", "FN42", None, "K1ABC FN42MM"),
    ("VP2E/W1AB/P", "FK88lf", .001, "VP2E/W1AB/P FK88LF 0dBm")])
def test_what_an_ohfd_beacon_says(call, grid, watts, first):
    texts = W.introductions(OHFD30, call, grid, watts)
    assert texts[0] == first and len(set(texts)) == 8
    assert all(W.names(OHFD30, pack(OHFD30, t), call) for t in texts)


def test_an_ohfd_ssid_does_not_hide_who_sent_it():
    h = Heard("ohfd30", EPOCH, "K1ABC-7 FN42AB", 0, "K1ABC", "", "FN42AB", -20, 2580, None, dial_hz=14085000)
    assert W.spot(h).call == "K1ABC"


def test_ohfd_has_its_own_place_in_the_band():
    for mode in OHFD:
        for _ in range(20):
            sent = W.emission(mode, 14085000, W.anywhere(mode), 5)
            assert 2500 <= sent.audio_lo_hz and sent.audio_hi_hz <= 2700


def test_an_ohfd_page_to_us_and_an_emergency_report_get_no_reply(bench):
    from hfmodem.harrier import ohfd
    from hfmodem.tests.harrier.test_ohfd import EXAMPLES
    band = noise(np.random.default_rng(17), 115, RATE)
    page, report = EXAMPLES["vectors"][7:9]
    for vector, at in ((page, 3), (report, 40)):
        tones = np.array(list(map(int, vector["symbols"])))
        add(band, ohfd.SPEEDS[vector["speed"]].waveform(tones, 2540, RATE), at, -10, RATE)
    b = bench(band=.05 * band, call="NT7S", dial=14085000)
    heard = []
    b.on(OHFD30).until(b.clock() + 114, heard.append)
    assert [h.message for h in heard] == [page["line"], report["line"]]
    assert heard[0].to == "NT7S" and W.spell(heard[0]).endswith(page["line"])
    assert not b.audio.transmitted


@pytest.mark.parametrize("occupied", [False, True])
def test_ohfd_sounding_listens_first_and_sends_one_beacon_if_clear(bench, occupied):
    samples = .01 * noise(np.random.default_rng(15), 80, RATE)
    if occupied:
        samples[:6 * RATE] += .1 * np.sin(2 * np.pi * 2600 * np.arange(6 * RATE) / RATE)
    station = bench(band=samples, dial=14085000)
    air = station.on(OHFD30, watts=5)
    air.tune = lambda dial: air.moved()
    sent, ended, whole = {}, {}, set()
    W.sounding(air, {20: 14085000}, None, heard=lambda h: None, sent=sent, ended=ended, whole=whole)
    if occupied:
        assert not whole and not station.audio.transmitted and 'busy' in ended[20]
        return
    [(at, signal)] = station.audio.transmitted
    assert at >= 5 * RATE and len(signal) == 1320960
    assert whole == {20} and not ended and len(sent[20]) == 1
    [(end, hz, message)] = air.went
    assert hz == pytest.approx(14087575) and message == 'K1ABC FN42AB 37dBm'
    assert station.clock() - end > 30


def test_listening_for_ohfd_hears_a_slower_beacon_without_keying(bench):
    band = noise(np.random.default_rng(5), 135, RATE)
    mode = MODES["ohfd60"]
    add(band, render(mode, pack(mode, "W9XYZ EN37AB"), 2540, RATE).audio, 35, -10, RATE)
    station = bench(band=.05 * band, dial=14085000)
    air = station.on(OHFD30)
    air.tune = lambda dial: air.moved()
    heard, began, ended = [], {}, {}
    W.listening(air, {20: 14085000}, 130, heard=heard.append, began=began, ended=ended)
    assert [(h.mode, h.call) for h in heard] == [("ohfd60", "W9XYZ")]
    assert not station.audio.transmitted and not ended
    assert 130 <= station.clock() - began[20] < 131


@pytest.mark.parametrize("name,start", [("australia", 69600), ("local", -21360), ("weak_remote", 0)])
def test_ft8_keeps_every_message_from_the_complete_late_window(bench, name, start):
    from hfmodem.core import wav
    from hfmodem.tests import evidence
    path = evidence.CORPUS / "regress" / "fixtures" / f"neg_ft8_{name}.wav"
    if not path.is_file():
        pytest.skip("off-air FT8 recordings unavailable")
    audio = wav.read(path, RATE)[:start + round(14.24 * RATE)]
    expected = decode(FT8, audio, RATE, start=start)
    b = bench(lead_s=start / RATE, band=audio, call="K1TST")
    air = b.on(FT8)
    air.wait(len(audio) / RATE - 1.1)
    heard = air.listen()
    air.wait(1.1)
    heard += air.listen()
    assert {h.bits for h in expected} <= {h.bits for h in heard}
    assert len(heard) == len({h.bits for h in heard})
    assert all(h.slot == EPOCH and h.dial_hz == 14074000 for h in heard)


@pytest.mark.parametrize("mode,text", [(FT8, "CQ K1ABC FN42"), (WSPR, "K1ABC FN42 37")])
@pytest.mark.parametrize("misses", [1, 99])
def test_a_card_deadline_miss_delays_the_whole_transmission_or_leaves_it(bench, mode, text, misses):
    b = bench()
    air = b.on(mode, watts=5)
    attempted, submit = [], b.arbiter.submit

    def late(request):
        attempted.append(request)
        if len(attempted) <= misses:
            raise W.MissedIndex("late", 720)
        submit(request)

    b.arbiter.submit = late
    went = air.send(text, air.next_slot(), 1500, manual=False)
    assert {len(r.audio) for r in attempted} == {round(mode.duration_s * RATE)}
    assert 0 < attempted[-1].at - attempted[0].at <= RATE
    if misses == 1:
        assert went and "started 115 ms late" in b.said[-1]
    else:
        assert not went and "nothing sent" in b.said[-1] and not b.audio.transmitted


def test_completed_results_keep_the_dial_of_the_capture_across_a_hop(bench):
    b = bench(dial=14095600, band=np.zeros(2 * RATE, np.float32))
    air = b.on(WSPR)
    old = air._visit
    b.rig.dial = lambda: 7038600
    air.moved()
    h = Heard("wspr", EPOCH, "W9XYZ EN37 37", 1, "W9XYZ", "", "EN37", -10, 1500, 0, dial_hz=14095600)
    air.decoder._results.put((old, ([h], None)))
    assert air.listen() == [h]
    assert air.dial_hz == 7038600
