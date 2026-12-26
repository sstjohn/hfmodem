# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""SITOR-A as a station lane: config, the host port, and two stations on the wall clock."""
import socket
import time
import tomllib

import pytest

from hfmodem.core import config
from hfmodem.lanner import arq
from hfmodem.lanner.arqhost import SitorHost
from hfmodem.lanner.arqstation import ArqStation, settings
from hfmodem.tests.core.test_host_teardown import loopback_bind as loopback_bind
from hfmodem.tests.core.test_link import _repo
from hfmodem.tests.lanner.radios import Card, Path, Radio, Station

GOOD = {"enabled": True, "host": "sitor", "port": 8344, "addresses": ["32610", "364775427"]}


def _parse(**change):
    raw = tomllib.loads((_repo() / "examples" / "station.toml").read_text())
    raw["protocols"] = {"sitor": dict(GOOD, **change)}
    return config.parse(raw)


def test_config():
    assert _parse(options={"answerback": "32610 SHIP X", "reply_ms": 70}).protocols["sitor"].enabled
    for bad, why in (({"addresses": []}, "addresses"), ({"addresses": ["123"]}, "addresses"),
                     ({"addresses": ["32610", "QCXT"]}, "twice"), ({"options": {"answerback": "a@b"}}, "telex"),
                     ({"options": {"reply_ms": 5}}, "reply_ms"), ({"options": {"answer": 1}}, "answer"),
                     ({"options": {"quiet_s": -1}}, "quiet_s"), ({"options": {"speed": 100}}, "speed")):
        with pytest.raises(config.ConfigError, match=why):
            _parse(**bad)


def test_the_example_station_file_has_it():
    raw = tomllib.loads((_repo() / "examples" / "station.toml").read_text())
    raw["protocols"] = {"sitor": dict(raw["protocols"]["sitor"], enabled=True)}
    config.parse(raw)


@pytest.fixture
def host():
    station = ArqStation(["32610"], settings({}), take=lambda: [], send=lambda *a: None)
    station.start()
    served = SitorHost(station, port=0)
    served.start_background()
    yield served
    served.stop()
    station.stop()


def test_the_host_port(host):
    with socket.create_connection(("127.0.0.1", host.port), timeout=5) as s:
        f = s.makefile("rwb")

        def ask(line):
            f.write(line.encode() + b"\r\n")
            f.flush()
            return f.readline().decode().strip()

        assert ask("VERSION") == "OK hfmodem-sitor 1"
        assert ask("status").startswith("OK STATUS STANDBY ADDRESS 32610 ")
        assert ask("SEND hello") == "ERR not in a contact"
        assert ask("CALL 12") .startswith("ERR '12' is not a number")
        assert ask("CALL 364775427") == "ERR a nine-digit call needs a nine-digit address of your own"
        assert ask("CALL 3000") == "OK CALL 3000 (KVVV)"
        assert ask("CALL 3000") == "ERR already in a contact"
        assert ask("STATUS").startswith("OK STATUS CALLING ")
        assert ask(r"SEND two\r\nlines") == "OK SEND 10"
        assert ask("SEND") == "ERR nothing to send"
        assert ask("LINE") == "OK LINE 2"
        assert ask("LINE a@b") == "ERR no telex character for '@'"
        assert {ask("ABORT"), f.readline().decode().strip()} == {"ENDED stopped", "OK ABORT"}
        assert ask("NONSENSE") == "ERR no such command here: 'NONSENSE'"


def test_text_is_told_in_lines(host):
    def told(kind, text=""):
        return host.event(arq.Event(kind, text))
    assert told("TEXT", "ONE\r\nTW") == ["RX ONE\\r\\n"]
    assert told("TEXT", "O") == []
    assert told("IDLE") == ["RX TWO"]
    assert told("IDLE") == []
    assert told("TEXT", "X" * 85) == ["RX " + "X" * 80]
    assert told("ENDED", "ended") == ["RX XXXXX", "ENDED ended"]


@pytest.mark.slow
@pytest.mark.realtime
@pytest.mark.parametrize("ms, radio, delay_ms, id_s", [
    pytest.param((12, 12, 20), (25, 15), 3, 600, id="usual"),
    pytest.param((10, 25, 20), (38, 40), 0.5, 600, id="slower card and relay"),
    pytest.param((12, 12, 20), (25, 15), 18, 600, id="far away"),
    pytest.param((12, 12, 20), (25, 15), 3, 8, id="a CW callsign due during the contact waits for ENDED"),
])
def test_two_stations_through_card_arbiter_and_ptt(ms, radio, delay_ms, id_s, monkeypatch):
    def station(own, **options):
        return Station(Card(in_ms=ms[0], out_ms=ms[1], codec_ms=ms[2]), Radio(*radio), own, id_s=id_s, **options)

    def wait(done, seconds=40):
        end = time.monotonic() + seconds
        while not done():
            assert time.monotonic() < end, (list(a.host.log), list(b.host.log))
            time.sleep(0.02)

    ended = {}
    event = SitorHost.event

    def record_end(host, ev):
        if ev.kind == "ENDED":
            ended[host] = time.monotonic()
        return event(host, ev)

    if id_s < 60:
        monkeypatch.setattr(SitorHost, "event", record_end)
    a, b = station(["3000", "364775427"]), station(["32610", "366000001"], answerback="32610 SHIP X")
    with Path(a, b, delay_ms=delay_ms):
        time.sleep(0.3)
        a("CALL 32610")
        a("LINE HELLO SHIP")
        a("WRU")
        wait(lambda: "+?" in a.text)
        a("OVER")
        b("LINE GOOD EVENING")
        wait(lambda: "DELIVERED" in b.host.log)
        b("BYE")
        wait(lambda: any(ln.startswith("ENDED") for ln in a.host.log)
             and any(ln.startswith("ENDED") for ln in b.host.log))
        assert b.text == "HELLO SHIP\n+?"
        assert a.text == "32610 SHIP X+?GOOD EVENING\n"
        if id_s < 60:
            wait(lambda: all("ident" in s.arbiter.last_sent for s in (a, b)))
        assert not a.rig.keyed and not b.rig.keyed
        if id_s < 60:
            for s in (a, b):
                *blocks, (up, down) = s.radio.keyed
                # A block and its PTT lead and tail fit in one SITOR cycle.
                assert all(stop - start <= arq.CYCLE_S for start, stop in blocks)
                assert up >= ended[s.host] and down - up > 2
                assert not s.arbiter.identity.owed
            return
        for s in (a, b):
            leads = s.leads()
            assert min(leads[:, 0]) > radio[0] / 1000 and min(leads[:, 1]) >= 0
            assert len(leads) < 45
