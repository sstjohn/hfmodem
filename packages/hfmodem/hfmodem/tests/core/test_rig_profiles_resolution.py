# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline selection and chain isolation for the station profiles."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

from hfmodem.core import config, rigs


def station():
    return {"schema": 1,
            "station": {"control": "local", "regulatory": "unregulated",
                        "because": "offline fixture"},
            "rig": {"model": "ft891", "ptt": {"port": "mobile-line"}},
            "audio": {"input": "mobile ADC", "output": "mobile DAC",
                      "input_gain": .04, "tx_drive": .6}}


def test_name_precedence_and_unknown_names():
    assert rigs.resolve_rig(environ={}) == "ft891"
    assert rigs.resolve_rig(environ={"HFMODEM_RIG": ""}, legacy_model="g90") == "g90"
    assert rigs.resolve_rig(environ={"HFMODEM_RIG": "ftdx10"}, legacy_model="ft891") == "ftdx10"
    assert rigs.resolve_rig("x6100", environ={"HFMODEM_RIG": "ftdx10"}) == "x6100"
    with pytest.raises(ValueError, match="unknown rig"):
        rigs.resolve_rig(environ={"HFMODEM_RIG": "wrong"})


def test_ftdx10_ignores_losing_mobile_chain_and_ptt(capsys):
    raw = station()
    cfg = config.parse(raw, environ={"HFMODEM_RIG": "ftdx10"})
    assert cfg.selected_rig == "ftdx10" and cfg.rig_source == "HFMODEM_RIG"
    assert cfg.audio_chain == "ftdx10_usb"
    assert cfg.audio.input == cfg.audio.output == "USB AUDIO  CODEC"
    assert cfg.audio.input_gain is cfg.audio.tx_drive is cfg.audio.rx_floor_dbfs is None
    assert cfg.audio.tx_latency_ms is None
    assert cfg.rig.ptt.port == "" and cfg.rig.model == "ftdx10"
    assert "cat_port" not in cfg.resolved_profile and "ptt_port" not in cfg.resolved_profile
    assert cfg.resolved_profile["tx_latency_ms"] == 7
    assert cfg.resolved_profile["tx_latency_status"] == "MEASURED"
    cfg.require_audio("transmit", input=True, output=True, drive=True)
    cfg.require_audio("preflight", floor=True)
    assert cfg.audio.drive_for() == .6
    assert "incomplete FTDX10 audio configuration" in capsys.readouterr().err


def test_selected_chain_and_endpoint_sources():
    raw = station()
    raw["rig"]["profiles"] = {"ftdx10": {"cat_port": "configured-cat",
                                         "ptt_port": "verified-line",
                                         "settle": .06, "tr_switch_s": .08,
                                         "tr_recovery_slack_s": .02,
                                         "tx_latency_ms": 4}}
    raw["audio"]["rate"] = 44100
    raw["audio"]["chains"] = {"ftdx10_usb": {
        "input": "station ADC", "output": "station DAC", "input_gain": .4,
        "gain_range": [.2, .8], "tx_drive": 0, "p1_drive": .2,
        "rx_floor_dbfs": -43, "tx_latency_ms": 0,
        "calibration_status": "PROVISIONAL", "calibration_evidence": "bench note"}}
    cfg = config.parse(raw, environ={"HFMODEM_RIG": "ftdx10", "CAT_PORT": "exported-cat"})
    assert cfg.resolved_profile["cat_port"] == "exported-cat"
    assert cfg.resolution_sources["cat_port"] == "CAT_PORT"
    assert cfg.resolution_sources["ptt_port"] == "station-toml"
    assert cfg.rig.ptt.port == "verified-line" and cfg.rig.ptt.settle_s == .06
    assert cfg.audio.rate == 44100 and cfg.audio.gain_range == (.2, .8)
    assert cfg.audio.drive_for() == 0 and cfg.audio.drive_for("p1") == .2
    assert cfg.audio.drive_for("p1", 0) == 0
    cfg.require_audio("transmit", input=True, output=True, drive=True, floor=True)
    name, values, sources = rigs.resolve_profile("ftdx10", environ={"PTT_PORT": "exported-line"},
        profiles=raw["rig"]["profiles"], cat_port="flag-cat")
    assert (name, values["cat_port"], values["ptt_port"]) == ("ftdx10", "flag-cat", "exported-line")
    assert sources["cat_port"] == "operator-flag" and sources["ptt_port"] == "PTT_PORT"


@pytest.mark.parametrize("field,value", [
    ("input_gain", -.1), ("input_gain", 1.1), ("tx_drive", -1),
    ("tx_drive", 1.01), ("rx_floor_dbfs", 0), ("rx_floor_dbfs", "quiet"),
    ("tx_latency_ms", 61), ("gain_range", [0.5, .2]),
    ("p1_drive", float("nan")), ("p3_drive", True), ("p4_drive", 2),
    ("input_gain", float("inf")),
])
def test_invalid_chain_values_warn_without_mobile_fallback(field, value, capsys):
    raw = station()
    raw["audio"]["chains"] = {"ftdx10_usb": {field: value}}
    cfg = config.parse(raw, environ={"HFMODEM_RIG": "ftdx10"})
    assert getattr(cfg.audio, field) is None
    cfg.require_audio("transmit", input=True, output=True, drive=True, floor=True)
    assert field in capsys.readouterr().err


def test_unknown_keys_and_bad_overlay_warn(capsys):
    raw = station()
    raw["audio"]["chains"] = {"ftdx10_usb": {"input_gian": .4}}
    config.parse(raw, environ={"HFMODEM_RIG": "ftdx10"})
    assert "input_gian" in capsys.readouterr().err
    raw = station()
    raw["rig"]["profiles"] = {"ftdx10": {"settle": float("nan")}}
    cfg = config.parse(raw, environ={"HFMODEM_RIG": "ftdx10"})
    assert cfg.rig.ptt.settle_s == .04
    assert "settle" in capsys.readouterr().err
    raw = station()
    raw["audio"]["chains"] = {"ftdx10_usb": {"calibration_status": "MEASURED"}}
    cfg = config.parse(raw, environ={"HFMODEM_RIG": "ftdx10"})
    assert cfg.audio.calibration_status == "PROVISIONAL"
    assert "calibration_evidence" in capsys.readouterr().err


def test_xiegu_rows_use_same_unconfigured_chain_resolution():
    for name in ("x6100", "g90"):
        cfg = config.parse(station(), environ={"HFMODEM_RIG": name})
        assert cfg.audio_chain == rigs.RIGS[name]["audio_chain"]
        assert cfg.audio.input == cfg.audio.output == ""
        assert cfg.rig.ptt.port == ""
        assert cfg.resolved_profile["tx_latency_status"] == "UNMEASURED"


def test_resolution_does_not_mutate_profiles():
    original = copy.deepcopy(rigs.RIGS)
    rigs.resolve_profile("ftdx10", profiles={"ftdx10": {"settle": .09}})
    assert rigs.RIGS == original


def test_no_station_file_warns_and_supplies_provisional_drive(monkeypatch, capsys):
    monkeypatch.setenv("HFMODEM_RIG", "ftdx10")
    monkeypatch.delenv(config.STATION_ENV, raising=False)
    assert config.tx_drive() == .6
    assert "provisional" in capsys.readouterr().err
    assert config.tx_drive(0) == 0


def test_optional_mobile_calibration_keeps_audio_defaults_shape():
    raw = station()
    raw["audio"].update(gain_range=[.02, .08], rx_floor_dbfs=-34.9,
                        p1_drive=.75, calibration_status="MEASURED",
                        calibration_evidence="mobile bench log")
    cfg = config.parse(raw, environ={})
    assert cfg.audio.input_gain == .04 and cfg.audio.tx_drive == .6
    assert cfg.audio_calibration["gain_range"] == (.02, .08)
    assert cfg.audio_calibration["p1_drive"] == .75
    raw["audio"]["input_gain"] = .01
    cfg = config.parse(raw, environ={})
    assert cfg.audio.input_gain == .01


def test_mobile_endpoint_overlay_is_optional_and_environment_wins():
    raw = station()
    raw["rig"]["profiles"] = {"ft891": {"ptt_port": "profile-line", "settle": .05}}
    cfg = config.parse(raw, environ={})
    assert cfg.rig.ptt.port == "profile-line" and cfg.rig.ptt.settle_s == .05
    cfg = config.parse(raw, environ={"PTT_PORT": "exported-line"})
    assert cfg.rig.ptt.port == "exported-line"
    assert cfg.resolution_sources["ptt_port"] == "PTT_PORT"


def test_device_name_is_required_only_when_no_default_exists(capsys):
    cfg = config.parse(station(), environ={"HFMODEM_RIG": "x6100"})
    cfg.require_audio("inspect", drive=True, floor=True)
    with pytest.raises(config.ConfigError, match="device cannot be named: input"):
        cfg.require_audio("capture", input=True)
    assert "warning:" in capsys.readouterr().err


REPORTED_STATION = """schema = 1
[station]
control = "local"
regulatory = "unregulated"
because = "offline fixture"
[rig]
model = "ft891"
cat = "yaesu"
[rig.ptt]
backend = "rts"
port = "COM9"
settle_s = 0.04
[rig.profiles.ft891]
cat_port = "COM8"
cat_rts = true
"""


def flight_ports(monkeypatch, path, *, serial=None, ptt_port=None, **environ):
    from argparse import Namespace
    monkeypatch.setenv("HFMODEM_STATION", str(path))
    for key in ("HFMODEM_RIG", "CAT_PORT", "PTT_PORT"):
        monkeypatch.delenv(key, raising=False)
    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    args = rigs.flight_defaults(Namespace(rig=None, serial=serial, ptt_port=ptt_port,
                                          audio_in=None, audio_out=None))
    return args.serial, args.ptt_port


def test_windows_ft891_station_ports_resolve(tmp_path, monkeypatch):
    path = tmp_path / "station.toml"
    path.write_text(REPORTED_STATION)
    cfg = config.load(str(path), environ={})
    assert cfg.rig.ptt.port == cfg.resolved_profile["ptt_port"] == "COM9"
    assert cfg.resolved_profile["cat_port"] == "COM8" and cfg.resolved_profile["cat_rts"] is True
    assert flight_ports(monkeypatch, path) == ("COM8", "COM9")


@pytest.mark.parametrize("name", rigs.RIGS)
def test_no_builtin_profile_names_a_device(name):
    import re
    profile = rigs.RIGS[name]
    assert not {"cat_port", "ptt_port"} & profile.keys()
    assert not [value for value in profile.values() if isinstance(value, str)
                and re.match(r"/dev/(cu|tty)|COM\d", value, re.IGNORECASE)]


@pytest.mark.parametrize("layers,expected", [
    (("flag", "env", "profile", "station"), ("flag-cat", "flag-line")),
    (("env", "profile", "station"), ("env-cat", "env-line")),
    (("profile", "station"), ("profile-cat", "profile-line")),
    (("station",), (None, "station-line")),
    ((), (None, None)),
])
def test_endpoint_precedence(tmp_path, monkeypatch, layers, expected):
    path = tmp_path / "station.toml"
    path.write_text(REPORTED_STATION.replace('port = "COM9"\n', 'port = "station-line"\n'
                                             if "station" in layers else "")
                    .replace('cat_port = "COM8"\n', 'cat_port = "profile-cat"\n'
                             'ptt_port = "profile-line"\n' if "profile" in layers else ""))
    flags = dict(serial="flag-cat", ptt_port="flag-line") if "flag" in layers else {}
    environ = dict(CAT_PORT="env-cat", PTT_PORT="env-line") if "env" in layers else {}
    assert flight_ports(monkeypatch, path, **flags, **environ) == expected


def test_station_ptt_port_keys_the_rig_its_file_names():
    raw = station()
    raw["rig"]["model"] = "ftdx10"
    cfg = config.parse(raw, environ={})
    assert cfg.rig.ptt.port == "mobile-line"
    assert cfg.resolution_sources["ptt_port"] == "station-toml"
    raw["rig"]["model"] = "ft891"
    assert config.parse(raw, environ={"HFMODEM_RIG": "ftdx10"}).rig.ptt.port == ""
    assert config.parse(raw, environ={}).rig.ptt.port == "mobile-line"


@pytest.mark.parametrize("field,value", [
    ("input", 42), ("rate", 0), ("blocksize", True), ("latency", "invalid"),
    ("calibration_status", "invalid"), ("calibration_evidence", 1),
    ("rx_hot_rms", float("nan")), ("rx_silent_rms", .9),
    ("peak_limit_dbfs", -7), ("peak_target_dbfs", 0),
    ("input_gain", .9),
])
def test_other_chain_checks_warn_and_preflight_continues(field, value, monkeypatch, capsys):
    from hfmodem.station import preflight
    raw = station()
    raw["audio"]["chains"] = {"ftdx10_usb": {"gain_range": [.1, .2], field: value}}
    cfg = config.parse(raw, environ={"HFMODEM_RIG": "ftdx10"})
    monkeypatch.setattr(preflight.Preflight, "run", lambda self: 0)
    assert preflight.run(cfg) == 0
    assert cfg.audio.input == cfg.audio.output == "USB AUDIO  CODEC"
    assert field in capsys.readouterr().err


@pytest.mark.parametrize("field,value", [
    ("settle", 0), ("tr_switch_s", float("nan")), ("tr_recovery_slack_s", -1),
    ("tx_latency_ms", 61), ("cat_port", 42), ("ptt_port", True),
    ("calibration_status", "invalid"), ("calibration_evidence", 42),
    ("unknown", 1),
])
def test_other_profile_checks_warn(field, value, capsys):
    name, profile, sources = rigs.resolve_profile("ftdx10", environ={},
        profiles={"ftdx10": {field: value}})
    assert name == "ftdx10"
    assert field in capsys.readouterr().err
    if field in rigs.RIGS[name]:
        assert profile[field] == rigs.RIGS[name][field]
        assert sources[field] == "rig-profile"


def test_protocol_tables_do_not_replace_selected_rig_name():
    raw = station()
    raw["protocols"] = {"pactor": {"enabled": False}}
    cfg = config.parse(raw, environ={"HFMODEM_RIG": "ftdx10"})
    assert cfg.selected_rig == "ftdx10"


def test_receive_only_x6100_station_loads_without_keying_port(tmp_path):
    path = tmp_path / "station.toml"
    path.write_text('''schema=1
[station]
control="local"
regulatory="unregulated"
because="offline fixture"
transmit=false
[rig]
model="x6100"
[rig.profiles.x6100]
cat_port="fixture-cat"
[audio.chains.x6100_usb]
input="X6100 capture codec"
output="X6100 playback codec"
''', encoding="utf-8")
    cfg = config.load(path, environ={})
    assert cfg.selected_rig == "x6100" and cfg.station.transmit is False
    assert cfg.rig.cat == "x6100_pc" and cfg.rig.ptt.backend == "cat" and cfg.full_scale_w == 10
    assert cfg.audio_chain == "x6100_usb"
    assert cfg.audio.input == "X6100 capture codec"
    assert cfg.audio.output == "X6100 playback codec"
    assert cfg.resolved_profile["cat_port"] == "fixture-cat"
    assert cfg.rig.ptt.port == "" and "ptt_port" not in cfg.resolved_profile


def test_receive_only_g90_station_loads_without_keying_port(tmp_path):
    path = tmp_path / "station.toml"
    path.write_text('''schema=1
[station]
control="local"
regulatory="unregulated"
because="offline fixture"
transmit=false
[rig]
model="g90"
[rig.profiles.g90]
cat_port="fixture-cat"
[audio.chains.g90_external]
input="G90 capture codec"
output="G90 playback codec"
''', encoding="utf-8")
    cfg = config.load(path, environ={})
    assert cfg.selected_rig == "g90" and cfg.station.transmit is False
    assert cfg.rig.cat == "civ" and cfg.full_scale_w == 20
    assert cfg.audio_chain == "g90_external"
    assert cfg.audio.input == "G90 capture codec"
    assert cfg.audio.output == "G90 playback codec"
    assert cfg.resolved_profile["cat_port"] == "fixture-cat"
    assert cfg.rig.ptt.port == "" and "ptt_port" not in cfg.resolved_profile


@pytest.mark.parametrize("name", ["x6100", "x6100_stock", "x6100_relay"])
def test_cat_ptt_timing_overrides_warn_and_leave_rigs_authoritative(name, capsys):
    overrides = dict(settle=.4, tr_switch_s=.5, tr_recovery_slack_s=.6, tx_latency_ms=20,
                     calibration_status="MEASURED", calibration_evidence="local bench",
                     cat_port="local-cat", ptt_port="local-ptt")
    _, profile, sources = rigs.resolve_profile(name, environ={}, profiles={name: overrides})
    warnings = capsys.readouterr().err
    for key in set(overrides) - {"cat_port", "ptt_port"}:
        assert profile.get(key) == rigs.RIGS[name].get(key)
        assert f"{name}] {key}" in warnings and "override ignored" in warnings
        assert sources.get(key, "rig-profile") == "rig-profile"
    assert profile["cat_port"] == "local-cat" and profile["ptt_port"] == "local-ptt"
    assert sources["cat_port"] == sources["ptt_port"] == "station-toml"


def test_ft891_still_accepts_all_physical_timing_overrides(capsys):
    overrides = dict(settle=.4, tr_switch_s=.5, tr_recovery_slack_s=.6, tx_latency_ms=20,
                     calibration_status="MEASURED", calibration_evidence="local bench")
    _, profile, sources = rigs.resolve_profile("ft891", environ={}, profiles={"ft891": overrides})
    assert all(profile[key] == value for key, value in overrides.items())
    assert all(sources[key] == "station-toml" for key in overrides)
    assert profile["tx_latency_status"] == "MEASURED"
    assert not capsys.readouterr().err


def test_generic_imports_station_and_onair():
    result = subprocess.run(
        [sys.executable, "-c",
         "import hfmodem.station.preflight; import hfmodem.shrike.onair"],
        env={**os.environ, "HFMODEM_RIG": "generic"},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", rigs.RIGS)
def test_profile_completeness(name):
    profile = rigs.RIGS[name]
    assert {"tr_switch_s", "tr_recovery_slack_s", "settle", "tx_latency_ms"} <= profile.keys()
    if profile.get("cat") != "x6100_base":
        assert profile["baud"] > 0


def test_existing_profiles_equal_base_snapshot():
    snapshot = runpy.run_path(str(Path(__file__).with_name("fixtures") / "rig_profiles_base.py"))["PROFILES"]
    for name, prefix in (('ft891', ''), ('ftdx10', '0')):
        profile = snapshot[name]
        profile['shift_prefix'] = prefix
        profile['rx_filters'] = tuple(
            (w, 1550 - w // 2, 1450 + w // 2, None if name == 'ft891' else 3000 if w <= 3000 else 12000)
            for w in profile['data_widths'] if w > 100)
    def freeze(value):
        if callable(value):
            return {sample: value(sample) for sample in
                         ("", "bad", "0+0000", "0-9999", "0+9999", "0+10000",
                          "00", "000", "030", "255", "256", "-1")}
        if isinstance(value, dict):
            return {key: freeze(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(freeze(item) for item in value)
        return value
    assert freeze({name: rigs.resolve_profile(name, environ={})[1] for name in snapshot}) == freeze(snapshot)


@pytest.mark.parametrize("line", [None, "rts", "dtr"])
def test_generic_station_overrides(line):
    raw = station()
    raw["rig"]["model"] = "generic"
    raw["rig"]["profiles"] = {"generic": {"model": 3073, "baud": 19200}}
    if line is not None:
        raw["rig"]["ptt"]["line"] = line
    cfg = config.parse(raw, environ={})
    assert cfg.resolved_profile["model"] == 3073
    assert cfg.resolved_profile["baud"] == 19200
    assert cfg.rig.ptt.line == (line or "rts")
    assert cfg.rig.mode == "PKTUSB"
    assert cfg.rig.ptt.settle_s == .035


@pytest.mark.parametrize("model", [None, 0, -1, True, "3073"])
def test_generic_local_cat_requires_hamlib_model(model):
    raw = station()
    raw["rig"]["model"] = "generic"
    raw["rig"]["profiles"] = {"generic": {} if model is None else {"model": model}}
    raw["rig"].update(cat="yaesu", ptt={"backend": "rts"})
    with pytest.raises(config.ConfigError, match="positive Hamlib model"):
        config.parse(raw, environ={})


def test_invalid_ptt_line_is_refused():
    raw = station()
    raw["rig"]["ptt"]["line"] = "cts"
    with pytest.raises(config.ConfigError, match="line"):
        config.parse(raw, environ={})


@pytest.mark.parametrize("line", [None, "rts", "dtr"])
def test_station_constructs_configured_ptt_line(monkeypatch, line):
    from hfmodem.station import process
    raw = station()
    raw["station"].update(transmit=True, mycall="W1TEST")
    if line is not None:
        raw["rig"]["ptt"]["line"] = line
    cfg = config.parse(raw, environ={})
    seen = []
    class Constructed(Exception):
        pass
    def construct(port, line):
        seen.append((port, line))
        raise Constructed
    monkeypatch.setattr(process, "cat_driver", lambda cfg: type("Driver", (), {"close": lambda self: None})())
    monkeypatch.setattr("hfmodem.core.ptt.RtsPtt", construct)
    runtime = process.Station(cfg)
    with pytest.raises(Constructed):
        runtime.open_rig()
    assert seen == [("mobile-line", line or "rts")]


def test_generic_profile_values():
    profile = rigs.RIGS["generic"]
    assert (profile["settle"], profile["tr_switch_s"], profile["tr_recovery_slack_s"]) == (.035, .065, .015)
    assert (profile["tx_latency_ms"], profile["tx_latency_status"]) == (0, "UNMEASURED")
    assert (profile["mode"], profile["ptt_type"], profile["ptt_iface"]) == ("PKTUSB", "RIG", 1)
    assert profile["tune_carrier"] is True
    assert "unverified" in profile["note"].lower() and "untested Hamlib rigs" in profile["note"]


@pytest.mark.parametrize("name,mode", [("ft891", "PKTUSB"), ("ftdx10", "PKTUSB")])
def test_measured_station_without_mode_keeps_base_mode(name, mode):
    raw = station()
    raw["rig"]["model"] = name
    assert "mode" not in raw["rig"]
    assert config.parse(raw, environ={}).rig.mode == mode


@pytest.mark.parametrize("line", [None, "dtr"])
def test_station_ptt_line_helper(tmp_path, monkeypatch, line):
    path = tmp_path / "station.toml"
    path.write_text('schema=1\n[station]\ncontrol="local"\nregulatory="unregulated"\nbecause="offline fixture"\n[rig]\nmodel="ft891"\n[rig.ptt]\n' +
                    (f'line="{line}"\n' if line else ''))
    monkeypatch.setenv("HFMODEM_STATION", str(path))
    monkeypatch.delenv("HFMODEM_RIG", raising=False)
    assert config.ptt_line() == (line or "rts")
    assert config.ptt_line({"HFMODEM_STATION": str(path)}) == (line or "rts")
    assert config.ptt_line({}) == "rts"
    monkeypatch.delenv("HFMODEM_STATION")
    assert config.ptt_line() == "rts"


@pytest.mark.parametrize("name", ["generic", "ft891", "ftdx10"])
def test_flight_profile_is_generic_only_and_copies_station_audio(tmp_path, monkeypatch, name):
    from argparse import Namespace
    path = tmp_path / "station.toml"
    path.write_text(f'''schema=1
[station]
control="local"
regulatory="unregulated"
because="offline fixture"
[rig]
model="{name}"
[rig.profiles.{name}]
model=3073
baud=19200
settle=0.037
[audio]
input="fixture ADC"
output="fixture DAC"
[audio.chains.generic]
input="fixture ADC"
output="fixture DAC"
''')
    monkeypatch.setenv("HFMODEM_STATION", str(path))
    monkeypatch.delenv("HFMODEM_RIG", raising=False)
    args = rigs.flight_defaults(Namespace(rig=name, serial="fixture-cat",
                                         audio_in=None, audio_out=None))
    assert hasattr(args, "_rig_profile") == (name == "generic")
    if name == "generic":
        assert args._rig_profile["model"] == 3073
        assert (args.audio_in, args.audio_out) == ("fixture ADC", "fixture DAC")
    explicit = rigs.flight_defaults(Namespace(rig=name, serial="fixture-cat",
                                             audio_in="explicit in", audio_out="explicit out"))
    assert (explicit.audio_in, explicit.audio_out) == ("explicit in", "explicit out")


@pytest.mark.parametrize('model', [None, 0, 3073])
def test_generic_defaults_to_cat_ptt_without_local_model(model):
    raw = station()
    raw["rig"] = {"model": "generic"}
    if model is not None:
        raw["rig"]["profiles"] = {"generic": {"model": model}}
    cfg = config.parse(raw, environ={})
    assert cfg.rig.cat == "rigctld"
    assert cfg.resolved_profile["model"] == (model or 0)
    assert cfg.rig.ptt.backend == "cat"
    assert cfg.resolved_profile["ptt_backend"] == "cat"


def test_generic_explicit_line_selects_line_backend():
    raw = station()
    raw["rig"] = {"model": "generic", "ptt": {"line": "dtr", "port": "fixture-line"}}
    cfg = config.parse(raw, environ={})
    assert cfg.rig.ptt.backend == "rts"
    assert cfg.resolved_profile["ptt_backend"] == "rts"


@pytest.mark.parametrize("backend", ["cat", "rts", "vox"])
def test_generic_station_opens_with_every_keying_way(monkeypatch, backend):
    from hfmodem.station import process
    raw = station()
    raw["station"].update(transmit=True, mycall="W1TEST")
    raw["rig"] = {"model": "generic", "ptt": {"backend": backend},
                  "profiles": {"generic": {"model": 3073}}}
    cfg = config.parse(raw, environ={})
    class Boundary(BaseException):
        pass
    def driver(cfg):
        raise Boundary
    monkeypatch.setattr(process, "cat_driver", driver)
    with pytest.raises(Boundary):
        process.Station(cfg).open_rig()


def test_generic_line_port_reaches_launcher_profile():
    raw = station()
    raw['rig'] = {'model': 'generic', 'ptt': {'line': 'dtr', 'port': 'fixture-line'}}
    cfg = config.parse(raw, environ={})
    assert cfg.resolved_profile['ptt_port'] == 'fixture-line'
    assert cfg.resolved_profile['ptt_type'] == 'DTR'


def generic(ptt, **profile):
    raw = station()
    raw['rig'] = {'model': 'generic', 'ptt': ptt, 'profiles': {'generic': {'model': 3073, **profile}}}
    return raw


@pytest.mark.parametrize('line', ['rts', 'dtr'])
def test_a_line_on_the_cat_port_is_keyed_by_hamlib(line):
    cfg = config.parse(generic({'line': line, 'port': '/fixture/cat'}, cat_port='/fixture/cat'), environ={})
    assert (cfg.rig.ptt.backend, cfg.rig.ptt.port) == ('cat', '')
    assert (cfg.resolved_profile['ptt_backend'], cfg.resolved_profile['ptt_type']) == ('cat', line.upper())
    assert not cfg.resolved_profile.get('ptt_port')


def test_vox_keys_without_a_port():
    cfg = config.parse(generic({'backend': 'vox', 'port': '/fixture/line', 'settle_s': .15}), environ={})
    assert (cfg.rig.ptt.backend, cfg.rig.ptt.port, cfg.rig.ptt.settle_s) == ('vox', '', .15)
    assert cfg.resolved_profile['settle'] == .15


def test_vox_is_for_a_generic_rig():
    raw = station()
    raw['rig'] = {'model': 'ft891', 'ptt': {'backend': 'vox'}}
    with pytest.raises(config.ConfigError, match='generic'):
        config.parse(raw, environ={})
