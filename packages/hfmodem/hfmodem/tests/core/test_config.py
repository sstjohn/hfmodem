# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Station configuration — mostly the refusals, since that is the point.

Every one of these corresponds to a way this station has actually been got
wrong, or to a way the merge makes it newly possible to get wrong.
"""
from __future__ import annotations

import dataclasses
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from hfhost.config import ConfigError

from hfmodem.core import config, hamlib

REPO = Path(__file__).resolve().parents[5]
EXAMPLE = REPO / "examples" / "station.toml"


def base() -> dict:
    return tomllib.loads(EXAMPLE.read_text(encoding="utf-8"))


@pytest.mark.parametrize('width', [True, '500', 500., 0, 1000, 3000])
def test_the_listener_needs_a_supported_answer_width(width):
    with pytest.raises(ConfigError, match='answer_bw'):
        config.parse({**base(), 'listener': {'answer_bw': width}})


@pytest.mark.parametrize('enabled', [True, False])
def test_a_call_vara_cannot_carry_warns_where_vara_is_enabled(enabled, capsys):
    raw = base()
    raw['station'] |= {'mycall': 'X-W1AW', 'idcall': 'W1AW'}
    raw['protocols']['vara'] = {**raw['protocols'].get('vara', {}), 'enabled': enabled}
    assert config.parse(raw).station.mycall == 'X-W1AW'
    assert ("not 'X-W1AW'; VARA will not start" in capsys.readouterr().err) == enabled


def test_only_the_vara_host_refuses_a_call_vara_cannot_carry():
    from hfmodem.station import hosts
    raw = base()
    raw['station'] |= {'mycall': 'X-W1AW', 'idcall': 'W1AW'}
    raw['protocols']['vara'] = {**raw['protocols'].get('vara', {}), 'enabled': True}
    cfg = config.parse(raw)
    cfg = dataclasses.replace(cfg, protocols={'vara': cfg.protocols['vara']})
    failed = []
    assert not hosts.build(cfg, station=SimpleNamespace(cfg=cfg, enabled=['vara'], lanes={}),
                           log=lambda _: None, failed=failed)
    assert [f['name'] for f in failed] == ['vara'] and "not 'X-W1AW'" in failed[0]['why']


@pytest.mark.parametrize('station_port,override,expected', [
    (14533, None, 14533), (14533, '14599', 14599), (None, None, 4532),
    (None, '14599', 14599),
])
def test_rigctld_port_precedence(tmp_path, monkeypatch, station_port, override, expected):
    path = tmp_path / 'station.toml'
    path.write_text('[rig]\n' + (f'port = {station_port}\n' if station_port else ''))
    monkeypatch.setenv(config.STATION_ENV, str(path))
    monkeypatch.delenv('RIGCTLD_PORT', raising=False)
    if override is not None:
        monkeypatch.setenv('RIGCTLD_PORT', override)
    assert hamlib.rigctld_port() == expected
    assert hamlib.rigctld_port(path, environ={} if override is None else
                               {'RIGCTLD_PORT': override}) == expected
    raw = base()
    raw['rig'].pop('port', None)
    if station_port is not None:
        raw['rig']['port'] = station_port
    cfg = config.parse(raw)
    assert cfg.rig.port == expected
    path.unlink()
    assert hamlib.rigctld_port(rig=cfg.rig) == expected


def test_rigctld_port_without_station_and_with_explicit_inputs(tmp_path):
    assert hamlib.rigctld_port(environ={}) == 4532
    path = tmp_path / 'selected.toml'
    path.write_text('[rig]\nport = 14533\n')
    env = {config.STATION_ENV: str(tmp_path / 'wrong.toml')}
    assert hamlib.rigctld_port(path, environ=env) == 14533
    assert hamlib.rigctld_port(rig=SimpleNamespace(port=14599), environ=env) == 14599


def test_rigctld_port_import_is_lightweight():
    result = subprocess.run([sys.executable, '-c', """
import sys
sys.platform = 'linux'
from hfmodem.core.hamlib import rigctld_port
assert rigctld_port(environ={}) == 4532
assert 'hfmodem.core.config' not in sys.modules
assert 'scipy' not in sys.modules
"""], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def _onair_recording_helper() -> str:
    script = (REPO / 'tools/onair.sh').read_text()
    return re.search(r"recording_selection=\$\(\"\$\{HFMODEM_PYTHON:-\$VENV/python\}\" -c '\n(.*?\n)'", script, re.S)[1]


def _ports_station_field() -> str:
    script = (REPO / 'tools/lib/ports.sh').read_text()
    return re.search(r"_station_field\(\) \{.*?-c \\\n\s*'([^']*)' \"\$1\"", script, re.S)[1]


# The helpers onair.sh runs before every arm, as it runs them: a modem's numpy
# and scipy cost a quarter second here, paid six times over a PACTOR arm.
@pytest.mark.parametrize('argv', [
    pytest.param(['-c', _onair_recording_helper()], id='recording'),
    pytest.param(['-c', _ports_station_field(), 'mycall'], id='station_mycall'),
    pytest.param(['-m', 'hfmodem.core.identification', '--mycall', 'W9SSJ'], id='identification'),
])
def test_launcher_helpers_leave_numpy_and_scipy_unloaded(argv):
    runner = """
import runpy, sys
flag, target, *sys.argv[1:] = sys.argv[1:]
try:
    if flag == '-c':
        sys.argv[0] = '-c'
        exec(compile(target, '<string>', 'exec'), {'__name__': '__main__'})
    else:
        runpy.run_module(target, run_name='__main__', alter_sys=True)
except SystemExit as exc:
    assert not exc.code, exc.code
heavy = sorted(m for m in sys.modules if m.partition('.')[0] in ('numpy', 'scipy'))
assert not heavy, heavy
"""
    env = {k: v for k, v in os.environ.items() if k not in ('MYCALL', 'IDCALL', 'HFMODEM_RECORDING')}
    env[config.STATION_ENV] = str(EXAMPLE)
    result = subprocess.run([sys.executable, '-c', runner, *argv], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


_STARTUP = ('numpy', 'scipy.ndimage', 'hfmodem.core.busy')


# Whatever a modem's receive path uses is imported before its first audio
# callback, never by one. Owners that never sense the channel need only numpy.
@pytest.mark.parametrize('module,loaded', [
    *((m, _STARTUP) for m in ('hfmodem.shrike.onair', 'hfmodem.station.link', 'hfmodem.sabir.onair',
                              'hfmodem.besra.radio', 'hfmodem.station.preflight', 'kestrel_connect')),
    *((m, ('numpy',)) for m in ('hfmodem.shrike.live', 'hfmodem.contact.runtime', 'hfmodem.lanner.qso',
                                'hfmodem.besra.host.run_server', 'hfmodem.kestrel.monitor',
                                'hfmodem.core.audio')),
])
def test_audio_owners_import_their_receive_path_at_startup(module, loaded):
    result = subprocess.run([sys.executable, '-c', """
import importlib, sys, types
sys.modules['sounddevice'] = types.SimpleNamespace()
sys.path.append(sys.argv[1])
importlib.import_module(sys.argv[2])
missing = [m for m in sys.argv[3:] if m not in sys.modules]
assert not missing, missing
""", str(REPO / 'tools'), module, *loaded], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_the_shipped_example_loads():
    cfg = config.load(EXAMPLE)
    assert cfg.station.mycall == "N0CALL"   # a template, not a station
    assert cfg.rig.dial_hz == cfg.rig.centre_hz - 1500
    assert cfg.profile.name == "part97"
    assert cfg.rig.cat == "yaesu"
    assert cfg.resolved_profile["cat_rts"] is True
    assert "cat_port" not in base()["rig"]["profiles"]["ft891"]


def test_transmit_defaults_off_in_the_example():
    """The shipped example must not be a config that keys a radio if run."""
    assert config.load(EXAMPLE).station.transmit is False


def test_the_example_names_no_real_station():
    """It ships in the distribution. A callsign, grid or licence class in it is
    a claim about a person, and the least permissive class is the safe default
    for a file someone will edit rather than read."""
    cfg = config.load(EXAMPLE)
    assert cfg.station.mycall in ("N0CALL", "")
    assert cfg.station.grid in ("AA00", "")
    assert cfg.profile.licence.value == "technician"


def test_the_receive_filter_defaults_to_an_ssb_passband_and_can_be_named():
    assert config.load(EXAMPLE).rig.filter_hz == (300, 2900)
    raw = base(); raw["rig"]["filter_hz"] = [200, 3100]
    assert config.parse(raw).rig.filter_hz == (200, 3100)
    raw["rig"]["filter_hz"] = [3100, 200]
    with pytest.raises(ConfigError, match="filter_hz"):
        config.parse(raw)


# --- typos are errors ---------------------------------------------------------

def test_an_unknown_key_is_an_error_not_a_shrug():
    raw = base(); raw["audio"]["input_gian"] = 0.04
    with pytest.raises(ConfigError, match="input_gian"):
        config.parse(raw)


def test_an_unknown_table_is_an_error():
    raw = base(); raw["raido"] = {}
    with pytest.raises(ConfigError, match="raido"):
        config.parse(raw)


def test_an_unknown_protocol_is_an_error():
    raw = base(); raw["protocols"]["winmor"] = {"enabled": True}
    with pytest.raises(ConfigError, match="winmor"):
        config.parse(raw)


def test_the_schema_version_is_checked():
    raw = base(); raw["schema"] = 2
    with pytest.raises(ConfigError, match="schema"):
        config.parse(raw)


# --- the facts that have gone wrong before ------------------------------------

def test_dial_hz_is_a_named_rejected_key():
    """Winlink publishes the centre. Every modem here has had this backwards,
    and the failure is silent in both directions."""
    raw = base(); raw["rig"]["dial_hz"] = 7_100_000
    with pytest.raises(ConfigError, match="centre_hz"):
        config.parse(raw)


@pytest.mark.parametrize("gain", [0.51, 0.50, 0.18, 0.118])
def test_the_four_gains_this_station_has_been_wrong_at_are_refused(gain):
    raw = base(); raw["audio"]["input_gain"] = gain
    with pytest.raises(ConfigError, match="0.040"):
        config.parse(raw)


def test_the_gain_bound_is_coarse_and_says_so():
    """It refuses the values this station has demonstrably decoded nothing at,
    and it cannot refuse a plausible wrong value for someone else's chain. That
    is what preflight measurement is for, not this."""
    raw = base(); raw["audio"]["input_gain"] = 0.06
    assert config.parse(raw).audio.input_gain == 0.06


def test_vara_high_speed_is_the_operators_setting_and_defaults_on():
    assert config.parse(base()).protocols["vara"].high_speed is True
    raw = base(); raw["protocols"]["vara"]["high_speed"] = False
    assert config.parse(raw).protocols["vara"].high_speed is False
    raw = base(); raw["protocols"]["vara"]["high_speed"] = "no"
    with pytest.raises(ConfigError, match="high_speed"):
        config.parse(raw)
    raw = base(); raw["protocols"]["ardop"]["high_speed"] = False
    with pytest.raises(ConfigError, match="vara only"):
        config.parse(raw)


def test_the_vara_host_keys_the_configured_link_setup():
    from dataclasses import replace
    from types import SimpleNamespace
    from hfmodem.kestrel.host.audio_runtime import AudioHostRuntime
    from hfmodem.station import hosts

    for high_speed in (True, False):
        raw = base(); raw["protocols"]["vara"]["high_speed"] = high_speed; cfg = config.parse(raw)
        p = replace(cfg.protocols["vara"], cmd_port=0, data_port=0)
        owner = AudioHostRuntime(SimpleNamespace())
        link = SimpleNamespace(runtime=SimpleNamespace(owner=owner,
                                                       modem_factory=owner.modem_factory))
        station = SimpleNamespace(cfg=cfg, lanes={"vara": link}, rig=None, arbiter=None)
        hosts.stop_all({"vara": hosts._build_one("vara", p, station)})
        assert owner.high_speed is high_speed


def test_ardop_station_bandwidth():
    from hfmodem.operator.pat import _bandwidth
    raw = base()
    for width in ('2400MAX', 2400):
        raw['protocols']['ardop'] = dict(bandwidth=width)
        cfg = config.parse(raw)
        assert cfg.protocols['ardop'].arqbw == '2400MAX'
        assert _bandwidth(cfg, 'ardop') == dict(Max=2400, Forced=False)
    for options in (dict(bandwidth='2400FORCED'), dict(bandwidth='2400', options=dict(burst=False))):
        raw['protocols']['ardop'] = options
        with pytest.raises(ConfigError, match='ardop'):
            config.parse(raw)


def test_answer_cipher_modes_are_the_ones_each_protocol_maps():
    from hfmodem.besra.burst import cipher as ardop
    from hfmodem.kestrel.vara import cipher as vara
    for name, module in (("vara", vara), ("ardop", ardop)):
        assert set(config.ANSWER_CIPHER_MODES[name]) == set(module.ANSWER_MODES)
    assert set(config.ANSWER_CIPHER_MODES) == {"vara", "pactor", "ardop"}


def test_pactor_answer_cipher_modes_is_none_or_all():
    assert config.parse(base()).protocols["pactor"].answer_cipher_modes == "none"
    raw = base(); raw["protocols"]["pactor"]["answer_cipher_modes"] = "all"
    assert config.parse(raw).protocols["pactor"].answer_cipher_modes == "all"
    raw["protocols"]["pactor"]["answer_cipher_modes"] = "obfuscated"
    with pytest.raises(ConfigError, match="answer_cipher_modes"):
        config.parse(raw)


@pytest.mark.parametrize("protocol,value", [
    ("vara", "yes"), ("vara", True), ("ardop", "obfuscated"), ("ardop", True), ("pactor", "obfuscated")])
def test_answer_cipher_modes_takes_only_its_protocols_values(protocol, value):
    raw = base(); raw["protocols"].setdefault(protocol, {})["answer_cipher_modes"] = value
    with pytest.raises(ConfigError, match="answer_cipher_modes"):
        config.parse(raw)


def test_a_port_collision_across_protocols_is_an_error():
    """Even different host dialects cannot share one TCP port."""
    raw = base()
    raw["protocols"]["sabir"] = {"enabled": True, "host": "hostapi",
                                 "port": 8300}
    with pytest.raises(ConfigError, match="8300"):
        config.parse(raw)


def test_an_unset_output_device_with_a_protocol_enabled_is_an_error():
    """An unset device is the system default, which is the built-in speakers,
    and every symptom of that looks like a radio fault."""
    raw = base(); raw["audio"]["output"] = ""
    with pytest.raises(ConfigError, match="output"):
        config.parse(raw)


# --- the emission profile must be declared ----------------------------------------------

def test_control_mode_is_required():
    raw = base(); del raw["station"]["control"]
    with pytest.raises(ConfigError, match="control is required.*Set control and regulatory"):
        config.parse(raw)


def test_the_regulatory_profile_is_required():
    raw = base(); del raw["station"]["regulatory"]
    with pytest.raises(ConfigError, match="regulatory is required"):
        config.parse(raw)


def test_an_unknown_regime_is_refused_rather_than_defaulted():
    raw = base(); raw["station"]["regulatory"] = "ofcom"
    with pytest.raises(ValueError, match="unknown regulatory profile"):
        config.parse(raw)


def test_the_unregulated_profile_is_selectable_and_costs_a_reason():
    """The choice for any limits hfmodem does not encode — and it is the
    override flag, so it is not free."""
    raw = base()
    raw["station"]["regulatory"] = "unregulated"
    del raw["station"]["licence"]
    with pytest.raises(ValueError, match="requires a stated reason"):
        config.parse(raw)
    raw["station"]["because"] = "dummy load, no antenna connected"
    p = config.parse(raw).profile
    assert p.name == "unregulated" and "dummy load" in p.because


@pytest.mark.parametrize("licence", (None, ""))
def test_part97_without_a_licence_class_warns_once_and_goes_on(licence, capsys):
    raw = base()
    del raw["station"]["licence"]
    if licence is not None:
        raw["station"]["licence"] = licence
    config.warn_unlimited.cache_clear()
    cfg = config.parse(raw)
    assert "licence" not in capsys.readouterr().err  # The run may still name a class.
    assert cfg.profile.name == "unregulated" and "licence" in cfg.profile.because
    (line,) = [line for line in capsys.readouterr().err.splitlines() if "licence" in line]
    assert "[station] licence" in line and "no emission limits" in line
    assert config.parse(raw).profile.name == "unregulated"
    assert cfg.station.regulatory == "part97"
    assert not capsys.readouterr().err


def test_a_setting_of_the_profile_not_chosen_is_ignored():
    raw = base()
    raw["station"]["because"] = "left over"
    assert config.parse(raw).profile.name == "part97"


def test_listens_reports_whether_the_station_answers_unattended():
    raw = base()
    assert config.parse(raw).listens is True
    for p in raw["protocols"].values():
        p["listen"] = False
    assert config.parse(raw).listens is False


def test_an_unimplemented_ptt_backend_is_refused_rather_than_substituted():
    """`backend = "rigctld"` validated and then keyed RTS anyway — a transmitter
    keyed by a route other than the configured one, which is the failure the
    single-owner rule exists to prevent."""
    raw = base()
    raw["rig"]["ptt"]["backend"] = "rigctld"
    with pytest.raises(ConfigError, match="not supported"):
        config.parse(raw)


def test_a_guard_that_cannot_fire_is_not_left_looking_like_protection():
    """The PTT-is-the-CAT-port check compared against a helper that returned an
    empty string unconditionally, so no configuration could ever trip it. What
    protects that boundary is the preflight naming the device it is about to key,
    and the arm gate refusing a daemon that owns PTT itself."""
    import inspect
    from hfmodem.core import config as mod
    assert "_cat_port" not in inspect.getsource(mod)


# --- `hfmodem config` and the keying line -------------------------------------
#
# The one verb an operator reaches for to check a station file must be able to
# say the PTT port is wrong. A stat and never an open: opening an RTS keying
# line asserts RTS, which is a key-down. Every path named here is under
# tmp_path or is /dev/null, so nothing on this bench can be keyed.

def _station_naming_port(tmp_path, port) -> Path:
    text = EXAMPLE.read_text(encoding="utf-8").replace(
        'settle_s = 0.04', f'settle_s = 0.04\nport = "{port}"')
    f = tmp_path / "station.toml"
    f.write_text(text, encoding="utf-8")
    return f


STAT = pytest.mark.posix_only(
    "Windows checks a PTT port against the registered COM ports, not with a stat")


def _config_output(tmp_path, capsys, port) -> str:
    from hfmodem import cli
    assert cli.main(["config", str(_station_naming_port(tmp_path, port))]) == 0
    return capsys.readouterr().out


@STAT
def test_config_names_a_ptt_port_that_does_not_exist(tmp_path, capsys):
    out = _config_output(tmp_path, capsys, tmp_path / "no-such-tty")
    assert "No such file" in out
    assert "a character device" not in out


@STAT
def test_config_names_a_ptt_port_that_is_no_device(tmp_path, capsys):
    plain = tmp_path / "plain-file"
    plain.write_text("")
    out = _config_output(tmp_path, capsys, plain)
    assert "is not a character device" in out


@STAT
def test_config_confirms_a_real_character_device(tmp_path, capsys):
    out = _config_output(tmp_path, capsys, "/dev/null")
    assert "(a character device)" in out


def test_config_still_reports_an_unset_port_as_unset(tmp_path, capsys):
    from hfmodem import cli
    f = tmp_path / "station.toml"
    f.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    assert cli.main(["config", str(f)]) == 0
    assert "(unset)" in capsys.readouterr().out


@pytest.mark.parametrize("name,backend,identity", [
    ("ft891", "yaesu", "ft891"), ("ftdx10", "yaesu", "ftdx10"),
    ("generic", "rigctld", ""), ("x6100", "x6100_pc", "x6100"),
    ("g90", "civ", "g90"),
])
def test_station_cat_profile_defaults(name, backend, identity):
    raw = base()
    raw["rig"].pop("cat", None)
    if name == "generic":
        raw["rig"]["profiles"] = {"generic": {"model": 3073}}
    cfg = config.parse(raw, rig_name=name, environ={})
    assert cfg.station.port == 8737
    assert cfg.rig.cat == backend
    assert cfg.rig.model == name
    assert cfg.rig.identity == identity
    assert cfg.rig.dial_max_age_s == 30


@pytest.mark.parametrize("backend", ["yaesu", "civ", "rigctld", "none"])
def test_explicit_cat_selection(backend):
    raw = base()
    raw["rig"]["cat"] = backend
    assert config.parse(raw, environ={}).rig.cat == backend


def test_generic_keeps_operator_mode_ptt_and_audio():
    raw = base()
    raw["rig"] = {"model": "generic", "mode": "LSB", "identity": "My radio",
                  "max_watts": 75, "ptt": {"port": "fake-line"},
                  "profiles": {"generic": {"model": 3073}}}
    raw["audio"]["chains"] = {"generic": {"input": "fake-input", "output": "fake-output"}}
    cfg = config.parse(raw, environ={})
    assert cfg.rig.mode == "LSB" and cfg.rig.identity == "My radio"
    assert cfg.rig.ptt.port == "fake-line" and cfg.rig.ptt.settle_s == 0.035
    assert cfg.audio.input == "fake-input" and cfg.audio.output == "fake-output"
    assert cfg.rig.max_watts == 75


@pytest.mark.parametrize("section,key,value", [
    ("station", "port", 0), ("station", "port", 65536), ("station", "port", True),
    ("station", "recognize", 1), ("station", "upgrade", "yes"),
    ("station", "port", "8737"), ("station", "port", 8737.0),
    ("rig", "cat", "typo"), ("rig", "identity", 123), ("rig", "identity", "bad\nname"),
    ("rig", "dial_max_age_s", 0), ("rig", "dial_max_age_s", -1),
    ("rig", "dial_max_age_s", float("nan")), ("rig", "dial_max_age_s", float("inf")),
    ("rig", "dial_max_age_s", True), ("rig", "dial_max_age_s", "30"),
    ("rig", "max_watts", -1), ("rig", "max_watts", True),
    ("rig", "power_clamp_w", 0), ("rig", "power_clamp_w", -25), ("rig", "power_clamp_w", True),
    ("rig", "power_clamp_w", "25"), ("rig", "power_clamp_w", float("inf")),
])
def test_invalid_station_rig_fields(section, key, value):
    raw = base()
    raw[section][key] = value
    with pytest.raises(ConfigError, match=key):
        config.parse(raw, environ={})


def test_power_clamp_is_read_from_the_rig_table():
    raw = base()
    assert config.parse(raw, environ={}).rig.power_clamp_w is None
    raw["rig"]["power_clamp_w"] = 25
    assert config.parse(raw, environ={}).rig.power_clamp_w == 25


@pytest.mark.parametrize("watts, clamp, held, warned", [
    (60, 25, 25, "warning: /power asks 60 W, above the 25 W station clamp ([rig] power_clamp_w); "
                 "setting 25 W"),
    (25, 25, 25, ""), (20, 50, 20, ""), (100, None, 100, ""),
])
def test_clamp_power_holds_and_names_both_figures(watts, clamp, held, warned):
    assert config.clamp_power(watts, clamp, "/power") == (held, warned)


def test_power_limits_follow_the_named_station_file(tmp_path, monkeypatch):
    monkeypatch.delenv(config.STATION_ENV, raising=False)
    monkeypatch.delenv("HFMODEM_RIG", raising=False)
    assert config.power_limits() == (100, None, 10, True)
    monkeypatch.setenv("HFMODEM_RIG", "ftdx10")
    assert config.power_limits().tune_carrier is False
    monkeypatch.delenv("HFMODEM_RIG")
    path = tmp_path / "station.toml"
    path.write_text(EXAMPLE.read_text(encoding="utf-8").replace(
        "[rig]\n", "[rig]\npower_clamp_w = 50\nmax_watts = 200\ntune_power_w = 20\n", 1), encoding="utf-8")
    monkeypatch.setenv(config.STATION_ENV, str(path))
    assert config.power_limits() == (200, 50, 20, True)


def test_tune_power_defaults_to_ten_watts_and_must_be_positive():
    raw = base()
    assert config.parse(raw, environ={}).rig.tune_power_w == 10
    raw["rig"]["tune_power_w"] = 0
    with pytest.raises(ConfigError, match="tune_power_w"):
        config.parse(raw, environ={})


def test_every_rig_profile_says_whether_a_tune_carrier_helps():
    from hfmodem.core.rigs import RIGS
    assert {name: profile["tune_carrier"] for name, profile in RIGS.items()} == dict(
        generic=True, ft891=True, ftdx10=False, g90=True, x6100=True, x6100_stock=True, x6100_relay=True, x6100_onboard=True)
    raw = base()
    raw["rig"]["profiles"] = {"ft891": {"tune_carrier": False}}
    assert config.parse(raw, environ={}).resolved_profile["tune_carrier"] is False


def test_the_full_scale_is_the_station_files_then_the_rigs():
    raw = base()
    assert config.parse(raw, environ={}).full_scale_w == 100
    raw["rig"]["max_watts"] = 200
    assert config.parse(raw, environ={}).full_scale_w == 200


def test_x6100_cat_backend_and_full_scale():
    from hfmodem.core.rigs import CAT_BACKENDS
    raw = base()
    raw["rig"].pop("cat", None)
    cfg = config.parse(raw, rig_name="x6100", environ={})
    assert cfg.rig.cat == "x6100_pc" and CAT_BACKENDS[cfg.rig.cat] == "x6100_pc"
    assert cfg.full_scale_w == 10


def test_g90_cat_backend_and_full_scale():
    from hfmodem.core.rigs import CAT_BACKENDS
    raw = base()
    raw["rig"].pop("cat", None)
    cfg = config.parse(raw, rig_name="g90", environ={})
    assert cfg.rig.cat == "civ" and CAT_BACKENDS[cfg.rig.cat] == "rigctld"
    assert cfg.full_scale_w == 20


def test_a_clamp_below_the_rigs_minimum_is_held_at_the_minimum(capsys):
    raw = base()
    raw["rig"]["power_clamp_w"] = 2
    assert config.parse(raw, environ={}).rig.power_clamp_w == 5
    assert "power_clamp_w 2 W is below the FT891's 5 W minimum; clamping at 5 W" in capsys.readouterr().err


@pytest.mark.parametrize("power, clamp, declared", [(100, 50, 50), (20, 50, 20), (100, None, 100),
                                                     (None, 50, None)])
def test_the_declared_power_is_held_to_the_clamp(power, clamp, declared):
    raw = base()
    for key, value in (("power_w", power), ("power_clamp_w", clamp)):
        if value is not None:
            raw["rig"][key] = value
    cfg = config.parse(raw, environ={})
    assert cfg.declared_power_w == declared
    from hfmodem.contact.facts import facts_from
    assert facts_from(cfg)["power"] == ("" if declared is None else f"{declared:g} watts")


def test_no_cat_requires_receive_only():
    raw = base()
    raw["rig"]["cat"] = "none"
    raw["station"]["transmit"] = True
    with pytest.raises(ConfigError, match="transmit = false"):
        config.parse(raw, environ={})


def test_station_port_cannot_collide_with_enabled_host():
    raw = base()
    raw["station"]["port"] = 8300
    raw["protocols"]["sabir"] = {"enabled": True, "host": "hostapi", "port": 8300}
    with pytest.raises(ConfigError, match=r"already used by \[station\]"):
        config.parse(raw, environ={})



@pytest.mark.parametrize("name, table, why", [
    ("vara", {"host": "vara", "cmd_port": 8300, "data_port": 8301, "wmhi_port": 8300}, "already used"),
    ("vara", {"host": "vara", "cmd_port": 8300, "data_port": 8301, "wmhi_port": 8299}, "already used"),
    ("vara", {"host": "vara", "cmd_port": 8300, "data_port": 8301, "wmhi_port": 65535}, "1 to 65534"),
    ("vara", {"host": "vara-managed", "port": 8300, "auth_token_file": "x", "wmhi_port": 8500}, "not managed"),
    ("pactor", {"host": "ptc-managed", "port": 8300, "auth_token_file": "x", "wmhi_port": 8500}, "not managed"),
    ("sabir", {"host": "hostapi", "port": 8300, "wmhi_port": 8500}, "only supported for"),
])
def test_a_wmhi_port_that_cannot_be_served_is_refused(name, table, why):
    raw = base()
    raw["protocols"][name] = {"enabled": True, **table}
    with pytest.raises(ConfigError, match=why):
        config.parse(raw, environ={})


VARA = {"enabled": True, "host": "vara", "cmd_port": 8300, "data_port": 8301}


@pytest.mark.parametrize("table, why", [
    ({"port": 8301}, r"already used by \[protocols.vara\]"),
    ({"port": 8299}, r"already used by \[protocols.vara\]"),
    ({"port": 65535}, "1 to 65534"),
    ({"port": 8500, "modes": ["vara", "sabir"]}, "modes must be a list of"),
    ({"port": 8500, "modes": "vara"}, "modes must be a list of"),
    ({"port": 8500, "modes": ["vara", "ardop"]}, "ardop is not enabled"),
    ({"port": 8500, "calls_in": "ardop"}, "calls_in must be one of"),
    ({"port": 8500, "mode": "vara"}, "mode")])
def test_a_wmhi_port_over_modes_it_cannot_have_is_refused(table, why):
    raw = base()
    raw["protocols"] = {"vara": VARA}
    raw["wmhi"] = table
    with pytest.raises(ConfigError, match=why):
        config.parse(raw, environ={})


def test_a_wmhi_port_over_every_mode():
    raw = base()
    raw["protocols"] = {"vara": VARA}
    assert config.parse(raw, environ={}).wmhi.port == 0
    raw["wmhi"] = {"port": 8500, "modes": ["vara"], "calls_in": "vara"}
    assert config.parse(raw, environ={}).wmhi == config.Wmhi(8500, ("vara",), "vara")
    raw["protocols"] = {"vara": {**VARA, "host": "vara-managed", "auth_token_file": "x", "port": 8300}}
    del raw["protocols"]["vara"]["cmd_port"], raw["protocols"]["vara"]["data_port"]
    with pytest.raises(ConfigError, match="not managed"):
        config.parse(raw, environ={})


def test_default_generic_mode_and_ft891_profile_override():
    raw = base()
    raw["rig"] = {"model": "generic", "profiles": {"generic": {"model": 3073}}}
    assert config.parse(raw, environ={}).rig.mode == "PKTUSB"
    cfg = config.parse(raw, rig_name="ft891", environ={})
    assert cfg.rig.model == "ft891" and cfg.rig.cat == "yaesu"


def test_desk_adif_directory_is_optional_and_explicit():
    assert config.parse(base()).desk.adif_dir == ''
    assert config.parse(base() | {'desk': {'adif_dir': 'imports'}}).desk.adif_dir == 'imports'


def test_the_console_opens_a_home_network_address_only_when_named():
    assert config.parse(base()).desk.lan_address == ''
    assert config.parse(base() | {'desk': {'lan_address': '192.168.77.7'}}).desk.lan_address == '192.168.77.7'


@pytest.mark.parametrize('address', ['0.0.0.0', '127.0.0.1', '8.8.8.8', '::1', 'station.local', 3])
def test_the_console_opens_no_other_kind_of_address(address):
    with pytest.raises(ConfigError, match='lan_address'):
        config.parse(base() | {'desk': {'lan_address': address}})


@pytest.mark.parametrize('desk', [{'adif_dir': 3}, {'adif_dir': 'bad\x00path'}, {'adiff_dir': 'imports'}])
def test_invalid_desk_settings_are_rejected(desk):
    with pytest.raises(ConfigError, match=r'\[desk\]'):
        config.parse(base() | {'desk': desk})


@pytest.mark.parametrize('value', ['false', 0, 1, None])
def test_closing_cwid_requires_a_bool(value):
    raw = base()
    raw['station']['closing_cwid'] = value
    with pytest.raises(ConfigError, match='closing_cwid'):
        config.parse(raw)


@pytest.mark.parametrize('value', [False, True])
def test_closing_cwid_defaults_true_and_accepts_bools(value):
    raw = base()
    raw['station'].pop('closing_cwid', None)
    assert config.parse(raw).station.closing_cwid is True
    raw['station']['closing_cwid'] = value
    assert config.parse(raw).station.closing_cwid is value


@pytest.mark.parametrize("cat,backend", [("x6100_pc", "rts"), ("yaesu", "cat"), ("civ", "cat")])
def test_pc_cat_and_ptt_must_be_selected_together(cat, backend):
    raw = base()
    raw["rig"].update(cat=cat, ptt=dict(backend=backend))
    with pytest.raises(ConfigError, match='x6100_pc.*backend = "cat"'):
        config.parse(raw, environ={})


@pytest.mark.parametrize("name", ["x6100", "x6100_stock", "x6100_relay"])
def test_x6100_rejects_explicit_old_civ_driver(name):
    raw = base()
    raw["rig"]["cat"] = "civ"
    with pytest.raises(ConfigError, match="x6100_pc.*civ"):
        config.parse(raw, rig_name=name, environ={})


def test_pc_cat_pairing_is_valid_even_on_another_model():
    raw = base()
    raw["rig"].update(cat="x6100_pc", ptt=dict(backend="cat"))
    cfg = config.parse(raw, environ={})
    assert cfg.rig.cat == "x6100_pc" and cfg.rig.ptt.backend == "cat"


@pytest.mark.parametrize("name,voice", [("x6100_relay", 60), ("x6100_stock", 180),
                                       ("x6100", 180), ("ft891", 180), ("ftdx10", 180)])
def test_attended_defaults_are_independent_of_data_limit(name, voice):
    raw = base()
    raw["rig"].pop("cat", None)
    cfg = config.parse(raw, rig_name=name, environ={})
    assert (cfg.rig.max_key_s, cfg.rig.voice_max_key_s, cfg.rig.tune_max_key_s) == (30, voice, 20)


@pytest.mark.parametrize("name,limits,expected", [
    ("x6100_relay", (90, 200, 70), (60, 60, 60)),
    ("x6100_relay", (10, 12, 7), (10, 12, 7)),
    ("x6100_stock", (90, 200, 70), (90, 200, 70)),
    ("ft891", (90, 200, 70), (90, 200, 70)),
])
def test_profile_ceiling_clamps_the_shared_config(name, limits, expected, capsys):
    raw = base()
    raw["rig"].pop("cat", None)
    keys = ("max_key_s", "voice_max_key_s", "tune_max_key_s")
    raw["rig"].update(zip(keys, limits))
    cfg = config.parse(raw, rig_name=name, environ={})
    assert tuple(getattr(cfg.rig, key) for key in keys) == expected
    warnings = capsys.readouterr().err
    if limits != expected:
        assert all(key in warnings for key in keys)
        assert "profile x6100_relay" in warnings and "clamping to 60 s" in warnings
    else:
        assert "key limit" not in warnings


@pytest.mark.parametrize("key", ["voice_max_key_s", "tune_max_key_s", "max_key_s"])
@pytest.mark.parametrize("value", [0, -1, True, "20", float("inf"), float("nan")])
def test_key_limits_must_be_finite_positive_numbers(key, value):
    raw = base()
    raw["rig"][key] = value
    with pytest.raises(ConfigError, match=f"{key} must be finite and positive"):
        config.parse(raw, environ={})


def test_guard_clamp_updates_all_planner_limits(capsys):
    raw = base()
    cfg = config.clamp_key_limits(config.parse(raw, environ={}), ceiling_s=5, source="guard")
    assert (cfg.rig.max_key_s, cfg.rig.voice_max_key_s, cfg.rig.tune_max_key_s) == (5, 5, 5)
    assert "guard's 5 s key limit" in capsys.readouterr().err


def test_a_pactor_pty_expands_the_home_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    raw = base(); raw["protocols"]["pactor"] = {"enabled": True, "host": "ptc", "pty": "~/radio/ptc"}
    assert config.parse(raw).protocols["pactor"].pty == str(tmp_path / "radio/ptc")


@pytest.mark.parametrize('section, minimum', [('', 15), ('\n[beacon]\nmin_interval_min = 5\n', 5)])
def test_the_beacon_minimum_defaults_to_fifteen_minutes_and_takes_an_override(tmp_path, section, minimum):
    f = tmp_path / "station.toml"
    f.write_text(EXAMPLE.read_text(encoding="utf-8") + section, encoding="utf-8")
    assert config.load(f, environ={}).beacon.min_interval_min == minimum


@pytest.mark.parametrize('value', ['4', '5.5', 'true'])
def test_a_beacon_minimum_under_five_minutes_is_refused(tmp_path, value):
    f = tmp_path / "station.toml"
    f.write_text(EXAMPLE.read_text(encoding="utf-8") + f'\n[beacon]\nmin_interval_min = {value}\n',
                 encoding="utf-8")
    with pytest.raises(config.ConfigError, match=r'\[beacon\] min_interval_min'):
        config.load(f, environ={})


@pytest.mark.parametrize('written, modes', [
    ('["ardop", "vara"]', ('vara', 'ardop')),
    ('["all"]', None),
    ('["all", "sabir"]', None),
])
def test_the_station_file_names_the_modes_of_console_chat(tmp_path, written, modes):
    from hfmodem.contact.chat_channels import MODES
    f = tmp_path / "station.toml"
    f.write_text(EXAMPLE.read_text(encoding="utf-8").replace('[listener]', f'[listener]\nmodes = {written}', 1),
                 encoding="utf-8")
    if modes is None:
        modes = tuple(MODES)
    assert config.load(f, environ={}).listener.modes == modes


@pytest.mark.parametrize('written, said', [('["morse"]', 'morse is not a mode'), ('"vara"', 'must be a list')])
def test_a_wrong_list_of_chat_modes_is_refused(tmp_path, written, said):
    f = tmp_path / "station.toml"
    f.write_text(EXAMPLE.read_text(encoding="utf-8").replace('[listener]', f'[listener]\nmodes = {written}', 1),
                 encoding="utf-8")
    with pytest.raises(config.ConfigError, match=said):
        config.load(f, environ={})


@pytest.mark.parametrize('written, services', [
    ('W9SSJ-7', {'7': 'mail'}), ('W9SSJ', {'10': 'mail', '5': 'radiopost'}), ('', {'10': 'mail', '5': 'radiopost'})])
def test_an_earlier_mail_ssid_is_read_and_says_what_to_write(capsys, written, services):
    assert config.parse({**base(), 'listener': {'mail_ssid': written}}).listener.services == services
    assert f'[listener.services] {next(iter(services))} = "mail"' in capsys.readouterr().err


def test_the_cluster_node_has_a_default_and_can_be_named():
    assert config.RBN().address == ('dxc.nc7j.com', 7373) and config.RBN().suffix == 9
    assert config.RBN('node.example:7300', 12).address == ('node.example', 7300)


@pytest.mark.parametrize('wrong', [dict(node='node.example'), dict(node='node.example:0'), dict(node=7373),
                                   dict(suffix=0), dict(suffix=100), dict(suffix='-9'), dict(suffix=True)])
def test_a_cluster_node_or_suffix_that_cannot_be_used_is_refused(wrong):
    with pytest.raises(ConfigError, match='rbn'):
        config.RBN(**wrong)


@pytest.mark.parametrize('stated, words, expected', [
    ({}, [], (False, False)), ({}, ['--recognize'], (True, False)), ({}, ['--upgrade'], (False, True)),
    (dict(recognize=True, upgrade=True), [], (True, True)),
    (dict(recognize=True, upgrade=True), ['--no-recognize'], (False, True))])
def test_a_flag_wins_over_the_station_file_on_knowing_hfmodem_stations(stated, words, expected):
    import argparse
    parser = argparse.ArgumentParser()
    config.add_recognition(parser)
    raw = base()
    raw['station'].update(stated)
    cfg = config.parse(raw, environ={})
    mine = config.with_recognition(cfg, parser.parse_args(words)).station
    assert (mine.recognize, mine.upgrade) == expected


def test_ardop_wide_needs_a_boolean_and_can_be_overridden():
    raw = base()
    raw['protocols']['ardop'] = {}
    assert not config.parse(raw).protocols['ardop'].wide
    raw['protocols']['ardop']['wide'] = True
    cfg = config.parse(raw)
    assert cfg.protocols['ardop'].wide
    assert not config.with_recognition(cfg, SimpleNamespace(wide=False)).protocols['ardop'].wide
    for name, value in [('ardop', 1), ('vara', True)]:
        raw['protocols']['ardop'] = {}
        raw['protocols'][name]['wide'] = value
        with pytest.raises(ConfigError, match='wide'):
            config.parse(raw)


def test_selected_transmit_passband_is_separate_from_the_receive_filter():
    raw = base()
    cfg = config.parse(raw)
    rig = raw['rig'].setdefault('profiles', {}).setdefault(cfg.selected_rig, {})
    rig['tx_passband_hz'] = [100, 2900]
    selected = config.parse(raw)
    assert selected.resolved_profile['tx_passband_hz'] == (100, 2900)
    assert selected.rig.filter_hz == cfg.rig.filter_hz
    rig['tx_passband_hz'] = [2900, 100]
    with pytest.raises(ConfigError, match='tx_passband_hz'):
        config.parse(raw)


@pytest.mark.parametrize('mercury, data2g, tables', [
    ('"/old/mercury"', '[]', '[protocols.mercury]'),
    ('""', '["data2g-host", "-v"]', '[protocols.data2g]'),
    ('"mercury"', '"data2g"', '[protocols.mercury] and [protocols.data2g]'),
    ('""', '[]', ''),
])
def test_retired_modem_program_warns_once(tmp_path, capsys, mercury, data2g, tables):
    path = tmp_path / 'station.toml'
    path.write_text(EXAMPLE.read_text().replace('[protocols.mercury]', f'[protocols.mercury]\nprogram = {mercury}')
                    .replace('[protocols.data2g]', f'[protocols.data2g]\nprogram = {data2g}'))
    config._warn_program.cache_clear()
    for _ in range(2):
        cfg = config.load(path)
        for mode in ('mercury', 'data2g'):
            assert not hasattr(cfg.protocols[mode], 'program')
    lines = [line for line in capsys.readouterr().err.splitlines() if 'program' in line]
    assert lines == ([f'warning: {tables} program is no longer used. The built-in modem runs.'] if tables else [])


def test_program_is_unknown_on_other_modes():
    with pytest.raises(ConfigError, match='program'):
        config.parse({'schema': 1, 'station': {'mycall': 'N0CALL'}, 'protocols': {'vara': {'program': 'vara'}}})
