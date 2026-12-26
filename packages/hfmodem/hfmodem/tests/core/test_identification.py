# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Identity resolution and policy, including the boundaries before hardware."""
from dataclasses import replace
from pathlib import Path

import pytest

from hfmodem.core import config, identification
from hfmodem.tests.core.test_config import base


def station_file(tmp_path, call='N1CALL'):
    path = tmp_path / 'station.toml'
    source = Path(__file__).resolve().parents[5] / 'examples/station.toml'
    path.write_text(source.read_text().replace('[station]', f'[station]\nidcall = "{call}"'))
    return str(path)


@pytest.mark.parametrize('override,env_call,expected,source', [
    ('K1ABC', 'K2ABC', 'K1ABC', '--idcall'),
    (None, 'K2ABC', 'K2ABC', 'IDCALL'),
    (None, None, 'N1CALL', '[station] idcall'),
])
def test_precedence(tmp_path, override, env_call, expected, source):
    env = {config.STATION_ENV: station_file(tmp_path)}
    if env_call is not None:
        env['IDCALL'] = env_call
    identity = identification.resolve('TACTIC-1', override, environ=env)
    assert (identity.digital_call, identity.cw_call, identity.source) == ('TACTIC-1', expected, source)


def test_station_id_mode_defaults_to_mode_and_rejects_unknown_values():
    raw = base()
    assert raw['station'].pop('id_mode') == 'mode'
    assert config.parse(raw).station.id_mode == 'mode'
    for mode in ('mode', 'cw', 'none'):
        raw['station']['id_mode'] = mode
        assert config.parse(raw).station.id_mode == mode
    raw['station']['id_mode'] = 'digital'
    with pytest.raises(config.ConfigError, match='id_mode'):
        config.parse(raw)


@pytest.mark.parametrize('mode', ['cw', 'mode'])
def test_ardop_still_sends_its_own_closing_frame(monkeypatch, mode):
    from types import SimpleNamespace
    from hfmodem.besra import decoder_process
    from hfmodem.station.arbiter import Identity
    from hfmodem.station.link import BesraLink
    from hfmodem.tests.besra.test_station_runtime import Observer, station, wait_for
    st, sent = station()
    raw = base()
    raw['station']['id_mode'] = mode
    st.cfg = config.parse(raw)
    st.arbiter.identity = Identity('W9SSJ', mode=st.cfg.station.id_mode)
    st.arbiter.identity.note_transmitted()
    decoder = SimpleNamespace(poll=lambda: [], failure=None, close=lambda: None)
    monkeypatch.setattr(decoder_process, 'DecoderProcess', lambda: decoder)
    link = BesraLink(st)
    modem = link.modem
    modem.core._closing_id = (0, ('W9SSJ', '', 'FALSE'))
    modem.start(Observer())
    try:
        wait_for(lambda: sent and not modem.active)
        assert [(req.protocol, req.about['packet_kind']) for req in sent] == [('ardop', 'IDFrame')]
    finally:
        link.stop()


def test_fallback_and_normalization(tmp_path):
    env = {config.STATION_ENV: station_file(tmp_path, '')}
    identity = identification.resolve(' n1call/p ', environ=env)
    assert identity.cw_call == 'N1CALL/P' and not identity.separate
    assert identity.digital_call == ' n1call/p '
    assert identification.resolve('N1CALL', environ={}).cw_call == 'N1CALL'


@pytest.mark.parametrize('value', ['', ' ', 'N1CALL-1', 'W1 AW', 'ß', 'Ｋ1ABC', '/', None, 1])
def test_explicit_env_and_config_invalid_values_are_not_fallbacks(tmp_path, value):
    with pytest.raises(ValueError):
        identification.resolve('N1CALL', environ={'IDCALL': value})
    raw = base()
    raw['station']['idcall'] = value
    if value == '':
        assert config.parse(raw).station.idcall == ''
    else:
        with pytest.raises(ValueError, match='idcall'):
            config.parse(raw)
    if value is not None:
        with pytest.raises(ValueError):
            identification.resolve('N1CALL', value, environ={})


def test_broken_selected_config_never_silently_changes_identity(tmp_path):
    path = tmp_path / 'missing.toml'
    env = {config.STATION_ENV: str(path)}
    with pytest.raises(config.ConfigError, match='missing.toml'):
        identification.resolve('N1CALL', environ=env)
    path.write_text('schema = 999')
    with pytest.raises(config.ConfigError, match='schema'):
        identification.resolve('N1CALL', environ=env)
    # A deliberate per-run override does not need the file for identity.
    assert identification.resolve('TACTIC', 'K1ABC', environ=env).cw_call == 'K1ABC'


@pytest.mark.parametrize('mode', ['pactor', 'vara', 'ardop', 'rpr'])
@pytest.mark.parametrize('optional', [False, True])
@pytest.mark.parametrize('linked', [False, True])
@pytest.mark.parametrize('separate', [False, True])
def test_closing_policy(mode, optional, linked, separate):
    identity = identification.resolve('TACTIC' if separate else ' n1call ', 'N1CALL', environ={})
    expected = separate or not optional or (mode == 'pactor' and not linked)
    assert identity.closing_required(mode, optional=optional, linked=linked) is expected


def test_final_options_and_end_of_options():
    args = identification.options(['--timeout', '5', '--mycall=A1', '--idcall', 'N1CALL',
                                   '--mycall', 'TACTIC', '--idcall=K1ABC'], mycall='BEFORE')
    assert (args.mycall, args.idcall) == ('TACTIC', 'K1ABC')
    args = identification.options(['--', '--idcall=AFTER'], mycall='N1CALL')
    assert args.idcall is None


@pytest.mark.parametrize('flag', ['--mail-send', '--mail-to', '--mail-subject', '--mail-sid',
                                 '--mail-out', '--mail-timeout', '--mail-password', '--mail-password-file'])
@pytest.mark.parametrize('value', ['--idcall=W1AW', '--mycall=W1AW'])
@pytest.mark.parametrize('inline', [False, True])
def test_identity_options_ignore_mail_values(flag, value, inline):
    words = [f'{flag}={value}'] if inline else [flag, value]
    args = identification.options(words, mycall='W9SSJ')
    assert (args.mycall, args.idcall) == ('W9SSJ', None)
    args = identification.options([*words, '--mycall=N0CALL', '--idcall=K1ABC'], mycall='W9SSJ')
    assert (args.mycall, args.idcall) == ('N0CALL', 'K1ABC')


def test_station_resolves_before_devices_and_uses_only_config(monkeypatch):
    from hfmodem.station import process
    cfg = config.parse(base())
    monkeypatch.setenv('IDCALL', 'K9ENV')
    monkeypatch.setenv('MYCALL', 'ENV')
    cfg = replace(cfg, station=replace(cfg.station, transmit=True, mycall='TACTIC', idcall='N1CALL'))
    st = process.Station(cfg)
    assert st.cw_identity.cw_call == 'N1CALL' and st.cw_identity.digital_call == 'TACTIC'
    cfg = replace(cfg, station=replace(cfg.station, idcall='', mycall='TACTIC-1'))
    monkeypatch.setattr(process.devices, 'find_device', lambda *a, **kw: pytest.fail('device opened'))
    monkeypatch.setattr('hfmodem.core.ptt.RtsPtt', lambda *a, **kw: pytest.fail('PTT opened'))
    with pytest.raises(ValueError, match='mycall'):
        process.Station(cfg)
    assert process.Station(replace(cfg, station=replace(cfg.station, transmit=False))).cw_identity is None
    assert process.Station(replace(cfg, station=replace(cfg.station, id_mode='none'))).cw_identity is None


def test_station_interlock_receives_cw_identity(monkeypatch):
    from unittest.mock import Mock
    from hfmodem.station import process
    from hfmodem.tests.kestrel.test_station_id import _decode
    from hfmodem.core import cwid
    cfg = config.parse(base())
    cfg = replace(cfg, station=replace(cfg.station, transmit=True, mycall='TACTIC', idcall='N1CALL'),
                  rig=replace(cfg.rig, cat='rigctld', ptt=replace(cfg.rig.ptt, port='/dev/mock')))
    rig, line = Mock(), Mock()
    monkeypatch.setattr(process, 'RigctldCat', lambda *a, **kw: Mock())
    monkeypatch.setattr('hfmodem.core.ptt.RtsPtt', lambda *a, **kw: line)
    monkeypatch.setattr(process, 'Rig', lambda **kw: rig)
    seen = []
    monkeypatch.setattr(process, 'TxArbiter', lambda *a, **kw: seen.append(kw['identity']) or Mock())
    st = process.Station(cfg)
    st.open_rig()
    st.build_arbiter()
    assert _decode(seen[0].burst(), cwid.WPM) == 'N1CALL'
    assert seen[0].interval_s == cfg.station.id_interval_s
    assert st.cw_identity.digital_call == 'TACTIC'

def test_station_id_reminder_is_opt_in_and_boolean(tmp_path, monkeypatch):
    raw = base()
    raw['station'].pop('id_reminder', None)
    assert config.parse(raw).station.id_reminder is False
    for bad in (1, 'false', None):
        raw['station']['id_reminder'] = bad
        with pytest.raises(ValueError, match='id_reminder'):
            config.parse(raw)
    path = Path(station_file(tmp_path))
    monkeypatch.setenv(config.STATION_ENV, str(path))
    assert config.mail_reminder_s() == 0
    path.write_text(path.read_text().replace('id_reminder   = false', 'id_reminder   = true'))
    assert config.mail_reminder_s() == config.load(path).station.id_interval_s > 0
