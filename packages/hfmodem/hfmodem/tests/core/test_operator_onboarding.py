# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Receive-first setup and gateway selection without opening a radio."""
import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch

import pytest
from hfmodem.core import config, rigs

ROOT = Path(__file__).resolve().parents[5]
pytestmark = pytest.mark.skipif(not (ROOT / 'tools/consolelib/onboarding.py').exists(), reason='operator tools tested in checkout')

@pytest.fixture
def onboarding(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / 'tools'))
    from consolelib import onboarding
    # A station without a mail_dir keeps its outbox in the home folder.
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setenv('HFMODEM_STATION', str(tmp_path / 'station.toml'))
    return onboarding


def station(onboarding, rig='ft891', licence='general', transmit=True):
    path = Path(os.environ['HFMODEM_STATION'])
    onboarding.write_station(path, rig=rig, call='W1TEST', grid='FN31', cat='/fixture/cat', ptt='/fixture/ptt', audio_in='USB Fixture', audio_out='USB Fixture', licence=licence, regulatory='part97', because='', drive=.25, power=20, transmit=transmit)
    return config.load(path)


def test_ft891_saved_connections_and_audio(onboarding):
    station(onboarding)
    args = argparse.Namespace(rig='ft891', serial=None, ptt_port=None, audio_in=None, audio_out=None)
    rigs.flight_defaults(args)
    assert (args.serial, args.ptt_port, args.audio_in, args.audio_out) == ('/fixture/cat', '/fixture/ptt', 'USB Fixture', 'USB Fixture')
    assert Path(os.environ['HFMODEM_STATION']).stat().st_mode & 0o777 == 0o600


def test_no_laptop_audio_selected(onboarding):
    devices = [dict(name='Built-in Microphone', max_input_channels=1, max_output_channels=0)]
    with pytest.raises(ValueError, match='No USB'):
        onboarding.audio_choices('input', devices)
    devices.append(dict(name='USB Audio CODEC', max_input_channels=1, max_output_channels=2))
    assert onboarding.audio_choices('input', devices) == [('USB Audio CODEC', 'USB Audio CODEC')]


def normalize(text, mode):
    from consolelib import gateways
    return [peer for peer in gateways.from_winlink(text, mode) if peer]


LISTED = {'pactor': 'PACTOR 3', 'vara': 'VARA HF 2750', 'ardop': 'ARDOP 1000'}
CSV = 'Callsign,Frequency,Mode,Hours,GridSquare,QTH\nW1AAA,7101.5 kHz,PACTOR 3,00-24,FN31,Nearby\nW1BBB,28151.5 kHz,PACTOR 3,00-24,FN32,Ten metres\n'


def test_technician_gateway_filter(onboarding):
    peers = normalize(CSV, 'pactor')
    assert [p['call'] for p in onboarding.eligible(peers, station(onboarding, licence='technician'), 'pactor')] == ['W1BBB']
    assert {p['call'] for p in onboarding.eligible(peers, station(onboarding), 'pactor')} == {'W1AAA', 'W1BBB'}


def test_bad_refresh_preserves_saved_roster(onboarding, tmp_path):
    from consolelib import gateways, operator
    good = tmp_path / 'good.csv'; good.write_text(CSV)
    gateways.refresh(['pactor'], csv_path=good)
    assert 'W1BBB,W1BBB,FN32' in (operator.data_root() / 'cache/winlink-pactor-gateways.csv').read_text()
    target = operator.mode_root('pactor') / 'peers.json'; before = target.read_bytes()
    bad = tmp_path / 'bad.csv'; bad.write_text('error page')
    with pytest.raises(ValueError):
        gateways.refresh(['pactor'], csv_path=bad)
    assert target.read_bytes() == before


def test_vara_hf_width_and_fm_filter(onboarding):
    peers = normalize('Callsign,Frequency,Mode\nW1AAA,14101.5 kHz,VARA HF 2750\nW1AAA,145050 kHz,VARA FM 2300\n', 'vara')
    assert len(peers) == 1
    assert peers[0]['bw_hz'] == 2750 and peers[0]['dial_hz'] == 14100000


def test_ardop_gateways_by_licence_band_and_distance(onboarding, tmp_path, monkeypatch, capsys):
    csv = tmp_path / 'ardop.csv'
    csv.write_text('Callsign,Frequency,Mode,Hours,GridSquare,QTH\n'
                   'W1FAR,7103.5 kHz,ARDOP 2000,00-24,DM04,Far\nW1AAA,7101.5 kHz,ARDOP 500,00-24,FN31,Near\n'
                   'W1TEN,28151.5 kHz,ARDOP 500,00-24,FN32,Ten metres\n')
    peers = normalize(csv.read_text(), 'ardop')
    calls = lambda licence, band=None: [p['call'] for p in onboarding.eligible(
        peers, station(onboarding, licence=licence), 'ardop', band)]
    assert calls('technician') == ['W1TEN']
    assert calls('general') == ['W1AAA', 'W1TEN', 'W1FAR']
    assert calls('general', 40) == ['W1AAA', 'W1FAR']

    answers = iter(['3', '1', '1'])         # ARDOP, the nearest gateway, receive mail
    monkeypatch.setattr(onboarding.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda prompt: next(answers))
    onboarding.gateways.refresh(['ardop'], csv_path=csv)
    seen = []
    with patch('hfmodem.operator.bootstrap.console', side_effect=lambda words: seen.append(words) or 0):
        assert onboarding.winlink(['--band', '40', '--dry-run']) == 0
    assert seen[0][:3] == ['ardop', 'fly', 'W1AAA-40m-7101500-500']
    assert seen[0][seen[0].index('--bw') + 1] == '500'
    menu = capsys.readouterr().out
    assert menu.index('1. PACTOR:') < menu.index('2. VARA HF') < menu.index('3. ARDOP')


@pytest.mark.parametrize('mode,bw', [('ohf2800', '500'), ('modem73', '2400')])
def test_direct_mail(onboarding, monkeypatch, capsys, mode, bw):
    import console
    from consolelib import arm, gateways
    station(onboarding)
    monkeypatch.setattr(arm, 'source_evidence', lambda: {})
    monkeypatch.setattr(arm, 'git_head', lambda: {})
    monkeypatch.setattr('hfmodem.operator.bootstrap.console', console.run)
    monkeypatch.setattr(onboarding.sys.stdin, 'isatty', lambda: False)
    monkeypatch.setattr(gateways, 'refresh', lambda *a, **kw: pytest.fail('direct call fetched a list'))
    assert onboarding.winlink([mode, 'W1AAA', '--dial', '7100000', '--bw', bw, '--dry-run']) == 0
    assert f'{mode}-mail W1AAA 7101500 {bw}' in capsys.readouterr().out


@pytest.mark.parametrize('mode,service', [('data2g', 'DATA2G'), ('mercury', 'MERCURY'), ('aether', 'AETHER'), ('ion', 'IONHF')])
def test_winlink_service_code_gateways(onboarding, monkeypatch, capsys, mode, service):
    import json
    import console
    from consolelib import arm, gateways
    station(onboarding)
    feed = [dict(callsign=call, channels=[dict(service_code=code, raw_mode='VARA 500',
                                               center_frequency_hz=hz)])
            for call, code, hz in [('W1RP', 'RADIOPOST', 7103500), ('W1TEN', service, 28151500),
                                   ('W1AAA', service, 7101500)]]
    monkeypatch.setattr(gateways, 'get_radar', lambda: json.dumps(feed))
    width = 2450 if mode == 'ion' else 500
    other_band = dict(modem=mode, bandwidth_hz=width, dial_hz=28_200_000)
    monkeypatch.setattr(gateways, 'get_radiopost',
                        lambda: json.dumps(dict(gateways=[dict(callsign='W1POST', channels=[other_band])])))
    monkeypatch.setattr(arm, 'source_evidence', lambda: {})
    monkeypatch.setattr(arm, 'git_head', lambda: {})
    monkeypatch.setattr('hfmodem.operator.bootstrap.console', console.run)
    monkeypatch.setattr(onboarding.sys.stdin, 'isatty', lambda: True)
    number = [name for _, name in onboarding.MAIL_MODEMS].index(mode) + 1
    answers = iter([str(number), '1'])
    monkeypatch.setattr('builtins.input', lambda prompt: next(answers))
    assert onboarding.winlink(['--refresh', '--band', '40', '--dry-run']) == 0
    preview = capsys.readouterr().out
    assert f'{mode}-mail W1AAA 7101500 {width}' in preview
    assert '--mail-fetch' in preview and '--mail-radiopost' not in preview

    monkeypatch.setattr(onboarding.sys.stdin, 'isatty', lambda: False)
    monkeypatch.setattr(onboarding, 'dependencies', lambda *args: None)
    monkeypatch.setenv('WINLINK_PASSWORD', 'fixture secret')
    flights = []
    monkeypatch.setattr(arm, 'fly', lambda profile, plan, qualify: flights.append(plan['command']) or 0)
    with pytest.raises(ValueError, match='No listed gateways'):
        onboarding.winlink([mode, 'W1RP', '--execute'])
    assert onboarding.winlink([mode, f'W1AAA-40m-7101500-{width}', '--execute', '--to', 'W1BBB',
                               '--subject', 'Test', '--body', 'Hello']) == 0
    assert len(flights) == 1 and '--mail-send' in flights[0] and '--mail-fetch' in flights[0]


def test_winlink_skips_non_mail_channels_in_saved_roster(onboarding):
    peer = onboarding.gateways.channel('aether', 'W1AAA', 7101500, 'Aether HF')
    peers = [dict(peer, kind='radiopost'), dict(peer, kind='chat'), peer]
    assert onboarding.eligible(peers, station(onboarding), 'aether') == [peer]


def test_password_restored_and_receive_first(onboarding, tmp_path, monkeypatch):
    station(onboarding)
    csv = tmp_path / 'peers.csv'; csv.write_text(CSV)
    monkeypatch.setenv('WINLINK_PASSWORD', 'fixture secret')
    monkeypatch.setattr(onboarding, 'dependencies', lambda *args: None)
    seen = []
    with patch('hfmodem.operator.bootstrap.console', side_effect=lambda words: seen.append(words) or 0):
        assert onboarding.winlink(['pactor', 'W1AAA', '--csv', str(csv), '--execute']) == 0
    assert not {'--p1-mail', '--p2-mail', '--p3-mail', '--p4-mail', '--send'} & set(seen[0])
    assert os.environ['WINLINK_PASSWORD'] == 'fixture secret'


@pytest.mark.parametrize('mode', ['pactor', 'vara', 'ardop'])
@pytest.mark.parametrize('sid', [None, 'Other-2.0'])
@pytest.mark.parametrize('dry_run', [False, True])
def test_winlink_client_sid(onboarding, tmp_path, monkeypatch, capsys, mode, sid, dry_run):
    import console
    from consolelib import arm
    station(onboarding)
    path = Path(os.environ['HFMODEM_STATION'])
    path.write_text(path.read_text().replace('[station]\n', '[station]\nclient_sid="Pat-1.0.0"\n'))
    before = path.read_bytes()
    csv = tmp_path / 'peers.csv'
    csv.write_text('Callsign,Frequency,Mode,Hours,GridSquare,QTH\n'
                   f'W1AAA,7101.5 kHz,{LISTED[mode]},00-24,FN31,Nearby\n')
    monkeypatch.setenv('WINLINK_PASSWORD', 'fixture secret')
    monkeypatch.setattr(onboarding.sys.stdin, 'isatty', lambda: False)
    monkeypatch.setattr(onboarding, 'dependencies', lambda *args: None)
    monkeypatch.setattr(arm, 'source_evidence', lambda: {})
    monkeypatch.setattr(arm, 'git_head', lambda: {})
    plans = []
    real_plan = arm.plan
    def plan(*args):
        built = real_plan(*args)
        plans.append(built)
        return built
    monkeypatch.setattr(arm, 'plan', plan)
    monkeypatch.setattr(arm, 'fly', lambda *args: 0)
    monkeypatch.setattr('hfmodem.operator.bootstrap.console', console.run)
    words = [mode, 'W1AAA', '--csv', str(csv), '--dry-run' if dry_run else '--execute']
    if sid is not None:
        words += ['--sid', sid]
    assert onboarding.winlink(words) == 0
    command = plans[0]['command']
    expected = sid or 'Pat-1.0.0'
    assert command.count('--mail-sid') == 1
    assert command[command.index('--mail-sid') + 1] == expected
    if dry_run:
        assert f'--mail-sid {expected}' in capsys.readouterr().out
    assert path.read_bytes() == before


@pytest.mark.parametrize('sid', ['[Pat-1.0.0]', 'Pat-1.0.0$', 'Pat\rInjected', 'Pät-1.0', '--example'])
@pytest.mark.parametrize('mode', ['pactor', 'vara', 'ardop'])
def test_winlink_invalid_sid_before_setup(onboarding, monkeypatch, sid, mode):
    def forbidden(*args, **kwargs):
        pytest.fail('invalid SID reached setup or hardware')
    monkeypatch.setattr(onboarding, 'setup', forbidden)
    monkeypatch.setattr(onboarding, 'dependencies', forbidden)
    monkeypatch.setattr('hfmodem.operator.bootstrap.console', forbidden)
    with pytest.raises(config.ConfigError) as expected:
        config.client_sid(sid)
    with pytest.raises(config.ConfigError) as actual:
        onboarding.winlink([mode, f'--sid={sid}', '--execute'])
    assert str(actual.value) == str(expected.value)
    assert not Path(os.environ['HFMODEM_STATION']).exists()


def test_pactor_env_password_does_not_require_development_file(onboarding, monkeypatch):
    from consolelib import pactor
    monkeypatch.setenv('WINLINK_PASSWORD', 'fixture secret')
    assert pactor._password_flags(argparse.Namespace(mail_password_file=None)) == []
    plan = {'command': ['--mail-fetch']}
    with pactor.ready(None, plan):
        assert os.environ['WINLINK_PASSWORD'] == 'fixture secret'


def test_empty_password_file_refused_before_open(onboarding, tmp_path):
    from consolelib.station import winlink_password
    path = tmp_path / 'password'; path.write_text('')
    with pytest.raises(ValueError, match='empty'):
        with winlink_password(path):
            pytest.fail('credential context entered')


def test_native_text_message_round_trip(onboarding, capsys):
    from hfmodem.winlink.message import Message
    station(onboarding)
    sent = onboarding.compose_mail('operator@example.net', 'Radio test', 'Hello from the radio.\nSecond line.')
    msg = Message.parse(sent.render())
    assert msg.sender == 'W1TEST' and msg.recipients == ['SMTP:operator@example.net']
    assert msg.body == b'Hello from the radio.\r\nSecond line.'
    destination = Path(os.environ['HFMODEM_DATA_DIR']) / 'working/vara/mail' / f'{sent.mid}.b2f'
    destination.parent.mkdir(parents=True); destination.write_bytes(sent.render())
    assert onboarding.winlink(['--inbox']) == 0
    assert 'Hello from the radio.' in capsys.readouterr().out


@pytest.mark.parametrize('how, answers, kept', [(['--dry-run'], [], 0), ([], ['n'], 1), (['--execute'], [], 0)])
def test_a_message_is_queued_only_for_a_call_that_starts(onboarding, tmp_path, monkeypatch, how, answers, kept):
    from consolelib import drafts, mail
    station(onboarding)
    csv = tmp_path / 'peers.csv'; csv.write_text(CSV)
    monkeypatch.setenv('WINLINK_PASSWORD', 'fixture secret')
    monkeypatch.setattr(onboarding, 'dependencies', lambda *args: None)
    monkeypatch.setattr(onboarding.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda prompt: answers.pop(0))
    seen = []

    def console(words):
        seen.append((words, len(mail.queued()), Path(words[words.index('--send') + 1]).read_bytes()))
        return 0
    monkeypatch.setattr('hfmodem.operator.bootstrap.console', console)
    assert onboarding.winlink(['pactor', 'W1AAA', '--csv', str(csv), '--to', 'operator@example.net',
                               '--subject', 'Test', '--body', 'Text', *how]) == 0
    flown = '--execute' in how
    assert len(mail.queued()) == flown and len(drafts.listing()) == kept
    assert len(seen) == bool(how) and all(queued == flown and b'Text' in data for _, queued, data in seen)
    assert not (tmp_path / 'data' / 'outbox').exists()


def test_plain_vara_is_the_2300_service(onboarding):
    peers = normalize('Callsign,Frequency,Mode\nW1AAA,"14,101.500 KHz",VARA\n', 'vara')
    assert peers[0]['bw_hz'] == 2300


def test_pactor3_wizard_skips_pactor1_only_gateway(onboarding):
    cfg = station(onboarding)
    peers = normalize('Callsign,Frequency,Mode\nW1AAA,7101.5 kHz,Pactor 1\nW1BBB,7105.5 kHz,"Pactor 3,4"\n', 'pactor')
    assert [p['call'] for p in onboarding.eligible(peers, cfg, 'pactor')] == ['W1BBB']


def test_system_install_failure_has_actionable_message(onboarding, monkeypatch):
    import subprocess
    monkeypatch.setattr(onboarding.hamlib, 'executable_path', lambda *args, **kwargs: None)
    monkeypatch.setattr(onboarding.shutil, 'which', lambda name: '/fixture/brew' if name == 'brew' else None)
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])
    monkeypatch.setattr(onboarding.subprocess, 'run', fail)
    with pytest.raises(ValueError, match='did not finish'):
        onboarding.dependencies(True)


@pytest.mark.parametrize('rig', ['ftdx10', 'ft891'])
def test_data_preparation_is_verified_before_keying(onboarding, rig, monkeypatch):
    from consolelib import station as radio
    from types import SimpleNamespace
    station(onboarding, rig=rig)
    calls = []
    sets_vfo = {'1036': False, '1042': True}    # `rigctl -m N -u`: Can set VFO
    def execute(argv, **kwargs):
        calls.append(kwargs['input'].splitlines())
        model = argv[argv.index('-m') + 1]
        # Hamlib 4.7 answers a capability the backend lacks on stdout, and exits 0.
        lacking = not sets_vfo[model] and any(line.startswith('V ') for line in calls[-1])
        return SimpleNamespace(returncode=0, stderr='', stdout=(
            'error = Backend version: 20241118.11, Status: Stable\n'
            'rigctl_set_vfo: set_vfo(VFOA) failed, requested VFOA\nFeature not available\n') if lacking else '')
    monkeypatch.setattr(radio, 'native_command', execute)
    expected = radio._MAIL_DATA_SETTINGS[rig]
    ready = dict(raw={'VFO': '0'}, menu=expected, levels={'RFPOWER': '.2'}, mode='PKTUSB 3000')
    initial = dict(raw={'VFO': '1'}, menu={}, levels={'RFPOWER': '.5'}, mode='USB 2400')
    readings = [initial]
    commands = []
    if rig == 'ftdx10':
        readings.append(dict(initial, raw=ready['raw']))
        commands.append(['V VFOA', 'q'])
    readings.extend([dict(readings[-1], mode=ready['mode']), ready])
    commands.extend([['\\send_raw 0 MD0C;', 'q'],
                     [*(f'\\send_raw 0 EX{item}{value};' for item, value in expected.items()),
                      'L RFPOWER 0.2', 'q']])
    monkeypatch.setattr(radio, 'rig_settings', lambda **kwargs: readings[len(calls)])
    plan = {'env': {'HFMODEM_STATION': str(Path(os.environ['HFMODEM_STATION']))}}
    radio.prepare_radio(plan)
    assert calls == commands
    radio.prepare_radio(plan)
    assert calls == commands

    monkeypatch.setattr(radio, 'rig_settings', lambda **kwargs: dict(ready, levels={'RFPOWER': '.5'}))
    with pytest.raises(ValueError, match='instead of'):
        radio.prepare_radio(plan)
    assert calls == [*commands, ['L RFPOWER 0.2', 'q']]


def test_ardop_mail_call_from_the_command_to_the_inbox(onboarding, tmp_path, monkeypatch, capsys):
    """One text message each way, through real modems at both ends, to a gateway without Burst."""
    from types import SimpleNamespace
    import console
    from consolelib import arm
    from hfmodem.besra.host import run_server
    from hfmodem.station.mail import ArdopLoopback, ArdopMail
    from hfmodem.winlink import MailClient, compose
    station(onboarding)
    csv = tmp_path / 'peers.csv'
    csv.write_text('Callsign,Frequency,Mode,Hours,GridSquare,QTH\nW1AAA,7101.5 kHz,ARDOP 1000,00-24,FN31,Nearby\n')
    monkeypatch.setenv('WINLINK_PASSWORD', 'fixture secret')
    monkeypatch.setattr(onboarding.sys.stdin, 'isatty', lambda: False)
    monkeypatch.setattr(onboarding, 'dependencies', lambda *args: None)
    monkeypatch.setattr(arm, 'source_evidence', lambda: {})
    monkeypatch.setattr(arm, 'git_head', lambda: {})
    monkeypatch.setattr('hfmodem.operator.bootstrap.console', console.run)
    monkeypatch.setattr(run_server, 'time', SimpleNamespace(monotonic=time.monotonic, sleep=lambda s: None))
    ends = []

    class OnAir:
        """The calling modem; asking whether it is connected lets the simulated air run on."""
        def __init__(self, ends):
            self.ends = ends

        def __getattr__(self, name):
            return getattr(self.ends.modem, name)

        @property
        def connected(self):
            self.ends.air.run(max_time=self.ends.air.clock + 5)
            return self.ends.modem.connected

    def fly(mode, plan, qualify):
        words = plan['command'][plan['command'].index('ardop-mail') + 1:]
        gateway, centre, width, _, _, *flags = words
        args = run_server.parser().parse_args(
            ['--call', gateway, '--mycall', 'W1TEST', '--channel', centre, '--bandwidth', width, *flags])
        assert (args.channel, args.bandwidth) == (7101500, 1000)
        waiting = compose('W1AAA', 'W1TEST', 'Reply', b'Received over ARDOP.\r\n')
        call = ArdopLoopback('W1TEST', gateway, rms_outbox=[waiting], bandwidth=args.bandwidth)
        call.far.set_burst(False)
        call.far.start(ArdopMail(MailClient(call.rms, call.far.transmit)))
        call.air.join(call.modem)
        call.air.join(call.far)
        ends.append(call)
        return run_server._run_mail(args, OnAir(call))

    monkeypatch.setattr(arm, 'fly', fly)
    assert onboarding.winlink(['ardop', 'W1AAA', '--csv', str(csv), '--execute', '--to', 'operator@example.net',
                               '--subject', 'Radio test', '--body', 'Sent over ARDOP.']) == 0
    said = capsys.readouterr().out
    assert said.index('Waiting to learn whether the gateway has Burst') < said.index('Continuing with standard ARDOP')
    assert [m.body for m in ends[0].rms.inbox] == [b'Sent over ARDOP.']
    assert onboarding.winlink(['--inbox']) == 0
    assert 'Received over ARDOP.' in capsys.readouterr().out


@pytest.mark.parametrize('mode', ['pactor', 'vara', 'ardop'])
def test_an_unconfirmed_send_shows_the_command_that_resends_it(onboarding, tmp_path, monkeypatch, capsys, mode):
    import json
    import shlex
    from datetime import datetime, timezone
    import console
    from consolelib import arm
    from hfmodem.winlink import B2FSession, load_outbound, summarize
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'my data'))
    station(onboarding)
    csv = tmp_path / 'peers.csv'
    csv.write_text('Callsign,Frequency,Mode,Hours,GridSquare,QTH\n'
                   f'W1AAA,7101.5 kHz,{LISTED[mode]},00-24,FN31,Nearby\n')
    monkeypatch.setenv('WINLINK_PASSWORD', 'fixture secret')
    monkeypatch.setattr(onboarding.sys.stdin, 'isatty', lambda: False)
    monkeypatch.setattr(onboarding, 'dependencies', lambda *args: None)
    monkeypatch.setattr(arm, 'source_evidence', lambda: {})
    monkeypatch.setattr(arm, 'git_head', lambda: {})
    monkeypatch.setattr('hfmodem.operator.bootstrap.console', console.run)
    offered = []

    def fly(_, plan, qualify):
        message = load_outbound(plan['command'][plan['command'].index('--mail-send') + 1], 'W1TEST')
        call = B2FSession('W1TEST', target='W1AAA', outbox=[message])
        call.feed(b'[RMS-1.0-B2FHM$]\rRMS>\r')
        if offered:
            call.feed(b'FS Y\r')
            call.feed(b'FF\r')
        offered.append(message.mid)
        directory = Path(plan['directory']).with_name(f'{plan["arm"]}-{len(offered)}')
        directory.mkdir(parents=True)
        (directory / 'arm.log').write_text(summarize(call), encoding='utf-8')
        (directory / 'provenance.json').write_text(json.dumps(dict(
            plan, directory=str(directory), started_utc=datetime.now(timezone.utc).isoformat())), encoding='utf-8')
        return 0

    monkeypatch.setattr(arm, 'fly', fly)
    onboarding.winlink([mode, 'W1AAA', '--band', '40', '--csv', str(csv), '--execute',
                        '--to', 'operator@example.net', '--subject', 'Radio test', '--body', 'Hello'])
    said = capsys.readouterr().out
    assert "can't arrive twice" in said
    line = next(line for line in said.splitlines() if line.startswith('  hfmodem wl mail'))
    words = shlex.split(line)
    assert words[:8] == ['hfmodem', 'wl', 'mail', mode, 'W1AAA', '--band', '40', '--send'] and len(words) == 9

    onboarding.winlink([*words[3:], '--execute'])
    assert offered[0] == offered[1]
    assert 'resends' not in capsys.readouterr().out
