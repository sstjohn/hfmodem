# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Operator station planning and native message exchanges, without hardware."""
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("fake_claim")

from . import hflink
from hfmodem.bateleur.ale import words as W
from hfmodem.bateleur.ale.controller import Config, Controller, Event
from hfmodem.bateleur.ale.host import AleHost
from hfmodem.bateleur.ale.modem import AleModem
from hfmodem.bateleur.selcall import fsk
from hfmodem.bateleur.selcall.host import SelcallHost
from hfmodem.bateleur.selcall.modem import SelcallModem
from hfmodem.core import levels, volume
from hfmodem.core.cat import RigctldCat, YaesuCat


@pytest.fixture
def source(tmp_path):
    path = tmp_path / 'station.toml'
    path.write_text('''schema = 1
[station]
mycall = "W9SSJ"
control = "local"
regulatory = "part97"
licence = "extra"
transmit = false
[rig]
model = "ft891"
centre_hz = 7101500
power_w = 100
[rig.ptt]
port = "/fake/ptt"
[audio]
input = "fake input"
output = "fake output"
capture_dir = "/fake/captures"
[protocols.vara]
enabled = true
host = "vara"
cmd_port = 8300
data_port = 8301
''')
    return path


def args(source, *words, family='hflink'):
    return hflink.parser(family).parse_args(['station', '--config', str(source), *words, '--dry-run'])


@pytest.fixture(params=[
    ('ft891', 'tx_drive = 0.42', 0.42, 'station-toml'),
    ('ft891', '', levels.TX_DRIVE, 'provisional-fallback'),
    ('ftdx10', '', levels.TX_DRIVE, 'provisional-fallback'),
    ('ft891', 'tx_level_dbfs = -30\ntx_level_power_w = 100', 'set by output volume at startup', 'volume'),
])
def drive_case(request, source, monkeypatch):
    model, settings, drive, origin = request.param
    table = '[audio.chains.ftdx10_usb]' if model == 'ftdx10' else '[audio]'
    raw = source.read_text().replace('model = "ft891"', f'model = "{model}"')
    source.write_text(raw.replace('[audio]', f'{table}\n{settings}'))
    monkeypatch.setattr(volume, 'output_db', lambda *a, **kw: pytest.fail('dry run read output volume'))
    return drive, origin


def test_dry_run_drive(source, drive_case, capsys):
    drive, origin = drive_case
    assert hflink.run(['station', '--config', str(source), '--freq', '7102', '--no-sound', '--dry-run']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['tx_drive'] == drive
    assert plan['drive_sources'] == {'tx_drive': origin}


def test_plan_is_automatic_and_sounds_only_explicit_pilots(source):
    before = source.read_bytes()
    a = args(source, '--channels', '7102', '10145.5', '14109', '--pilot', '7102')
    cfg, dials = hflink.configuration(a, 'hflink')
    assert cfg.control.value == 'automatic'
    assert not cfg.station.transmit
    assert set(cfg.protocols) == {'ale'}
    assert cfg.protocols['ale'].pilot_channels == [7102000]
    assert dials == [7102000, 10145500, 14109000]
    assert cfg.rig.dial_hz == 7102000
    assert source.read_bytes() == before


def test_dry_run_opens_no_station_or_log(source, monkeypatch, capsys):
    def forbidden(*a, **k):
        pytest.fail('dry run opened a station')
    monkeypatch.setattr(hflink.OperatorStation, 'run', forbidden)
    assert hflink.run(['station', '--config', str(source), '--freq', '7102', '--no-sound', '--dry-run']) == 0
    assert json.loads(capsys.readouterr().out)['sounding'] == 'off'


def test_dry_run_says_once_that_no_licence_class_is_set(source, capsys):
    source.write_text(source.read_text().replace('licence = "extra"\n', ''))
    hflink.config.warn_unlimited.cache_clear()
    hflink.config.load(source)  # The console reads the file before its commands do.
    assert hflink.run(['station', '--config', str(source), '--freq', '7102', '--no-sound', '--dry-run']) == 0
    said = capsys.readouterr()
    assert said.err.count('no emission limits applied') == 1
    assert json.loads(said.out)['regulatory'] == 'unregulated'


def test_execute_does_not_override_transmit_false(source):
    a = args(source, '--freq', '7102', '--no-sound')
    a.execute = True
    with pytest.raises(ValueError, match='transmit=false'):
        hflink.configuration(a, 'hflink')


@pytest.mark.parametrize('words,why', [
    (('--channels', '7102', '7102', '--no-sound'), 'duplicate'),
    (('--freq', '7102', '--pilot', '14109'), 'pilot'),
    (('--freq', '7102.123', '--no-sound'), 'steps'),
    (('--freq', 'nan', '--no-sound'), 'HF USB'),
    (('--channels', '7102', '14109', '--no-sound', '--selcall', '1234'), 'held channel'),
    (('--freq', '7102', '--no-sound', '--acknowledge'), 'own selcall'),
    (('--freq', '7102', '--no-sound', '--summary-seconds', 'nan'), 'finite'),
])
def test_bad_plans_refuse_before_hardware(source, words, why):
    with pytest.raises(ValueError, match=why):
        hflink.configuration(args(source, *words), 'hflink')


def test_selcall_station_keeps_current_dial_if_not_requested(source):
    a = args(source, '--address', '1234', '123456', '--acknowledge', family='selcall')
    cfg, dials = hflink.configuration(a, 'selcall')
    assert dials == []
    assert set(cfg.protocols) == {'selcall'}
    assert cfg.protocols['selcall'].acknowledge
    assert hflink.plan(cfg, dials, a)['dial_khz'] == 'current radio dial'


def test_all_events_logged_but_repeated_heard_and_tunes_quiet():
    journal, screen = io.StringIO(), io.StringIO()
    out = hflink.Output(journal, stream=screen, clock=lambda: 0)
    out.tuned(7102)
    out.line('ale', 'HEARD JOE CHANNEL 7102.0 BER 1 SINAD 10', repeated=True)
    out.line('ale', 'HEARD JOE CHANNEL 7102.0 BER 2 SINAD 11', repeated=True)
    out.line('ale', 'AMD JOE HELLO')
    out.line('ale', 'AMD JOE HELLO')
    out.line('ale', 'TX refused: busy')
    assert len(journal.getvalue().splitlines()) == 6
    assert 'TUNE' not in screen.getvalue()
    assert screen.getvalue().count('HEARD') == 1
    assert screen.getvalue().count('AMD') == 2
    assert 'TX refused: busy' in screen.getvalue()


def test_verbose_shows_every_tune():
    screen = io.StringIO()
    out = hflink.Output(io.StringIO(), stream=screen, verbose=True)
    out.tuned(7102)
    assert 'TUNE 7102 kHz USB' in screen.getvalue()


def test_commands_preserve_native_text_and_refuse_injection():
    assert hflink.command('msg JOE hello there', {'ale'}) == ('ale', 'AMD JOE hello there')
    assert hflink.command('page 5678 hello there', {'selcall'}) == ('selcall', 'PAGE 5678 hello there')
    assert hflink.command('call 5678', {'selcall'}) == ('selcall', 'CALL 5678')
    assert hflink.command('broadcast GPR GPR*W9SSJ*43N104000*087W875000*#*20261208Z023000*AUTOMATED AI STN', {'ale'}) == (
        'ale', 'BROADCAST GPR GPR*W9SSJ*43N104000*087W875000*#*20261208Z023000*AUTOMATED AI STN')
    for text in ('msg JOE hello\nSOUND', 'msg JOE café', 'page 5678 \x1b[0m'):
        with pytest.raises(ValueError, match='printable ASCII'):
            hflink.command(text, {'ale', 'selcall'})
    with pytest.raises(ValueError, match='not enabled'):
        hflink.command('page 5678 hello', {'ale'})


def test_native_amd_and_data_receive_are_printed_and_forwarded():
    modem = AleModem(Config(['SAM'], ['7102.0']), send=lambda a, r: 0)
    host = AleHost(modem, port=0)
    journal, screen = io.StringIO(), io.StringIO()
    observer = hflink.Events(host, 'ale', hflink.Output(journal, stream=screen))
    observer.event(Event('AMD', peer='JOE', channel=0, text='QSY 14109'))
    observer.event(Event('DTM', peer='JOE', channel=0, data='longer native message'))
    assert 'AMD JOE QSY 14109' in screen.getvalue()
    assert 'DTM JOE longer native message' in screen.getvalue()
    assert len(host.log) == 2


def test_console_page_crosses_audio_and_ack_returns(monkeypatch, source):
    wire = []
    def sender(which):
        def send(audio, rate):
            wire.append((which, audio))
            return 0
        return send
    a = SelcallModem('1234', send=sender('a'), card_rate=fsk.FS, dots_s=0.5)
    b = SelcallModem('5678', send=sender('b'), card_rate=fsk.FS, dots_s=0.5, acknowledge=True)
    ah, bh = SelcallHost(a, port=0), SelcallHost(b, port=0)
    journal, screen = io.StringIO(), io.StringIO()
    out = hflink.Output(journal, stream=screen)
    a.observer, b.observer = hflink.Events(ah, 'selcall', out), hflink.Events(bh, 'selcall', out)
    options = args(source, '--address', '1234', family='selcall')
    cfg, dials = hflink.configuration(options, 'selcall')
    operator = hflink.OperatorStation(cfg, output=out, args=options, dials=dials)
    operator.hosts = {'selcall': SimpleNamespace(server=ah)}
    a.start()
    try:
        monkeypatch.setattr(hflink.sys, 'stdin', io.StringIO('page 5678 hello from console\nquit\n'))
        operator.inputs()
    finally:
        a.stop()
    def deliver(to):
        queued = list(wire)
        wire.clear()
        for _, audio in queued:
            x = np.r_[np.zeros(4000), audio, np.zeros(8000)]
            for i in range(0, len(x), 4000):
                to._audio(10000 + i, x[i:i + 4000])
    deliver(b)
    assert 'TEXT HELLO FROM CONSOLE' in screen.getvalue()
    assert wire and wire[0][0] == 'b'
    deliver(a)
    assert 'CALL ACK FROM 5678 TO 1234 MINE' in screen.getvalue()


def test_protocol_message_limits_are_reported_not_truncated(source, monkeypatch):
    m = SelcallModem('1234', send=lambda a, r: pytest.fail('invalid page transmitted'))
    host = SelcallHost(m, port=0)
    m.start()
    try:
        assert host.command('PAGE 5678 ' + 'A' * 33).startswith('ERR ')
    finally:
        m.stop()
    with pytest.raises(ValueError, match='90 characters'):
        W.amd_words('A' * 91)


def test_held_channel_cannot_be_changed_by_calls_or_sounding():
    tuned = []
    ctl = Controller(Config(['SAM'], ['A', 'B'], scanning=True, sound_s=60, listen_s=0),
                     tune=lambda ch: tuned.append(ch) or True, send=lambda w: len(w) * 0.392)
    ctl.stay(1, 0)
    tuned.clear()
    ctl.call('JOE', 1)
    assert ctl._call_plan == []  # selected channel already consumed
    assert ctl.channel == 1
    ctl._set_state(ctl.AVAILABLE)
    ctl._sound_due = [0, 1000]
    ctl.tick(100)
    assert ctl.channel == 1 and tuned == []
    ctl.cfg.scanning = True
    ctl.tick(101)
    assert ctl.channel == 0 and tuned == [0]


def test_bad_retune_and_linked_channel_change_refuse():
    ctl = Controller(Config(['SAM'], ['A', 'B']), tune=lambda ch: ch == 0, send=lambda w: 1.0)
    with pytest.raises(RuntimeError, match='could not tune'):
        ctl.stay(1, 0)
    ctl._set_state(ctl.LINKED)
    with pytest.raises(RuntimeError, match='hang up a link'):
        ctl.stay(0, 0)


class Serial(YaesuCat):
    """The Yaesu driver over a radio that only answers reads."""
    def __init__(self, mode):
        super().__init__('/fake/cat')
        self.replies = {'MD0': f'MD0{mode};'}

    def exchange(self, command, prefix=None, **_):
        assert command == prefix + ';'
        return self.replies[prefix]


class Daemon(RigctldCat):
    def __init__(self, mode):
        super().__init__()
        self.reading = mode

    def command(self, line, **_):
        assert line == 'm'
        return f'get_mode:\nMode: {self.reading}\nPassband: 3000\nRPRT 0'


@pytest.mark.parametrize('driver,usb,lsb', ((Serial, 'C', '1'), (Serial, '2', '8'), (Daemon, 'PKTUSB', 'LSB')))
@pytest.mark.parametrize('family', ('hflink', 'selcall'))
def test_operator_checks_usb_before_tuning_with_any_cat(source, monkeypatch, driver, usb, lsb, family):
    words = (('--freq', '7102', '--no-sound') if family == 'hflink'
             else ('--freq', '7102', '--address', '1234'))
    a = args(source, *words, family=family)
    cfg, dials = hflink.configuration(a, family)
    calls = []
    screen = io.StringIO()
    op = hflink.OperatorStation(cfg, output=hflink.Output(io.StringIO(), stream=screen), args=a, dials=dials)
    def rig(mode):
        return SimpleNamespace(cat=driver(mode), tune=lambda hz: calls.append(('tune', hz)),
                               close=lambda: calls.append('close'))
    monkeypatch.setattr(hflink.Station, 'open_rig', lambda self, **kw: setattr(self, 'rig', rig(self.mode)))
    op.mode = usb
    op.open_rig()
    assert calls == [('tune', 7103500)]
    assert 'USB; filter unchanged' in screen.getvalue()
    op.mode = lsb
    with pytest.raises(hflink.RigError, match='Set USB'):
        op.open_rig()
    assert calls[1:] == ['close']


def test_a_radio_that_cannot_report_its_mode_is_warned_about(source, monkeypatch):
    a = args(source, '--address', '1234', family='selcall')
    cfg, dials = hflink.configuration(a, 'selcall')
    screen = io.StringIO()
    op = hflink.OperatorStation(cfg, output=hflink.Output(io.StringIO(), stream=screen), args=a, dials=dials)
    def silent():
        raise hflink.RigError('no reply')
    monkeypatch.setattr(hflink.Station, 'open_rig', lambda self, **kw: setattr(
        self, 'rig', SimpleNamespace(cat=SimpleNamespace(mode_name=silent))))
    op.open_rig()
    assert 'mode not read (no reply); USB unverified' in screen.getvalue()


def test_ready_failure_still_shuts_down_station(source, monkeypatch):
    from hfmodem.station import hosts
    a = args(source, '--freq', '7102', '--no-sound')
    cfg, _ = hflink.configuration(a, 'hflink')
    s = hflink.Station(cfg)
    closed = []
    monkeypatch.setattr(s, '_install_signals', lambda: None)
    monkeypatch.setattr(s, 'open_audio', lambda: setattr(s, 'audio', SimpleNamespace(lat=0)))
    monkeypatch.setattr(s, 'open_rig', lambda: None)
    monkeypatch.setattr(s, 'build_lanes', lambda: {})
    monkeypatch.setattr(s, 'shutdown', lambda: closed.append(True))
    monkeypatch.setattr(hosts, 'build', lambda *a, **k: {})
    def failed(station):
        assert station.audio is not None
        raise ValueError('failed operator setup')
    with pytest.raises(ValueError, match='operator setup'):
        s.run(on_ready=failed)
    assert closed == [True]


def test_console_native_amd_round_trip_over_simulated_audio():
    from hfmodem.tests.bateleur.ale import ether as E
    eth = E.Ether(snr_db=15, seed=1)
    a = eth.add(Config(['SAM'], ['7102.0'], scanning=False, listen_s=0))
    b = eth.add(Config(['JOE'], ['7102.0'], scanning=False, listen_s=0))
    eth.run(1)
    modem = SimpleNamespace(ctl=a.ctl, now=eth.now, post=lambda fn: fn())
    host = AleHost(modem, port=0)
    protocol, native = hflink.command('msg JOE hello from console', {'ale'})
    assert protocol == 'ale' and host.command(native) == 'OK AMD JOE'
    eth.run(20, until=lambda: a.ctl.state == b.ctl.state == 'linked')
    assert ('SAM', 'HELLO FROM CONSOLE') in b.ctl.amd_log
    b.ctl.call('SAM', eth.now, amd='reply from peer')
    eth.run(15, until=lambda: bool(a.ctl.amd_log))
    journal, screen = io.StringIO(), io.StringIO()
    observer = hflink.Events(host, 'ale', hflink.Output(journal, stream=screen))
    for event in a.ctl.events:
        observer.event(event)
    assert 'AMD JOE REPLY FROM PEER' in screen.getvalue()


def test_ready_attaches_ui_and_transmit_observation(source, monkeypatch):
    a = args(source, '--freq', '7102', '--no-sound')
    cfg, dials = hflink.configuration(a, 'hflink')
    journal, screen = io.StringIO(), io.StringIO()
    out = hflink.Output(journal, stream=screen)
    op = hflink.OperatorStation(cfg, output=out, args=a, dials=dials)
    modem = AleModem(Config(['SAM'], ['7102.0'], scanning=False), send=lambda a, r: 0,
                     tune=lambda ch: 0)
    host = AleHost(modem, port=0)
    op.lanes = {'ale': SimpleNamespace(modem=modem)}
    op.hosts = {'ale': SimpleNamespace(server=host)}
    monkeypatch.setattr(hflink.sys, 'stdin', io.StringIO('sound\nquit\n'))
    modem.start()
    try:
        op.ready(op)
        # Join the real input worker, not a wall-clock sleep.
        worker = op.operator_thread
        worker.join(timeout=5)
        assert not worker.is_alive()
        modem._tune_radio(0)
    finally:
        modem.stop()
    text = screen.getvalue()
    assert 'TX start' in text and 'TX complete' in text
    assert 'SOUNDED CHANNEL 7102.0' in text
    assert 'Stopping station' in text
    assert out.tunes == 1


@pytest.fixture
def foreground(source, tmp_path, monkeypatch):
    import console
    from hfmodem.station import process
    from . import launch, sitor

    for key in ('CAT_PORT', 'PTT_PORT', 'RIGCTLD_PORT'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('RIGCTLD_BIND', '127.0.0.1')
    source.write_text(source.read_text().replace('transmit = false', 'transmit = true')
                      .replace('model = "ft891"', '''model = "ftdx10"
cat = "rigctld"
port = 14533
cat_rts = "high"
cat_dtr = "low"''')
                      .replace('[rig.ptt]', '''[rig.profiles.ftdx10]
cat_port = "fake-cat"
[rig.ptt]''').replace('[audio]', '[audio.chains.ftdx10_usb]\ntx_drive = 0.4'))
    events = []
    child = SimpleNamespace(stdin=None, stdout=None, stderr=None, alive=lambda: 'stop' not in events,
                            terminate=lambda: events.append('stop'), wait_gone=lambda timeout: True)
    def spawn(argv, **options):
        assert options == dict(claim_fd=hflink.claim._local.held, long_lived=True, device='fake-cat', owned=True)
        assert argv == ['rigctld', '-P', 'NONE', '-m', '1042', '-r', 'fake-cat', '-s', '38400',
                        '--set-conf=ptt_type=None', '--set-conf=serial_handshake=None,rts_state=ON,dtr_state=OFF',
                        '-T', '127.0.0.1', '-t', '14533']
        events.append('spawn')
        return child

    line = SimpleNamespace(open=lambda: None, release=lambda: events.append('unkey'), released_low=True)
    driver = Daemon('USB')
    driver.open = lambda: events.append('open')
    driver.keying_line = lambda: line

    def run(family='ale', *extra):
        options = {'selcall': ['--address', '1234'], 'sitor-a': ['--address', '32610']}
        return console.run([family, 'station', '--config', str(source), '--freq', '14109',
                            *options.get(family, ['--no-sound']), '--log-dir', str(tmp_path / 'logs'),
                            '--execute', *extra])

    monkeypatch.setattr(hflink.generic_cat, '_listening', lambda host, port: False)
    monkeypatch.setattr(launch.Launcher, 'stop_daemons', lambda self: None)
    monkeypatch.setattr(launch.Launcher, 'tcp', lambda self, *a: 'ptt_type=None\n')
    monkeypatch.setattr(launch.hamlib, 'rigctld_path', lambda: 'rigctld')
    monkeypatch.setattr(launch, 'spawn_native', spawn)
    monkeypatch.setattr(process, 'cat_driver', lambda cfg: driver)
    monkeypatch.setattr(process.keying, 'line', lambda cfg: line)
    monkeypatch.setattr(process.Rig, 'arm', lambda self, **kw: 'ready')
    monkeypatch.setattr(process.Rig, 'tune', lambda self, hz: events.append(hz))
    monkeypatch.setattr(hflink.Station, '_start', lambda self: self.open_rig())
    monkeypatch.setattr(hflink.Station, '_report_unsealed', lambda self: None)
    monkeypatch.setattr(hflink.Station, 'fatal_shutdown', lambda self, why: pytest.fail(why))
    for operator in (hflink.OperatorStation, sitor.Operator):
        monkeypatch.setattr(operator, 'ready', lambda self, _: self.read_commands())
    monkeypatch.setattr(hflink.sys, 'stdin', io.StringIO('quit\n'))
    return run, events


@pytest.mark.parametrize('family', ['ale', 'hflink', 'selcall', 'sitor-a'])
def test_foreground_station_uses_its_radio_and_claim(foreground, family):
    run, events = foreground
    assert run(family) == 0
    assert events == ['spawn', 'open', 14110500, 'unkey', 'stop']


def test_foreground_rig_override_also_selects_the_launcher(foreground, monkeypatch):
    import os
    run, events = foreground
    monkeypatch.setenv('HFMODEM_RIG', 'ft891')
    previous = os.environ['HFMODEM_STATION']
    assert run('ale', '--rig', 'ftdx10') == 0
    assert events == ['spawn', 'open', 14110500, 'unkey', 'stop']
    assert os.environ['HFMODEM_STATION'] == previous and os.environ['HFMODEM_RIG'] == 'ft891'


@pytest.mark.parametrize('ending', ['eof', 'SIGINT', 'SIGHUP', 'crash'])
def test_foreground_station_shutdown(foreground, monkeypatch, ending):
    import signal
    run, events = foreground
    def end(self, _):
        if ending == 'crash':
            raise LookupError('operator failed')
        self._signal(getattr(signal, ending), None)
    if ending == 'eof':
        monkeypatch.setattr(hflink.sys, 'stdin', io.StringIO())
        assert run() == 0
    else:
        if ending == 'SIGHUP' and not hasattr(signal, ending):
            pytest.skip('no SIGHUP')
        monkeypatch.setattr(hflink.OperatorStation, 'ready', end)
        if ending == 'crash':
            with pytest.raises(LookupError, match='operator failed'):
                run()
        else:
            assert run() == 128 + getattr(signal, ending)
    assert events == ['spawn', 'open', 14110500, 'unkey', 'stop']


def test_foreground_station_leaves_an_existing_daemon_running(foreground, monkeypatch):
    run, events = foreground
    monkeypatch.setattr(hflink.generic_cat, '_listening', lambda host, port: (host, port) == ('127.0.0.1', 14533))
    assert run() == 0
    assert events == ['open', 14110500, 'unkey']


def test_foreground_station_stops_if_the_terminal_disappears(foreground, monkeypatch):
    run, events = foreground
    def lost():
        raise OSError('terminal disconnected')
    monkeypatch.setattr(hflink.sys.stdin, 'readline', lost)
    assert run() == 0
    assert events == ['spawn', 'open', 14110500, 'unkey', 'stop']


@pytest.mark.parametrize('family', ['ale', 'sitor-a'])
def test_foreground_replay_needs_no_radio(foreground, monkeypatch, family):
    run, events = foreground
    monkeypatch.setattr(hflink, 'recording', lambda audio: 'replay.wav')
    def replay(self):
        self.replay = object()
        self.rig = SimpleNamespace(cat=None, close=lambda: events.append('closed'))
    monkeypatch.setattr(hflink.ServiceStation, 'open_rig', replay)
    assert run(family) == 0
    assert events == ['closed']


@pytest.mark.parametrize('setting', ['cat = "yaesu"', 'cat = "rigctld"\nhost = "radio.example"'])
def test_foreground_station_needs_no_local_daemon(foreground, source, setting):
    run, events = foreground
    source.write_text(source.read_text().replace('cat = "rigctld"', setting))
    assert run() == 0
    assert events == ['open', 14110500, 'unkey']


def test_foreground_station_leaves_cat_keying_to_the_driver(foreground, source):
    run, events = foreground
    source.write_text(source.read_text().replace('ftdx10_usb', 'generic').replace('ftdx10', 'generic')
                      .replace('cat_port =', 'model = 1042\ncat_port =')
                      .replace('port = "/fake/ptt"', 'backend = "cat"'))
    assert run() == 0
    assert events == ['open', 14110500, 'unkey']


def test_foreground_station_cannot_tune_a_manual_radio(foreground, source, capsys):
    run, events = foreground
    source.write_text(source.read_text().replace('ftdx10_usb', 'generic').replace('ftdx10', 'generic')
                      .replace('cat = "rigctld"', 'cat = "none"').replace('cat_port = "fake-cat"', '')
                      .replace('[rig.ptt]', '[rig.ptt]\nbackend = "rts"')
                      .replace('cat_rts = "high"\ncat_dtr = "low"', ''))
    assert run() == 2
    assert 'needs CAT to read the dial' in capsys.readouterr().err
    assert not events


@pytest.mark.parametrize('failure', ['daemon', 'radio'])
def test_foreground_station_reports_open_failure_and_stops_its_daemon(foreground, failure, monkeypatch, capsys):
    from . import launch
    run, events = foreground
    if failure == 'daemon':
        def fail(self, *args):
            raise launch.Failure('Cannot open fake-cat.\nMore details')
        monkeypatch.setattr(launch.Launcher, 'tcp', fail)
    else:
        def fail(self):
            raise hflink.RigError('Cannot open fake-cat. Start rigctld first. It owns the CAT port.')
        monkeypatch.setattr(hflink.ServiceStation, 'open_rig', fail)
    assert run() == 2
    assert capsys.readouterr().err.strip() == 'REFUSED: Cannot open fake-cat.'
    assert events == ['spawn', 'stop']


def test_ale_without_an_action_opens_nothing(monkeypatch, capsys):
    monkeypatch.setattr(hflink.claim, 'lease', lambda *a, **kw: pytest.fail('claimed radio'))
    with pytest.raises(SystemExit) as error:
        hflink.run(['station', '--freq', '14109', '--no-sound'], family='ale')
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert '--dry-run' in message and '--execute' in message and 'rigctld' not in message


def test_station_claims_the_shared_hardware_claim():
    from . import modes

    mode = modes.resolve('pactor')
    with hflink.claimed():
        assert hflink.claim.hardware.inherited(hflink.claim._local.held).offset() > 0
        with pytest.raises(hflink.claim.hardware.ClaimBusy):
            hflink.claim.hardware.acquire('console', 'pactor')
    with hflink.claim.lease(mode):
        pass


@pytest.fixture
def gateway_file(source, monkeypatch, tmp_path):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    source.write_text(source.read_text().replace('enabled = true', 'enabled = false').replace(
        '[station]', '[station]\nmail_dir = "outbox"\nmail_system = "wl"') + '''
[protocols.ale]
channels = [7102000, 10145500, 14109000]
base = true
[protocols.ale.options]
working = [14105000]
scan_minutes = [0,1,2,20,21,22,40,41,42]
peers = ["N0ABC"]
[protocols.aether]
enabled = true
host = "vara"
bandwidth = "500"
[protocols.ion]
enabled = true
host = "vara"
bandwidth = "2450"
''')
    return source


def test_gateway_preview_and_limits(gateway_file, tmp_path, capsys):
    argv = ['gateway', '--config', str(gateway_file)]
    assert hflink.run(argv + ['--dry-run', '--reach', 'n0abc'], family='ale') == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['offers'] == ['MAIL WL XXXXXX 14105000 ION/2450 AETHER/500 HEARD?']
    assert plan['sound_seconds_per_hour'] == pytest.approx(51.744)
    assert list(plan['due_seconds_utc_hour'].values()) == [118, 1318, 2518]
    assert plan['control'] == 'automatic' and plan['reach'] == 'N0ABC'
    assert hflink.run(argv + ['--heard']) == 0 and not (tmp_path / 'data').exists()
    with pytest.raises(ValueError, match='transmit=false'):
        hflink.run(argv + ['--execute'])
    original = gateway_file.read_text()
    for before, after in [('14105000', '14074000'), ('7102000', '7104000'), ('"500"', '"501"'),
                          ('0,1,2', '0,0,2'), ('N0ABC', 'A?'), ('base = true', 'lp_level = 1')]:
        gateway_file.write_text(original.replace(before, after))
        with pytest.raises(ValueError):
            hflink.run(argv + ['--dry-run'])


class MailModem:
    active = hearing = False

    def __init__(self, mode='aether'):
        from hfmodem.station.listener import Host
        self.mode = mode
        self.commands, self.events, self.data = [], [], []
        self.hosts = {mode: Host(self.command, self.receive, write=self.transmit)}
        self._armed_calls = {}
        self.listening = self.stopped = False
        self.expected = None

    def receive(self):
        events, self.events = self.events, []
        return events

    def command(self, line):
        self.commands.append(line)
        if line.startswith('CONNECT '):
            self.connect(*line.split()[1:])
        if line == 'ABORT':
            self.stopped = True

    def accepted_width(self, mode, width):
        self.width = width

    def _ended(self, mode, line):
        self.width = None

    def _retuned(self):
        pass

    def _listening(self, mode, on):
        self.listening = on

    def connect(self, src, dst):
        self.events.append(('line', f'CONNECTED {src} {dst} 500'))

    def transmit(self, blob):
        self.data.append(blob)
        self.events.append(('line', 'BUFFER 0'))

    def end(self, mode):
        self.disconnected = True


@pytest.mark.parametrize('service', ['WL', 'RP'])
def test_gateway_connected_mail_both_directions(service, gateway_file, tmp_path, monkeypatch):
    from hfmodem.winlink import compose
    from . import ale_gateway as ag
    ends = []
    for name, call, far, calling in [('facundo', 'KK4ODA', 'N0CALL', True), ('ana', 'N0CALL', 'KK4ODA', False)]:
        root = tmp_path / name
        monkeypatch.setenv('HFMODEM_DATA_DIR', str(root))
        root.mkdir()
        path = root / 'station.toml'
        path.write_text(gateway_file.read_text().replace('W9SSJ', call).replace('"wl"', f'"{service.lower()}"'))
        plan = ag.Plan(hflink.parser().parse_args(['gateway', '--config', str(path), '--dry-run']))
        plan.folder.mkdir(parents=True)
        if service == 'RP':
            from hfmodem.tests.radiopost.vectors import station
            from hfmodem.mailroom import doors as session
            from hfmodem.mailroom.room import Room
            from functools import partial
            outgoing = ('facundo-direct',) if calling else ('ana-to-facundo',)
            station(root / 'radiopost', name, now=1794249600, outgoing=outgoing).close()
            (root / 'radiopost' / f'{name}.db').rename(root / 'radiopost/station.db')
            store = Room.open(root / 'mailroom/room.db', clock=lambda: 1794249600)
            monkeypatch.setattr(ag.radiopost, 'store', lambda: store)
            monkeypatch.setattr(session, 'Caller' if calling else 'Answerer',
                                partial(session.Caller if calling else session.Answerer, clock=lambda: 1794249600))
        else:
            outbox = root / 'outbox'
            outbox.mkdir()
            (outbox / 'mail.b2f').write_bytes(compose(call, far, 'test', 'hello').render())
        box = ag.Mail(plan)
        modem = MailModem()
        ends.append(ag.Contact(box, modem, ag.Move(far, 14105000, 'aether', 500, calling, service), 0))
        if not calling:
            assert modem.listening
            modem.connect(far, call)
    for i in range(100):
        for contact in ends:
            assert contact.poll(i / 10) is None
            other = ends[1 - ends.index(contact)]
            while contact.listener.data:
                other.listener.events.append(('data', contact.listener.data.pop(0)))
            if service == 'WL':
                contact.call.client.wait_saved()
        if ends[0].closing and not ends[1].listener.events:
            break
    for contact in ends:
        contact.listener.events.append(('line', 'DISCONNECTED'))
        assert contact.poll(20) == 'link closed'
        contact.close()
        box = contact.box
        if service == 'RP':
            assert len(box.store.inbox()) == 1
            waiting = [to for item in box.store.queued() for to in item.waiting_for]
            assert waiting == (['maria@example.com'] if contact.move.calling else [])
            box.store.close()
        else:
            assert len(contact.call.client.session.inbox) == 1
            assert not ag.mail.queued(box.plan.path)


def test_gateway_defers_scan_for_caller_and_returns_after_busy_work(gateway_file, monkeypatch, tmp_path):
    from . import ale_gateway as ag
    plan = ag.Plan(hflink.parser().parse_args(['gateway', '--config', str(gateway_file), '--dry-run']))
    modem, lane, roam = scanner(plan, tmp_path)
    monkeypatch.setattr(lane, '_dial', lambda dial: 0)
    monkeypatch.setattr(ag.time, 'time', lambda: utc)
    monkeypatch.setattr(ag.time, 'monotonic', lambda: now)
    utc, now = 600, 0
    assert not lane.tick(roam)
    modem.hearing = True
    utc, now = 1200, 1
    assert not lane.tick(roam) and not lane.scanning
    modem.hearing, modem.active = False, True
    assert not lane.tick(roam) and not lane.scanning
    modem.active = False
    assert lane.tick(roam)
    lane.step(utc, now)
    assert lane.scanning and modem.away
    messages = []
    lane.gateway.say = messages.append
    result = lane.gateway.reach('N0ABC')
    lane.gateway.move = ag.Move('N0ABC', 14105000, 'aether', 500, True, 'WL')
    lane.step(1203, 4)
    lane.tick(roam)
    assert not lane.scanning and lane.listening
    lane.samples.append(SimpleNamespace(at=0, samples=np.zeros(9 * ag.CARD_RATE_HZ), faults=[]))
    modem.station.audio.sample_now = lambda: 9 * ag.CARD_RATE_HZ
    now = 10
    lane.tick(roam)
    assert 'working channel busy' in messages[-1]
    assert not result.done() and lane.gateway.round == 1
    assert lane.gateway.work_index == 0 and not lane.contact
    assert lane.phase == 'return'
    now = 12
    lane.tick(roam)
    lane.step(1211, 12)
    assert lane.scanning and not lane.contact


def scanner(plan, tmp_path, office=None):
    from . import ale_gateway as ag
    modem = MailModem()
    modem.station = SimpleNamespace(cfg=plan.cfg, lanes={'aether': modem},
        audio=SimpleNamespace(sample_now=lambda: 0), rig=SimpleNamespace(dial=lambda: 14105000),
        arbiter=SimpleNamespace(contact_protocol=None, park=lambda name: None, unpark=lambda name: None))
    def suspend(busy):
        modem.away = not modem.hearing and not modem.active
        return modem.away
    modem.suspend = suspend
    modem.dial_hz = 14105000
    lane = ag.GatewayLane(modem, ag.Mail(plan, office), ag.History(tmp_path / 'db'))
    roam = SimpleNamespace(prober=None, runtimes=SimpleNamespace(record=lambda: None))
    return modem, lane, roam


def test_gateway_full_offer_and_saved_reports(gateway_file, capsys):
    from . import ale_gateway as ag
    gateway_file.write_text(gateway_file.read_text().replace('bandwidth = "500"', 'bandwidth = "2300"') + '''
[protocols.data2g]
enabled = true
host = "vara"
bandwidth = "2300"
''')
    argv = ['gateway', '--config', str(gateway_file)]
    plan = ag.Plan(hflink.parser().parse_args(argv + ['--dry-run']))
    text, = plan.preview(None)['offers']
    assert len(text) == 90 and len(W.amd_words(text)) == 30
    plan.folder.mkdir(parents=True)
    book = ag.History(plan.folder / 'heard.db')
    book.note('N0ABC', 7102000, dict(sinad=20, ber=5), worked=True)
    book.hints('W1ABC', 'N0ABC/60/8')
    assert hflink.run(argv + ['--heard', 'N0ABC']) == 0
    assert 'quality 65 linked\nN0ABC via W1ABC quality 60' in capsys.readouterr().out


def test_gateway_two_radios_share_queue_and_exclude_duplicate_visit(gateway_file):
    from hfmodem.bbs.store import OwnershipError
    from hfmodem.winlink import compose
    from . import ale_gateway as ag
    plan = ag.Plan(hflink.parser().parse_args(['gateway', '--config', str(gateway_file), '--dry-run']))
    plan.folder.mkdir(parents=True)
    first, other = ag.Mail(plan), ag.Mail(plan)
    outbox = gateway_file.parent / 'outbox'
    outbox.mkdir()
    message = compose('W9SSJ', 'N0ABC', 'test', 'hello')
    (outbox / 'mail.b2f').write_bytes(message.render())
    assert first.waiting('N0ABC', 'WL') == other.waiting('N0ABC', 'WL') == {message.mid}
    move = ag.Move('N0ABC', 14105000, 'aether', 500, True, 'WL')
    a, b = [ag.Contact(box, MailModem(), move, 0) for box in (first, other)]
    try:
        assert a.poll(1) is None
        with pytest.raises(OwnershipError):
            b.poll(1)
    finally:
        a.close()
        b.close()
    assert other.waiting('N0ABC', 'WL') == {message.mid}


def test_gateway_clear_channel_then_failed_connect_resumes_scan(gateway_file, monkeypatch, tmp_path):
    from . import ale_gateway as ag
    plan = ag.Plan(hflink.parser().parse_args(['gateway', '--config', str(gateway_file), '--dry-run']))
    modem, lane, roam = scanner(plan, tmp_path)
    modem.station.audio.sample_now = lambda: now * ag.CARD_RATE_HZ
    monkeypatch.setattr(ag.time, 'monotonic', lambda: now)
    monkeypatch.setattr(ag.time, 'time', lambda: now)
    lane.phase = 'work'
    dials, checks = [], []
    monkeypatch.setattr(lane, '_dial', lambda dial: dials.append(dial) or 0)
    monkeypatch.setattr(ag.busy, 'is_busy', lambda x, rate, band: (checks.append((len(x), rate, band)), None))
    monkeypatch.setattr(modem, 'connect', lambda src, dst: None)
    messages = []
    lane.gateway.say = messages.append
    result = lane.gateway.reach('N0ABC')
    lane.gateway.move = ag.Move('N0ABC', 14105000, 'aether', 500, True, 'WL')
    now = 0
    lane.tick(roam)
    assert not lane.contact and not checks
    for now in (5, 8):
        lane.tick(roam)
        assert not lane.contact and not checks
    now = 9
    lane.samples.append(SimpleNamespace(at=0, samples=np.ones(now * ag.CARD_RATE_HZ), faults=[]))
    lane.tick(roam)
    assert lane.contact and checks == [(144000, 48000, (1125, 1875))]
    now = 100
    lane.tick(roam)
    assert 'mail link timed out' in messages[-1]
    assert not result.done() and lane.gateway.round == 1
    assert lane.gateway.target == 'N0ABC' and lane.phase == 'return'
    now = 102
    lane.tick(roam)
    lane.step(102, 102)
    assert lane.scanning and modem.stopped and dials == [14105000, 7102000]


def gateway_plan(path, *words):
    from .ale_gateway import Plan
    return Plan(hflink.parser().parse_args(['gateway', '--config', str(path), '--dry-run', *words]))


def test_mail_has_no_implicit_choice(gateway_file):
    source = gateway_file.read_text().replace('mail_system = "wl"', '')
    gateway_file.write_text(source)
    with pytest.raises(ValueError, match='mail_system'):
        gateway_plan(gateway_file)
    gateway_file.write_text(source.replace('[station]', '[station]\nmail_system = "rp"'))
    assert gateway_plan(gateway_file).services == ('RP',)
    gateway_file.write_text(source.replace('working =', 'mail = ["RP", "WL"]\nworking ='))
    with pytest.raises(ValueError, match='--mail'):
        gateway_plan(gateway_file, '--reach', 'N0ABC')
    assert gateway_plan(gateway_file, '--reach', 'N0ABC', '--mail', 'wl').service == 'WL'


def test_dual_queues_have_independent_visits(gateway_file, monkeypatch, tmp_path):
    from . import ale_gateway as ag
    gateway_file.write_text(gateway_file.read_text().replace('working =', 'mail = ["WL", "RP"]\nworking ='))
    plan = gateway_plan(gateway_file)
    store = SimpleNamespace(credential=True, accounts=lambda peer: ['a'], queued=lambda addr: [SimpleNamespace(id='M')])
    monkeypatch.setattr(ag.radiopost, 'store', lambda: store)
    monkeypatch.setattr(ag.mail, 'prepare_p2p', lambda *a, **kw: ([SimpleNamespace(mid='M')], None))
    _, lane, _ = scanner(plan, tmp_path)
    for now, service in [(0, 'WL'), (30, 'RP')]:
        lane._queue(now)
        assert lane.gateway.target == 'N0ABC' and lane.gateway.outbound == service
        assert lane.box.accepts(service)
        lane.gateway._finish('no link')
    lane._queue(60)
    assert not lane.gateway.target


def test_dedicated_gateway_limits_connected_mail(gateway_file, capsys):
    argv = ['gateway', '--config', str(gateway_file), '--answer-bw', '500', '--dry-run']
    assert hflink.run(argv, family='ale') == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['answer_bw'] == 500
    assert plan['skipped'] == ['Ion HF needs 2450 Hz. It will not start.']
    assert plan['offers'] == ['MAIL WL XXXXXX 14105000 AETHER/500 HEARD?']


def test_answer_limit_preserves_a_lower_pactor_level():
    from hfmodem.core.config import ProtocolConfig
    from .ale_gateway import widths
    protocol = ProtocolConfig(options={'mylevel': 2})
    assert list(widths('pactor', protocol, 2750)) == [(500, 'pactor')]


def test_listener_handover_offers_only_widths_it_can_answer(gateway_file):
    from . import ale_gateway
    args = SimpleNamespace(answer_bw=500)
    plan = ale_gateway.Plan.listener(gateway_file, ['aether', 'ion'], args)
    assert plan.allowed(14105000) == ['AETHER/500']


def test_sabir_handover_respects_the_listener_and_command_limits(gateway_file):
    from .ale_gateway import Plan
    with gateway_file.open('a') as settings:
        settings.write('\n[listener]\nanswer_bw = 1500\n'
                       '[protocols.sabir]\nenabled = true\nhost = "hostapi"\nbandwidth = "2750"\n')
    assert Plan.listener(gateway_file, ['sabir'], SimpleNamespace()).allowed(14105000) == [
        'SABIR/1500', 'SABIR/500']
    plan = gateway_plan(gateway_file, '--answer-bw', '500')
    assert [pair for pair in plan.allowed(14105000) if pair.startswith('SABIR/')] == ['SABIR/500']


def test_all_modes_and_quality(gateway_file):
    from . import ale_gateway as ag
    from hfmodem.bateleur.ale.gateway import OFFER, expand
    source = gateway_file.read_text().replace('enabled = false', 'enabled = true\nbandwidth = "2750"')
    for mode, host, width in [('ardop', 'ardop', 2400), ('mercury', 'mercury', 2750),
                              ('data2g', 'vara', 2300), ('ohf2800', 'vara', 2800), ('modem73', 'vara', 2400), ('pactor', 'ptc', 2500),
                              ('rpr', 'kiss', 500), ('packet', 'kiss', 500), ('sabir', 'hostapi', 2750)]:
        source += f'\n[protocols.{mode}]\nenabled = true\nhost = "{host}"\nbandwidth = "{width}"\n'
    gateway_file.write_text(source)
    plan = gateway_plan(gateway_file)
    choices = plan.allowed(14105000)
    assert {pair.split('/')[0].lower() for pair in choices} == {*ag.MODES, 'burst'}
    assert not plan.allowed(14074000) and 'BURST/2400' in choices
    assert not plan.fits('PACKET/500', 'LONG123', 'WL', True)
    weak, strong = [ag.fastest(choices, dict(sinad=q, ber=1)) for q in (-9, 25)]
    assert weak[0] != strong[0] and set(weak) == set(strong) == set(choices)
    text, = plan.preview(None)['offers']
    assert list(expand(OFFER.fullmatch(text.replace("XXXXXX", "123456"))[4])) == choices and len(text) <= 90
    gateway_file.write_text(source.replace('"2400"', '"500FORCED"', 1))
    assert [v for v in gateway_plan(gateway_file).allowed(14105000)
            if v.startswith(('BURST/', 'ARDOP/'))] == ['ARDOP/500']


@pytest.mark.parametrize('name,hz', [('aether', 500), ('ion', 2450), ('ohf2800', 2800), ('modem73', 2400), ('data2g', 1200), ('vara', 2750),
                                    ('ardop', 200), ('burst', 2400), ('mercury', 2300),
                                    ('packet', 500), ('rpr', 500), ('pactor', 2500), ('sabir', 1500)])
def test_handover_host_commands(name, hz, gateway_file, tmp_path):
    from . import ale_gateway as ag
    from hfmodem.bateleur.ale.controller import Event
    plan = gateway_plan(gateway_file)
    plan.folder.mkdir(parents=True)
    plan.widths = [(hz, name)]
    mode = 'ardop' if name == 'burst' else name
    modem = MailModem(mode)
    modem.station = SimpleNamespace(cfg=plan.cfg)
    lane = ag.GatewayLane(modem, ag.Mail(plan), ag.History(tmp_path / 'history'))
    node = lane.gateway
    choice = f'{name.upper()}/{hz}'
    node.event(Event('AMD', 'N0ABC', text=f'MAIL WL 012345 14105000 UNKNOWN/100 {choice}', in_link_end=W.TIS))
    assert node.pending[1] == f'READY 012345 14105000 {choice}'
    node.pending = None
    node.event(Event('AMD', 'N0ABC', text=f'GO 012345 14105000 {choice}', in_link_end=W.TWAS))
    node.event(Event('LINK_ENDED', 'N0ABC', text='by the far end'))
    contact = ag.Contact(lane.box, modem, node.move, 0)
    assert modem.listening
    if mode == 'ardop':
        assert modem.commands[-1] == ('ARQBW 2400MAX' if name == 'burst' else 'ARQBW 200FORCED')
        modem.events += [('line', 'TARGET W9SSJ'), ('line', f'CONNECTED N0ABC {min(2000, hz)}')]
    else:
        assert ('MYLEVEL 3' if name == 'pactor' else f'BW{hz}MAX{hz}' if name == 'vara'
                else 'MYCALL W9SSJ' if name == 'ion' else f'BW{hz}') in modem.commands
        modem.events.append(('line', f'CONNECTED N0ABC W9SSJ {500 if name == "pactor" else hz}'))
    try:
        assert contact.poll(1) is None and contact.call.connected
        assert modem.data
    finally:
        contact.close()


@pytest.mark.parametrize('name', ['ardop', 'burst', 'packet'])
def test_simulated_mail_handover(name, gateway_file, tmp_path, monkeypatch):
    from hfmodem.ax25.connected import Connection
    from hfmodem.besra.arq.modem import BesraModem
    from hfmodem.besra.host.server import HostServer
    from hfmodem.besra.sim.air import StepAir
    from hfmodem.brubru.host.chat import ChatHost
    from hfmodem.station.listener import Host
    from hfmodem.winlink import compose
    from . import ale_gateway as ag

    air, packets, ends = StepAir(), [], []
    mode = 'ardop' if name == 'burst' else name
    now = 0

    def host(call, modem):
        def emit(kind, payload):
            modem.events.append((kind, payload))
        if mode == 'ardop':
            core = BesraModem(bandwidth=500)
            native = HostServer(core, quiet=True)
            native._send_cmd = lambda line: emit('line', line)
            native._send_data = lambda kind, data: emit('data', bytes(data)) if kind == 'ARQ' else None
            core.start(native, threaded=False)
            air.join(core)
            modem.core = core
            return Host(native._dispatch, modem.receive, write=core.transmit, clear=core.purge_buffer)
        modem.core = Connection(call, lambda frame: packets.append((call, frame)) or True, clock=lambda: now)
        native = ChatHost(modem.core, emit)
        return Host(native.command, modem.receive, write=native.write, room=lambda: native.room)

    for call, peer, calling in [('K7ABC', 'W9SSJ', False), ('W9SSJ', 'K7ABC', True)]:
        root = tmp_path / call
        root.mkdir()
        monkeypatch.setenv('HFMODEM_DATA_DIR', str(root))
        path = root / 'station.toml'
        path.write_text(gateway_file.read_text().replace('W9SSJ', call))
        plan = gateway_plan(path)
        plan.folder.mkdir(parents=True)
        (root / 'outbox').mkdir()
        (root / 'outbox' / 'm.b2f').write_bytes(compose(call, peer, 'test', 'hello').render())
        modem = MailModem(mode)
        modem.hosts[mode] = host(call, modem)
        modem._listening = lambda mode, on, m=modem: m.hosts[mode].command(
            f'LISTEN {str(on).upper()}' if mode == 'ardop' else 'LISTEN ' + ('ON' if on else 'OFF'))
        modem.end = lambda mode, m=modem: m.hosts[mode].command('DISCONNECT')
        move = ag.Move(peer, 14105000, name, 500, calling, 'WL')
        ends.append(ag.Contact(ag.Mail(plan), modem, move, now))
    try:
        for step in range(1500):
            now = (step + 1) / 5
            if mode == 'ardop':
                air.run(max_time=now)
            else:
                for end in ends:
                    end.listener.core.tick()
                    for src, frame in list(packets):
                        if src != end.box.plan.me:
                            packets.remove((src, frame))
                            end.listener.core.on_frame(frame)
            for end in ends:
                if not end.down:
                    assert end.poll(now) in (None, 'link closed')
                if end.call:
                    end.call.client.wait_saved()
            if all(end.down for end in ends):
                break
        for end in ends:
            assert end.call and end.down and end.call.client.session.done
            assert len(end.call.client.session.inbox) == 1
    finally:
        for end in ends:
            end.close()
            if mode == 'ardop':
                end.listener.core.stop()
    assert all(not ag.mail.queued(end.box.plan.path) for end in ends)


def test_ale_requires_proof_for_an_unlisted_plain_call(tmp_path, monkeypatch):
    from hfmodem.tests.radiopost.vectors import station
    from . import ale_gateway as ag
    client = station(tmp_path, 'facundo', now=1794235200)
    monkeypatch.setattr(ag.radiopost, 'store', lambda: client)
    monkeypatch.setattr(ag.radiopost, 'gateways', lambda: [{'call': 'N1CALL-10'}])
    plan = SimpleNamespace(me='KK4ODA', services=['RP'], gateways={'N1CALL': 'RP/10'})
    try:
        box = ag.Mail(plan)
        session, _ = box.exchange(ag.Move('N1CALL', 14105000, 'aether', 500, True, 'RP'), None)
        assert session.direct
    finally:
        client.close()


@pytest.mark.parametrize('offer', ['RP', 'RP/0', 'RP/10'])
def test_office_handover_uses_registered_session(gateway_file, tmp_path, monkeypatch, offer):
    from functools import partial
    from hfmodem.mailroom import doors as session
    from hfmodem.mailroom.room import Room
    from hfmodem.rpoffice.answering import GatewaySession
    from hfmodem.station.listener_radiopost import RadioPostAnswer
    from hfmodem.tests.radiopost.test_gateway import vector_store, offline
    from hfmodem.tests.radiopost.vectors import station
    from hfmodem.radiopost.identity import DeviceKey, GATEWAY, OfficeKey, issue
    from hfmodem.radiopost.store import Store
    from hfmodem.radiopost.message import Message
    from . import ale_gateway as ag
    now = 1794235200
    station(tmp_path / 'radiopost', 'facundo', now=now, outgoing=('facundo-reply',)).close()
    (tmp_path / 'radiopost/facundo.db').rename(tmp_path / 'radiopost/station.db')
    client = Room.open(tmp_path / 'mailroom/room.db', clock=lambda: now)
    spool = vector_store(tmp_path, 'N1CALL-10', now)
    call = ag.destination('N1CALL', offer)
    owner = Store(tmp_path / 'owner.db', clock=lambda: now)
    key = DeviceKey(owner.office('example.org')[0])
    spool.trust('example.org', OfficeKey(key.public))
    for store, flags in [(owner, 3), (spool, GATEWAY)]:
        store.keep_credential(issue(key, serial=flags, address='owner@example.org', operator=call,
                                    device=store.device.public, issued=now, expires=now+86400*90, flags=flags))
    msg = Message.compose(owner.credential.address, [client.credential.address], 'Handover', 'Test')
    owner.queue(msg)
    with spool._change() as db:
        db.execute('insert into usual values(?,?)', (client.credential.address, now))
    office = SimpleNamespace(store=spool, owner=owner, settings=dict(country='US'), ask=offline)
    listener = SimpleNamespace(mycall='N1CALL', table={call: 'radiopost'}, warn=lambda line: None,
                               register=lambda s: s, unregister=lambda s: None)
    answer = RadioPostAnswer(listener, spool, gateway=partial(GatewaySession, office))
    monkeypatch.setattr(ag.radiopost, 'store', lambda: client)
    monkeypatch.setattr(ag.radiopost, 'gateways', lambda: [{'call': 'N1CALL'}] if offer == 'RP' else [])
    monkeypatch.setattr(session, 'Caller', partial(session.Caller, clock=lambda: now))
    source = gateway_file.read_text().replace('"wl"', '"rp"').replace('peers = ["N0ABC"]', 'peers = []')
    ends = []
    try:
        for me, peer, calling in [('N1CALL', 'KK4ODA', False), ('KK4ODA', 'N1CALL', True)]:
            path = tmp_path / f'{me}.toml'
            text = source.replace('W9SSJ', me)
            if calling and offer != 'RP':
                text = text.replace('peers = []', f'gateways = ["{call}"]')
            path.write_text(text)
            plan = gateway_plan(path)
            plan.folder.mkdir(parents=True)
            box = ag.Mail(plan, None if calling else answer)
            if calling:
                assert plan.outbound(peer, 'RP') == offer
                if offer != 'RP':
                    assert box.waiting(peer, 'RP')
                assert plan.preview(peer)['offers'][0].startswith(f'MAIL {offer} ')
            else:
                assert box.accepts(offer) and not box.accepts('RP/5')
                assert box.accepts('RP') == box.accepts('RP/0') == (call == me)
            modem = MailModem()
            move = ag.Move(peer, 14105000, 'aether', 500, calling, offer)
            ends.append(ag.Contact(box, modem, move, 0))
            if not calling:
                modem.connect('KK4ODA', call)
        for step in range(100):
            for i, end in enumerate(ends):
                assert end.poll(step / 10) is None
                for packet in end.listener.data:
                    ends[1-i].listener.events.append(('data', packet))
                end.listener.data.clear()
            background = ends[0].call.client.session
            if background.pending:
                background.pending.result(timeout=5)
            if ends[1].closing:
                break
        assert isinstance(background.session, GatewaySession) and background.gateway is office
        assert ends[1].closing and not ends[1].call.client.session.failure
        assert not ends[1].call.client.session.direct
        assert client.queued() and spool.counts()['pending']
        assert [row.message for row in client.rp_inbox()] == [msg]
        assert not owner.queued()
    finally:
        for end in ends:
            end.close()
        answer.close()
        owner.close()
        client.close()
        spool.close()


def test_dedicated_scanner_uses_mail_hosts_only(gateway_file, monkeypatch):
    import chat_terminal
    from contextlib import contextmanager
    gateway_file.write_text(gateway_file.read_text().replace('transmit = false', 'transmit = true'))

    @contextmanager
    def opened(args, *, output):
        assert args.no_answer and args.no_bbs and args.no_bbs_service
        assert not args.mail and not args.radiopost and not args.rp_gateway
        assert args.scanner.services == ('WL',)
        assert args.start_channel.dial_hz == 14105000 and set(args.modes) == {'aether', 'ion'}
        stop = SimpleNamespace(is_set=lambda: True)
        yield SimpleNamespace(station=SimpleNamespace(_stop=stop)), output

    monkeypatch.setattr(chat_terminal, 'open_any_chat', opened)
    assert hflink.run(['gateway', '--config', str(gateway_file), '--execute']) == 0


def test_gateway_reports_radio_open_failure(gateway_file, monkeypatch, capsys):
    import chat_terminal
    import console
    gateway_file.write_text(gateway_file.read_text().replace('transmit = false', 'transmit = true'))
    def unavailable(*args, **kwargs):
        raise hflink.RigError('The radio did not answer. Start rigctld first.')
    monkeypatch.setattr(chat_terminal, 'open_any_chat', unavailable)
    assert console.run(['ale', 'gateway', '--config', str(gateway_file), '--execute']) == 2
    assert capsys.readouterr().err.strip() == 'REFUSED: The radio did not answer.'


def test_width_refused_before_placing_a_call(gateway_file):
    from . import ale_gateway as ag
    plan = gateway_plan(gateway_file)
    modem = MailModem()
    modem.events.append(('line', 'WRONG'))
    with pytest.raises(ValueError, match='setup refused'):
        ag.Contact(ag.Mail(plan), modem, ag.Move('K1ABC', 14105000, 'aether', 500, True, 'WL'), 0)
    assert not any(line.startswith('CONNECT') for line in modem.commands)


def test_scheduled_partner_calls(gateway_file, tmp_path, monkeypatch):
    from hfmodem.rpoffice.partners import Visit
    from . import ale_gateway as ag
    gateway_file.write_text(gateway_file.read_text().replace('transmit = false', 'transmit = true')
                            .replace('"wl"', '"rp"').replace('peers = ["N0ABC"]', 'peers = []'))
    plan = gateway_plan(gateway_file)
    office = SimpleNamespace(direct=None, maintenance=None)
    modem, _, roam = scanner(plan, tmp_path, office)
    local = ag.Fixed(modem)
    local.working.append(14105000)
    calls = []
    visit = Visit('N0ABC-5', 14105000, 'aether', 500, 900)
    schedule = SimpleNamespace(local=local, plan=lambda utc, ale: visit,
                               start=lambda v, t: calls.append(v), finish=lambda v, ok, t: calls.append(ok),
                               history=lambda p: dict(tries=1, round=0))
    office.schedule = schedule
    lane = ag.GatewayLane(modem, ag.Mail(local, office), None)
    monkeypatch.setattr(ag.time, 'time', lambda: now)
    monkeypatch.setattr(ag.time, 'monotonic', lambda: now)
    modem.station.audio.sample_now = lambda: (now - 605) * ag.CARD_RATE_HZ
    modem._capture_audio = lambda: np.ones(3 * ag.CARD_RATE_HZ)
    monkeypatch.setattr(lane, '_dial', lambda dial: 0)
    monkeypatch.setattr(ag.busy, 'is_busy', lambda x, rate, band: (False, None))
    monkeypatch.setattr(modem, 'connect', lambda src, dst: None)
    now = 600
    modem.hearing = True
    assert not lane.tick(roam) and not calls
    modem.hearing = False
    now = 605
    assert lane.tick(roam) and calls == [visit]
    now += 5
    lane.tick(roam)
    assert lane.contact and 'CONNECT W9SSJ N0ABC-5' in modem.commands
    now += 91
    lane.tick(roam)
    assert calls == [visit, False] and lane.phase == 'return' and not lane.box.visit

    modem.channel = None
    modem._warnings = lambda warnings: None
    modem._ceilings = lambda channel, hosts: ()
    modem.resume = lambda: setattr(modem, 'away', False)
    now += 2
    lane.tick(roam)
    assert lane.phase == 'home' and not modem.away

    lane = ag.GatewayLane(modem, ag.Mail(plan, office), ag.History(tmp_path / 'heard'))
    lane._queue(now)
    assert lane.gateway.target == 'N0ABC' and lane.gateway.outbound == 'RP/5'
    assert lane.gateway.window.pair == 'AETHER/500'
    lane.gateway.tick(lane.gateway.window.until)
    assert calls == [visit, False, visit, False]


def test_queued_search_backoff_and_new_mail(gateway_file, monkeypatch, tmp_path):
    from . import ale_gateway as ag
    _, lane, _ = scanner(gateway_plan(gateway_file), tmp_path)
    waiting = {'first'}
    monkeypatch.setattr(lane.box, 'waiting', lambda *args: frozenset(waiting))
    monkeypatch.setattr(ag.time, 'monotonic', lambda: now)
    now = 0
    for hours in [1, 2, 4, 8, 16, 24, 24]:
        lane._queue(now)
        assert lane.gateway.target == 'N0ABC'
        lane.gateway._finish('no link')
        now += hours * 3600
        lane._queue(now - 30)
        assert not lane.gateway.target
    lane._queue(now)
    lane.gateway._finish('no link')
    waiting.add('second')
    now += 30
    lane._queue(now)
    assert lane.gateway.target == 'N0ABC'
    lane.gateway._finish('no link')
    assert lane.retries['N0ABC', 'WL'][0] == now + 3600
    waiting.clear()
    lane._queue(now + 3600)
    assert not lane.gateway.target and not lane.retries


def test_return_retries_with_listener_suspended(gateway_file, monkeypatch, tmp_path):
    from . import ale_gateway as ag
    modem, lane, roam = scanner(gateway_plan(gateway_file), tmp_path)
    lane.phase, lane.home, modem.away = 'return', modem.dial_hz, True
    modem.channel = None
    modem._warnings = lambda warnings: None
    modem._ceilings = lambda channel, hosts: ()
    modem.resume = lambda: setattr(modem, 'away', False)
    messages, attempts = [], []

    def tune(dial):
        attempts.append(dial)
        if len(attempts) == 1:
            raise ag.RigError('no reply')
        return 0

    monkeypatch.setattr(ag, 'say', messages.append)
    monkeypatch.setattr(lane, '_dial', tune)
    monkeypatch.setattr(ag.time, 'time', lambda: 600)
    monkeypatch.setattr(ag.time, 'monotonic', lambda: now)
    modem.station.rig.dial = lambda: 7102000 if now < 10 else lane.home
    for now in (0, 4, 5, 9):
        assert lane.tick(roam)
        assert lane.phase == 'return' and modem.away
    assert attempts == [lane.home] * 2
    assert 'no reply' in messages[0] and '7102000' in messages[1]
    assert all('14105000' in m and 'Retrying' in m for m in messages)
    now = 10
    lane.tick(roam)
    assert lane.phase == 'home' and not modem.away and len(attempts) == 3


@pytest.mark.parametrize('skew', [-1, 0, 1])
def test_scan_anchors_sounds_to_preview(gateway_file, monkeypatch, tmp_path, skew):
    plan = gateway_plan(gateway_file)
    _, lane, _ = scanner(plan, tmp_path)
    monkeypatch.setattr(lane, '_dial', lambda dial: 0)
    lane._scan(3607 + skew)
    ctl = lane.modem.ctl
    due = plan.preview(None)['due_seconds_utc_hour']
    assert ctl._sound_due == [due[dial] - 7 - skew for dial in lane.dials]
    assert ctl._next_sound(0, due[lane.dials[0]] + 22) == due[lane.dials[0]] - 7 - skew + 3600


@pytest.mark.parametrize('calling', [True, False])
def test_gateway_handover_stops_between_frames(gateway_file, calling):
    from dataclasses import replace
    from hfmodem.radiopost.wire import encode, Pdu
    from . import ale_gateway as ag

    modem = MailModem()
    modem.hosts['aether'] = replace(modem.hosts['aether'], drained=lambda: not modem.data)
    first = encode(Pdu.NOTICE, text='first')
    second = encode(Pdu.NOTICE, text='second')
    session = SimpleNamespace(start=lambda: first + second, log_lines=[], stage='sending',
                              tick=lambda **kw: None, turn_due=False, done=False)
    box = SimpleNamespace(plan=gateway_plan(gateway_file), visit=None, lock=lambda peer: None,
                          exchange=lambda *args: (session, lambda session: None))
    move = ag.Move('N0ABC', 14105000, 'aether', 500, calling, 'RP/0')
    contact = ag.Contact(box, modem, move, 0)
    try:
        if not calling:
            modem.connect('N0ABC', 'W9SSJ')
        assert contact.poll(0) is None and modem.data == [first]
        modem.data.clear()
        assert contact.poll(3600) is None
        assert modem.disconnected and not modem.stopped and not modem.data
        modem.events.append(('line', 'DISCONNECTED'))
        assert contact.poll(3601) == 'mail session time limit'
    finally:
        contact.close()


@pytest.mark.parametrize('family', ['hflink', 'sitor'])
@pytest.mark.parametrize('destination', ['default', 'configured', 'explicit'])
def test_session_folder(source, monkeypatch, tmp_path, capsys, family, destination):
    from contextlib import nullcontext
    from . import sitor
    monkeypatch.setattr(hflink.claim, 'lease', lambda *a, **kw: nullcontext())
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    setting = '' if destination == 'default' else 'capture_dir = "~/saved"'
    source.write_text(source.read_text().replace('transmit = false', 'transmit = true')
                      .replace('capture_dir = "/fake/captures"', setting))
    if family == 'hflink':
        module, operator, options = hflink, hflink.OperatorStation, ['--freq', '7102', '--no-sound']
    else:
        module, operator, options = sitor, sitor.Operator, ['--address', '32610']
    monkeypatch.setattr(operator, 'run', lambda self, **kw: 0)
    if destination == 'explicit':
        options.extend(['--log-dir', str(tmp_path / 'logs')])
    assert module.run(['station', '--config', str(source), '--execute', *options]) == 0
    root = tmp_path / ('data/captures' if destination == 'default' else 'saved')
    folder = tmp_path / 'logs' if destination == 'explicit' else next(root.glob(family + '-*'))
    assert (folder / 'plan.json').is_file()
    assert str(folder / 'events.jsonl') in capsys.readouterr().out


def sounding_host(names=('7102.0', '14109.0', '18106.0'), **options):
    sent = []
    ctl = Controller(Config(['SAM'], list(names), **options), tune=lambda ch: True,
                     send=lambda words: sent.append(ctl.channel) or 1, busy=lambda: ctl.channel == 1)
    host = AleHost(SimpleNamespace(ctl=ctl, now=0, post=lambda fn: fn()))
    return host, ctl, sent


@pytest.mark.parametrize('arg', ['18106', '18106.0', '2'])
def test_sound_selects_a_listed_channel_without_disabling_the_scan(arg):
    host, ctl, sent = sounding_host()
    assert host.command(f'SOUND {arg}') == 'OK SOUND 18106.0'
    assert ctl.cfg.scanning and ctl.channel == 2
    ctl.tick(1.99)
    assert not sent
    ctl.tick(2)
    assert sent == [2]


def test_sound_all_reports_the_busy_channel_and_the_round():
    host, ctl, sent = sounding_host()
    screen = io.StringIO()
    observer = hflink.Events(host, 'ale', hflink.Output(io.StringIO(), stream=screen))
    protocol, native = hflink.command('sound all', {'ale'})
    assert protocol == 'ale' and host.command(native) == 'OK SOUND ALL'
    for t in range(20):
        ctl.tick(t)
    for ev in ctl.events:
        observer.event(ev)
    assert sent == [0, 2]
    assert 'BUSY CHANNEL 14109.0' in screen.getvalue()
    assert 'SOUND DONE SOUNDED 7102.0 18106.0 BUSY 14109.0' in screen.getvalue()


def test_sound_all_on_one_held_channel_defers_the_next_scheduled_sound():
    host, ctl, sent = sounding_host(['7102.0'], scanning=False, sound_s=60)
    ctl._sound_due = [1]
    assert host.command('SOUND ALL') == 'OK SOUND ALL'
    for t in range(62):
        ctl.tick(t)
    assert sent == [0] and ctl._sound_due == [62] and not ctl.cfg.scanning


@pytest.mark.parametrize('stop', ['SCAN OFF', 'CHANNEL 2', 'CALL JOE', 'HANGUP'])
def test_operator_can_interrupt_the_round_while_listening(stop):
    host, ctl, sent = sounding_host()
    assert host.command('SOUND ALL') == 'OK SOUND ALL'
    assert host.command(stop).startswith('OK ')
    assert any(e.kind == 'SOUND_END' and e.text == 'STOPPED' for e in ctl.events)
    if stop == 'CALL JOE':
        assert ctl.state == ctl.CALLING
    else:
        for t in range(30):
            ctl.tick(t)
        assert not sent
        if stop != 'HANGUP':
            assert not ctl.cfg.scanning and ctl.channel == (2 if stop == 'CHANNEL 2' else 0)


def test_sound_refusals_leave_the_channel_alone():
    host, ctl, sent = sounding_host()
    for arg in ('9999', '3', '14109.01', 'all 2'):
        assert host.command(f'SOUND {arg}').startswith('ERR ')
    for state in (ctl.LINKED, ctl.CALLING, ctl.AWAIT_ACK):
        ctl._set_state(state)
        for arg in ('', ' ALL', ' 2'):
            assert host.command('SOUND' + arg).startswith('ERR Wait ')
    assert ctl.channel == 0 and not sent


def test_sound_all_obeys_the_key_limit_and_reports_tuning_failures():
    host, ctl, sent = sounding_host(max_key_s=0.5, scanning=False)
    ctl._tune = lambda ch: ch != 2
    assert host.command('SOUND ALL') == 'OK SOUND ALL'
    for t in range(10):
        ctl.tick(t)
    assert not sent
    assert [(e.kind, e.channel) for e in ctl.events if e.kind != 'STATE'] == [
        ('TX_REFUSED', 0), ('SOUND_BUSY', 1), ('TUNE_FAILED', 2), ('SOUND_END', -1)]
    assert ctl.channel == 0 and ctl._tuned


def test_manual_sound_cannot_override_transmit_refusal():
    host, ctl, sent = sounding_host()
    ctl._send = lambda words: 'outside the permitted band'
    assert host.command('SOUND 2') == 'OK SOUND 18106.0'
    ctl.tick(2)
    ctl.tick(3)
    for ev in ctl.events:
        host.event(ev)
    assert 'TX_REFUSED CHANNEL 18106.0 outside the permitted band' in host.log
    assert host.log[-1] == 'SOUND DONE SOUNDED - BUSY -'


def test_manual_round_skips_an_imminent_pilot_slot_without_losing_its_time():
    host, ctl, sent = sounding_host(['14109.0'], sound_s=3600)
    ctl.schedule_sounds([10])
    assert host.command('SOUND 14109') == 'OK SOUND 14109.0'
    ctl.tick(2)
    assert sent == [0] and ctl._sound_due == [3610]


@pytest.mark.parametrize('backend', ['nt', 'no-readline'])
def test_prompt_falls_back_without_readline(monkeypatch, tmp_path, backend):
    import sys
    from . import line_editor
    stream = io.StringIO()
    stream.isatty = lambda: True
    monkeypatch.setattr(sys, 'stdin', stream)
    if backend == 'nt':
        monkeypatch.setattr(line_editor, 'os', SimpleNamespace(name='nt'))
    else:
        monkeypatch.setitem(sys.modules, 'readline', None)
    with line_editor.station_editor(stream, '> ', tmp_path / 'history', None) as editor:
        assert editor is None
