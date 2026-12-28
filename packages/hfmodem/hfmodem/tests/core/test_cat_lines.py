# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What the CAT port's RTS and DTR are held at, on the serial driver and on every Hamlib program."""
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

from hfmodem.core import config, hamlib, native, quiet
from hfmodem.core.cat import YaesuCat
from hfmodem.core.rig import RigError
from hfmodem.tests import hermetic

LOW = ['--set-conf=serial_handshake=None,rts_state=OFF,dtr_state=OFF']


def station(rig='', ptt='', *, model='ftdx10', cat='rigctld', cat_port='/dev/null', profile='', environ=None):
    import tomllib
    return config.parse(tomllib.loads(f'''schema = 1
[station]
control = "local"
regulatory = "unregulated"
because = "test"
[rig]
model = "{model}"
cat = "{cat}"
{rig}
[rig.ptt]
{ptt}
[rig.profiles.{model}]
cat_port = "{cat_port}"
{profile}
'''), environ=environ or {})


def test_the_lines_are_left_as_the_port_opens_unless_the_file_says():
    cfg = station()
    assert 'cat_lines' not in cfg.resolved_profile and config.cat_line_argv(cfg.resolved_profile) == []


@pytest.mark.parametrize('rig, argv', [
    ('cat_rts = "low"\ncat_dtr = "low"', LOW),
    ('cat_rts = "high"', ['--set-conf=serial_handshake=None,rts_state=ON']),
    ('cat_dtr = "low"', ['--set-conf=dtr_state=OFF'])])
def test_a_line_is_held_where_the_file_says_with_no_handshake_on_rts(rig, argv):
    assert config.cat_line_argv(station(rig).resolved_profile) == argv


@pytest.mark.parametrize('level', ['high', 'low'])
def test_serial_cat_opens_at_the_same_levels(monkeypatch, level):
    opened = {}

    def open_port(create, port, **options):
        opened.update(options)
        raise OSError('stop here')
    monkeypatch.setattr('hfmodem.core.cat.serialline.open_port', open_port)
    monkeypatch.setattr('hfmodem.core.cat.os', SimpleNamespace(name='posix'), raising=False)
    cfg = station(f'cat_rts = "{level}"', cat='yaesu')
    YaesuCat('/dev/null', cfg.resolved_profile, serial_factory=lambda **kw: None)._run(1e12)
    assert opened['rts'] is (level == 'high') and opened['dtr'] is False


@pytest.mark.parametrize('line', ['rts', 'dtr'])
def test_a_line_that_keys_the_radio_on_the_cat_port_starts_low_unasked(line):
    shared = f'port = "/dev/cu.fake"\nline = "{line}"'
    cfg = station(ptt=shared, cat_port='/dev/cu.fake')
    assert cfg.resolved_profile['cat_lines'] == {line: False}
    with pytest.raises(config.ConfigError, match='would key the radio'):
        station(f'cat_{line} = "high"', ptt=shared, cat_port='/dev/cu.fake')
    other = station(f'cat_{line} = "high"', ptt=f'port = "/dev/cu.other"\nline = "{line}"', cat_port='/dev/cu.fake')
    assert other.resolved_profile['cat_lines'] == {line: True}


@pytest.mark.parametrize('line', ['rts', 'dtr'])
def test_a_line_that_hamlib_keys_on_the_cat_port_is_low_for_every_other_program(line):
    shared = f'port = "/dev/cu.fake"\nline = "{line}"'
    cfg = station(ptt=shared, model='generic', cat_port='/dev/cu.fake', profile='model = 3073')
    assert (cfg.rig.ptt.backend, cfg.rig.ptt.port) == ('cat', '')
    argv, = config.cat_line_argv(cfg.resolved_profile)
    assert argv.endswith(f'{line}_state=OFF') and ('serial_handshake=None' in argv) == (line == 'rts')
    with pytest.raises(config.ConfigError, match='would key the radio'):
        station(f'cat_{line} = "high"', ptt=shared, model='generic', cat_port='/dev/cu.fake', profile='model = 3073')


@pytest.mark.parametrize('settle', ['0', '0.0', '-1', 'nan', '-inf'])
def test_no_time_to_switch_is_refused(settle):
    with pytest.raises(config.ConfigError, match='settle_s = .* no time to switch'):
        station(ptt=f'backend = "vox"\nsettle_s = {settle}', model='generic', cat_port='/dev/cu.fake', profile='model = 3073')


@pytest.mark.parametrize('seconds, said', [(600, False), (30000, True)])
def test_a_very_long_key_is_remarked_on_and_kept(monkeypatch, seconds, said):
    heard = []
    monkeypatch.setattr(config, 'warn_config', heard.append)
    assert station(f'max_key_s = {seconds}').rig.max_key_s == seconds
    assert any('500 minutes' in line for line in heard) is said


@pytest.mark.parametrize('rig, cat', [('cat_rts = "up"', 'rigctld'), ('cat_rts = "low"', 'none')])
def test_what_cannot_be_held_is_refused(rig, cat):
    with pytest.raises(config.ConfigError, match='cat_rts'):
        station(rig, cat=cat)


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS names')
def test_both_macos_names_of_an_adapter_are_one_port():
    from hfmodem.core.serialline import same_port
    assert same_port('/dev/cu.usbserial-1', '/dev/tty.usbserial-1')
    assert not same_port('/dev/cu.usbserial-1', '/dev/tty.usbserial-2')


def test_every_program_here_that_opens_the_cat_port_holds_the_lines(monkeypatch, tmp_path):
    from hfmodem.besra.radio import Rig
    from hfmodem.shrike import ota
    path = tmp_path / 'station.toml'
    path.write_text('schema = 1\n[station]\ncontrol = "local"\nregulatory = "unregulated"\nbecause = "test"\n'
                    '[rig]\nmodel = "ftdx10"\ncat_rts = "low"\ncat_dtr = "low"\n')
    monkeypatch.setenv(config.STATION_ENV, str(path))
    assert config.cat_line_argv() == LOW
    fake = SimpleNamespace(rigctld=None, rigctl='rigctl', model=1042, serial='/dev/null', baud=38400)
    assert Rig._base(fake)[-1:] == LOW
    assert ota.Rig._argv(fake)[-1:] == LOW


def test_pyserial_is_told_both_lines_are_low_before_it_opens():
    from hfmodem.core import serialline
    said = []

    class Port:
        def __init__(self, **options):
            assert options['port'] is None

        def __setattr__(self, name, value):
            said.append((name, value))

        def open(self):
            said.append('open')
            raise OSError('stop here')

        def close(self):
            pass
    with pytest.raises(OSError, match='stop here'):
        serialline._open_port(Port, '/dev/null', baudrate=38400, rts=False, dtr=False, write_timeout=1, stopbits=1)
    assert said.index(('rts', False)) < said.index('open') and said.index(('dtr', False)) < said.index('open')


@pytest.fixture
def hushed(monkeypatch):
    monkeypatch.setattr(quiet, '_on', True)
    monkeypatch.setenv(quiet.ENV, '1')


def test_a_quiet_session_holds_both_low_whatever_the_file_says(hushed):
    assert config.cat_line_argv(station('cat_rts = "high"').resolved_profile) == LOW


def free_port():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        return listener.getsockname()[1]


def test_the_quiet_rigctld_is_started_with_both_lines_low_and_ends_with_its_owner(hushed, monkeypatch):
    started = {}

    def spawn(argv, **options):
        started.update(options, argv=argv)
        return SimpleNamespace(alive=lambda: False)
    monkeypatch.setattr(native, 'spawn_native', spawn)
    monkeypatch.setattr(native, '_end', lambda child: True)
    monkeypatch.setattr(hamlib, 'rigctld_path', lambda: 'rigctld')
    with pytest.raises(OSError, match='did not start'):
        hamlib.serve_receive_only('127.0.0.1', free_port(), station().resolved_profile, claim_fd=9)
    assert LOW[0] in started['argv'] and '--set-conf=ptt_type=None' in started['argv']
    assert started['owned'] and started['long_lived'] and started['claim_fd'] == 9


def test_an_errand_leaves_an_answering_rigctld_alone(monkeypatch):
    from hfmodem.station.process import Station
    from hfmodem.tests.core.fakerig import FakeRigctld
    daemon = FakeRigctld(ptt_type='None')
    try:
        owner = Station(station(f'port = {daemon.port}'))
        owner.starts_rigctld = True
        monkeypatch.setattr(native, 'spawn_native', lambda *a, **kw: pytest.fail('second daemon'))
        try:
            assert owner.open_rig().dial() == daemon.freq
            assert owner._rigctld is None
        finally:
            owner.shutdown()
        socket.create_connection(('127.0.0.1', daemon.port), 1).close()
    finally:
        daemon.close()


def test_interrupted_rigctld_readiness_ends_the_child(monkeypatch):
    def interrupted():
        raise KeyboardInterrupt
    child = SimpleNamespace(alive=interrupted)
    ended = []
    monkeypatch.setattr(native, 'spawn_native', lambda *a, **kw: child)
    monkeypatch.setattr(native, '_end', ended.append)
    monkeypatch.setattr(hamlib, 'rigctld_path', lambda: 'rigctld')
    with pytest.raises(KeyboardInterrupt):
        hamlib.serve_receive_only('127.0.0.1', free_port(), station().resolved_profile, claim_fd=9)
    assert ended == [child]


def test_a_quiet_session_does_not_open_the_ptt_port_as_cat(hushed, monkeypatch):
    from hfmodem.station.process import Station
    monkeypatch.setattr(hamlib, 'serve_receive_only', lambda *a, **kw: pytest.fail('opened it'))
    with pytest.raises(RigError, match='CAT must not open the PTT port'):
        Station(station(ptt='port = "/dev/null"')).open_rig()


@pytest.mark.parametrize('line', ['rts', 'dtr'])
def test_a_quiet_session_does_not_open_a_port_whose_line_keys_through_hamlib(hushed, monkeypatch, line):
    from hfmodem.station.process import Station
    monkeypatch.setattr(hamlib, 'serve_receive_only', lambda *a, **kw: pytest.fail('opened it'))
    cfg = SimpleNamespace(resolved_profile=dict(cat_port='/fixture/cat', ptt_type=line.upper()),
                          rig=SimpleNamespace(ptt=SimpleNamespace(backend='cat', port='')))
    with pytest.raises(RigError, match='CAT must not open the PTT port'):
        Station._serve_quietly(SimpleNamespace(claim=9), cfg)


def test_a_silent_radio_is_said_to_want_its_cat_rts_setting_off(hushed, monkeypatch):
    from hfmodem.station import process
    closed = []
    monkeypatch.setattr(process, 'cat_driver', lambda cfg: SimpleNamespace(
        open=lambda: None, close=lambda: closed.append('cat'), freq=lambda: (_ for _ in ()).throw(RigError('no reply'))))
    monkeypatch.setattr(hamlib, 'serve_receive_only', lambda *a, **kw: 'daemon')
    monkeypatch.setattr(native, '_end', lambda child, grace: closed.append(child))
    with pytest.raises(RigError, match='turn off its CAT RTS setting'):
        process.Station(station()).open_rig()
    assert closed == ['cat', 'daemon']


@pytest.mark.skipif(os.name == 'nt', reason='POSIX supervisor')
def test_an_owned_child_ends_when_its_owner_is_killed(tmp_path):
    env = dict(os.environ, HFMODEM_STATE_DIR=str(tmp_path / 'state'), HFMODEM_COEXIST_HARNESS='1')
    env.pop('RIG_CLAIMED', None)
    port = free_port()
    hermetic.guard.own_port(port)
    program = tmp_path / 'rigctld'
    program.write_text(f'#!{sys.executable}\n' + textwrap.dedent('''\
        import socket, sys, time
        held = open(sys.argv[2])
        server = socket.create_server(("127.0.0.1", int(sys.argv[-1])))
        time.sleep(60)
        '''))
    program.chmod(0o755)
    owner = subprocess.Popen([sys.executable, '-c', textwrap.dedent(f'''\
        import os, sys, time
        from hfmodem.core import claim, native
        fd = claim.acquire("station", "receive", devices=claim.Devices(cat_port="/dev/null", cat="rigctld", capture="hw:99,0", playback="hw:99,0"))
        null = os.open(os.devnull, os.O_RDWR)
        child = native.spawn_native([{str(program)!r}, "-r", "/dev/null", "-T", "127.0.0.1", "-t", "{port}"], claim_fd=fd,
                                    long_lived=True, device="/dev/null", streams=(null,) * 3, owned=True)
        print(child.pid, flush=True)
        time.sleep(60)
        ''')], env=env, stdout=subprocess.PIPE, text=True)
    try:
        pid = int(owner.stdout.readline())
        os.kill(pid, 0)
        owner.send_signal(signal.SIGKILL)
        owner.wait(5)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(.05)
        os.kill(pid, signal.SIGKILL)
        pytest.fail('the child outlived its owner')
    finally:
        owner.kill()
        owner.wait(5)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX supervisor')
def test_a_rigctld_that_ignores_sigterm_is_ended_at_once_when_cat_goes_silent(hushed, monkeypatch, tmp_path):
    from hfmodem.core import claim
    from hfmodem.station.process import Station
    monkeypatch.setenv('HFMODEM_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setenv('HFMODEM_COEXIST_HARNESS', '1')
    monkeypatch.delenv('RIG_CLAIMED', raising=False)
    port = free_port()
    hermetic.guard.own_port(port)
    program = tmp_path / 'rigctld'
    program.write_text(f'#!{sys.executable}\n' + textwrap.dedent('''\
        import signal, socket, sys, time
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        held = open(sys.argv[2])
        server = socket.create_server(("127.0.0.1", int(sys.argv[-1])))
        time.sleep(60)
        '''))
    program.chmod(0o755)
    descriptor = claim.acquire('station', 'receive', devices=claim.Devices(cat_port='/dev/null', cat='rigctld', capture='hw:99,0', playback='hw:99,0'))
    try:
        with open(os.devnull, 'r+b') as null:
            child = native.spawn_native([str(program), '-r', '/dev/null', '-T', '127.0.0.1', '-t', str(port)],
                                        claim_fd=descriptor, long_lived=True, device='/dev/null',
                                        streams=(null.fileno(),) * 3, owned=True)
        said = []
        quiet_station = Station(station())
        quiet_station._rigctld, quiet_station.tell = child, said.append
        began = time.monotonic()
        quiet_station._cat_went_silent()
        assert time.monotonic() - began < 5 and not child.alive()
        assert len(said) == 1 and quiet_station._rigctld is None
    finally:
        claim.release(descriptor)


@pytest.mark.skipif(os.name == 'nt', reason='shell launchers')
def test_the_shell_launchers_are_given_the_same_option(tmp_path):
    path = tmp_path / 'station.toml'
    path.write_text('schema = 1\n[station]\ncontrol = "local"\nregulatory = "unregulated"\nbecause = "test"\n'
                    '[rig]\nmodel = "ftdx10"\ncat_rts = "low"\ncat_dtr = "low"\n')
    env = dict(os.environ, HFMODEM_STATION=str(path))
    fields = subprocess.run([sys.executable, '-m', 'hfmodem.core.rigs'], env=env, capture_output=True, text=True,
                            check=True).stdout.splitlines()
    assert len(fields) == 10 and fields[8:9] == LOW
    lib = Path(__file__).parents[5] / 'tools/lib/rig.sh'
    openers = [line for line in lib.read_text().splitlines() if '-r "$CAT_PORT"' in line]
    assert openers and all('$CAT_LINES' in line for line in openers)
