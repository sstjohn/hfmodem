# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from concurrent.futures import Future
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace as NS

import pytest

from hfmodem import cli
from hfmodem.tests import hermetic
from hfmodem.tests.timing import within

HELPER = Path(__file__).with_name('pat_child.py')
SENTINEL = 'Pat-secret-sentinel-1127'
BUILD = 'pat: go1.24\n\tdep\tgithub.com/harenber/ptc-go/v2\tv2.2.4\th1:example\n'
PATCHED_BUILD = BUILD + '\t=>\t../ptc-go\t(devel)\n\tbuild\t-tags=hfmodem_pat_patched\n'
if os.name != 'posix':
    pytest.skip('POSIX only: Pat supervision uses Unix process groups and PTYs', allow_module_level=True)


def ports(reserved):
    # Separate worker bands below ephemeral ports prevent foreign owners in cleanup probes.
    worker = int(os.environ.get('PYTEST_XDIST_WORKER', 'gw0')[2:])
    workers = int(os.environ.get('PYTEST_XDIST_WORKER_COUNT', '1'))
    width = (32768 - 20000) // workers
    # A worker xdist restarts after a crash takes a fresh index past the count;
    # it shares a band, where the held listeners still keep its ports exclusive.
    start = 20000 + (worker % workers) * width
    for port in range(start, start + width - 1):
        if port % 10 == 9:
            continue
        with socket.socket() as a, socket.socket() as b:
            a.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            b.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                a.bind(('127.0.0.1', port))
                b.bind(('127.0.0.1', port + 1))
                # Linux SO_REUSEADDR binds can race until one socket listens.
                a.listen()
                b.listen()
            except OSError:
                continue
            # Keep exclusive listeners until the station inherits them;
            # closing a probe here lets another xdist worker win the bind.
            reserved.extend((a.dup(), b.dup()))
            return port, port + 1
    raise AssertionError('no disposable port pair')


def rows(path):
    if not path.exists():
        return []
    # A child may still be writing the last line; an event counts once its newline is there.
    whole, _, _ = path.read_text().rpartition('\n')
    return [json.loads(line) for line in whole.splitlines()]


def eventually(fn):
    end = time.monotonic() + 10
    while time.monotonic() < end:
        if fn():
            return
        time.sleep(.01)
    raise AssertionError('child did not reach the expected phase')


@contextmanager
def interrupt_when(ready, *signals, interval=.15):
    """Send real signals, cancel on early return, and report errors in the test."""
    finished = threading.Event()
    result = Future()
    def interrupt():
        sent = 0
        try:
            deadline = time.monotonic() + 10
            while not finished.is_set() and not ready():
                if time.monotonic() >= deadline:
                    raise AssertionError('child did not reach the expected phase')
                finished.wait(.01)
            for sig in signals:
                if finished.is_set():
                    break
                os.kill(os.getpid(), sig)
                sent += 1
                if sent < len(signals) and finished.wait(interval):
                    break
        except BaseException as exc:
            result.set_exception(exc)
        else:
            result.set_result(sent)
    sender = threading.Thread(target=interrupt)
    sender.start()
    try:
        yield
    finally:
        finished.set()
        sender.join(2)
        assert not sender.is_alive(), 'interrupt helper did not retire'
        assert result.result() == len(signals), 'session ended before the requested interrupts'


def test_audit_rows_leave_out_the_line_still_being_written(tmp_path):
    audit = tmp_path / 'audit.jsonl'
    assert rows(audit) == []
    audit.write_text('{"kind": "pat", "env"')
    assert rows(audit) == []
    audit.write_text('{"kind": "pat"}\n{"kind": "wai')
    assert rows(audit) == [dict(kind='pat')]
    audit.write_text('{"kind": "pat"}\n{"kind": "waiting"}\n')
    assert [e['kind'] for e in rows(audit)] == ['pat', 'waiting']


def test_interrupt_helper_reports_worker_errors_in_test_thread():
    entered = threading.Event()
    def broken_phase():
        entered.set()
        raise RuntimeError('cannot read child phase')
    with pytest.raises(RuntimeError, match='cannot read child phase'):
        with interrupt_when(broken_phase, signal.SIGINT):
            assert entered.wait(2)


def test_interrupt_helper_cancels_when_session_returns_before_phase():
    with pytest.raises(AssertionError, match='session ended before the requested interrupts'):
        with interrupt_when(lambda: False, signal.SIGINT):
            pass


@pytest.fixture
def session(tmp_path, monkeypatch):
    from hfmodem.operator import pat
    audit = tmp_path / 'audit.jsonl'
    monkeypatch.setenv('HFMODEM_PAT_TEST_AUDIT', str(audit))
    monkeypatch.setenv('HFMODEM_PAT_TEST_OWNER', str(os.getpid()))
    monkeypatch.setenv('HFMODEM_STATE_DIR', str(tmp_path / 'claims'))
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join(filter(None, [os.environ.get('PYTHONPATH'), *sys.path])))
    password = tmp_path / 'password'
    password.write_text(SENTINEL + '\n')
    password.chmod(0o600)
    assert pat.password_from_file({'WINLINK_PASSWORD_FILE': str(password)}) == SENTINEL
    monkeypatch.setenv('WINLINK_PASSWORD_FILE', str(password))
    monkeypatch.setenv('WINLINK_PASSWORD', SENTINEL)
    monkeypatch.setenv('PAT_MYCall', 'N0BAD')
    personal = tmp_path / 'personal'
    personal.mkdir()
    (personal / 'config.json').write_text('personal config')
    monkeypatch.setenv('HOME', str(personal))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(personal))
    monkeypatch.setattr(pat, 'build_metadata', lambda *a, **kw: BUILD)
    spawned = []
    reserved = []
    def child_options(env=None):
        child_env = dict(os.environ if env is None else env)
        child_env['HFMODEM_PAT_TEST_LISTENERS'] = json.dumps({
            s.getsockname()[1]: s.fileno() for s in reserved})
        return dict(env=child_env, pass_fds=tuple(s.fileno() for s in reserved))
    def release_ports():
        for listener in reserved:
            listener.close()
        reserved.clear()
    def launcher(station_file, protocol, fd, *, env):
        argv = [sys.executable, str(HELPER), 'station', str(station_file), protocol, str(fd)]
        options = child_options(env)
        options['pass_fds'] += (fd,)
        p = subprocess.Popen(argv, **options, start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        release_ports()
        spawned.append((argv, dict(env), p))
        return p
    binary = tmp_path / 'pat'
    binary.write_text(f'#!{sys.executable}\nimport runpy, sys\nsys.argv.insert(1, "pat")\nrunpy.run_path({str(HELPER)!r}, run_name="__main__")\n')
    binary.chmod(0o700)
    if hermetic.guard:
        hermetic.guard.admit([str(binary)], os.environ)
    def setup(protocol='pactor'):
        service, _ = ports(reserved)
        command, data = ports(reserved)
        while service in (command, data):
            command, data = ports(reserved)
        used = [service] + ([] if protocol == 'pactor' else [command, data])
        for listener in reserved[:]:
            if listener.getsockname()[1] not in used:
                listener.close()
                reserved.remove(listener)
        path = tmp_path / 'station.toml'
        alias = tmp_path / 'ptc'
        path.write_text(f'''schema = 1
[station]
port = {service}
mycall = "K1ABC"
grid = "EN63bc"
control = "local"
transmit = false
regulatory = "unregulated"
because = "fake devices"
id_mode = "cw"
[rig]
cat = "none"
[audio]
input = "fake-in"
output = "fake-out"
[protocols.{protocol}]
enabled = true
host = "{dict(pactor='ptc', data2g='vara', aether='vara', ohf2800='vara', modem73='vara').get(protocol, protocol)}"
''' + (f'pty = "{alias}"\n' if protocol == 'pactor' else
       f'cmd_port = {command}\ndata_port = {data}\nbandwidth = "{2400 if protocol == "modem73" else 500}"\n'))
        # Validate the baseline before negative tests deliberately corrupt it.
        assert pat.config.load(path).station.id_mode == 'cw'
        args = cli.build_parser().parse_args(['pat', protocol, 'N0CALL', '--station', str(path),
            '--mbox', str(tmp_path / 'mbox'), '--pat-bin', str(binary)])
        return NS(args=args, alias=alias, ports=used, path=path)
    yield NS(pat=pat, setup=setup, launch=launcher, audit=audit, spawned=spawned,
             root=tmp_path, personal=personal, binary=binary, reserved=reserved,
             child_options=child_options, release_ports=release_ports)
    release_ports()
    for _, _, p in spawned:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(5)


@pytest.mark.parametrize('worker', [46, 1000000, sys.maxsize])
def test_reserved_ports_wrap_a_restarted_worker_into_the_bands(monkeypatch, worker):
    monkeypatch.setenv('PYTEST_XDIST_WORKER', f'gw{worker}')
    monkeypatch.setenv('PYTEST_XDIST_WORKER_COUNT', '16')
    reserved = []
    try:
        pair = ports(reserved)
        start = 20000 + (worker % 16) * 798
        assert start <= pair[0] < pair[1] < start + 798 <= 32768
    finally:
        for listener in reserved:
            listener.close()


@pytest.mark.parametrize('worker,start,stop', [
    (0, 20000, 20798), (12, 29576, 30374), (15, 31970, 32768),
])
def test_reserved_ports_pin_worker_bands(monkeypatch, worker, start, stop):
    monkeypatch.setenv('PYTEST_XDIST_WORKER', f'gw{worker}')
    monkeypatch.setenv('PYTEST_XDIST_WORKER_COUNT', '16')
    attempted = []
    def unavailable(listener, address):
        attempted.append(address[1])
        raise OSError(errno.EADDRINUSE, 'Address already in use')
    monkeypatch.setattr(socket.socket, 'bind', unavailable)
    reserved = []
    with pytest.raises(AssertionError, match='no disposable port pair'):
        ports(reserved)
    assert not reserved
    assert attempted == [port for port in range(start, stop - 1) if port % 10 != 9]


@pytest.mark.parametrize('operation', ['bind', 'listen'])
@pytest.mark.parametrize('failed_call', [1, 2])
def test_reserved_ports_retry_bind_and_listen_failures(monkeypatch, operation, failed_call):
    original = getattr(socket.socket, operation)
    calls = 0
    failed = []
    def fail_once(listener, *args):
        nonlocal calls
        calls += 1
        if calls == failed_call:
            failed.append(listener)
            raise OSError(errno.EADDRINUSE, 'Address already in use')
        return original(listener, *args)
    monkeypatch.setattr(socket.socket, operation, fail_once)
    reserved = []
    try:
        pair = ports(reserved)
        assert len(failed) == 1 and failed[0].fileno() == -1
        assert [listener.getsockname()[1] for listener in reserved] == list(pair)
        # macOS has no SO_ACCEPTCONN getsockopt; a connect proves the listen.
        for listener in reserved:
            socket.create_connection(listener.getsockname(), timeout=1).close()
    finally:
        for listener in reserved:
            listener.close()


def test_reserved_listeners_allow_rebind_after_active_close():
    reserved = []
    try:
        ports(reserved)
        for listener in reserved:
            address = listener.getsockname()
            assert listener.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR) != 0
            with socket.create_connection(address, timeout=2) as client:
                accepted, _ = listener.accept()
                accepted.close()
                assert client.recv(1) == b''
            listener.close()
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(address)
    finally:
        for listener in reserved:
            listener.close()


@pytest.mark.parametrize('protocol', ['pactor', 'vara', 'ardop'])
def test_reserved_ports_transfer_without_a_bind_gap(session, protocol):
    s = session
    case = s.setup(protocol)
    def occupied():
        for port in case.ports:
            with socket.socket() as probe:
                with pytest.raises(OSError) as error:
                    probe.bind(('127.0.0.1', port))
                assert error.value.errno == errno.EADDRINUSE
    occupied()
    def launch_pat(*args, **kwargs):
        # The parent has closed its copies; only the station owns the ports.
        assert not s.reserved
        occupied()
        return subprocess.Popen(*args, **kwargs)
    assert s.pat.run(case.args, station_launcher=s.launch, pat_launcher=launch_pat) == 0
    for port in case.ports:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(('127.0.0.1', port))


def test_mail_runs_while_another_process_has_the_station_port(session):
    case = session.setup('vara')
    console = next(s for s in session.reserved if s.getsockname()[1] == case.ports[0])
    session.reserved.remove(console)
    with console:
        assert session.pat.run(case.args, station_launcher=session.launch) == 0
    assert any(row['kind'] == 'pat' for row in rows(session.audit))


@pytest.mark.parametrize('protocol,method', [('pactor', 'pactor'), ('vara', 'varahf'), ('ardop', 'ardop'),
                                             ('mercury', 'varahf'), ('data2g', 'varahf'), ('aether', 'varahf'), ('ohf2800', 'varahf'), ('modem73', 'varahf')])
def test_transport_config_secrecy_streaming_and_retirement(session, protocol, method, capfdbinary):
    s = session
    case = s.setup(protocol)
    before = case.path.read_bytes()
    assert s.pat.run(case.args, station_launcher=s.launch) == 0
    captured = capfdbinary.readouterr()
    assert b'Pat stdout\r\n\x00\xff' in captured.out
    assert b'Pat stderr\r\n' in captured.err
    assert SENTINEL.encode() not in captured.out + captured.err + s.audit.read_bytes()
    record = next(row for row in rows(s.audit) if row['kind'] == 'pat')
    cfg = record['config']
    assert cfg['mycall'] == 'K1ABC' and cfg['locator'] == 'EN63bc'
    assert cfg['listen'] == [] and cfg['schedule'] == {} and cfg['hamlib_rigs'] == {}
    assert cfg['version_reporting_disabled'] is True and cfg['gpsd']['update_locator'] is False
    assert record['argv'][-2:] == ['connect', f'{method}:///N0CALL']
    assert not Path(record['root']).exists()
    assert (s.root / 'mbox' / 'retained').read_text() == 'mail'
    assert (s.personal / 'config.json').read_text() == 'personal config'
    assert case.path.read_bytes() == before
    assert not os.path.lexists(case.alias)
    for port in case.ports:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(('127.0.0.1', port))
    assert s.spawned[0][2].returncode is not None
    assert SENTINEL not in json.dumps([(a, e) for a, e, _ in s.spawned])
    events = rows(s.audit)
    station = next(e for e in events if e['kind'] == 'station')
    assert station['protocols'] == [protocol]
    assert 'WINLINK_PASSWORD' not in station['env'] and 'WINLINK_PASSWORD_FILE' not in station['env']
    assert not any(key.startswith('PAT_') for key in station['env'])
    for path in s.root.rglob('*'):
        if path.is_file() and path.name != 'password':
            assert SENTINEL.encode() not in path.read_bytes()
    assert [e['signal'] for e in events if e['kind'] == 'station-signal'] == [signal.SIGINT]
    if protocol == 'pactor':
        assert cfg['pactor'] == dict(path=str(case.alias), baudrate=57600)
        assert any(e['kind'] == 'ptc-retirement' for e in events)
    else:
        transport = cfg[method]
        assert transport['addr'] == f'127.0.0.1:{case.ports[1]}' and not transport['ptt_ctrl']
        if method == 'varahf':
            assert transport['bandwidth'] == (2400 if protocol == 'modem73' else 500) and transport['rig'] == ''
        else:
            assert transport['arq_bandwidth'] == dict(Forced=False, Max=500)
            assert transport['beacon_interval'] == 0


@pytest.mark.parametrize('sig', [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
@pytest.mark.parametrize('mode', ['wait', 'ignore'])
@pytest.mark.parametrize('protocol', ['pactor', 'vara', 'ardop'])
def test_signals_stop_pat_before_station_even_when_pat_ignores(session, monkeypatch, sig, mode, protocol):
    s = session
    case = s.setup(protocol)
    monkeypatch.setenv('HFMODEM_PAT_TEST_MODE', mode)
    with interrupt_when(lambda: any(e['kind'] == 'waiting' for e in rows(s.audit)), sig):
        assert s.pat.run(case.args, station_launcher=s.launch,
                         limits=s.pat.Limits(disconnect=.3, station=3, terminate=.3)) == 128 + sig
    events = rows(s.audit)
    pat_signal = next(e for e in events if e['kind'] == 'pat-signal')
    station_signal = next(e for e in events if e['kind'] == 'station-signal')
    assert pat_signal['signal'] == signal.SIGINT
    assert pat_signal['at'] < station_signal['at']
    assert station_signal['signal'] == sig
    assert not os.path.lexists(case.alias)


@pytest.mark.wall_clock
@pytest.mark.parametrize('sig', [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_repeated_signals_interrupt_pat_twice_without_double_signalling_station(session, monkeypatch, sig):
    s = session
    case = s.setup()
    monkeypatch.setenv('HFMODEM_PAT_TEST_MODE', 'ignore')
    start = time.monotonic()
    with interrupt_when(lambda: any(e['kind'] == 'waiting' for e in rows(s.audit)),
                        sig, sig):
        assert s.pat.run(case.args, station_launcher=s.launch,
                         limits=s.pat.Limits(disconnect=8, station=3, terminate=.2)) == 128 + sig
    within(time.monotonic() - start, 'repeated Pat interruption', at_most=7)
    events = rows(s.audit)
    pat_signals = [e for e in events if e['kind'] == 'pat-signal']
    station_signals = [e for e in events if e['kind'] == 'station-signal']
    assert [e['signal'] for e in pat_signals[:2]] == [signal.SIGINT, signal.SIGINT]
    assert len(station_signals) == 1 and station_signals[0]['signal'] == sig


@pytest.mark.parametrize('failure', ['missing-pat', 'early-death', 'startup-timeout', 'host-occupied', 'alias-occupied'])
def test_startup_failures_never_start_pat_or_remove_another_owner(session, monkeypatch, failure, capfd):
    s = session
    case = s.setup('vara' if failure == 'host-occupied' else 'pactor')
    held = None
    if failure == 'missing-pat':
        case.args.pat_bin = s.root / 'missing'
    elif failure == 'early-death':
        monkeypatch.setenv('HFMODEM_PAT_TEST_STATION_MODE', 'die')
    elif failure == 'startup-timeout':
        monkeypatch.setenv('HFMODEM_PAT_TEST_STATION_MODE', 'delay')
    elif failure == 'alias-occupied':
        case.alias.symlink_to('/does-not-exist')
    else:
        port = case.ports[-1]
        held = next(listener for listener in s.reserved if listener.getsockname()[1] == port)
        # Keep this listener in the test, so the child must really fail to bind.
        s.reserved.remove(held)
    try:
        assert s.pat.run(case.args, station_launcher=s.launch,
            limits=s.pat.Limits(startup=.05 if failure == 'startup-timeout' else 10, station=3)) != 0
        error = capfd.readouterr().err
        expected = {'missing-pat': 'Pat executable not found',
                    'early-death': 'station exited before readiness',
                    'startup-timeout': 'station startup timed out',
                    'host-occupied': 'station host startup failed',
                    'alias-occupied': 'station host startup failed'}
        assert expected[failure] in error
        if failure == 'missing-pat':
            assert not s.spawned
        else:
            assert len(s.spawned) == 1 and s.spawned[0][2].poll() is not None
        assert not any(e['kind'] == 'pat' for e in rows(s.audit))
        if held:
            assert held.getsockname()[1] > 0
        if failure == 'alias-occupied':
            assert case.alias.is_symlink() and os.readlink(case.alias) == '/does-not-exist'
    finally:
        if held:
            held.close()


@pytest.mark.parametrize('mode', ['delay', ''])
def test_readiness_is_owned_and_precedes_pat(session, monkeypatch, mode):
    monkeypatch.setenv('HFMODEM_PAT_TEST_STATION_MODE', mode)
    s = session
    assert s.pat.run(s.setup().args, station_launcher=s.launch) == 0
    events = rows(s.audit)
    assert next(e for e in events if e['kind'] == 'station')['at'] < next(
        e for e in events if e['kind'] == 'ready')['at'] < next(
        e for e in events if e['kind'] == 'pat')['at']


@pytest.mark.parametrize('owner', ['pat', 'station'])
def test_leaked_grandchild_in_owned_group_is_ended(session, monkeypatch, owner):
    s = session
    monkeypatch.setenv('HFMODEM_PAT_TEST_MODE' if owner == 'pat' else
                       'HFMODEM_PAT_TEST_STATION_MODE', 'leak')
    assert s.pat.run(s.setup().args, station_launcher=s.launch) == 0
    record = next(e for e in rows(s.audit) if e['kind'] == 'grandchild')
    pid = record['pid']
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    with pytest.raises(ProcessLookupError):
        os.killpg(record['pgid'], 0)


@pytest.mark.parametrize('blocked_writer', [False, True])
def test_stalled_output_readers_do_not_block_signals_or_shutdown(session, monkeypatch, blocked_writer):
    s = session
    case = s.setup()
    monkeypatch.setenv('HFMODEM_PAT_TEST_MODE', 'flood')
    if blocked_writer:
        monkeypatch.setenv('HFMODEM_PAT_TEST_BLOCK_WRITER', '1')
    child = subprocess.Popen([sys.executable, str(HELPER), 'supervisor', 'pat', 'pactor',
        'N0CALL', '--station', str(case.path), '--mbox', str(s.root / 'mbox'),
        '--pat-bin', str(s.binary)], **s.child_options(), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    s.release_ports()
    try:
        # Neither output pipe is drained until after bounded retirement.
        eventually(lambda: any(e['kind'] == 'flooded' for e in rows(s.audit)))
        if blocked_writer:
            assert any(e['kind'] == 'writer-blocked' for e in rows(s.audit))
        child.send_signal(signal.SIGTERM)
        assert child.wait(timeout=12) == 128 + signal.SIGTERM
        events = rows(s.audit)
        assert next(e['at'] for e in events if e['kind'] == 'pat-signal') < next(
            e['at'] for e in events if e['kind'] == 'station-signal')
        assert not os.path.lexists(case.alias)
        for kind in ('pat', 'station'):
            pid = next(e['pid'] for e in events if e['kind'] == kind)
            with pytest.raises(ProcessLookupError):
                os.killpg(pid, 0)
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=5)
        # Also clean up independently owned child groups if the assertion fails.
        for record in rows(s.audit):
            if record['kind'] in ('pat', 'station'):
                try:
                    os.killpg(record['pid'], signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_children_end_with_an_owner_that_dies_before_teardown(session, monkeypatch):
    s = session
    case = s.setup()
    monkeypatch.setenv('HFMODEM_PAT_TEST_MODE', 'wait')
    owner = subprocess.Popen([sys.executable, str(HELPER), 'supervisor', 'pat', 'pactor',
        'N0CALL', '--station', str(case.path), '--mbox', str(s.root / 'mbox'),
        '--pat-bin', str(s.binary)], **s.child_options(), stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    s.release_ports()
    groups = []
    try:
        eventually(lambda: any(e['kind'] == 'waiting' for e in rows(s.audit)))
        groups = [e['pid'] for e in rows(s.audit) if e['kind'] in ('pat', 'station')]
        assert len(groups) == 2
        owner.kill()
        owner.wait(5)
        def ended(group):
            # macOS answers EPERM for a group left only with zombies awaiting launchd.
            try:
                os.killpg(group, 0)
            except (ProcessLookupError, PermissionError):
                return True
            return False
        eventually(lambda: all(map(ended, groups)))
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(5)
        for group in groups:
            try:
                os.killpg(group, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def test_cleanup_proof_failure_overrides_success(session, monkeypatch, capfd):
    s = session
    real = s.pat.prove_cleanup
    def failed(*a, **kw):
        return real(*a, **kw) + ['port 12345 still listening', 'path /leftover still present', 'pid 123 remains']
    monkeypatch.setattr(s.pat, 'prove_cleanup', failed)
    assert s.pat.run(s.setup().args, station_launcher=s.launch) != 0
    errors = capfd.readouterr().err
    assert all(value in errors for value in ('12345', '/leftover', 'pid 123'))


@pytest.mark.parametrize('exit_code', [7, 23])
def test_pat_exit_status_is_preserved(session, monkeypatch, exit_code):
    monkeypatch.setenv('HFMODEM_PAT_TEST_EXIT', str(exit_code))
    assert session.pat.run(session.setup().args, station_launcher=session.launch) == exit_code


def test_station_failure_during_escalation_overrides_pat_success(session, capfd):
    s = session
    case = s.setup()
    script = '''
import json, os, signal, sys
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(23))
fd = int(sys.argv[1])
os.write(fd, (json.dumps(dict(phase='ready', pid=os.getpid(), pgid=os.getpgrp(),
                             protocol='pactor', pty=sys.argv[2])) + '\\n').encode())
os.close(fd)
while True:
    signal.pause()
'''
    def launch(station_file, protocol, fd, *, env):
        argv = [sys.executable, '-c', script, str(fd), str(case.alias)]
        child = subprocess.Popen(argv, env=env, pass_fds=(fd,), start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        s.spawned.append((argv, dict(env), child))
        return child
    assert s.pat.run(case.args, station_launcher=launch,
                     limits=s.pat.Limits(station=.05, terminate=2, kill=2)) == 1
    assert s.spawned[0][2].returncode == 23
    assert 'station failed with status 23' in capfd.readouterr().err


@pytest.mark.parametrize('content', ['', '\n', 'one\ntwo', 'one\x00two', 'one\rtwo'])
def test_invalid_credentials_fail_before_any_child(session, content, capfd):
    s = session
    Path(os.environ['WINLINK_PASSWORD_FILE']).write_text(content)
    assert s.pat.run(s.setup().args, station_launcher=s.launch) != 0
    assert 'WINLINK_PASSWORD_FILE must contain one nonempty password line' in capfd.readouterr().err
    assert not s.spawned


@pytest.mark.parametrize('suffix,expected', [('', 'known affected'), ('\n\t=>\t../ptc-go\t(devel)\n', 'unverified')])
def test_crc_metadata_never_claims_a_replacement_is_fixed(suffix, expected):
    from hfmodem.operator import pat
    assert pat.crc_status(BUILD + suffix) == expected


@pytest.mark.parametrize('metadata,expected', [
    (PATCHED_BUILD, 'patched'),
    (BUILD + '\tbuild\t-tags=hfmodem_pat_patched\n', 'known affected'),
    (PATCHED_BUILD.replace('hfmodem_pat_patched', 'other'), 'unverified'),
    (PATCHED_BUILD.replace('hfmodem_pat_patched', 'hfmodem_pat_patched_old'), 'unverified'),
])
def test_patched_build_requires_tag_and_ptc_replacement(metadata, expected):
    from hfmodem.operator import pat
    assert pat.crc_status(metadata) == expected


@pytest.mark.parametrize('platform,protocol,metadata,warns', [
    ('darwin', 'pactor', BUILD, True),
    ('darwin', 'pactor', '', True),
    ('darwin', 'pactor', BUILD + '\t=>\t../ptc-go\t(devel)\n', True),
    ('darwin', 'pactor', PATCHED_BUILD, False),
    ('linux', 'pactor', BUILD, False),
    ('darwin', 'ardop', BUILD, False),
])
def test_macos_pty_warning_continues(session, monkeypatch, capfd, platform, protocol, metadata, warns):
    s = session
    case = s.setup(protocol)
    monkeypatch.setattr(s.pat, 'sys', NS(**{**vars(sys), 'platform': platform}))
    monkeypatch.setattr(s.pat, 'build_metadata', lambda *a, **kw: metadata)
    assert s.pat.run(case.args, station_launcher=s.launch) == 0
    assert any(e['kind'] == 'pat' for e in rows(s.audit))
    error = capfd.readouterr().err
    assert ('stock Pat cannot open the PTY on macOS' in error) == warns
    if warns:
        assert 'contrib/pat/build-pat.sh' in error


@pytest.mark.parametrize('metadata', ['', 'Pat v1.0.0', BUILD.replace('v2.2.4', 'v2.2.5'), BUILD.replace('ptc-go/v2', 'other')])
def test_unverified_metadata(metadata):
    from hfmodem.operator import pat
    assert pat.crc_status(metadata) == 'unverified'


def test_crc_warning_continues(session, capfd):
    assert session.pat.run(session.setup().args, station_launcher=session.launch) == 0
    error = capfd.readouterr().err
    assert 'known affected' in error and 'contrib/pat/build-pat.sh' in error


@pytest.mark.parametrize('metadata,expected', [
    ('', 'unverified'),
    ('Pat v1.0.0', 'unverified'),
    ('pat: go1.24\n\tpath\tgithub.com/la5nta/pat\n'
     '\tbuild\tvcs.revision=unreviewed\n' + BUILD, 'known affected'),
])
def test_unreviewed_or_missing_metadata_starts_normally(session, monkeypatch, metadata, expected, capfd):
    s = session
    monkeypatch.setattr(s.pat, 'build_metadata', lambda *a, **kw: metadata)
    assert s.pat.run(s.setup().args, station_launcher=s.launch) == 0
    assert any(e['kind'] == 'pat' for e in rows(s.audit))
    assert f'warning: Pat ptc-go CRC handling is {expected}' in capfd.readouterr().err


@pytest.mark.parametrize('failure', [
    FileNotFoundError('go'), subprocess.TimeoutExpired('go', 5),
    UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid metadata'),
])
def test_missing_go_or_unreadable_metadata_is_unverified(monkeypatch, failure):
    from hfmodem.operator import pat
    def unavailable(*args, **kwargs):
        raise failure
    monkeypatch.setattr(subprocess, 'run', unavailable)
    assert pat.crc_status(pat.build_metadata('/unused/pat', env={})) == 'unverified'


@pytest.mark.parametrize('protocol,change', [('vara', 'data_port'), ('ardop', 'data_port'), ('ardop', 'ends-nine'), ('pactor', 'disabled'), ('vara', 'host')])
def test_unusable_configuration_is_rejected_before_station(session, protocol, change, capfd):
    s = session
    case = s.setup(protocol)
    text = case.path.read_text()
    if change == 'disabled':
        text = text.replace('enabled = true', 'enabled = false')
    elif change == 'host':
        text = text.replace('host = "vara"', 'host = "vara-managed"')
    elif change == 'ends-nine':
        text = text.replace(str(case.ports[1]), '17009').replace(str(case.ports[2]), '17010')
    else:
        text = text.replace(f'data_port = {case.ports[2]}', f'data_port = {case.ports[2] + 2}')
    case.path.write_text(text)
    assert s.pat.run(case.args, station_launcher=s.launch) != 0
    expected = {'disabled': 'must already be enabled', 'host': 'managed host requires auth_token_file',
                'ends-nine': 'command port not ending in 9', 'data_port': 'data_port = cmd_port + 1'}
    assert expected[change] in capfd.readouterr().err
    assert not s.spawned


def test_station_environment_default(session, monkeypatch):
    s = session
    case = s.setup()
    monkeypatch.setenv('HFMODEM_STATION', str(case.path))
    case.args.station = None
    assert s.pat.run(case.args, station_launcher=s.launch) == 0


@pytest.mark.parametrize('metadata', [BUILD.replace('v2.2.4', 'v2.2.5'), BUILD + '\t=>\t../ptc-go\t(devel)\n'])
def test_unverified_crc_warns_and_continues(session, monkeypatch, metadata, capfd):
    s = session
    monkeypatch.setattr(s.pat, 'build_metadata', lambda *a, **kw: metadata)
    assert s.pat.run(s.setup().args, station_launcher=s.launch) == 0
    assert 'unverified' in capfd.readouterr().err


@pytest.mark.parametrize('mode', ['wrong-owner', 'die-after-ready'])
def test_readiness_races_fail_closed(session, monkeypatch, mode, capfd):
    s = session
    monkeypatch.setenv('HFMODEM_PAT_TEST_STATION_MODE', mode)
    assert s.pat.run(s.setup().args, station_launcher=s.launch) != 0
    error = capfd.readouterr().err
    assert ('station readiness ownership mismatch' if mode == 'wrong-owner' else
            'station exited') in error


def test_signal_during_startup_still_reaps_station(session, monkeypatch):
    s = session
    monkeypatch.setenv('HFMODEM_PAT_TEST_STATION_MODE', 'delay')
    with interrupt_when(lambda: bool(s.spawned), signal.SIGINT):
        assert s.pat.run(s.setup().args, station_launcher=s.launch) != 0
    assert s.spawned[0][2].poll() is not None
    assert not any(e['kind'] == 'pat' for e in rows(s.audit))


def test_replacement_alias_is_preserved_and_reported(session, monkeypatch, capfd):
    s = session
    monkeypatch.setenv('HFMODEM_PAT_TEST_MODE', 'replace-alias')
    case = s.setup()
    try:
        assert s.pat.run(case.args, station_launcher=s.launch) != 0
        assert os.readlink(case.alias) == '/another-owner'
        assert str(case.alias) in capfd.readouterr().err
    finally:
        if os.path.lexists(case.alias):
            case.alias.unlink()


def test_ignored_station_signals_escalate_and_failed_alias_proof_fails(session, monkeypatch):
    s = session
    monkeypatch.setenv('HFMODEM_PAT_TEST_STATION_MODE', 'ignore')
    case = s.setup()
    try:
        assert s.pat.run(case.args, station_launcher=s.launch,
                         limits=s.pat.Limits(station=.2, terminate=.2, kill=2)) != 0
        assert s.spawned[0][2].poll() is not None
    finally:
        if os.path.lexists(case.alias):
            case.alias.unlink()


def test_pat_spawn_failure_still_retires_station(session):
    s = session
    case = s.setup()
    def refused(*args, **kwargs):
        raise OSError('cannot execute Pat')
    assert s.pat.run(case.args, station_launcher=s.launch, pat_launcher=refused) != 0
    assert not os.path.lexists(case.alias)
    assert s.spawned[0][2].poll() is not None


def test_proof_checks_real_listeners_alias_and_temp_tree(session):
    s = session
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        alias = s.root / 'owned-alias'
        alias.symlink_to('/another-owner')
        processes = NS(table=lambda: {123: object()})
        port = listener.getsockname()[1]
        failures = s.pat.prove_cleanup(processes, [port], [str(alias)], s.root)
        assert len(failures) == 4
        assert all(any(value in failure for failure in failures) for value in
                   ('pid 123', f'port {port}', str(alias), str(s.root)))
        assert alias.is_symlink()


def test_scoping_preserves_station_rig_audio_and_runtime_options(monkeypatch, tmp_path):
    from dataclasses import replace
    from hfmodem.core import config
    from hfmodem.operator import pat
    from hfmodem.tests.station.test_process import configuration
    selected = config.ProtocolConfig(enabled=True, host='ptc', listen=True, options={'csdelay': 5})
    original = replace(configuration(), protocols={'pactor': selected,
        'vara': config.ProtocolConfig(enabled=True, host='vara', cmd_port=17000, data_port=17001)})
    monkeypatch.setattr(config, 'load', lambda *a, **kw: original)
    scoped = pat.scoped_config(tmp_path / 'station.toml', 'pactor')
    assert scoped.station is original.station and scoped.rig is original.rig and scoped.audio is original.audio
    assert scoped.protocols == {'pactor': selected}
    assert original.protocols['vara'].enabled


def test_password_file_required_even_if_environment_password_exists(session, monkeypatch):
    monkeypatch.delenv('WINLINK_PASSWORD_FILE')
    assert session.pat.run(session.setup().args, station_launcher=session.launch) != 0
    assert not session.spawned


def test_pat_can_prompt_from_its_separate_process_group(session, monkeypatch):
    s = session
    answer = s.root / 'answer'
    answer.write_text('confirmed\n')
    monkeypatch.setenv('HFMODEM_PAT_TEST_MODE', 'prompt')
    with answer.open() as stream:
        monkeypatch.setattr(sys, 'stdin', stream)
        assert s.pat.run(s.setup().args, station_launcher=s.launch) == 0
    assert any(e['kind'] == 'prompt-confirmed' for e in rows(s.audit))


def test_startup_death_before_ready_still_proves_configured_alias_gone(session, monkeypatch, capfd):
    s = session
    case = s.setup()
    monkeypatch.setenv('HFMODEM_PAT_TEST_STATION_MODE', 'orphan-before-ready')
    try:
        assert s.pat.run(case.args, station_launcher=s.launch) != 0
        assert str(case.alias) in capfd.readouterr().err
    finally:
        if os.path.lexists(case.alias):
            case.alias.unlink()


@pytest.mark.parametrize('mode', ['', 'orphan-before-ready'])
def test_automatic_pty_name_is_known_even_before_readiness(session, monkeypatch, mode, capfd):
    s = session
    case = s.setup()
    case.path.write_text(case.path.read_text().replace(f'pty = "{case.alias}"\n', ''))
    monkeypatch.setenv('HFMODEM_PAT_TEST_STATION_MODE', mode)
    status = s.pat.run(case.args, station_launcher=s.launch)
    alias = Path(s.spawned[0][1]['HFMODEM_PAT_PTY'])
    try:
        if mode:
            assert status != 0 and str(alias) in capfd.readouterr().err
        else:
            assert status == 0 and not os.path.lexists(alias)
    finally:
        if os.path.lexists(alias):
            alias.unlink()


def test_relative_pat_binary_path(session, monkeypatch):
    s = session
    case = s.setup()
    monkeypatch.chdir(s.root)
    case.args.pat_bin = Path('./pat')
    assert s.pat.run(case.args, station_launcher=s.launch) == 0


def test_pat_binary_from_relative_path_entry(session, monkeypatch):
    s = session
    case = s.setup()
    directory = s.root / 'cwd'
    directory.mkdir()
    monkeypatch.chdir(directory)
    monkeypatch.setenv('PATH', os.pathsep.join(('..', os.environ['PATH'])))
    case.args.pat_bin = Path('pat')
    assert s.pat.run(case.args, station_launcher=s.launch) == 0


def test_relative_pactor_alias_is_absolute_for_station_and_pat(session, monkeypatch):
    s = session
    case = s.setup()
    case.path.write_text(case.path.read_text().replace(str(case.alias), 'ptc'))
    monkeypatch.chdir(s.root)
    assert s.pat.run(case.args, station_launcher=s.launch) == 0
    record = next(e for e in rows(s.audit) if e['kind'] == 'pat')
    assert record['config']['pactor']['path'] == str(case.alias)
    station = next(e for e in rows(s.audit) if e['kind'] == 'station')
    assert station['ptys']['pactor'] == str(case.alias)
    assert 'pty = "ptc"' in case.path.read_text()
    assert not os.path.lexists(case.alias)


def test_process_inventory_and_signals_are_scoped_to_owned_groups(monkeypatch):
    from hfmodem.operator import pat
    processes = pat._Processes({})
    child = NS(pid=700, poll=lambda: None)
    processes.register(child)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: NS(returncode=0, stderr='',
        stdout=f'{os.getpid()} {os.getpgrp()}\n700 700\n701 700\n702 702\n'))
    assert processes.table() == {700: 700, 701: 700}
    signalled = []
    monkeypatch.setattr(os, 'killpg', lambda group, sig: signalled.append((group, sig)))
    processes.signal(signal.SIGTERM)
    assert signalled == [(700, signal.SIGTERM)]


@pytest.mark.parametrize('consume', [False, True])
def test_stdin_backpressure_resumes_and_shutdown_is_bounded(tmp_path, monkeypatch, consume):
    from hfmodem.operator import pat
    payload = b'a' * 65536 + b'b' * 65536 + b'c' * 65536
    source = tmp_path / 'input'
    source.write_bytes(payload)
    read_fd, write_fd = os.pipe()
    with source.open('rb') as stream, os.fdopen(read_fd, 'rb', buffering=0) as reader, \
            os.fdopen(write_fd, 'wb', buffering=0) as pipe:
        monkeypatch.setattr(sys, 'stdin', stream)
        io = pat._IO()
        try:
            io.attach_input(pipe)
            os.set_blocking(reader.fileno(), False)
            filled = 0
            while True:
                try:
                    filled += os.write(pipe.fileno(), b'x' * 65536)
                except BlockingIOError:
                    break
            io.pump(timeout=0)
            assert len(io.input_pending) == 65536
            assert stream.fileno() not in io.selector.get_map()
            for _ in range(3):
                io.pump(timeout=0)
            assert len(io.input_pending) == 65536
            if consume:
                received = bytearray()
                deadline = time.monotonic() + 5
                while not pipe.closed and time.monotonic() < deadline:
                    io.pump(timeout=.001)
                    try:
                        received.extend(os.read(reader.fileno(), 65536))
                    except BlockingIOError:
                        pass
                assert pipe.closed and io.input_eof
                while data := os.read(reader.fileno(), 65536):
                    received.extend(data)
                assert received == b'x' * filled + payload
        finally:
            start = time.monotonic()
            io.close()
            assert time.monotonic() - start < 1
        assert pipe.closed
        assert os.get_blocking(stream.fileno())


def test_output_overflow_is_bounded_counted_and_shared_flags_preserved(monkeypatch):
    from hfmodem.operator import pat
    read_fd, write_fd = os.pipe()
    try:
        # Model stdout and stderr redirected to the same open file description.
        with os.fdopen(os.dup(write_fd), 'wb', buffering=0) as out, \
                os.fdopen(os.dup(write_fd), 'wb', buffering=0) as err, \
                monkeypatch.context() as capture:
            capture.setattr(sys, 'stdout', out)
            capture.setattr(sys, 'stderr', err)
            entered = {name: threading.Event() for name in ('stdout', 'stderr')}
            release = threading.Event()
            def blocked_write(fd, data):
                entered[bytes(data).decode()].set()
                release.wait()
                return len(data)
            io = pat._IO(writer=blocked_write)
            try:
                for name in ('stdout', 'stderr'):
                    io.write(name, name.encode())
                    assert entered[name].wait(2)
                    io.write(name, b'y' * (io.output_limit * 2))
                    assert io.output[name].qsize() == io.output[name].maxsize
                    assert io.dropped[name] == io.output_limit
                io.pump(timeout=0)
            finally:
                io.close()
                release.set()
                for thread in io.output_threads:
                    thread.join(2)
            assert not any(thread.is_alive() for thread in io.output_threads)
            assert all(output.empty() for output in io.output.values())
            assert io.dropped['stdout'] == io.output_limit * 2
            assert os.get_blocking(out.fileno()) and os.get_blocking(err.fileno())
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_stalled_stdout_keeps_stderr_and_drop_warning_live(capfdbinary):
    from hfmodem.operator import pat
    entered, release, reported = threading.Event(), threading.Event(), threading.Event()
    blocked = []
    error = b'hfmodem pat: cleanup failed: test error\n'
    def writer(fd, data):
        if bytes(data) == b'blocked stdout':
            blocked.append(threading.current_thread())
            entered.set()
            release.wait()
            return len(data)
        size = os.write(fd, data)
        if bytes(data) == error:
            reported.set()
        return size
    io = pat._IO(writer=writer)
    try:
        io.write('stdout', b'blocked stdout')
        assert entered.wait(2)
        io.write('stdout', b'x' * (io.output_limit * 2))
        assert io.dropped['stdout'] == io.output_limit
        io.write('stderr', error)
        assert reported.wait(2)
    finally:
        try:
            start = time.monotonic()
            io.close()
            elapsed = time.monotonic() - start
            captured = capfdbinary.readouterr()
        finally:
            release.set()
            for thread in blocked:
                thread.join(2)
    assert elapsed < 1
    assert error in captured.err
    assert b'output bytes dropped:' in captured.err
    assert not any(thread.is_alive() for thread in blocked)
