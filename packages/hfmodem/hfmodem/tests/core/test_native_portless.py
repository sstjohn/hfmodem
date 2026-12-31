# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import os
import socket
import subprocess
import time
from types import SimpleNamespace as NS

import pytest

from hfmodem.core import claim, down, native


def argv(program='rigctld'):
    return [program, '-P', 'NONE', '-m', '1', '--set-conf=ptt_type=None',
            '-T', '127.0.0.1', '-t', '4532']


@pytest.mark.parametrize('platform', ['posix', 'nt'])
@pytest.mark.parametrize('extra', [
    ['-vm1036', '-vrCOM41'], ['--set-conf=rig_pathname=COM41'],
    ['--set-conf', 'rig_pathname=COM41'], ['-C', 'rig_pathname=COM41'],
    ['-Crig_pathname=COM41'], ['--set-conf=ptt_pathname=COM41'],
    ['--set-conf=ptt_type=None,rig_pathname=COM41'], ['-rCOM41'],
    ['--rig-file=COM41'], ['-pCOM41'], ['-v'],
])
def test_ambiguous_portless_argv_cannot_acknowledge_listener(monkeypatch, platform, extra):
    monkeypatch.setattr(native, 'os', NS(**(vars(os) | {'name': platform})))
    monkeypatch.setattr(claim, 'serial_nodes', lambda device: ('device',))
    from hfmodem.core import winclaim
    monkeypatch.setattr(winclaim, 'serial_target', lambda device: 'device')
    command = argv('rigctld.exe' if platform == 'nt' else 'rigctld') + extra
    try:
        observation = native._observation(command, None)
    except claim.ClaimError:
        pass
    else:
        assert observation.listener is None and observation.nodes == ('device',)
    # Even when a caller supplies a device, extra options cannot choose listener evidence.
    assert native._observation(command, 'COM41').listener is None


@pytest.mark.parametrize('platform', ['posix', 'nt'])
def test_only_launcher_portless_form_uses_listener(monkeypatch, platform):
    monkeypatch.setattr(native, 'os', NS(**(vars(os) | {'name': platform})))
    assert native._observation(argv(), None).listener == ('127.0.0.1', 4532)
    with pytest.raises(claim.ClaimError):
        native._observation(['rigctld', '-m1'], None)


@pytest.mark.parametrize('platform', ['posix', 'nt'])
@pytest.mark.parametrize('owners', [set(), {999}, {123, 999}, {123}])
def test_listener_ownership_inventory_is_bound_to_child(monkeypatch, platform, owners):
    monkeypatch.setattr(native, 'os', NS(**(vars(os) | {'name': platform})))
    monkeypatch.setattr(native.time, 'monotonic', lambda: 10.)
    def listeners(port, host, **options):
        assert (host, port) == ('127.0.0.1', 4532)
        assert options['deadline'] == 12 and not options['cancelled']()
        return owners
    monkeypatch.setattr(down, 'listeners', listeners)
    def run(command, **options):
        assert [word for word in command if word not in ('-b', '-w')] == [
            'lsof', '-t', '-nP', '-iTCP:4532', '-sTCP:LISTEN']
        assert 0 < options['timeout'] <= 2
        return subprocess.CompletedProcess(command, 0, '\n'.join(map(str, owners)), '')
    monkeypatch.setattr(native.subprocess, 'run', run)
    child = NS(pid=123, alive=lambda: True)
    assert native._listener_owned(child, ('127.0.0.1', 4532), deadline=12,
                                  cancelled=lambda: False) == (owners == {123})


@pytest.mark.parametrize('platform', ['posix', 'windows'])
@pytest.mark.parametrize('ownership', ['foreign', 'lost-during-reply', 'own'])
def test_live_starting_child_never_acknowledges_occupied_endpoint(monkeypatch, platform, ownership):
    now, inspections = [0.], []
    monkeypatch.setattr(native, 'time', NS(monotonic=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))
    replies = []
    def owned(*args, **kwargs):
        inspections.append(True)
        return ownership == 'own' or ownership == 'lost-during-reply' and len(inspections) == 1
    monkeypatch.setattr(native, '_listener_owned', owned)
    monkeypatch.setattr(native, '_listener_ready', lambda *a, **kw: replies.append(True) or True)
    child = NS(pid=123, alive=lambda: True, _process=None)
    config = dict(argv=argv(), audio=False, nodes=(), listener=('127.0.0.1', 4532))
    observe = native._observe_windows if platform == 'windows' else native._observe_posix
    if ownership == 'own':
        observe(child, config, lambda: False)
        assert len(inspections) == 2 and len(replies) == 1
    else:
        with pytest.raises(native.NativeSpawnError, match='timed out|never answered'):
            observe(child, config, lambda: False)
        assert now[0] <= native.OPEN_TIMEOUT_S
        assert len(replies) == (1 if ownership == 'lost-during-reply' else 0)


@pytest.mark.parametrize('host', ['localhost', '0.0.0.0', '127.0.0.2', '::1'])
def test_listener_address_must_match_launcher(monkeypatch, host):
    command = argv()
    command[7] = host
    with pytest.raises(claim.ClaimError, match='requires a device'):
        native._observation(command, None)


@pytest.mark.parametrize('ending', ['deadline', 'interrupt'])
def test_owner_inventory_does_not_start_outside_budget(monkeypatch, ending):
    monkeypatch.setattr(native.time, 'monotonic', lambda: 12.)
    monkeypatch.setattr(native.subprocess, 'run', lambda *a, **kw: pytest.fail('late inventory'))
    child = NS(pid=123, alive=lambda: True)
    if ending == 'interrupt':
        with pytest.raises(native.NativeSpawnError, match='interrupted'):
            native._listener_owned(child, ('127.0.0.1', 4532), deadline=20, cancelled=lambda: True)
    else:
        assert not native._listener_owned(child, ('127.0.0.1', 4532), deadline=12, cancelled=lambda: False)


def test_windows_owner_table_filters_endpoint_and_returns_owner_pids(monkeypatch):
    import ctypes as C
    import socket
    calls = []
    class Query:
        def __call__(self, data, size, ordered, family, table, reserved):
            calls.append((family, table))
            assert table == 3  # TCP_TABLE_OWNER_PID_LISTENER
            rows = []
            if family == socket.AF_INET:
                for host, port, pid in [('127.0.0.1', 4532, 123), ('127.0.0.2', 4532, 999),
                                        ('0.0.0.0', 4532, 123), ('127.0.0.1', 5555, 888)]:
                    row = down._Tcp4()
                    row.address = int.from_bytes(socket.inet_pton(family, host), 'little')
                    row.port, row.pid = socket.htons(port), pid
                    rows.append(bytes(row))
            # down's table uses the Windows DWORD header (4 bytes).
            payload = len(rows).to_bytes(4, 'little') + b''.join(rows)
            if data is None:
                size._obj.value = max(C.sizeof(down.W.DWORD), len(payload))
                return 122
            C.memmove(data, payload, len(payload))
            return 0
    query = Query()
    monkeypatch.setattr(down.C, 'WinDLL', lambda *a, **kw: NS(GetExtendedTcpTable=query), raising=False)
    monkeypatch.setattr(down.socket, 'getaddrinfo', lambda host, port, **kw: [
        (socket.AF_INET, socket.SOCK_STREAM, 0, '', (host, port))])
    assert down.listeners(4532, '127.0.0.1', deadline=native.time.monotonic() + 1) == {123}
    assert calls == [(socket.AF_INET, 3)] * 2 + [(socket.AF_INET6, 3)] * 2


@pytest.mark.parametrize('ending', ['deadline', 'interrupt'])
def test_windows_table_resize_obeys_observation_budget(monkeypatch, ending):
    now, interrupted, calls = [0.], [False], []
    monkeypatch.setattr(down.time, 'monotonic', lambda: now[0])
    class Query:
        def __call__(self, data, size, *args):
            calls.append(True)
            size._obj.value = 128
            if data is not None:
                now[0] = 12
                interrupted[0] = ending == 'interrupt'
            return 122
    monkeypatch.setattr(down.C, 'WinDLL', lambda *a, **kw: NS(GetExtendedTcpTable=Query()), raising=False)
    with pytest.raises(claim.ClaimError, match='interrupted or timed out'):
        down.listeners(4532, deadline=12, cancelled=lambda: interrupted[0])
    assert len(calls) == 2


def test_owned_listener_requires_a_daemon_of_our_own_shape():
    command = native.x6100_rigctld_argv('rigctld', '/fake/cat3', 19200, 43123)
    observed = native._observation(command, '/fake/cat3')
    assert observed.listener == ('127.0.0.1', 43123)
    assert observed.nodes == claim.serial_nodes('/fake/cat3')
    assert command == ['rigctld', '-m', '3087', '-r', '/fake/cat3', '-s', '19200',
                       '--set-conf=ptt_type=RIG,write_delay=0,timeout=1250,retry=0,timeout_retry=0,'
                       'rts_state=OFF,dtr_state=OFF', '-T', '127.0.0.1', '-t', '43123']
    generic = native.owned_rigctld_argv('rigctld', 3073, '/fake/civ', 115200, 43124)
    assert native._observation(generic, '/fake/civ').listener == ('127.0.0.1', 43124)
    for index, value in ((4, '/other/cat3'), (7, 'ptt_type=RIG'), (9, '0.0.0.0')):
        altered = list(command)
        altered[index] = value
        assert native._observation(altered, '/fake/cat3').listener is None
    assert native._observation(command + ['-v'], '/fake/cat3').listener is None


def test_x6100_listener_alone_does_not_prove_serial_ownership(monkeypatch):
    now = [0.]
    monkeypatch.setattr(native, 'time', NS(monotonic=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))
    monkeypatch.setattr(native, '_child_listener_ready', lambda *a, **kw: True)
    monkeypatch.setattr(native, '_opened', lambda *a: False)
    with pytest.raises(native.NativeSpawnError, match='0.5 s'):
        native._observe_posix(NS(alive=lambda: True, pid=123),
            dict(nodes=('/fake/cat3',), listener=('127.0.0.1', 43123), open_timeout=.5), lambda: False)
    assert now[0] == .5


def test_bounded_nonchild_stop_does_not_signal_reused_pid(monkeypatch):
    monkeypatch.setattr(native.claim, 'process_started', lambda *a, **kw: 'new-owner')
    signals = []
    monkeypatch.setattr(native.os, 'kill', lambda pid, sig: signals.append(sig))
    child = NS(pid=123, started='old-owner', _process=None)
    assert native.end_bounded(child, .5)
    assert signals == [0]


def test_bounded_stop_passes_remaining_deadline_to_identity_and_state(monkeypatch):
    monkeypatch.setattr(native.time, 'monotonic', lambda: 12.)
    deadlines = []
    monkeypatch.setattr(native.os, 'kill', lambda *args: None)
    monkeypatch.setattr(native.claim, 'process_started',
                        lambda pid, **kw: deadlines.append(kw['deadline']) or 'start')
    monkeypatch.setattr(native, '_process_state',
                        lambda pid, **kw: deadlines.append(kw['deadline']) or 'Z')
    assert native.end_bounded(NS(pid=123, started='start', _process=None), .5)
    assert deadlines == [12.5, 12.5]


def test_posix_open_timeout_names_its_probe_history(monkeypatch):
    from hfmodem.core import down_posix
    def listeners(port, *, timeout):
        time.sleep(.05)
        return {1, 2, 3, 4, 5, 6}
    monkeypatch.setattr(down_posix, 'listeners', listeners)
    monkeypatch.setattr(native, '_listener_ready', lambda *a, **kw: pytest.fail('probed a foreign listener'))
    child = NS(pid=123, alive=lambda: True, _process=None, returncode=None)
    config = dict(argv=argv(), audio=False, nodes=(), listener=('127.0.0.1', 45999), open_timeout=.5)
    with pytest.raises(native.NativeSpawnError, match=r'^native open timed out after 0\.5 s: [1-9]\d* owner probes, '
                       r'0 timed out, slowest \d+\.\d\d s, last owners 1, 2, 3, 4 and 2 more, '
                       r'Hamlib answer never seen, child 123 alive$'):
        native._observe_posix(child, config, lambda: False)


def test_windows_listener_timeout_names_its_probe_history(monkeypatch):
    now = [0.]
    monkeypatch.setattr(native, 'os', NS(**(vars(os) | {'name': 'nt'})))
    monkeypatch.setattr(native, 'time', NS(monotonic=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))
    calls = []
    def listeners(port, host, **options):
        calls.append(port)
        now[0] += .3
        return {123} if len(calls) == 1 else {7}
    monkeypatch.setattr(down, 'listeners', listeners)
    monkeypatch.setattr(native, '_listener_ready', lambda *a, **kw: True)
    child = NS(pid=123, alive=lambda: True, _process=None, returncode=None)
    config = dict(argv=argv(), audio=False, nodes=(), listener=('127.0.0.1', 45999))
    with pytest.raises(native.NativeSpawnError, match=r"^rigctld never answered on \('127\.0\.0\.1', 45999\): "
                       r'[1-9]\d* owner probes, 0 timed out, slowest 0\.30 s, last owners 7, '
                       r'Hamlib answer seen, child 123 alive$'):
        native._observe_windows(child, config, lambda: False)


def test_posix_lsof_timeouts_are_counted_in_the_history(monkeypatch):
    from hfmodem.core import down_posix
    def listeners(port, *, timeout):
        time.sleep(.05)
        raise subprocess.TimeoutExpired(['lsof'], timeout)
    monkeypatch.setattr(down_posix, 'listeners', listeners)
    child = NS(pid=123, alive=lambda: True, _process=None, returncode=None)
    config = dict(argv=argv(), audio=False, nodes=(), listener=('127.0.0.1', 45999), open_timeout=.5)
    with pytest.raises(native.NativeSpawnError, match=r'^native open timed out after 0\.5 s: ([1-9]\d*) owner probes, '
                       r'\1 timed out, slowest \d+\.\d\d s, last owners none, Hamlib answer never seen'):
        native._observe_posix(child, config, lambda: False)


def test_a_failing_history_never_replaces_the_timeout_reason(monkeypatch):
    from hfmodem.core import down_posix
    monkeypatch.setattr(down_posix, 'listeners', lambda port, *, timeout: time.sleep(.05) or {1, 'unsortable'})
    child = NS(pid=123, alive=lambda: True, _process=None, returncode=None)
    config = dict(argv=argv(), audio=False, nodes=(), listener=('127.0.0.1', 45999), open_timeout=.5)
    with pytest.raises(native.NativeSpawnError, match=r'^native open timed out after 0\.5 s$'):
        native._observe_posix(child, config, lambda: False)


def test_windows_inventory_timeout_at_the_deadline_carries_the_history(monkeypatch):
    now = [0.]
    monkeypatch.setattr(native, 'os', NS(**(vars(os) | {'name': 'nt'})))
    monkeypatch.setattr(native, 'time', NS(monotonic=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))
    def listeners(port, host, **options):
        now[0] = options['deadline'] + 1
        raise claim.ClaimError('listener inspection interrupted or timed out')
    monkeypatch.setattr(down, 'listeners', listeners)
    child = NS(pid=123, alive=lambda: True, _process=None, returncode=None)
    config = dict(argv=argv(), audio=False, nodes=(), listener=('127.0.0.1', 45999))
    with pytest.raises(native.NativeSpawnError, match=r"^rigctld never answered on \('127\.0\.0\.1', 45999\): "
                       r'1 owner probes, 1 timed out, slowest \d+\.\d\d s, last owners none, '
                       r'Hamlib answer never seen, child 123 alive$') as raised:
        native._observe_windows(child, config, lambda: False)
    assert isinstance(raised.value.__cause__, claim.ClaimError)


@pytest.mark.skipif(os.name != 'posix', reason='Windows asks the system table')
@pytest.mark.parametrize('family, host', [(socket.AF_INET, '127.0.0.1'), (socket.AF_INET6, '::1')])
def test_listener_inventory_names_only_the_listening_process(family, host):
    from hfmodem.core import down_posix
    with socket.socket(family) as server:
        try:
            server.bind((host, 0))
        except OSError:
            pytest.skip(f'{host} is not available')
        server.listen()
        port = server.getsockname()[1]
        with socket.create_connection((host, port)):
            assert down_posix.listeners(port) == {os.getpid()}
    assert down_posix.listeners(port) == set()


@pytest.mark.parametrize('platform', ['posix', 'windows'])
@pytest.mark.parametrize('reply', ['slow', 'silent', 'lost owner'])
def test_k4_open_waits_for_hamlib_and_rechecks_ownership(monkeypatch, platform, reply):
    device = '/fake/usb2'
    command = native.owned_rigctld_argv('rigctld', 2047, device, 38400, 4532)
    timeout = native.rigctld_open_s(command)
    assert timeout == 30
    assert native.rigctld_open_s(native.x6100_rigctld_argv('rigctld', device, 19200, 4532)) == 10
    now, checks = [0.], []
    monkeypatch.setattr(native, 'time', NS(monotonic=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))

    def owned(child, endpoint, *, probes, **kwargs):
        checks.append(now[0])
        probes.count += 1
        probes.owners = {999} if reply == 'lost owner' and len(checks) > 1 else {child.pid}
        return probes.owners == {child.pid}

    def answer(endpoint, *, deadline, cancelled):
        assert deadline == timeout
        now[0] = deadline if reply == 'silent' else 15.
        return reply != 'silent'

    monkeypatch.setattr(native, '_listener_owned', owned)
    monkeypatch.setattr(native, '_listener_ready', answer)
    child = NS(pid=123, alive=lambda: True, _process=None)
    config = dict(argv=command, cat_device=device, open_timeout=timeout, audio=False,
                  nodes=(), listener=('127.0.0.1', 4532))
    observe = native._observe_windows if platform == 'windows' else native._observe_posix
    if reply == 'slow':
        observe(child, config, lambda: False)
        assert checks == [0., 15.]
        return
    with pytest.raises(native.NativeSpawnError) as error:
        observe(child, config, lambda: False)
    reason = str(error.value)
    assert now[0] == timeout and error.value.child is child
    if reply == 'silent':
        assert 'radio did not answer in time on /fake/usb2 at 38400 baud' in reason
        assert "K4's first USB serial port" in reason and "radio's CAT setting" in reason
        assert 'other program' in reason and 'Hamlib 4.6' in reason
        assert 'Hamlib answer never seen, child 123 alive' in reason
    else:
        assert 'radio did not answer' not in reason and 'Hamlib answer seen' in reason
