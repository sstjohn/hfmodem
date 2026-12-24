# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Child-process ownership tests use only an admitted fake and regular files."""
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from types import SimpleNamespace as NS

import pytest

from hfmodem.tests.timing import within

from hfmodem.core import claim, coexist, native, x6100_pc as pc
from hfmodem.tests import hermetic

pytestmark = [pytest.mark.posix_only('X6100 helper uses POSIX claims and process identity')]


def eventually(predicate, timeout=30.):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(.01)
    raise AssertionError('fake process did not reach its expected state')


@pytest.fixture
def fake_daemon(tmp_path, monkeypatch, request):
    monkeypatch.setattr(claim, 'audio_nodes', lambda *a, **kw: ())
    monkeypatch.setenv('HFMODEM_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setenv('HFMODEM_COEXIST_HARNESS', '1')
    monkeypatch.setenv('HFMODEM_COEXIST_RUN', 'x6100-pc-unit')
    monkeypatch.delenv('HFMODEM_OWNER_PID', raising=False)
    monkeypatch.delenv('HFMODEM_OWNER_STARTED', raising=False)
    monkeypatch.delenv('RIG_CLAIMED', raising=False)
    monkeypatch.delenv('HFMODEM_COEXIST_FAULT', raising=False)
    monkeypatch.delenv('HFMODEM_COEXIST_BARRIERS', raising=False)
    binary = tmp_path / 'rigctld'
    binary.write_text(f'#!{sys.executable}\nfrom hfmodem.tests.fake_x6100 import daemon\ndaemon()\n')
    binary.chmod(0o700)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    log = tmp_path / 'daemon.jsonl'
    monkeypatch.setenv('X6100_FAKE_LOG', str(log))
    monkeypatch.setenv('X6100_FAKE_ACTIONS', json.dumps(getattr(request, 'param', {})))
    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1', 0))
        port = reservation.getsockname()[1]
    hermetic.guard.own_port(port)
    monkeypatch.setenv('X6100_FAKE_PORT', str(port))
    hermetic.guard.admit([str(binary)], os.environ)
    endpoint = tmp_path / 'cat3'
    endpoint.touch()
    assert coexist.test_run()
    pc._endpoint(str(endpoint))
    def records():
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines() if line]
    return NS(binary=binary, endpoint=str(endpoint), port=port, records=records, log=log)


@pytest.fixture
def opened(fake_daemon, monkeypatch):
    owned = claim.acquire('test', 'x6100-helper', devices=claim.Devices(cat='none'))
    cat = pc.X6100PcCat(fake_daemon.endpoint, claim_fd=owned, daemon_port=fake_daemon.port, warning=lambda message: None)
    losses = []
    cat.lost = losses.append
    test = NS(cat=cat, fake=fake_daemon, losses=losses, owned=owned)
    extra = open(fake_daemon.endpoint + '.extra', 'w')
    os.set_inheritable(extra.fileno(), True)
    info = os.fstat(extra.fileno())
    test.extra_identity = [info.st_dev, info.st_ino]
    try:
        cat.open()
        yield test
    finally:
        cat._closing = True
        cat._closed.set()
        if cat._helper is not None:
            assert native.end_bounded(cat._helper, 5)
            for stream in (cat._helper.stdin, cat._helper.stdout, cat._helper.stderr):
                if stream:
                    stream.close()
        if cat._daemon is not None:
            assert native.end_bounded(cat._daemon, 5)
        extra.close()
        if test.owned is not None:
            claim.release(test.owned)


def commands(test):
    return [row['command'] for row in test.fake.records() if 'command' in row]


def test_helper_persistent_keys_full_cat_surface_and_daemon_reap(opened):
    t = opened
    assert t.cat.freq() == 7100000
    assert t.cat.mode().passband_hz == 2800
    assert 'X6100' in t.cat.identify()
    assert 'ptt_type=RIG' in t.cat.get_conf('ptt_type')
    t.cat.set_freq(7100000)
    t.cat.set_mode('PKTUSB', 2800)
    t.cat.set_power(5)
    assert 'Level: 0.5' in t.cat.command('l RFPOWER')
    assert 'Status: 0' in t.cat.command('u VOX')
    line = t.cat.keying_line()
    on = line.submit(True, 1)
    assert on.wait(10) and on.state == 'accepted'
    off = line.submit(False, 1)
    assert off.wait(16) and off.state == 'accepted'
    assert line.submit(False, 1) is off
    helper, daemon = t.cat._helper, t.cat._daemon
    t.cat.close()
    assert helper._process.wait(timeout=10) == 0
    assert not native.owner_alive(daemon, deadline=time.monotonic() + 5)
    assert commands(t).count('T 1') == 1 and commands(t).count('T 0') == 1
    assert 't' not in commands(t) and not t.losses


def test_control_pipe_eof_survivor_off_and_owned_daemon_reap(opened):
    t = opened
    line = t.cat.keying_line()
    assert line.submit(True, 5).wait(10)
    helper, daemon = t.cat._helper, t.cat._daemon
    # Disable only the parent's writer; EOF is the same kernel event as parent exit.
    t.cat._closing = True
    t.cat._closed.set()
    t.cat._reader.join(50)
    helper.stdin.close()
    assert helper._process.wait(timeout=20) == 0
    assert not native.owner_alive(daemon, deadline=time.monotonic() + 5)
    assert commands(t).count('T 1') == 1 and commands(t).count('T 0') == 1


def test_helper_sigkill_main_records_loss_then_one_daemon_recovery_off(opened):
    t = opened
    assert t.cat.keying_line().submit(True, 2).wait(10)
    t.cat._helper.kill()
    eventually(lambda: t.losses)
    assert t.cat.failure and 'EOF' in t.losses[0]
    result = t.cat.fatal_cleanup()
    assert 'accepted recovery OFF; RF unknown' in result
    assert t.cat._helper._process.wait(timeout=10) != 0
    assert not native.owner_alive(t.cat._daemon, deadline=time.monotonic() + 5)
    assert commands(t).count('T 1') == 1 and commands(t).count('T 0') == 1


def test_daemon_does_not_inherit_control_pipe_or_main_extra_fd(opened):
    t = opened
    first = t.fake.records()[0]
    assert not any(stat.S_ISFIFO(info[2]) for info in first['fds'].values())
    assert not any(info[:2] == t.extra_identity for info in first['fds'].values())
    assert first['argv'] == native.x6100_rigctld_argv(str(t.fake.binary),
        t.fake.endpoint, 19200, t.cat._daemon.endpoint_port)[1:]
    assert t.cat.keying_line().submit(True, 9).wait(10)
    t.cat.close()
    assert 't' not in commands(t)


def test_live_daemon_claim_cannot_be_adopted_by_a_fresh_launch(opened):
    t = opened
    # Remove the original owner's descriptor. The helper/daemon retain the claim.
    claim.close(t.owned)
    t.owned = None
    with pytest.raises(claim.ClaimBusy):
        claim.acquire('test', 'competing-x6100', devices=claim.Devices(cat_port=t.fake.endpoint))
    assert commands(t).count('T 1') == 0


@pytest.mark.wall_clock
def test_missing_off_uses_three_second_accounting_and_reaps(fake_daemon, monkeypatch):
    monkeypatch.setenv('X6100_FAKE_ACTIONS', json.dumps({'T 0': ['missing'] * 3 + [None]}))
    owned = claim.acquire('test', 'missing-off', devices=claim.Devices(cat='none'))
    cat = pc.X6100PcCat(fake_daemon.endpoint, claim_fd=owned, daemon_port=fake_daemon.port, warning=lambda text: None)
    cat.lost = lambda why: None
    try:
        cat.open()
        line = cat.keying_line()
        assert line.submit(True, 1).wait(10)
        started = time.monotonic()
        off = line.submit(False, 1)
        assert not off.wait(.3) and off.state in ('pending', 'written')
        wait_started = time.monotonic()
        assert off.wait(31) and off.state == 'expired'
        within(time.monotonic() - wait_started, 'off receipt expiring', at_most=3.1)
        within(time.monotonic() - started, 'missing off uses three second accounting and reaps',
               at_least=2.95, at_most=3.4)
        helper, daemon = cat._helper, cat._daemon
        cat.close()
        assert helper._process.wait(timeout=10) == 0
        assert not native.owner_alive(daemon, deadline=time.monotonic() + 5)
        offs = [row for row in fake_daemon.records() if row.get('command') == 'T 0']
        assert len(offs) == 4
        assert all(2.9 <= b['monotonic'] - a['monotonic'] < 3.6 for a, b in zip(offs, offs[1:]))
    finally:
        cat._closing = True
        cat._closed.set()
        for child in (cat._helper, cat._daemon):
            if child:
                assert native.end_bounded(child, 5)
        claim.release(owned)


@pytest.mark.wall_clock
def test_wedged_helper_is_stopped_before_main_takes_recovery(opened):
    t = opened
    assert t.cat.keying_line().submit(True, 3).wait(10)
    os.kill(t.cat._helper.pid, signal.SIGSTOP)
    eventually(lambda: t.losses)
    assert 'heartbeat expired' in t.losses[0]
    result = t.cat.fatal_cleanup()
    assert t.cat._helper._process.wait(timeout=10) == -signal.SIGKILL
    assert 'accepted recovery OFF' in result
    assert commands(t).count('T 0') == 1


def test_owned_daemon_loss_is_fatal_to_live_main(opened):
    t = opened
    assert t.cat.keying_line().submit(True, 8).wait(10)
    t.cat._daemon.kill()
    eventually(lambda: t.losses)
    assert t.cat.failure
    assert t.cat.keying_line().sense() is None
    assert t.cat._helper._process.wait(timeout=10) != 0
    with pytest.raises(pc.RigError, match='restart forbidden'):
        t.cat.open()


PARENT = r'''
import json, os, sys, time
from hfmodem.core import claim, x6100_pc
claim.audio_nodes = lambda *a, **kw: ()
owned = claim.acquire('test', 'killed-main', devices=claim.Devices(cat='none'))
cat = x6100_pc.X6100PcCat(sys.argv[1], claim_fd=owned,
                        daemon_port=int(os.environ['X6100_FAKE_PORT']), warning=lambda msg: None)
cat.lost = lambda why: None
try:
    cat.open()
    receipt = cat.keying_line().submit(True, 6)
    if not receipt.wait(10) or receipt.state != 'accepted':
        raise RuntimeError('fake ON was not accepted')
    print(json.dumps(dict(helper_pid=cat._helper.pid, helper_started=cat._helper.started,
                          daemon_pid=cat._daemon.pid, daemon_started=cat._daemon.started)), flush=True)
    sys.stdin.read()
finally:
    cat.close()
    claim.release(owned)
'''


@pytest.mark.wall_clock
def test_main_sigkill_leaves_helper_to_off_and_reap(fake_daemon, monkeypatch):
    monkeypatch.setenv('X6100_FAKE_ACTIONS', json.dumps({'T 0': ['blocked'] * 3 + [None]}))
    parent = subprocess.Popen([sys.executable, '-c', PARENT, fake_daemon.endpoint],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    helper = daemon = None
    try:
        assert select_ready(parent.stdout, 30), 'parent never published ownership'
        line = parent.stdout.readline()
        assert line, parent.stderr.read().decode()
        info = json.loads(line)
        helper = native.NativeChild(info['helper_pid'], info['helper_started'], None, None, None)
        daemon = native.NativeChild(info['daemon_pid'], info['daemon_started'], None, None, None)
        parent.kill()
        assert parent.wait(timeout=10) == -signal.SIGKILL
        eventually(lambda: any(row.get('command') == 'T 0' for row in fake_daemon.records()))
        with pytest.raises(claim.ClaimBusy):
            claim.acquire('test', 'stale-next-launch', devices=claim.Devices(cat_port=fake_daemon.endpoint))
        assert len([row for row in fake_daemon.records() if 'pid' in row]) == 1
        eventually(lambda: not native.owner_alive(helper, deadline=time.monotonic() + 5), timeout=50.)
        assert not native.owner_alive(daemon, deadline=time.monotonic() + 5)
        keys = [row.get('command') for row in fake_daemon.records()]
        assert keys.count('T 1') == 1 and keys.count('T 0') == 4
        offs = [row for row in fake_daemon.records() if row.get('command') == 'T 0']
        assert all(2.9 <= b['monotonic'] - a['monotonic'] < 3.6 for a, b in zip(offs, offs[1:]))
    finally:
        if parent.poll() is None:
            parent.kill()
        parent.wait(timeout=10)
        for child in (helper, daemon):
            if child:
                assert native.end_bounded(child, 5)
        for stream in (parent.stdin, parent.stdout, parent.stderr):
            stream.close()


def select_ready(stream, timeout):
    import select
    return bool(select.select([stream], [], [], timeout)[0])


@pytest.mark.parametrize('fake_daemon', [{'f': 'blocked'}], indirect=True)
def test_blocked_ordinary_has_no_backlog_and_cancelled_on_never_reaches_daemon(opened, monkeypatch):
    import threading
    t = opened
    result = []
    def read():
        try:
            t.cat.freq()
        except pc.RigError as exc:
            result.append(str(exc))
    thread = threading.Thread(target=read)
    thread.start()
    eventually(lambda: 'f' in commands(t))
    with pytest.raises(pc.RigError, match='busy'):
        t.cat.mode()
    line = t.cat.keying_line()
    # One write carries both, so the ON is still unwritten when its OFF arrives.
    posted = []
    with monkeypatch.context() as held:
        held.setattr(t.cat, '_post', lambda message: posted.append(message) or True)
        on = line.submit(True, 1)
        off = line.submit(False, 1)
    assert [message['on'] for message in posted] == [True, False]
    t.cat._outbox.append(b''.join(json.dumps(message).encode() + b'\n' for message in posted))
    assert on.wait(10) and on.state == 'unknown'
    assert off.wait(16) and off.state == 'accepted'
    thread.join(10)
    assert not thread.is_alive() and result
    assert 'm' not in commands(t) and 'T 1' not in commands(t)
    assert commands(t).count('T 0') == 1


@pytest.mark.parametrize('fake_daemon', [{'T 1': 1.35}], indirect=True)
def test_delayed_old_daemon_reply_cannot_confirm_new_direction(opened):
    t = opened
    line = t.cat.keying_line()
    on = line.submit(True, 1)
    assert on.wait(10) and on.state == 'unknown'
    off = line.submit(False, 1)
    assert off.wait(16) and off.state == 'accepted'
    assert on.state == 'unknown'
    assert commands(t).count('T 1') == 1 and commands(t).count('T 0') == 1


@pytest.mark.wall_clock
@pytest.mark.parametrize('sink', ['warning', 'callback', 'logging'])
def test_blocked_dispatcher_keeps_heartbeats_and_does_not_delay_helper_loss(opened, monkeypatch, sink):
    import threading
    t = opened
    line = t.cat.keying_line()
    assert line.submit(True, 1).wait(10)
    entered, release = threading.Event(), threading.Event()
    def block(*args):
        entered.set()
        release.wait()
    if sink == 'warning':
        t.cat.warning = block
    elif sink == 'logging':
        monkeypatch.setattr(pc.LOG, 'info', block)
    else:
        receipt_class = pc.Receipt
        def receipt(generation, on, **kwargs):
            result = receipt_class(generation, on, **kwargs)
            if not on:
                result.add_done_callback(block)
            return result
        monkeypatch.setattr(pc, 'Receipt', receipt)
    try:
        off = line.submit(False, 1)
        assert entered.wait(50)
        time.sleep(pc.LIVENESS_S + .3)
        assert t.cat._helper._process.poll() is None and not t.losses
        assert commands(t).count('T 0') == 1
        t.cat._helper.kill()
        eventually(lambda: t.losses, timeout=50)
        assert 'EOF' in t.losses[0] and t.cat.failure
        assert not t.cat._post(dict(op='command', id=77, line='f'))
    finally:
        release.set()
        t.cat._dispatcher.join(50)
    assert not t.cat._dispatcher.is_alive()
    assert off.state == 'accepted'


@pytest.mark.wall_clock
@pytest.mark.parametrize('frame', [b'{malformed\n', b'[]\n',
    b'{"op":"key","generation":2,"on":true,"limit_s":0}\n'])
def test_malformed_control_survives_with_one_off_and_daemon_reap(opened, frame):
    t = opened
    assert t.cat.keying_line().submit(True, 1).wait(10)
    with t.cat._outbox_lock:
        t.cat._outbox.append(frame)
    assert t.cat._helper._process.wait(timeout=20) == 0
    eventually(lambda: t.losses)
    assert commands(t).count('T 1') == 1 and commands(t).count('T 0') == 1
    assert not native.owner_alive(t.cat._daemon, deadline=time.monotonic() + 5)
    assert not t.cat._post(dict(op='heartbeat'))


@pytest.mark.wall_clock
def test_invalid_ordinary_header_returns_error_without_stopping_keyed_helper(opened):
    import threading
    t = opened
    line = t.cat.keying_line()
    assert line.submit(True, 1).wait(10)
    pending = dict(id=77, result=None, done=threading.Event())
    t.cat._pending = pending
    try:
        assert t.cat._post(dict(op='command', id=77, line='unsupported'))
        assert pending['done'].wait(50)
        assert pending['result']['state'] == 'transport_error'
        assert t.cat._helper._process.poll() is None and not t.losses
        assert commands(t).count('T 0') == 0
    finally:
        t.cat._pending = None
    assert line.submit(False, 1).wait(16)
    assert t.cat.freq() == 7100000
    assert 'unsupported' not in commands(t) and commands(t).count('T 0') == 1


def test_owned_daemon_opens_when_each_listener_inventory_takes_most_of_a_second(fake_daemon, monkeypatch):
    from hfmodem.core import down_posix
    children = []
    def listeners(port, *, timeout):
        assert port == fake_daemon.port
        time.sleep(min(.8, timeout))
        if timeout < .8:
            raise subprocess.TimeoutExpired(['lsof'], timeout)
        return {children[0].pid}
    monkeypatch.setattr(down_posix, 'listeners', listeners)
    owned = claim.acquire('test', 'slow-inventory', devices=claim.Devices(cat='none'))
    child = None
    try:
        argv = native.x6100_rigctld_argv(str(fake_daemon.binary), fake_daemon.endpoint, 19200, fake_daemon.port)
        child = native.spawn_owned_rigctld(argv, claim_fd=owned, device=fake_daemon.endpoint,
                                           published=children.append)
        assert child.alive()
    finally:
        for started in children:
            assert native.end_bounded(started, 5)
        claim.release(owned)


HELPER_FAILURE = r'''
import sys
sys.stderr.write({flood!r} * {count})
sys.stderr.write('X6100 helper failure: native open timed out after 10 s\n')
raise SystemExit(70)
'''


@pytest.mark.parametrize('count', [0, 4096], ids=['quiet', 'flooding'])
def test_helper_stderr_tail_explains_a_failed_open(fake_daemon, monkeypatch, count):
    spawn = native.spawn_control_helper
    script = HELPER_FAILURE.format(flood='noise ' * 40 + '\n', count=count)
    monkeypatch.setattr(native, 'spawn_control_helper',
                        lambda argv, **kw: spawn([sys.executable, '-c', script], **kw))
    owned = claim.acquire('test', 'helper-failure', devices=claim.Devices(cat='none'))
    cat = pc.X6100PcCat(fake_daemon.endpoint, claim_fd=owned, daemon_port=fake_daemon.port,
                        warning=lambda message: None)
    losses = []
    cat.lost = losses.append
    try:
        with pytest.raises(pc.RigError, match='did not open: [^;]+; helper stderr: '
                           '(?:(?:noise )+ / ){0,2}X6100 helper failure: native open timed out after 10 s'):
            cat.open()
        assert 'native open timed out' in losses[0]
        assert len(cat.failure) < 4096
    finally:
        cat._closing = True
        cat._closed.set()
        if cat._helper is not None:
            assert native.end_bounded(cat._helper, 5)
        claim.release(owned)


def test_generic_cat_uses_external_fake_daemon_without_adopting_it(opened):
    from hfmodem.core.generic_cat import GenericCat
    from hfmodem.core.rigs import RIGS
    t = opened
    driver = GenericCat('127.0.0.1', t.fake.port, profile=RIGS['generic'],
                        claim_fd=t.owned, warning=lambda message: None)
    driver.lost = t.losses.append
    try:
        driver.open()
        assert driver._daemon is None
        assert driver.sole_ptt_owner([])
        assert driver.freq() == 7100000
        assert driver.mode().mode == 'PKTUSB'
        line = driver.keying_line()
        assert line.submit(True, 1).wait(10)
        off = line.submit(False, 1)
        assert off.wait(16) and off.state == 'accepted'
        assert line.submit(False, 1) is off
    finally:
        driver.close()
    assert t.cat._daemon.alive()
    assert commands(t).count('T 1') == 1 and commands(t).count('T 0') == 1
    t.cat.close()
    assert not t.losses
