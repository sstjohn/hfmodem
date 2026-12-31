# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Independent entrances, real Unix sockets, no modem or system account setup."""
import base64
from contextlib import contextmanager, ExitStack
import io
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

from hfmodem import cli
from hfmodem.bbs import shared
from hfmodem.bbs.client import Remote
from hfmodem.bbs.config import BBSConfig
from hfmodem.bbs.frontends.local import run
from hfmodem.bbs.keys import identity, manage, public_key, read_keys
from hfmodem.bbs.model import BusyError
from hfmodem.bbs.service import Service, open_service
from hfmodem.tests.bbs.test_core import Game
from hfmodem.tests.contact.test_vchat import Desk


def example_key():
    return b'ssh-ed25519 ' + base64.b64encode(b'\0\0\0\x0bssh-ed25519\0\0\0\x20' + os.urandom(32))


@pytest.mark.parametrize('bad', ['W1A\n', 'W1A\rW1B', ' W1A', 'W1A"who', 'W1A;id', 'W1A$X',
                                 'W1A@', 'W1ß', 'W1A,pty', '', 'W1A\x1b'])
def test_strict_name(bad):
    for station in (False, True):
        with pytest.raises(ValueError):
            identity(bad, station)


def test_invalid_callsign():
    for bad in ('W1A-17', '1234', 'station', 'W1ABC-00'):
        with pytest.raises(ValueError):
            identity(bad, False)


def test_single_public_record():
    key = example_key()
    assert public_key(key + b' a label\n') == key.split()[1].decode()
    for bad in (b'command="who" ' + key, key + b'\n' + key, key + b'\rX', key + b' \x1b',
                key + b'==', key[:-1], b'ssh-ed25519 ' + b'A' * 68, key + b'\n\n'):
        with pytest.raises(ValueError):
            public_key(bad)


def test_invalid_sharing_settings(tmp_path):
    for options in (dict(socket=tmp_path / 's', ssh_user='bbs'), dict(ssh_user='bbs'),
                    dict(ssh_limit=True), dict(ssh_limit=33), dict(ssh_host='-oBatchMode=no'),
                    dict(entrance='SSH')):
        with pytest.raises(ValueError):
            BBSConfig(state_root=tmp_path, **options)


def test_unsupported_platform(monkeypatch, capsys):
    monkeypatch.setattr(shared.sys, 'platform', 'win32')
    assert cli.main(['bbs', 'serve', '--config', 'unused']) == 2
    assert 'macOS or Linux' in capsys.readouterr().err


def until(predicate, timeout=5):
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > end:
            raise AssertionError('BBS did not settle')
        time.sleep(.01)


@pytest.fixture
def address():
    # A socket path holds about 100 characters, and TMPDIR alone can take them all.
    with tempfile.TemporaryDirectory(dir='/tmp') as folder:
        yield Path(folder) / 'board'


@contextmanager
def serving(config):
    with Service(config, games={'zork': Game}) as board:
        server = shared.Server(board)
        worker = threading.Thread(target=server.serve)
        worker.start()
        try:
            until(config.address.is_socket)
            yield server
        finally:
            server.stopping = True
            worker.join(4)
            assert not worker.is_alive()


def wait_for(core, predicate):
    def poll():
        core.tick()
        return predicate()
    until(poll)


def answer(core, text=None):
    sid = core.session.id
    if text is not None:
        assert core.input(sid, 'line', text)
    result = []

    def settled():
        if events := core.poll(sid):
            event, = events
            result.append(event.text)
            core.output_done(sid, event.output_id)
        return core.session.state != 'loading' and not core.message_ui.busy and not core.mail.busy

    wait_for(core, settled)
    return '\n'.join(result)


def add(config, name, station=False):
    file = config.state_root / 'sample.pub'
    file.write_bytes(example_key() + b' comment\n')
    manage(config, SimpleNamespace(action='add', name=name, station=station, file=file))
    key = list(read_keys(config).values())[-1]
    return dict(role=key.role, name=key.name, token=key.token)


@pytest.mark.posix_only('Unix peer credentials and socket permissions')
def test_people_station_revocation_and_radio_priority(address, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setenv('HFMODEM_STATION', str(tmp_path / 'station.toml'))
    config = BBSConfig(state_root=tmp_path, socket=address, ssh_user='bbs', ssh_limit=2)
    tmp_path.chmod(0o700)
    uid = os.geteuid() + 1
    monkeypatch.setattr(shared.pwd, 'getpwnam', lambda _: SimpleNamespace(pw_uid=uid))
    path = tmp_path / 'bbs.toml'
    path.write_text(f'[bbs]\nstate_root="."\nsocket="{address}"\nssh_user="bbs"\n')
    keyfile = tmp_path / 'personal.pub'
    keyfile.write_bytes(example_key())
    cmd = ['bbs', 'keys', '--config', str(path)]
    assert cli.main([*cmd, 'add', 'w1abc', str(keyfile)]) == 0
    assert cli.main([*cmd, 'add', '--station', 'other', str(keyfile)]) == 2
    key, = read_keys(config).values()
    first = dict(name='W1ABC', role='person', token=key.token)
    other = add(config, 'W1ABC')
    second, third = add(config, 'K2XYZ'), add(config, 'K3XYZ')
    station = add(config, '20m', True)
    assert cli.main([*cmd, 'list']) == 0
    assert first['token'] not in capsys.readouterr().out
    lines = (tmp_path / 'authorized_keys').read_text().splitlines()
    assert len(lines) == 5 and all(line.startswith('restrict,pty,command="exec /usr/bin/env -i ') for line in lines)
    assert all('comment' not in line for line in lines)
    assert (tmp_path / 'authorized_keys').stat().st_mode & 0o777 == 0o600
    with serving(config) as server, ExitStack() as stack:
        assert address.stat().st_mode & 0o777 == 0o660
        with pytest.raises(BusyError):
            with Remote(config, first):
                pytest.fail('operator UID cannot claim an SSH token')
        monkeypatch.setattr(shared, 'peer_uid', lambda _: uid + 1)
        with pytest.raises(BusyError):
            with Remote(config, first):
                pytest.fail('unrelated UID accepted')
        monkeypatch.setattr(shared, 'peer_uid', lambda _: uid)
        with pytest.raises(BusyError):
            with Remote(config, dict(first, name='K9BAD')):
                pytest.fail('changed identity accepted')
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(2)
            sock.connect(str(address))
            sock.sendall(shared.packet(dict(station, token=first['token'])))
            assert 'error' in json.loads(sock.recv(1024))
        with Remote(config, first) as attack:
            attack.open('K9BAD')
            wait_for(attack, lambda: not attack.available)
            assert not server.service.callers
        a = stack.enter_context(Remote(config, first))
        b = stack.enter_context(Remote(config, second))
        with pytest.raises(BusyError, match='already'):
            with Remote(config, other):
                pytest.fail('two visits for the same call')
        with pytest.raises(BusyError, match='full'):
            with Remote(config, third):
                pytest.fail('too many SSH callers')
        a.open('W1ABC')
        b.open('K2XYZ')
        assert 'Main:' in answer(a) and 'Main:' in answer(b)
        for line in ('AREA general', 'POST Test', 'Bad\x1b[31m', 'Hello', '.send'):
            output = answer(a, line)
        assert 'Posted' in output
        radio = stack.enter_context(Remote(config, station))
        wait_for(radio, lambda: radio.available)
        for line in ('MAIL SEND bbs:W1ABC Members', 'Meet at noon', '/EX', 'Y'):
            output = answer(b, line)
        assert 'Filed 1' in output
        assert 'Main:' in answer(b, 'Q')
        radio.open('W1ABC', mode='ssh')
        assert 'Main:' in answer(radio)
        assert 'No such mail' in answer(radio, 'MAIL READ 1')
        assert 'Meet at noon' in answer(a, 'MAIL READ 1')
        radio.close(radio.session.id, 'QSY')
        radio.open('W4DEF', mode='vchat')
        assert 'Main:' in answer(radio)
        answer(radio, 'area general')
        output = answer(radio, 'read 1')
        assert 'W1ABC [SSH]' in output and 'Hello' in output and 'Bad' not in output and '\x1b' not in output
        assert any(c.session.entrance == '20m' and c.session.peer == 'W4DEF' for c in server.service.callers)
        start = time.monotonic()
        for _ in range(1000):
            radio.tick()
        assert time.monotonic() - start < .25
        radio.close(radio.session.id, 'QSY')
        assert 'Main:' in answer(b, '?')
        assert cli.main([*cmd, 'remove', first['token'][:12]]) == 0
        wait_for(a, lambda: not a.available)
        assert 'no longer approved' in a.session.pending[0].text
        assert 'Main:' in answer(b, '?')
        with Remote(config, other) as replacement:
            replacement.open('W1ABC')
            assert 'Main:' in answer(replacement)


@pytest.mark.posix_only('Unix socket console')
def test_console_loss_preserves_chat_and_reconnects(address, tmp_path):
    config = BBSConfig(state_root=tmp_path / 'state', socket=address, title='Real board')
    path = tmp_path / 'bbs.toml'
    path.write_text(f'[bbs]\nsocket="{address}"\nentrance="40m"\n')
    with open_service(path) as remote:
        with serving(config):
            wait_for(remote, lambda: remote.available)
            assert remote.config.title == 'Real board' and remote._available()[0][0] == 'zork'
            desk = Desk(mailbox=tmp_path / 'mail', session_options=dict(bbs_core=remote))
            desk.flow.dial = 14_105_750
            desk.hear('CONNECTED W9SSJ N0BBS 500')
            desk.receive('BBS')
            assert desk.session.bbs.active
            until(lambda: desk.tick() or any('Main:' in line for line in desk.texts))
            assert 'B' in desk.flow.services
        try:
            until(lambda: desk.tick() or any('Chat is still open' in line for line in desk.texts))
            assert 'B' not in (desk.flow.services or '')
            assert desk.host.client.connected and not desk.session.bbs.active
            desk.receive('hello again')
            assert any('hello again' in line for line in desk.said)
            with serving(config):
                until(lambda: desk.tick() or 'B' in (desk.flow.services or ''))
                desk.receive('BBS')
                until(lambda: desk.tick() or sum('Main:' in line for line in desk.texts) == 2)
        finally:
            desk.host.client.close()


@pytest.mark.posix_only('Unix socket terminal')
def test_local_terminal_discovers_board_and_shutdown(address, tmp_path):
    config = BBSConfig(state_root=address.parent, title='Shared')
    path = tmp_path / 'local.toml'
    path.write_text(f'[bbs]\nstate_root="{address.parent}"\n')
    with ExitStack() as stack:
        with serving(config):
            with open_service(path, local=True) as terminal:
                output = io.StringIO()
                run(terminal, 'LOCAL', incoming=io.StringIO('D\nG\n'), outgoing=output)
                assert 'Shared' in output.getvalue() and 'zork' in output.getvalue()
            terminal = stack.enter_context(open_service(path, local=True))
            terminal.open('LOCAL')
            assert 'Main:' in answer(terminal)
        wait_for(terminal, lambda: not terminal.available)
        assert 'Goodbye' in terminal.session.pending[0].farewell
    with open_service(path) as solo:
        assert isinstance(solo, Service)


@pytest.mark.posix_only('Unix socket left behind')
def test_killed_board_leaves_the_console_its_own(address, tmp_path):
    path = tmp_path / 'local.toml'
    path.write_text(f'[bbs]\nstate_root="{address.parent}"\n')
    with socket.socket(socket.AF_UNIX) as dead:
        dead.bind(str(BBSConfig(state_root=address.parent).address))
    assert BBSConfig(state_root=address.parent).address.is_socket()
    with open_service(path) as solo:
        assert isinstance(solo, Service)


def stand_in():
    with open_service(sys.argv[1]) as radio:
        for line in sys.stdin:
            text = line.strip()
            if text == 'enter':
                wait_for(radio, lambda: radio.available)
                radio.open(sys.argv[2], mode='vchat')
                output = answer(radio)
            elif text == 'lost':
                wait_for(radio, lambda: radio.session.state == 'closed')
                output = radio.session.pending[0].text
                radio.close(radio.session.id)
            else:
                output = answer(radio, text)
            print(json.dumps(output), flush=True)


@pytest.mark.posix_only('Unix socket in independent station processes')
def test_two_radio_processes_restart_and_share_messages(address, tmp_path):
    config = BBSConfig(state_root=tmp_path / 'board', socket=address)

    def start(name, peer):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        path = folder / 'bbs.toml'
        path.write_text(f'[bbs]\nsocket="{address}"\nentrance="{name}"\n')
        proc = subprocess.Popen([sys.executable, __file__, str(path), peer], text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=dict(os.environ, HFMODEM_DATA_DIR=str(folder)))
        stack.enter_context(proc)
        stack.callback(stop, proc)
        return proc

    def stop(proc):
        proc.stdin.close()
        proc.wait(5)

    def say(proc, command):
        print(command, file=proc.stdin, flush=True)
        assert select.select([proc.stdout], [], [], 8)[0]
        return json.loads(proc.stdout.readline())

    with ExitStack() as stack:
        with serving(config):
            a, b = start('40m', 'W1ABC'), start('20m', 'K2XYZ')
            for proc in (a, b):
                assert 'Main:' in say(proc, 'enter')
            for text in ('area general', 'post Cross', 'From one radio', '.send'):
                output = say(a, text)
            assert 'Posted' in output
            stop(a)
            say(b, 'area general')
            assert 'W1ABC [40m]' in say(b, 'read 1')
            a = start('40m', 'W1ABC')
            assert 'Main:' in say(a, 'enter')
            a.kill()
            a.wait(3)
            assert 'M areas' in say(b, '?')
            a = start('40m', 'W1ABC')
            assert 'Main:' in say(a, 'enter')
            with Remote(config, dict(role='local')) as local, Remote(config, dict(role='local')) as guest:
                guest.open('K3ABC')
                assert 'Main:' in answer(guest)
                local.open('LOCAL')
                assert 'Main:' in answer(local)
                answer(local, 'area general')
                assert 'From one radio' in answer(local, 'read 1')
                assert 'Main:' in answer(guest, '?')
        for proc in (a, b):
            assert 'shutting down' in say(proc, 'lost')
        with serving(config):
            for proc in (a, b):
                assert 'Main:' in say(proc, 'enter')
                say(proc, 'area general')
                assert 'From one radio' in say(proc, 'read 1')


if __name__ == '__main__':
    stand_in()
