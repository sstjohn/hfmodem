# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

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

SENTINEL = 'Pat-secret-sentinel-1127'


def inherited_listeners():
    return {int(port): fd for port, fd in
            json.loads(os.environ.get('HFMODEM_PAT_TEST_LISTENERS', '{}')).items()}


def adopt_listeners():
    """Let the real service and fake hosts own sockets reserved by the fixture."""
    listeners = inherited_listeners()
    bind = socket.socket.bind
    def reserved_bind(sock, address):
        if sock.family == socket.AF_INET and address[0] == '127.0.0.1' and address[1] in listeners:
            fd = listeners.pop(address[1])
            # Replace the new socket with the still-bound inherited listener.
            # No close/rebind window, and normal server.close() retires it.
            os.dup2(fd, sock.fileno(), inheritable=False)
            os.close(fd)
            return
        return bind(sock, address)
    socket.socket.bind = reserved_bind
    return listeners


def event(kind, **fields):
    with Path(os.environ['HFMODEM_PAT_TEST_AUDIT']).open('a') as stream:
        stream.write(json.dumps(dict(kind=kind, at=time.monotonic(), **fields)) + '\n')


def end_with_owner():
    """End this process group as soon as the test process that started it is gone.

    Stations and Pat run in sessions of their own, so a worker killed before its
    teardown (a cancelled partition) would otherwise orphan them.
    """
    owner = os.environ.get('HFMODEM_PAT_TEST_OWNER')
    if owner is None or os.getpgrp() != os.getpid():
        return
    def watch():
        while os.getppid() == int(owner):
            time.sleep(.05)
        os.killpg(os.getpid(), signal.SIGKILL)
    threading.Thread(target=watch, daemon=True).start()


def leak_in_group():
    read_fd, write_fd = os.pipe()
    try:
        child = subprocess.Popen([sys.executable, __file__, 'grandchild', str(write_fd)],
                                 pass_fds=(write_fd,), stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(write_fd)
        write_fd = None
        assert os.read(read_fd, 1) == b'R'
        event('grandchild', pid=child.pid, pgid=os.getpgrp())
    finally:
        os.close(read_fd)
        if write_fd is not None:
            os.close(write_fd)


def fake_pat():
    argv = sys.argv[2:]
    assert SENTINEL not in json.dumps([argv, dict(os.environ)])
    assert not any(k.startswith('PAT_') for k in os.environ)
    assert 'WINLINK_PASSWORD' not in os.environ and 'WINLINK_PASSWORD_FILE' not in os.environ
    option = lambda key: argv[argv.index(key) + 1]
    path = Path(option('--config'))
    cfg = json.loads(path.read_text())
    assert cfg.pop('secure_login_password') == SENTINEL
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    assert option('--log') == option('--event-log') == os.devnull
    for name in ('--forms', '--prehooks'):
        assert Path(option(name)).is_relative_to(path.parent)
    assert Path(os.environ['HOME']).is_relative_to(path.parent)
    assert all(Path(os.environ[k]).is_relative_to(path.parent) for k in
               ('XDG_CONFIG_HOME', 'XDG_DATA_HOME', 'XDG_STATE_HOME', 'XDG_CACHE_HOME'))
    Path(option('--mbox')).mkdir(parents=True, exist_ok=True)
    Path(option('--mbox'), 'retained').write_text('mail')
    event('pat', argv=argv, env=dict(os.environ), config=cfg, root=str(path.parent), pid=os.getpid())
    os.write(1, b'Pat stdout\r\n\x00\xff')
    os.write(2, b'Pat stderr\r\n')
    mode = os.environ.get('HFMODEM_PAT_TEST_MODE', '')
    if mode == 'prompt':
        assert sys.stdin.readline() == 'confirmed\n'
        event('prompt-confirmed')
    if mode == 'replace-alias':
        path = Path(cfg['pactor']['path'])
        path.unlink()
        path.symlink_to('/another-owner')
    if mode == 'leak':
        leak_in_group()
    if mode in ('wait', 'ignore', 'flood'):
        def stop(sig, frame):
            event('pat-signal', signal=sig)
            if mode != 'ignore':
                raise SystemExit(128 + sig)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, stop)
        if mode == 'flood':
            for fd in (1, 2):
                for _ in range(256):
                    os.write(fd, b'x' * 8192)
            event('flooded')
        event('waiting')
        while True:
            time.sleep(.02)
    return int(os.environ.get('HFMODEM_PAT_TEST_EXIT', '0'))


def fake_station():
    listeners = adopt_listeners()
    from hfmodem.operator.pat import serve_station
    from hfmodem.station.process import Station
    from hfmodem.tests.station.test_process import FakeAudio, FakeRig
    from hfmodem.shrike.station_runtime import StationPtcRuntime
    from hfmodem.shrike.ptc import PtcHost
    from hfmodem.shrike import onair
    from hfmodem.core import claim

    class Runtime(StationPtcRuntime):
        def _new_transport(self, outdir):
            self.host = PtcHost(mycall='K1ABC')
        def _idle(self):
            while not self._stop.wait(.01):
                self._endpoint.service()
        def _retire_port(self):
            event('ptc-retirement')
            super()._retire_port()
        def stop(self):
            import shutil
            super().stop()
            if self.recovery_root is not None:
                shutil.rmtree(self.recovery_root, ignore_errors=True)

    # The child exercises host/process lifecycle using fake audio and rig.
    # Production native admission is covered separately, without this fixture.
    from hfmodem.core import native_capabilities
    native_capabilities.require_station = lambda: {}

    class FakeStation(Station):
        def __init__(self, *args, **kwargs):
            assert kwargs['graceful_signals'] is True
            super().__init__(*args, **kwargs)
            event('station', env=dict(os.environ), pid=os.getpid(), protocols=list(self.cfg.protocols),
                  ptys={name: p.pty for name, p in self.cfg.protocols.items()})
        def preflight_reference(self):
            return 1
        def preflight_measure(self, ref):
            pass
        def open_audio(self):
            self.audio = FakeAudio([])
        def open_rig(self, **kwargs):
            self.rig = FakeRig([], self.receive)
        def build_arbiter(self):
            self.arbiter = NS(identity=NS(mode='cw'), close=lambda **kw: True, stop=lambda _: None)
        def build_lanes(self):
            if 'pactor' in self.cfg.protocols:
                link = NS(station=self)
                link.runtime = Runtime(link)
                link.stop = link.runtime.stop
                self.lanes['pactor'] = link
            else:
                self.lanes.update({name: NS(stop=lambda: True) for name in self.cfg.protocols})
        def _tick(self):
            self._poll_stop.wait(.02)
        def _signal(self, sig, frame):
            event('station-signal', signal=sig)
            if os.environ.get('HFMODEM_PAT_TEST_STATION_MODE') != 'ignore':
                super()._signal(sig, frame)
        def run(self, *, on_ready):
            def ready(owner):
                assert not listeners, 'station did not adopt all reserved listeners'
                if os.environ.get('HFMODEM_PAT_TEST_STATION_MODE') == 'orphan-before-ready':
                    os._exit(20)
                if os.environ.get('HFMODEM_PAT_TEST_STATION_MODE') == 'leak':
                    leak_in_group()
                event('ready')
                on_ready(owner)
                if os.environ.get('HFMODEM_PAT_TEST_STATION_MODE') == 'die-after-ready':
                    os._exit(20)
            return super().run(on_ready=ready)

    # TCP host construction needs a real modem; these tests exercise ownership,
    # binding and retirement, with no modem clock behind the disposable sockets.
    from hfmodem.station import hosts
    build_one = hosts._build_one
    class Sockets:
        def __init__(self, p, ardop):
            self.sockets = []
            self.cmd_port, self.data_port = p.cmd_port, p.data_port
            self.control_port = p.cmd_port
            self.p = p
        def start(self):
            import socket
            for port in (self.p.cmd_port, self.p.data_port):
                s = socket.socket()
                self.sockets.append(s)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(('127.0.0.1', port))
                s.listen()
        def stop(self, **kw):
            for s in self.sockets:
                s.close()
            return True
    def build(name, p, station):
        if name == 'pactor':
            return build_one(name, p, station)
        return hosts.Served(name, Sockets(p, name == 'ardop'), ('cmd_port', 'data_port'), True)
    hosts._build_one = build
    onair._p3_warm_readers = lambda: 0
    claim.state_dir = lambda: Path(os.environ['HFMODEM_STATE_DIR'])
    claim.check_devices = lambda *a, **kw: []
    mode = os.environ.get('HFMODEM_PAT_TEST_STATION_MODE')
    if mode == 'die':
        return 19
    if mode == 'wrong-owner':
        os.write(int(sys.argv[4]), json.dumps(dict(phase='ready', pid=1, pgid=1)).encode() + b'\n')
        return 0
    if mode == 'delay':
        time.sleep(.3)
    return serve_station(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), station_factory=FakeStation)


if __name__ == '__main__':
    if sys.argv[1] in ('pat', 'station'):
        end_with_owner()
    if sys.argv[1] == 'supervisor':
        os.environ['HFMODEM_PAT_TEST_OWNER'] = str(os.getpid())
        from hfmodem import cli
        from hfmodem.operator import pat
        pat.build_metadata = lambda *a, **kw: ''
        if os.environ.get('HFMODEM_PAT_TEST_BLOCK_WRITER'):
            class BlockedIO(pat._IO):
                def __init__(self):
                    def blocked_write(fd, data):
                        event('writer-blocked')
                        threading.Event().wait()  # Never returns, even at shutdown.
                    super().__init__(writer=blocked_write)
            pat._IO = BlockedIO
        def launch(station_file, protocol, fd, *, env):
            listeners = inherited_listeners()
            child = subprocess.Popen([sys.executable, __file__, 'station', str(station_file),
                                      protocol, str(fd)], env=env,
                                     pass_fds=(fd, *listeners.values()),
                                     start_new_session=True, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            for listener in listeners.values():
                os.close(listener)
            return child
        args = cli.build_parser().parse_args(sys.argv[2:])
        raise SystemExit(pat.run(args, station_launcher=launch,
                                limits=pat.Limits(disconnect=.3, station=3, terminate=.3, kill=2)))
    if sys.argv[1] == 'pat':
        raise SystemExit(fake_pat())
    if sys.argv[1] == 'station':
        raise SystemExit(fake_station())
    if sys.argv[1] == 'grandchild':
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        os.write(int(sys.argv[2]), b'R')
        os.close(int(sys.argv[2]))
        while True:
            time.sleep(1)
