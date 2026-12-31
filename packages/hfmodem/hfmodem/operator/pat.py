# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Pat owns mail; one supervised station owns its existing modem and host."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import queue
import re
import selectors
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time

from hfmodem.core import config
from hfmodem.core.hostio import one_listener

PTC_MODULE = 'github.com/harenber/ptc-go/v2'
PATCHED_BUILD_TAG = 'hfmodem_pat_patched'
#: The modes Pat reaches as VARA HF, and the widths each calls at.
WIDTHS = {'vara': ('500', '2300', '2750'), 'mercury': ('500', '2300', '2750'),
          'data2g': ('500', '1200', '2300'), 'aether': ('500', '2300'), 'ion': ('2450',), 'ohf2800': ('500', '2800'), 'modem73': ('2400',)}
# What signalling a group says once all in it have ended; the second on macOS, until they are reaped.
_ENDED = ProcessLookupError, PermissionError


@dataclass(frozen=True)
class Limits:
    startup: float = 90
    disconnect: float = 10
    station: float = 45
    terminate: float = 3
    kill: float = 3


class PatError(RuntimeError):
    pass


def child_environment(environ):
    return {k: v for k, v in environ.items()
            if not k.startswith('PAT_') and k not in (
                'WINLINK_PASSWORD', 'WINLINK_PASSWORD_FILE', 'HFMODEM_PAT_PTY', 'ARDOP_DEBUG',
                'PACTOR_DEBUG', 'AGWPE_DEBUG', 'VARA_DEBUG')}


def password_from_file(environ):
    name = environ.get('WINLINK_PASSWORD_FILE')
    if not name:
        raise PatError('set WINLINK_PASSWORD_FILE to the secure-login password file')
    try:
        descriptor = os.open(name, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(descriptor, 'rb') as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OSError('not a regular file')
            raw = stream.read(4097)
        password = raw.removesuffix(b'\n').removesuffix(b'\r').decode('utf-8')
    except (OSError, UnicodeError):
        raise PatError('cannot read WINLINK_PASSWORD_FILE as UTF-8') from None
    if not password or len(raw) > 4096 or any(ord(c) < 32 or ord(c) == 127 for c in password):
        raise PatError('WINLINK_PASSWORD_FILE must contain one nonempty password line')
    return password


def build_metadata(binary, *, env):
    try:
        result = subprocess.run(['go', 'version', '-m', str(binary)], env=env,
                                capture_output=True, text=True, timeout=5)
        return result.stdout if result.returncode == 0 else ''
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return ''


def crc_status(metadata):
    # A replacement belongs to the preceding dependency even when a captured
    # build report contains blank lines between the two records.
    lines = [line.split() for line in metadata.splitlines() if line.strip()]
    tagged = any(fields[:1] == ['build'] and len(fields) == 2
                 and fields[1].startswith('-tags=')
                 and PATCHED_BUILD_TAG in fields[1].removeprefix('-tags=').split(',')
                 for fields in lines)
    for index, fields in enumerate(lines):
        if fields[:3] == ['dep', PTC_MODULE, 'v2.2.4']:
            replacement = index + 1 < len(lines) and lines[index + 1][:1] == ['=>']
            if not replacement:
                return 'known affected'
            if tagged:
                return 'patched'
    return 'unverified'


def pactor_warning(metadata):
    status = crc_status(metadata)
    warning = (f'warning: Pat ptc-go CRC handling is {status}; '
               'for PACTOR data-poll loss see contrib/pat/build-pat.sh\n')
    if sys.platform == 'darwin' and status != 'patched':
        warning += ('warning: stock Pat cannot open the PTY on macOS; '
                    'rebuild with contrib/pat/build-pat.sh and select it with --pat-bin\n')
    return warning


def scoped_config(station_file, protocol, *, environ=None):
    cfg = config.load(station_file, environ=environ)
    p = cfg.protocols.get(protocol)
    if p is None or not p.enabled:
        raise PatError(f'{protocol} must already be enabled in the station file')
    expected = {'pactor': 'ptc', 'data2g': 'vara', 'aether': 'vara', 'ion': 'vara', 'ohf2800': 'vara', 'modem73': 'vara'}.get(protocol, protocol)
    if p.host != expected:
        raise PatError(f'{protocol} needs host = "{expected}"')
    if not cfg.station.mycall:
        raise PatError('station.mycall is required')
    if protocol != 'pactor':
        _check_ports(protocol, (p.cmd_port, p.data_port))
    elif p.pty:
        # Preserve the alias itself (including dangling symlinks), not its target.
        p = replace(p, pty=str(Path(p.pty).expanduser().absolute()))
    scoped = replace(cfg, protocols={protocol: p})
    _bandwidth(scoped, protocol)
    return scoped


def _check_ports(protocol, ports):
    if (len(ports) != 2 or any(type(p) is not int or not 1 <= p <= 65535 for p in ports)
            or ports[1] != ports[0] + 1):
        raise PatError(f'{protocol}: Pat requires data_port = cmd_port + 1 (both explicit)')
    # wl2k-go v1.0.1 OpenTCP increments the last address byte, not the integer port.
    if protocol == 'ardop' and ports[0] % 10 == 9:
        raise PatError('ardop: Pat requires a command port not ending in 9')


def _bandwidth(cfg, protocol):
    value = cfg.protocols[protocol].bandwidth
    if protocol == 'pactor':
        return None
    if widths := WIDTHS.get(protocol):
        if value not in ('', *widths):
            raise PatError(f'{protocol}: bandwidth must be {", ".join(widths[:-1])} or {widths[-1]}')
        return int(value or ('2400' if protocol == 'modem73' else '2300'))
    if value.upper() in ('2400', '2400MAX'):
        return dict(Forced=False, Max=2400)
    match = re.fullmatch(r'(200|500|1000|2000)(MAX|FORCED)?', (value or '500').upper())
    if match is None:
        raise PatError('ardop: bandwidth must be 200, 500, 1000 or 2000, optionally MAX/FORCED, or 2400MAX')
    return dict(Forced=match[2] == 'FORCED', Max=int(match[1]))


def pat_config(cfg, protocol, ready, password):
    out = dict(mycall=cfg.station.mycall, locator=cfg.station.grid,
               secure_login_password=password, listen=[], schedule={}, hamlib_rigs={},
               version_reporting_disabled=True, auto_download_size_limit=-1,
               gpsd=dict(enable_http=False, allow_forms=False, update_locator=False))
    if protocol == 'pactor':
        out['pactor'] = dict(path=str(Path(ready['pty']).absolute()), baudrate=57600)
    else:
        ports = ready['host_ports']
        _check_ports(protocol, ports)
        address = f'127.0.0.1:{ports[0]}'
        if protocol in WIDTHS:
            out['varahf'] = dict(addr=address, bandwidth=_bandwidth(cfg, protocol), rig='', ptt_ctrl=False)
        else:
            out['ardop'] = dict(addr=address, arq_bandwidth=_bandwidth(cfg, protocol),
                ptt_ctrl=False, beacon_interval=0, cwid_enabled=False)
    return out


def pat_command(binary, config_file, root, mbox, protocol, gateway):
    method = 'varahf' if protocol in WIDTHS else protocol
    return [str(binary), '--config', str(config_file), '--mbox', str(mbox),
            '--forms', str(root / 'forms'), '--prehooks', str(root / 'prehooks'),
            '--log', os.devnull, '--event-log', os.devnull,
            'connect', f'{method}:///{gateway.upper()}']


def _manifest(station, protocol, service):
    item = station.hosts.get(protocol)
    ports, pty = [], None
    if item is not None:
        ports = list(item.ports)
        kiss = getattr(item.server, 'kiss_port', None)
        if kiss and kiss not in ports:
            ports.append(kiss)
        if protocol == 'pactor':
            pty = str(item.server.endpoint)
    return dict(pid=os.getpid(), pgid=os.getpgrp(), protocol=protocol,
                ports=[service.port, *ports], host_ports=list(item.ports) if item else [], pty=pty)


def serve_station(station_file, protocol, ready_fd, *, station_factory=None):
    from hfmodem.station.process import Station
    from hfmodem.station.handover import hand_over
    from hfmodem.station.service import BindConflict, Service
    service = None
    def report(phase, **fields):
        message = (json.dumps(dict(phase=phase, **fields)) + '\n').encode()
        if len(message) > 65536:
            raise PatError('station readiness report too large')
        view = memoryview(message)
        while view:
            view = view[os.write(ready_fd, view):]
    try:
        cfg = scoped_config(station_file, protocol)
        if protocol == 'pactor' and not cfg.protocols[protocol].pty:
            cfg = replace(cfg, protocols={protocol: replace(cfg.protocols[protocol],
                          pty=os.environ['HFMODEM_PAT_PTY'])})
        service = Service(station_file)
        try:
            service.bind()
        except BindConflict:
            # The station console, or another program, is on the station's port.
            # Pat talks to the modem's own ports, so this service can be anywhere.
            service = Service(station_file, port=0)
            service.bind()
            hand_over(station_file, confirm=lambda snapshot: False)
        report('bound', pid=os.getpid(), pgid=os.getpgrp(), ports=[service.port])
        if protocol == 'vara':
            from hfmodem.kestrel.host import table_bank
            table_bank.start(path=service.station_file, cfg=cfg)
        station = (station_factory or Station)(cfg, station_file=service.station_file,
                                               graceful_signals=True,
                                               closing_cwid=cfg.station.closing_cwid)
        station.service = service
        service.station = station
        def ready(owner):
            manifest = _manifest(owner, protocol, service)
            item = owner.hosts.get(protocol)
            usable = (owner.is_ready and item is not None and item.keys
                      and protocol in owner.lanes)
            report('ready' if usable else 'failed', **manifest)
            if not usable:
                raise PatError(f'{protocol}: station native host did not become ready')
        return station.run(on_ready=ready)
    except Exception as exc:
        print(f'pat station: {exc}', file=sys.stderr, flush=True)
        return 1
    finally:
        if service is not None:
            service.close()
        os.close(ready_fd)


def launch_station(station_file, protocol, ready_fd, *, env):
    return subprocess.Popen([sys.executable, '-m', 'hfmodem.operator.pat',
                             '--station-child', str(station_file), protocol, str(ready_fd)],
                            env=env, pass_fds=(ready_fd,), start_new_session=True,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class _Processes:
    def __init__(self, env):
        self.env, self.groups = env, set()
        self.children = []

    def register(self, child):
        self.children.append(child)
        self.groups.add(child.pid)

    def table(self):
        # Reap direct children before proving their owned process groups empty.
        for child in self.children:
            child.poll()
        result = subprocess.run(['ps', '-axo', 'pid=,pgid='],
                                env=self.env, capture_output=True, text=True, timeout=2)
        if result.returncode or result.stderr.strip():
            raise PatError('process inventory unavailable')
        rows = {}
        for line in result.stdout.splitlines():
            fields = line.split()
            if len(fields) != 2:
                raise PatError('partial process inventory')
            pid, group = map(int, fields)
            rows[pid] = group
        if os.getpid() not in rows:
            raise PatError('process inventory omitted the supervisor')
        return {pid: group for pid, group in rows.items() if group in self.groups}

    def signal(self, sig):
        for group in self.groups:
            try:
                os.killpg(group, sig)
            except _ENDED:
                pass


class _IO:
    def __init__(self, *, writer=None):
        self.selector = selectors.SelectSelector()
        self.buffer = bytearray()
        self.messages = []
        self.input_fd = self.input_pipe = None
        self.input_blocking = None
        self.input_pending = bytearray()
        self.input_eof = False
        self.output_limit = 256 * 1024
        self.output = {name: queue.Queue(maxsize=self.output_limit // 65536)
                       for name in ('stdout', 'stderr')}
        self.dropped = dict(stdout=0, stderr=0)
        self.output_lock = threading.Lock()
        self.output_closing = threading.Event()
        self.output_stop = threading.Event()
        # The daemon owns duplicates: a stalled write may outlive close(), but
        # must never use a descriptor subsequently reused by the supervisor.
        descriptors = {name: os.dup(stream.fileno()) for name, stream in
                       (('stdout', sys.stdout), ('stderr', sys.stderr))}
        self.output_threads = [threading.Thread(target=self._write_output,
            args=(name, fd, writer or os.write), name=f'pat-{name}', daemon=True)
            for name, fd in descriptors.items()]
        for thread in self.output_threads:
            thread.start()

    def _drop(self, name, size):
        with self.output_lock:
            self.dropped[name] += size

    def write(self, name, data):
        for offset in range(0, len(data), 65536):
            try:
                self.output[name].put_nowait(bytes(data[offset:offset + 65536]))
            except queue.Full:
                self._drop(name, len(data) - offset)
                break

    def _write_output(self, name, fd, writer):
        try:
            while not self.output_stop.is_set():
                try:
                    data = self.output[name].get(timeout=.02)
                except queue.Empty:
                    if self.output_closing.is_set():
                        break
                    continue
                pending = memoryview(data)
                try:
                    while pending and not self.output_stop.is_set():
                        try:
                            size = writer(fd, pending)
                        except BlockingIOError:
                            self.output_stop.wait(.02)
                            continue
                        if size <= 0:
                            break
                        pending = pending[size:]
                except OSError:
                    pass
                self._drop(name, len(pending))
        finally:
            os.close(fd)

    def add(self, stream, target):
        os.set_blocking(stream if isinstance(stream, int) else stream.fileno(), False)
        self.selector.register(stream, selectors.EVENT_READ, target)

    def attach_input(self, pipe):
        # Pat's separate process group cannot read the foreground terminal directly.
        try:
            self.input_fd = sys.stdin.fileno()
            self.input_blocking = os.get_blocking(self.input_fd)
            self.add(self.input_fd, 'stdin')
        except (AttributeError, OSError, ValueError):
            if self.input_fd is not None and self.input_blocking is not None:
                os.set_blocking(self.input_fd, self.input_blocking)
            self.input_fd = None
            pipe.close()
            return
        self.input_pipe = pipe
        os.set_blocking(pipe.fileno(), False)

    def _input_write(self):
        try:
            size = os.write(self.input_pipe.fileno(), self.input_pending)
            del self.input_pending[:size]
        except BlockingIOError:
            return
        except BrokenPipeError:
            self.input_pending.clear()
            self.input_eof = True
            if self.input_fd in self.selector.get_map():
                self.selector.unregister(self.input_fd)
        if not self.input_pending:
            self.selector.unregister(self.input_pipe)
            if self.input_eof:
                self.input_pipe.close()
            else:
                self.selector.register(self.input_fd, selectors.EVENT_READ, 'stdin')

    def pump(self, timeout=.02):
        for key, _ in self.selector.select(timeout):
            if key.data == 'input-write':
                self._input_write()
                continue
            try:
                data = os.read(key.fd, 65536)
            except BlockingIOError:
                continue
            if not data:
                self.selector.unregister(key.fileobj)
                if key.data == 'stdin':
                    self.input_eof = True
                    if not self.input_pending:
                        self.input_pipe.close()
                continue
            if key.data == 'stdin':
                self.selector.unregister(key.fileobj)
                self.input_pending.extend(data)
                if self.input_pipe not in self.selector.get_map():
                    self.selector.register(self.input_pipe, selectors.EVENT_WRITE, 'input-write')
            elif key.data == 'ready':
                self.buffer.extend(data)
                if len(self.buffer) > 65536:
                    raise PatError('station readiness report too large')
                while b'\n' in self.buffer:
                    line, _, tail = self.buffer.partition(b'\n')
                    self.buffer[:] = tail
                    self.messages.append(json.loads(line))
            else:
                self.write(key.data, data)

    def finish_input(self):
        if self.input_fd is not None:
            if self.input_fd in self.selector.get_map():
                self.selector.unregister(self.input_fd)
            os.set_blocking(self.input_fd, self.input_blocking)
            self.input_fd = None
        if self.input_pipe is not None and not self.input_pipe.closed:
            if self.input_pipe in self.selector.get_map():
                self.selector.unregister(self.input_pipe)
            self.input_pipe.close()

    def close(self):
        try:
            self.finish_input()
        finally:
            self.selector.close()
            if any(self.dropped.values()):
                self.write('stderr', ('hfmodem pat: output bytes dropped: '
                           f'{self.dropped}\n').encode())
            self.output_closing.set()
            # Even regular-file writes can stall forever; never wait for them.
            deadline = time.monotonic() + .2
            for thread in self.output_threads:
                thread.join(timeout=max(0, deadline - time.monotonic()))
            self.output_stop.set()
            for name, output in self.output.items():
                while True:
                    try:
                        data = output.get_nowait()
                    except queue.Empty:
                        break
                    self._drop(name, len(data))


def prove_cleanup(processes, ports, ptys, root):
    failures = [f'pid {pid} remains' for pid in sorted(processes.table())]
    for port in sorted(ports):
        with socket.socket() as probe:
            one_listener(probe)
            try:
                probe.bind(('127.0.0.1', port))
                probe.listen(1)
            except OSError:
                failures.append(f'port {port} is not released')
    for pty in ptys:
        if os.path.lexists(pty):
            failures.append(f'PTY alias path {pty} remains or was replaced')
    if root is not None and os.path.lexists(root):
        failures.append(f'temporary path {root} remains')
    return failures


def run(args, *, station_launcher=launch_station, pat_launcher=subprocess.Popen, limits=Limits()):
    if os.name != 'posix':
        print('hfmodem pat uses POSIX pipe selectors, inherited file descriptors and '
              'process-group cleanup; its PACTOR adapter also creates a PTY. '
              'Use the console mail modes on Windows, or run hfmodem pat on macOS/Linux.',
              file=sys.stderr)
        return 2
    env = child_environment(os.environ)
    station_file = Path(args.station or os.environ.get(config.STATION_ENV, 'station.toml')).expanduser().resolve()
    root = station = pat = None
    read_fd = write_fd = None
    io = _IO()
    processes = _Processes(env)
    ports, ptys, failures = set(), set(), []
    signals, previous = [], {}
    status, ready, closing = 1, None, False
    pat_interrupts = 0
    def interrupted(sig, frame):
        signals.append(sig)
    def messages():
        nonlocal ready
        pending, io.messages = io.messages, []
        for message in pending:
            if station is None or message.get('pid') != station.pid or message.get('pgid') != station.pid:
                raise PatError('station readiness ownership mismatch')
            reported = message.get('ports', [])
            if any(type(p) is not int or not 1 <= p <= 65535 for p in reported):
                raise PatError('invalid station readiness ports')
            ports.update(reported)
            if message.get('pty'):
                ptys.add(message['pty'])
            if message['phase'] == 'failed' and not closing:
                raise PatError('station host startup failed')
            if message['phase'] == 'ready':
                if message.get('protocol') != args.protocol:
                    raise PatError('station readiness protocol mismatch')
                ready = message
    def tick():
        io.pump()
        messages()
        if closing:
            interrupt_pat()
    def wait_for(done, seconds, *, shorten=True):
        count = len(signals)
        deadline = time.monotonic() + seconds
        while not done() and time.monotonic() < deadline:
            tick()
            if shorten and len(signals) > count:
                break
    def attempt(fn):
        try:
            return fn()
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            failures.append(f'cleanup failed: {exc}')
            return None
    def group_stop(child, sig):
        if child is not None:
            try:
                os.killpg(child.pid, sig)
            except _ENDED:
                pass
    def interrupt_pat():
        nonlocal pat_interrupts
        while pat_interrupts < (2 if len(signals) > 1 else 1):
            group_stop(pat, signal.SIGINT)
            pat_interrupts += 1
    try:
        password = password_from_file(os.environ)
        cfg = scoped_config(station_file, args.protocol)
        alias = cfg.protocols[args.protocol].pty
        # A child can die after creating its alias but before sending readiness.
        if args.protocol == 'pactor' and alias and not os.path.lexists(alias):
            ptys.add(str(Path(alias).absolute()))
        if not re.fullmatch(r'[A-Za-z0-9]{3,7}(?:-(?:[0-9]|1[0-5]))?', args.gateway):
            raise PatError('gateway must be a callsign, optionally with SSID')
        selected_binary = Path(args.pat_bin).expanduser()
        binary = shutil.which(str(selected_binary.resolve() if selected_binary.exists() else selected_binary),
                              path=env.get('PATH'))
        if binary is None:
            raise PatError('Pat executable not found; use --pat-bin PATH')
        binary = Path(binary).resolve()
        if args.protocol == 'pactor':
            metadata = build_metadata(binary, env=env)
            io.write('stderr', pactor_warning(metadata).encode())
        root = Path(tempfile.mkdtemp(prefix='hfmodem-pat-'))
        root.chmod(0o700)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[sig] = signal.signal(sig, interrupted)
        read_fd, write_fd = os.pipe()
        io.add(read_fd, 'ready')
        station_env = dict(env)
        if args.protocol == 'pactor' and not alias:
            alias = str(root.with_suffix('.ptc'))
            station_env['HFMODEM_PAT_PTY'] = alias
            ptys.add(alias)
        station = station_launcher(station_file, args.protocol, write_fd, env=station_env)
        processes.register(station)
        os.close(write_fd)
        write_fd = None
        for name in ('stdout', 'stderr'):
            io.add(getattr(station, name), name)
        deadline = time.monotonic() + limits.startup
        while ready is None:
            tick()
            if signals:
                raise PatError('station startup interrupted')
            if station.poll() is not None:
                raise PatError(f'station exited before readiness (status {station.returncode})')
            if time.monotonic() >= deadline:
                raise PatError('station startup timed out')
        if station.poll() is not None:
            raise PatError('station exited at readiness')
        payload = pat_config(cfg, args.protocol, ready, password)
        config_file = root / 'config.json'
        descriptor = os.open(config_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(payload, stream)
        del payload, password
        pat_env = dict(env)
        for key, directory in (('HOME', 'home'), ('XDG_CONFIG_HOME', 'config'),
                               ('XDG_DATA_HOME', 'data'), ('XDG_STATE_HOME', 'state'),
                               ('XDG_CACHE_HOME', 'cache')):
            path = root / directory
            path.mkdir(mode=0o700)
            pat_env[key] = str(path)
        for directory in ('forms', 'prehooks'):
            (root / directory).mkdir(mode=0o700)
        argv = pat_command(binary, config_file, root, args.mbox.expanduser().resolve(),
                           args.protocol, args.gateway)
        pat = pat_launcher(argv, env=pat_env, cwd=root, start_new_session=True,
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        processes.register(pat)
        io.attach_input(pat.stdin)
        for name in ('stdout', 'stderr'):
            io.add(getattr(pat, name), name)
        while True:
            tick()
            if station.poll() is not None:
                raise PatError(f'station exited during Pat session (status {station.returncode})')
            if signals or pat.poll() is not None:
                status = pat.returncode if pat.returncode is not None else 1
                break
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        io.write('stderr', f'hfmodem pat: {exc}\n'.encode())
        failures.append('session failed')
    finally:
        closing = True
        attempt(io.finish_input)
        stop_signal = signals[0] if signals else signal.SIGINT
        attempt(interrupt_pat)
        if pat is not None and pat.poll() is None:
            attempt(lambda: wait_for(lambda: pat.poll() is not None,
                                     0 if len(signals) > 1 else limits.disconnect))
        attempt(lambda: group_stop(station, stop_signal))
        if station is not None:
            attempt(lambda: wait_for(lambda: station.poll() is not None, limits.station))
        for sig, grace in ((signal.SIGTERM, limits.terminate), (signal.SIGKILL, limits.kill)):
            remaining = attempt(processes.table)
            if remaining == {}:
                break
            if remaining is None:
                for child in (pat, station):
                    attempt(lambda: group_stop(child, sig))
            else:
                attempt(lambda: processes.signal(sig))
            attempt(lambda: wait_for(lambda: not processes.table(), grace,
                                     shorten=sig != signal.SIGKILL))
        for child in (pat, station):
            if child is not None:
                attempt(lambda: child.wait(timeout=limits.kill))
        if station is not None and station.returncode not in (None, 0, 128 + stop_signal, -stop_signal):
            failures.append(f'station failed with status {station.returncode}')
        def drain():
            end = time.monotonic() + limits.kill
            while io.selector.get_map() and time.monotonic() < end:
                io.pump()
                messages()
            if io.selector.get_map():
                failures.append('child pipes did not reach EOF')
        attempt(drain)
        for child in (pat, station):
            if child is not None:
                for name in ('stdout', 'stderr'):
                    attempt(lambda: getattr(child, name).close())
        for fd in (read_fd, write_fd):
            if fd is not None:
                attempt(lambda: os.close(fd))
        if root is not None:
            attempt(lambda: shutil.rmtree(root))
        proof = attempt(lambda: prove_cleanup(processes, ports, ptys, root))
        if proof is not None:
            failures.extend(proof)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    for failure in failures:
        if failure != 'session failed':
            io.write('stderr', f'hfmodem pat: {failure}\n'.encode())
    io.close()
    if failures:
        return 1
    if signals:
        return 128 + signals[0]
    return 128 - status if status < 0 else status


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[1] == '--station-child':
        raise SystemExit(serve_station(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])))
    raise SystemExit('private station-child entry point')
