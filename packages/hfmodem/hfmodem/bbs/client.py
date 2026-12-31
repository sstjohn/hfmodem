# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Asynchronous BBS entrance. Only the worker connects, reads or writes."""
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
import queue
import select
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import uuid

from ..core.paths import unix_address
from .config import BBSConfig, Limits
from .model import BusyError, OutputEvent, Presentation
from .policy import ConnectionLease
from .presentation import plain
from .shared import packet, peer_uid


@contextmanager
def connection(config, hello):
    process = None
    if config.ssh_host:
        sock, child = socket.socketpair()
        with child:
            process = subprocess.Popen(['/usr/bin/ssh', '-T', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes',
                                        '-oClearAllForwardings=yes', '-oConnectTimeout=5', '-oControlMaster=no',
                                        '-oControlPath=none', config.ssh_host], stdin=child, stdout=child,
                                       stderr=subprocess.DEVNULL, start_new_session=True)
    else:
        sock = socket.socket(socket.AF_UNIX)
    try:
        with sock:
            sock.settimeout(5)
            if not process:
                with unix_address(config.address) as address:
                    sock.connect(address)
                owner = config.address.stat().st_uid if 'token' in hello else os.geteuid()
                if peer_uid(sock) != owner:
                    raise PermissionError('unexpected board account')
                sock.sendall(packet(hello))
            yield sock
    finally:
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class _Commands(queue.Queue):
    def __init__(self):
        super().__init__(32)
        self.cancelled = threading.Event()
        self.joined = False


class Remote:
    """A local view of the current caller, fenced by connection and session."""
    clock = staticmethod(time.monotonic)
    transfer_supported = False
    reload = catalog = session = None
    quiescent = True

    def __init__(self, config, hello):
        self.core = self
        self.config = config
        self._games = ()
        self._commands = None
        self._updates = queue.Queue(64)
        self._stop = threading.Event()
        self._local = hello['role'] in ('person', 'local')
        self._reason = 'BBS unavailable.'
        self.message_ui = SimpleNamespace(busy=False, drafting=False)
        self.mail = SimpleNamespace(busy=False, drafting=False)
        self._worker = threading.Thread(target=self._run, args=(config, hello), name='bbs-client', daemon=True)
        self._worker.start()

    def _run(self, config, hello):
        disconnected = False
        while not self._stop.is_set():
            commands = _Commands()
            reason = 'Lost connection to the BBS.'
            try:
                with connection(config, hello) as sock:
                    reason = self._exchange(sock, commands, config)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, queue.Full):
                pass
            if commands.joined or not disconnected:
                while not self._stop.is_set():
                    try:
                        self._updates.put((None, reason), timeout=.1)
                        break
                    except queue.Full:
                        continue
                disconnected = True
            if self._local or self._stop.wait(1):
                return

    def _exchange(self, sock, commands, config):
        data = b''
        ping, deadline = time.monotonic() + 2, time.monotonic() + 10
        while not self._stop.is_set() and not commands.cancelled.is_set():
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError()
            if now >= ping:
                sock.sendall(packet(dict(op='ping')))
                ping = now + 2
            try:
                request = commands.get_nowait()
            except queue.Empty:
                pass
            else:
                sock.sendall(packet(request))
            if not select.select([sock], [], [], .01)[0]:
                continue
            chunk = sock.recv(65536)
            if not chunk:
                break
            data += chunk
            if len(data) > 524288:
                raise ValueError()
            while b'\n' in data:
                line, _, data = data.partition(b'\n')
                msg = json.loads(line)
                deadline = time.monotonic() + 10
                if 'error' in msg:
                    return plain(msg['error'])
                if 'joined' in msg:
                    if config.ssh_host and msg['joined'] != 'station':
                        raise ValueError('station key required')
                    commands.joined = True
                    if 'limits' in msg:
                        msg['policy'] = BBSConfig(title=msg['title'], limits=Limits(**msg['limits']),
                                                  aliases=msg['aliases'], callsigns=msg['callsigns'])
                if 'pong' not in msg:
                    self._updates.put_nowait((commands, msg))
        return 'Lost connection to the BBS.'

    @property
    def available(self):
        return self._commands is not None

    @property
    def _jobs(self):
        return self.message_ui.busy or self.mail.busy

    def _available(self):
        return self._games if self.available else ()

    def _lost(self, reason):
        self._commands = None
        self._reason = reason
        s = self.session
        if s:
            s.failed = True
        if s and s.state != 'closed':
            s.state, s.outstanding = 'closed', None
            s.pending = [OutputEvent('close', '', reason, s.id, farewell=reason)]

    def tick(self):
        for _ in range(16):
            try:
                commands, message = self._updates.get_nowait()
            except queue.Empty:
                if not self._worker.is_alive() and self.available:
                    self._lost('Lost connection to the BBS.')
                return
            if commands is None:
                self._lost(message)
            elif 'joined' in message:
                self._commands = commands
                self._games = message.get('games', ())
                self.config = message.get('policy', self.config)
            elif commands is self._commands:
                self._apply(message['state'], message['output'])

    def _apply(self, state, output):
        s = self.session
        if not s or state['sid'] != s.id or s.state == 'closed':
            return
        if state['seq'] < self._seq and state['state'] != 'closed':
            return
        for name in ('state', 'ready', 'paused', 'door_pause', 'run_id', 'turn_id', 'input_mode', 'waiting_save'):
            setattr(s, name, state[name])
        s.player = SimpleNamespace(id=state['player']) if state['player'] else None
        s.adapter = s.run_id
        s.connection.busy = state['busy_link']
        s.room_waiting = state.get('room_waiting', False)
        self.message_ui.busy = state['busy'] or self._local and (state['mail_busy'] or s.waiting_save)
        self.message_ui.drafting = state['drafting']
        self.mail.busy, self.mail.drafting = state['mail_busy'], state['mail_draft']
        s.pending = []
        if output and (not s.outstanding or s.outstanding.output_id != output['output_id']):
            s.outstanding = None
            s.pending.append(OutputEvent(**output, session_id=s.id))
        if s.state == 'closed':
            s.outstanding = None

    def _send(self, op, **fields):
        if self.available:
            self._seq += 1
            try:
                self._commands.put_nowait(dict(op=op, sid=self.session.id, seq=self._seq, **fields))
                self.message_ui.busy = True
                return True
            except queue.Full:
                self._commands.cancelled.set()
                self._lost('BBS is busy.')
        return False

    def open(self, peer, presentation=None, *, connection=None, mode='local'):
        self.tick()
        if not self.available or self.session and self.session.state != 'closed':
            raise BusyError(self._reason)
        if self.session:
            self.close(self.session.id)
        lease = connection or ConnectionLease.start(self.config.effective_limits(peer), self.clock())
        sid = uuid.uuid4().hex
        self._seq = 0
        self.mail.busy = self.mail.drafting = self.message_ui.drafting = False
        self.session = SimpleNamespace(id=sid, state='loading', connection=lease, outstanding=None,
            pending=[], paused=False, ready=False, input_mode='unknown', door_pause=False, waiting_save=False,
            adapter=None, run_id=None, turn_id=None, player=None, lost_draft=None, failed=False)
        self._send('open', peer=peer, screen=asdict(presentation or Presentation()),
                   age=max(0, self.clock() - lease.started), mode=mode)
        return sid

    def input(self, sid, input_id, action):
        if not self.session or self.session.id != sid or self.session.state == 'closed':
            return False
        return self._send('input', text=action)

    def _notice(self, text):
        self._send('notice', text=text)

    def poll(self, sid, *, room_turn=False):
        s = self.session
        if not s or s.id != sid or s.outstanding:
            return []
        if s.pending:
            s.outstanding = s.pending.pop(0)
            return [s.outstanding]
        if room_turn and s.state == 'room' and s.room_waiting and not self.message_ui.busy:
            self._send('room')
        return []

    def output_done(self, sid, output_id, disposition='complete'):
        s = self.session
        if not s or sid != s.id or not s.outstanding or output_id != s.outstanding.output_id:
            return False
        s.outstanding = None
        return self._send('done', id=output_id)

    def claim_transfer(self, sid):
        return None

    def close(self, sid=None, reason='', *, deadline=None):
        if sid is None:
            self.shutdown()
            self._worker.join(max(0, min(5, deadline - self.clock())) if deadline else 5)
        elif self.session and self.session.id == sid:
            if self.message_ui.drafting or self.mail.drafting:
                self.session.lost_draft = SimpleNamespace(attempted=True)
            if not self.session.failed:
                self._send('leave')
            self.session = None

    def retire_driver(self, *, deadline=None):
        if self.session:
            self.close(self.session.id)

    def shutdown(self):
        self._stop.set()

    def __enter__(self):
        if self._local:
            until = self.clock() + 10
            while not self.available and self.clock() < until:
                self.tick()
                if not self._worker.is_alive():
                    self.tick()
                    break
                time.sleep(.01)
            if not self.available:
                self.shutdown()
                raise BusyError(self._reason)
        return self

    def __exit__(self, *_):
        self.close()


def relay(sock):
    """A station key has already fixed the entrance. Copy only subsequent frames."""
    sock.settimeout(None)

    def incoming():
        try:
            while data := os.read(0, 16384):
                sock.sendall(data)
        except OSError:
            pass
        finally:
            try:
                sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    threading.Thread(target=incoming, daemon=True).start()
    while data := sock.recv(16384):
        while data:
            data = data[os.write(1, data):]


def login(path, role, name, token):
    from .frontends.local import run
    config = BBSConfig(socket=path)
    hello = dict(role=role, name=name, token=token)
    try:
        if role == 'station':
            with connection(config, hello) as sock:
                relay(sock)
            return 0
        with Remote(config, hello) as remote:
            return run(remote, name)
    except (OSError, ValueError, RuntimeError) as error:
        print(plain(str(error)), file=sys.stderr)
        return 2
