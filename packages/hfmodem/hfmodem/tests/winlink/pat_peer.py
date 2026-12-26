# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Real, unmodified Pat processes and retained localhost wire evidence."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from hfmodem.tests import hermetic
from hfmodem.winlink.client import MailExchange, write_inbox
from hfmodem.winlink.message import Attachment, compose
from hfmodem.winlink.session import B2FSession
from hfmodem.winlink.store import InboxStore
from hfmodem.winlink.telnet import TelnetP2P, listen

PAT_VERSION = os.environ.get('HFMODEM_PAT_VERSION', 'v1.1.0')
CACHE = Path.home() / '.cache/hfmodem/pat-interop'
DEFAULT_PAT = CACHE / ('bin/v1.0.0/pat' if PAT_VERSION == 'v1.0.0' else 'bin/pat')
PAT = Path(os.environ.get('HFMODEM_PAT', DEFAULT_PAT))
SANDBOX = '''(version 1)
(allow default)
(deny network*)
(allow network-inbound (local ip "localhost:*"))
(allow network-outbound (remote ip "localhost:*"))
'''


def frames(stream):
    """Independently decode complete binary transfers in a captured B2 stream."""
    result = []
    while stream:
        if stream[0] != 1:
            _, sep, stream = stream.partition(b'\r')
            if not sep:
                break
            continue
        if len(stream) < 2 or len(stream) < 2 + stream[1]:
            break
        size = stream[1]
        title, offset, empty = stream[2:2 + size].split(b'\0')
        assert empty == b''
        stream = stream[2 + size:]
        body = bytearray()
        while len(stream) >= 2:
            kind, size = stream[:2]
            if kind == 4:
                result.append((title, int(offset), bytes(body), size))
                stream = stream[2:]
                break
            assert kind == 2, stream[:10]
            size = size or 256
            if len(stream) < 2 + size:
                return result
            body += stream[2:2 + size]
            stream = stream[2 + size:]
        else:
            break
    return result


class Wire:
    """Socket wrapper: retain actual B2 bytes, fragment reads, optionally cut TX."""
    def __init__(self, transport, *, cut_tx=None, fs=None):
        self.conn = transport.socket
        self.transport = transport
        self.rx = bytearray()
        self.tx = bytearray()
        self.cut_tx = cut_tx
        self.fs = fs

    def fileno(self):
        return self.conn.fileno()

    def recv(self, size):
        data = self.conn.recv(min(size, 43))
        self.rx += data
        return data

    def sendall(self, data):
        if self.fs is not None and data.startswith(b'FS '):
            _, sep, rest = data.partition(b'\r')
            data = b'FS ' + self.fs.encode('ascii') + sep + rest
        cut = self.cut_tx is not None and data.startswith(b'\x01')
        if cut:
            pos, remaining = 2 + data[1], self.cut_tx
            while remaining:
                assert data[pos] == 2
                size = data[pos + 1] or 256
                take = min(size, remaining)
                pos += 2 + take
                remaining -= take
            data = data[:pos]
        self.conn.sendall(data)
        self.tx += data
        if cut:
            self.conn.shutdown(socket.SHUT_WR)
            self.transport.connected = False

    def close(self):
        self.conn.close()


class PatPeer:
    def __init__(self, root, call='N0CALL'):
        self.root, self.call = root, call
        self.mailbox = root / 'mailbox' / call
        self.inbox = root / 'ours/mail'
        self.seq = 0
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith('PAT_') and k not in ('EDITOR', 'PAGER', 'GZIP_EXPERIMENT')}
        for key in ('XDG_CONFIG_HOME', 'XDG_DATA_HOME', 'XDG_STATE_HOME', 'XDG_CACHE_HOME',
                    'TMPDIR'):
            directory = root / key.lower()
            directory.mkdir(parents=True, exist_ok=True)
            self.env[key] = str(directory)
        # Explicit private paths plus XDG overrides prevent legacy migration,
        # defaults, logs, forms, and line history from touching operator state.
        (Path(self.env['XDG_CONFIG_HOME']) / 'pat').mkdir()
        state = Path(self.env['XDG_STATE_HOME']) / 'pat'
        state.mkdir()
        # Suppress Pat's unconditional account API check even for P2P URLs.
        # This is a private test cache entry, not a real Winlink account.
        (state / f'.account-confirmed_{call}.json').write_text(
            json.dumps(datetime.now(timezone.utc).isoformat()))
        self.config = root / 'config.json'
        self.settings = dict(mycall=call, locator='AA00aa',
                             secure_login_password='', auxiliary_addresses=[],
                             version_reporting_disabled=True, auto_download_size_limit=-1,
                             listen=[], hamlib_rigs={}, schedule={},
                             connect_aliases={'telnet': f'telnet://{call}@127.0.0.1:1/N1CALL'},
                             gpsd={'enable_http': False, 'update_locator': False},
                             prediction={'engine': ''})
        self.configure()
        for box in ('in', 'out', 'sent', 'archive'):
            (self.mailbox / box).mkdir(parents=True)
        self.inbox.mkdir(parents=True)
        version = self.run('version').stdout
        assert PAT_VERSION in ('v1.0.0', 'v1.1.0')
        assert PAT_VERSION in version.split(), version
        (root / 'version.txt').write_text(version)

    def configure(self, **changes):
        self.settings.update(changes)
        self.config.write_text(json.dumps(self.settings, indent=2) + '\n')

    def argv(self, *args):
        self.seq += 1
        argv = ['/usr/bin/sandbox-exec', '-p', SANDBOX, str(PAT),
                '--config', str(self.config), '--mbox', str(self.root / 'mailbox'),
                '--log', str(self.root / f'pat-{self.seq}.log'),
                '--event-log', str(self.root / 'events.json'),
                '--forms', str(self.root / 'forms'),
                '--prehooks', str(self.root / 'prehooks'), *args]
        hermetic.guard.admit(argv, self.env, exact=True)
        return argv

    def run(self, *args, input=''):
        result = subprocess.run(self.argv(*args), env=self.env, cwd=self.root,
                                input=input, text=True, capture_output=True, timeout=15)
        (self.root / f'command-{self.seq}.txt').write_text(result.stdout + result.stderr)
        assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
        return result

    @contextmanager
    def process(self, *args):
        argv = self.argv(*args)
        with (self.root / f'process-{self.seq}.txt').open('w+') as output:
            process = subprocess.Popen(argv, env=self.env, cwd=self.root, stdin=subprocess.PIPE,
                                       stdout=output, stderr=subprocess.STDOUT, text=True)
            try:
                yield process
            finally:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                    raise AssertionError('Pat did not terminate')
                process.stdin.close()

    def compose(self, subject='Plain from Pat', body='Hello N1CALL\n', *, to=('N1CALL',),
                cc=(), attachment=None):
        # Pat selects, compresses and sends these messages from its outbox.
        msg = compose(self.call, list(to), subject, body, cc=list(cc),
                      attachments=[] if attachment is None else [Attachment('payload.bin', attachment)])
        (self.mailbox / 'out' / f'{msg.mid}.b2f').write_bytes(msg.render())
        return msg

    def events(self):
        path = self.root / 'events.json'
        if not path.exists():
            return []
        # An append may still be in progress. Only inspect complete records.
        rows = [json.loads(line) for line in path.read_text().split('\n')[:-1] if line.strip()]
        return [row for row in rows if row.get('what') == 'exchange']

    def exchange(self, role, *, outbox=(), receive=None, send_only=False,
                 cut_rx=None, cut_tx=None, fs=None, success=True):
        session = B2FSession('N1CALL', target='N0CALL', role=role, outbox=list(outbox),
                             receive=receive, inbox_store=InboxStore([self.inbox]))
        prior_events = len(self.events())
        extra = ['--send-only'] if send_only else []
        if role == 'calling':
            with listen() as reservation:
                address = reservation.getsockname()
            self.configure(telnet={'listen_addr': f'{address[0]}:{address[1]}', 'password': ''})
            args = [*extra, '--listen', 'telnet', 'interactive']
            listener = None
        else:
            listener = listen()
            address = listener.getsockname()
            args = [*extra, 'connect', f'telnet://N0CALL@{address[0]}:{address[1]}/N1CALL']
        try:
            with self.process(*args) as process:
                if role == 'calling':
                    deadline = time.monotonic() + 10
                    while True:
                        try:
                            transport = TelnetP2P.call(address, 'N1CALL')
                            break
                        except ConnectionRefusedError:
                            assert process.poll() is None, 'Pat listener exited'
                            assert time.monotonic() < deadline, 'Pat listener did not start'
                            time.sleep(0.02)
                else:
                    transport = TelnetP2P.accept(listener, expected_call='N0CALL')
                    assert transport.remote_call == 'N0CALL'
                wire = Wire(transport, cut_tx=cut_tx, fs=fs)
                transport.socket = wire
                step = transport.step

                def cut_step():
                    step()
                    if cut_rx is not None and session.in_flight:
                        _, count, total = session.in_flight
                        if cut_rx <= count < total:
                            transport.connected = False

                transport.step = cut_step
                try:
                    report = MailExchange(session, transport, max_steps=2000).run()
                finally:
                    write_inbox(session, self.inbox)
                    prefix = self.root / f'exchange-{self.seq}'
                    prefix.with_suffix('.rx').write_bytes(wire.rx)
                    prefix.with_suffix('.tx').write_bytes(wire.tx)
                    prefix.with_suffix('.json').write_text(json.dumps(dict(
                        role=role, failure=session.failure, done=session.done,
                        exchange=session.exchange, log=session.log_lines), indent=2) + '\n')
                deadline = time.monotonic() + 10
                while len(self.events()) == prior_events:
                    assert time.monotonic() < deadline, 'Pat did not record session completion'
                    time.sleep(0.02)
                if success:
                    assert session.done and not session.failure, report
                    assert self.events()[-1]['success'], self.events()[-1]
                return session, wire
        finally:
            if listener is not None:
                listener.close()
