# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Deterministic relay queue and a process-local, file-backed fake rigctld."""
from collections import deque
import json
import os
from pathlib import Path
import select
import socket
import sys
import time


class Relay:
    def __init__(self, clock, *, lease=2, capacity=8):
        self.clock, self.lease, self.capacity = clock, lease, capacity
        self.pending = None
        self.late_owed = 0
        self.debt_until = None
        self.queue = deque()
        self.applied = []
        self.forwarded = []
        self.replies = []
        self.permit_until = None
        self.stopped = False
        self.tx = False

    def gui(self):
        self.pending = [self.clock(), 2, 'gui']

    def frame(self, addressed=True):
        if not addressed:
            return
        if self.late_owed:
            self.late_owed -= 1
        elif self.pending:
            self.pending[1] -= 1
            if self.pending[1] == 0:
                command = self.pending[2]
                self.pending = None
                if command != 'gui':
                    self.replies.append((command, 'FB'))
        self.tick()

    def submit(self, on):
        if not on and self.lease == 2:
            self.tx = False
            self.applied.append((self.clock(), False))
            while self.queue:
                queued = self.queue.popleft()
                self.replies.append((queued, 'FA'))
        if len(self.queue) >= self.capacity:
            if on:
                self.replies.append((on, 'FA'))
            return
        self.queue.append(on)
        self.tick()

    def tick(self):
        now = self.clock()
        if self.pending and now >= self.pending[0] + .300:
            sent, owed, _ = self.pending
            self.pending = None
            self.late_owed += owed
            self.debt_until = sent + 1.000
        if self.late_owed and now >= self.debt_until:
            self.late_owed = 0
        if self.pending or self.late_owed or not self.queue:
            return
        on = self.queue[0]
        if self.stopped:
            self.queue.popleft()
            self.replies.append((on, 'FA'))
            return
        if on and self.permit_until is None:
            self.permit_until = now + .100
        if on and now < self.permit_until:
            return
        self.queue.popleft()
        self.permit_until = None
        self.pending = [now, 2, on]
        self.forwarded.append((now, on))
        if on or self.lease != 2:
            self.tx = on
            self.applied.append((now, on))


def daemon():
    """Fake executable: no serial, ioctl, audio or radio access."""
    from hfmodem.core import coexist
    from hfmodem.core.rigs import refuse_device_in_test
    if not coexist.test_run():
        raise RuntimeError('fake daemon requires a hermetic run')
    args = sys.argv[1:]
    endpoint = args[args.index('-r') + 1]
    refuse_device_in_test(endpoint)
    port = int(args[args.index('-t') + 1])
    conf = next((arg for arg in args if arg.startswith('--set-conf=')), '')
    named = [word.rpartition('ptt_type=')[2] for word in conf.split(',') if 'ptt_type=' in word]
    ptt_type = f"ptt_type={named[0] if named else os.environ.get('X6100_FAKE_PTT', 'RIG')}\n"
    log = Path(os.environ['X6100_FAKE_LOG'])
    def record(**msg):
        with log.open('a') as stream:
            stream.write(json.dumps(msg) + '\n')
    # A regular test file supplies native's serial-open evidence.
    with open(endpoint, 'rb') as device, socket.socket() as server:
        server.bind(('127.0.0.1', port))
        server.listen()
        fds = {}
        for fd in range(256):
            try:
                info = os.fstat(fd)
                fds[str(fd)] = [info.st_dev, info.st_ino, info.st_mode]
            except OSError:
                pass
        record(pid=os.getpid(), argv=args, fds=fds, device=device.fileno())
        server.setblocking(False)
        clients = {}
        blocked = {}
        delayed = []
        actions = json.loads(os.environ.get('X6100_FAKE_ACTIONS', '{}'))
        while True:
            ready, _, _ = select.select([server, *clients], [], [], .01)
            for conn in ready:
                if conn is server:
                    child, _ = server.accept()
                    clients[child] = b''
                    continue
                data = conn.recv(4096)
                if not data:
                    conn.close()
                    clients.pop(conn)
                    blocked.pop(conn, None)
                    continue
                clients[conn] += data
                while b'\n' in clients[conn]:
                    line, _, clients[conn] = clients[conn].partition(b'\n')
                    command = line.decode().removeprefix('+')
                    record(command=command, monotonic=time.monotonic())
                    action = actions.get(command)
                    if isinstance(action, list):
                        action = action.pop(0) if action else None
                    if action == 'exit':
                        return
                    if action == 'missing':
                        continue
                    if not line.startswith(b'+'):
                        response = ptt_type.encode()
                    else:
                        from hfmodem.core.x6100_pc import HEADERS
                        verb, _, values = command.partition(' ')
                        fields = {'f': 'Frequency: 7100000\n',
                                  'm': 'Mode: PKTUSB\nPassband: 2800\n',
                                  'l': 'Level: 0.5\n', 'u': 'Status: 0\n',
                                  '\\dump_caps': 'Model name: Xiegu X6100\n',
                                  '\\get_conf': ptt_type}
                        code = -1 if action == 'negative' else 0
                        response = (f'{HEADERS[verb]}: {values}\n' + fields.get(verb, '') + f'RPRT {code}\n').encode()
                    if action == 'blocked':
                        blocked[conn] = response
                    elif isinstance(action, (int, float)):
                        delayed.append((time.monotonic() + action, conn, response))
                    else:
                        with __import__('contextlib').suppress(OSError):
                            # Small writes exercise framing independently of TCP chunking.
                            for offset in range(0, len(response), 3):
                                conn.sendall(response[offset:offset + 3])
            if os.environ.get('X6100_FAKE_RELEASE') and Path(os.environ['X6100_FAKE_RELEASE']).exists():
                for conn, response in list(blocked.items()):
                    with __import__('contextlib').suppress(OSError):
                        conn.sendall(response)
                    blocked.pop(conn, None)
            for due, conn, response in list(delayed):
                if time.monotonic() >= due:
                    with __import__('contextlib').suppress(OSError):
                        conn.sendall(response)
                    delayed.remove((due, conn, response))


if __name__ == '__main__':
    daemon()
