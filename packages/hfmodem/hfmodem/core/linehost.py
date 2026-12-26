# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A host port that speaks ASCII lines: commands in, answers and events out.

One application at a time: a new connection replaces the old one.
"""
from __future__ import annotations

import socket
import threading
import time
from collections import deque

from . import hostio


class LineHost:
    thread_name = "line-host"

    def __init__(self, modem, *, port: int, host: str = "127.0.0.1") -> None:
        self.modem = modem
        modem.observer = self
        self._bind = (host, port)
        self.port = 0
        self._srv: socket.socket | None = None
        self._conn: hostio.Connection | None = None
        self._lock = threading.Lock()
        self._running = False
        self._threads: list[threading.Thread] = []
        self._connections: list[hostio.Connection] = []
        self.log = deque(maxlen=1024)                     # every event line, for tests

    def command(self, line: str) -> str:
        """One command, answered."""
        raise NotImplementedError

    def start_background(self) -> None:
        s = hostio.listen(*self._bind)
        self._srv = s
        self.port = s.getsockname()[1]
        self._running = True
        t = threading.Thread(target=self._accept, daemon=True, name=self.thread_name)
        self._threads.append(t)
        t.start()

    def stop(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._lock:
            self._running = False
            connections = list(self._connections)
            threads = list(self._threads)
        for s in [self._srv] + connections:
            if s is not None:
                try:
                    s.cancel() if isinstance(s, hostio.Connection) else s.close()
                except OSError:
                    pass
        ended = hostio.join_threads(threads, deadline)
        for conn in connections:
            ended = conn.join(max(0.0, deadline - time.monotonic())) and ended
        return ended

    def _accept(self) -> None:
        while self._running:
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with self._lock:
                if not self._running:
                    conn.close()
                    continue
                self._threads[:] = [t for t in self._threads if t.is_alive()]
                self._connections[:] = [c for c in self._connections if not c.join(0)]
                conn = hostio.Connection(conn, line=True)
                self._connections.append(conn)
                old, self._conn = self._conn, conn
                if old is not None:
                    old.close()
                thread = threading.Thread(target=self._serve, args=(conn,), daemon=True)
                self._threads.append(thread)
                thread.start()

    def _serve(self, conn: socket.socket) -> None:
        hostio.serve_lines(conn, lambda: self._running, self.command, self._send_line)

    def _send_line(self, conn, text: str) -> None:
        try:
            conn.sendall(text.encode("ascii", "replace") + b"\r\n")
        except OSError:
            pass

    def _on_modem(self, fn, timeout: float | None = None):
        """Run ``fn`` on the modem's thread and wait, so the answer reports
        what the controller did."""
        return hostio.posted(self.modem.post, fn, timeout)
