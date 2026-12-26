# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The home-network listener: only a request that carries the key gets a thread."""
from __future__ import annotations

from http.client import HTTPException, parse_headers
from io import BufferedReader, BytesIO, RawIOBase
import threading
import time

WAITING = 32
ADMITTED = 32
HEAD_S = 2.0
HEAD_BYTES = 1 << 16


class _Rest(RawIOBase):
    """What the listener has read of a request, then the connection."""

    def __init__(self, head, connection):
        self.head, self.connection = head, connection

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.head:
            return self.connection.recv_into(buffer) if self.connection is not None else 0
        n = min(len(buffer), len(self.head))
        buffer[:n], self.head = self.head[:n], self.head[n:]
        return n


class Lobby:
    """Mixed into a threading HTTP server whose handler reads through `reader(connection)`.

    Connections wait here, without a thread, until the request head has arrived. One that
    `admits` refuses is answered from what was read, so it cannot hold anything up.
    """

    def __init__(self, address, handler, admits):
        self.admits = admits
        self._waiting = {}
        self._heads = {}
        self._rooms = threading.BoundedSemaphore(ADMITTED)
        super().__init__(address, handler)

    def reader(self, connection):
        return BufferedReader(self._heads.pop(connection))

    def process_request(self, request, client_address):
        request.setblocking(False)
        if len(self._waiting) >= WAITING:
            # A head normally arrives at once, so the one that has waited longest gives way.
            self._leave(next(iter(self._waiting)))
        self._waiting[request] = (client_address, bytearray(), time.monotonic() + HEAD_S)
        self._read(request)

    def service_actions(self):
        super().service_actions()
        for request in list(self._waiting):
            self._read(request)

    def _read(self, request):
        address, head, deadline = self._waiting[request]
        try:
            block = request.recv(HEAD_BYTES)
        except BlockingIOError:
            if time.monotonic() > deadline:
                self._leave(request)
            return
        except OSError:
            block = b''
        head += block
        if not block or len(head) > 2 * HEAD_BYTES:
            return self._leave(request)
        try:
            admitted, complete = self._judge(head)
        except (HTTPException, ValueError):
            return self._leave(request)
        if not complete:
            return
        del self._waiting[request]
        if admitted and self._rooms.acquire(blocking=False):
            self._heads[request] = _Rest(bytes(head), request)
            super().process_request(request, address)
        elif admitted:
            self.shutdown_request(request)
        else:
            self._heads[request] = _Rest(bytes(head), None)
            try:
                self.finish_request(request, address)
            except OSError:
                pass
            finally:
                self._heads.pop(request, None)
                self.shutdown_request(request)

    def _judge(self, head):
        """Whether the request carries the key, and whether enough of it is here to answer."""
        top, end, body = head.partition(b'\r\n\r\n')
        if not end:
            return False, False
        headers = parse_headers(BytesIO(bytes(top.partition(b'\r\n')[2] + end)))
        if self.admits(headers):
            return True, True
        return False, len(body) >= min(int(headers.get('Content-Length', '0')), HEAD_BYTES)

    def _leave(self, request):
        del self._waiting[request]
        self.shutdown_request(request)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._heads.pop(request, None)
            self._rooms.release()

    def server_close(self):
        for request in list(self._waiting):
            self._leave(request)
        super().server_close()
