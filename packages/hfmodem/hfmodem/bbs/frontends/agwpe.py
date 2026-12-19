# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""BBS entrance over a connected-mode AGWPE host (the RPR packet lane).

The AX.25 engine behind the host answers only SABMs addressed to the registered
callsign and never hands UI frames to the host, so only a connected caller
reaches the board, and its retransmitted copies never reach the host twice.

A page drains on the first empty outstanding-frame report after its write:
each `y` query is answered in stream order behind the write and any disconnect,
so the page was queued and, if the contact still stands, acknowledged. The
query is sent in the write's segment, so the report normally sees it queued.
"""
from collections import deque
import queue
import socket
import struct
import time

from hfmodem.brubru.host.agwpe import Decoder, Packet
from .stream import Drain, Entrance

QUERY_S = 1.0


class AgwClient:
    """One AGWPE TCP attachment with its callsign registered."""

    def __init__(self, host, port, mycall, *, timeout=5.0):
        self.mycall = mycall
        self.decoder = Decoder()
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.backlog = deque()
        self.send('X')
        end = time.monotonic() + timeout
        while True:
            packets = self.read(max(.01, end - time.monotonic()))
            reply = next((p for p in packets if p.kind == 'X'), None)
            self.backlog.extend(p for p in packets if p is not reply)
            if reply is not None:
                break
            if time.monotonic() >= end:
                raise TimeoutError('AGWPE registration unanswered')
        if reply.data != b'\x01':
            raise ConnectionRefusedError(f'AGWPE host refused callsign {mycall}')

    def send(self, kind, destination='', data=b'', pid=0, *, query=False):
        frame = Packet(0, kind, pid, self.mycall, destination, data).encode()
        if query:
            # One segment, so the host reads the query together with the write.
            # Sent alone, Nagle holds it behind the write's delayed ACK (40 ms on
            # Linux), long enough for a fast link to acknowledge the page first.
            frame += Packet(0, 'y', 0, self.mycall).encode()
        self.sock.settimeout(5.0)
        self.sock.sendall(frame)

    def read(self, timeout=.02):
        if self.backlog:
            packets, self.backlog = list(self.backlog), deque()
            return packets
        self.sock.settimeout(timeout)
        try:
            data = self.sock.recv(65536)
        except TimeoutError:
            return []
        if not data:
            raise ConnectionResetError('AGWPE host closed the attachment')
        return self.decoder.feed(data)

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


class AgwpeEntrance(Entrance):
    name = 'agwpe'

    def __init__(self, owner, host, port, mycall, *, observe=None, capabilities=None):
        self.host, self.port, self.mycall = host, port, mycall
        self.client = None
        super().__init__(owner, observe=observe, capabilities=capabilities)

    def _run(self):
        try:
            self.client = AgwClient(self.host, self.port, self.mycall)
            self.ready.set()
            self._serve()
        except BaseException as error:
            self.failure = error
        finally:
            if self.client is not None:
                # Closing the attachment aborts any contact still up.
                self.client.close()
            self.ready.set()

    def _serve(self):
        client = self.client
        epoch = 0
        remote = closing = page = None
        queries = deque()
        refs = 0
        next_query = 0.0

        def note(kind, /, **fields):
            self.observe({'epoch': epoch, 't': time.monotonic(), **fields, 'kind': kind})

        def settle(outcome, detail=''):
            nonlocal page
            token, output_id, size, ref = page
            page = None
            note('settled', output_id=output_id, value=outcome, detail=detail)
            if outcome == 'drained':
                self._emit('drain', epoch, Drain(token, output_id, size, size, ref))

        def retire(reason):
            nonlocal remote
            if page is not None:
                settle('discarded', reason)
            if remote is not None:
                self._emit('down', epoch, reason)
            remote = None

        def hangup():
            nonlocal closing, page
            closing = min(time.monotonic() + self.disconnect_s, self.deadline - 1)
            page = None
            note('disconnect')
            client.send('d', remote)

        def force():
            # A second disconnect request aborts the link without waiting for the peer.
            note('abort')
            client.send('d', remote)
            retire('disconnect deadline expired')

        while True:
            if closing is None:
                if self.stop.is_set():
                    if remote is None:
                        return
                    hangup()
                elif remote is not None and self._abort_epoch == epoch:
                    hangup()
            elif time.monotonic() >= min(closing, self.deadline - 1):
                if remote is not None:
                    force()
                closing = None
                if self.stop.is_set():
                    return
            if self.events.qsize() > self.events.maxsize - 4:
                time.sleep(.01)
                continue
            for packet in client.read(.01):
                if packet.kind == 'C':
                    if remote is not None:
                        raise ConnectionError('AGWPE host connected inside a contact')
                    remote = packet.source
                    epoch += 1
                    self._emit('up', epoch, remote)
                elif packet.kind == 'D' and packet.source == remote and closing is None:
                    self._emit('data', epoch, packet.data)
                elif packet.kind == 'd' and remote is not None and packet.source == remote:
                    retire('link disconnected')
                    if closing is not None:
                        closing = None
                        if self.stop.is_set():
                            return
                elif packet.kind == 'y':
                    ref = queries.popleft()
                    count, = struct.unpack('<I', packet.data)
                    if page is not None and page[3] == ref:
                        note('outstanding', output_id=page[1], value=count)
                        if not count:
                            settle('drained')
            if page is not None and not queries and time.monotonic() >= next_query:
                client.send('y')
                queries.append(page[3])
                next_query = time.monotonic() + QUERY_S
            if remote is not None and closing is None and page is None:
                try:
                    token, output_id, data = self.commands.get_nowait()
                except queue.Empty:
                    continue
                if token.epoch != epoch:
                    continue
                refs += 1
                page = token, output_id, len(data), refs
                # The query rides behind the write, so its reply counts what this page queued.
                client.send('D', remote, data, pid=0xF0, query=True)
                queries.append(refs)
                next_query = time.monotonic() + QUERY_S
                note('sent', output_id=output_id, session_id=token.session_id, value=data.hex())
