# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Local application-layer P2P transport for :class:`MailExchange`.

Pat's ``wl2k-go/transport/telnet`` uses CR-terminated callsign and password
prompts, then a raw binary stream (no Telnet IAC escaping). Its P2P listener
discards the password. This adapter sends an empty password and provides the
same unauthenticated listener, restricted to numeric IPv4 loopback addresses.
It cannot connect to CMS, a gateway, a modem, or a nonlocal listener.

Create a socket with ``listen()``, then ``TelnetP2P.accept()`` for an answering
session, or use ``TelnetP2P.call()`` for a calling session. Pass the result to
``MailExchange``. The caller owns the listening socket; the exchange owns the
accepted/connected socket. Persist the session with ``write_inbox`` even when
the connection ends early, to retain its compressed receive prefix.
"""
from __future__ import annotations

import ipaddress
import re
import select
import socket
import time


def _local(address):
    host, port = address
    ip = ipaddress.ip_address(host)  # Deliberately no DNS resolution.
    if ip.version != 4 or not ip.is_loopback:
        raise ValueError('P2P simulation requires an IPv4 loopback address')
    return str(ip), port


def _call(value):
    value = value.upper()
    if not re.fullmatch(r'[A-Z0-9]{3,10}(?:-[0-9]{1,2})?', value):
        raise ValueError('invalid P2P callsign')
    return value


def _line(conn, deadline):
    # Read exactly through CR, never consuming the first byte of the SID or
    # binary body that can follow it in the same TCP packet.
    data = bytearray()
    while len(data) < 1024:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('P2P login timed out')
        conn.settimeout(remaining)
        byte = conn.recv(1)
        if not byte:
            raise ConnectionError('peer closed during P2P login')
        if byte == b'\r':
            return data.decode('ascii').strip()
        data += byte
    raise ValueError('P2P login line exceeds 1024 bytes')


def listen(address=('127.0.0.1', 0), *, timeout=10.0):
    """Bind a local listener; port zero selects a free port atomically."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(_local(address))
        listener.listen(1)
        listener.settimeout(timeout)
        return listener
    except BaseException:
        listener.close()
        raise


class TelnetP2P:
    def __init__(self, conn, *, remote_call='', timeout=10.0):
        _local(conn.getpeername())
        self.socket = conn
        self.socket.settimeout(timeout)
        self.remote_call = remote_call
        self.connected = True
        self.stall_note = ''
        self.client = None

    @classmethod
    def call(cls, address, mycall, *, timeout=10.0):
        mycall = _call(mycall)
        conn = socket.create_connection(_local(address), timeout=timeout)
        deadline = time.monotonic() + timeout
        try:
            for expected, response in (('callsign', mycall), ('password', '')):
                prompt = _line(conn, deadline)
                if not prompt.lower().startswith(expected):
                    raise ValueError(f'expected P2P {expected} prompt, got {prompt!r}')
                conn.sendall(response.encode('ascii') + b'\r')
            return cls(conn, timeout=timeout)
        except BaseException:
            conn.close()
            raise

    @classmethod
    def accept(cls, listener, *, expected_call, timeout=10.0):
        expected_call = _call(expected_call)
        _local(listener.getsockname())
        conn, address = listener.accept()
        deadline = time.monotonic() + timeout
        try:
            _local(address)
            conn.settimeout(timeout)
            conn.sendall(b'Callsign :\r')
            remote = _call(_line(conn, deadline))
            if remote != expected_call:
                raise ValueError(f'expected P2P caller {expected_call}, got {remote}')
            conn.sendall(b'Password :\r')
            _line(conn, deadline)  # P2P has no password authentication.
            return cls(conn, remote_call=remote, timeout=timeout)
        except BaseException:
            conn.close()
            raise

    def attach(self, client):
        self.client = client

    def connect(self):
        self.client.link_up()
        return self.connected

    def send(self, data):
        self.socket.sendall(data)

    def step(self):
        if not select.select([self.socket], [], [], 0.05)[0]:
            return
        data = self.socket.recv(65536)
        if data:
            self.client.on_link_data(data)
        else:
            self.connected = False
            self.stall_note = 'TCP peer closed'

    def disconnect(self):
        self.connected = False
        self.socket.close()
