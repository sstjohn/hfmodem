# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import socket

import pytest

from hfmodem.besra.host.server import HostServer as ArdopHost
from hfmodem.core import hostio
from hfmodem.kestrel.host.server import VaraServer


@pytest.fixture
def busy():
    """A port another program listens on, taken as an ordinary Windows program takes one."""
    with socket.socket() as other:
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind(('127.0.0.1', 0))
        other.listen(1)
        yield other.getsockname()[1]


def test_a_port_in_use_is_refused(busy):
    with pytest.raises(OSError):
        hostio.listen('127.0.0.1', busy)


def test_a_held_port_is_not_shared():
    with hostio.listen('127.0.0.1', 0) as held, socket.socket() as other:
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        with pytest.raises(OSError):
            other.bind(held.getsockname())
            other.listen(1)


def test_a_port_is_taken_again_while_its_last_connection_closes():
    listener = hostio.listen('127.0.0.1', 0)
    port = listener.getsockname()[1]
    with socket.create_connection(('127.0.0.1', port)) as near:
        far, _ = listener.accept()
        far.close()
        near.recv(1)
        listener.close()
    hostio.listen('127.0.0.1', port).close()


def test_the_vara_ports_are_refused_where_another_program_has_them(busy):
    with pytest.raises(OSError):
        VaraServer._listen_socket('127.0.0.1', busy)


def test_the_ardop_ports_are_refused_where_another_program_has_them(busy):
    host = ArdopHost.__new__(ArdopHost)
    host.host = '127.0.0.1'
    with pytest.raises(OSError):
        host._listen(busy)
