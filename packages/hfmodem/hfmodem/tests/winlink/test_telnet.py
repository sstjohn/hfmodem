# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Local transport, bounded login, and answering callsign-routing regression."""
from concurrent.futures import ThreadPoolExecutor
import socket
import time

import pytest

from hfmodem.winlink.client import MailExchange
from hfmodem.winlink.message import Attachment, compose
from hfmodem.winlink.session import B2FSession
from hfmodem.winlink.telnet import TelnetP2P, _line, listen


def test_answerer_identifies_its_mailbox_before_the_prompt():
    session = B2FSession('n1call', role='answering', target='N0CALL')
    assert session.start().split(b'\r') == [b';FW: N1CALL', b'[HFM-0.2-B2FHM$]',
                                          b'; N0CALL DE N1CALL>', b'']


def test_answerer_can_announce_sid_first_and_mailbox_before_the_prompt():
    session = B2FSession('n1call', role='answering', target='N0CALL',
                         client_sid='LOCAL-7.3', grid='EN63bc', greeting_sid_first=True)
    assert session.start() == (b'[LOCAL-7.3-B2FHM$]\r;FW: N1CALL\r'
                               b'; N0CALL DE N1CALL (EN63bc)>\r')


def test_local_p2p_exchanges_binary_mail_and_closes_sockets():
    message = compose('N0CALL', 'N1CALL', 'Binary', 'test\n',
                      attachments=[Attachment('all.bin', bytes(range(256)))])
    answering = B2FSession('N1CALL', role='answering', target='N0CALL')
    calling = B2FSession('N0CALL', target='N1CALL', outbox=[message])
    with listen() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        def answer():
            transport = TelnetP2P.accept(listener, expected_call='N0CALL')
            assert transport.remote_call == 'N0CALL'
            MailExchange(answering, transport).run()
            assert transport.socket.fileno() == -1
        future = pool.submit(answer)
        transport = TelnetP2P.call(listener.getsockname(), 'n0call')
        MailExchange(calling, transport).run()
        future.result(timeout=10)
    assert calling.done and answering.done
    assert not calling.failure and not answering.failure
    assert answering.inbox[0].render() == message.render()
    assert transport.socket.fileno() == -1


@pytest.mark.parametrize('address', [('192.0.2.1', 8000), ('0.0.0.0', 8000),
                                  ('localhost', 8000), ('::1', 8000)])
def test_no_nonlocal_or_dns_address(address, monkeypatch):
    monkeypatch.setattr(socket, 'create_connection', lambda *a, **k: pytest.fail('attempted network'))
    with pytest.raises(ValueError):
        TelnetP2P.call(address, 'N0CALL')
    with pytest.raises(ValueError):
        listen(address)


@pytest.mark.parametrize('call', ['N0CALL\rFS +', '', 'N0CALL password', 'N0CALL\n'])
def test_no_callsign_line_injection(call, monkeypatch):
    monkeypatch.setattr(socket, 'create_connection', lambda *a, **k: pytest.fail('attempted network'))
    with pytest.raises(ValueError, match='callsign'):
        TelnetP2P.call(('127.0.0.1', 1), call)


def test_wrong_caller_is_closed():
    with listen() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(TelnetP2P.accept, listener, expected_call='N1CALL')
        with pytest.raises(ConnectionError, match='closed during'):
            TelnetP2P.call(listener.getsockname(), 'N0CALL')
        with pytest.raises(ValueError, match='expected P2P caller'):
            future.result(timeout=10)


def test_password_may_be_empty_and_followed_immediately_by_binary():
    with listen() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(TelnetP2P.accept, listener, expected_call='N0CALL')
        with socket.create_connection(listener.getsockname(), timeout=2) as caller:
            deadline = time.monotonic() + 2
            assert _line(caller, deadline) == 'Callsign :'
            caller.sendall(b'N0CALL\r')
            assert _line(caller, deadline) == 'Password :'
            caller.sendall(b'\r\x01\x00\xff\r\n')
            transport = future.result(timeout=10)
            try:
                assert transport.socket.recv(5) == b'\x01\x00\xff\r\n'
            finally:
                transport.disconnect()


@pytest.mark.parametrize('response,error', [(b'Bogus :\r', ValueError), (b'x' * 1024, ValueError),
                                         (b'', ConnectionError)])
def test_login_rejects_invalid_prompts_and_closes(response, error):
    with listen() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        def server():
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(2)
                conn.sendall(response)
                conn.shutdown(socket.SHUT_WR)
                assert conn.recv(1) == b''
        future = pool.submit(server)
        with pytest.raises(error):
            TelnetP2P.call(listener.getsockname(), 'N0CALL')
        future.result(timeout=10)


def test_login_deadline():
    with listen() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        def server():
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(2)
                assert conn.recv(1) == b''
        future = pool.submit(server)
        with pytest.raises(TimeoutError):
            TelnetP2P.call(listener.getsockname(), 'N0CALL', timeout=0.05)
        future.result(timeout=10)
