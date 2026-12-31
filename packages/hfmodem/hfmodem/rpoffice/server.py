# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""HTTP on loopback, HTTPS anywhere."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import socket
import ssl
import threading

from hfmodem.radiopost.errors import Code
from .api import check_size, request
from .common import Problem, dump, problem

CONNECTIONS = 32
UPLOAD_SECONDS = 30


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        def expire():
            try:
                self.connection.shutdown(socket.SHUT_RD)
            except OSError:
                pass

        self.timer = threading.Timer(UPLOAD_SECONDS, expire)
        self.timer.start()
        try:
            super().handle()
        finally:
            self.timer.cancel()

    def log_message(self, *args):
        pass

    def handle_api(self):
        try:
            size = int(self.headers.get('Content-Length', 0))
            if size < 0 or 'Transfer-Encoding' in self.headers or len(self.headers.get_all('Content-Length', [])) > 1:
                raise Problem(Code.MALFORMED)
            auth = self.headers.get('Authorization', '')
            check_size(self.server.office, self.command, self.path, auth, size)
            if size and self.headers.get_content_type() != 'application/json':
                raise Problem(Code.MALFORMED)
            raw = self.rfile.read(size)
            self.timer.cancel()
            if len(raw) != size:
                raise Problem(Code.MALFORMED)
            status, result = request(self.server.office, self.command, self.path, raw, auth)
        except ValueError as e:
            status, result = problem(e)
        except Exception:
            status, result = problem(Problem(Code.INTERNAL))
        if isinstance(result, str):
            mime, data = 'application/jose', result.encode()
        else:
            mime = 'application/problem+json' if status >= 400 else 'application/json'
            data = dump(result).encode() if result is not None else b''
        self.send_response(status)
        self.send_header('Cache-Control', 'no-store')
        if status in (413, 429):
            self.send_header('Retry-After', '60')
        if status != 204:
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_PUT = do_POST = do_DELETE = handle_api


class Server(ThreadingHTTPServer):
    def __init__(self, office, host='127.0.0.1', port=8787, cert=None, key=None):
        ip = ipaddress.ip_address(host)
        if bool(cert) != bool(key) or not cert and not ip.is_loopback:
            raise ValueError('Give both --cert and --key for HTTPS outside loopback.')
        self.office, self.context = office, None
        self.slots = threading.BoundedSemaphore(CONNECTIONS)
        if cert:
            self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            self.context.minimum_version = ssl.TLSVersion.TLSv1_2
            self.context.load_cert_chain(cert, key)
        self.address_family = socket.AF_INET6 if ip.version == 6 else socket.AF_INET
        super().__init__((str(ip), port), Handler)

    def server_bind(self):
        socket.socket.bind(self.socket, self.server_address)
        self.server_address = self.socket.getsockname()
        self.server_name, self.server_port = self.server_address[:2]

    def process_request(self, connection, client_address):
        if not self.slots.acquire(blocking=False):
            try:
                busy = b'HTTP/1.0 429 Too Many Requests\r\nRetry-After: 60\r\nContent-Length: 0\r\n\r\n'
                connection.settimeout(0.25)
                if self.context:
                    with self.context.wrap_socket(connection, server_side=True) as secure:
                        secure.sendall(busy)
                else:
                    connection.sendall(busy)
            finally:
                self.shutdown_request(connection)
            return
        try:
            super().process_request(connection, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, connection, client_address):
        try:
            super().process_request_thread(connection, client_address)
        finally:
            self.slots.release()

    def finish_request(self, connection, client_address):
        connection.settimeout(30)
        if self.context:
            with self.context.wrap_socket(connection, server_side=True) as secure:
                super().finish_request(secure, client_address)
        else:
            super().finish_request(connection, client_address)

    def handle_error(self, request, client_address):
        pass
