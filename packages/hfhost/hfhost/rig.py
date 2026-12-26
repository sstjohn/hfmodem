# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""rigctld client: CAT and PTT for the M3 two-site OTA milestone.

Speaks hamlib's rigctld network protocol — one text command per line, one
``RPRT n`` line back (n=0 success) — over a persistent socket, following the
pattern shrike uses in ``hfmodem.shrike.ota``.

M1 ships the transport only, and nothing wires it in: the modems in this
dialect *notify* PTT and never key hardware, so creance is the only thing that
could actuate a radio, and doing so without the rest of the M3 machinery would
key a transmitter with no watchdog. What M3 adds:

- PTT actuation driven from the modems' PTT notifications, on a dedicated fast
  path (cmd-reader thread -> Rig, event loop informed afterwards) so transcript
  writes never add keying jitter;
- a first-claim mutex across modems at a multi-modem site, plus a lockout
  watchdog that unkeys if the claim holder goes quiet;
- frequency/mode setup per scheduled cross-site beacon session.

Until then this class is exercised only by its own tests.
"""

from __future__ import annotations

import atexit
import os
import re
import socket
import threading

from .config import RigConfig


class RigError(RuntimeError):
    pass


# Only the short queries and setters used by this client are accepted. Match
# the complete ASCII command, including argument separators and numeric bounds.
# Mode is an explicit literal, never Hamlib's '?' argument-query syntax. No response
# prefixes, long aliases or command streams are part of this interface.
_WINDOWS_MODES = 'USB|LSB|CW|CWR|AM|FM|WFM|RTTY|RTTYR|PKTUSB|PKTLSB|PKTFM|AMTOR'
_WINDOWS_COMMAND = re.compile(
    rf'(?:f|m|t|F [1-9][0-9]{{0,14}}|M (?:{_WINDOWS_MODES}) (?:0|[1-9][0-9]{{0,8}}))')

# Retain Windows keyed connections until acknowledged OFF, including abandoned owners.
# Socket finalization and ordinary interpreter exit do not unkey rigctld.
_keyed_rigs = set()
_exiting = False


def _close_keyed_rigs():
    global _exiting
    _exiting = True
    failed = set()
    for rig in tuple(_keyed_rigs):
        try:
            rig.close()
        except BaseException:
            if rig._ptt_deadline is not None:
                failed.add(rig._ptt_deadline[0])
    if failed:
        # Returning from atexit would end the native watchdog too. Retain its
        # sockets and leases, request stop, and let its unchanged grace/ceiling
        # terminate the process. Try every owner before committing stop.
        for watchdog in failed:
            watchdog.stop(.001)
        threading.Event().wait()


atexit.register(_close_keyed_rigs)


class Rig:
    """One rigctld connection. Thread-safe: every exchange holds the lock, so
    a reply can never be mistaken for another caller's.

    Windows ON requires an application-supplied key_policy implementing native
    deadman admission, deadline ownership and guarded socket submission.
    Omit it for receive-only transports.
    """

    def __init__(self, cfg: RigConfig | None = None, *, host: str | None = None,
                 port: int | None = None, timeout_s: float = 2.0, key_policy=None) -> None:
        cfg = cfg or RigConfig()
        self.host = host if host is not None else cfg.host
        self.port = port if port is not None else cfg.port
        self.timeout_s = timeout_s
        self._lock = threading.RLock() if os.name == 'nt' else threading.Lock()
        self._sock: socket.socket | None = None
        self._buf = b""
        self._ptt_deadline = None
        self._ptt_off = None
        # Optional platform policy supplied by the application; standalone Windows
        # clients refuse ON without native protection. hfhost stays stdlib-only.
        self._key_policy = key_policy

    # -- transport ---------------------------------------------------------

    def connect(self) -> None:
        with self._lock:
            self._connect()

    def _connect(self) -> None:
        if self._sock is not None:
            return
        try:
            sock = socket.create_connection((self.host, self.port),
                                            timeout=self.timeout_s)
        except OSError as exc:
            raise RigError(f"rigctld {self.host}:{self.port}: {exc}") from exc
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock, self._buf = sock, b""

    def close(self) -> None:
        with self._lock:
            if self._ptt_deadline is not None:
                # Failure retains both transports and the shared protection.
                # Only an acknowledged OFF permits socket/lease retirement.
                self.ptt(False)
            sock, self._sock = self._sock, None
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    def __enter__(self) -> "Rig":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def command(self, text: str, *, _key_send=None) -> str:
        """Send one CAT command. Windows accepts only f/m/t, F Hz and M mode Hz.

        On Windows all PTT setters, including OFF, enter through Rig.ptt().
        """
        if os.name == 'nt' and ('\n' in text or '\r' in text):
            raise RigError('rigctld command must be a single line')
        if os.name == 'nt' and _WINDOWS_COMMAND.fullmatch(text) is None:
            raise RigError('Windows command allowlist requires one validated f/m/t, F or M command; use Rig.ptt() for PTT')
        return self._command(text, _key_send=_key_send)

    def _command(self, text: str, *, _key_send=None) -> str:
        # Internal exchange, also used by the guarded PTT path. Public Windows
        # command() cannot authorize a PTT setter with a caller-provided hook.
        if os.name == 'nt' and ('\n' in text or '\r' in text):
            raise RigError('rigctld command must be a single line')
        # Named here because this package does not import the modems' own check.
        if os.environ.get('HFMODEM_QUIET') == '1' and re.search(r'(?m)^\+?(T|\\set_ptt)\s+[^0\s]', text):
            raise RigError('quiet session: nothing is transmitted')
        with self._lock:
            if os.name == 'nt' and self._ptt_off is not None and text in ('T 1', 'T 0'):
                try:
                    reply = self._ptt_off.command(text, _key_send=_key_send)
                except OSError as exc:
                    raise RigError(f"rigctld: {text!r}: {exc}") from exc
                if reply != 'RPRT 0':
                    raise RigError(f"rigctld: {text!r} -> {reply}")
                return reply
            self._connect()
            try:
                raw = text.encode("ascii") + b"\n"
                if _key_send is None:
                    self._sock.sendall(raw)
                else:
                    _key_send(self._sock, raw)
                reply = self._readline()
            except OSError as exc:
                self._drop()
                raise RigError(f"rigctld: {text!r}: {exc}") from exc
            if reply.startswith("RPRT "):
                code = reply[5:].strip()
                if code != "0":
                    raise RigError(f"rigctld: {text!r} -> RPRT {code}")
            return reply

    def _readline(self) -> str:
        while b"\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise OSError("rigctld closed the connection")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line.decode("ascii", "replace").strip()

    def _drop(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    # -- CAT ---------------------------------------------------------------

    def set_freq(self, hz: float) -> None:
        self.command(f"F {int(hz)}")

    def set_mode(self, mode: str, passband_hz: int = 0) -> None:
        """passband 0 means the rig's default for that mode."""
        self.command(f"M {mode.upper()} {int(passband_hz)}")

    def ptt(self, on: bool) -> None:
        if os.name != 'nt':
            self.command(f"T {1 if on else 0}")
            return
        with self._lock:
            if on and _exiting:
                raise RigError('rigctld shutdown in progress; transmit refused')
            if not on:
                self._command('T 0')
                if self._ptt_deadline is not None:
                    watchdog, token = self._ptt_deadline
                    with watchdog._deadline_lock:
                        if self._ptt_off is not None:
                            watchdog.release_rigctld(self._ptt_off)
                            self._ptt_off = None
                        watchdog.release(token)
                        self._ptt_deadline = None
                _keyed_rigs.discard(self)
                return
            # The application supplies its process-wide native keying policy.
            try:
                policy = self._key_policy
                if policy is None:
                    raise OSError('Windows native deadman policy unavailable; transmit refused')
                policy.require_native_deadman()
                watchdog = policy._windows_deadman
                with watchdog._deadline_lock:
                    if self._ptt_deadline is None:
                        token = watchdog.borrow(60)
                        self._ptt_deadline = (watchdog, token)
                        try:
                            # rigctld owns PTT independently of this process.
                            # Its single native-owned PTT stream must exist
                            # before any ON byte can reach the server.
                            self._ptt_off = watchdog.protect_rigctld(
                                self.host, self.port, self.timeout_s)
                        except BaseException:
                            watchdog.release(token)
                            self._ptt_deadline = None
                            raise
                        _keyed_rigs.add(self)
                    # Protection setup can block while atexit starts. An owner
                    # missed by its snapshot must never proceed to ON.
                    if _exiting:
                        raise RigError('rigctld shutdown in progress; transmit refused')
                    policy.submit_native_key(
                        lambda: self._command('T 1', _key_send=policy.key_socket),
                        undo=lambda: self._command('T 0'))
            except (ImportError, OSError) as exc:
                raise RigError(f'Windows native deadman PTT failed: {exc}') from exc
