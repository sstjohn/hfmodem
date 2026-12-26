# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""besra's ARDOP host-interface TCP server — the modem side of the dialect.

Speaks ARDOP's two-socket ASCII/binary host interface to a real client (Pat,
Winlink Express) and delegates all link behaviour to a `ModemCore` — the real
`BesraModem`, or the `LoopbackModem` for a radioless run of the dialect (a client
connects, runs an ARQ session, transfers data and disconnects with no radio).

Responsibility split (see `modem_core.py` for the other half):

  * This server owns TCP framing, command syntax, the ``<CMD> now <value>`` echo
    grammar, host-side configuration state, and the length-prefixed data socket.
  * The `ModemCore` owns the NEWSTATE machine, keying, buffering and the
    connect/disconnect edges, reported back through `ModemObserver`.

The command surface, reply grammar and the byte-exact quirks reproduced here
(the ``NEWSTATE`` trailing space, the
``DISCONNECT NOW TRUE`` reply, ``CONSOLELOG`` echoing without ``now``, the
``FORCED`` suffix) are documented in `docs/protocols/ardop/10-HOST-API.md`. besra
reproduces the incumbent's bytes for compatibility; it does not adopt the quirks
into any interface of its own.
"""

from __future__ import annotations

import logging
import math
import queue
import re
import socket
import struct
import threading
import time
from typing import Callable
from hfmodem.core import software
from hfmodem.core.socketpair import SocketPairAcceptor
from hfmodem.core.hostio import Connection, one_listener

from ..burst import cipher as payload_cipher
from . import protocol as P
from .modem_core import LoopbackModem, ModemCore, ModemObserver

#: The word after it in VERSION is one feature each, as the 21 December 2026 ARDOP host
#: document has them, so that a host asks for nothing it was not offered.
VERSION_STRING = f"hfmodem-{software.VERSION}"
MAX_AUX_CALLS = 10
MAX_CALL_REPEATS = 30
MAX_COMMAND = 65535

# Value sets, verbatim from docs/protocols/ardop/10-HOST-API.md §3.3.
_BW_SET = (
    "200FORCED", "500FORCED", "1000FORCED", "2000FORCED",
    "200MAX", "500MAX", "1000MAX", "2000MAX",
)
ARQBW_VALUES = _BW_SET + ("2400MAX",)
CALLBW_VALUES = _BW_SET + ("UNDEFINED",)     # CALLBW additionally accepts UNDEFINED
FECMODE_VALUES = (
    "4FSK.200.50S", "4PSK.200.100S", "4PSK.200.100", "8PSK.200.100",
    "16QAM.200.100", "4FSK.500.100S", "4FSK.500.100", "4PSK.500.100",
    "8PSK.500.100", "16QAM.500.100", "4PSK.1000.100", "8PSK.1000.100",
    "16QAM.1000.100", "4PSK.2000.100", "8PSK.2000.100", "16QAM.2000.100",
    "4FSK.2000.600", "4FSK.2000.600S",
)

# Settings that ask for something besra does not do, and the values it honours, default first.
FIXED = {
    "BUSYBLOCK": (("FALSE",), "no busy detector"),
    "BUSYDET": (("5", "0"), "no busy detector"),
    "EXTRADELAY": (("0",), "no added turnaround delay"),
    "FASTSTART": (("FALSE",), "ARQ data starts at the most robust mode"),
    "INPUTNOISE": (("0",), "no noise source"),
    "SQUELCH": (("5",), "the leader detector has one threshold"),
    "TUNINGRANGE": (("100",), "the tuning range is fixed"),
}
#: Settings that take what an older host sends and keep the one value they have.
SETTLED = {
    "HIGHLATITUDE": (("TRUE", "FALSE"), "FALSE"),
    "MONITORFEED": (("TRUE", "FALSE"), "FALSE"),
    "SLOWCPU": (("TRUE", "FALSE"), "FALSE"),
    "TUNERANGE": (("0", "50", "100", "150", "200"), "100"),
}

DATA_TAGS = ("ARQ", "FEC", "ERR", "IDF")


def _hang_up(sock: socket.socket) -> None:
    # Linux neither sends FIN nor wakes a recv or accept blocked in another
    # thread on close() alone; shutdown does both.
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()


class Fault(Exception):
    """Raised by a command handler; the server renders it ``FAULT <text>``."""


def _valid_call(call: str) -> bool:
    """3–7 alphanumerics, an optional ``-SSID`` (0–15 or a single A–Z).
    docs/protocols/ardop/10-HOST-API.md §3.1 MYCALL. The ASCII guards matter: ``str.isdigit`` is
    true for characters ``int`` rejects (superscripts), so an unguarded parse of
    a byte like 0xB2 would raise rather than reject the callsign."""
    base, _, ssid = call.partition("-")
    if not (3 <= len(base) <= 7 and base.isascii() and base.isalnum()):
        return False
    if "-" in call:
        if ssid.isascii() and ssid.isdigit():
            return 0 <= int(ssid) <= 15
        return len(ssid) == 1 and ssid.isascii() and ssid.isalpha()
    return True


def _valid_grid(grid: str) -> bool:
    """Maidenhead 2/4/6/8 chars; loose field/square/subsquare check."""
    g = grid.upper()
    n = len(g)
    if n not in (2, 4, 6, 8):
        return False
    ok = g[0:2].isalpha()
    if n >= 4:
        ok = ok and g[2:4].isdigit()
    if n >= 6:
        ok = ok and g[4:6].isalpha()
    if n >= 8:
        ok = ok and g[6:8].isdigit()
    return ok


class _Reports:
    """What the modem reports, to whoever has it."""

    def __init__(self, to):
        self.to = to

    def __getattr__(self, name):
        return getattr(self.to, name)


class HostServer(ModemObserver):
    """The two-port ARDOP host server over a pluggable `ModemCore`."""

    def __init__(self, modem: ModemCore | None = None, *,
                 host: str = "127.0.0.1", control_port: int = P.DEFAULT_CONTROL_PORT,
                 data_port: int | None = None, quiet: bool = False,
                 half_open_timeout: float = 5.0, output_block_limit: int = 1024) -> None:
        if not 1 <= output_block_limit <= 65532:
            raise ValueError("output payload blocks must be 1..65532 bytes")
        self.modem = modem or LoopbackModem()
        self.output_block_limit = output_block_limit
        self.half_open_timeout = half_open_timeout
        self.pairing_guarantee = "requires exclusive supervised endpoint isolation"
        self._pairs = None
        self._attachment_lock = threading.RLock()
        self.host = host                       # loopback by default; ardopcf binds 0.0.0.0
        self.control_port = control_port
        # Port 0 means "any free port", so the +1 derivation would ask for
        # port 1; both sockets go ephemeral instead, and `start()` writes the
        # ports actually bound back into these attributes.
        if data_port is not None:
            self.data_port = data_port
        else:
            self.data_port = 0 if control_port == 0 else P.data_port_for(control_port)
        self.quiet = quiet

        # Host-side config state (the server owns config; the modem owns the link).
        self._cfg: dict[str, str] = {
            "ARQTIMEOUT": "90", "ARQBW": "500MAX", "CALLBW": "UNDEFINED",
            "PROTOCOLMODE": "ARQ", "LISTEN": "TRUE", "GRIDSQUARE": "",
            "LEADER": "240", "TRAILER": "20", "DRIVELEVEL": "100",
            "AUTOBREAK": "TRUE", "ENABLEPINGACK": "TRUE", "CWID": "FALSE",
            "FECMODE": "4FSK.500.100", "FECREPEATS": "0", "FECID": "FALSE",
            "FSKONLY": "FALSE", "MONITOR": "TRUE", "USE600MODES": "FALSE",
            "CONSOLELOG": "6", "LOGLEVEL": "6", "CMDTRACE": "FALSE",
            "DEBUGLOG": "FALSE", "RXLEVEL": "100",
            "TXLEVEL": "100", "MYAUX": "",
            "CODEC": "TRUE", "RADIOCTRL": "FALSE",
            "BESRABURST": "TRUE" if self.modem.burst else "FALSE",
            "SPEEDREPORT": "FALSE", "SNREPORT": "FALSE",
        } | {name: values[0] for name, (values, _) in FIXED.items()}
        self._mycall = ""
        self._initializing = False
        self._speed: str | None = None         # the last SPEED report
        self._sn_after = 0.                    # when the next SN report may go out
        self._reports = _Reports(self)
        #: Where the station also serves this modem's WMHI interface, or 0.
        self.wmhi_port = 0

        self._cmd_lock = threading.Lock()      # serialises writes to the command socket
        self._cmd_sock: socket.socket | None = None
        self._data_lock = threading.Lock()
        self._data_sock: socket.socket | None = None
        self._running = False
        self._managed_endpoints = False
        self._listeners: list[socket.socket] = []
        self._accepting: list[threading.Thread] = []
        self._table = self._build_table()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> tuple[int, int]:
        """Bind both listeners and start accepting; returns the ports actually
        bound, which is the whole point of asking for port 0."""
        cmd_l = self._listen(self.control_port)
        try:
            data_l = self._listen(self.data_port)
        except OSError:
            cmd_l.close()
            raise
        try:
            self.start_attached(managed=False)
        except BaseException:
            cmd_l.close()
            data_l.close()
            raise
        self.control_port = cmd_l.getsockname()[1]
        self.data_port = data_l.getsockname()[1]
        self._log(f"besra host: control :{self.control_port}  data :{self.data_port}")
        self._listeners = [cmd_l, data_l]
        self._pairs = SocketPairAcceptor((cmd_l, data_l), self._serve_pair,
                                         half_open_timeout=self.half_open_timeout)
        self._pairs.start()
        return self.control_port, self.data_port

    def start_attached(self, *, managed=True) -> None:
        """Start the owner with endpoints supplied by an exclusive supervisor.

        No legacy listeners are bound here. The supervisor supplies each pair
        only after its private attachment/lease checks succeed.
        """
        if self._running:
            raise RuntimeError('ARDOP host already started')
        self.modem.start(self._reports)
        self._managed_endpoints = managed
        self._running = True

    def serve_attached(self, command, data) -> None:
        if not self._running:
            raise RuntimeError('ARDOP host owner is not running')
        self._serve_pair(command, data)

    def stop(self, timeout=5.0) -> bool:
        """Undoes `start`: the listeners close, the accept loops unwind on them,
        and any attached host loses both sockets."""
        self._running = False
        if self._pairs is not None:
            self._pairs.stop(timeout=timeout)
        with self._cmd_lock:
            cmd, self._cmd_sock = self._cmd_sock, None
        with self._data_lock:
            data, self._data_sock = self._data_sock, None
        for sock in (*self._listeners, cmd, data):
            if sock is not None:
                _hang_up(sock)
        for t in self._accepting:
            t.join(timeout=1.0)
        self._listeners, self._accepting = [], []
        self.modem.stop()
        return True

    def serve_forever(self) -> None:
        self.start()
        try:
            while self._running:
                threading.Event().wait(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def _listen(self, port: int) -> socket.socket:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        one_listener(s)
        s.bind((self.host, port))
        s.listen(1)
        return s

    def lend(self) -> bool:
        """Leave the modem to the station's other host interface, if no host has it."""
        return self._pairs is not None and self._pairs.lend()

    def take_back(self) -> None:
        """The modem as our own host left it."""
        self.report_to(self)
        cfg, modem = self._cfg, self.modem
        try:
            for put_back, *value in (
                    *((self._on_set, name, cfg[name]) for name in ("ARQBW", "CALLBW", "CWID")),
                    (modem.restore_mycall, self._mycall),
                    (modem.set_myaux, [call for call in cfg["MYAUX"].split(",") if call]),
                    (modem.set_protocolmode, cfg["PROTOCOLMODE"]), (self._on_set, "LISTEN", cfg["LISTEN"])):
                try:
                    put_back(*value)
                except Exception as error:  # noqa: BLE001 -- one refused leaves the others to put back
                    logging.getLogger(__name__).warning("ARDOP: %s not put back: %s", value, error)
        finally:
            self._pairs.take_back()

    def report_to(self, observer) -> None:
        self._reports.to = observer

    def _serve_pair(self, cmd, data):
        cmd = Connection(cmd, line=True)
        data = Connection(data)
        with self._cmd_lock:
            self._cmd_sock = cmd
        with self._data_lock:
            self._data_sock = data
        workers = [threading.Thread(target=self._serve_command, args=(cmd,), daemon=True),
                   threading.Thread(target=self._serve_data, args=(data,), daemon=True)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        for conn in (cmd, data):
            conn.join_workers()

    # -- command socket ----------------------------------------------------

    def _serve_command(self, conn: socket.socket) -> None:
        # A command holds its thread while the frame it sends is on the air, so
        # another one reads on and a command that ends all sending is heard at once.
        lines = queue.SimpleQueue()
        worker = threading.Thread(target=self._dispatch_lines, args=(conn, lines), daemon=True)
        worker.start()
        buf, too_long = bytearray(), False
        try:
            while self._running:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
                # Reassemble CR-terminated lines across segments; any number per
                # segment (spec §7 "Server tolerance").
                while b"\r" in buf:
                    line, _, rest = buf.partition(b"\r")
                    del buf[:]
                    buf.extend(rest)
                    if too_long or len(line) > MAX_COMMAND:
                        too_long = False
                        self._send_cmd("FAULT command too long")
                        continue
                    text = line.decode("latin-1", "replace")
                    quiet = conn is self._cmd_sock and text.upper().split() in (
                        ["CODEC", "FALSE"], ["PROTOCOLMODE", "RXO"])
                    if quiet:
                        self.modem.hold_transmit(True)
                    lines.put((text, quiet))
                if len(buf) > MAX_COMMAND:
                    too_long = True
                    del buf[:]
        except OSError:
            pass
        finally:
            lines.put(None)
            worker.join()

    def _dispatch_lines(self, conn, lines) -> None:
        while (item := lines.get()) is not None:
            line, quiet = item
            try:
                with self._attachment_lock:
                    if self._running and conn is self._cmd_sock:
                        self._dispatch(line)
            finally:
                if quiet:
                    self.modem.hold_transmit(False)
            if not self._running:
                break
        self._host_link_lost(conn)

    def _dispatch(self, raw: str) -> None:
        line = raw.strip("\n").rstrip()
        if not line or line.upper() == "RDY":   # blank lines and a leading RDY ACK are swallowed
            return
        parts = line.split()
        cmd = parts[0].upper()                   # the modem upper-cases before dispatch
        args = parts[1:]
        handler = self._table.get(cmd)
        if handler is None:
            self._send_cmd(f"FAULT {cmd} not recognized")
            return
        try:
            reply = handler(args, line)
        except Fault as f:
            self._send_cmd(f"FAULT {f}")
            return
        except Exception as e:                # a handler bug must not kill the reader
            self._send_cmd(f"FAULT {cmd} {e}")
            return
        if reply is not None:
            self._send_cmd(reply)

    def _send_cmd(self, text: str) -> None:
        with self._cmd_lock:
            if self._cmd_sock is not None:
                try:
                    self._cmd_sock.send_bounded(text.encode("latin-1") + P.CR)
                except OSError:
                    self._cmd_sock = None

    # -- data socket -------------------------------------------------------

    def _host_link_lost(self, conn) -> None:
        """Lose the entire attachment, including an unfinished acquisition."""
        with self._attachment_lock:
            if conn is not self._cmd_sock and conn is not self._data_sock:
                return
            with self._cmd_lock:
                cmd, self._cmd_sock = self._cmd_sock, None
            with self._data_lock:
                data, self._data_sock = self._data_sock, None
            for sock in (cmd, data):
                if sock is not None:
                    _hang_up(sock)
            self.modem.set_listen(False)
            for name in ("LISTEN", "SPEEDREPORT", "SNREPORT"):
                self._cfg[name] = "FALSE"
            self.modem.abort(silent=True)
            self.modem.purge_buffer()
            if self.modem.settles:
                self.modem.when_settled(None)
            self.modem.forget_purged()       # the next host is not offered this one's bytes

    def _serve_data(self, conn: socket.socket) -> None:
        try:
            while self._running:
                hdr = self._recv_exactly(conn, 2)
                if hdr is None:
                    break
                (length,) = struct.unpack(">H", hdr)
                payload = self._recv_exactly(conn, length)
                if payload is None:
                    break
                with self._attachment_lock:
                    if conn is not self._data_sock:
                        return
                    self.modem.transmit(bytes(payload))
        except OSError:
            pass
        finally:
            self._host_link_lost(conn)

    @staticmethod
    def _recv_exactly(conn: socket.socket, n: int) -> bytearray | None:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return buf

    def _send_data(self, tag: str, blob: bytes) -> None:
        # modem→host block: <2-byte BE length><3-char tag><payload>; length
        # counts the tag + payload (spec §5 "Data path", §6).
        if tag not in DATA_TAGS:
            raise ValueError("unknown ARDOP data tag")
        with self._data_lock:
            if self._data_sock is not None and not self._initializing:
                try:
                    for offset in range(0, max(1, len(blob)), self.output_block_limit):
                        body = tag.encode("ascii") + blob[offset:offset + self.output_block_limit]
                        self._data_sock.send_bounded(struct.pack(">H", len(body)) + body)
                except OSError:
                    self._data_sock = None

    # -- ModemObserver: modem→host notifications on the command socket ------

    def modem_newstate(self, state: str) -> None:
        self._send_cmd(f"NEWSTATE {state} ")     # trailing space reproduces ARQ.c:338

    def modem_connected(self, remote: str, bw: int) -> None:
        self._send_cmd(f"CONNECTED {remote} {bw}")

    def modem_disconnected(self) -> None:
        self._speed = None
        self._send_cmd("DISCONNECTED")

    def modem_ptt(self, on: bool) -> None:
        self._send_cmd(f"PTT {'TRUE' if on else 'FALSE'}")

    def modem_buffer(self, nbytes: int) -> None:
        self._send_cmd(f"BUFFER {nbytes}")

    def modem_data_received(self, kind: str, blob: bytes) -> None:
        self._send_data(kind, blob)

    def modem_busy(self, on: bool) -> None:
        self._send_cmd(f"BUSY {'TRUE' if on else 'FALSE'}")

    def modem_pending(self, cancel: bool = False) -> None:
        self._send_cmd("CANCELPENDING" if cancel else "PENDING")

    def modem_target(self, call: str) -> None:
        self._send_cmd(f"TARGET {call}")

    def modem_status(self, text: str) -> None:
        self._send_cmd(f"STATUS {text}")

    def modem_width(self, hz: int) -> None:
        self._send_cmd(f"BW {hz}")

    def modem_encrypted(self) -> None:
        self._send_cmd("ENCRYPTED LINK")

    def modem_speed(self, text: str) -> None:
        if self._cfg["SPEEDREPORT"] == "TRUE" and text != self._speed:
            self._speed = text
            self._send_cmd(f"SPEED {text}")

    def modem_sn(self, db: float) -> None:
        now = time.monotonic()
        if self._cfg["SNREPORT"] != "TRUE" or now < self._sn_after:
            return
        self._sn_after = now + 1
        self._send_cmd(f"SN {db:.1f}" if math.isfinite(db) else "SN UNAVAILABLE")

    def modem_rejected(self, remote: str, busy: bool) -> None:
        self._send_cmd(f"REJECTED{'BUSY' if busy else 'BW'} {remote}")

    def modem_ping(self, caller: str, target: str, sn_db: int, quality: int) -> None:
        self._send_cmd(f"PING {caller}>{target} {sn_db} {quality}")

    def modem_pingack(self, sn_db: int, quality: int) -> None:
        self._send_cmd(f"PINGACK {sn_db} {quality}")

    def modem_pingreply(self) -> None:
        self._send_cmd("PINGREPLY")

    def modem_fault(self, text: str) -> None:
        self._send_cmd(f"FAULT {text}")

    def modem_refused(self, text: str) -> None:
        self._send_cmd(f"FAULT {text}")

    # -- command table -----------------------------------------------------

    def _build_table(self) -> dict[str, Callable[[list[str], str], str | None]]:
        t: dict[str, Callable[[list[str], str], str | None]] = {}

        def bool_knob(name: str, *, extra: tuple[str, ...] = ()):
            def h(args, _line):
                if not args:
                    return f"{name} {self._cfg[name]}"
                v = args[0].upper()
                if v not in ("TRUE", "FALSE") + extra:
                    raise Fault(f"Syntax Err: {name} {args[0]}")
                self._on_set(name, v)
                self._cfg[name] = v
                return f"{name} now {v}"
            return h

        def int_knob(name: str, lo: int, hi: int, round_to: int = 1):
            def h(args, _line):
                if not args:
                    return f"{name} {self._cfg[name]}"
                try:
                    n = int(args[0])
                except ValueError:
                    raise Fault(f"Syntax Err: {name} {args[0]}")
                if not lo <= n <= hi:
                    raise Fault(f"Syntax Err: {name} {args[0]}")
                if round_to > 1:
                    n = ((n + round_to - 1) // round_to) * round_to   # round up, as ardopcf does
                self._on_set(name, str(n))
                self._cfg[name] = str(n)
                return f"{name} now {n}"
            return h

        def enum_knob(name: str, values: tuple[str, ...], *, in_session_fault=False):
            def h(args, _line):
                if not args:
                    return f"{name} {self._cfg[name]}"
                v = args[0].upper()
                if v not in values:
                    raise Fault(f"Syntax Err: {name} {args[0]}")
                if in_session_fault and self.modem.state not in (P.ArdopState.DISC, P.ArdopState.OFFLINE):
                    raise Fault(f"Not from state {self.modem.state}")
                self._on_set(name, v)
                self._cfg[name] = v
                return f"{name} now {v}"
            return h

        # Boolean knobs.
        for name in ("AUTOBREAK", "BUSYBLOCK", "ENABLEPINGACK", "FECID",
                     "FSKONLY", "MONITOR", "USE600MODES", "LISTEN",
                     "FASTSTART", "CMDTRACE", "DEBUGLOG", "CODEC", "RADIOCTRL"):
            t[name] = bool_knob(name)
        t["CWID"] = bool_knob("CWID", extra=("ONOFF",))

        # Integer knobs (range, optional rounding) from the §3.1 table.
        t["ARQTIMEOUT"] = int_knob("ARQTIMEOUT", 30, 600)
        t["BUSYDET"] = int_knob("BUSYDET", 0, 10)
        t["DRIVELEVEL"] = int_knob("DRIVELEVEL", 0, 100)   # ardopcf accepts 0
        t["EXTRADELAY"] = int_knob("EXTRADELAY", 0, 100000)
        t["FECREPEATS"] = int_knob("FECREPEATS", 0, 5)
        t["LEADER"] = int_knob("LEADER", 120, 2500, round_to=10)
        t["LOGLEVEL"] = int_knob("LOGLEVEL", 1, 6)
        t["SQUELCH"] = int_knob("SQUELCH", 1, 10)
        t["TRAILER"] = int_knob("TRAILER", 0, 200, round_to=10)
        t["TUNINGRANGE"] = int_knob("TUNINGRANGE", 0, 200)
        t["INPUTNOISE"] = int_knob("INPUTNOISE", 0, 100000)
        t["RXLEVEL"] = int_knob("RXLEVEL", 0, 100)
        t["TXLEVEL"] = int_knob("TXLEVEL", 0, 100)

        for name in ("SPEEDREPORT", "SNREPORT"):         # set only: a bare one is no query
            def report(args, line, knob=bool_knob(name)):
                if not args:
                    raise Fault(f"Syntax Err: {line}")
                self._speed, self._sn_after = None, 0.
                return knob(args, line)
            t[name] = report

        def encryption(name, off):
            def h(args, _line):          # the line may hold a key, so no reply repeats it
                if payload_cipher.provider() is not None:
                    raise Fault(f"{name} is set by the installed payload cipher")
                if not args:
                    return f"{name} {off[0]}"
                if args[0].upper() not in off[1:]:
                    raise Fault(f"{name} needs a payload cipher, and none is installed")
                self._send_cmd(f"{name} now {off[0]}")
                return "ENCRYPTION DISABLED" if name == "ENCRYPTION" else None
            return h
        t["ENCRYPTION"] = encryption("ENCRYPTION", ("OFF", "OFF", "FALSE"))
        t["ENCRYPTIONKEY"] = encryption("ENCRYPTIONKEY", ("NONE",))
        t["ENCRYPTIONREQUIRED"] = encryption("ENCRYPTIONREQUIRED", ("FALSE", "FALSE"))

        def settled_knob(name, values, kept):
            def h(args, line):
                if args and args[0].upper() not in values:
                    raise Fault(f"{name} expected TRUE or FALSE" if "TRUE" in values
                                else f"Syntax Err: {line}")
                now = " now" if args and name in ("SLOWCPU", "TUNERANGE") else ""
                return f"{name}{now} {kept}"
            return h
        for name, (values, kept) in SETTLED.items():
            t[name] = settled_knob(name, values, kept)

        # CONSOLELOG echoes WITHOUT `now` (spec §7 quirk).
        def consolelog(args, _line):
            if not args:
                return f"CONSOLELOG {self._cfg['CONSOLELOG']}"
            try:
                n = int(args[0])
                assert 1 <= n <= 6
            except (ValueError, AssertionError):
                raise Fault(f"Syntax Err: CONSOLELOG {args[0]}")
            self._cfg["CONSOLELOG"] = str(n)
            return f"CONSOLELOG {n}"
        t["CONSOLELOG"] = consolelog

        # Enums.
        t["BESRABURST"] = enum_knob("BESRABURST", ("TRUE", "FALSE"), in_session_fault=True)
        width = enum_knob("ARQBW", ARQBW_VALUES, in_session_fault=True)

        def arqbw(args, line):
            wide = "2400MAX"
            if (args and self.modem.state not in (P.ArdopState.DISC, P.ArdopState.OFFLINE)
                    and (args[0].upper() == wide) != (self._cfg["ARQBW"] == wide)):
                raise Fault("bandwidth extension cannot change while connected")
            return width(args, line)
        t["ARQBW"] = arqbw
        t["CALLBW"] = enum_knob("CALLBW", CALLBW_VALUES)
        t["FECMODE"] = enum_knob("FECMODE", FECMODE_VALUES)

        # PROTOCOLMODE accepts anything (dead-code validation), forces DISC,
        # echoes the raw parameter (spec §7 quirk).
        def protocolmode(args, _line):
            if not args:
                return f"PROTOCOLMODE {self._cfg['PROTOCOLMODE']}"
            raw = args[0]
            mode = raw.upper() if raw.upper() in ("RXO", "FEC") else "ARQ"
            self._cfg["PROTOCOLMODE"] = mode
            self.modem.set_protocolmode(mode)
            if self.modem.connected:
                self.modem.abort()
            return f"PROTOCOLMODE now {raw}"
        t["PROTOCOLMODE"] = protocolmode

        # Identity.
        def mycall(args, _line):
            if not args:
                return f"MYCALL {self._mycall}" if self._mycall else "MYCALL"
            call = args[0].upper()
            if not _valid_call(call):
                raise Fault(f"Syntax Err: MYCALL {args[0]}")
            if (self.modem.state not in (P.ArdopState.DISC, P.ArdopState.OFFLINE)
                    and call != self._mycall):
                raise Fault(f"Not from state {self.modem.state}")
            self.modem.set_mycall(call)
            self._mycall = call
            return f"MYCALL now {call}"
        t["MYCALL"] = mycall

        def myaux(args, _line):
            if not args:
                return f"MYAUX {self._cfg['MYAUX']}"
            calls = " ".join(args).replace(",", " ").split()
            if len(calls) > MAX_AUX_CALLS or any(not _valid_call(c.upper()) for c in calls):
                self.modem.set_myaux(())
                self._cfg["MYAUX"] = ""          # an illegal call clears the whole list
                raise Fault(f"Syntax Err: MYAUX {' '.join(args)}")
            val = ",".join(c.upper() for c in calls)
            self.modem.set_myaux(calls)
            self._cfg["MYAUX"] = val
            return f"MYAUX now {val}"
        t["MYAUX"] = myaux

        def gridsquare(args, _line):
            if not args:
                return f"GRIDSQUARE {self._cfg['GRIDSQUARE']}"
            if not _valid_grid(args[0]):
                raise Fault(f"Syntax Err: GRIDSQUARE {args[0]}")
            g = args[0][:2].upper() + args[0][2:]
            self._cfg["GRIDSQUARE"] = g
            self.modem.set_gridsquare(g)
            return f"GRIDSQUARE now {g}"
        t["GRIDSQUARE"] = gridsquare

        # String device knobs (stored + echoed; audio not actually rerouted).
        for name in ("CAPTURE", "PLAYBACK"):
            def strk(args, _line, _n=name):
                if not args:
                    return f"{_n} {self._cfg.get(_n, '')}"
                self._cfg[_n] = args[0]
                return f"{_n} now {args[0]}"
            t[name] = strk
        t["CAPTUREDEVICES"] = lambda a, l: f"CAPTUREDEVICES {self._cfg.get('CAPTURE', '')}"
        t["PLAYBACKDEVICES"] = lambda a, l: f"PLAYBACKDEVICES {self._cfg.get('PLAYBACK', '')}"

        # Queries.
        t["VERSION"] = lambda a, l: " ".join(["VERSION", VERSION_STRING, *self._features()])
        t["STATE"] = lambda a, l: f"STATE {self.modem.state}"
        t["BUFFER"] = lambda a, l: f"BUFFER {self.modem.queued}"

        # Actions / session verbs.
        t["INITIALIZE"] = self._cmd_initialize
        t["ARQCALL"] = self._cmd_arqcall
        t["BURSTCALL"] = self._cmd_burstcall
        t["CONNECT"] = self._cmd_connect
        t["PING"] = self._cmd_ping
        t["DISCONNECT"] = self._cmd_disconnect
        t["ABORT"] = self._cmd_abort
        t["DD"] = self._cmd_abort                        # alias
        t["SENDID"] = self._cmd_sendid
        t["FECSEND"] = self._cmd_fecsend
        t["PURGEBUFFER"] = self._cmd_purgebuffer
        t["CL"] = self._cmd_cl                            # PTC-emulator PURGEBUFFER alias
        t["RESTOREBUFFER"] = t["RESTORBUFFER"] = self._cmd_restorebuffer
        t["DATATOSEND"] = self._cmd_datatosend
        t["TWOTONETEST"] = self._cmd_twotonetest
        t["CLOSE"] = self._cmd_close
        t["BREAK"] = self._cmd_break
        if self.modem.settles:
            t["CALLREADY"] = self._cmd_callready
        t["FAULT"] = lambda a, l: self._log("host: " + l)    # a host's own complaint, to be noted

        # Radio-control stubs (no CAT layer on a desktop besra).
        t["RADIOFREQ"] = lambda a, l: self._raise(l if a else "RADIOFREQ command string missing")
        t["RADIOHEX"] = lambda a, l: None                # silently ignored, no CAT
        t["RADIOPTTON"] = lambda a, l: self._raise("RADIOPTTON CAT Port not defined")
        t["RADIOPTTOFF"] = lambda a, l: self._raise("RADIOPTTOFF CAT Port not defined")
        return t

    def _features(self):
        yield f"ARQCALLMAX={MAX_CALL_REPEATS}"
        if self.modem.settles:
            yield "CALLREADY=1"
        if self.modem.burst:
            yield from ("BURSTCALL=1", f"BURSTCALLMAX={MAX_CALL_REPEATS}")
        if self.wmhi_port:
            yield f"WMHI={self.wmhi_port}"

    # -- helpers used by handlers -----------------------------------------

    @staticmethod
    def _raise(text: str):
        raise Fault(text)

    def _on_set(self, name: str, value: str) -> None:
        """Propagate the config knobs the modem cares about."""
        if name in FIXED and value not in FIXED[name][0]:
            raise Fault(f"{name} {value} unsupported: {FIXED[name][1]}")
        if name == "LISTEN":
            self.modem.set_listen(value == "TRUE")
        elif name == "BESRABURST":
            self.modem.set_burst(value == "TRUE")
        elif name == "ARQBW":
            if value == "2400MAX" and not self.modem.burst:
                raise Fault(f"Syntax Err: ARQBW {value}")
            forced = value.endswith("FORCED")
            self.modem.set_bandwidth(int(value[:-6] if forced else value[:-3]), forced)
        elif name == "CALLBW":
            if value == "UNDEFINED":
                self.modem.set_call_bandwidth(None, False)
            else:
                forced = value.endswith("FORCED")
                self.modem.set_call_bandwidth(int(value[:-6] if forced else value[:-3]), forced)
        elif name == "FSKONLY":
            self.modem.set_fskonly(value == "TRUE")
        elif name == "MONITOR":
            self.modem.set_monitor(value == "TRUE")
        elif name == "ENABLEPINGACK":
            self.modem.set_pingack(value == "TRUE")
        elif name == "CODEC":
            self.modem.set_codec(value == "TRUE")
        elif name == "RADIOCTRL":
            self.modem.set_radioctrl(value == "TRUE")
        elif name == "DRIVELEVEL":
            self.modem.set_drivelevel(int(value))
        elif name == "AUTOBREAK":
            self.modem.set_autobreak(value == "TRUE")
        elif name == "ARQTIMEOUT":
            self.modem.set_arqtimeout(int(value))
        elif name == 'LEADER':
            self.modem.set_leader(int(value))
        elif name == 'TRAILER':
            self.modem.set_trailer(int(value))
        elif name == 'CWID':
            self.modem.set_cwid(value)
        elif name == 'USE600MODES' and value == 'TRUE':
            # The PHY has classic 600-baud frames, but the ARQ ladder does not.
            raise Fault('USE600MODES TRUE unsupported: no 600-baud ARQ mode')

    def _cmd_break(self, args, line):
        if args:
            raise Fault(f"Syntax Err: {line}")
        self.modem.break_link()
        return "BREAK"

    # -- session-verb handlers --------------------------------------------

    def _cmd_initialize(self, args, line):
        self._initializing = True
        try:
            self.modem.abort()
            self.modem.purge_buffer()
        finally:
            self._initializing = False
        return "INITIALIZE"

    def _cmd_arqcall(self, args, line):
        target, repeats = self._call_arguments(args, line, "10")
        if repeats > MAX_CALL_REPEATS:
            raise Fault(f"Syntax Err: {line}")
        self.modem.connect(target, repeats)
        return line                                       # echo original, case-preserved

    def _cmd_burstcall(self, args, line):
        if any(word.upper() == "VIA" for word in args[1:]):
            raise Fault("BURSTCALL VIA is for FM only")
        target, repeats = self._call_arguments(args, line, "5")
        if repeats > MAX_CALL_REPEATS:
            raise Fault(f"BURSTCALL fast attempt count must be 1 to {MAX_CALL_REPEATS}")
        if self.modem.state != P.ArdopState.DISC:
            raise Fault("BURSTCALL modem is not idle")
        self.modem.burst_connect(target, repeats)
        return line

    def _call_arguments(self, args, line, default):
        if len(args) not in (1, 2):
            raise Fault(f"Syntax Err: {line}")
        target, rep = (*args, default)[:2]
        if not _valid_call(target.upper()):
            raise Fault(f"Syntax Err: {line}")
        if not self._mycall:
            raise Fault("MYCALL not set")
        if self._cfg["PROTOCOLMODE"] != "ARQ":
            raise Fault("Not from mode " + self._cfg["PROTOCOLMODE"])
        return target.upper(), self._repeats(rep, line)

    @staticmethod
    def _repeats(word, line):
        if not (word.isascii() and word.isdigit() and int(word)):
            raise Fault(f"Syntax Err: {line}")
        return int(word)

    def _cmd_connect(self, args, line):
        """Trimode's call-only legacy verb, with the published 2015 reply.

        This compatibility form calls at the width ARQCALL would, with the modem's
        ten-repeat default (Winlink setup advice, 2026-12-14); ARQCALL retains its
        explicit per-call budget and original-line echo. Neither reply is a claim
        that RF connected.
        """
        if len(args) != 1 or not _valid_call(args[0].upper()):
            raise Fault('Connect Failure')
        if not self._mycall or self._cfg['PROTOCOLMODE'] != 'ARQ':
            raise Fault('Connect Failure')
        try:
            if self.modem.state != P.ArdopState.DISC:
                raise ValueError('contact already active or codec offline')
            self.modem.connect(args[0].upper())
        except Exception:
            raise Fault('Connect Failure') from None
        return 'CONNECT IN PROCESS'

    def _cmd_ping(self, args, line):
        if not self._mycall:
            raise Fault("MYCALL not set")
        if len(args) != 2 or not _valid_call(args[0].upper()):
            raise Fault(f"Syntax Err: {line}")
        repeats = self._repeats(args[1], line)
        if self.modem.state != P.ArdopState.DISC:
            raise Fault(f"No PING from state {self.modem.state}")
        if self._cfg["PROTOCOLMODE"] == "RXO":
            raise Fault("Not from mode RXO")
        self._send_cmd(line)
        self.modem.ping(args[0].upper(), repeats)

    def _cmd_disconnect(self, args, line):
        if self.modem.connected:
            self.modem.disconnect()
            return "DISCONNECT NOW TRUE"
        return "DISCONNECT IGNORED"

    def _cmd_abort(self, args, line):
        self.modem.abort()
        return "ABORT"

    def _cmd_sendid(self, args, line):
        if not self._mycall:
            raise Fault("MYCALL not set")
        if self.modem.state != P.ArdopState.DISC:
            raise Fault(f"Not from State {self.modem.state}")
        self.modem.send_id()
        return "SENDID"

    def _cmd_fecsend(self, args, line):
        if not args or args[0].upper() not in ("TRUE", "FALSE"):
            raise Fault(f"Syntax Err: {line}")
        if not self._mycall:
            raise Fault("MYCALL not set")
        self.modem.fec_send(args[0].upper() == "TRUE", self._cfg["FECMODE"],
                            int(self._cfg["FECREPEATS"]), self._cfg["FECID"] == "TRUE")
        return f"FECSEND now {args[0].upper()}"

    def _cmd_purgebuffer(self, args, line):
        # Empties the outbound buffer and nothing else: a host clearing a stalled
        # queue keeps its ARQ session (spec §3.1). The modem reports the new depth
        # as the async BUFFER.
        self.modem.purge_buffer()
        return "PURGEBUFFER"

    def _cmd_restorebuffer(self, args, line):
        self.modem.restore_buffer()                       # the new depth goes out as BUFFER
        return "RESTOREBUFFER"

    def _cmd_cl(self, args, line):
        self.modem.purge_buffer()                         # async BUFFER only, no echo
        return None

    def _cmd_datatosend(self, args, line):
        if not args:
            return f"DATATOSEND {self.modem.queued}"
        if args[0] == "0":
            self.modem.purge_buffer()
            return "DATATOSEND now 0"
        raise Fault(f"Syntax Err: {line}")

    def _cmd_callready(self, args, line):
        if len(args) != 1 or not re.fullmatch("[0-9A-Fa-f]{32}", args[0]):
            raise Fault(f"Syntax Err: {line}")
        token = args[0].upper()
        self._send_cmd(f"CALLREADY {token}")              # before the report it asks for
        self.modem.when_settled(lambda: self._send_cmd(f"STATUS CALLREADY {token}"))

    def _cmd_twotonetest(self, args, line):
        if self.modem.state != P.ArdopState.DISC:
            raise Fault(f"Not from state {self.modem.state}")
        self.modem.two_tone_test()
        return "TWOTONETEST"

    def _cmd_close(self, args, line):
        self._send_cmd("CLOSE")
        if self._managed_endpoints:
            # The compatibility child owns this attachment's lifetime. Losing
            # its sockets ends that child without stopping the station owner.
            # A later child gets a fresh lease and cannot inherit this close.
            self._host_link_lost(self._cmd_sock)
        else:
            self._running = False
        return None

    def _log(self, msg: str) -> None:
        if not self.quiet:
            print(msg, flush=True)
