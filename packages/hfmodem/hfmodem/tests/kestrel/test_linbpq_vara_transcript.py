# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""LinBPQ's mail server and two Pat users, replayed against the VARA host port.

The fixture is both host ports of an off-air run of
``tools/compatibility/linbpq_post_office.py`` (2026-11-20): WI9YZA posts to KD0DLK
through BPQMail at W9SSJ-10, KD0DLK collects it and replies, WI9YZA collects the
reply. A scripted modem stands in for the air, so the replay pins what the server
itself owns: every reply LinBPQ and Pat got, the session verbs their commands
drive, and B2F bytes crossing the host unchanged in both directions.
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import queue
import select
import socket
import threading
import time

import pytest

from hfmodem.kestrel.host.modem_core import ModemCore
from hfmodem.kestrel.host.server import VaraServer


FIXTURE = Path(__file__).with_name("fixtures") / "linbpq-post-office-1120.jsonl"
pytestmark = pytest.mark.skipif(not FIXTURE.is_file(), reason="host transcript fixtures are not in this tree")
TIMEOUT = 30.0


class ScriptedModem(ModemCore):
    def __init__(self, attached):
        self.attached = attached
        self.verbs = []
        self.tx = queue.Queue()

    def start(self, observer):
        self.observer = observer
        self.attached.put(self)

    def stop(self):
        pass

    @property
    def connected(self):
        return self.observer.state == "connected"

    def set_mycall(self, calls):
        self.verbs.append(("mycall", tuple(calls)))

    def set_bandwidth(self, bw):
        self.verbs.append(("bandwidth", bw))

    def set_listen(self, on):
        self.verbs.append(("listen", on))

    def set_compression(self, mode):
        self.verbs.append(("compression", mode))

    def set_session_mode(self, mode):
        self.verbs.append(("session_mode", mode))

    def connect(self, src, dst, vias=None):
        self.verbs.append(("connect", src, dst, vias))

    def disconnect(self):
        self.verbs.append(("disconnect",))

    def abort(self):
        self.verbs.append(("abort",))

    def transmit(self, blob):
        self.tx.put(bytes(blob))


def _receive(sock, size):
    result = bytearray()
    deadline = time.monotonic() + TIMEOUT
    while len(result) < size:
        remaining = deadline - time.monotonic()
        assert remaining > 0, "timed out receiving transcript bytes"
        sock.settimeout(remaining)
        chunk = sock.recv(size - len(result))
        assert chunk, "socket closed before transcript bytes arrived"
        result.extend(chunk)
    return bytes(result)


def _line(sock):
    result = bytearray()
    deadline = time.monotonic() + TIMEOUT
    while not result.endswith(b"\r"):
        remaining = deadline - time.monotonic()
        assert remaining > 0, "timed out receiving command line"
        sock.settimeout(remaining)
        chunk = sock.recv(1)
        assert chunk, "command socket closed before CR"
        result.extend(chunk)
    return result[:-1].decode("latin-1")


def _is_reply(line):
    return line.split()[0] in ("OK", "WRONG", "VERSION")


class _Lines:
    """The server's command lines, held apart as replies and modem notifications.

    The two streams race on the wire (live, a modem's attach notification landed
    between three commands and their replies), so each is compared in its own order.
    """

    def __init__(self, sock):
        self.sock = sock
        self.held = {True: deque(), False: deque()}

    def next(self, reply):
        while not self.held[reply]:
            line = _line(self.sock)
            if line != "IAMALIVE":
                self.held[_is_reply(line)].append(line)
        return self.held[reply].popleft()


def _inject(observer, line):
    fields = line.split()
    verb = fields[0]
    if _is_reply(line):
        return
    if verb == "CONNECTED":
        observer.modem_connected(fields[1], fields[2], fields[3] if len(fields) > 3 else None)
    elif verb == "DISCONNECTED":
        observer.modem_disconnected()
    elif verb == "PENDING":
        observer.modem_pending()
    elif verb == "BUSY":
        observer.modem_busy(fields[1] == "ON")
    elif verb == "PTT":
        observer.modem_ptt(fields[1] == "ON")
    elif verb == "BUFFER":
        observer.modem_buffer(int(fields[1]))
    elif verb == "SN":
        observer.modem_snr(None if fields[1] == "--" else float(fields[1]))
    elif verb == "BITRATE":
        observer.modem_bitrate(int(fields[1].strip("()")), int(fields[2]), fields[4] == "TX")
    elif line == "LINK REGISTERED" or verb == "REGISTERED":
        observer.modem_registered(line)
    else:
        pytest.fail(f"unclassified captured command line: {line!r}")


@pytest.mark.parametrize("station", ["linbpq", "pat"])
def test_linbpq_vara_transcript(station):
    records = [json.loads(line) for line in FIXTURE.read_text().splitlines()]
    records = [record for record in records if record["station"] == station]
    attached = queue.Queue()
    detached = threading.Event()
    server = VaraServer(
        host="127.0.0.1", cmd_port=0, data_port=0,
        modem_factory=lambda: ScriptedModem(attached), iamalive_interval=3600,
        log=lambda who, message: detached.set() if message == "application detached" else None,
    )
    sockets = {}
    lines = None
    modems = []
    pending_cmd = ""

    def close_attachment():
        if not sockets:
            return
        assert not any(lines.held.values()), lines.held
        ready, _, _ = select.select(list(sockets.values()), [], [], 0.05)
        assert not ready, "unexpected trailing command or data bytes"
        for sock in sockets.values():
            sock.close()
        sockets.clear()
        assert detached.wait(TIMEOUT), "previous application did not detach"
        detached.clear()

    try:
        server.start_background()
        for record in records:
            port, direction, text = record["port"], record["dir"], record["text"]
            new_pat = station == "pat" and port == "cmd" and direction == "up" and text.startswith("PUBLIC ON\r")
            if not sockets or new_pat:
                assert not pending_cmd, "incomplete command at attachment boundary"
                close_attachment()
                for name, number in (("cmd", server.cmd_port), ("data", server.data_port)):
                    sockets[name] = socket.create_connection(("127.0.0.1", number), timeout=TIMEOUT)
                modem = attached.get(timeout=TIMEOUT)
                modems.append(modem)
                lines = _Lines(sockets["cmd"])

            blob = text.encode("latin-1")
            if direction == "up":
                sockets[port].sendall(blob)
                if port == "data":
                    transmitted = bytearray()
                    deadline = time.monotonic() + TIMEOUT
                    while len(transmitted) < len(blob):
                        remaining = deadline - time.monotonic()
                        assert remaining > 0, "modem did not receive application data"
                        transmitted.extend(modem.tx.get(timeout=remaining))
                    assert transmitted == blob
            elif port == "data":
                modem.observer.modem_data_received(blob)
                got = _receive(sockets["data"], len(blob))
                assert got == blob
            else:
                pending_cmd += text
                while "\r" in pending_cmd:
                    line, pending_cmd = pending_cmd.split("\r", 1)
                    if line == "IAMALIVE":
                        continue
                    _inject(modem.observer, line)
                    reply = lines.next(_is_reply(line))
                    assert reply == line, (station, record["t"], line, reply)

        assert not pending_cmd
        close_attachment()
        if station == "pat":
            assert len(modems) == 4
            for modem, caller in zip(modems, ("WI9YZA", "KD0DLK", "KD0DLK", "WI9YZA")):
                assert modem.verbs == [
                    ("compression", "TEXT"), ("mycall", (caller,)), ("listen", False),
                    ("bandwidth", "500"), ("session_mode", "WINLINK"),
                    ("connect", caller, "W9SSJ-10", None), ("disconnect",),
                    ("bandwidth", "500"), ("abort",),
                ]
        else:
            assert len(modems) == 1
            assert modems[0].verbs == [
                ("mycall", ("W9SSJ", "W9SSJ-10")), ("bandwidth", "500"), ("listen", True),
                *[("disconnect",), ("listen", True), ("listen", True), ("bandwidth", "500")] * 4,
                ("abort",),
            ]
    finally:
        for sock in sockets.values():
            sock.close()
        server.stop()
