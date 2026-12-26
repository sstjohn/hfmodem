# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""How far this computer's clock is off, asked of a time server (RFC 4330)."""
from __future__ import annotations

import secrets
import socket
import struct
import time

SERVER = "time.cloudflare.com"
_EPOCH = 2208988800     # 1900 to 1970


def _ask(server: str, request: bytes, timeout: float) -> bytes:
    family, kind, proto, _, address = socket.getaddrinfo(server, 123, type=socket.SOCK_DGRAM)[0]
    with socket.socket(family, kind, proto) as s:
        s.settimeout(timeout)
        s.connect(address)
        s.send(request)
        return s.recv(512)


def offset(server: str = SERVER, *, tries: int = 3, timeout: float = 1.5, ask=_ask,
           wall=time.time) -> tuple[float, float] | None:
    """Seconds to add to the clock, and the most that can be wrong; None if nothing answers.

    The request carries a random number where the client's time would go, so it says
    nothing of this computer.
    """
    best = None
    for _ in range(tries):
        nonce = secrets.token_bytes(8)
        sent = wall()
        try:
            reply = ask(server, b"\x23" + bytes(39) + nonce, timeout)
        except OSError:
            continue
        got = wall()
        if len(reply) < 48 or reply[0] & 7 != 4 or reply[0] >> 6 == 3 \
                or not 1 <= reply[1] <= 15 or reply[24:32] != nonce:
            continue
        came, left = (n / 2 ** 32 - _EPOCH for n in struct.unpack("!2Q", reply[32:48]))
        doubt = max(0.0, (got - sent) - (left - came)) / 2
        if best is None or doubt < best[1]:
            best = ((came - sent) + (left - got)) / 2, doubt
    return best
