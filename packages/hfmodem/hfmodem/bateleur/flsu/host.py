# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The fast link setup host dialect: one command port, ASCII lines, as the
selcall dialect is (docs/protocols/bateleur/FLSU.md)."""
from __future__ import annotations

from ..ale.host import AleHost
from ..selcall.modem import Event
from . import pdu as P
from .modem import FlsuModem

DEFAULT_PORT = 8345
VERSION = "hfmodem-flsu 1"

_TYPES = {name.upper().replace(" ", "-"): t for t, name in P.TYPES.items()}


def describe(pdu: P.Pdu | None, bits: str = "") -> str:
    """Everything a message says, on one line."""
    if pdu is None:
        return f"CHECK-FAILED {bits}"
    out = [P.TYPES.get(pdu.type, f"type {pdu.type}").upper().replace("ASYNC ", "ASYNC-"),
           f"FROM {pdu.frm} TO {pdu.to}"]
    if pdu.channel != P.THIS_CHANNEL:
        out.append(f"CHANNEL {pdu.channel}")
    out.append(f"ARGUMENT {pdu.argument} FLAGS {pdu.flag_a}{pdu.flag_b}")
    if pdu.protocol != 1 or pdu.reserved:
        out.append(f"PROTOCOL {pdu.protocol} RESERVED {pdu.reserved}")
    return " ".join(out)


class FlsuHost(AleHost):
    def __init__(self, modem: FlsuModem, *, port: int = DEFAULT_PORT,
                 host: str = "127.0.0.1") -> None:
        super().__init__(modem, port=port, host=host, channel_names=[])

    def _send(self, word: str, to: str, **fields) -> str:
        self.modem.build(int(to), **fields)
        self._on_modem(lambda: self.modem.call(int(to), **fields))
        return f"OK {word} {int(to)}"

    def command(self, line: str) -> str:
        word, *a = line.upper().split() or [""]
        m = self.modem
        try:
            match word, a:
                case "VERSION", []:
                    return f"OK {VERSION}"
                case "STATUS", []:
                    return f"OK STATUS ADDRESS {','.join(map(str, m.addresses))} LEAD-IN {m.lead_in.upper()}"
                case "CALL", [to, *rest] if len(rest) <= 2:
                    channels, argument = [*map(int, rest), *(1, 0)[len(rest):]]
                    return self._send(word, to, channels=channels, argument=argument)
                case "SEND", [kind, to, *rest] if kind in _TYPES and len(rest) <= 1:
                    return self._send(word, to, type=_TYPES[kind], argument=int((rest or [0])[0]))
            raise ValueError(f"no such command: {' '.join([word, *a])!r}")
        except Exception as exc:
            return f"ERR {exc}"

    def event(self, ev: Event) -> None:
        if ev.kind in ("HEARD", "CALLED"):
            line = "HEARD " + describe(ev.call, ev.text) + (" MINE" if ev.kind == "CALLED" else "")
        elif ev.kind == "SENT":
            line = f"SENT {describe(ev.call)} BURSTS {ev.text}"
        else:
            line = f"{ev.kind.replace('_', ' ')} {ev.text}"
        self._tell(line)
