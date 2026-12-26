# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The SITOR host dialect: one command port, ASCII lines
(docs/protocols/sitor/SITOR-A.md)."""
from __future__ import annotations

from hfmodem.core.linehost import LineHost
from .arq import Event
from .arqstation import ArqStation
from .identity import Identity

DEFAULT_PORT = 8344
VERSION = "hfmodem-sitor 1"
WIDTH = 80

_ESCAPES = {"\\": "\\\\", "\r": "\\r", "\n": "\\n", "\a": "\\a"}


def shown(text: str) -> str:
    """Text on one line."""
    return "".join(_ESCAPES.get(c) or (c if " " <= c <= "~" else f"\\x{ord(c):02x}") for c in text)


def _typed(text: str) -> str:
    return text.encode("ascii").decode("unicode_escape")


class SitorHost(LineHost):
    thread_name = "sitor-host"

    def __init__(self, modem: ArqStation, *, port: int = DEFAULT_PORT, host: str = "127.0.0.1") -> None:
        super().__init__(modem, port=port, host=host)
        self._heard = ""

    def _status(self) -> str:
        m, link = self.modem, self.modem.link
        out = (f"OK STATUS {link.state.upper()} ADDRESS {','.join(i.number or i.signals for i in link.own)} "
               f"ANSWERS IN {m.modem.turn / 48:.0f} MS WANTS ANSWERS IN {m.modem.room / 48:.0f} MS")
        if link.linked:
            out += (f" WITH {link.peer or '-'} {'CALLING' if link.caller else 'CALLED'} WAITING {link.waiting} "
                    f"QUALITY {m.modem.quality:.2f}")
        return out

    def command(self, line: str) -> str:
        word, _, rest = line.lstrip().partition(" ")
        word = word.upper()
        try:
            match word, rest.split():
                case "VERSION", []:
                    return f"OK {VERSION}"
                case "STATUS", []:
                    return self._on_modem(self._status)
                case "CALL", [who]:
                    identity = Identity.parse(who)
                    self._on_modem(lambda: self.modem.call(identity))
                    return f"OK CALL {identity}"
                case ("SEND" | "LINE"), _:
                    text = _typed(rest) + ("\r\n" if word == "LINE" else "")
                    if not text:
                        raise ValueError("nothing to send")
                    self._on_modem(lambda: self.modem.link.send(text))
                    return f"OK {word} {len(text)}"
                case ("OVER" | "BREAK" | "WRU" | "BYE" | "ABORT"), []:
                    link = self.modem.link
                    self._on_modem({"OVER": link.over, "BREAK": link.take, "WRU": link.who,
                                    "BYE": link.close, "ABORT": link.drop}[word])
                    return f"OK {word}"
            raise ValueError(f"no such command here: {line.strip()!r}")
        except Exception as exc:
            return f"ERR {exc}"

    def _lines(self, ev: Event) -> list[str]:
        if ev.kind == "TEXT":
            *whole, self._heard = (self._heard + ev.text).split("\n")
            lines = [f"RX {shown(text)}\\n" for text in whole]
            while len(self._heard) >= WIDTH:
                lines.append(f"RX {shown(self._heard[:WIDTH])}")
                self._heard = self._heard[WIDTH:]
            return lines
        lines = [f"RX {shown(self._heard)}"] if self._heard else []
        self._heard = ""
        if ev.kind != "IDLE":
            lines.append(f"{ev.kind.replace('_', ' ')} {shown(ev.text)}".rstrip())
        return lines

    def event(self, ev: Event) -> list[str]:
        """Tell the application, and return what it was told."""
        lines = self._lines(ev)
        self.log.extend(lines)
        with self._lock:
            conn = self._conn
        if conn is not None:
            for line in lines:
                conn.send_later(line.encode("ascii", "replace") + b"\r\n")
        return lines
