# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The HFDL host dialect: one command port, ASCII lines
(docs/protocols/hfdl/HFDL.md)."""
from __future__ import annotations

from hfmodem.core.linehost import LineHost
from . import acars, link as L, pdu as D
from .modem import HfdlModem

DEFAULT_PORT = 8342
VERSION = "hfmodem-hfdl 1"

_ESCAPES = {"\\": "\\\\", "\r": "\\r", "\n": "\\n"}


def shown(text: str) -> str:
    """Text on one line."""
    return "".join(_ESCAPES.get(c) or (c if " " <= c <= "~" else f"\\x{ord(c):02x}") for c in text)


def _typed(text: str) -> str:
    return text.encode("ascii").decode("unicode_escape")


def _place(position) -> str:
    return "unknown" if position is None else "{:.3f} {:.3f}".format(*position)


def _payload(p: bytes) -> str:
    q = D.network(p)
    if isinstance(q, D.Report):
        what = "performance" if isinstance(q, D.Performance) else "frequencies"
        return f"{what} flight {q.flight or '-'} position {_place(q.position)}"
    if isinstance(q, D.TablePart):
        return f"system table {q.version} part {q.part + 1} of {q.parts}"
    if isinstance(q, D.TableRequest):
        return "asks for the system table"
    b = acars.parse(q.data) if q.kind == D.ENVELOPED else None
    if b is None:
        return f"data {len(p)} octets"
    out = f"acars {b.registration} {b.flight} label {shown(b.label)} block {shown(b.block)}"
    return " ".join(out.split()) + (f" ack {b.ack}" if b.ack else "") \
        + (f" text {shown(b.text)}" if b.text else "") + ("" if b.good else " check bad")


def _unit(u: D.Unit | None) -> str:
    if u is None:
        return "damaged"
    out = u.name
    if u.icao is not None:
        out += f" {u.icao:06X}"
    if u.kind in (D.CONFIRM, D.RESUME_CONFIRM):
        out += f" as {u.number}"
    if u.kind == D.DENIED:
        out += " " + D.DENIALS.get(u.reason, str(u.reason))
    if u.kind == D.LOGOFF:
        out += " " + D.LOGOFFS.get(u.reason, str(u.reason))
    return out + (" " + _payload(u.payload) if u.payload else "")


def describe(p: D.Squitter | D.Down | D.Up) -> list[str]:
    """Everything a burst says that a person would ask of it, a line for each unit."""
    if isinstance(p, D.Squitter):
        return [f"squitter gs {p.station.gs} frame {p.frame} offset {p.offset} table {p.table} "
                f"utc {'yes' if p.station.utc else 'no'}"]
    if isinstance(p, D.Down):
        who = "logging on" if p.aircraft == D.LOGGING_ON else f"aircraft {p.aircraft}"
        return [f"{who} to gs {p.gs}: {_unit(u)}" for u in p.units]
    return [f"gs {p.gs} to {'all' if number in (0, D.LOGGING_ON) else f'aircraft {number}'}: {_unit(u)}"
            for number, _, units in p.to for u in units]


class HfdlHost(LineHost):
    thread_name = "hfdl-host"

    def __init__(self, modem: HfdlModem, *, port: int = DEFAULT_PORT, host: str = "127.0.0.1",
                 channel_names: list[str] | None = None) -> None:
        super().__init__(modem, port=port, host=host)
        self.names = channel_names or []

    def _status(self) -> str:
        m = self.modem
        if m.ground:
            g = m.station
            return f"OK STATUS GROUND GS {g.station.gs} AIRCRAFT {len(g.aircraft)}"
        a = m.aircraft
        gs = a.squitter.station.gs if a.squitter else "-"
        where = f" CHANNEL {self.names[m.channel]}" if m.channel >= 0 else ""
        return (f"OK STATUS AIRCRAFT {a.icao:06X} {a.registration} {a.state.upper()} GS {gs} "
                f"NUMBER {a.number or '-'} WAITING {len(a.queue)}{where}")

    def _message(self, rest: str) -> tuple[str, str]:
        label = "H1"
        if rest.startswith("/"):
            label, _, rest = rest[1:].partition(" ")
        if len(label) != 2:
            raise ValueError("a label is two characters")
        return _typed(rest), label.upper()

    def command(self, line: str) -> str:
        word, _, rest = line.strip().partition(" ")
        word, rest = word.upper(), rest.strip()
        m, args = self.modem, rest.split()
        try:
            match word, args:
                case "VERSION", []:
                    return f"OK {VERSION}"
                case "STATUS", []:
                    return self._on_modem(self._status)
                case "LOGON", []:
                    self._on_modem(m.aircraft.log_on)
                    return "OK LOGON"
                case "LOGOFF", [] if not m.ground:
                    self._on_modem(m.aircraft.log_off)
                    return "OK LOGOFF"
                case "LOGOFF", [who]:
                    self._on_modem(lambda: m.station.log_off(m.station.find(who)))
                    return f"OK LOGOFF {who.upper()}"
                case "LIST", []:
                    rows = self._on_modem(lambda: [
                        f"{a.number}={a.icao:06X},{a.registration or '-'},{a.flight or '-'}"
                        for a in m.station.aircraft.values()])
                    return " ".join(["OK LIST", *rows])
                case "SEND", [who, _, *_] if m.ground:
                    text, label = self._message(rest.partition(" ")[2].strip())
                    self._on_modem(lambda: m.station.send(m.station.find(who), text, label))
                    return f"OK SEND {who.upper()} {len(text)}"
                case "SEND", [_, *_] if not m.ground:
                    text, label = self._message(rest)
                    self._on_modem(lambda: m.aircraft.send(text, label))
                    return f"OK SEND {len(text)}"
                case "POSITION", [lat, lon]:
                    self._on_modem(lambda: m.aircraft.move((float(lat), float(lon))))
                    return "OK POSITION"
                case "FLIGHT", [flight]:
                    self._on_modem(lambda: m.aircraft.fly(flight))
                    return f"OK FLIGHT {flight.upper()}"
                case "TABLE", []:
                    table = m.station.table if m.ground else m.aircraft.table
                    if table is None:
                        raise ValueError("no system table yet")
                    return f"OK TABLE {table.version} " + " | ".join(
                        f"{g.gs} {_place(g.position)} " + ",".join(f"{hz / 1e3:g}" for hz, _ in g.channels)
                        for g in table.grounds)
            raise ValueError(f"no such command here: {line.strip()!r}")
        except Exception as exc:
            return f"ERR {exc}"

    def _lines(self, ev: L.Event) -> list[str]:
        who = f"{ev.icao:06X} " if self.modem.ground and ev.icao else ""
        if ev.kind == "HEARD":
            rate, snr, hz = ev.text.split()
            return [f"HEARD {rate} BIT/S SNR {snr} OFFSET {hz} {line}" for line in describe(ev.pdu)]
        if ev.kind == "SQUITTER":
            return []
        if ev.kind == "MESSAGE":
            b = ev.block
            return [f"MESSAGE {who}{b.registration} {b.flight + ' ' if b.flight else ''}"
                    f"/{shown(b.label)} {shown(ev.text)}"]
        if ev.kind == "REPORT":
            return [f"REPORT {who}FLIGHT {ev.pdu.flight or '-'} POSITION {_place(ev.pdu.position).upper()}"]
        if ev.kind == "TABLE":
            return [f"TABLE {ev.pdu.version}"]
        if ev.kind == "CHANNEL":
            return [f"CHANNEL {self.names[int(ev.text)]}"]
        text = shown(ev.text)
        return [f"{ev.kind.replace('_', ' ')} {who}{text.upper() if ev.kind == 'STATE' else text}".rstrip()]

    def event(self, ev: L.Event) -> None:
        lines = self._lines(ev)
        self.log.extend(lines)
        with self._lock:
            conn = self._conn
        if conn is not None:
            for line in lines:
                conn.send_later(line.encode("ascii", "replace") + b"\r\n")
