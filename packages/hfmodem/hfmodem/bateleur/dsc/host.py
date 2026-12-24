# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The DSC host dialect: one command port, ASCII lines, as the selcall dialect
is (docs/protocols/bateleur/DSC.md)."""
from __future__ import annotations

from ..ale.host import AleHost
from ..selcall.modem import Event
from . import code as C
from .modem import ARMED_S, DscModem

DEFAULT_PORT = 8341
VERSION = "hfmodem-dsc 1"

_CATEGORY = {C.CATEGORIES[c].upper(): c for c in (C.ROUTINE, C.SAFETY, C.URGENCY)}
_NATURE = {name.upper(): c for c, name in C.NATURES.items() if name != "epirb"}
_REASON = {name.upper().replace(" ", "-"): c for c, name in C.SECOND.items() if 100 <= c <= 109}


def _hz(khz: str) -> int:
    return round(float(khz) * 1000)


def _frequencies(args) -> tuple:
    return tuple(_hz(a) for a in args) + (None,) * (2 - len(args))


def _shown(f) -> str:
    return "-" if f is None else f if isinstance(f, str) else f"{f / 1000:.10g}"


def describe(c: C.Call) -> str:
    """Everything a call says, on one line."""
    out = [c.kind, C.CATEGORIES[c.category], "from", c.frm, "to"]
    if c.format == C.AREA:
        out.append("area " + " ".join(f"{v:g}" for v in c.to))
    else:
        out.append(c.to or "all")
    if c.kind == "call" and c.first != C.NONE:
        out.append("mode " + C.FIRST.get(c.first, str(c.first)))
    if c.second != C.NONE:
        out.append("says " + C.SECOND.get(c.second, str(c.second)))
    if c.frequencies != (None, None):
        out.append("frequency " + "/".join(map(_shown, c.frequencies)))
    if c.number:
        out.append(f"number {c.number}")
    if c.distress:
        if c.format != C.DISTRESS:
            out.append(f"distressed {c.distressed or 'unknown'}")
        out.append("nature " + C.NATURES.get(c.nature, str(c.nature)))
        out.append("position" + (" unknown" if c.position is None else ""))
    elif c.position is not None:
        out.append("position")
    elif c.first == C.POSITION and c.end == C.ACK_BQ:
        out.append("position not given")
    if c.position is not None:
        out.append("{:.4f} {:.4f}".format(*c.position))
    if c.time:
        out.append(f"time {c.time}")
    if c.distress and c.subsequent != C.NONE:
        out.append("mode " + C.FIRST.get(c.subsequent, str(c.subsequent)))
    out += {C.ACK_RQ: ["reply asked"], C.ACK_BQ: ["in reply"]}.get(c.end, [])
    if not c.check_ok:
        out.append("check bad")
    return " ".join(out).upper()


class DscHost(AleHost):
    def __init__(self, modem: DscModem, *, port: int = DEFAULT_PORT,
                 host: str = "127.0.0.1") -> None:
        super().__init__(modem, port=port, host=host, channel_names=[])

    def _call(self, word: str, fmt: int, to="", **fields) -> str:
        self.modem.build(fmt, to, **fields)
        self._on_modem(lambda: self.modem.call(fmt, to, **fields))
        return f"OK {word}"

    def _asked(self, mmsi: str) -> C.Call:
        if mmsi not in self.modem.asked:
            raise ValueError(f"no call from {mmsi} waits for an answer")
        return self.modem.asked[mmsi]

    def _answer(self, word: str, mmsi: str, **how) -> str:
        asked = self._asked(mmsi)
        self.modem.reply(asked, **how)
        self._on_modem(lambda: self.modem.answer(asked, **how))
        return f"OK {word}"

    def command(self, line: str) -> str:
        word, *a = line.upper().split() or [""]
        m = self.modem
        try:
            match word, a:
                case "VERSION", []:
                    return f"OK {VERSION}"
                case "STATUS", []:
                    where = "UNKNOWN" if m.position is None else "{:.4f} {:.4f}".format(*m.position)
                    return (f"OK STATUS MMSI {m.mmsi} GROUPS {','.join(m.groups) or '-'} POSITION {where} "
                            f"ACK {'ON' if m.acknowledge else 'OFF'} "
                            f"EMERGENCY {'ON' if m.emergency else 'OFF'}")
                case "POSITION", [lat, lon, *at] if len(at) <= 1:
                    m.fix((float(lat), float(lon)), "".join(at))
                    return "OK POSITION"
                case "TEST", [to]:
                    return self._call(word, C.INDIVIDUAL, to, category=C.SAFETY, first=C.TEST,
                                      end=C.ACK_RQ)
                case "POSREQ", [to]:
                    return self._call(word, C.INDIVIDUAL, to, category=C.SAFETY,
                                      first=C.POSITION, end=C.ACK_RQ)
                case "CALL", [to, category, *khz] if category in _CATEGORY and len(khz) <= 2:
                    if not khz and not to.startswith("00"):
                        raise ValueError("a call to a ship names a frequency")
                    return self._call(word, C.INDIVIDUAL, to, category=_CATEGORY[category],
                                      first=C.J3E, frequencies=_frequencies(khz), end=C.ACK_RQ)
                case "GROUP", [to, *khz] if 1 <= len(khz) <= 2:
                    return self._call(word, C.GROUP, to, first=C.J3E,
                                      frequencies=_frequencies(khz))
                case "AREA", [north, west, south, east, ("SAFETY" | "URGENCY") as category, *khz] \
                        if 1 <= len(khz) <= 2:
                    return self._call(word, C.AREA, tuple(map(int, (north, west, south, east))),
                                      category=_CATEGORY[category], first=C.J3E,
                                      frequencies=_frequencies(khz))
                case "ACK", [frm, *khz] if len(khz) <= 2:
                    return self._answer(word, frm, frequencies=_frequencies(khz) if khz else None)
                case "UNABLE", [frm, reason] if reason in _REASON:
                    return self._answer(word, frm, unable=_REASON[reason])
                case "ARM", [mmsi]:
                    if mmsi != m.mmsi:
                        raise ValueError("ARM takes this station's own MMSI")
                    return f"OK ARM {m.arm()} FOR {ARMED_S:.0f} S"
                case "DISTRESS", [code, nature] if nature in _NATURE:
                    m.distress(code, _NATURE[nature])
                    return "OK DISTRESS"
                case "CANCEL", []:
                    m.disarm()
                    return "OK CANCEL"
                case "CANCEL", ["ALERT"]:
                    m.retract()
                    return "OK CANCEL ALERT"
            raise ValueError(f"no such command: {' '.join([word, *a])!r}")
        except Exception as exc:
            return f"ERR {exc}"

    def event(self, ev: Event) -> None:
        if ev.kind in ("HEARD", "CALLED"):
            line = "CALL " + describe(ev.call) + (" MINE" if ev.kind == "CALLED" else "") \
                + (" INVERTED" if ev.inverted else "")
        elif ev.kind == "SENT":
            line = "SENT " + describe(ev.call)
        else:
            line = f"{ev.kind.replace('_', ' ')} {ev.text}"
        self._tell(line)
