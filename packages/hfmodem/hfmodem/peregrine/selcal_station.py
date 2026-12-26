# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Aviation SELCAL on a station: a receiver on its own thread, calls sent on command,
and the port they are asked for on (docs/protocols/selcal/SELCAL.md)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hfmodem.core.linehost import LineHost
from hfmodem.core.resample import FirDecimator
from hfmodem.core.worker import ModemWorker
from . import selcal as S

DEFAULT_PORT = 8343
VERSION = "hfmodem-air-selcal 1"


@dataclass
class Event:
    kind: str                         # HEARD, CALLED, SENT, SEND_FAILED
    codes: tuple[str, ...] = ()       # the code, then any others it could have been
    text: str = ""
    at: int = 0                       # card index
    offset_hz: float = 0.0


class Observer:
    def event(self, ev: Event) -> None: ...


class SelcalModem(ModemWorker):
    worker_name = "air-selcal"

    def __init__(self, codes=(), *, send, card_rate: int = 48000,
                 observer: Observer | None = None, log=None) -> None:
        self.codes = [S.parse(c) for c in codes]
        self.card_rate = card_rate
        self._send_audio = send
        self.observer = observer or Observer()
        self._log = log or (lambda *_: None)
        self._quiet_until = 0
        self.reset_receive()
        self._init_worker()

    def feed(self, at: int, audio: np.ndarray) -> None:
        self._feed((at, np.asarray(audio, dtype=np.float32)))

    def reset_receive(self) -> None:
        self.rx = S.Receiver()
        self._dec = FirDecimator(self.card_rate, S.FS)
        self._from = None

    def call(self, code: str) -> str:
        """Send a call (on the modem's thread)."""
        code = S.parse(code)
        end = self._send_audio(S.call_audio(code), S.FS)
        if end is None or isinstance(end, str):
            self._emit(Event("SEND_FAILED", (code,), f"transmission refused: {end or 'refused'}"))
        else:
            self._quiet_until = max(self._quiet_until, int(end))
            self._emit(Event("SENT", (code,), at=int(end)))
        return code

    def _emit(self, ev: Event) -> None:
        try:
            self.observer.event(ev)
        except Exception as exc:                    # noqa: BLE001
            self._log(f"air-selcal: observer: {exc}")

    def _audio(self, at: int, x: np.ndarray) -> None:
        if self._from is None:
            self._from = at
        if at < self._quiet_until:
            x = x.copy()
            x[:min(x.size, self._quiet_until - at)] = 0.0
        for h in self.rx.push(self._dec.push(x)):
            codes = (h.code, *h.others)
            self._emit(Event("CALLED" if set(codes) & set(self.codes) else "HEARD", codes,
                             at=self._from + h.start * self.card_rate // S.FS, offset_hz=h.offset_hz))


class SelcalHost(LineHost):
    thread_name = "air-selcal-host"

    def __init__(self, modem: SelcalModem, *, port: int = DEFAULT_PORT, host: str = "127.0.0.1") -> None:
        super().__init__(modem, port=port, host=host)

    def command(self, line: str) -> str:
        word, _, rest = line.strip().partition(" ")
        try:
            match word.upper(), rest.split():
                case "VERSION", []:
                    return f"OK {VERSION}"
                case "STATUS", []:
                    return f"OK STATUS CODES {','.join(self.modem.codes) or '-'}"
                case "CALL", [code]:
                    code = S.parse(code)
                    self._on_modem(lambda: self.modem.call(code))
                    return f"OK CALL {code}"
                case "CALL", _:
                    raise ValueError("CALL <code>")
            raise ValueError(f"unknown command {word.upper()!r}")
        except Exception as exc:
            return f"ERR {exc}"

    def event(self, ev: Event) -> None:
        code = " OR ".join(ev.codes)
        if ev.kind in ("HEARD", "CALLED"):
            line = f"CALL {code}{' MINE' if ev.kind == 'CALLED' else ''} OFFSET {round(ev.offset_hz):+d}"
        else:
            line = f"{ev.kind.replace('_', ' ')} {code} {ev.text}".strip()
        self.log.append(line)
        with self._lock:
            conn = self._conn
        if conn is not None:
            conn.send_later(line.encode("ascii", "replace") + b"\r\n")
