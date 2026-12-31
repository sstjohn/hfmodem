# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Fast link setup on a station: every message heard is reported, and messages
are sent on command. It answers nothing by itself."""
from __future__ import annotations

import numpy as np

from hfmodem.core.resample import FirDecimator
from ..selcall.modem import CallModem, Event, Observer
from ..spec import FS
from . import bw5, pdu as P


class FlsuModem(CallModem):
    worker_name = "flsu"

    def __init__(self, addresses, *, send, card_rate: int = 48000, lead_in: str = bw5.EACH,
                 observer: Observer | None = None, log=None) -> None:
        self.addresses = [int(a) for a in addresses]
        if lead_in not in (bw5.EACH, bw5.ONCE):
            raise ValueError(f"lead_in is each or once, not {lead_in!r}")
        self.lead_in = lead_in
        self._init_calls(send=send, card_rate=card_rate, invert=False, acknowledge=False,
                         observer=observer, log=log)

    def reset_receive(self) -> None:
        self.rx = bw5.Receiver()
        self._dec = FirDecimator(self.card_rate, FS)

    def build(self, to: int, *, channels: int = 1, type: int | None = None,
              **fields) -> list[P.Pdu]:
        """A call to a station scanning ``channels``, or one message of ``type``."""
        if type is None:
            every_s = 1.0 if self.lead_in == bw5.EACH else bw5.SHORT_S
            out = P.scanning_call(to, self.addresses[0], channels, every_s=every_s, **fields)
        else:
            out = [P.Pdu(to, self.addresses[0], type, **fields)]
        P.encode(out[0])
        return out

    def call(self, to: int, **fields) -> bool:
        """Build and send (on the modem's thread)."""
        messages = self.build(to, **fields)
        end = self._send_audio(bw5.audio(messages, lead_in=self.lead_in), FS)
        if end is None or isinstance(end, str):
            self._emit(Event("SEND_FAILED", messages[-1],
                             f"transmission refused: {end or 'refused'}"))
            return False
        self._quiet_until = max(self._quiet_until, int(end))
        self._emit(Event("SENT", messages[-1], text=str(len(messages)), at=int(end)))
        return True

    def _audio(self, at: int, x: np.ndarray) -> None:
        if at < self._quiet_until:
            x = x.copy()
            x[:min(x.size, self._quiet_until - at)] = 0.0
        for h in self.rx.push(self._dec.push(x)):
            mine = h.pdu is not None and h.pdu.to in self.addresses
            self._emit(Event("CALLED" if mine else "HEARD", h.pdu, text=h.bits,
                             at=at + x.size, freq_hz=h.freq_hz))
