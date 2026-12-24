# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The DSC modem on a station: a receiver on its own thread, and calls sent on
command.

It reports every call it hears. It answers a test call itself if
``acknowledge`` is set, and nothing else. It never sends an acknowledgment or a
relay of another's distress alert. Its own alert needs ``emergency``, then a
code from ``arm`` that works once and soon expires.
"""
from __future__ import annotations

import secrets
import threading
import time
from dataclasses import replace

from ..selcall.modem import CallModem, Observer
from . import code as C, fsk

ARMED_S = 30.0
ALERT_CALLS = 5
POSITION_S = 23.5 * 3600
ASKED_KEPT = 64

_TALK = (C.SIMPLEX, C.DUPLEX, C.DATA, C.J3E, C.FEC, C.ARQ)


class DscModem(CallModem):
    worker_name = "dsc"
    Receiver = fsk.Receiver

    def __init__(self, identities, *, send, card_rate: int = 48000, invert: bool = False,
                 acknowledge: bool = False, emergency: bool = False, max_key_s: float = 60.0,
                 observer: Observer | None = None, log=None) -> None:
        self.mmsi, *self.groups = [identities] if isinstance(identities, str) else identities
        for m in (self.mmsi, *self.groups):
            C.mmsi_chars(m)
        self.emergency = emergency
        self.max_key_s = max_key_s
        self._fixed: tuple = None, "", 0.0
        self.asked: dict[str, C.Call] = {}
        self._alerted: C.Call | None = None
        self._armed: tuple[str, float] | None = None
        self._arming = threading.Lock()
        #: A stop for each alert not yet finished; `_arming` guards it too.
        self._alerts: list[threading.Event] = []
        self._init_calls(send=send, card_rate=card_rate, invert=invert,
                         acknowledge=acknowledge, observer=observer, log=log)

    def fix(self, position, at: str = "") -> None:
        """Where this station is, and the UTC time it was there."""
        C.position_chars(position)
        C.time_chars(at)
        self._fixed = position, at, time.monotonic()

    def _fix(self) -> tuple:
        position, at, since = self._fixed
        return (position, at) if time.monotonic() - since < POSITION_S else (None, "")

    @property
    def position(self) -> tuple | None:
        return self._fix()[0]

    # -- sending -------------------------------------------------------------------

    def build(self, fmt: int, to="", **fields) -> C.Call:
        """An ordinary call from this station, if it is one that may be sent."""
        call = C.Call(fmt, self.mmsi, to, **fields)
        if call.distress:
            raise ValueError("a distress call is not sent this way")
        if call.category == C.URGENCY and not self.emergency:
            raise ValueError("urgency calls are disabled in station config")
        if fmt == C.ALL_SHIPS:
            raise ValueError("ships are called by area, not all at once")
        if fmt == C.AREA and call.category not in (C.SAFETY, C.URGENCY):
            raise ValueError("a call to an area is for safety or urgency")
        if fmt == C.GROUP and call.category != C.ROUTINE:
            raise ValueError("a call to a group is routine")
        C.encode(call)
        if fmt in (C.INDIVIDUAL, C.GROUP) and \
                (to[0] == "0" and to[1] != "0") != (fmt == C.GROUP):
            raise ValueError(f"{to} is {'not ' * (fmt == C.GROUP)}a group's identity")
        return call

    def call(self, fmt: int, to="", **fields) -> C.Call:
        """Build and send an ordinary call (on the modem's thread)."""
        call = self.build(fmt, to, **fields)
        self._transmit(call)
        return call

    def reply(self, asked: C.Call, *, unable: int | None = None, frequencies=None) -> C.Call:
        """An acknowledgment of a call that asked for one, or a refusal."""
        if asked.distress:
            raise ValueError("a distress call is not answered from here")
        fields = dict(category=asked.category, second=asked.second,
                      first=C.SIMPLEX if asked.first == C.DUPLEX else asked.first,
                      frequencies=frequencies or asked.frequencies, end=C.ACK_BQ)
        if asked.category == C.CONNECTION:
            fields |= dict(second=C.NONE)
        if asked.first == C.POSITION:
            position, at = self._fix() if unable is None else (None, "")
            if unable is None and position is None:
                raise ValueError("no position set")
            fields |= dict(position=position, time=at)
        elif unable is not None:
            fields |= dict(first=C.UNABLE, second=unable)
            if asked.category == C.CONNECTION or any(isinstance(f, str) for f in asked.frequencies):
                fields |= dict(frequencies=(None, None))
        elif asked.first in _TALK and fields["frequencies"][0] is None:
            raise ValueError("the call names no frequency, so the answer must")
        return self.build(C.INDIVIDUAL, asked.frm, **fields)

    def answer(self, asked: C.Call, **how) -> C.Call:
        call = self.reply(asked, **how)
        self.asked.pop(asked.frm, None)
        self._transmit(call)
        return call

    def arm(self) -> str:
        if not self.emergency:
            raise ValueError("distress alerts are disabled in station config")
        code = f"{secrets.randbelow(10000):04d}"
        with self._arming:
            self._armed = code, time.monotonic() + ARMED_S
        return code

    def disarm(self) -> None:
        with self._arming:
            self._armed = None
            for stop in self._alerts:
                stop.set()

    def distress(self, code: str, nature: int) -> C.Call:
        """This station's own alert, five times without a break if the station may
        key for that long."""
        position, at = self._fix()
        call = C.Call(C.DISTRESS, self.mmsi, category=C.DISTRESS, nature=nature,
                      position=position, time=at)
        C.encode(call)
        stop = threading.Event()
        with self._arming:
            armed, self._armed = self._armed, None
            if not self.emergency or armed is None or code != armed[0] \
                    or time.monotonic() > armed[1]:
                raise ValueError("not armed, or the code is wrong or has expired")
            self._alerts.append(stop)
        self.post(lambda: self._alert(call, stop))
        return call

    def _alert(self, call: C.Call, stop: threading.Event) -> None:
        try:
            at_once = max(1, int(self.max_key_s * fsk.FS // fsk.call_audio(call).size))
            left = ALERT_CALLS
            while left > 0 and self._running and not stop.is_set() \
                    and self._transmit(call, min(left, at_once)):
                self._alerted = call
                left -= at_once
        finally:
            with self._arming:
                self._alerts.remove(stop)

    def retract(self) -> None:
        """Stop every alert, and send the call that cancels the last one sent. An
        alert still on the air counts once its transmission ends."""
        with self._arming:
            if self._alerted is None and not self._alerts:
                raise ValueError("no alert was sent from here")
        self.disarm()
        self.post(self._retract)

    def _retract(self) -> None:
        if self._alerted is not None:
            self._transmit(replace(self._alerted, format=C.ALL_SHIPS, first=C.DISTRESS_ACK,
                                   distressed=self.mmsi))

    def _transmit(self, call: C.Call, times: int = 1) -> bool:
        return self._key(call, fsk.call_audio(call, times=times, invert=self.invert))

    # -- receiving -----------------------------------------------------------------

    def concerns(self, call: C.Call) -> bool:
        if call.format in (C.DISTRESS, C.ALL_SHIPS):
            return True
        if call.format == C.AREA:
            return self.position is None or C.covers(call.to, self.position)
        return call.to in ((self.mmsi,) if call.format != C.GROUP else self.groups)

    def _called(self, call: C.Call) -> None:
        if not call.check_ok or call.format != C.INDIVIDUAL or call.end != C.ACK_RQ or call.distress \
                or call.first not in C.FIRST or call.second not in C.SECOND:
            return
        if self.acknowledge and call.first == C.TEST and call.category in (C.ROUTINE, C.SAFETY):
            self.answer(call, frequencies=(None, None))
        else:
            self.asked.pop(call.frm, None)
            self.asked[call.frm] = call
            if len(self.asked) > ASKED_KEPT:
                del self.asked[next(iter(self.asked))]
