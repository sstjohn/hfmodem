# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""One end of an HFDL channel on a station: a receiver and the slot clock, on a
thread of their own.

A slot is decided ``LEAD_S`` before it starts. Bursts in slots that follow each
other go out as one transmission, since the 117 ms between them is too short to
key again.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from hfmodem.core.resample import FirDecimator
from hfmodem.core.worker import ModemWorker
from . import link as L, pdu as D, phy as P

LEAD_S = 0.9
SEARCH_S = 75.0
_LEAD = P.lead / P.FS


@dataclass(frozen=True)
class Settings:
    """``role`` is "aircraft" or "ground"; the rest belongs to one of them, but
    ``gs``, which an aircraft with 0 leaves open."""
    role: str
    gs: int = 0
    icao: int = 0
    registration: str = ""
    flight: str = ""
    position: tuple | None = None
    log_on: bool = False
    frequencies: int = 1
    offset: int = 0
    utc: bool = False
    table_version: int = 0
    stations: tuple = ()              # of (gs, position, ((hz, offset), ...))

    def aircraft(self, **kw) -> L.Aircraft:
        return L.Aircraft(self.icao, self.registration, self.flight, gs=self.gs,
                          position=self.position, **kw)

    def ground(self, **kw) -> L.Ground:
        table = D.Table(self.table_version, tuple(
            D.Ground(gs, position, frequencies) for gs, position, frequencies in self.stations))
        return L.Ground(self.gs, zero=None, frequencies=self.frequencies, offset=self.offset,
                        utc=self.utc, table=table, **kw)


def settings(options: dict) -> Settings:
    """From a station file. Raises ValueError for what no HFDL station could be."""
    try:
        o = dict(options)
        if isinstance(o.get("icao"), str):
            o["icao"] = int(o["icao"], 16)
        for name in ("position", "stations"):
            if o.get(name) is not None:
                o[name] = tuple(o[name])
        o["stations"] = tuple(
            (s["gs"], tuple(s["position"]), tuple(tuple(f) for f in s["frequencies"]))
            for s in o.get("stations", ()))
        s = Settings(**o)
        if s.role not in ("aircraft", "ground"):
            raise ValueError(f"role is \"aircraft\" or \"ground\", not {s.role!r}")
        if s.role == "aircraft":
            if not 0 < s.icao < 1 << 24 or not s.registration:
                raise ValueError("an aircraft has an icao address of six hex digits and a registration")
            if not 0 <= s.gs < 128:
                raise ValueError("gs is 1 to 127, or 0 for any")
            s.aircraft()
        else:
            if not 0 < s.gs < 128:
                raise ValueError("a ground station has a gs number, 1 to 127")
            D.Squitter(D.Station(s.gs, s.utc, s.frequencies), 0, s.offset, table=s.table_version).encode()
            if not 0 <= s.offset < L.SLOTS:
                raise ValueError("offset is 0 to 12 slots")
            s.ground().table.parts(120)
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"unknown or malformed setting: {exc}") from None
    return s


class Observer:
    def event(self, ev: L.Event) -> None: ...


class _Clock:
    """UTC against the card's own time, from when audio arrives: the least late of
    the last two frames' chunks."""

    def __init__(self, now) -> None:
        self.now = now
        self.midnight: float | None = None
        self.late = 0.0
        self.seen: deque[tuple[float, float]] = deque()

    def note(self, card_s: float) -> None:
        late = self.now() - card_s
        if self.midnight is None:
            self.midnight = (late + card_s) // 86400 * 86400
        while self.seen and self.seen[-1][1] >= late:
            self.seen.pop()
        self.seen.append((card_s, late))
        while self.seen[0][0] < card_s - 2 * L.FRAME_S:
            self.seen.popleft()
        self.late = self.seen[0][1]

    def zero(self) -> float:
        """Midnight, in card time."""
        return self.midnight - self.late


class HfdlModem(ModemWorker):
    worker_name = "hfdl"

    def __init__(self, s: Settings, *, send, card_rate: int = 48000, max_key_s: float = 60.0,
                 settle_s: float = 0.1, channels: int = 0, tune=None, observer: Observer | None = None,
                 clock=time.time, log=None) -> None:
        self.settings = s
        self.card_rate = card_rate
        self.max_key_s = max_key_s
        self.least_s = settle_s + 0.1
        self.lead_s = max(LEAD_S, settle_s + 0.4)
        self._send_audio = send
        self.observer = observer or Observer()
        self._log = log or (lambda *_: None)
        self.ground = s.role == "ground"
        self.end = (s.ground if self.ground else s.aircraft)(tell=self._emit)
        self.channels, self.channel, self._tune = channels, -1, tune
        self._until = float("-inf")        # when to try the next channel
        self._clock = _Clock(clock) if self.ground else None
        self._began: float | None = None
        self._now = 0.0                    # card time, as last fed
        self._done = float("-inf")         # end of the last slot decided
        self._quiet_until = 0
        self.reset_receive()
        self._init_worker()
        self._audio_limit = int(12 * card_rate)
        if s.log_on and not self.ground:
            self.end.log_on()

    def reset_receive(self) -> None:
        self.rx = P.Receiver(D.whole)
        self._dec = FirDecimator(self.card_rate, P.FS)
        self._base: int | None = None

    @property
    def linked(self) -> bool:
        return bool(self.end.aircraft) if self.ground else self.end.state != self.end.OFF

    @property
    def aircraft(self) -> L.Aircraft:
        if self.ground:
            raise ValueError("this is a ground station")
        return self.end

    @property
    def station(self) -> L.Ground:
        if not self.ground:
            raise ValueError("this is an aircraft")
        return self.end

    def feed(self, at: int, audio: np.ndarray) -> None:
        now = (at + len(audio)) / self.card_rate
        self._now = max(self._now, now)
        if self._clock is not None:
            self._clock.note(now)
        self._feed((at, np.asarray(audio, dtype=np.float32)))

    def _emit(self, ev: L.Event) -> None:
        try:
            self.observer.event(ev)
        except Exception as exc:                    # noqa: BLE001
            self._log(f"hfdl: observer: {exc}")

    # -- receiving -----------------------------------------------------------------

    def _audio(self, at: int, x: np.ndarray) -> None:
        if at < self._quiet_until:
            x = x.copy()
            x[:min(x.size, self._quiet_until - at)] = 0.0
        if self._base is None:
            self._base = at
        for b in self.rx.push(self._dec.push(x)):
            self._burst(b)
        self._slots()
        self._search()

    def _burst(self, b: P.Burst) -> None:
        late = (self._dec.h.size - 1) / 2
        at = (self._base + b.start * self._dec.m - late) / self.card_rate
        try:
            p = D.parse(b.data)
        except D.Bad:
            return
        self._emit(L.Event("HEARD", pdu=p, text=f"{b.mode.rate} {b.snr_db:.0f} {b.freq_hz:.0f}"))
        self.end.receive(at, b.data, b.snr_db, b.mode.rate)

    def _search(self) -> None:
        """Move on from a channel with no squitters, or one that does not answer."""
        if self.ground or not self.channels:
            return
        a = self.end
        if self.channel >= 0 and (self.channels == 1
                                  or a.squitter is not None and a.attempts < L.TRIES):
            self._until = self._now + SEARCH_S
        if self._now < self._until:
            return
        channel = (self.channel + 1) % self.channels
        at = self._tune(channel)
        if at is None:
            self._until = self._now + 5.0
            return
        self.channel, self._until = channel, self._now + SEARCH_S
        self._quiet_until = max(self._quiet_until, int(at))
        self.reset_receive()
        a.lost("next frequency")
        self._emit(L.Event("CHANNEL", text=str(channel)))

    # -- sending -------------------------------------------------------------------

    def _slots(self) -> None:
        if self._clock is not None:
            if self._began is None:
                self._began = self._now
            if self._now - self._began < 1.0:
                return
            self.end.zero = self._clock.zero() + self.settings.offset * L.SLOT_S
        while self.end.zero is not None:
            soonest = max(self._now + self.least_s, self._done - L.SLOT_S / 2)
            n = int(np.ceil((soonest - self.end.zero) / L.SLOT_S))
            start = self.end.start(n)
            if start - self._now > self.lead_s:
                return
            self._done = start + L.SLOT_S
            got = self.end.burst(n)
            if got is not None:
                self._transmit(n, start, got)

    def _transmit(self, n: int, start: float, got) -> None:
        parts, k = [], 0
        while got is not None:
            data, m = got
            parts.append((k, P.burst(data, m)))
            k += m.slots
            got = self.end.burst(n + k) if (k + 2) * L.SLOT_S < self.max_key_s else None
        self._done = start + k * L.SLOT_S
        places = [round(j * L.SLOT_S * P.FS) for j, _ in parts]
        audio = np.zeros(places[-1] + parts[-1][1].size)
        for place, (_, x) in zip(places, parts):
            audio[place:place + x.size] += x
        end = self._send_audio(audio, P.FS, round((start - _LEAD) * self.card_rate))
        if end is None or isinstance(end, str):
            self._emit(L.Event("SEND_FAILED", text=end or "refused"))
            return
        self._quiet_until = max(self._quiet_until, int(end))
        self._emit(L.Event("SENT", text=" ".join(str((n + j) % L.SLOTS) for j, _ in parts)))
