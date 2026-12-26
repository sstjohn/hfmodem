# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""FT8 and WSPR on the station's radio: one message in its slot, and who else is heard."""
from __future__ import annotations

import datetime as dt
import math
import random
import threading
import time
from dataclasses import replace

import numpy as np

from hfmodem.core import timecheck
from hfmodem.core.audio import BurstInvalidated, StreamLane
from hfmodem.core.band import AMATEUR_HF_BANDS
from hfmodem.core.config import clamp_power
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.regulatory import Emission, NotPermitted
from hfmodem.core.rig import RigError
from hfmodem.harrier.calls import Calls, standard
from hfmodem.harrier.message import unpack as ft8_unpack
from hfmodem.harrier.slot import FT8, WSPR, Heard, Listener, Mode, clock_remark, pack, render
from hfmodem.harrier.turns import Turns
from hfmodem.harrier.wspr_message import POWERS
from hfmodem.harrier.wspr_message import unpack as wspr_unpack
from hfmodem.station import errand, power, pskreporter
from hfmodem.station.arbiter import LIVE, MissedIndex, Refused, TxRequest, longest_burst_s
from hfmodem.station.tuning import retune

#: What a keying is handed over ahead of its first sample.
READY_S = 0.4
#: The most of a transmission given up to a late start. The rest goes out in its place.
LATE_S = 2.0
#: How long after the usual end of a transmission the FT8 decoder waits: long enough for
#: most clocks, and short enough to answer in the next slot.
FT8_LATE_S = 1.1
#: A clock this close needs no correcting.
CLOCK_S = 0.1


class Clock:
    """The time of day, put right by a time server when it answers.

    Once put right it runs on by itself, so that setting the computer's clock meanwhile
    does not correct it twice."""

    def __init__(self, wall=time.time, steady=time.monotonic):
        self.wall, self.steady = wall, steady
        self.offset, self._set = 0.0, 0.0

    def __call__(self) -> float:
        return self.steady() + self._set if self.offset else self.wall()

    def check(self, server: str | None, *, say=print, ask=timecheck.offset) -> None:
        found = ask(server) if server else None
        if found is None:
            say(f"clock not checked{f': {server} did not answer' if server else ''}; "
                "sending by this computer's clock. `hfmodem clock` checks it against WWV")
            return
        off, doubt = found
        self.offset = off if abs(off) > CLOCK_S else 0.0
        self._set = self.wall() + off - self.steady()
        say(f"clock {abs(off):.2f} s {'slow' if off > 0 else 'fast'}, to within {doubt:.2f} s"
            + (": sending at the right time all the same. `hfmodem clock --set` sets it from WWV"
               if self.offset else ""))


def cq(call: str, grid: str) -> str:
    return " ".join(filter(None, ("CQ", call, grid[:4].upper() if standard(call) else "")))


def beacons(call: str, grid: str, watts: float) -> list[str]:
    """The WSPR messages that name a station, to be sent in turn: one, or two for a call
    with a prefix or suffix, whose locator needs a message of its own."""
    dbm = min(POWERS, key=lambda p: abs(p - 10 * math.log10(watts * 1000)))
    if standard(call):
        return [f"{call} {grid[:4].upper()} {dbm}"]
    return [f"{call} {dbm}"] + ([f"<{call}> {grid[:6].upper()} {dbm}"] if len(grid) >= 6 else [])


def names(mode: Mode, bits: int, call: str) -> bool:
    """Whether a message carries the whole of `call` and not a hash of it."""
    text = (wspr_unpack(bits, Calls()) if mode is WSPR else
            ft8_unpack(np.array([int(c) for c in f"{bits:077b}"], dtype=np.uint8))).text
    return call.upper() in text.split()


def emission(mode: Mode, dial_hz: int, hz: float, watts: float | None) -> Emission:
    lo, hi = (-4, 4) if mode is WSPR else (-6, 50)
    return Emission(dial_hz, hz + lo, hz + hi, technique=mode.name, power_w=watts)


def dial_for(mode: Mode, band_m: int, cfg, watts: float | None = None) -> int:
    """The mode's usual dial on a band: the first the station's profile allows."""
    lo, hi = next(((lo, hi) for lo, hi, m in AMATEUR_HF_BANDS if m == band_m), (0, 0))
    dials = [d for d in mode.dials if lo * 1e6 <= d <= hi * 1e6]
    if not dials:
        raise ValueError(f"{mode.name.upper()} has no usual dial on {band_m} m; give --freq")
    return next((d for d in dials if refusal(mode, d, 1500, cfg, watts) is None), dials[0])


def refusal(mode: Mode, dial_hz: int, hz: float, cfg, watts: float | None) -> str | None:
    """Why the station's profile would not send this, or None."""
    try:
        cfg.profile.check(emission(mode, dial_hz, hz, watts), control=cfg.control)
    except NotPermitted as exc:
        return str(exc)
    return None


def check_key_limit(mode: Mode, limit_s: float, settle_s: float, ceiling_s: float | None = None) -> None:
    if mode.duration_s <= longest_burst_s(limit_s, settle_s):
        return
    need = 5 * math.ceil((mode.duration_s * 1.25 + settle_s) / 5)
    what = (f"{mode.name.upper()} keys the transmitter for {mode.duration_s:.0f} s and "
            f"[rig] max_key_s is {limit_s:g}. ")
    if ceiling_s is not None and ceiling_s < need:
        raise RigError(what + f"This rig is held to {ceiling_s:g} s, so it cannot send {mode.name.upper()}")
    raise RigError(what + f"Set [rig] max_key_s = {need} in the station file; it is the limit for "
                          "every mode, and the radio's own time-out has to allow as much")


def check(cfg, mode: Mode, watts: float | None) -> None:
    """What the station file must say before anything opens."""
    if not cfg.station.transmit:
        raise RigError("transmit is disabled for this station: [station] transmit is false")
    if not cfg.station.mycall:
        raise RigError("no callsign: set [station] mycall")
    if not cfg.station.grid:
        raise RigError("no locator: set [station] grid")
    if mode is WSPR and not watts:
        raise RigError("a WSPR message states the transmitter's power: set [rig] power_w to what "
                       "the radio is set to, or give --power")
    check_key_limit(mode, cfg.rig.max_key_s, cfg.rig.ptt.settle_s,
                    cfg.resolved_profile.get("key_ceiling_s"))


def spell(h: Heard) -> str:
    return (f"{dt.datetime.fromtimestamp(h.slot, dt.timezone.utc):%H:%M:%S}  {h.snr_db:+3.0f} dB  "
            f"{h.dt_s:+.1f} s  {h.offset_hz:4.0f} Hz  {h.message}{'' if h.sure else '  ?'}")


def spot(h) -> pskreporter.Spot | None:
    """What PSKReporter is told of a message heard, or None.

    Only a sure message that spells its sender out counts: a hash names whoever
    was last known by it."""
    if h.dial_hz is None or not h.sure or not h.call or h.call not in h.message.split():
        return None
    try:
        return pskreporter.Spot(h.call, round(h.dial_hz + h.offset_hz), round(h.slot), "decode",
                                h.mode.upper(), h.grid, h.snr_db)
    except ValueError:
        return None


def js8_spot(message, dial_hz) -> pskreporter.Spot | None:
    """What PSKReporter is told of a whole JS8 message whose sender gave its callsign, or None."""
    if not message.whole or not message.call or dial_hz is None:
        return None
    try:
        return pskreporter.Spot(message.call, round(dial_hz + message.hz), round(message.begun), "decode",
                                "JS8", message.grid, message.snr_db)
    except ValueError:
        return None


class OnAir:
    """One mode on one dial: sends in the slots it is told to, and hears in the rest."""

    def __init__(self, station, mode: Mode, *, watts: float | None = None, clock=time.time, say=print):
        self.station, self.mode, self.watts = station, mode, watts
        self.clock, self.say = clock, say
        self.call = station.cfg.station.mycall.upper()
        self.sent = 0
        #: Set by `halt` and cleared by whoever acts on it. Nothing is sent meanwhile.
        self.halted = threading.Event()
        self._told = False
        self._lane = station.audio.subscribe(StreamLane(CARD_RATE_HZ, depth=65536))
        self.moved()

    def moved(self) -> None:
        """Take the dial as it now is; what was heard before belongs to the old one."""
        self._lane.poll()
        self._next = None
        self.dial_hz = self.station.rig.dial()
        self._ear = Listener(self.mode, CARD_RATE_HZ, dial_hz=self.dial_hz,
                             late_s=FT8_LATE_S if self.mode is FT8 else Listener.LATE_S)
        self._ear.calls.learn(self.call)

    def tune(self, dial_hz: int) -> None:
        retune(self.station, dial_hz, protocol=self.mode.name)
        self.moved()

    def halt(self) -> None:
        """Take us off the air now, from any thread."""
        self.halted.set()
        self.station.stop_transmit()

    @property
    def stopped(self) -> bool:
        return self.station._stop.is_set()

    def begins(self, slot: int) -> float:
        return slot * self.mode.slot_s

    def next_slot(self) -> int:
        """The next slot a whole transmission still fits."""
        return math.ceil((self.clock() + READY_S - self.mode.start_s) / self.mode.slot_s)

    def open_slot(self) -> int | None:
        """The slot to hand a transmission over for now, up to `LATE_S` after its start."""
        now, mode = self.clock(), self.mode
        slot = math.ceil((now + READY_S - mode.start_s - LATE_S) / mode.slot_s)
        return slot if now >= self.begins(slot) + mode.start_s - 2 * READY_S else None

    def listen(self) -> list[Heard]:
        """Who was heard in the slots that ended since the last call, ourselves aside."""
        audio, heard = self.station.audio, []
        for chunk in self._lane.poll():
            samples, end = chunk.samples, chunk.at + len(chunk.samples)
            if self._next is not None and chunk.at > self._next:
                # The card gives nothing while we send. Without the gap, what came
                # before it would be heard again a slot late.
                gap = min(chunk.at - self._next, round(2 * self.mode.slot_s * CARD_RATE_HZ))
                samples = np.concatenate([np.zeros(gap, np.float32), samples])
            self._next = end
            heard += self._ear.push(samples,
                                    self.clock() - (audio.sample_now() - end) / CARD_RATE_HZ)
        if heard and self.station.rig.dial() != self.dial_hz:
            # Which dial these were heard on is no longer certain.
            heard = [replace(h, dial_hz=None) for h in heard]
            self.moved()
            self.say(f"the dial has moved to {self.dial_hz / 1e3:g} kHz")
        off = self._ear.clock_off_s
        if off is not None and not self._told:
            self.say(clock_remark(off) + "; `hfmodem clock --set` sets it from WWV")
        self._told = off is not None
        return [h for h in heard if h.call != self.call]

    def wait(self, seconds: float) -> None:
        audio = self.station.audio
        try:
            audio.wait_until(round(audio.sample_now() + seconds * CARD_RATE_HZ),
                             cancelled=lambda: self.stopped)
        except BurstInvalidated:
            pass

    def until(self, when: float, heard, given_up=lambda: False) -> None:
        """Listen until `when`, or until `given_up`, giving `heard` each station as it is decoded."""
        while not self.stopped and not given_up():
            for h in self.listen():
                heard(h)
            left = when - self.clock()
            if left <= 0:
                return
            self.wait(min(left, 0.25))

    def send(self, text: str, slot: int, hz: float, *, given_up=lambda: False, keyed=lambda: None) -> bool:
        """Key one message in its slot. False if the slot was too far gone to use.

        `given_up` is asked last of all before the key goes down, and `keyed` is told once it is."""
        def admit():
            if why := given_up() or self.stopped and "stopped":
                raise Refused(str(why))
        bits = pack(self.mode, text)
        audio = render(self.mode, bits, hz, CARD_RATE_HZ).audio
        arbiter, cfg = self.station.arbiter, self.station.cfg
        begins, ready = self.begins(slot) + self.mode.start_s, READY_S
        while True:
            late = max(0.0, self.clock() + ready - begins)
            if late > LATE_S:
                self.say(f"too late for {dt.datetime.fromtimestamp(self.begins(slot), dt.timezone.utc):%H:%M:%S}; "
                         "nothing sent")
                return False
            card = self.station.audio
            at = round(card.sample_now() + (begins + late - self.clock()) * CARD_RATE_HZ)
            request = TxRequest(
                priority=LIVE, seq=self.sent, protocol=self.mode.name,
                audio=_from(audio, late), rate=CARD_RATE_HZ, at=at,
                emission=emission(self.mode, self.station.rig.dial(), hz, self.watts),
                settle_s=cfg.rig.ptt.settle_s, admit=admit,
                on_ptt=lambda on: on and keyed())
            if self.halted.is_set():
                raise RigError("stopped")
            try:
                arbiter.submit(request)
                break
            except MissedIndex:
                ready += READY_S
            except Refused as exc:
                raise RigError(str(exc)) from exc
        self.sent += 1
        if arbiter.identity is not None and names(self.mode, bits, arbiter.identity.mycall):
            arbiter.identity.note_sent()
        return True


def _from(audio: np.ndarray, late: float) -> np.ndarray:
    if not late:
        return audio
    audio = audio[round(late * CARD_RATE_HZ):].copy()
    rise = CARD_RATE_HZ // 100
    audio[:rise] *= np.sin(np.linspace(0, np.pi / 2, rise)) ** 2
    return audio


def series(air: OnAir, texts: list[str], hz: float, *, times: int, every: int, heard) -> int:
    """Send `times` messages, taking `texts` in turn, one in every `every` slots, and listen
    in the others and for one slot after the last."""
    slot = air.next_slot()
    for n in range(times):
        air.until(air.begins(slot) + air.mode.start_s - 2 * READY_S, heard)
        if air.stopped:
            break
        text = texts[n % len(texts)]
        air.say(f"sending {n + 1} of {times}: {text}")
        air.send(text, slot, hz)
        slot = max(slot + every, air.next_slot())
    if not air.stopped and every > 1:
        ends = air.begins(slot - every + 2)
        air.until(ends + max(0, air._ear.due_s - air.mode.slot_s) + 0.3, heard)
    return air.sent


#: What `ended` says of a band whose last transmission a stop cut off.
CUT = "the last transmission was cut short"


def turned(air: OnAir, turns: Turns, band_m: int, ended: dict[int, str]) -> bool:
    """Go on to a band, if it is still wanted."""
    if air.stopped or not turns.next(band_m):
        return False
    # What cut the last band off is not for this one; a cut meant for this one is seen in `left`.
    air.halted.clear()
    return not left(air, turns, band_m, ended)


def left(air: OnAir, turns: Turns, band_m: int, ended: dict[int, str]) -> bool:
    why = turns.left(band_m)
    if why:
        ended[band_m] = f"cut short: {why}"
    return air.stopped or bool(why)


def hear_until(air: OnAir, turns: Turns, band_m: int, when: float, heard) -> None:
    """`until`, given up as soon as the band is left."""
    air.until(when, heard, lambda: turns.left(band_m))


def sounding(air: OnAir, dials: dict[int, int], hz: float | None, *, heard,
             sent: dict[int, list[float]], ended: dict[int, str], whole: set[int], turns: Turns | None = None) -> None:
    """Name ourselves on each band's dial and listen there.

    FT8 listens for a slot first and then calls CQ twice, on `hz` or in the widest space
    it found. WSPR sends once. Each transmission is followed by a slot of listening.
    `sent` is given, as they happen, the times each band's transmissions began, whole or cut
    short, so a fault or a stop leaves them known. `ended` says why a band was cut short, and `whole` is given the
    bands a whole transmission went out on. `turns` is asked before each band, and may leave one at any moment."""
    from hfmodem.harrier.terminal import clear_hz
    call, grid = air.call, air.station.cfg.station.grid
    turns = turns or Turns()
    turns.halt = air.halt
    for band_m, dial_hz in dials.items():
        if not turned(air, turns, band_m, ended):
            continue
        sent[band_m] = []
        air.tune(dial_hz)
        dial, taken = air.dial_hz, []

        def moved() -> bool:
            if (now := air.station.rig.dial()) == dial:
                return False
            ended[band_m] = f"cut short: the dial was moved to {now / 1e3:g} kHz"
            air.say(f"{band_m} m {ended[band_m]}")
            return True

        def take(h):
            taken.append(h.offset_hz + 25)
            heard(h)
        if air.mode is FT8:
            slot = air.next_slot()
            hear_until(air, turns, band_m, air.begins(slot) + air._ear.due_s + 0.3, take)
            texts, at = [cq(call, grid)] * 2, hz or clear_hz(taken)
        else:
            texts, at = beacons(call, grid, air.watts)[:1], hz or anywhere(WSPR)
        for text in texts:
            slot = air.next_slot()
            hear_until(air, turns, band_m, air.begins(slot) + air.mode.start_s - 2 * READY_S, take)
            if left(air, turns, band_m, ended) or moved():
                break
            air.say(f"{band_m} m, {(air.dial_hz + at) / 1e6:.6f} MHz: sending {text}")
            try:
                went = air.send(text, slot, at, given_up=lambda: turns.left(band_m),
                                keyed=lambda: sent[band_m].append(air.begins(slot)))
            except (BurstInvalidated, RigError):
                if not turns.left(band_m):
                    if air.stopped and air.begins(slot) in sent[band_m]:
                        ended[band_m] = CUT
                    raise
                went = False
            if went and air.station.rig.dial() == dial:
                whole.add(band_m)
            if left(air, turns, band_m, ended):
                break
            if moved():
                # Which band it went out on is not certain.
                if went:
                    sent[band_m].pop()
                break
            hear_until(air, turns, band_m, air.begins(slot + 1) + air._ear.due_s + 0.3, take)
            if left(air, turns, band_m, ended):
                break


def listening(air: OnAir, dials: dict[int, int], slots: int, *, heard, began: dict[int, float],
              ended: dict[int, str], turns: Turns | None = None) -> None:
    """Hear each band's dial for `slots` whole slots. `began` is given when each band's first one started."""
    turns = turns or Turns()
    turns.halt = air.halted.set
    for band_m, dial_hz in dials.items():
        if not turned(air, turns, band_m, ended):
            continue
        air.tune(dial_hz)
        dial, slot = air.dial_hz, math.ceil(air.clock() / air.mode.slot_s)
        began[band_m] = air.begins(slot)
        air.say(f"{band_m} m, dial {dial / 1e3:g} kHz: listening for {slots * air.mode.slot_s / 60:g} min")
        hear_until(air, turns, band_m, air.begins(slot + slots - 1) + air._ear.due_s + 0.3, heard)
        if left(air, turns, band_m, ended):
            continue
        if (now := air.station.rig.dial()) != dial:
            ended[band_m] = f"cut short: the dial was moved to {now / 1e3:g} kHz"
            air.say(f"{band_m} m {ended[band_m]}")


def hear(cfg, path, mode: Mode, session, *, clock=time.time, say=print, hand_on=None) -> int:
    """Take the station's receiver and run `session(air)`. The transmitter is never opened.

    With `hand_on` the radio is borrowed: see `Station.borrow`."""
    from hfmodem.station.process import Station
    cfg = replace(cfg, station=replace(cfg.station, transmit=False), protocols={})
    station = Station(cfg, station_file=path, ownership_preflight=False, graceful_signals=True)

    def work(station):
        try:
            station.own(receive=True)
            if hand_on is not None:
                station.borrow(hand_on)
            session(OnAir(station, mode, clock=clock, say=say))
        except (BurstInvalidated, RigError):
            if not station._stop.is_set():
                raise
        finally:
            station._stop.set()

    return station.run(on_ready=work, detach=True)


def fly(cfg, path, mode: Mode, session, *, dial_hz: int | None, watts: float | None = None,
        clock=time.time, say=print, hand_on=None) -> int:
    """Take the station, put it on the dial and run `session(air)`; hand it back after.

    With `hand_on` the radio is borrowed: see `Station.borrow`."""
    if watts is not None:
        watts, warning = clamp_power(watts, cfg.rig.power_clamp_w, "--power")
        if warning:
            say(warning)
    declared = watts if watts is not None else cfg.declared_power_w
    check(cfg, mode, declared)

    def work(station):
        check_key_limit(mode, station.rig.max_key_s, cfg.rig.ptt.settle_s)
        if dial_hz is not None:
            retune(station, dial_hz, protocol=mode.name)
        reads = power.hold(station.rig, cfg, watts, say=say)
        if watts is not None and reads is not None:
            stated = reads
        else:
            stated = declared
            if mode is WSPR and reads is not None and abs(10 * math.log10(max(reads, .001) / stated)) > 1.5:
                say(f"warning: the messages will say {stated:g} W and the rig is set to {reads:g} W; "
                    "--power sets both")
        session(OnAir(station, mode, watts=stated, clock=clock, say=say))

    return errand.run(cfg, path, work, hand_on=hand_on)


def anywhere(mode: Mode) -> float:
    """An audio frequency in the part of the passband the mode uses."""
    return round(random.uniform(1420, 1580) if mode is WSPR else random.uniform(700, 2300))
