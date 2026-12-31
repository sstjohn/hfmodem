# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""FT8, WSPR and OHFD on the station's radio: one message in its slot, and who else is heard."""
from __future__ import annotations

import datetime as dt
import math
import os
import random
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import count

import numpy as np

from hfmodem.core import timecheck
from hfmodem.core.audio import BurstInvalidated, StreamLane, arm_notice
from hfmodem.core.band import AMATEUR_HF_BANDS, QSY_TOLERANCE_HZ
from hfmodem.core.cat import power_scale
from hfmodem.core.config import clamp_power, spell_power
from hfmodem.core.levels import dithered
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.regulatory import Emission, NotPermitted
from hfmodem.core.rig import RigError
from hfmodem.harrier.calls import Calls, standard
from hfmodem.harrier.message import unpack as ft8_unpack
from hfmodem.harrier import ohfd, ohfd_message
from hfmodem.harrier.ohfd_message import POWERS_DBM
from hfmodem.harrier.ohfd_message import series as counted
from hfmodem.harrier.ohfd_message import unpack as ohfd_unpack
from hfmodem.harrier.ramp import nearest_dbm
from hfmodem.harrier.slot import FT8, MODES, READY_S, WSPR, Anytime, Decoder, Heard, Listener, Mode, clock_remark, pack, render
from hfmodem.harrier.turns import Turns
from hfmodem.harrier.wspr_message import POWERS
from hfmodem.harrier.wspr_message import unpack as wspr_unpack
from hfmodem.station import borrowed, errand, ohfd_org, power, pskreporter
from hfmodem.station.arbiter import LIVE, MissedIndex, Refused, TxRequest, longest_burst_s
from hfmodem.station.tuning import retune

#: The most a busy computer may delay a whole transmission; receivers still find it in its slot.
SLIP_S = 1.0
#: Time to get the next try to the card.
SLIP_LEAD_S = 0.1
#: The most of an immediate FT8 transmission given up to a late start.
LATE_S = 2.0
#: How long after the last on-time symbol to look again for late FT8 signals.
FT8_LATE_S = 1.1
#: What a slow beacon mode may stay keyed beyond its own length before the watchdog ends it.
OVER_S = 3.0
#: The card's block for slotted modes. They answer nobody within milliseconds, so the computer may
#: be busy that much longer before audio is lost.
BLOCK = 2400
#: FT8 answers within two seconds, so its blocks hold it up less.
FT8_BLOCK = 960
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
    dbm = nearest_dbm(watts, POWERS)
    if standard(call):
        return [f"{call} {grid[:4].upper()} {dbm}"]
    return [f"{call} {dbm}"] + ([f"<{call}> {grid[:6].upper()} {dbm}"] if len(grid) >= 6 else [])


def introductions(mode: Mode, call: str, grid: str, watts: float | None,
                  payloads: Sequence[str] = ()) -> list[str]:
    """The messages that name a station in a mode, to be sent in turn. OHFD's carry `payloads`, one each."""
    if mode is FT8:
        return [cq(call, grid)]
    if mode is WSPR:
        return beacons(call, grid, watts)
    dbm = nearest_dbm(watts, POWERS_DBM) if watts else None
    text = " ".join(filter(None, (call, grid[:6], "" if dbm is None else f"{dbm}dBm")))
    return ohfd_message.carrying(text, payloads) if payloads else counted(text)


def stating(mode: Mode, text: str, watts: float) -> list[str]:
    """Words of the user's own for a beacon mode, with the power they are sent at added."""
    if mode is WSPR:
        try:
            pack(mode, text)
        except ValueError:
            return [f"{text} {nearest_dbm(watts, POWERS)}"]
    elif ohfd_unpack(ohfd_message.pack(text)).power_dbm is None:
        return counted(ohfd_message.with_power(text, nearest_dbm(watts, POWERS_DBM)))
    raise ValueError("the text states a power of its own, and on a ramp each message states another: leave it out")


def names(mode: Mode, bits: int, call: str) -> bool:
    """Whether a message carries the whole of `call` and not a hash of it."""
    if not mode.clocked:
        return ohfd_unpack(bits).call == call.upper()
    text = (wspr_unpack(bits, Calls()) if mode is WSPR else
            ft8_unpack(np.array([int(c) for c in f"{bits:077b}"], dtype=np.uint8))).text
    return call.upper() in text.split()


def emission(mode: Mode, dial_hz: int, hz: float, watts: float | None) -> Emission:
    lo, hi = mode.spread_hz
    return Emission(dial_hz, hz + lo, hz + hi, technique=mode.name, power_w=watts)


def dial_for(mode: Mode, band_m: int, cfg, watts: float | None = None) -> int:
    """The mode's usual dial on a band: the first the station's profile allows."""
    lo, hi = next(((lo, hi) for lo, hi, m in AMATEUR_HF_BANDS if m == band_m), (0, 0))
    dials = [d for d in mode.dials if lo * 1e6 <= d <= hi * 1e6]
    if not dials:
        raise ValueError(f"{mode.name.upper()} has no usual dial on {band_m} m; give --freq")
    return next((d for d in dials if refusal(mode, d, sum(mode.usual_hz) / 2, cfg, watts) is None), dials[0])


def refusal(mode: Mode, dial_hz: int, hz: float, cfg, watts: float | None) -> str | None:
    """Why the station's profile would not send this, or None."""
    try:
        cfg.profile.check(emission(mode, dial_hz, hz, watts), control=cfg.control)
    except NotPermitted as exc:
        return str(exc)
    return None


def key_limit_s(mode: Mode, settle_s: float) -> float | None:
    """The key-down a slow beacon mode is held to: its own length. FT8 goes by `[rig] max_key_s`."""
    return None if mode is FT8 else mode.duration_s + settle_s + OVER_S


def check_key_limit(mode: Mode, limit_s: float, settle_s: float, ceiling_s: float | None = None) -> None:
    keys = f"{mode.name.upper()} keys the transmitter for {mode.duration_s:.0f} s"
    own = key_limit_s(mode, settle_s)
    if own is not None:
        if ceiling_s is not None and ceiling_s < own:
            raise RigError(f"{keys} and this rig is held to {ceiling_s:g} s, so it cannot send {mode.name.upper()}")
    elif mode.duration_s > longest_burst_s(limit_s, settle_s):
        need = 5 * math.ceil((mode.duration_s * 1.25 + settle_s) / 5)
        raise RigError(f"{keys} and [rig] max_key_s is {limit_s:g}. Set it to {need} in the station file")


def power_for(cfg, mode: Mode, asked: float | None = None) -> tuple[float | None, str]:
    """The watts to send a mode at, and the warning where that is less than was asked for. The
    slow beacon modes have a limit of their own, under the station's."""
    if mode is FT8:
        return (cfg.declared_power_w, "") if asked is None else clamp_power(asked, cfg.rig.power_clamp_w, "--power")
    limit = cfg.rig.beacon_clamp_w
    if asked is None:
        watts = min(limit, cfg.declared_power_w or limit)
        return clamp_power(watts, cfg.rig.power_clamp_w, "")[0], ""
    watts, warning = clamp_power(asked, limit, "--power", clamp="limit of the slow beacon modes ([rig] beacon_clamp_w)")
    held, lower = clamp_power(watts, cfg.rig.power_clamp_w, "--power")
    return held, lower or warning


def too_low(cfg, watts: float | None, dial_hz: int | None) -> str | None:
    """Why this power, below the radio's own settings, cannot be sent on a dial, or None."""
    if not power.is_low(cfg, watts):
        return None
    try:
        power.measured(cfg, watts, band_of(dial_hz))
    except RigError as exc:
        return str(exc)
    return None


def over_limit(cfg, ramp: Sequence[float]) -> str | None:
    """Why a ramp goes higher than the slow beacon modes may, with the settings to change, or None."""
    top = max(ramp)
    low = [(name, limit) for name in ("beacon_clamp_w", "power_clamp_w")
           if (limit := getattr(cfg.rig, name)) is not None and top > limit]
    if not low:
        return None
    return (f"the ramp goes to {spell_power(top)}, above the limit of {spell_power(min(limit for _, limit in low))}. "
            f"To allow it, set {' and '.join(f'[rig] {name}' for name, _ in low)} to {top:g} in the station file")


def unreachable(cfg, ramp: Sequence[float], dial_hz: int | None, *, rig=None) -> str | None:
    """Which steps of a ramp this station cannot send on a dial, and why, or None."""
    if cfg.rig.cat == "none":
        return "a power ramp needs CAT to set the radio with"
    scale = cfg.full_scale_w
    if cfg.selected_rig == "generic":
        scale = None
        if rig is not None:
            with power.cat_lease(rig) as held:
                if held:
                    scale = power_scale(cfg.resolved_profile, rig.cat.command, saved=cfg.rig.max_watts)
            if scale is None:
                return "the radio did not report its full power for the ramp"
    if scale and (top := max(ramp)) > scale * 1.01:
        return f"the ramp goes to {spell_power(top)}, and this radio to {spell_power(scale)}"
    whys = {spell_power(watts): why for watts in sorted(set(ramp)) if (why := too_low(cfg, watts, dial_hz))}
    if not whys:
        return None
    return f"out of reach on this ramp: {', '.join(whys)}. {next(iter(whys.values()))}"


def band_of(dial_hz: int | None) -> int | None:
    return next((m for lo, hi, m in AMATEUR_HF_BANDS if dial_hz and lo * 1e6 <= dial_hz <= hi * 1e6), None)


def check(cfg, mode: Mode, watts: float | None) -> None:
    """What the station file must say before anything opens."""
    if not cfg.station.transmit:
        raise RigError("transmit is disabled for this station: [station] transmit is false")
    if not cfg.station.mycall:
        raise RigError("no callsign: set [station] mycall")
    if not cfg.station.grid:
        raise RigError("no locator: set [station] grid")
    check_key_limit(mode, cfg.rig.max_key_s, cfg.rig.ptt.settle_s,
                    cfg.resolved_profile.get("key_ceiling_s"))


def spell(h: Heard) -> str:
    late = f"{h.mode.upper():7}" if h.dt_s is None else f"{h.dt_s:+.1f} s"
    return (f"{dt.datetime.fromtimestamp(h.slot, dt.timezone.utc):%H:%M:%S}  {h.snr_db:+3.0f} dB  "
            f"{late}  {h.offset_hz:4.0f} Hz  {h.message}{'' if h.sure else '  ?'}")


def spot(h) -> pskreporter.Spot | None:
    """What PSKReporter is told of a message heard, or None.

    Only a sure message that spells its sender out counts: a hash names whoever
    was last known by it."""
    if h.dial_hz is None or not h.sure or not h.call or h.call not in re.split(r"[\s-]", h.message):
        return None
    try:
        return pskreporter.Spot(h.call, round(h.dial_hz + h.offset_hz), round(h.slot), "decode",
                                h.mode.upper(), h.grid, h.snr_db)
    except ValueError:
        return None


#: ohfd.org's names for the measurements a message can carry.
_MEASURED = dict(volts="voltage_v", temp="temp_c", hpa="pressure_hpa", humidity="humidity_pct", wind="wind_kt",
                 alt="altitude_m", speed="speed_kt", course="course_deg")
_CODES = dict(sub="grid8_suffix", alarm="alarm_flags", category="category", mode="mode", activity="activity_ref",
              lat="lat_sub7", lon="lon_sub7", status="check_in_status", sub_id="sub_id", reason="reason",
              severity="severity", needs="needs_mask", headcount="headcount_bucket", net="net_mode", aux="aux11")


def _telemetry(schema: int, said: dict[str, str]) -> dict:
    told = {_MEASURED[name]: float(value) for name, value in said.items() if name in _MEASURED and value != "?"}
    told |= {_CODES[name]: int(value) for name, value in said.items() if name in _CODES and value != "?"}
    told |= {name: said[name] for name in ("tag", "text") if said.get(name)}
    if caps := said.get("caps"):
        told["caps"] = sum(1 << ohfd_message.CAPS.index(cap) for cap in caps.split(","))
    if schema == 1:
        gps = said.get("gps")
        told.update(gps_live=gps is not None and gps != "stale", gps_stale=gps == "stale")
        if told["gps_live"]:
            told["gps_even_sec"] = int(gps)
    elif schema == 3:
        told.update(channels=[int(said[c]) for c in "abcd"], digital_bits=int(said["bits"]))
    elif schema == 7:
        sub = told["sub_id"]
        if sub == 0 and said["target"] != "?":
            told["target_call"] = said["target"]
        elif sub == 1 and "voltage_v" in told:
            told["battery_v"] = told.pop("voltage_v")
        elif sub == 2:
            told["call_suffix"] = said["suffix"]
        elif sub == 7:
            told["bits35"] = said["bits"]
    if "freq" in said and said["freq"] != "?":
        index = int(said["freq"])
        prefix = "net_" if schema == 7 else ""
        told[prefix + "freq_idx"] = index
        told[prefix + "freq_hz"] = ohfd_message.frequency_hz(index)
    return told


def ohfd_spot(h) -> ohfd_org.Spot | None:
    """What ohfd.org is told of an OHFD message heard, or None."""
    if not h.mode.startswith("ohfd") or h.dial_hz is None or not h.sure:
        return None
    try:
        schema, fields = ohfd_message.payload(h.bits)
        return ohfd_org.Spot(h.call, ohfd_message.ssid(h.bits), h.mode.upper(), round(h.dial_hz + h.offset_hz), h.snr_db,
                             round(h.slot + MODES[h.mode].duration_s), h.grid, h.power_dbm, schema,
                             _telemetry(schema, fields))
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


class _Slots(Listener):
    def _read(self, begun, start, lead):
        focus = self.partner if self.search == "partner" else None
        if focus and round(focus.slot / FT8.slot_s) % 2 != round(begun / FT8.slot_s) % 2:
            return []
        label = f"{self.mode.name} slot={begun:.3f} pass={self.search}"
        self.emit(f"{label} begin={self.clock():.6f}")
        heard = super()._read(begun, start, lead, focus_hz=focus.offset_hz if focus else None,
                              check_clock=self.search in ("late", "wspr"))
        self.emit(f"{label} end={self.clock():.6f}")
        return [h for h in heard if h.call == focus.call] if focus else heard


class _Receiver:
    def __init__(self, mode, call, search):
        self.name, self.calls, self.search = mode.name, Calls(call), search
        self.visit = None
        self.partner = None

    def __call__(self, visit, dial, samples, now, partner, correction, emit):
        mode = MODES[self.name]
        if self.visit != visit or (self.search == "partner" and self.partner != partner.call):
            self.visit = visit
            if mode.clocked:
                self.ear = _Slots(mode, CARD_RATE_HZ, dial_hz=dial)
                self.ear.calls = self.calls
                self.ear.search = self.search
            else:
                self.ear = Anytime(CARD_RATE_HZ, dial_hz=dial, mode=mode)
        ear = self.ear

        def clock():
            return time.monotonic() + correction

        def log(line):
            emit((visit, line))

        if mode is FT8:
            late = FT8_LATE_S if self.search == "late" else 0
            if self.search == "partner":
                if self.partner != partner.call:
                    self.partner = partner.call
                    self.calls.learn(self.partner)
                late = partner.dt_s or 0
            ear.due_s = mode.start_s + mode.duration_s + late
        if mode.clocked:
            ear.partner, ear.emit, ear.clock = partner, log, clock
            heard = ear.push(samples, now)
        else:
            heard = []
            step = round(ohfd.LOOK_S * CARD_RATE_HZ)
            while len(samples):
                n = step - ear._samples % step
                chunk, samples = samples[:n], samples[n:]
                end = now - len(samples) / CARD_RATE_HZ
                if len(chunk) == n:
                    label = f"{mode.name} slot={end:.3f} pass=band"
                    log(f"{label} begin={clock():.6f}")
                heard += ear.push(chunk, end)
                if len(chunk) == n:
                    log(f"{label} end={clock():.6f}")
        if heard or ear.clock_off_s is not None:
            emit((visit, (heard, ear.clock_off_s)))


def receiver(mode, call, say):
    searches = ("partner", "band", "late") if mode is FT8 else (mode.name,)
    return Decoder(say, *(_Receiver(mode, call, search) for search in searches))


class OnAir:
    """One mode on one dial: sends in the slots it is told to, and hears in the rest."""

    def __init__(self, station, mode: Mode, *, watts: float | None = None, low=False,
                 clock=time.time, say=print, decoder=None):
        self.station, self.mode, self.watts = station, mode, watts
        #: Whether `watts` is below the radio's lowest setting and is made by lowering the audio.
        self.low = low
        self.clock, self.say = clock, say
        self.call = station.cfg.station.mycall.upper()
        self.sent = 0
        #: The only bands to send on, or None for any.
        self.may_send_on: tuple[int, ...] | None = None
        #: Sets the radio to the power sent with, for a radio that keeps one for each band.
        #: On a ramp it is given the step.
        self.set_power: Callable[..., None] = lambda *step: None
        #: The powers to send at in turn, or none for always the same.
        self.ramp: Sequence[float] = ()
        #: The time each whole transmission ended, its frequency on the air and its text.
        self.went: list[tuple[float, float, str]] = []
        #: The dial last tuned to and read back.
        self._tuned: int | None = None
        #: Set by `halt` and cleared by whoever acts on it. Nothing is sent meanwhile.
        self.halted = threading.Event()
        #: Called each time received audio has been read.
        self.listened = lambda: None
        self._told = False
        self.partner: Heard | None = None
        self._visit = 0
        self._seen = {}
        self.decoder = decoder or receiver(mode, self.call, say)
        self.due_s = (min(mode.slot_s, mode.start_s + mode.duration_s +
                          (FT8_LATE_S if mode is FT8 else Listener.LATE_S)) if mode.clocked
                      else 2 * mode.duration_s + ohfd.LOOK_S)
        self._prepared = {}
        station.details = []
        self._lost = 0
        self._lane = station.audio.subscribe(StreamLane(CARD_RATE_HZ, depth=65536))
        self.moved()

    def moved(self) -> None:
        """Take the dial as it now is; what was heard before belongs to the old one."""
        self._lane.poll()
        self._next = None
        self.dial_hz = self.station.rig.dial()
        self._visit += 1
        self.partner = None

    def tune(self, dial_hz: int) -> None:
        if self.low and (why := too_low(self.station.cfg, self.watts, dial_hz)):
            raise ValueError(why)
        self._tuned = None
        self.visit(dial_hz)

    def visit(self, dial_hz: int) -> None:
        """Be on a dial, tuning only if the radio is not there already."""
        if self._tuned == dial_hz and abs(self.station.rig.dial() - dial_hz) <= QSY_TOLERANCE_HZ:
            return
        self._tuned = None
        try:
            retune(self.station, dial_hz, protocol=self.mode.name)
            self._tuned = dial_hz
        finally:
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

    def next_slot(self, now=None) -> int:
        """The next slot a whole transmission still fits."""
        now = self.clock() if now is None else now
        return math.ceil((now + READY_S - self.mode.start_s) / self.mode.slot_s)

    def open_slot(self, now=None) -> int | None:
        """The slot to hand a transmission over for now, up to `LATE_S` after its start."""
        now, mode = self.clock() if now is None else now, self.mode
        slot = math.ceil((now + READY_S - mode.start_s - LATE_S) / mode.slot_s)
        card = self.station.audio
        lead = (card.loop_lat or 0) / CARD_RATE_HZ + max(self.station.cfg.rig.ptt.settle_s,
                                                         arm_notice(card.blocksize) / CARD_RATE_HZ)
        # Leave a poll and the cost of admission before the card needs the waveform.
        return slot if now >= self.begins(slot) + mode.start_s - lead - .12 else None

    def listen(self) -> list[Heard]:
        """Who was heard in the slots that ended since the last call, ourselves aside."""
        audio = self.station.audio
        for chunk in self._lane.poll():
            samples, end = chunk.samples, chunk.at + len(chunk.samples)
            if self._next is not None and chunk.at > self._next:
                # The card gives nothing while we send. Without the gap, what came
                # before it would be heard again a slot late.
                gap = min(chunk.at - self._next, round(2 * self.mode.period_s * CARD_RATE_HZ))
                samples = np.concatenate([np.zeros(gap, np.float32), samples])
            self._next = end
            now = self.clock() - (audio.sample_now() - end) / CARD_RATE_HZ
            correction = self.clock() - time.monotonic()
            for lane, reader in enumerate(self.decoder.readers):
                if reader.search != "partner" or self.partner:
                    self.decoder.put(lane, self._visit, self.dial_hz, samples, now, self.partner, correction)
            self.listened()
        return self.received()

    def received(self) -> list[Heard]:
        heard = []
        for visit, item in self.decoder.poll():
            if isinstance(item, str):
                self.station.details.append(item)
                continue
            found, off = item
            if visit == self._visit:
                if found and self.station.rig.dial() != self.dial_hz:
                    found = [replace(h, dial_hz=None) for h in found]
                    self.moved()
                    self.say(f"the dial has moved to {self.dial_hz / 1e3:g} kHz")
                if off is not None and not self._told:
                    self.say(clock_remark(off) + "; `hfmodem clock --set` sets it from WWV")
                self._told = off is not None
            for h in found:
                if h.call == self.call:
                    continue
                if self.mode is FT8:
                    key = visit, h.slot
                    seen = self._seen.setdefault(key, set())
                    if h.bits in seen:
                        continue
                    seen.add(h.bits)
                    if len(self._seen) > 16:
                        del self._seen[next(iter(self._seen))]
                heard.append(h)
        return heard

    def finish(self, heard):
        """Collect the last listening interval only after all scheduled keying."""
        deadline = time.monotonic() + 5
        while self.decoder.pending and not self.decoder.failed and not self.stopped:
            for h in self.received():
                heard(h)
            if time.monotonic() >= deadline:
                self.say("decoder still busy, last reports incomplete")
                break
            time.sleep(.01)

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
                lost, self._lost = self.station.audio.air_lost - self._lost, self.station.audio.air_lost
                if lost > 0:
                    self.say(f"the computer was busy: {lost / CARD_RATE_HZ * 1e3:.0f} ms of received audio lost")
                return
            self.wait(min(left, .02 if self.mode is FT8 else .25))

    def next_text(self, texts, n: int) -> str:
        """What to send as transmission `n`, with the radio set to the power that it states.

        `texts` are taken in turn. On a ramp it is a function, which gives them for a power in watts."""
        if not self.ramp:
            return texts[n % len(texts)]
        rounds, step = divmod(n, len(self.ramp))
        self.set_power(self.ramp[step])
        texts = texts(self.watts)
        # Where two WSPR messages take turns, each power gets both of them.
        return texts[(rounds + step if self.mode.clocked else n) % len(texts)]

    def prepare(self, text: str, hz: float):
        key = text, hz
        if key not in self._prepared:
            bits = pack(self.mode, text)
            audio = render(self.mode, bits, hz, CARD_RATE_HZ).audio
            if len(self._prepared) >= (6 if self.mode is FT8 else 1):
                del self._prepared[next(iter(self._prepared))]
            self._prepared[key] = bits, audio
        return self._prepared[key]

    def send(self, text: str, slot: int, hz: float, *, manual=True, given_up=lambda: False, keyed=lambda: None) -> bool:
        """Only an immediate FT8 command can join a slot already in progress."""
        def admit():
            if why := given_up() or self.stopped and "stopped":
                raise Refused(str(why))

        def missed(seconds):
            nonlocal slip
            slip += seconds + SLIP_LEAD_S
            if slip <= SLIP_S:
                return True
            line = f"{self.mode.name} computer too late by {(slip - SLIP_LEAD_S) * 1000:.0f} ms, nothing sent"
            self.station.details.append(f"due={begins:.6f} {line}")
            self.say(line)
            return False

        arbiter, cfg, card = self.station.arbiter, self.station.cfg, self.station.audio
        begins = self.begins(slot) + self.mode.start_s
        join = manual and self.mode is FT8 and self.clock() + READY_S > begins
        bits, audio = self.prepare(text, hz)
        if self.low:
            audio = self._lowered(audio)
        settle = cfg.rig.ptt.settle_s
        ready, slip = READY_S, 0.
        while True:
            now = self.clock()
            late = max(0.0, now + ready - begins) if join or not self.mode.clocked else slip
            if join and late > LATE_S:
                self.say(f"too late by {late * 1000:.0f} ms, nothing sent")
                return False
            key = begins + late - settle - (card.loop_lat or 0) / CARD_RATE_HZ
            if now > key and self.mode.clocked and not join:
                if missed(now - key):
                    continue
                return False
            at = round(card.sample_now() + (begins + late - self.clock()) * CARD_RATE_HZ)

            def ptt(on):
                if on:
                    key = self.clock()
                    sound = key + (at - card.sample_now()) / CARD_RATE_HZ
                    self.station.details.append(f"{self.mode.name} due={begins:.6f} key={key:.6f} "
                                                f"sound={sound:.6f} sample={at}")
                    keyed()

            request = TxRequest(
                priority=LIVE, seq=self.sent, protocol=self.mode.name,
                audio=_from(audio, late) if join else audio, rate=CARD_RATE_HZ, at=at,
                emission=emission(self.mode, self.station.rig.dial(), hz, self.watts),
                settle_s=settle, admit=admit, key_limit_s=key_limit_s(self.mode, settle), gaps_ok=True, on_ptt=ptt)
            if self.halted.is_set():
                raise RigError("stopped")
            if self.may_send_on is not None and band_of(request.emission.dial_hz) not in self.may_send_on:
                self.say(f"the radio reads {request.emission.dial_hz / 1e3:g} kHz, not on a band to send on; nothing sent")
                return False
            try:
                arbiter.submit(request)
                break
            except MissedIndex as exc:
                if self.mode.clocked and not join:
                    if missed(exc.shortfall / CARD_RATE_HZ):
                        continue
                    return False
                ready += READY_S
            except Refused as exc:
                raise RigError(str(exc)) from exc
        if late:
            self.say(("the computer was busy: " if slip else "") + f"started {late * 1000:.0f} ms late")
        self.sent += 1
        self.went.append((self.clock(), request.emission.dial_hz + hz, text))
        self._lost = card.air_lost
        if card.tx_lost_s is not None:
            self.say(f"the computer was busy: {card.tx_lost_s * 1e3:.0f} ms of audio lost while sending")
        if arbiter.identity is not None and names(self.mode, bits, arbiter.identity.mycall):
            arbiter.identity.note_sent()
        return True


    def _lowered(self, audio: np.ndarray) -> np.ndarray:
        """Set the transmit level for `watts` at the output volume of this moment."""
        cfg, arbiter = self.station.cfg, self.station.arbiter
        row = power.measured(cfg, self.watts, band_of(self.station.rig.dial()))
        drive = power.drive(cfg, row, self.watts, say=self.say)
        arbiter.set_idle_drive(drive)
        if arbiter.drive != drive:
            raise RigError("the transmit level could not be set; nothing sent")
        return dithered(audio, drive)


def _from(audio: np.ndarray, late: float) -> np.ndarray:
    if not late:
        return audio
    audio = audio[round(late * CARD_RATE_HZ):].copy()
    rise = CARD_RATE_HZ // 100
    audio[:rise] *= np.sin(np.linspace(0, np.pi / 2, rise)) ** 2
    return audio


def series(air: OnAir, texts, hz: float, *, times: int | None, every: int, heard) -> int:
    """Send `times` messages, or with None until stopped, one in every `every` slots, and listen
    in the others and for one slot after the last. `texts` are as for `OnAir.next_text`."""
    slot = air.next_slot()
    for n in count() if times is None else range(times):
        if air.stopped:
            break
        text = air.next_text(texts, n)
        if air.mode.clocked:
            air.prepare(text, hz)
        air.until(air.begins(slot) + air.mode.start_s - 2 * READY_S, heard)
        if air.stopped:
            break
        air.say(f"sending {n + 1}" + (f" of {times}" if times else "")
                + (f" at {spell_power(air.watts)}" if air.ramp else "") + f": {text}")
        if air.mode is FT8:
            air.send(text, slot, hz, manual=False)
        else:
            air.send(text, slot, hz)
        slot = max(slot + every, air.next_slot())
    if not air.stopped and every > 1:
        ends = air.begins(slot - every + 2)
        air.until(ends + max(0, air.due_s - air.mode.slot_s) + 0.3, heard)
    air.finish(heard)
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
    it found. WSPR and OHFD send once. Each transmission is followed by listening.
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
            if h.dial_hz == dial:
                taken.append(h.offset_hz + 25)
            heard(h)
        if air.mode is FT8:
            slot = air.next_slot()
            hear_until(air, turns, band_m, air.begins(slot) + air.due_s + 0.3, take)
            texts, at = [cq(call, grid)] * 2, hz or clear_hz(taken)
        elif air.mode is WSPR:
            texts, at = beacons(call, grid, air.watts)[:1], hz or anywhere(WSPR)
        else:
            from hfmodem.core import busy
            from hfmodem.station import skimmed
            air.set_power()
            texts = introductions(air.mode, call, grid, air.watts)[:1]
            at = hz or sum(air.mode.usual_hz) / 2
            skimmed.listen(air.station, skimmed.SETTLE_S, lambda: left(air, turns, band_m, ended))
            samples = skimmed.listen(air.station, skimmed.SENSE_S, lambda: left(air, turns, band_m, ended))
            if left(air, turns, band_m, ended):
                continue
            if busy.is_busy(samples, CARD_RATE_HZ, tuple(at + edge for edge in air.mode.spread_hz))[0]:
                ended[band_m] = "not sent: the channel was busy"
                hear_until(air, turns, band_m, air.clock() + air.due_s, take)
                continue
        for text in texts:
            slot = air.next_slot()
            air.prepare(text, at)
            hear_until(air, turns, band_m, air.begins(slot) + air.mode.start_s - 2 * READY_S, take)
            if left(air, turns, band_m, ended) or moved():
                break
            air.say(f"{band_m} m, {(air.dial_hz + at) / 1e6:.6f} MHz: sending {text}")
            try:
                went = air.send(text, slot, at, manual=False, given_up=lambda: turns.left(band_m),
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
            hear_until(air, turns, band_m, air.begins(slot + 1) + air.due_s + 0.3, take)
            if left(air, turns, band_m, ended):
                break

    air.finish(heard)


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
        if not air.mode.clocked:
            began[band_m] = air.clock()
            air.say(f"{band_m} m, dial {dial / 1e3:g} kHz: listening for {slots} s")
            hear_until(air, turns, band_m, began[band_m] + slots, heard)
        else:
            began[band_m] = air.begins(slot)
            air.say(f"{band_m} m, dial {dial / 1e3:g} kHz: listening for {slots * air.mode.slot_s / 60:g} min")
            hear_until(air, turns, band_m, air.begins(slot + slots - 1) + air.due_s + 0.3, heard)
        if left(air, turns, band_m, ended):
            continue
        if (now := air.station.rig.dial()) != dial:
            ended[band_m] = f"cut short: the dial was moved to {now / 1e3:g} kHz"
            air.say(f"{band_m} m {ended[band_m]}")

    air.finish(heard)


def unhurried(cfg, mode: Mode):
    """The station with a card that waits longer for a busy computer. Windows drivers name their own block."""
    if os.name == "nt":
        return cfg
    return replace(cfg, audio=replace(cfg.audio, blocksize=max(FT8_BLOCK if mode is FT8 else BLOCK, cfg.audio.blocksize)))


def hear(cfg, path, mode: Mode, session, *, clock=time.time, say=print, hand_on=None) -> int:
    """Take the station's receiver and run `session(air)`. The transmitter is never opened.

    With `hand_on` the radio is borrowed: see `Station.borrow`."""
    def work(station):
        return session(OnAir(station, mode, clock=clock, say=say, decoder=decoder))

    with receiver(mode, cfg.station.mycall.upper(), say) as decoder:
        return errand.receive(unhurried(cfg, mode), path, work, hand_on=hand_on)


def fly(cfg, path, mode: Mode, session, *, dial_hz: int | None, watts: float | None = None,
        ramp: Sequence[float] = (), clock=time.time, say=print, hand_on=None) -> int:
    """Take the station, put it on the dial and run `session(air)`; hand it back after.

    `ramp`, for a slow beacon mode, is the powers to send at in turn, in place of `watts`.
    With `hand_on` the radio is borrowed: see `Station.borrow`."""
    if ramp and (why := over_limit(cfg, ramp)):
        raise RigError(why)
    asked = max(ramp) if ramp else watts
    watts, warning = power_for(cfg, mode, asked)
    if warning:
        say(warning)
    low = power.is_low(cfg, watts)
    # The slow beacon modes always set the power, and FT8 only where it was asked for.
    sets = asked is not None or mode is not FT8 or low
    check(cfg, mode, watts)
    if (limit := key_limit_s(mode, cfg.rig.ptt.settle_s)) is not None:
        # Their messages carry the callsign, so nothing is sent in CW after them.
        cfg = replace(cfg, station=replace(cfg.station, id_mode="none"))
        # The process that keys by CAT is held to the longest of these limits, whatever each key asks.
        cfg = replace(cfg, rig=replace(cfg.rig, voice_max_key_s=max(limit, cfg.rig.voice_max_key_s)))

    def work(station):
        rig = station.rig
        # A radio that runs hfmodem itself is guarded by a process with a limit of its own.
        guard_ms = getattr(getattr(rig.cat, "link", None), "max_key_ms", None)
        check_key_limit(mode, rig.max_key_s, cfg.rig.ptt.settle_s,
                        guard_ms / 1000 if guard_ms else cfg.resolved_profile.get("key_ceiling_s"))
        if dial_hz is not None:
            retune(station, dial_hz, protocol=mode.name)
        if why := unreachable(cfg, ramp, rig.dial(), rig=rig) if ramp else too_low(cfg, watts, rig.dial()):
            raise RigError(why)
        if sets and station.found is None:
            was = power.found(rig, cfg)
            if was is None and rig.cat is not None:
                say("warning: the radio's power did not read, so nothing will put it back afterwards")
            station.borrow(found=borrowed.Found(power_w=was))

        on = OnAir(station, mode, watts=watts, clock=clock, say=say, decoder=decoder)
        on.ramp, drive = ramp, station.arbiter.drive

        def set_power(step: float | None = watts) -> None:
            nonlocal drive
            if power.is_low(cfg, step):
                station.level_held = True
                if not on.low:
                    drive = station.arbiter.drive
                on.low, on.watts = True, step
                power.lower(rig, cfg, say=say)
                return
            reads = power.hold(rig, cfg, step if sets else None, say=say)
            if ramp and reads is None:
                raise RigError(f"the radio did not say that it is on {spell_power(step)}. Nothing sent")
            if sets and mode is not FT8 and reads is not None and reads > step and not power.near(reads, step):
                raise RigError(f"{mode.name.upper()} is sent at {spell_power(step)} here; set the radio to that. "
                               "Nothing sent")
            if on.low:
                station.arbiter.set_idle_drive(drive)
                if station.arbiter.drive != drive:
                    raise RigError("the transmit level could not be set; nothing sent")
                on.low = station.level_held = False
            on.watts = reads if sets and reads is not None else step
        on.set_power = set_power
        set_power(*ramp[:1])
        if on.low and not ramp:
            say(f"the radio is at {spell_power(cfg.lowest_power_w)}, and the audio is lowered for an expected {spell_power(watts)}")
        try:
            session(on)
        finally:
            on.received()

    with receiver(mode, cfg.station.mycall.upper(), say) as decoder:
        return errand.run(unhurried(cfg, mode), path, work, hand_on=hand_on)


def anywhere(mode: Mode) -> float:
    """An audio frequency in the part of the passband the mode uses."""
    return round(random.uniform(*mode.usual_hz))
