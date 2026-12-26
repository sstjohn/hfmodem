# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A CQ in Morse or RTTY, sent for the Reverse Beacon Network's skimmers to spot.

A skimmer spots a call sent with CQ beside it, and wants a callsign it has not
met before two to four times over. That need not be in one transmission, so the
call goes out twice, naming us twice each time, and each stays within an
ordinary key limit.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable

import numpy as np

from hfmodem.core import busy, cwid
from hfmodem.core.audio import BurstInvalidated, StreamLane
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.regulatory import Emission, NotPermitted, centred
from hfmodem.core.rig import RigError
from hfmodem.lanner import rtty
from hfmodem.station.arbiter import LIVE, Refused, TxRequest, longest_burst_s
from hfmodem.station.tuning import retune

#: Where in the passband a call may go: the first look takes the clearest.
TONES_HZ = (800, 1200, 1600, 2000)
#: What is listened to before a call, and how long a band may stay busy before it is left.
SENSE_S, WAIT_S = 5.0, 60.0
#: After the dial moves the receiver settles; its first audio says nothing of the band.
SETTLE_S = 0.5
TIMES, GAP_S = 2, 3.0
#: What `ended` says of a band whose last call a stop cut off.
CUT = "the last call was cut short"


def _morse(text: str, hz: float) -> np.ndarray:
    return cwid.audio(text, tone_hz=hz, fs=CARD_RATE_HZ)


def _teletype(text: str, hz: float) -> np.ndarray:
    half = rtty.SHIFT / 2
    return rtty.modulate(f"\r\n{text}\r\n", mark_hz=hz + half, space_hz=hz - half, fs=CARD_RATE_HZ)


@dataclass(frozen=True)
class Form:
    name: str
    width_hz: float
    render: Callable[[str, float], np.ndarray]
    #: A USB dial on each band where many skimmers report calls of this kind and few stations call.
    #: `test_skimmed` has the counts.
    dials: dict[int, int]
    ending: str = ""

    def text(self, call: str) -> str:
        return f"CQ CQ DE {call} {call}{self.ending}"

    def emission(self, dial_hz: int, hz: float, watts: float | None) -> Emission:
        return centred(dial_hz, self.width_hz, centre_hz=hz, technique=self.name, power_w=watts)


CW = Form("CW", cwid.BANDWIDTH_HZ, _morse, {
    160: 1_819_000, 80: 3_542_000, 40: 7_034_000, 30: 10_121_000, 20: 14_036_000, 17: 18_069_000,
    15: 21_031_000, 12: 24_900_000, 10: 28_008_000})
RTTY = Form("RTTY", 350.0, _teletype, {
    80: 3_595_000, 40: 7_040_000, 30: 10_145_000, 20: 14_083_000, 15: 21_099_000, 10: 28_099_000}, ending=" CQ")


def check(cfg, form: Form, call: str) -> None:
    """What the station file must say before anything opens."""
    if not cfg.station.transmit:
        raise RigError("transmit is disabled for this station: [station] transmit is false")
    seconds = len(form.render(form.text(call), 1500)) / CARD_RATE_HZ
    if seconds > longest_burst_s(cfg.rig.max_key_s, cfg.rig.ptt.settle_s):
        raise RigError(f"the {form.name} call keys the transmitter for {seconds:.0f} s and "
                       f"[rig] max_key_s is {cfg.rig.max_key_s:g}")


def refusal(cfg, form: Form, band_m: int, watts: float | None) -> str | None:
    """Why this call is not for that band here, or None."""
    if band_m not in form.dials:
        return f"no {form.name} frequency is set for {band_m} m"
    try:
        for hz in (TONES_HZ[0], TONES_HZ[-1]):
            cfg.profile.check(form.emission(form.dials[band_m], hz, watts), control=cfg.control)
    except NotPermitted as exc:
        return str(exc)
    return None


def clear_tone(audio: np.ndarray, width_hz: float, fs: int = CARD_RATE_HZ) -> int | None:
    """The clearest place in the passband for a signal this wide, or None if all are taken."""
    found = []
    for hz in TONES_HZ:
        taken, _, margin = busy.is_busy(audio, fs, (hz - width_hz / 2, hz + width_hz / 2))
        if not taken:
            found.append((margin, hz))
    return min(found)[1] if found else None


def listen(station, seconds: float, over: Callable[[], bool]) -> np.ndarray:
    """The next `seconds` off the receiver, or fewer once `over` says so."""
    audio = station.audio
    lane = audio.subscribe(StreamLane(CARD_RATE_HZ, depth=65536), removable=True)
    got, need = [], round(seconds * CARD_RATE_HZ)
    try:
        while sum(map(len, got)) < need and not over():
            try:
                audio.wait_until(round(audio.sample_now() + CARD_RATE_HZ // 4),
                                 cancelled=over)
            except BurstInvalidated:
                break
            got += [chunk.samples for chunk in lane.poll()]
    finally:
        audio.unsubscribe(lane)
    return np.concatenate(got) if got else np.zeros(0, np.float32)


def sounding(station, form: Form, bands, call: str, *, watts, sent, ended, whole, turns, say=print,
             clock=time.time) -> None:
    """Call on each band in turn once part of its passband is clear.

    `sent` is given, as they happen, the times each band's calls began, whole or cut short,
    so a fault or a stop leaves them known. `ended` says why a band was cut
    short, and `whole` is given the bands a whole call went out on. `turns` is asked before
    each band, and may leave one at any moment."""
    rig, text, halted = station.rig, form.text(call), threading.Event()

    def halt():
        halted.set()
        station.stop_transmit()

    def over():
        if why := turns.left(band_m):
            ended[band_m] = f"cut short: {why}"
        return station._stop.is_set() or bool(why)

    def admit():
        if why := turns.left(band_m) or station._stop.is_set() and "stopped":
            raise Refused(why)

    def keyed(on):
        if on:
            sent[band_m].append(clock())
    turns.halt = halt
    for band_m in bands:
        if station._stop.is_set():
            return
        if not turns.next(band_m):
            continue
        # What cut the last band off is not for this one; a cut meant for this one is seen in `left`.
        halted.clear()
        sent[band_m] = []
        dial = form.dials[band_m]
        retune(station, dial, protocol=form.name)
        listen(station, SETTLE_S, over)
        hz, waited = None, 0.0
        while hz is None and waited < WAIT_S and not over():
            hz = clear_tone(listen(station, SENSE_S, over), form.width_hz)
            waited += SENSE_S
        if over():
            continue
        if hz is None:
            ended[band_m] = f"not sent: no clear space around {dial / 1e3:g} kHz in {WAIT_S:.0f} s"
            say(f"{band_m} m {ended[band_m]}")
            continue
        for n in range(TIMES):
            if n:
                listen(station, GAP_S, over)
            if over():
                break
            if (now := rig.dial()) != dial:
                ended[band_m] = f"cut short: the dial was moved to {now / 1e3:g} kHz"
                say(f"{band_m} m {ended[band_m]}")
                break
            say(f"{band_m} m, {(dial + hz) / 1e3:.1f} kHz: sending {text} in {form.name}")
            request = TxRequest(
                priority=LIVE, seq=n, protocol=form.name, audio=form.render(text, hz),
                rate=CARD_RATE_HZ, emission=form.emission(dial, hz, watts),
                settle_s=station.cfg.rig.ptt.settle_s, admit=admit, on_ptt=keyed)
            before = len(sent[band_m])
            try:
                if halted.is_set():
                    raise RigError("stopped")
                station.arbiter.submit(request)
            except (Refused, RigError, BurstInvalidated) as exc:
                if over():
                    if station._stop.is_set() and len(sent[band_m]) > before:
                        ended[band_m] = CUT
                    break
                if isinstance(exc, Refused):
                    raise RigError(str(exc)) from exc
                raise
            whole.add(band_m)
            if station.arbiter.identity is not None:
                station.arbiter.identity.note_sent()
            if over():
                break

