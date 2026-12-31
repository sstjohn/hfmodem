# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The dial, mode and power a borrowed radio was found on, and putting them back."""
from __future__ import annotations

from dataclasses import dataclass
from threading import Event

from hfmodem.core.band import QSY_TOLERANCE_HZ, centre_hz
from hfmodem.core.cat import SerialTransport
from hfmodem.core.config import clamp_power, spell_power
from hfmodem.core.rig import RigError

from . import power

@dataclass(frozen=True)
class Found:
    """What the radio read. None is what it did not say."""
    dial_hz: int | None = None
    mode: str | None = None
    width_hz: int = 0
    power_w: float | None = None

    def __str__(self):
        return ", ".join([*([f"{self.dial_hz / 1e3:g} kHz"] if self.dial_hz else []),
                          *([self.mode] if self.mode else []),
                          *([spell_power(self.power_w)] if self.power_w is not None else [])]) or "settings it does not read"

    def matches(self, now: Found) -> bool:
        return ((self.dial_hz is None or now.dial_hz is not None and abs(now.dial_hz - self.dial_hz) <= QSY_TOLERANCE_HZ)
                and (self.mode is None or now.mode == self.mode)
                and (self.power_w is None or now.power_w is not None and power.near(now.power_w, self.power_w)))


def _mode(cat):
    try:
        read = cat.mode()
        return read.mode, read.passband_hz or 0
    except RigError:
        if not isinstance(cat, SerialTransport):
            raise
        # The width is only known in the modes data is sent in.
        name = cat.profile["readback"]["mode_codes"].get(cat.read("MD0;", "MD0"))
        return {"DATA-U": "PKTUSB", "DATA-L": "PKTLSB"}.get(name, name), 0


def read(rig, cfg) -> Found:
    if rig.cat is None:
        return Found()
    dial = mode = None
    width = 0
    with rig.operations.lease(), rig.hold(rig.cat.clock() + 48000) as held:
        if not held:
            return Found()
        try:
            dial = rig.cat.freq()
        except RigError:
            pass
        try:
            mode, width = _mode(rig.cat)
        except RigError:
            pass
        return Found(dial, mode, width, power.read(rig, cfg))


def take(rig, cfg, *, say=print) -> Found:
    """What to put back later. Whatever does not read is said, and is left as the work leaves it."""
    found = read(rig, cfg)
    unread = [name for name, value in (("dial", found.dial_hz), ("mode", found.mode), ("power", found.power_w))
              if value is None]
    if unread:
        say(f"warning: the radio's {' and '.join(unread)} did not read, so nothing will put "
            f"{'it' if len(unread) == 1 else 'them'} back afterwards")
    return found


def put_back(rig, cfg, found: Found, *, cut: Event | None = None, say=print) -> bool:
    """Set the radio as it was found, once it is unkeyed, and say whether it reads so.

    `cut` ends it early. So does a KeyboardInterrupt, which goes no further."""
    if found.matches(Found()):
        return True
    now, wrong, cut = Found(), "", cut or Event()
    watts = None if found.power_w is None else clamp_power(found.power_w, cfg.rig.power_clamp_w, "")[0]
    want = Found(found.dial_hz, found.mode, found.width_hz, watts)

    def back():
        lowered = "" if watts == found.power_w else (
            f", not the {spell_power(found.power_w)} it was found on: the station clamp is {spell_power(watts)}")
        say(f"  the radio is back on {want}" + (lowered or ", as it was found"))
        return True

    def go_on():
        if cut.is_set():
            raise RigError("stopped before it was done")

    try:
        if rig.keyed:
            raise RigError("the transmitter is still keyed")
        # Setting the mode can move the dial, which a second pass puts right.
        for _ in range(2):
            go_on()
            now = read(rig, cfg)
            if want.matches(now):
                return back()
            go_on()
            with rig.operations.lease(), rig.hold(rig.cat.clock() + 48000) as held:
                if not held:
                    raise RigError("the CAT is busy")
                if want.dial_hz is not None and now.dial_hz != want.dial_hz:
                    rig.tune(centre_hz(want.dial_hz))
                    go_on()
                    now = read(rig, cfg)
                if want.mode is not None and (now.mode != want.mode or
                        want.width_hz and now.width_hz != want.width_hz):
                    if rig.cat.set_mode(want.mode, want.width_hz) is False:
                        raise RigError(f"the radio refused {want.mode}")
                    now = read(rig, cfg)
                if want.power_w is not None and (now.power_w is None or not power.near(now.power_w, want.power_w)):
                    rig.cat.set_power(want.power_w)
        now = read(rig, cfg)
        if want.matches(now):
            return back()
    except (RigError, ValueError, OSError, KeyboardInterrupt) as error:
        wrong = f" ({str(error) or 'stopped before it was done'})"
        if isinstance(error, KeyboardInterrupt):
            cut.set()
        try:
            now = read(rig, cfg)
        except (RigError, OSError):
            pass
    say(f"  !! RADIO NOT RESTORED: it is left on {now}, not the {found} it was found on{wrong}")
    return False
