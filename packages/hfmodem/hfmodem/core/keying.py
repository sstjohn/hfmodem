# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The station's way of keying, for every modem: a serial line, CAT, or the radio's VOX.

A modem names its keying device: a serial port, `cat` or `vox`. Which line of a
port, and which daemon, come from the station file.
"""
from __future__ import annotations

import os
import threading
import time

from . import config, hamlib, ptt, quiet, vox
from .ptt import CAT_DEVICE, PttError, alarm_unconfirmed_unkey
from .regulatory import Control, centred
from .rig import _WATCHDOG_FRACTION, _WATCHDOG_SLACK_S, Rig, RigError
from .rigs import RIGS
from .x6100_pc import ON_S

# A VARA over is seconds long (the longest observed BW2300 DATA over is ~8.6 s), so
# a continuous key beyond this is a stuck transmitter, not traffic.
MAX_KEY_S = 25.0


def longest_burst_s(max_key_s: float, lead_s: float = 0.0) -> float:
    """The longest burst admitted after ``lead_s`` within ``max_key_s``, once the
    rig's watchdog slack is counted. Admission refuses anything longer."""
    room = max_key_s - lead_s
    return min(room - _WATCHDOG_SLACK_S, room / (1 + _WATCHDOG_FRACTION))


def station():
    """The station file in use, or None."""
    path = os.environ.get(config.STATION_ENV)
    return config.load(path) if path else None


def profile(name):
    """A named rig's own profile, or the station file's for a generic one."""
    if name != 'generic':
        return RIGS[name]
    path = os.environ.get(config.STATION_ENV)
    return config.load(path, rig_name=name).resolved_profile if path else RIGS[name]


def device(cfg) -> str:
    """What the modems' `--ptt-device` names on this station."""
    backend = cfg.rig.ptt.backend
    return cfg.rig.ptt.port if backend == 'rts' else backend


def generic_cat(cfg, **kwargs):
    """The CAT driver that keys a generic rig, unopened."""
    from .generic_cat import GenericCat
    values = dict(cfg.resolved_profile)
    if cfg.rig.max_watts is not None:
        values["max_watts"] = cfg.rig.max_watts
    return GenericCat(cfg.rig.host, hamlib.rigctld_port(rig=cfg.rig), baud=values['baud'], profile=values,
                      profile_name=cfg.selected_rig, max_key_s=cfg.rig.max_key_s,
                      voice_max_key_s=cfg.rig.voice_max_key_s,
                      tune_max_key_s=cfg.rig.tune_max_key_s, **kwargs)


def station_cat(log, *, claim_fd=None):
    """The unopened CAT driver behind the keying device `cat`."""
    quiet.check(PttError)
    cfg = station()
    if cfg is None or cfg.selected_rig != 'generic' or cfg.rig.ptt.backend != 'cat':
        raise PttError('CAT PTT needs a station file with [rig] model = "generic" and [rig.ptt] backend = "cat"')
    driver = generic_cat(cfg, warning=log)
    if claim_fd is not None:
        driver.claim_fd = claim_fd
    return driver


def _vox_level(cfg):
    return cfg.contact_drive()


def line(cfg):
    """The unopened keying line of a station that does not key by CAT."""
    if cfg.rig.ptt.backend == 'vox':
        return vox.VoxPtt(level=_vox_level(cfg), settle_s=cfg.rig.ptt.settle_s)
    return ptt.RtsPtt(cfg.rig.ptt.port, line=cfg.rig.ptt.line)


def keyer(device, log, alarm=None, *, claim_fd=None, max_key_s=None, technique='vara', **kwargs):
    """The keyer behind `device`, unopened. `settled` on it says that its key-up, with
    `play_drained`, already gives the radio its time to switch."""
    quiet.check(PttError)
    if device == vox.DEVICE:
        cfg = station()
        return vox.VoxKeyer(log, alarm, **(dict(level=_vox_level(cfg), settle_s=cfg.rig.ptt.settle_s)
                                           if cfg else {}), **kwargs)
    if device == CAT_DEVICE:
        return CatKeyer(station_cat(log, claim_fd=claim_fd), log, alarm, max_key_s=max_key_s, technique=technique)
    return ptt.LineKeyer(device, log, alarm, line=config.ptt_line(), max_key_s=max_key_s, **kwargs)


class _Checked:
    """The modem checks each emission against the station profile before it keys,
    so the core policy's own check would only be a second copy of that one."""
    name = "modem"

    def check(self, emission, *, control, responding=False):
        pass


class CatKeyer:
    """PTT through the station's CAT owner, under core Rig's CAT policy.

    The same surface as `LineKeyer`. Evidence is the daemon's receipts, never RF:
    an ON is submitted and the profile's settle passes before audio, and an OFF
    counts only once accepted.
    """
    settled = True

    def __init__(self, driver, log, alarm=None, *, max_key_s=None, technique="vara"):
        # Asked for by the operator, a longer key holds up to the attended limit.
        limit = min(max_key_s, driver.limits[1]) if max_key_s else min(MAX_KEY_S, driver.limits[0])
        if max_key_s:
            driver.set_key_limit(limit)
        self.driver = driver
        self.device = getattr(driver, "endpoint", "CAT")
        self._log = log
        self._alarm = alarm or log
        self.settle_s = driver.profile["settle"]
        self.transport = driver.keying_line()
        self.core = Rig(model=driver.profile_name, cat=driver, ptt=self.transport,
                            profile=_Checked(), control=Control.LOCAL, transmit=True,
                            max_key_s=limit,
                            identity=driver.profile.get("identity", ""), identity_advisory=True)
        self._emission = centred(0, 2750, technique=technique)
        self._technique = technique
        self._armed = False
        self._token = None
        self._generation = None
        self.cancelled = threading.Event()
        self.core.stop_audio = self._stop_generation
        self.driver.lost = self._lost
        self.must_retire = False
        self.released_low: bool | None = None

    def _stop_generation(self, token) -> None:
        if token.seq == self._generation:
            self.cancelled.set()

    def _lost(self, why) -> None:
        self.cancelled.set()
        self.must_retire = True
        self.driver._unowned_loss(why)

    def cut(self, why) -> None:
        self.cancelled.set()
        attempt = self.core.attempts.get(self._generation)
        if attempt is not None:
            self.core.record_truncation(attempt.token, why)

    def _advise(self) -> None:
        while self.core.advisories:
            self._log(self.core.advisories.popleft())

    def arm(self) -> None:
        if self._armed:
            return
        try:
            self._log(str(self.core.arm(prove_ptt=False)))
        except BaseException:
            self.must_retire = True
            self.hand_back()
            raise
        self._armed = True
        self._log(f"PTT is CAT on {self.device}; settle {self.settle_s:g} s before audio")

    def key(self, on: bool, note: str = "") -> bool:
        if not on:
            return self.unkey()
        if self.must_retire:
            return False
        self.cancelled = threading.Event()
        self._generation = self.core._seq + 1
        self.released_low = None
        tag = f" ({note})" if note else ""
        try:
            token = self._token = self.core.key(self._emission, why=note or self._technique, open=True)
        except (RigError, PttError) as exc:
            self._advise()
            self._alarm(f"*** PTT ON REFUSED by CAT{tag}: {exc}; NOT TRANSMITTING ***")
            if getattr(self.driver, "failure", None):
                self.must_retire = True
            return False
        receipt = self.core.attempts[token.seq].on
        submitted = receipt.submitted if receipt is not None else None
        deadline = (submitted if submitted is not None else time.monotonic()) + self.settle_s
        if receipt is not None:
            receipt.wait(max(0.0, deadline - time.monotonic()))
        time.sleep(max(0.0, deadline - time.monotonic()))
        self._advise()
        failure = self.core.attempt_failed(token) or getattr(self.driver, "failure", None)
        if failure:
            self._alarm(f"*** PTT ON NOT ACCEPTED by CAT{tag}: {failure}; NOT TRANSMITTING ***")
            self.unkey()
            return False
        state = receipt.state if receipt is not None else "unsubmitted"
        self._log(f"PTT ON -> CAT{tag}; daemon {state}, RF unknown")
        return True

    def confirm_on(self, *, wait: bool = False) -> bool:
        attempt = self.core.attempts.get(self._generation)
        receipt = attempt.on if attempt is not None else None
        if receipt is None:
            return False
        if wait and not receipt.done and receipt.submitted is not None:
            receipt.wait(max(0.0, receipt.submitted + ON_S - time.monotonic()))
        return (receipt.state == 'accepted' and not self.cancelled.is_set()
                and not self.core.attempt_failed(attempt.token)
                and not getattr(self.driver, 'failure', None))

    def unkey(self) -> bool:
        token, self._token = self._token, None
        if token is None:
            return not self.must_retire and not self.cancelled.is_set()
        self.core._drain_cat()
        self._advise()
        attempt = self.core.attempts.get(token.seq)
        off = attempt.off if attempt is not None else None
        failure = self.core.attempt_failed(token) or getattr(self.driver, "failure", None)
        if attempt is not None and (attempt.on is None or attempt.on.state != "accepted"):
            failure = failure or "ON not accepted before OFF accounting completed"
        if getattr(self.driver, "failure", None):
            self.must_retire = True
        if off is not None and off.state == "accepted":
            self.released_low = True
            self._log("PTT OFF -> CAT (daemon accepted; RF unknown)")
            if failure or self.cancelled.is_set():
                self._alarm(f"CAT burst failed: {failure or 'audio cut'}")
                return False
            return True
        self.released_low = None
        self.must_retire = True
        alarm_unconfirmed_unkey(self._alarm, "PTT OFF NOT ACCEPTED by CAT")
        return False

    def hand_back(self) -> None:
        try:
            self.core.close()
        finally:
            self._advise()
