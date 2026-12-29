# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Standalone playback through the exclusive CAT owner and core Rig policy."""
from __future__ import annotations

import os
import threading

from ..core import config
from ..core.ptt import PttError
from ..core.regulatory import Control, NotPermitted, centred
from ..core.rig import Rig, RigError
from ..core.rigs import RIGS, clamp_key_limit, resolve_rig
from ..core.x6100_pc import X6100PcCat


def warn(message):
    print(f"!! {message}", flush=True)


class StandaloneCompatibility:
    name = "standalone-compatibility"

    def check(self, emission, *, control, responding=False):
        pass


class AdvisoryProfile:
    def __init__(self, profile):
        self.profile = profile
        self.name = f"standalone-advisory:{profile.name}"

    def check(self, emission, *, control, responding=False):
        try:
            self.profile.check(emission, control=control, responding=responding)
        except NotPermitted as exc:
            warn(f"{self.profile.name}: {exc}; standalone emission check is advisory")


def resolve_run(args, cfg=None):
    """Resolve the standalone finite limit and physical timing once, without I/O."""
    name = resolve_rig(args.rig)
    if RIGS[name].get("ptt_backend") != "cat":
        return None
    if cfg is None:
        path = os.environ.get(config.STATION_ENV)
        cfg = config.load(path, rig_name=name) if path else None
    profile = cfg.resolved_profile if cfg else RIGS[name]
    if profile.get("ptt_backend") != "cat":
        return None
    args.rig = name
    env = os.environ.get("HFMODEM_RIG")
    if env and env != name:
        warn(f"--rig {name} and HFMODEM_RIG={env} disagree; using {name} settle/TR")
    if cfg is not None and cfg.rig.max_key_s != args.max_key:
        warn(f"standalone --max-key {args.max_key:g} s ignores station [rig] max_key_s {cfg.rig.max_key_s:g} s")
    args.max_key = clamp_key_limit(args.max_key, profile=profile, name=name, setting="--max-key")
    args._cat_profile, args._station_cfg = profile, cfg
    args._tr_switch_s = profile["tr_switch_s"]
    warn("CAT profile ignores protocol timing presets, legacy audio timing overrides and P3 TXDELAY; physical timing comes only from RIGS")
    if getattr(args, "tx_latency_ms", None) is not None or (cfg and cfg.audio.tx_latency_ms is not None):
        warn("CAT profile ignores transmit latency overrides; physical timing comes from RIGS")
    if getattr(args, "p4_answer_residual_ms", None) or (cfg and getattr(cfg.audio, "p4_answer_residual_ms", 0)):
        warn("CAT profile ignores P4 timing overrides; physical timing comes from RIGS")
    return profile


class PreparedKey:
    asynchronous = True

    def __init__(self, owner, *, duration_s, settle_s, sample_now=None,
                 deadline_index=None, stop_audio=None, attended=False,
                 key_kind="voice", key_limit_s=None, emission=None, truncated=False):
        self.owner = owner
        self.limit_s = key_limit_s or (getattr(owner.core, f"{key_kind}_max_key_s") if attended else owner.core.max_key_s)
        self.duration_s, self.settle_s = duration_s, settle_s
        self.sample_now, self.deadline_index = sample_now, deadline_index
        self.stop_audio = stop_audio or (lambda: None)
        self.attended, self.key_kind, self.key_limit_s = attended, key_kind, key_limit_s
        self.emission = emission or centred(owner.core.dial(), 2400, technique="shrike")
        self.token = None
        self.generation = owner.core._seq + 1
        self.failure = None
        self.truncated = truncated
        self.cancelled = threading.Event()
        self.lock = threading.RLock()
        start = self._cat_deadline()
        if start is None:
            start = int(owner.driver.clock())
        self.protection = owner.driver.protect(start, None)

    def _cat_deadline(self):
        if self.deadline_index is None:
            return None
        if self.sample_now is None:
            return self.deadline_index
        return int(self.owner.driver.clock()) + self.deadline_index - int(self.sample_now())

    def __call__(self, on):
        with self.lock:
            if not on:
                self.cancelled.set()
                if self.token is not None:
                    self.owner.core.unkey(self.token)
                self.owner.driver.unprotect(self.protection)
                self.owner._forget(self)
                self.owner.report()
                return True
            if self.cancelled.is_set():
                return False
            self.owner.check_alive()
            if self.token is not None:
                return self.owner.core.owns_key(self.token) and not bool(self.failed())
            self.owner.last = self
            self.owner.submitting = self
            self.generation = self.owner.core._seq + 1
            try:
                self.token = self.owner.core.key(self.emission, why="standalone shrike",
                    duration_s=self.duration_s, settle_s=self.settle_s,
                    sample_now=self.sample_now, deadline_index=self._cat_deadline(),
                    attended=self.attended, key_kind=self.key_kind,
                    key_limit_s=self.key_limit_s)
                if self.cancelled.is_set():
                    self.owner.core.unkey(self.token)
                submitted = not bool(self.owner.core.attempt_failed(self.token))
                if self.truncated:
                    self.owner.core.record_truncation(self.token, "emission exceeded the resolved key limit; transmission truncated without rekey")
                return submitted
            except RigError as exc:
                self.owner.check_alive()
                self.failure = str(exc)
                self(False)
                warn(f"CAT key failed: {exc}; success accounting fenced for this attempt; next request remains available")
                return False
            finally:
                self.owner.submitting = None
                self.owner.report()

    def bind_audio(self, stop_audio):
        self.stop_audio = stop_audio

    def revise(self, duration_s, *, truncated=False, deadline_index=None):
        if truncated and not self.truncated and self.token is not None:
            self.owner.core.record_truncation(self.token,
                "emission exceeded the resolved key limit; transmission truncated without rekey")
        self.truncated = self.truncated or truncated
        if self.token is None:
            self.duration_s = duration_s
            if deadline_index is not None:
                self.deadline_index = deadline_index

    def cancel(self):
        self.cancelled.set()
        self.stop_audio()
        self(False)

    def failed(self):
        self.owner.check_alive()
        if self.failure:
            return self.failure
        if self.token is None:
            return "key not submitted"
        return self.owner.core.attempt_failed(self.token) or None


class CatRig:
    asynchronous = True

    def __init__(self, args, *, descriptor, dial, cfg=None, driver=None):
        profile = getattr(args, "_cat_profile", None) or resolve_run(args, cfg)
        cfg = getattr(args, "_station_cfg", cfg)
        self.serial, self.ptt_port = args.serial, None
        self.profile = profile
        self.power_limits = (config.PowerLimits(cfg.full_scale_w, cfg.rig.power_clamp_w,
            cfg.rig.tune_power_w, profile["tune_carrier"]) if cfg else
            config.PowerLimits(profile.get("max_watts") or 100, None,
                               config.TUNE_POWER_W, profile["tune_carrier"]))
        self.last = self.submitting = None
        self.prepared = []
        self._prepared_lock = threading.RLock()
        self.closed = False
        voice = getattr(args, "voice_max_key", None)
        tune = getattr(args, "tune_max_key", None)
        voice = voice if voice is not None else cfg.rig.voice_max_key_s if cfg else 180.
        tune = tune if tune is not None else cfg.rig.tune_max_key_s if cfg else 20.
        voice, tune = (clamp_key_limit(value, profile=profile, name=args.rig, setting=setting)
                       for value, setting in ((voice, "--voice-max-key"), (tune, "--tune-max-key")))
        factory, endpoint = X6100PcCat, (args.serial,)
        if args.rig == "generic":
            from ..core.generic_cat import GenericCat
            from ..core.hamlib import rigctld_port
            factory = GenericCat
            endpoint = (cfg.rig.host if cfg else "127.0.0.1", cfg.rig.port if cfg else rigctld_port())
        driver_profile = dict(profile, max_watts=cfg.rig.max_watts) if cfg and args.rig == "generic" else profile
        self.driver = driver or factory(*endpoint, profile=driver_profile,
            profile_name=args.rig, baud=args.baud or profile["baud"], claim_fd=descriptor,
            max_key_s=args.max_key, voice_max_key_s=voice, tune_max_key_s=tune,
            warning=lambda message: warn(message.replace("station configuration/profile ceiling",
                                                       "standalone --max-key/attended limits/profile ceiling")))
        if cfg:
            regulatory = AdvisoryProfile(cfg.profile)
        else:
            regulatory = StandaloneCompatibility()
            warn("standalone-compatibility Profile: emission limits are unchecked")
        self.core = Rig(model=args.rig, cat=self.driver, ptt=self.driver.keying_line(),
            profile=regulatory, control=cfg.control if cfg else Control.LOCAL,
            mycall=args.mycall, transmit=args.transmit, max_key_s=args.max_key,
            voice_max_key_s=voice, tune_max_key_s=tune, configured_dial_hz=dial,
            identity=cfg.rig.identity if cfg and args.rig == "generic" else profile.get("identity", "x6100"),
            identity_advisory=True)
        self.core.stop_audio = self._stop_generation
        self.driver.lost = self._lost
        self.pin = None
        self.power_readback = None
        try:
            self.driver.open()
        except BaseException:
            try:
                self.stop()
            except Exception as exc:
                warn(f"CAT startup cleanup failed: {exc}")
            raise

    def _lost(self, why):
        try:
            for key in self._prepared_keys():
                key.cancelled.set()
                key.stop_audio()
        finally:
            self.driver._unowned_loss(why)

    def check_alive(self):
        if self.driver.failure:
            raise PttError(f"X6100 helper lost: {self.driver.failure}")

    def _stop_generation(self, token):
        for key in self._prepared_keys():
            if key.token == token or (key is self.submitting and key.generation == token.seq):
                key.cancelled.set()
                key.stop_audio()
                key(False)
        self.report()

    def _prepared_keys(self):
        with self._prepared_lock:
            return list(self.prepared)

    def _forget(self, key):
        with self._prepared_lock:
            if key in self.prepared:
                self.prepared.remove(key)

    def report(self):
        while self.core.advisories:
            warn(self.core.advisories.popleft())

    def prepare(self, **kwargs):
        self.check_alive()
        if self.pin is None:
            self.pin = self.core.pin_dial()
            self.pin.__enter__()
        key = PreparedKey(self, **kwargs)
        with self._prepared_lock:
            self.prepared.append(key)
        self.last = key
        return key

    def prepare_playback(self, audio, settle_s, *, attended_limit_s=None, attended_kind="voice"):
        cap = (self.core.max_key_s if attended_limit_s is None else
               min(attended_limit_s, getattr(self.core, f"{attended_kind}_max_key_s")))
        return self.prepare(duration_s=len(audio) / 48000, settle_s=settle_s,
            attended=attended_limit_s is not None, key_kind=attended_kind, key_limit_s=cap)

    def cancel_prepared(self):
        for key in self._prepared_keys():
            if key.token is None:
                key.cancel()

    def ptt(self, on):
        raise RigError("CAT PTT requires a prepared emission token")

    def arm(self):
        print(self.core.arm(prove_ptt=False), flush=True)
        self.power_readback = self.get_power()
        if self.pin is None:
            self.pin = self.core.pin_dial()
            self.pin.__enter__()
        self.report()
        print("stuck-TX observer unavailable; RF state unknown", flush=True)

    def set_freq(self, hz):
        if self.pin is not None:
            self.pin.__exit__(None, None, None)
            self.pin = None
        self.core.tune(hz + 1500)
        self.report()
        return True

    def get_freq(self):
        value = self.core.dial()
        self.report()
        return str(value)

    def set_mode(self, mode, passband=2800):
        return self.driver.set_mode(mode, passband)

    def get_mode(self):
        try:
            return self.driver.mode()
        except RigError as exc:
            self.check_alive()
            warn(f"CAT receiver mode read unavailable: {exc}; calibration provisional")
            return None

    def set_power(self, level):
        repin = self.pin is not None and self.last is None
        if repin:
            self.pin.__exit__(None, None, None)
            self.pin = None
        try:
            if self.profile.get("audio_chain") == "generic":
                self.driver.command(f"L RFPOWER {level:g}")
            else:
                self.driver.set_power(level * self.power_limits.full_scale_w)
            return True
        except RigError as exc:
            self.check_alive()
            warn(f"CAT power unchanged: {exc}")
            return False
        finally:
            if repin:
                self.pin = self.core.pin_dial()
                self.pin.__enter__()

    def get_power(self):
        if self.pin is not None:
            return self.power_readback or ""
        try:
            from ..core.cat import RigctldCat
            return RigctldCat._reading(self.driver.command("l RFPOWER"), "Level Value")
        except RigError as exc:
            self.check_alive()
            warn(f"CAT power read unavailable: {exc}")
            return ""

    def set_power_once(self, level):
        return False if self.closed else self.set_power(level)

    def account(self, fence):
        key = self.last
        if key is None or key.token is None:
            fence()
            return
        attempt = self.core.attempts.get(key.token.seq)
        if attempt is None:
            return
        def receipt_done(receipt):
            if receipt.state != "accepted":
                fence()
                self.report()
        for receipt in (attempt.on, attempt.off):
            if receipt is not None:
                receipt.add_done_callback(receipt_done)
        if attempt.failure:
            fence()

    def key_failure(self):
        self.report()
        return self.last.failed() if self.last is not None else "key not submitted"

    def finish_exchange(self):
        for key in self._prepared_keys():
            key.cancel()
        self.core._drain_cat()
        if self.pin is not None:
            self.pin.__exit__(None, None, None)
            self.pin = None

    def stop(self):
        if self.closed:
            return
        try:
            for key in self._prepared_keys():
                key.cancel()
            if self.pin is not None:
                self.pin.__exit__(None, None, None)
                self.pin = None
            self.core.close()
        except BaseException:
            try:
                self.driver.close()
            except Exception as exc:
                warn(f"CAT owner cleanup failed: {exc}; RF state unknown")
            raise
        finally:
            self.closed = True
            self.report()

    _close = stop

