# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""One radio shared by live receiving lanes, then their host ports.

Lanes must precede hosts: a client must never transmit into a channel whose
receiver has not started. Release fences every host and lane before devices.
"""
from __future__ import annotations

import signal
from contextlib import nullcontext
import functools
import hashlib
import os
import logging
import math
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

from hfhost.config import ConfigError

from hfmodem.besra.burst.known import Known
from hfmodem.core import (claim, devices, hamlib, identification, keying, native, posix, quiet, regulatory,
                          serialline, vox, wav, windeadman)
from hfmodem.core import rig as rig_module
from hfmodem.core.cat import QuietRigctldCat, RigctldCat, YaesuCat
from hfmodem.core.audio import BurstInvalidated, ReplayAudio, StationAudio
from hfmodem.core.config import Audio, StationConfig, warn_config
from hfmodem.core.operations import LeaseTimeout
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.recording_policy import capture_root
from hfmodem.core.rigs import CAT_BACKENDS
from hfmodem.core.rig import FATAL_SIGNALS, Rig, RigError, arm_deadman, asked_again, fatal_write, seal_recordings
from hfmodem.core.virtualrig import VirtualRig
from hfhost.waits import Timer, join, sleep_until, wait_until
from hfmodem.station import borrowed
from hfmodem.station.arbiter import Identity, MissedIndex, QuietArbiter, Refused, TxArbiter
from hfmodem.station.qsolog import SessionRecords
from hfmodem.station.sessions import Registry

STOPPED = "ownership cancelled by STOP or shutdown"
LENT_STOPPED = "STOP came while the radio was being handed over"
#: How often a station that lent its radio looks whether the session has ended.
RESUME_POLL_S = 2.0
#: How long after a second stop another signal is a copy of it.
COPY_S = 1.0

#: An `[audio] input` of `replay:FILE` is not a device name: the station reads
#: FILE and opens no card. The recording is named in the station file rather than
#: on the command line because which audio a station hears is a fact about that
#: station, like its callsign and its dial.
REPLAY = "replay"


def recording(audio: Audio) -> Path | None:
    """The file an `[audio] input` of `replay:FILE` names, or None for a card."""
    kind, _, name = audio.input.partition(":")
    if kind != REPLAY:
        return None
    if not name:
        raise ConfigError(
            '[audio]: input = "replay" does not say what to replay. Write '
            "replay:FILE — any WAV, at any rate. This tree ships "
            "packages/hfmodem/hfmodem/tests/besra/fixtures/"
            "offair_ke8lva_greeting.wav.")
    path = wav.stored(Path(name).expanduser())
    from hfhost.audio import WavReplaySource, AudioError
    with WavReplaySource(path, realtime=False) as source:
        if source.selection is not None:
            try:
                source.selection_reference()
            except (OSError, ValueError, AudioError) as exc:
                raise ConfigError(f'[audio]: selected recording unavailable: {exc}') from exc
            return path
    from hfhost.recordings import available
    if not available(path):
        raise ConfigError(
            f"[audio]: there is no recording at {path}. The path is relative to "
            "the directory the station is started from; supply a WAV there, or "
            "write an absolute path.")
    return path


def cat_backend(cat: str) -> str:
    """How the `[rig] cat` driver reaches the radio: serial, rigctld or none."""
    if cat not in CAT_BACKENDS:
        raise ConfigError(f"[rig]: cat = {cat!r} is not a CAT driver; "
                          f"choose one of {', '.join(CAT_BACKENDS)}")
    return CAT_BACKENDS[cat]


def _read_replay(path):
    import json
    from hfhost.audio import WavReplaySource
    try:
        rec = json.loads(path.with_suffix('.json').read_text()).get('recording')
    except (OSError, ValueError):
        rec = None
    if not rec:
        return wav.read(path, CARD_RATE_HZ)
    with WavReplaySource(path, realtime=False, selection=rec) as source:
        ref = source.selection_reference()
    lo, hi = ref.get('selection', ref['actual'])
    return wav.read(path, CARD_RATE_HZ, start=max(lo, ref['actual'][0]), stop=min(hi, ref['actual'][1]))


def cat_driver(cfg: StationConfig):
    """The station's CAT driver, unopened; None when `[rig] cat = "none"`."""
    match cat_backend(cfg.rig.cat):
        case "rigctld":
            if cfg.rig.ptt.backend == "cat" and not quiet.on():
                return keying.generic_cat(cfg, warning=warn_config)
            driver = QuietRigctldCat if quiet.on() else RigctldCat
            return driver(cfg.rig.host, cfg.rig.port, profile=cfg.resolved_profile, max_watts=cfg.rig.max_watts)
        case "serial":
            return YaesuCat(cfg.resolved_profile.get("cat_port"), cfg.resolved_profile)
        case "x6100_pc":
            from hfmodem.core.x6100_pc import X6100PcCat
            return X6100PcCat(cfg.resolved_profile.get("cat_port"), profile=cfg.resolved_profile,
                             profile_name=cfg.selected_rig, baud=cfg.resolved_profile['baud'],
                             max_key_s=cfg.rig.max_key_s, voice_max_key_s=cfg.rig.voice_max_key_s,
                             tune_max_key_s=cfg.rig.tune_max_key_s, warning=warn_config)
        case "guard":
            from hfmodem.core import x6100_base
            return x6100_base.onboard(cfg.rig.dial_hz)
    return None


#: How a console chat's lanes meet their host: it attaches to each in process, but for the private PTC.
CHAT_HOSTS = {'pactor': dict(host='ptc', pty='', answers_alone=False)}


def lane_type(name):
    from hfmodem.station.link import LINKS
    if name in LINKS:
        return LINKS[name]
    from .listener import mounted_lane
    return mounted_lane(name)


def chat_protocol(cfg, name):
    from hfmodem.core.config import ProtocolConfig
    return replace(cfg.protocols.get(name, ProtocolConfig()), enabled=True, **CHAT_HOSTS.get(name, dict(host='')))


def chat_config(cfg: StationConfig, dial: int, rigctld: str | None = None, *, protocols=('vara', 'pactor'),
                ptt_device=None, tx_device=None, rx_device=None, expect_model=None) -> StationConfig:
    """The station file as a console chat owns it: the chat's protocols alone, on `dial`.

    The PTC is private to the console, which alone has it answer calls, and VARA serves no host: the console
    attaches to its lane in process. The launcher's rigctld stays the one CAT
    owner unless the rig keys over CAT, and the devices and model it named are
    the ones this station opens and checks.
    """
    from hfmodem.core.band import DIAL_OFFSET_HZ
    chosen = {name: chat_protocol(cfg, name) for name in protocols}
    protocols = {name: replace(protocol, enabled=False) for name, protocol in cfg.protocols.items()} | chosen
    rig = replace(cfg.rig, centre_hz=dial + DIAL_OFFSET_HZ)
    if rigctld:
        host, _, port = rigctld.rpartition(':')
        rig = replace(rig, host=host or rig.host, port=int(port))
        if rig.ptt.backend != 'cat':
            rig = replace(rig, cat='rigctld')
    if ptt_device and rig.ptt.backend == 'rts':
        rig = replace(rig, ptt=replace(rig.ptt, port=ptt_device))
    if expect_model and not rig.identity:
        rig = replace(rig, identity=expect_model)
    audio = replace(cfg.audio, input=rx_device or cfg.audio.input, output=tx_device or cfg.audio.output)
    return replace(cfg, rig=rig, audio=audio, protocols=protocols)


def pactor_chat_config(cfg: StationConfig, dial: int, rigctld: str | None = None, **devices) -> StationConfig:
    """The station file as the console's PACTOR chat owns it: PACTOR alone."""
    return chat_config(cfg, dial, rigctld, protocols=('pactor',), **devices)


#: A station tick longer than this leaves PACTOR within a second of its capture stall.
HELD_LANES_S = 1.0
#: While a PACTOR contact is up, tick work this long is said: the contact owner
#: shares the interpreter and the lane lock with it, against a 20-30 ms key budget.
CONTACT_HELD_S = .02


class _Held:
    """Where one station tick spent its time, said when it held the lanes too long."""

    def __init__(self, start):
        self.start = self.last = start
        self.spent = []

    def mark(self, what):
        now = time.monotonic()
        self.spent.append((what, now - self.last))
        self.last = now

    def report(self, trace, limit=None, *, quiet_until=0.):
        """Say a tick that held the lanes past `limit`; True when it was said."""
        limit = HELD_LANES_S if limit is None else limit
        # The tick's own wait is idle; everything else is the lanes held.
        held = sum(seconds for what, seconds in self.spent if what != "wait")
        if held < limit:
            return False
        if trace is not None:
            trace.hold(self.start, self.last, self.spent)
        if self.last < quiet_until:
            return False
        parts = ", ".join(f"{what} {seconds * 1e3:.0f} ms" for what, seconds in self.spent
                          if what != "wait" and seconds >= limit / 20)
        print(f"station lanes held {held * 1e3:.0f} ms: {parts}", flush=True)
        return True


class Station:
    """Everything, wired together, in the order above."""

    #: Takes the chat CQs and beacons the lanes decode, when they are to be reported.
    overheard = None
    rf_gain_choice = _receiver = None
    rx_width_choice = rx_width = None
    #: Start a rigctld where none answers, and end it with the station.
    starts_rigctld = False
    #: Whether whoever has the station sets the transmit level, which then does not follow the output volume.
    level_held = False
    #: What the audio and the identification report in their own terms, kept for the recording's
    #: `station.log`. None prints them.
    details = None
    graceful_close = None
    _dial_asked, _dial_said = -math.inf, False
    DIAL_EVERY_S = 10

    def __init__(self, cfg: StationConfig, *, replay=None, station_file=None, session_records=None,
                 ownership_preflight=True, closing_cwid=False, graceful_signals=False,
                 stop_unkeys=False, recording_selection=None) -> None:
        self.cfg = cfg
        self.recording_selection = recording_selection
        self.ownership_preflight = ownership_preflight
        self._preflight = None
        self.closing_cwid = closing_cwid
        self.graceful_signals = graceful_signals
        #: The lane that goes on receiving through a graceful stop, to close its contact in order.
        self.closing_lane = None
        #: A graceful stop takes the station off the air at once, instead of after what it is sending.
        self.stop_unkeys = stop_unkeys
        #: What `borrow` found the radio on, and who may have it as it is instead.
        self.found = self.hand_on = None
        #: Set to end the putting back early, and there only while it runs.
        self._cut = None
        #: Whether a KeyboardInterrupt ended it, which no teardown lets through.
        self.interrupted = False
        from hfmodem.core.tx_events import TxEvents
        self._ident_events = TxEvents('ident')
        self._ident_seq = 0
        self._held_dial = (None, None)
        self.station_file = str(Path(station_file).resolve()) if station_file else None
        from .bbs import StationBBS
        self.bbs = StationBBS(getattr(getattr(cfg, "bbs", None), "config", None),
                              station_file=self.station_file)
        self.service = None
        self.state = "observing"
        self.is_ready = False
        self.failed = self._unavailable()
        self.reason = ""
        #: Only a daemon started here is ours to end.
        self._rigctld = None
        #: Where a line for the operator goes.
        self.tell = print
        self.receive = not getattr(getattr(cfg, "station", None), "transmit", False)
        self.claim = None
        self._claim_inherited = False
        self._admission = None
        self._line = self._driver = None
        self._lifecycle = threading.Lock()
        self._poll_stop = threading.Event()
        self._poll_thread = None
        self._drive_notice = None
        self._contact_held_said = float("-inf")
        self._last_inode_check = time.monotonic()
        st = getattr(cfg, "station", None)
        # Freeze before audio lookup, PTT open or Rig.arm, which may itself key.
        self.cw_identity = (identification.from_station(st)
                            if st is not None and st.transmit
                            and (identification.identifies(st.id_mode) or closing_cwid
                                 or st.idcall and 'pactor' in self.enabled)
                            else None)
        self.replay = replay
        self.replay_path: Path | None = None
        self.audio = None
        self.capture = None
        self.slot_times = []
        self.rig: Rig | None = None
        self.arbiter: TxArbiter | None = None
        from hfmodem.station.diagnostics import Diagnostics
        self.diagnostics = Diagnostics()
        from collections import deque
        #: Completed transmissions and received PACTOR packets for an attended
        #: console: appended by the keying and link threads, drained by the console's own.
        self.transmissions = deque(maxlen=256)
        self.lanes: dict[str, object] = {}
        #: Held while the lanes are polled; one leaves only between polls.
        self._polling = threading.Lock()
        self.hosts: dict = {}
        self._stop = threading.Event()
        self.reconnect = None
        self._fatal_reason = None
        self._fatal_entered = False
        self._fatal_confirmed = None
        self._signals = 0
        self._signal_seen = 0
        self._second_at = 0.0
        self._signal_number = None
        self._panic_thread = None
        self._owning = False
        self._own_cancel = threading.Event()
        self._resume = None
        self._resume_at = 0.0
        #: Operator STOPs so far. Taking or lending the radio is good only while this has
        #: not moved since it was asked for; the lock joins that check to its outcome.
        self.stops = 0
        self._stop_lock = threading.Lock()
        self._holder = None
        root = Path(os.environ.get("HFMODEM_DATA_DIR", "operator-data")).expanduser().resolve()
        key = hashlib.sha256((self.station_file or "default").encode()).hexdigest()
        self.burst_known = Known.for_station(root)
        self.sessions = Registry(
            records=session_records if session_records is not None else
                    SessionRecords(root / "station" / key / "sessions"),
            authority=self._session_authority,
            available=lambda: self.state in ("owning", "owning-receive")
                              and not self.transitioning and not self._stop.is_set())

    @functools.cached_property
    def recording_root(self):
        return capture_root(self.cfg)

    def _session_authority(self, id):
        return self.arbiter.authority(id) if self.arbiter is not None else (id, 0)

    # -- bring-up ----------------------------------------------------------

    def validate_options(self):
        for name in self.enabled:
            lane_type(name).validate_options(self.cfg.protocols[name].options)

    def open_audio(self):
        self.validate_options()
        cfg = self.cfg
        may_transmit = cfg.station.transmit and not self.receive
        if cfg.selected_rig != "ft891" and self.replay is None:
            cfg.require_audio("station audio", input=True, output=may_transmit,
                              drive=may_transmit)
        if self.replay is None:
            self.replay_path = recording(cfg.audio)
            if self.replay_path is not None:
                self.replay = _read_replay(self.replay_path)
        if self.replay is not None:
            self.audio = ReplayAudio(self.replay, realtime=self.replay_path is not None)
            if self.replay_path is not None:
                self.audio.ready = lambda: all(getattr(lane, "ready", True) for lane in self.lanes.values())
        else:
            inp = devices.find_device(cfg.audio.input, "in", required=True)
            out = (devices.find_device(cfg.audio.output, "out", required=True)
                   if may_transmit else None)
            tx_latency_ms = cfg.audio.tx_latency_ms
            if cfg.resolved_profile.get("ptt_backend") == "cat":
                if tx_latency_ms is not None:
                    warn_config("CAT PTT ignores audio transmit latency overrides; physical timing comes from RIGS")
                tx_latency_ms = cfg.resolved_profile["tx_latency_ms"]
            self.audio = StationAudio(
                input_device=inp, output_device=out,
                gain=cfg.audio.input_gain, blocksize=cfg.audio.blocksize,
                latency=cfg.audio.latency, wasapi_mode=cfg.audio.wasapi_mode,
                wasapi_auto_convert=cfg.audio.wasapi_auto_convert,
                tx_latency_n=round((tx_latency_ms if tx_latency_ms is not None
                                    else cfg.resolved_profile.get("tx_latency_ms", 0))
                                   * CARD_RATE_HZ / 1000),
                channels=cfg.resolved_profile.get("audio_channels", 1))
            self.audio.close_budget_s = cfg.rig.max_key_s + cfg.rig.ptt.settle_s + 5
            if cfg.rig.ptt.backend == "vox":
                vox.shut()
        from hfmodem.core.recording import resolve_recording
        self.recording_policy = self.recording_selection or resolve_recording(config=cfg)
        if self.replay is None or cfg.audio.capture_dir:
            from hfmodem.station.capture import StationCapture
            self.capture = StationCapture(self.recording_root, cfg.audio.input, audio=self.audio,
                                          resolved=self.recording_policy)
            if self.replay is None:
                self.recording_boundaries = self.capture.boundaries
                self.recording_positions = self.capture.positions
            self.audio.subscribe(self.capture)
            print(f'station capture: {self.capture.directory.name}', flush=True)
            if self.recording_policy.policy != 'off':
                print(f'Recording folder: {self.capture.directory}', flush=True)
        if self.replay is None and self.recording_policy.policy != 'off' and hasattr(self.audio, 'trace'):
            from hfmodem.core.cbtrace import CallbackTrace
            # What made a callback late is named nowhere else: the card's flag says only that it was.
            self.audio.trace = CallbackTrace(blocksize=self.audio.blocksize)
            self.audio.trace.watch_gc()
            if os.environ.get("HFMODEM_STALL_WATCH") == "1":
                self.audio.trace.watch_stalls()
        self.audio.open()
        return self.audio

    def open_rig(self, *, prove_ptt: bool = False):
        """Open CAT and, for transmit ownership, the line before lanes and hosts."""
        cfg = self.cfg
        if self.replay is not None:
            if self.audio is None:
                self.open_audio()
            self.rig = VirtualRig(self.audio, transmit=not self.receive,
                                  max_key_s=cfg.rig.max_key_s, centre_hz=cfg.rig.centre_hz)
            self.rig.arm(prove_ptt=False)
            return self.rig
        self._driver = cat_driver(cfg)
        if self._driver is None:
            return None
        if cat_backend(cfg.rig.cat) == 'rigctld' and (
                quiet.on() or self.starts_rigctld and cfg.rig.ptt.backend != 'cat'):
            try:
                self._rigctld = self._serve_quietly(cfg)
            except OSError as exc:
                raise RigError(str(exc)) from exc
        try:
            if cfg.rig.ptt.backend == "cat":
                self._driver.claim_fd = self.claim or 9
                self._driver.lost = self.fatal_shutdown
                if not self.receive:
                    self._line = self._driver.keying_line()
                    self._line.open()
            elif cfg.rig.ptt.backend == "i2c":
                self._driver.lost = self.fatal_shutdown
                guard_s = self._driver.link.max_key_ms / 1000
                from hfmodem.core.config import clamp_key_limits
                cfg = self.cfg = clamp_key_limits(cfg, ceiling_s=guard_s, source="guard")
                if not self.receive:
                    self._line = self._driver.keying_line()
                    self._line.open()
            elif not self.receive:
                if cfg.rig.ptt.backend != "vox" and not cfg.rig.ptt.port:
                    raise RigError("[rig.ptt] port is unset and transmit = true")
                self._line = keying.line(cfg)
                self._line.open()
            self.rig = Rig(model=cfg.rig.model, cat=self._driver, ptt=self._line,
                           profile=cfg.profile, control=cfg.control,
                           mycall=cfg.station.mycall, transmit=not self.receive,
                           max_key_s=cfg.rig.max_key_s, identity=cfg.rig.identity,
                           voice_max_key_s=cfg.rig.voice_max_key_s,
                           tune_max_key_s=cfg.rig.tune_max_key_s,
                           dial_max_age_s=cfg.rig.dial_max_age_s,
                           configured_dial_hz=cfg.rig.dial_hz,
                           identity_advisory=not self.ownership_preflight)
            self.rig.fatal = self.fatal_shutdown
            self.rig.admission_cancel = self._own_cancel
            self._driver.open()
            self._check_own_cancelled()
            if quiet.on():
                self._answers_with_lines_low()
                if self._rigctld is not None:
                    self._driver.silent = self._cat_went_silent
            if not self.receive:
                print(self.rig.arm(prove_ptt=prove_ptt and cfg.rig.ptt.backend not in ("cat", "vox")))
        except BaseException:
            if self._line is not None:
                self._line.release()
            self._driver.close()
            self._end_rigctld()
            raise
        return self.rig

    def _serve_quietly(self, cfg):
        cat, ptt = cfg.resolved_profile.get('cat_port'), cfg.rig.ptt.port
        keyed_there = cfg.rig.ptt.backend == 'cat' and cfg.resolved_profile.get('ptt_type') in ('RTS', 'DTR')
        if keyed_there or cat and ptt and serialline.same_port(cat, ptt):
            raise RigError('CAT must not open the PTT port')
        return hamlib.serve_receive_only(cfg.rig.host, cfg.rig.port, cfg.resolved_profile, claim_fd=self.claim)

    def _end_rigctld(self, grace=None):
        daemon = self._rigctld
        if daemon is not None:
            if native._end(daemon, grace) is False:
                raise RigError(f'rigctld pid {daemon.pid} did not stop')
            self._rigctld = None

    def _cat_went_silent(self):
        # With the radio silent it can take most of a minute over SIGTERM, and it never keys.
        self._end_rigctld(.5)
        self.tell('the radio stopped answering CAT, so its rigctld was ended; receiving goes on, '
                  'and /band works again once the chat is started again')

    def _answers_with_lines_low(self):
        try:
            self._driver.freq()
        except (OSError, RigError) as exc:
            raise RigError('the radio does not answer CAT while a quiet session holds RTS and DTR low: turn off its '
                           f'CAT RTS setting, or check its cable and power ({exc})') from exc

    def slot_key(self, at, due):
        """Time a JS8 frame keyed by the modem or by a scheduled announcement."""
        key = time.time()
        sound = key + (at - self.audio.sample_now()) / CARD_RATE_HZ
        self.slot_times.append(f"js8 due={due:.6f} key={key:.6f} sound={sound:.6f} sample={at}")

    def build_arbiter(self):
        if self.receive and not quiet.on() or self.rig is None:
            return
        cfg = self.cfg
        from hfmodem.core import band
        ident = Identity(self.cw_identity.cw_call if self.cw_identity is not None
                         else cfg.station.mycall, interval_s=cfg.station.id_interval_s,
                         mode=cfg.station.id_mode,
                         tone_hz=band.DIAL_OFFSET_HZ)
        drive, self._drive_notice = cfg.monitored_drive()
        self.arbiter = (QuietArbiter if quiet.on() else TxArbiter)(self.audio, self.rig, identity=ident,
                                 voice_max_key_s=cfg.rig.voice_max_key_s,
                                 tune_max_key_s=cfg.rig.tune_max_key_s, attended=self.sessions.attended_chat,
                                 defer_identification=not self.ownership_preflight,
                                 answer_before_id=cfg.listener.answer_before_id,
                                 drive=drive, settle_s=cfg.rig.ptt.settle_s)

    def preflight_reference(self):
        from hfmodem.station.preflight import Preflight
        self._preflight = Preflight(self.cfg)
        self._preflight.cancelled = self._own_cancel.is_set
        self._preflight.cancel_event = self._own_cancel
        reference = self._preflight._reference()
        if reference is None:
            raise RigError("capture-only preflight failed")
        return reference

    def preflight_measure(self, reference):
        from hfmodem.core.audio import StreamLane
        from hfmodem.station.preflight import DWELL_S, RESELECT, STARVE_SETTLES_S
        check = self._preflight
        settles = (0.0, *STARVE_SETTLES_S)
        try:
            for attempt, settle in enumerate(settles, 1):
                if attempt > 1:
                    reference = self._reopen_audio(check)
                start = self.audio.underruns, self.audio.overflows
                # The tap joins after the settle: a reopened stream's first moments
                # are not what the station will run on.
                self._hold(settle)
                check.tap = self.audio.subscribe(StreamLane(CARD_RATE_HZ))
                self._hold(DWELL_S)
                starved = check._duplex(check._read()[0], reference,
                                        attempt=attempt, attempts=len(settles))
                if not starved:
                    break
            check._xruns(self.audio, start)
            check._offset(self.audio)
            check._keying(self.audio, self.rig)
            self._check_own_cancelled()
            check._clock(self.audio)
            if check.verdict():
                if getattr(self.rig, "line_state", None) == "unconfirmed":
                    raise RigError("duplex preflight failed: the keying line is unconfirmed")
                if starved:
                    raise RigError(f"duplex preflight failed: the input starved on all "
                                   f"{len(settles)} duplex opens; {RESELECT}")
                raise RigError("duplex preflight failed")
        finally:
            if self.audio is not None and check.tap in self.audio._lanes:
                self.audio._lanes.remove(check.tap)

    def _hold(self, seconds):
        if wait_until(self._stop.wait, time.monotonic() + seconds):
            raise RigError("shutdown requested")

    def _reopen_audio(self, check):
        """Close the duplex stream, take capture-only with nothing else open, reopen.

        Two streams on one device is what the comparison exists to catch, so the
        reference cannot be taken beside the duplex stream. The starved window
        keeps its own capture; the reopened card starts the next.
        """
        audio, capture = self.audio, self.capture
        audio._lanes.remove(check.tap)
        audio.close()
        self.audio = None
        trace = getattr(audio, "trace", None)
        if trace is not None and capture is not None:
            trace.unwatch_gc()
            trace.unwatch_stalls()
            trace.save(capture.directory / "callback-trace.npz")
        if capture is not None:
            capture.close()
            self.capture = None
        self._check_own_cancelled()
        if self._admission is not None and self._admission.active:
            # A retry is progress: it renews the launcher's admission wait.
            print("CLAIM PENDING preflight", flush=True)
        reference = check._reference()
        if reference is None:
            raise RigError("capture-only preflight failed after a starved duplex open: "
                           "the codec's input is gone with no duplex stream open")
        self.open_audio()
        return reference

    def build_lanes(self) -> dict:
        """One lane per enabled protocol, each subscribed to the card.

        Built after audio and before the host servers: a client that connects to a
        modem whose receiver is not running gets a station transmitting into a
        channel it cannot hear.
        """
        if {"pactor", "sitor"} & set(self.enabled):
            from hfmodem.shrike.timing import ptt_lead_warning
            if warning := ptt_lead_warning(self.audio.blocksize):
                print(warning, flush=True)
        if "pactor" in self.enabled and self._preflight is None:
            from hfmodem.shrike.timing import p1_settle_warning
            if warning := p1_settle_warning(self.cfg.rig.ptt.settle_s, self.cfg.settle_setting):
                print(warning, flush=True)
        for name in self.enabled:
            self._build_lane(name)
        if self.arbiter is not None:
            self.arbiter.active_protocols = lambda: tuple(
                name for name, lane in self.lanes.items() if getattr(lane, "active", False))
        return self.lanes

    def _build_lane(self, name):
        link = lane_type(name)(self)
        self.lanes = {**self.lanes, name: link}
        self.audio.subscribe(link.lane)
        # Session owners begin before external hosts can admit commands.
        if hasattr(link, "start"):
            link.start()

    def add_lane(self, name):
        """Start a chat's `name` lane on a running station, and its host where it has one."""
        from hfmodem.station import hosts
        protocol = chat_protocol(self.cfg, name)
        lane_type(name).validate_options(protocol.options)
        self.cfg = replace(self.cfg, protocols={**self.cfg.protocols, name: protocol})
        if self.arbiter is not None:
            self.arbiter.disabled.discard(name)
        try:
            self._build_lane(name)
            if protocol.host:
                failed = []
                hosts.build(replace(self.cfg, protocols={name: protocol}), station=self, failed=failed, retain=self.hosts)
                if failed:
                    raise RuntimeError(failed[0]['why'])
        except Exception:
            self.drop_lane(name)
            raise

    def drop_lane(self, name):
        """End `name`'s lane with its host, threads and processes, while the others carry on."""
        from hfmodem.station import hosts
        self.cfg = replace(self.cfg, protocols={
            **self.cfg.protocols, name: replace(self.cfg.protocols[name], enabled=False)})
        with self._polling:
            lane = self.lanes.get(name)
            self.lanes = {other: link for other, link in self.lanes.items() if other != name}
        if lane is None:
            return
        self.audio.drop_lane(lane.lane)
        try:
            if (served := self.hosts.pop(name, None)) is not None:
                hosts.stop_all({name: served})
        finally:
            try:
                if hasattr(lane, "stop"):
                    lane.stop()
            finally:
                if hasattr(lane, "release_dial_pin"):
                    lane.release_dial_pin()

    def _unavailable(self):
        return [{"name": name, "why": "served from cutover " +
                 {"ardop": "6.4", "vara": "6.5"}.get(name, "6.7")}
                for name, protocol in self.cfg.protocols.items()
                if protocol.enabled and name not in self.enabled]

    @property
    def enabled(self) -> list[str]:
        return [name for name, p in self.cfg.protocols.items() if p.enabled and lane_type(name) is not None]

    def describe(self) -> str:
        cfg = self.cfg
        lines = [
            f"station   {cfg.station.mycall or '(no callsign)'} "
            f"[{cfg.control.value} control, {cfg.profile.name}]",
            f"transmit  {'enabled' if cfg.station.transmit else 'DISABLED'}",
            f"protocols {', '.join(self.enabled) or '(none)'}",
        ]
        if self.cw_identity is not None:
            lines.append(f"CW ID     {self.cw_identity.cw_call} ({self.cw_identity.source})")
        if self.replay is not None:
            lines.append(f"audio     replay {self.replay_path or '(samples)'}, "
                         f"{len(self.replay) / CARD_RATE_HZ:.1f} s")
        elif self.audio is not None:
            provenance = ("nominal " if getattr(self.audio, "lat_provenance", "measured")
                          == "nominal" else "")
            lines.append(f"audio     card, {provenance}offset {self.audio.lat} samples")
        if cfg.listens and cfg.control is regulatory.Control.AUTOMATIC:
            lines.append("NOTE      this station answers unattended; the selected emission "
                         "profile uses automatic control")
        return "\n".join(lines)

    # -- run ---------------------------------------------------------------

    @property
    def transitioning(self):
        return self._lifecycle.locked()

    def snapshot(self):
        rig = self.rig
        return {
            **self.sessions.snapshot(),
            "service": {"state": self.state, "ready": self.is_ready,
                        "readiness_scope": "station" if self.replay is None else "replay/development",
                        "failed": list(self.failed), "reason": self.reason,
                        "claim_holder": self._claim_holder(), "lent": self._resume is not None},
            "radio": self.radio(),
            "station": {"mycall": self.cfg.station.mycall,
                        "transmit": self.cfg.station.transmit,
                        "station_file": self.station_file},
            "rig": {"source": "poisoned" if rig and rig.retired else
                               "virtual" if isinstance(rig, VirtualRig) else
                               "cat" if rig is not None else "none",
                    "retired": bool(rig and rig.retired),
                    "retired_why": rig.retired_why if rig else "",
                    "released_low": getattr(rig, "released_low", None),
                    "panic_confirmed": getattr(rig, "_panic_confirmed", None)},
        }

    def _claim_holder(self):
        try:
            return claim.claim_path().read_text()[:16384].strip() or None
        except OSError:
            return None

    def look_for_holder(self):
        """Read who has the radio, for `radio()`; it can start a process, so no lock may be held."""
        self._holder = claim.current_holder(self._holder)
        return self.radio()

    def radio(self):
        """The session that has the radio as last read, or None."""
        holder = self._holder
        if holder is None:
            return None
        return {"pid": holder.pid, "kind": holder.kind, "operation": holder.operation,
                "here": holder.pid == os.getpid()}

    def _state(self, state, reason=""):
        from hfmodem.station.wire import SERVICE_STATES
        if state not in SERVICE_STATES:
            raise ValueError(state)
        with self.sessions.lock, (self.service.events.condition
                                 if self.service is not None else nullcontext()):
            self.state, self.reason = state, reason
            if state not in ("owning", "owning-receive"):
                self.is_ready = False
            if self.service is not None:
                self.sessions._changed()

    def own(self, *, receive=False, measure=True, stops=None):
        """Take the radio. Without ``measure`` nothing keys: no line proof and no preflight.

        ``stops`` is the count when this was asked for, if that was before now.
        """
        stops = self.stops if stops is None else stops
        # Gate live admission before claims, device opens or host readiness.
        # Recording-backed development sessions keep their explicit replay scope.
        if self.replay is None and recording(self.cfg.audio) is None:
            from hfmodem.core.native_capabilities import require_station
            require_station()
        if type(receive) is not bool:
            raise ValueError("receive must be boolean")
        if self._stop.is_set():
            raise RuntimeError("shutting-down")
        # Cleared before the lifecycle is taken, so a STOP after it is kept.
        # Shutdown sets _stop before _own_cancel, so a clear that undid its
        # cancel is seen once the lifecycle is held.
        self._own_cancel.clear()
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("transitioning")
        try:
            if self._stop.is_set():
                raise RuntimeError("shutting-down")
            if stops != self.stops:
                raise RigError(STOPPED)
            receive = receive or quiet.on() or not self.cfg.station.transmit
            if self.state in ("owning", "owning-receive"):
                if receive != self.receive:
                    raise RigError("release before changing ownership mode")
                return {"state": self.state}
            if self.state != "observing":
                raise RigError(f"cannot own while {self.state}")
            self.receive = receive
            self.is_ready = False
            self._owning = True
            self.failed = self._unavailable()
            deadline = Timer(40, self.fatal_shutdown,
                             args=("own exceeded its 40 s admission budget",))
            deadline.daemon = True
            deadline.start()
            try:
                if self.replay is None:
                    self.replay_path = recording(self.cfg.audio)
                    if self.replay_path is not None:
                        self.replay = _read_replay(self.replay_path)
                if self.replay is None:
                    self._take_claim(receive)
                prove = measure and self.ownership_preflight and not receive
                measure = prove and self.replay is None
                self._preflight = None
                reference = self.preflight_reference() if measure else None
                self._check_own_cancelled()
                self.open_audio()
                self._check_own_cancelled()
                self.open_rig(prove_ptt=prove)
                self._check_own_cancelled()
                if measure:
                    self.preflight_measure(reference)
                self._check_own_cancelled()
                self.build_arbiter()
                from hfmodem.station import receiver, reconnect
                self.rx_width = receiver.attach_width(self)
                self._receiver = receiver.attach(self)
                self.reconnect = reconnect.attach(self)
                if self._stop.is_set():
                    raise RigError("shutdown requested")
                self.build_lanes()
                self._check_own_cancelled()
                from hfmodem.station import hosts
                self.hosts = hosts.build(self.cfg, station=self, failed=self.failed,
                                         retain=self.hosts)
                if self.replay is None:
                    self.audio.freeze()
                self._check_own_cancelled()
                self._poll_stop.clear()
                self._poll_thread = threading.Thread(target=self._poll, name="station-lanes", daemon=True)
                self._last_inode_check = time.monotonic()
                with self._stop_lock:
                    if stops != self.stops:
                        raise RigError(STOPPED)
                    self._owning = False
                    self._state("owning-receive" if receive else "owning")
                self._poll_thread.start()
                self.is_ready = not self.failed and self.state != "failed" and self.replay is None
                self.sessions.admit()
                self._resume = None
                if self._admission is not None:
                    self._admission.opened()
                return {"state": self.state, "ready": self.is_ready,
                        "readiness_scope": "station" if self.replay is None else "replay/development"}
            except BaseException as exc:
                deadline.cancel()
                deadline.join()
                self._teardown(reason=str(exc))
                raise
            finally:
                if self._admission is not None:
                    self._admission.failed()
                    self._admission = None
                self._owning = False
                self._own_cancel.clear()
                deadline.cancel()
                deadline.join()
        finally:
            self._own_cancel.clear()
            self._lifecycle.release()

    def _take_claim(self, receive):
        if os.environ.get("RIG_CLAIMED"):
            received = claim.received(launch=True)
            self._admission = received if received.active else claim.inherited(received.claim, launch=True)
            self.claim = self._admission.claim
            self._claim_inherited = True
        else:
            cfg = self.cfg
            self._claim_inherited = False
            self.claim = claim.acquire("station", "receive" if receive else "own",
                devices=claim.Devices(cat_port=cfg.resolved_profile.get("cat_port"),
                    ptt_port=cfg.rig.ptt.port if not receive and cfg.rig.ptt.backend == "rts" else None,
                    capture=cfg.audio.input, playback=cfg.audio.output if not receive else None,
                    cat=cat_backend(cfg.rig.cat)))

    def _check_own_cancelled(self):
        if self._own_cancel.is_set() or self._stop.is_set():
            raise RigError(STOPPED)

    def stop_transmit(self):
        arbiter = self.arbiter
        if self._owning or self.transitioning:
            self._own_cancel.set()
        if self._owning:
            # HTTP only records cancellation; the owning thread unkeys normally.
            return
        if arbiter is not None:
            arbiter.stop(None)

    def borrow(self, hand_on=lambda found, stopped: False, *, found=None):
        """Put the dial, mode and power back as they are now, or as `found`, before the radio is let go.

        `hand_on(found, stopped)` is called first, with the radio unkeyed: true leaves the radio to
        whoever is next. A second stop signal cuts the putting back short."""
        if self.rig is not None:
            self.found = found or borrowed.take(self.rig, self.cfg)
            self.hand_on = hand_on

    def _put_back(self, trouble):
        found, self.found = self.found, None
        if found is None:
            return
        kept = self.hand_on(found, bool(trouble or self._signals))
        if trouble:
            print(f"  !! RADIO NOT RESTORED: it was found on {found} ({trouble})", flush=True)
        elif not kept:
            cut = self._cut = threading.Event()
            if self._signals > 1:
                cut.set()
            try:
                borrowed.put_back(self.rig, self.cfg, found, cut=cut)
            finally:
                self._cut = None
                self.interrupted = cut.is_set()

    def off_air(self):
        """Unkey now, and key nothing more, not even an identification."""
        self.closing_cwid = False
        if self.arbiter is not None:
            try:
                self.arbiter.close()
            except LeaseTimeout as exc:
                print(f"station stop: {exc}", file=sys.stderr)

    def release(self, *, reason="", resume_after=None, stops=None):
        """Let go of the radio, for good or until the process ``resume_after`` names has ended."""
        stops = self.stops if stops is None else stops
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("transitioning")
        try:
            if resume_after and stops != self.stops:
                raise RigError(LENT_STOPPED)
            resume = self._resume
            if self.state in ("owning", "owning-receive"):
                resume = self.receive
            elif resume is not None:
                resume = resume[-1]
            result = self._release(reason)
            with self._stop_lock:
                if resume_after and stops != self.stops:
                    self._resume = None
                    raise RigError(LENT_STOPPED)
                if resume_after:
                    claim.pardon(resume_after["pid"])  # A STOP refuses the loan it met, not the next.
                self._resume = ((resume_after["pid"], resume_after["started"], resume)
                                if resume_after and resume is not None else None)
            return result
        finally:
            self._own_cancel.clear()
            self._lifecycle.release()

    def _release(self, reason):
        if (self.state == "observing" and not (self.audio or self.rig or self.lanes or self.hosts)
                and all(s['state'] == 'ended' for s in self.sessions.snapshot()['sessions'])):
            return {"state": self.state}
        warning_start = len(self.sessions.warnings)
        self._teardown(reason=reason)
        if self.state == "failed":
            raise RigError(self.reason)
        return {"state": self.state, "warnings": self.sessions.warnings[warning_start:]}

    def _teardown(self, *, reason=""):
        identify = self.closing_cwid and self.is_ready and not self.receive
        self.is_ready = False
        with self.sessions.lock:
            self.sessions.accepting = False
        self._state("releasing", reason)
        failures = []

        def close(name, fn, *, thread_report=True):
            try:
                result = fn()
                if thread_report and result is False:
                    raise LeaseTimeout(name)
            except BaseException as exc:
                failures.append(f"{name}: {exc}")

        # Rollback must not panic an already-cancelled ownership a second time.
        self._owning = False
        close("STOP", self.stop_transmit)
        if self.reconnect is not None:
            close("USB watch", self.reconnect.stop)
            self.reconnect = None
        self.sessions.suspend(persist=False)
        self._poll_stop.set()
        from hfmodem.station import hosts
        close("hosts", lambda: hosts.stop_all(self.hosts))
        if self._poll_thread is not None:
            limit = self.cfg.rig.max_key_s + self.cfg.rig.ptt.settle_s + 5
            if not join(self._poll_thread, time.monotonic() + limit):
                failures.append("station-lanes")
        for name, lane in self.lanes.items():
            if hasattr(lane, "stop"):
                close(name, lane.stop)
            if hasattr(lane, "release_dial_pin"):
                close(f"{name} dial pin", lane.release_dial_pin)
        errand = getattr(self.arbiter, "_errand", None)
        if identify and errand is not None and not join(
                errand, time.monotonic() + self.cfg.rig.max_key_s + self.cfg.rig.ptt.settle_s + 5):
            failures.append("ID errand")
        if identify and not failures:
            close("closing CW ID", self._closing_id)
        if self.arbiter is not None:
            close("arbiter", lambda: self.arbiter.close(
                timeout=self.cfg.rig.max_key_s + self.cfg.rig.ptt.settle_s + 5))
        if self.rx_width is not None:
            close("RX width", self.rx_width.restore)
            self.rx_width = None
        if self._receiver is not None and not failures:
            close("RF gain", self._receiver.close)
        self._receiver = None
        close("radio settings", lambda: self._put_back("; ".join(failures)))
        line = self._line or getattr(self.rig, "ptt", None)
        if self.rig is not None:
            close("rig", self.rig.close, thread_report=False)
        else:
            if line is not None:
                close("line", line.release)
            if self._driver is not None:
                close("CAT", self._driver.close)
        if self._rigctld is not None:
            close("rigctld", self._end_rigctld)
        if failures and self.rig is not None:
            if line is not None and getattr(line, "released_low", None) is not True:
                worker = threading.Thread(target=lambda: close("line", line.release),
                                          name="station-line-close", daemon=True)
                worker.start()
                if not sleep_until(lambda: not worker.is_alive(), time.monotonic() + .25):
                    failures.append("keying line still closing")
            driver = self._driver or getattr(self.rig, "cat", None)
            if driver is not None:
                close("CAT", driver.close)
        if self.audio is not None:
            close("audio", self.audio.close)
            trace = getattr(self.audio, "trace", None)
            if trace is not None and self.capture is not None:
                trace.unwatch_gc()
                trace.unwatch_stalls()
                close("callback trace", lambda: trace.save(self.capture.directory / "callback-trace.npz"),
                      thread_report=False)
        if self.capture is not None:
            if self.details or self.slot_times:
                def save_log():
                    directory = self.capture.directory
                    directory.mkdir(parents=True, exist_ok=True)
                    lines = (self.details or []) + self.slot_times
                    (directory / "station.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

                close("station log", save_log)
                self.slot_times.clear()
            close("capture", self.capture.close)
            self.capture = None
        self.sessions.persist_stopping()
        if failures:
            why = "; ".join(failures)
            self._state("failed", why)
            print(why, file=sys.stderr)
            self.fatal_shutdown(why)
            raise LeaseTimeout(why)
        # After the devices close and any fatal escalation: a stalled transcript
        # must hold neither the rig open nor the deadman back.
        self._report_advisories()
        if (line is not None and not getattr(line, "asynchronous", False)
                and getattr(line, "released_low", None) is not True):
            self.sessions.finish_all(outcome="unconfirmed", returncode=1,
                                     verdict={"line": "unconfirmed"}, hand_stopped=True)
            self._state("failed", "keying line unconfirmed at close")
            return
        self.sessions.finish_all(outcome="stopped", hand_stopped=True,
                                 verdict={"line": ("RF unknown" if getattr(line, "asynchronous", False)
                                                    else "down" if line is not None else None),
                                          "reason": reason})
        if self.claim is not None:
            (claim.close if self._claim_inherited else claim.release)(self.claim)
            self.claim = None
        self.audio = self.rig = self.arbiter = self._line = self._driver = None
        self.lanes, self.hosts = {}, {}
        self._poll_thread = None
        self._state("observing", reason)

    def operator_stop(self):
        """End any transmission, and any taking of the radio asked for before now.

        Returns the loan this ended, whose borrower may not have claimed the rig yet.
        """
        with self._stop_lock:
            self.stops += 1
            loan, self._resume = self._resume, None
        self.stop_transmit()
        return loan

    def take_back(self):
        """Resume the ownership lent to a session, once that session has ended.

        The line was proved and the audio measured when this process first took the
        radio, so taking it back does not key.
        """
        self._resume_at = time.monotonic() + RESUME_POLL_S
        with self._stop_lock:
            loan, stops = self._resume, self.stops
        if loan is None:
            return
        pid, started, receive = loan
        try:
            if (not claim._exited(pid) and claim.process_matches(pid, started)
                    or claim.current_holder() is not None):
                return
            self.own(receive=receive, measure=False, stops=stops)
        except claim.ClaimError:
            return  # Another session was quicker, or one is still closing.
        except Exception as exc:
            if stops == self.stops:
                self.sessions.warning(f"the radio was not taken back: {exc}")
        with self._stop_lock:
            if self._resume is loan:
                self._resume = None

    def check_claim(self, *, now=None):
        now = time.monotonic() if now is None else now
        if (self.claim is None or self.state == "failed" or self.transitioning
                or now - self._last_inode_check < 60):
            return
        self._last_inode_check = now
        try:
            claim.check_inode(self.claim)
        except claim.ClaimError as exc:
            try:
                self.release(reason=str(exc))
            except RuntimeError as race:
                if str(race) != "transitioning":
                    raise
                self._last_inode_check = now - 60
            except RigError:
                pass

    def _poll(self):
        done, dial = threading.Event(), None
        try:
            self.audio.breathe()
            if (getattr(self.rig, "asynchronous", False)
                    or self.overheard is not None and self.replay is None
                    or self._receiver is not None or self.rx_width is not None or self._automatic_drive()):
                dial = threading.Thread(target=self._refresh_idle_dial, args=(done,),
                                        name="station-dial", daemon=True)
                dial.start()
            while not self._poll_stop.is_set():
                self._tick()
                if (self.rig is not None and self.rig.retired
                        and getattr(self.rig, "_panic_confirmed", None) is False
                        and self.state != "failed"):
                    self.is_ready = False
                    self._state("failed", self.rig.retired_why)
                if self.replay is not None and self.replay_exhausted():
                    self._stop.set()
                    return
        except BaseException as exc:
            self._poll_failed(exc)
        finally:
            done.set()
            if dial is not None:
                dial.join()

    def _automatic_drive(self):
        return (self.arbiter is not None and self.replay is None and self.cfg.automatic_drive and not self.level_held
                and not quiet.on())

    def _refresh_drive(self):
        from hfmodem.core.volume import output_db
        arbiter = self.arbiter
        if arbiter.contact is not None:
            return
        db = output_db(self.cfg.audio.output)
        drive, self._drive_notice = self.cfg.monitored_drive(
            getattr(self, "_drive_notice", None), volume_db=db)
        if db is not None and drive != arbiter.drive and self._idle():
            arbiter.set_idle_drive(drive)

    def _refresh_idle_dial(self, done):
        # Its own thread because rigctld can take a CAT deadline to answer, and
        # the lanes it would stall back up into the receivers. The key path never
        # waits on this read: the rig keys through a CAT hold it only tries.
        try:
            next_volume = time.monotonic() + 3
            while not done.wait(.1):
                if self._receiver is not None:
                    self._receiver.poll()
                    if not self._receiver.safe():
                        continue
                if self._idle():
                    if self.rx_width is not None and self.rx_width.pending:
                        self.rx_width.restore()
                    if time.monotonic() >= next_volume and self._automatic_drive():
                        self._refresh_drive()
                        next_volume = time.monotonic() + 3
                        continue
                    if self.rig is not None:
                        self.rig.refresh_idle_dial()
                    if self.overheard is not None:
                        self._place_overheard()
        except BaseException as exc:
            self._poll_failed(exc)

    def _idle(self):
        """Nothing keyed, held for a key or a tune, or in contact, and the station is not closing."""
        arbiter = self.arbiter
        return (not self._stop.is_set() and not self._poll_stop.is_set()
                and not any(lane.active for lane in self.lanes.values())
                and (arbiter is None or arbiter.idle))

    def _place_overheard(self):
        """Give what was overheard the dial.

        A radio keyed over a line is asked for it soon after a signal, with nothing held
        that a key could wait for, and at most every `DIAL_EVERY_S`."""
        rig, now = self.rig, time.monotonic()
        if rig is None:
            if self.cfg.rig.cat != 'none':
                return      # the station has let go of its radio
            configured = self.cfg.rig.dial_hz
            known = 1_000_000 <= configured <= 60_000_000
            if not self._dial_said:
                self._dial_said = True
                print(f'PSKReporter: the radio has no CAT, so reports carry the configured dial, {configured / 1e3:g} kHz'
                      if known else 'PSKReporter: nothing is reported, because the radio has no CAT and '
                                    '[rig] centre_hz is not set', flush=True)
            if known:
                self.overheard.read(time.time(), configured)
            return
        if self.overheard.held and not rig.asynchronous and now - self._dial_asked >= self.DIAL_EVERY_S:
            self._dial_asked = now
            try:
                rig.dial_aside()
            except RigError:
                return
            if not self._idle():
                return
        if (read := rig.dial_read) is not None:
            age, hz = read
            self.overheard.read(time.time() - age, hz)

    def _poll_failed(self, exc):
        print(f"station failed: {exc}", file=sys.stderr, flush=True)
        self._state("failed", str(exc))
        self.stop_transmit()
        for lane in self.lanes.values():
            if hasattr(lane, "release_dial_pin"):
                lane.release_dial_pin()
        self._stop.set()

    def _main_work(self, fn):
        result, errors = [], []

        def work():
            try:
                result.append(fn())
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=work, name="station-lifecycle", daemon=True)
        thread.start()
        while True:
            self._handle_signals()
            if not thread.is_alive() and self._panic_thread is None:
                break
            if thread.is_alive():
                thread.join(.02)
            else:
                time.sleep(.02)
        if errors:
            raise errors[0]
        return result[0]

    def _start(self):
        return self.own()

    def run(self, *, on_ready=None, detach=False, preflight=False) -> int:
        self._install_signals()
        self._report_unsealed()
        try:
            if not detach and (any(p.enabled for p in self.cfg.protocols.values()) or preflight):
                self._main_work(self._start)
            elif not detach and (self.replay is not None or recording(self.cfg.audio) is not None):
                print("no protocols enabled", file=sys.stderr)
                return 2
            if on_ready is not None:
                self._main_work(lambda: on_ready(self))
            if preflight:
                return 0
            while True:
                self._handle_signals()
                if self._panic_thread is not None:
                    time.sleep(.02)
                    continue
                if self._stop.wait(.02):
                    break
                if (self._resume is not None and self.state == "observing"
                        and not self.transitioning and time.monotonic() >= self._resume_at):
                    self._main_work(self.take_back)
                if (self.claim is not None and self.state != "failed"
                        and not self.transitioning
                        and time.monotonic() - self._last_inode_check >= 60):
                    self._main_work(self.check_claim)
        finally:
            self._poll_stop.set()
            try:
                self._main_work(self.shutdown)
            finally:
                if self.service is not None:
                    try:
                        self._main_work(self.service.close)
                    except LeaseTimeout as exc:
                        self.fatal_shutdown(str(exc))
                        raise
        return 128 + self._signal_number if self._signal_number else 0

    def _report_unsealed(self):
        from hfmodem.station.capture import unsealed
        for message in unsealed(self.recording_root):
            print(message, file=sys.stderr)
            self.sessions.warning(message)

    def replay_exhausted(self) -> bool:
        if not getattr(self.audio, "exhausted", lambda: False)():
            return False
        # The audio finishes a burst before the arbiter accounts for it.
        if self.arbiter is None:
            return True
        with self.arbiter.try_hold() as idle:
            return idle

    def _identify_if_due(self) -> None:
        """Send the station's ID when due so live traffic can resume.

        During a contact the station leaves the gaps between bursts to the peer.
        """
        arb = self.arbiter
        if (self._stop.is_set() or arb is None or arb.identity is None
                or getattr(getattr(self, 'reconnect', None), 'away', False)):
            return
        if not arb.identity.due:
            # A release can fall in the gap between two retries.
            if (channel := getattr(arb, 'id_channel', None)) is not None:
                channel.last_heard()
            return
        at, hold = None, arb.identity.hold
        try:
            if hold is not None:
                if self._held_dial[0] is not hold:
                    # Before the submit margin: a CAT round trip inside it
                    # would make the placed ID late to its slot.
                    self._held_dial = (hold, self.rig.dial())
                # Submitting takes the transmitter at once and holds it until
                # the key, so a placed ID is submitted only just before it.
                submit_from, at = hold.place()
                if self.audio.samples < submit_from:
                    return
                emission = self._ident_emission(self._held_dial[1])
            else:
                # A refused attempt must cost the lanes no CAT round trip, so the
                # dial is read on the errand, once the ID is admitted.
                emission = functools.partial(self._ident_emission, None)
        except Exception as exc:            # noqa: BLE001
            print(f"identification failed: {exc}", file=sys.stderr)
            return

        def done(failure):
            if failure is None:
                self._ident_sent()
                return
            if isinstance(failure, MissedIndex) and hold is not None:
                hold.missed(failure)
                print(f"identification missed its slot: {failure}", file=sys.stderr)
            else:
                print(f"identification failed: {failure}", file=sys.stderr)
            self.transmissions.append(dict(label=identification.id_label(arb.identity.mycall),
                                           outcome='error', reason=str(failure)))
        # The arbiter's errand holds its own thread through the keyed ID, so the
        # lanes go on feeding every receiver, and it takes one ID at a time.
        arb.identify_if_free(emission, at=at, done=done)

    def _ident_emission(self, dial):
        from hfmodem.core import cwid
        from hfmodem.core.regulatory import centred
        return centred(self.rig.dial() if dial is None else dial, cwid.BANDWIDTH_HZ,
                       centre_hz=self.arbiter.identity.tone_hz, power_w=self.cfg.declared_power_w)

    def identify(self, *, at=None, dial=None):
        if self.arbiter is not None and self.arbiter.identity is not None:
            self.arbiter.identify(self._ident_emission(dial), at=at)
            self._ident_sent()

    def _closing_id(self):
        if (self.closing_lane in ('ohf2800', 'modem73') and self.arbiter is not None
                and self.arbiter.identity is not None and not self.arbiter.identity.unnamed):
            return
        hold = self.arbiter.closing_hold() if self.arbiter is not None else None
        until = time.monotonic() + identification.IDENT_WAIT_S + self.cfg.rig.max_key_s
        while hold is not None and self.closing_cwid and self.audio.samples < hold.place()[0]:
            if time.monotonic() > until:
                break
            time.sleep(.05)
        if not self.closing_cwid:
            return
        try:
            self.identify()
        except (Refused, RigError, BurstInvalidated):
            # `off_air` takes back the ID it cut short.
            if self.closing_cwid:
                raise

    def _ident_sent(self):
        self._ident_seq += 1
        # A sent ID means containment read the line back low; a CAT rig's unkey is not read back.
        confirmed = None if getattr(self.rig, "asynchronous", False) else True
        self._ident_events.record('completed', self._ident_seq, outcome='sent',
                                  call=self.arbiter.identity.mycall, unkey_confirmed=confirmed)
        self.transmissions.append(dict(label=identification.id_label(self.arbiter.identity.mycall),
                                       outcome='sent' if confirmed else 'unconfirmed'))
        self._report_advisories()   # its PTT ON and OFF ahead of its record
        for line in self._ident_events.lines():
            print(line, flush=True) if self.details is None else self.details.append(line)

    def _report_advisories(self) -> None:
        try:
            for advisories in (getattr(self.rig, "advisories", None), getattr(self.audio, "notices", None)):
                while advisories:
                    try:
                        line = advisories.popleft()
                    except IndexError:
                        break       # the lanes and the ID errand both report
                    if advisories is getattr(self.audio, "notices", None) and self.details is not None:
                        self.details.append(line)
                    else:
                        print(line, flush=True)
        except OSError:
            pass    # an advisory line the transcript cannot take never stops the station

    def _tick(self) -> None:
        if self._stop.is_set():
            if self.closing_lane is None or self.replay is None:
                self._poll_stop.wait(0.05)
            else:
                self.audio.pump(32)
            if self.closing_lane is not None:
                self.lanes[self.closing_lane].poll()
            return
        held = _Held(time.monotonic())
        self._identify_if_due()
        held.mark("identification")
        self._report_advisories()
        events = getattr(getattr(self, 'service', None), 'events', None)
        self.diagnostics.drain(arbiter=self.arbiter, rig=self.rig,
                               publish=events.publish if events is not None else None)
        held.mark("diagnostics")
        if self._stop.is_set():
            return
        if self.replay is not None and not getattr(self.audio, "realtime", False):
            self.audio.pump(32)
            held.mark("replay pump")
        else:
            if self.replay is None or not self.audio.pump(16, catch_up=True):
                self._poll_stop.wait(0.05)
            held.mark("wait")
        if self.capture is not None:
            self.capture.drain()
            held.mark("capture drain")
        with self._polling:
            # A lane with a link or its setup up reads first: its answers are
            # timed against the audio, and the other lanes' reading can wait.
            for name, lane in sorted(self.lanes.items(),
                                     key=lambda item: not getattr(item[1], "active", False)):
                if self._stop.is_set():
                    break
                poll = getattr(lane, "poll", None)
                if poll is not None:
                    sync_pin = getattr(lane, "sync_dial_pin", None)
                    if sync_pin is not None:
                        sync_pin()
                    poll()
                    if sync_pin is not None:
                        sync_pin()
                    held.mark(f"{name} lane")
        contact = getattr(self.lanes.get("pactor"), "active", False)
        if contact:
            # One line a second at most: a contact can hold every tick.
            if held.report(getattr(self.audio, "trace", None), CONTACT_HELD_S,
                           quiet_until=self._contact_held_said + 1):
                self._contact_held_said = held.last
        else:
            held.report(getattr(self.audio, "trace", None))

    def _signal(self, signum, frame):
        # The arm's explicit stop request may duplicate a terminal interrupt.
        if self.graceful_signals and signum == getattr(signal, 'SIGUSR1', None) and self._signals:
            return
        # A launcher passes on the second Ctrl-C, which the terminal gave the station as well.
        now = time.monotonic()
        if self.graceful_signals and self._signals == 2 and now < self._second_at + COPY_S:
            return
        self._signal_number, self._second_at = signum, now
        self._signals += 1
        if self.graceful_close is not None:
            self.graceful_close.request()

    def _handle_signals(self):
        if self._signals == self._signal_seen:
            return
        first = not self._signal_seen
        self._signal_seen = self._signals
        if self._fatal_reason is not None and not self._fatal_entered:
            self.fatal_shutdown(self._fatal_reason)
        if self._panic_thread is not None:
            confirmed = (self._fatal_confirmed if self._fatal_entered
                         else getattr(self.rig, "_panic_confirmed", None))
            asked_again(confirmed, b"!! asked again during a panic: unkey unconfirmed\n")
        if (first and self._signals == 1 and self.graceful_signals and self._fatal_reason is None
                and self._signal_number in (signal.SIGINT, signal.SIGTERM,
                                            getattr(signal, 'SIGHUP', None),
                                            getattr(signal, 'SIGUSR1', None))):
            self._stop.set()
            self._own_cancel.set()
            if self.graceful_close is not None:
                self.graceful_close.notice()
            if self.stop_unkeys:
                threading.Thread(target=self.off_air, name="station-off-air", daemon=True).start()
            return
        if (cut := self._cut) is not None and self._fatal_reason is None:
            cut.set()
            return
        if self.rig is not None:
            arm_deadman()
            self._panic_thread = threading.Thread(target=self.rig.panic,
                                                 name="station-panic", daemon=True)
            self._panic_thread.start()
        else:
            self._stop.set()
            self._own_cancel.set()
            if first:
                arm_deadman(5.0)

    def _install_signals(self):
        for sig in FATAL_SIGNALS:
            signal.signal(sig, self._signal)
        if self.graceful_signals and hasattr(signal, 'SIGUSR1'):
            signal.signal(signal.SIGUSR1, self._signal)

    def fatal_shutdown(self, why):
        """Bounded process termination; unkey confirmation remains an observation.

        Without the Windows AMD64 backstop, the timer needs interpreter execution.
        A worker hands off through the station's signal path without a new thread.
        """
        self._fatal_reason = why
        # Nothing before the deadman is armed may depend on config the caller may lack.
        deadman_message = (b"fatal_shutdown confirmed=false reason=deadman budget exhausted; OFF unavailable\n"
                           if getattr(getattr(self, "rig", None), "asynchronous", False) else
                           b"fatal_shutdown confirmed=false reason=deadman budget exhausted\n")
        if threading.current_thread() is not threading.main_thread():
            if os.name == "nt":
                arm_deadman(5.0, message=deadman_message)
                if callable(signal.getsignal(signal.SIGTERM)):
                    signal.raise_signal(signal.SIGTERM)
                windeadman.drop_lines()
            else:
                posix.set_itimer(5.0)
                os.kill(os.getpid(), signal.SIGTERM)
            while True:
                time.sleep(0.1)
        if self._fatal_entered:
            try:
                fatal_write(b"fatal_shutdown confirmed=false reason=reentered fatal shutdown\n")
            finally:
                os._exit(1)
        self._fatal_entered = True
        arm_deadman(5.0, message=deadman_message)
        self._panic_thread = threading.Thread(target=self._finish_fatal, args=(why,),
                                             name="station-fatal", daemon=True)
        self._panic_thread.start()
        while True:
            self._handle_signals()
            time.sleep(.02)

    def _finish_fatal(self, why):
        confirmed = False
        recovery = None
        # The open driver declares its keying route; config a caller may not have
        # built is never read on the fatal path.
        cat_ptt = getattr(getattr(self, "_driver", None), "ptt_backend", None) == "cat"
        try:
            if cat_ptt:
                self._stop.set()
                self._poll_stop.set()
                self._own_cancel.set()
                self.sessions.accepting = False
                if self.audio is not None:
                    cancel = threading.Thread(target=self.audio.cancel_burst,
                                              name='fatal-audio-stop', daemon=True)
                    cancel.start()
                    sleep_until(lambda: not cancel.is_alive(), time.monotonic() + .05)
                if (getattr(self.rig, "asynchronous", False)
                        and not getattr(self._driver, "failure", None)):
                    self.rig._retire(why)
                    self.rig.panic_unkey(why)
                    self._driver.close()
                    recovery = "bounded OFF accounting complete; RF unknown"
                else:
                    recovery = self._driver.fatal_cleanup()
            elif self.rig is not None:
                self.rig._fatal_handoff = True
                self.rig.panic_unkey(why)
                confirmed = getattr(self.rig, "_panic_confirmed", None) is True
        except BaseException as exc:
            confirmed = False
            if cat_ptt:
                recovery = f"OFF unavailable: {exc}"
        message = f"fatal_shutdown confirmed={str(confirmed).lower()} reason={why}"
        if recovery is not None:
            message += f" recovery={recovery} RF=unknown"
        # Both settled before the verdict is visible, so a second signal after it exits 1, never
        # asked_again's 0, and reports this verdict.
        rig_module._settled = (1, b"recording seal cut short\n")
        self._fatal_confirmed = confirmed
        try:
            fatal_write((message + "\n").encode())
            logger = logging.getLogger(__name__)
            record = logger.makeRecord(logger.name, logging.CRITICAL, __file__, 0,
                                       message, (), None)
            current = logger
            while current is not None:
                for handler in current.handlers:
                    if handler.lock.acquire(timeout=0.02):
                        try:
                            handler.emit(record)
                        finally:
                            handler.lock.release()
                current = current.parent if current.propagate else None
            for link in self.lanes.values():
                if hasattr(link, "flush_events"):
                    link.flush_events(timeout=0.02)
        except BaseException:
            pass
        try:
            seal_recordings(f"fatal: {why}")
        finally:
            os._exit(1)

    def shutdown(self):
        self._stop.set()
        self._poll_stop.set()
        self._own_cancel.set()
        # An HTTP own may still be before open_rig. Let its cancellation unwind
        # under the signal deadman, and keep the lifecycle through release so a
        # queued own cannot start in between.
        with self._lifecycle:
            try:
                self._release("")
                self.bbs.close()
            except Exception as exc:
                self.fatal_shutdown(f"shutdown release failed: {exc}")
