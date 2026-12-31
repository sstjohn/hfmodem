# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Real-radio backend: key a rig and move audio between besra and a sound card.

  * **PTT on the keying line, CAT over a persistent hamlib `rigctl` connection.**
    With `line_ptt=True` and a `ptt_device`, `Rig` holds that serial port open for
    the session and keys it with one ioctl (`core.ptt.RtsPtt`), reading the line
    back both ways; `rigctl` is left to set frequency and mode, which it does
    before there is any RF about. That split is the answer to 2026-08-09, when
    rigctld stopped answering on the first key-down of a session on the air — see
    `core.ptt.drop_rts` for the incident: a transmit path that has to work while
    the antenna radiates must not travel the link that fails only then.

    Without `line_ptt` the rig can tune but cannot transmit. CAT commands use
    one persistent `rigctl`, directly or through `rigctld="host:port"`.
  * **`sounddevice` for TX playback and RX capture** at the card's 48 kHz,
    resampled to and from **ARDOP's 12 kHz, which is normative** — `core.resample`
    is the only rate conversion in besra and it happens at this edge only. The
    12 kHz core does not move; harmonising it to 48 kHz would break the
    cross-decode gate against the real ardopcf binary.

`RadioLink` binds all this to a `BesraModem` in place of the virtual air: the
modem renders a frame → key → play → unkey; between transmissions the capture
stream is decoded in a rolling window — no energy gate anywhere, see
`RollingDecoder` — and each frame is handed to the modem's session. Nothing here
runs without a radio, so `sounddevice` is imported lazily and every entry point
has a hardware-free dry path.
"""

from __future__ import annotations

import atexit
import logging
import os
import subprocess
import sys
import threading
import uuid
import time
from dataclasses import replace
from functools import cached_property
from pathlib import Path

from hfhost import executables
import numpy as np

log = logging.getLogger(__name__)

from .arq.modem import TransmissionRetired
from .arq.session import peer_quality
from .phy.demodulator import SAMPLE_RATE, Demodulator, RxFunnel, frame_span  # 12000
from ..core import audio_copy, band, keying, levels, rates
from ..core import busy as _busy  # noqa: F401  levels reads it during a call, too late to load it
from ..core.audio import play_drained, warm_output
from ..core.claim import ClaimError
from ..core.native import NativeChild
from ..core.occupied import FILTER_HZ
from ..core.keying import longest_burst_s
from ..core.ptt import Keyer
from ..core.resample import FirDecimator, from_card, to_card
from ..core.config import cat_line_argv, clamp_key_limits
from hfhost.waits import sleep_until

FS_RADIO = rates.CARD_RATE_HZ               # sound-card rate
MAX_KEY_S = 30.0                            # without a station file

#: ARDOP audio is centred at 1500 Hz, so on USB the RF centre = dial + 1500.
#: The dial convention itself is one fact for the whole station.
CENTRE_OFFSET_HZ = band.DIAL_OFFSET_HZ
center_to_dial = band.dial_hz


def find_rigctl(rigctl: str = "rigctl") -> Path:
    """Hamlib's `rigctl`, or a refusal naming what is missing and where we looked.

    A mirror of `shrike.ota.find_rigctl` rather than an import of it — protocols
    do not import each other (`tests/gates/test_import_direction.py`) — and the
    refusal lives at construction for the same reason as there: a bare "rigctl"
    handed to `Popen` fails as a raw FileNotFoundError from inside a keying path,
    with the audio device already open, and at the radio that reads as an audio
    fault.
    """
    if os.path.dirname(rigctl):
        exe = Path(rigctl).expanduser()
        runnable = (executables.executable_path(str(exe)) if sys.platform == 'win32'
                    else os.access(exe, os.X_OK))
        if not runnable:
            raise SystemExit(f"NOT KEYING: no executable rigctl at {exe} -- "
                             f"check the path that was named, or pass a bare "
                             f"'rigctl' and let PATH answer")
        return Path(runnable) if sys.platform == 'win32' else exe
    found = executables.executable_path(rigctl)
    if found is None:
        raise SystemExit(
            "NOT KEYING: hamlib's rigctl is not on PATH, and it is what tunes "
            "this rig.\n"
            f"  PATH: {os.environ.get('PATH', '')}\n"
            "  Install hamlib (`brew install hamlib`, or your package manager). "
            "For a build of your own, name its bin directory as HAMLIB_BIN and "
            "put its bin on PATH before starting hfmodem.\n"
            "  Check with: command -v rigctl rigctld")
    return Path(found)


class Rig:
    def __init__(self, model: int, serial: str, baud: int,
                 rigctl: str = "rigctl", rigctld: str | None = None,
                 settle: float = 0.0, ptt_device: str | None = None,
                 line_ptt: bool = False, descriptor=None) -> None:
        """`settle` is the pause between key-down and the first sample. It is a
        property of the radio, so it lives on the radio; `core.rigs.RIGS` holds the
        value and the reason each one is what it is, and `named` is the only thing
        that should set it. Zero is what a rig built from a raw model number gets,
        because nobody said."""
        # A bare command name resolves on PATH; pass a full path for a private
        # build. Either way `find_rigctl` refuses here, before any audio device
        # is open, when there is no rigctl to be had.
        self.rigctl = str(find_rigctl(rigctl))
        self.model, self.serial, self.baud = model, serial, baud
        self.settle = settle
        # A rigctld address (host:port) routes through the shared daemon (netrigctl,
        # model 2) instead of opening the CAT port directly — the station's rule, so
        # nothing contends for the port. rigctld itself is started by the operator
        # against the real rig; besra only ever talks to it.
        self.rigctld = rigctld
        self.ptt_device = ptt_device
        self.line_ptt = bool(line_ptt)
        #: Longest key-down, from the station file.
        cfg = keying.station()
        self.max_key_s = clamp_key_limits(cfg).rig.max_key_s if cfg else MAX_KEY_S
        self._keyer: Keyer | keying.CatKeyer | None = None
        if self.line_ptt:
            if not ptt_device:
                # Falling back to the daemon here would silently key over the
                # link RF disrupts.
                raise ValueError("line_ptt needs a ptt_device — the line to key")
            self._keyer = keying.keyer(ptt_device, log.info, log.error, claim_fd=descriptor,
                                       max_key_s=self.max_key_s, technique="ardop")
            self._keyer.arm()           # opens deasserted, announces the split
            if self._keyer.settled:
                self.settle = 0.0
        self.descriptor = descriptor
        self.retired = False
        self._stopped = False
        self._proc: NativeChild | subprocess.Popen | None = None
        self._sick = False
        self._lock = threading.Lock()
        self._down = threading.Event()  # Never respawn the CAT child during an unkey.
        atexit.register(self._atexit_unkey)

    @classmethod
    def named(cls, name: str, serial: str, **kw) -> "Rig":
        r = keying.profile(name)
        if "baud" not in r and not kw.get("rigctld"):
            raise ValueError(f"the {name} profile reaches its rig through rigctld; "
                             "name the daemon")
        return cls(r["model"], serial, r.get("baud", 0), settle=r["settle"], **kw)

    def _base(self) -> list[str]:
        if self.rigctld:
            return [self.rigctl, "-m", "2", "-r", self.rigctld]      # netrigctl -> daemon
        return [self.rigctl, "-m", str(self.model), "-r", self.serial, "-s", str(self.baud),
                "-P", "NONE", *cat_line_argv()]

    def _write(self, *a: str) -> bool:
        """One line to the persistent rigctl. True when the write was taken —
        which is evidence the command left here, not that a rig obeyed it —
        False on a refused admission, unresolved cleanup or failed write."""
        from ..core.native import spawn_native

        with self._lock:
            if self._down.is_set() or self._sick:
                return False
            for attempt in (1, 2):               # reopen once on a broken pipe
                proc = self._proc
                try:
                    alive = proc is not None and (
                        proc.poll() is None if self.rigctld else proc.alive())
                    if not alive:
                        self._kill()             # reap/close the previous child first
                        if self._down.is_set():  # see `_down`: nothing respawns
                            return False
                        if self.rigctld:
                            proc = subprocess.Popen(
                                self._base(), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, text=True, bufsize=1)
                        else:
                            proc = spawn_native(self._base(), claim_fd=self.descriptor, long_lived=True,
                                                device=self.serial)
                        self._proc = proc
                        if not self.rigctld:
                            # NativeChild has binary pipes. Discard both diagnostic
                            # streams, as DEVNULL did, without letting either fill.
                            def drain(stream):
                                try:
                                    while stream.read(4096):
                                        pass
                                except (ValueError, OSError):
                                    pass
                            for stream in (proc.stdout, proc.stderr):
                                threading.Thread(target=drain, args=(stream,), daemon=True).start()
                    if self._down.is_set():      # unkey may have overtaken the spawn
                        self._kill()
                        return False
                    line = " ".join(a) + "\n"
                    proc.stdin.write(line if self.rigctld else line.encode())
                    proc.stdin.flush()
                    return True
                except ClaimError as exc:
                    child = getattr(exc, "child", None)
                    if child is not None:
                        self._proc = child
                    self._sick = True
                    log.error("rigctl refused: %s", exc)
                    return False
                except (OSError, ValueError) as e:
                    # An EPIPE does not prove the child is gone. Retain its
                    # handle until checked termination permits a replacement.
                    try:
                        self._kill()
                    except ClaimError as exc:
                        log.error("rigctl refused: %s", exc)
                        return False
                    if attempt == 2:
                        log.error("rigctl %s failed: %s", " ".join(a), e)
        return False

    def set_freq(self, hz: int) -> None: self._write("F", str(int(hz)))
    def set_mode(self, mode: str, passband: int = FILTER_HZ) -> bool:
        return self._once("M", mode, str(int(passband))).returncode == 0

    def _once(self, *cmd: str) -> subprocess.CompletedProcess:
        """One rigctl invocation of its own, after the persistent child hands the
        port back. Direct CAT goes under the launch admission; the daemon's
        netrigctl opens no device."""
        from ..core.native import spawn_native

        with self._lock:
            self._kill()
        argv = self._base() + list(cmd)
        if self.rigctld:
            return subprocess.run(argv, capture_output=True, text=True, timeout=8)
        child = spawn_native(argv, claim_fd=self.descriptor)
        try:
            out, err = child._process.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            child._process.kill()
            child._process.communicate()
            raise
        return subprocess.CompletedProcess(argv, child._process.returncode,
                                           out.decode(errors="replace"),
                                           err.decode(errors="replace"))

    def qsy(self, hz: int) -> int | None:
        """Set the dial and read it back — one one-shot — or None when the rig
        will not say.

        The set and its readback travel in the same rigctl invocation: the
        persistent pipe's writes are asynchronous, so a set through it followed
        by a kill-and-read could overtake the set and verify nothing. Reads need
        exclusive access, so the persistent process is killed first, as
        `identify` does. Unlike the model — which netrigctl hides, so `identify`
        answers "?" through the daemon — the frequency read passes through to
        the rig, so None here means nobody is talking to the radio, not that
        the question cannot be asked.
        """
        try:
            r = self._once("F", str(int(hz)), "f")
        except (ClaimError, subprocess.TimeoutExpired) as exc:
            log.error("rigctl qsy refused: %s", exc)
            return None
        out = r.stdout.split()
        if r.returncode or not out or not out[-1].isdigit():
            return None
        audio_copy.dial_hz = int(out[-1])
        return audio_copy.dial_hz

    def get_mode(self):
        from ..core.dialcheck import rigctl_mode
        result = self._once("m")
        return rigctl_mode(result.stdout, result.returncode)

    def get_freq(self) -> int | None:
        try:
            r = self._once("f")
        except (ClaimError, subprocess.TimeoutExpired):
            return None
        out = r.stdout.split()
        return int(out[-1]) if not r.returncode and out and out[-1].isdigit() else None

    def ptt(self, on: bool) -> bool:
        # A retired rig refuses key-UP but never key-down: after a signal-time
        # unkey, a racing transmit thread must not put the line back up in the
        # window before the interpreter exits.
        if on and self.retired:
            log.warning("PTT up refused: rig retired")
            return False
        if self.line_ptt:
            return self._key_line(on)
        if on:
            log.error("PTT up refused: no keying line configured")
        return not on

    # -- the keying line ---------------------------------------------------

    def _key_line(self, on: bool) -> bool:
        """Key or unkey by ioctl; `LineKeyer` says what the line read back and
        deasserts on an unconfirmed key-up. What is ours is the retire: a
        transmitter nobody has confirmed is down is not one this rig may key
        again."""
        if self._keyer is None:                  # released; the port is closed
            if on:
                log.error("PTT up refused: the keying line has been handed back")
                return False
            return True                          # nothing is up to take down
        took = self._keyer.key(on)
        if self._keyer.must_retire:
            self.retire()
        return took

    def _release_line(self) -> None:
        keyer, self._keyer = self._keyer, None
        if keyer is not None:
            keyer.hand_back()

    def retire(self) -> None:
        """Nothing may key through this rig again; unkeys stay allowed."""
        self.retired = True

    def identify(self) -> str:
        """The model name `rigctl` reports for the port we were given — for an
        arm-time check, since keying the wrong radio is the expensive mistake. Reads
        need exclusive access, so the persistent process is killed first.

        `"?"` means unreadable, and a timeout is one more way of being unreadable.
        Through rigctld the answer is already "?" every time — the daemon owns the
        rig and ``\\dump_caps`` names the netrigctl backend rather than the model — so
        the caller's unverified path is the ordinary path here, and the dial
        readback is what actually decides whether this process may key. Raising
        instead cost arm 03 of the 2026-08-29 night slot, which died before it keyed
        on a ``\\dump_caps`` that answered a minute later; a check whose failure is
        already survivable must not be able to end the run."""
        try:
            r = self._once("\\dump_caps")
        except (ClaimError, subprocess.TimeoutExpired):
            return "?"
        for line in r.stdout.splitlines():
            if "Model name:" in line:
                return line.split(":", 1)[1].strip()
        return "?"

    def unkey(self, why: str) -> None:
        """Independent emergency unkey — the watchdogs, the refused key-up and the
        signal handlers.

        `why` is required and the warning is unconditional, because the value of
        the word is that it is rare: an operator who reads it at the end of every
        clean run is one who reads past it on the run that meant it. The ordinary
        teardown is `stop`, which runs the same ladder and says so at INFO.
        """
        log.warning("emergency unkey: %s", why)
        self._unkey()

    def _unkey(self) -> None:
        # A signal-time unkey must not wait on the interrupted thread's CAT lock.
        self._down.set()
        try:
            if self.line_ptt:
                self._key_line(False)
        finally:
            self._kill()

    def _kill(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if self.rigctld:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=2)
            elif proc.alive():
                proc.terminate()
                if not proc.wait_gone(2):
                    proc.kill()
                    if not proc.wait_gone(2):
                        raise ClaimError("child still alive")
        except Exception as exc:
            self._sick = True
            raise ClaimError(f"CAT termination unresolved for pid {proc.pid}: {exc}") from exc
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()
        if self._proc is proc:
            self._proc = None

    def stop(self) -> None:
        """The ordinary end of a session. The ladder logs what it did at INFO —
        `PTT OFF -> …`, then the line handed back — which is the whole record a
        clean shutdown needs."""
        try:
            self._unkey()
        finally:
            self._release_line()
        self._stopped = True

    def _atexit_unkey(self) -> None:
        if self._stopped:
            return
        try:
            try:
                self.unkey("atexit")
            finally:
                self._release_line()
        except Exception:
            pass


def tune_atu(rig: Rig, out_device=None, *, seconds: float = 4.0, freq_hz: float = 1500.0,
             amplitude: float = 0.15, max_key_s: float = 8.0) -> None:
    """Key a short steady tone for ATU tuning — the safe way; never hand-roll a keyed
    carrier.

    Everything that stuck the finals once is designed out: the audio device is warmed
    up *before* PTT so the tone is flowing the instant we key (no keyed-into-dead-air),
    PTT settles before audio, a watchdog force-unkeys through `Rig.unkey`'s independent
    kill path if the bounded play overruns, and PTT is released in `finally`. The tone
    is short and low so a lost process self-recovers fast — and the rig's own TX
    time-out timer is the hardware backstop. Let it complete; do not interrupt a keyed
    carrier."""
    n = int(seconds * FS_RADIO)
    tone = (amplitude * np.sin(2 * np.pi * freq_hz * np.arange(n) / FS_RADIO)).astype(np.float32)

    warm_output(out_device)

    stop = threading.Event()

    def watchdog():
        if not sleep_until(stop.is_set, time.monotonic() + max_key_s):
            rig.unkey("tune watchdog")           # independent, kill-proof
            log.error("tune watchdog fired at %ss — force unkey", max_key_s)
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        rig.ptt(True)
        time.sleep(rig.settle)
        play_drained(tone, FS_RADIO, out_device)
    finally:
        rig.ptt(False)
        stop.set()


_TAIL = np.zeros(4800, dtype="<i2")      # the demodulator's own flush pad


class RollingDecoder:
    """Decode a continuous capture in overlapping windows, reporting each frame once.

    The receive path for both `RadioLink` and the monitor: nothing is gated. Every
    `STEP_S`, the last `OVERLAP_S + STEP_S` seconds are decoded whole and any frame
    already reported is dropped by its position in the stream.

    An energy gate is what this replaces, and on a real channel it could not work.
    The gate opened above an absolute 200 int16 RMS and closed on quiet, but the
    station's own quiet channel measures **3935 int16 RMS** (10th percentile of 0.1 s
    frames) at the verified 0.040 codec working point — capture peak −7.0 dBFS, 0.00%
    railed, a properly levelled receiver and not a hot one. Twenty times the gate: it
    opened on the first block and never closed, and the modem got nothing (measured:
    0 bursts across 44 s of `7102k_065457.wav`). The other end of the gate
    was as wrong — a frame still decodes at a 0.1 s RMS of 2.2 int16, −84 dBFS — so
    the demodulator is level-blind and the gate could only ever discard sensitivity.
    Windowing on the clock is level-blind too, and it makes the live path at least as
    complete as a whole-capture pass — on `7102k_065457.wav` it is better, finding a
    third ConReq (on the repeat grid, so real) that a 44 s pass buries: the
    demodulator's silence gate is a fraction of the *capture's* peak, and a 6 s
    window sets a far lower bar than a 44 s one.

    `STEP_S` bounds the ordinary acquisition cadence. A ConAck arrives ~0.7 s after
    our 1.745 s ConReq ends and the confirming ConAck must be keyed before the ConReq
    repeats (`ArqSession._connect_interval`, 2.0 s from the end of the last one), so
    the budget is ~0.6 s; the data ACKs run to the same 2.0 s repeat. A window costs
    26 ms to decode on `7102k_065457.wav` and 103 ms on the 2026-08-05
    KE8LVA session (median per 6.25 s window; a busy channel offers the acquisition
    walk far more to try), so acquisition retains 0.25 s steps. The live radio
    also decodes when a pending verdict becomes safe to release, and inspects
    fresh capture before an IDLE timer may key. This avoids re-decoding a long
    incomplete body on every input block while keeping replies prompt.
    Live verdicts also wait
    for the body and peer trailer bound plus `FRAME_MARGIN_S`; polling and capture
    block alignment can add latency to that bound, never shorten it.

    Audio arrives on the sound card's thread and is only queued there; `pump` does
    the decoding on the caller's thread and returns the audio it took, so a caller
    that also records or levels the capture needs no second queue."""

    STEP_S = 0.25
    #: Carry-over between windows. Longer than the longest ARDOP frame
    #: (4FSK.2000.600, 5.52 s), so no frame can straddle a window edge and be lost
    #: the way a burst gate loses one straddling its open or close. It also puts the
    #: 48->12 kHz resampler's edge transient inside another window's interior.
    OVERLAP_S = 6.0
    #: Room past the peer's whole transmission before its verdict is released. Two
    #: things live in it: the 48->12 kHz resampler's edge, where `resample_poly`'s
    #: Kaiser FIR runs 40 taps at the card rate against zero padding (0.83 ms), and
    #: the demodulator's symbol-timing searches, which read a little past
    #: `_body_span`. Measured by cutting a window at the card rate at frame-end + m
    #: and sweeping m: over every ARDOP frame class at 30/6/3 dB and three noise
    #: seeds, 20 ms is the most any of them needs to settle on the verdict it gets
    #: with a second to spare (8PSK.2000.100 at 3 dB wants 5 ms through the card
    #: edge; ConAck500 and 4FSK.500.100 want 20 at the native rate). 40 ms retains
    #: twice that measured settling allowance. With the unknown peer's 210 ms
    #: trailer it gives ardopcf's 250 ms response guard, anchored to samples rather
    #: than to the time a padded decode happens to finish.
    FRAME_MARGIN_S = 0.04
    #: TRAILER is a transmitter setting, not a field in the received header.
    #: With no independently known peer setting, allow ardopcf's full supported
    #: range. AddTrailer (Modulate.c) emits one extra 10 ms symbol even at zero.
    #: Do not substitute our own modem's TRAILER: it says nothing about the peer.
    PEER_TRAILER_MAX_MS = 200
    #: Re-finding a frame in the next window's overlap reproduces its stream offset
    #: exactly (measured: identical under every buffer alignment tried), so this
    #: guard only has to absorb resampler rounding. Far shorter than any frame.
    #:
    #: Position slots allow a failure to upgrade to success. Separately, live
    #: reports may not rewind past the newest successful frame: acquisition can
    #: find a weak old leader after ARQ has already advanced to a later turn.
    #:
    #: The slot carries the verdict as well as the position, because the hold-back
    #: that keeps a cut frame out of it is only as good as the span it is handed.
    #: `frame_span` reads the type off the header, and a `header_only` frame's type
    #: is a guess at one rather than a sighting of one (`Demodulator._scan_header`)
    #: — guessed as a shorter class, the sighting is released while the real frame
    #: is still arriving and the complete decode two windows later finds its own
    #: position taken by the guess. So a decode displaces a failure at the same
    #: position and is reported; nothing displaces a decode.
    DEDUP_S = 0.05

    def __init__(self, demod, on_frame, *, on_observed=None, resample: bool = True,
                 peer_trailer_ms: int = PEER_TRAILER_MAX_MS) -> None:
        """Use a known peer TRAILER setting, or bound it by the supported maximum.

        The bound is independent of capture/polling phase and channel energy.
        An explicit setting must describe the peer, not our transmit trailer.

        ``on_frame`` may advance live ARQ, so it never receives a verdict older
        than its latest success. ``on_observed`` receives every deduplicated
        verdict, including late acquisition, and must not drive ARQ. Monitors
        and recording analysis use it with ``on_frame=None``: a frame too late
        to answer is still a frame heard on the recording. Both callbacks share
        the same acquisition, pending successes and body/trailer hold-back.
        """
        if not isinstance(peer_trailer_ms, int) or not 0 <= peer_trailer_ms <= 200:
            raise ValueError("peer trailer must be 0..200 milliseconds")
        # Match ardopcf HostInterface.c's rounding and Modulate.c's extra symbol.
        self._peer_trailer_samples = (1 + (peer_trailer_ms + 9) // 10) * (SAMPLE_RATE // 100)
        self._demod = demod
        self._on_frame = on_frame
        self._on_observed = on_observed
        self._resample = resample                # capture at 48 k (sound card) vs native 12 k
        self._rate = FS_RADIO if resample else SAMPLE_RATE
        self._q: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._buf = np.empty(0, dtype=np.float32)
        self._n = 0                              # capture samples taken
        self._pushed = 0                         # ...and queued, not yet taken
        self.keyed_at = -1                       # stream position of our last key-down
        self._decoded_to = 0
        self._seen: list[tuple[int, bool]] = []   # positions reported, and their verdict
        self._frames = 0
        self._pending = []                       # (absolute header position, verdict)
        self._latest_success = -1
        self._busy_until = 0                     # latest acquired body end
        self._resting = False

    def rest(self, resting: bool) -> None:
        if resting and not self._resting:
            self._pending.clear()
            self._busy_until = 0
        self._resting = resting

    @property
    def funnel(self) -> RxFunnel:
        """The acquisition funnel for this capture: the demodulator's counters, the
        frames that survived dedup, and the audio all of it ran on."""
        return replace(self._demod.funnel, capture_s=self._n / self._rate,
                       frames=self._frames)

    def push(self, block: np.ndarray, *, muted: bool = False,
             heard: tuple[int, int] = (0, 0)) -> None:
        """Queue capture, masking local TX without compressing the sample clock.

        Muted samples must never enter acquisition, but their elapsed time still
        ages received frames and keeps key-down positions on the capture clock.
        ``heard`` are the samples of a muted block from before the key-down.
        """
        block = np.asarray(block, dtype=np.float32)
        start, stop = heard
        if muted:
            block = np.pad(block[start:stop], (start, len(block) - stop))
        with self._lock:
            if muted and stop > start:
                self.keyed_at = self._span(self._pushed + stop)
            self._q.append(block)
            self._pushed += len(block)

    def key_down(self) -> None:
        with self._lock:
            self.keyed_at = self._span(self._pushed)

    def pump(self, *, force: bool = False, release_pending: bool = False) -> np.ndarray:
        with self._lock:
            blocks, self._q = self._q, []
        au = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.float32)
        if au.size:
            self._buf = np.concatenate([self._buf, au])
            self._n += au.size
        if self._resting:
            self._decoded_to = self._n
            self._buf = self._buf[-int((self.OVERLAP_S + self.STEP_S) * self._rate):]
            return au
        ready = (release_pending and self._pending
                 and self._span(self._n) >= self._busy_until + self._peer_trailer_samples
                 + round(self.FRAME_MARGIN_S * SAMPLE_RATE))
        if (self._n - self._decoded_to >= self.STEP_S * self._rate
                or (force or ready) and self._n > self._decoded_to):
            self._decode()
        return au

    def flush(self) -> None:
        """Decode the tail the step cadence never reached."""
        self._decode(final=True)

    @property
    def behind_s(self) -> float:
        with self._lock:
            return (self._pushed - self._n) / self._rate

    @property
    def response_pending(self) -> bool:
        """An acquired peer transmission still owns the response guard."""
        with self._lock:
            # Capture can advance while decoding. Do not poll a transmit timer
            # against that stale snapshot; the next pump must inspect the queue.
            queued = self._pushed > self._n
        return queued or (self._busy_until > 0 and self._span(self._n) < self._busy_until
                          + self._peer_trailer_samples
                          + round(self.FRAME_MARGIN_S * SAMPLE_RATE))

    def _decode(self, *, final: bool = False) -> None:
        if not self._buf.size:
            return
        at = self._span(self._n - self._buf.size)
        # frame_span ends at the BODY, not at peer unkey. Deduct the trailer
        # separately, then leave the settling margin after the whole transmission.
        # ardopcf ARQ.c instead waits 250 + extraDelay ms after DecodeCompleteTime
        # (set once SoundInput.c has consumed the body), covering its 210 ms max
        # trailer. Our synthetic padding can decode earlier, so anchor to samples.
        body_horizon = self._span(self._n) - int(self.FRAME_MARGIN_S * SAMPLE_RATE)
        horizon = body_horizon - self._peer_trailer_samples
        window = np.concatenate([self._at_ardop_rate(), _TAIL])
        guard = int(self.DEDUP_S * SAMPLE_RATE)
        for f in self._demod.decode(window, at=at):
            pos = at + f.offset
            # Inspect the entire window before allowing any callback to key a
            # reply. A late decode of an earlier transmission says nothing about
            # whether a newer transmission is still on air. Retain its bound
            # across windows even if acquisition temporarily loses the header.
            self._busy_until = max(self._busy_until, pos + frame_span(f.type))
            slot = next((s for s in self._seen if abs(pos - s[0]) < guard), None)
            if slot is not None and (slot[1] or not f.ok):
                continue
            # A cut body's failure is not a channel verdict. Unlike a success
            # (which may clear memory ARQ), it must be decoded again with the
            # whole body present and settled. Keep its airtime bound above, but do
            # not turn a disappearing partial-window guess into a later NAK or
            # a recorded observation just because time has elapsed.
            if not final and not f.ok and pos + frame_span(f.type) > body_horizon:
                continue
            pending = next((s for s in self._pending if abs(pos - s[0]) < guard), None)
            if pending is not None:
                if pending[1].ok:
                    continue
                self._pending.remove(pending)
            # Keep a success while waiting for body + trailer + settling time.
            # Memory ARQ clears its combining state on success, so decoding the
            # same arrival again need not reproduce that successful verdict.
            self._pending.append((pos, f))

        settled = final or self._busy_until <= horizon
        # With nothing to answer, a decode need not wait for the channel to fall quiet.
        ready = [settled or self._on_frame is None and f.ok for _, f in self._pending]
        released = sorted((item for item, go in zip(self._pending, ready) if go), key=lambda item: item[0])
        self._pending = [item for item, go in zip(self._pending, ready) if not go]
        for pos, f in released:
            slot = next((s for s in self._seen if abs(pos - s[0]) < guard), None)
            if slot is not None:
                self._seen.remove(slot)
            self._seen.append((pos, f.ok))
            self._frames += 1
            if self._on_observed is not None:
                self._on_observed(pos, f)
            # ARQ state has already advanced on the newer frame. Releasing
            # an older DATA (or BREAK/control) now can deliver duplicate bytes
            # and answer a turn the peer has already left. A failed verdict
            # may still upgrade at the same position until a newer report.
            if self._on_frame is None or pos < self._latest_success - guard:
                continue
            # A header-only failure cannot retire an earlier valid decode.
            if f.ok:
                self._latest_success = max(self._latest_success, pos)
            self._on_frame(pos, f)
        self._decoded_to = self._n
        self._seen = [s for s in self._seen if s[0] >= at]   # no window reaches back further
        # Keeps OVERLAP_S plus a step. The longest ARDOP frame runs 5.52 s and its
        # hold-back adds at most 210 ms of trailer plus FRAME_MARGIN_S, so a frame
        # released from it still has lead-in ahead of it rather than starting at
        # sample zero of its window — acquisition triggers on a rise out of silence
        # and has none without it.
        self._buf = self._buf[-int((self.OVERLAP_S + self.STEP_S) * self._rate):]

    def _at_ardop_rate(self) -> np.ndarray:
        return from_card(self._buf, SAMPLE_RATE) if self._resample else self._buf.astype("<i2")

    def _span(self, n_card: int) -> int:
        """A capture index as a 12 kHz index — the card is the timebase."""
        return rates.to_native(n_card, SAMPLE_RATE) if self._resample else n_card


class RadioLink:
    """Bind a `BesraModem` to a real rig's sound card, in place of the virtual air.

    TX: the modem's rendered frame is played to the output device with PTT keyed
    around it (watchdog-guarded). RX: the capture stream feeds a `RollingDecoder`
    whose frames go straight to the modem's session — half-duplex, so audio captured
    while transmitting (our own signal) is masked at the callback. Its position
    remains on the continuous capture clock.

    Decoding on our own pump thread rather than through the modem's audio queue is
    what keeps the ARQ turnaround inside `RollingDecoder.STEP_S`; the session's lock
    serialises us against the modem's own timer pump."""

    _PUMP_S = 0.05           # decoder wake-up, well inside RollingDecoder.STEP_S
    BURST_LAG_S = 1.0

    def __init__(self, modem, *, in_device=None, out_device=None, rig: Rig | None = None,
                 record=None,
                 drive: float = levels.TX_DRIVE, resolved=None) -> None:
        self.modem = modem
        self.in_device = in_device
        self.out_device = out_device
        self.rig = rig
        self.max_key_s = getattr(rig, "max_key_s", MAX_KEY_S)
        modem.longest_key_s = longest_burst_s(self.max_key_s, getattr(rig, "settle", 0.0))
        self.drive = drive
        self.muted = False                       # true while keyed: drop our own audio
        self._muted_at = self._unmuted_at = 0.
        self._recording_message = None
        from hfmodem.core.recording import ContactBoundaries, RecordingSession, inherit_boundaries, resolve_recording
        self.recording = None
        if record is not None:
            selected = resolved or resolve_recording()
            path = Path(record)
            directory = path.parent / f'{path.stem}-{uuid.uuid4().hex}'
            self.recording = RecordingSession(selected.policy, directory, source=selected.source,
                                              report=self._recording_notice)
            from hfmodem.core.contactlog import ContactLog
            self.contact_log = ContactLog(directory, protocol='ardop', application='ARDOP',
                                          recording=self.recording)
            self.rx_lane = self.recording.stream('rx', rate=FS_RADIO, clock='card')
            self.tx_lane = self.recording.stream('submitted-tx', rate=FS_RADIO, clock='submitted-tx')
            self.tx_lane.row['source_anchor'] = dict(clock='card', sample=0, position=0)
            self.boundaries = ContactBoundaries(self.recording, run=directory.name)
            self.recording_boundaries = self.boundaries
            self.recording_positions = self.positions
            inherit_boundaries(modem, self)
            self.rx_lane.row.update(input=str(in_device), normalised_on_write=False)
            from hfmodem.core.recording import publish_policy
            publish_policy(self.recording)
        self._rx = RollingDecoder(Demodulator(expect_session=modem.expected_session,
                                              rx_epoch=modem.rx_epoch),
                                  self._heard)
        # The receive pump and the timer must use the same lock and drain path.
        # Otherwise a decoded BREAK can be waiting for this lock while tick keys
        # another IDLE. Passive sinks may supply no ARQ lock.
        self._arq_lock = getattr(modem, '_lock', threading.RLock())
        modem.receive_poll = self._poll_receive
        self._stream = None
        self._pump: threading.Thread | None = None
        self._running = False
        self.key_attempted = False               # went to transmit, whatever came of it
        self.bursts_sent = 0                     # a refused key-up plays none
        self.burst_level: tuple[float, float] | None = None   # (sounding RMS, peak drive)
        modem.audio_out = self._transmit

    def _transmit(self, samples: np.ndarray, drive: float | None = None, *,
                  identification: bool = False) -> None:
        # AFTER the rate conversion, because that is where the samples past the
        # rail come from: ardopcf's own soft clip leaves the 12 kHz arrays at
        # 0.9979 and the interpolation to 48 kHz overshoots it, with nothing
        # downstream limiting. Composed scale is no protection either -- it is
        # whatever the modulator happened to sum to, which is the one path here
        # that had no drive at all.
        peak = self.drive if drive is None else drive
        audio = levels.at_drive(to_card(samples, SAMPLE_RATE), peak)
        self._muted_at = time.monotonic()
        self.muted = True
        self._rx.key_down()
        stop = threading.Event()

        def watchdog():
            if not sleep_until(stop.is_set, time.monotonic() + self.max_key_s):
                try:
                    if self.rig:
                        self.rig.unkey(f"watchdog: keyed past {self.max_key_s}s")
                finally:
                    log.error("PTT watchdog fired at %ss — force unkey", self.max_key_s)
        threading.Thread(target=watchdog, daemon=True).start()
        try:
            # THE DEVICE IS DRIVEN BEFORE THE KEY: one that will not open must
            # refuse with the transmitter still down, and the first open of a
            # session is the expensive one. `core.audio.warm_output` carries the
            # on-air measurement behind both. The burst's own stream still opens
            # under the carrier, because `play_drained` opens AND CLOSES per
            # burst — a held-open output stream keeps a rig whose PTT follows data
            # audio transmitting between frames, with CAT reporting PTT down the
            # whole time. Observed on air.
            warm_output(self.out_device)
            # PTT is inside the try: a rigctl CAT timeout on key (the very failure
            # the module docstring warns about) would otherwise skip the finally
            # and leave the receiver muted and the watchdog leaked.
            self.key_attempted = True            # without a rig, the audio itself keys
            if self.rig:
                if self.rig.ptt(True) is False:
                    # A key-up the rig refused -- retired, unconfirmed and
                    # already dropped to be sure, or a command that never
                    # left -- is a burst that cannot have gone out. Settle
                    # plus audio into the codec then is a transmission in
                    # the log and silence on the band, and the ARQ waits
                    # out an answer nobody was asked for. Play nothing;
                    # the session's own repeat ladder decides what is
                    # next, and the next key-up is decided afresh.
                    log.error("NOT TRANSMITTING -- the key-up was refused; "
                              "%.2f s of audio not played",
                              len(audio) / FS_RADIO)
                    return
                # The RIG's settle, from `core.rigs`, not a number of our own.
                # This was a hardcoded 0.35 — no rig's table figure; the X6100's is
                # 0.40 — on a station
                # that keys an FT-891 whose table entry is 0.04, and it went out
                # as dead carrier at the head of every burst. Measured off the
                # 2026-08-06 recordings, where each modem's own capture goes to
                # digital silence from key-down until its first sample: besra led
                # by 0.43 s (median, n=31) and kestrel, minutes later on the same
                # rig and band, by 0.085 s (median, n=19). `tools/ptt_tail_check`
                # instrumented the same rig that hour at lead 0.040 s — so 0.04 is
                # the figure, and the 0.39 s above it was ours. That instrument is
                # this call, key for key: it keys, plays through `play_drained` and
                # unkeys, with no settle of its own, so its 0.040 s is CAT plus a
                # cold stream open plus codec latency and is a ceiling on what the
                # open below adds here, where the device is already warm.
                time.sleep(self.rig.settle)
            # Returns on Pa_StopStream, once the device has played what was
            # written — so the unkey below cannot cut the tail.
            source_start = self.rx_lane.position if self.recording is not None else 0
            tx_start = max(self.tx_lane.position, source_start) if self.recording is not None else 0
            if self.recording is not None:
                self.tx_lane.row['source_anchor'] = dict(clock=self.rx_lane.clock,
                                                       sample=source_start, position=tx_start)
            def submitted(offset, block):
                self.tx_lane.push(tx_start + offset, block)
            play_drained(audio, FS_RADIO, self.out_device,
                         cancelled=lambda: getattr(self.modem, 'transmit_held', False),
                         **({'submitted': submitted} if self.recording is not None else {}))
            self.bursts_sent += 1
            if not identification:
                self.burst_level = (levels.sounding_rms(audio), peak)
        finally:
            unwinding = sys.exc_info()[1]
            try:
                if self.rig:
                    self.rig.ptt(False)
            except BaseException:
                if unwinding is not None and not isinstance(unwinding, Exception):
                    raise unwinding
                raise
            finally:
                stop.set()
                self._unmuted_at = time.monotonic()
                self.muted = False

    def _heard(self, pos: int, frame) -> None:
        # A DATAACK/DATANAK names no frame, so the session applies it to whatever is
        # outstanding. One heard before our last key-down cannot answer that
        # transmission, however late the rolling window surfaces it.
        if pos < self._rx.keyed_at and peer_quality(frame.type) is not None:
            log.info("RX %s theirq=%d predates our last transmission -- not an answer to it",
                     frame.name or hex(frame.type), peer_quality(frame.type))
            return
        self.modem.receive_frames([frame])

    #: The longest a sound card is taken to hold a block back. A date that is wrong by less than
    #: this cannot be told from a slow card, and lets as much of our own audio through: less than
    #: the shortest frame with its leader.
    _MOST_LATE_S = 0.4

    def _capture(self, block: np.ndarray, age: float = 0.) -> None:
        """Take a block whose first sample was captured `age` seconds ago."""
        # Recorded ahead of the mute, so the file keeps a continuous timebase across
        # our own transmissions; only the decoder is half-duplex.
        if self.recording is not None:
            self.rx_lane.push(self.rx_lane.position, block)
        # A block arrives after it was captured, and the end of the peer's frame can lie
        # in one that arrives after the key. Not every host dates its input: a date that
        # cannot be right counts for a block that has only just been filled.
        heard = 0, 0
        if self.muted:
            length = len(block) / FS_RADIO
            if not length <= age <= length + self._MOST_LATE_S:
                age = length
            first = time.monotonic() - age
            start, stop = (min(max(round((at - first) * FS_RADIO), 0), len(block))
                           for at in (self._unmuted_at, self._muted_at))
            heard = min(start, stop), stop
        self._rx.push(block, muted=self.muted, heard=heard)

    @cached_property
    def _decimate(self) -> FirDecimator:
        return FirDecimator(FS_RADIO, SAMPLE_RATE)

    def _poll_receive(self, *, force: bool = False) -> bool:
        with self._arq_lock:
            audio = self._rx.pump(force=force, release_pending=True)
            if not self.modem.burst:
                self._rx.rest(False)
                return self._rx.response_pending
            self._rx.rest(self.modem.receive_stream(32768 * self._decimate.push(audio)))
            if self.modem.burst_keys_next:
                return self._rx.behind_s > self.BURST_LAG_S
            return self._rx.response_pending

    def _run(self) -> None:
        while self._running:
            time.sleep(self._PUMP_S)
            self._drain()
            try:
                self._poll_receive()
            except TransmissionRetired:
                pass
            except Exception:
                # One bad window must not end the pump: a dead receive thread is a
                # station that has gone deaf for the rest of the session.
                log.exception("receive pump")

    def _drain(self) -> None:
        pass

    def _recording_notice(self, message):
        self._recording_message = message
        log.warning('%s', message)

    def stream_report(self) -> str:
        if self.recording is None:
            return 'session stream: unavailable'
        incomplete = self.rx_lane.disabled or self.rx_lane.gaps
        return (f'session stream: {self.recording.directory} -- {self.recording.policy}, '
                f'{self.rx_lane.position / FS_RADIO:.1f} s on the card sample clock'
                + (f' INCOMPLETE: {self._recording_message}' if incomplete else ''))

    def start(self) -> None:
        self._stream = capture_stream(self.in_device, self._capture, aged=True)
        self._stream.start()
        self._running = True
        self._pump = threading.Thread(target=self._run, name="besra-rx", daemon=True)
        self._pump.start()

    def positions(self):
        from hfmodem.core.recording import lane_positions
        return lane_positions(self.recording)

    def close(self) -> None:
        self._running = False
        try:
            try:
                if self.rig:
                    self.rig.stop()
            finally:
                if self._stream is not None:
                    self._stream.stop()
                    self._stream.close()
        finally:
            # Radio and audio resources are released before storage is joined.
            pump, self._pump = self._pump, None
            if pump is not None:
                pump.join(timeout=2.0)
                if pump.is_alive():
                    try:
                        print("!! session recording drain did not stop before join timeout; waiting in close",
                              file=sys.stderr, flush=True)
                    except Exception:
                        pass
            if self.recording is not None:
                self.boundaries.close_owner(self.positions(), 'ARDOP owner closed')
                try:
                    self.recording.close()
                except Exception as exc:
                    self._recording_notice(f'Recording close: {exc}')
            # ardopcf's `LogStats`, said at the end of the listening rather than per
            # connection: this decoder never stops, and an arrival nobody answered
            # is most often outside a connection.
            funnel = self._rx.funnel
            log.info("%s", funnel)
            self.modem.status(str(funnel))
            # Last, because it is what the run leaves behind.
            print(self.stream_report(), flush=True)


def capture_stream(device, on_block, *, aged=False):
    """A started-on-`__enter__` sounddevice input stream handing each mono float32
    block to `on_block`. `RadioLink` passes its half-duplex capture hook; the monitor
    passes its own recorder. With `aged`, `on_block` is also given how many seconds ago
    the block's first sample was captured."""
    import sounddevice as sd
    offered = object()

    def callback(indata, frames, at, _):
        # Copied because sounddevice reuses the callback buffer and the monitor
        # queues the block for another thread rather than consuming it here.
        block = indata[:, 0].copy()
        if aged:
            on_block(block, at.currentTime - at.inputBufferAdcTime if at else 0.)
        else:
            on_block(block)
        audio_copy.captured(offered, block)

    stream = sd.InputStream(
        device=device, channels=1, samplerate=FS_RADIO, dtype="float32",
        blocksize=int(0.1 * FS_RADIO), callback=callback,
        finished_callback=lambda: audio_copy.withdraw(offered))
    audio_copy.offer(offered)
    return stream
