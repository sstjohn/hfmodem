# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""CAT through a driver; keying and its watchdog through an independent line.

Deassert-on-process-death remains UNPROVEN on this
   hardware; the line and CAT panic legs provide separate readback evidence.
"""
from __future__ import annotations

import contextlib
import math
import os
import signal
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass
from typing import TYPE_CHECKING

from hfmodem.core import audio_copy, band, hamlib, posix, rigs
from hfmodem.core.operations import LeaseTimeout, OperationGate, leased
from hfmodem.core.ptt import KEY_BACKSTOP_S, VOX_DEVICE, Ptt, PttError
from hfmodem.core.regulatory import Control, Emission, NotPermitted, Profile
from hfhost.waits import Timer, sleep_until, wait_until

OFF_ATTEMPTS = 3


class ReentrantEvent(threading.Event):
    """An Event whose condition a Python signal handler can re-enter."""
    def __init__(self):
        super().__init__()
        self._cond = threading.Condition(threading.RLock())


if TYPE_CHECKING:
    from .cat import CatDriver

#: How long `panic_unkey()` may take before we stop believing it will finish.
PANIC_BUDGET_S = 2.0

#: Attempts on the independent CAT path during a panic.
PANIC_ATTEMPTS = 4

#: How long the keying line gets in a panic before the ladder goes on without it.
#: A healthy `release()` is three ioctls and a close, in microseconds; this is the
#: budget for one that is not healthy, and it must stay well inside
#: `PANIC_BUDGET_S` so the CAT leg still has room under the signal path's deadman.
RELEASE_BUDGET_S = 0.5

#: How long a rig waits to be regained after its USB connection went away.
ADRIFT_S = 30.0
UNPLUGGED = "the radio's USB connection went away"

#: Slack a burst gets beyond its own length before the watchdog fires.
_WATCHDOG_SLACK_S = 2.0
_WATCHDOG_FRACTION = 0.25

#: The ways a run is ended by something other than its operator's keyboard.
#: SIGTERM is timeout(1), a supervisor recycle and a cancelled tool call; SIGHUP
#: is a closed terminal or a dropped ssh session. Neither reaches a `finally:`.
FATAL_SIGNALS = (signal.SIGINT, signal.SIGTERM, posix.SIGHUP)
#: (status, message) once an exit path has its unkey verdict, so a deadman that
#: fires during the recording seal after it exits as that verdict said.
_settled: tuple[int, bytes] | None = None


def fatal_write(message: bytes) -> None:
    """Best-effort stderr output without changing the caller's tty mode."""
    try:
        try:
            blocking = os.get_blocking(2)
        except OSError:     # Windows has a mode for pipes only; write as plainly as before
            os.write(2, message)
            return
        try:
            os.set_blocking(2, False)
            os.write(2, message)
        finally:
            os.set_blocking(2, blocking)
    except OSError:
        pass


def arm_deadman(budget_s: float = PANIC_BUDGET_S, *, message: bytes | None = None,
                status: int | Callable[[], int] | None = None) -> None:
    """Kill this interpreter shortly, whatever it is doing.

    On Windows the worker starts when posix is imported, before any keying.
    Arming reuses the precreated reentrant deadline lock and starts no thread.
    On AMD64 a native backstop also covers finalization and a held GIL.

    A status callback preserves cleanup evidence that can settle after arming.

    On POSIX, setitimer, not threading.Timer. Starting a thread takes interpreter
    locks the interrupted thread may hold, so the one mechanism whose whole purpose is to be
    unblockable by that thread could be blocked by it; a SIGALRM handler needs
    nothing but the kernel. Off the main thread no handler is installable and a
    thread is what is left.
    """
    if os.name == "nt":
        if status is None:
            posix._windows_deadman.arm(budget_s, message, fatal_write)
        else:
            posix._windows_deadman.arm(budget_s, message, fatal_write, status)
        return

    def terminate(*_):
        exit_status, said = _settled or (1, message)
        if status is not None:
            exit_status = status() if callable(status) else status
        if said is not None:
            fatal_write(said)
        os._exit(exit_status)

    try:
        signal.signal(signal.SIGALRM, terminate)
        signal.setitimer(signal.ITIMER_REAL, budget_s)
    except (ValueError, OSError):
        Timer(budget_s, terminate).start()


def seal_recordings(why: str) -> None:
    """Seal open recordings in what the deadman leaves, less 0.2 s for the exit.

    Only once the unkey has its verdict and has said it. An interpreter that
    never imported the recorder has nothing to seal, and this imports nothing.
    """
    recording = sys.modules.get("hfmodem.core.recording")
    budget = posix.itimer_left() - 0.2
    if recording is not None and budget > 0:
        try:
            recording.seal_open(why, budget)
        except Exception:               # noqa: BLE001 — the exit after this must happen
            pass


def asked_again(confirmed: bool | None, unconfirmed: bytes) -> None:
    """A second signal during an exit path: never contradict a confirmed unkey, and exit as it settled.

    A confirmed unkey not yet settled exits 0, as the path it interrupted would have.
    """
    if confirmed is True:
        fatal_write(b"!! asked again: unkey confirmed; recording seal cut short\n")
        os._exit(_settled[0] if _settled else 0)
    fatal_write(unconfirmed)
    os._exit(1)


@contextlib.contextmanager
def unkey_on_signal(rig: Callable[[], Rig | None]) -> Iterator[None]:
    """Hold the transmitter's fate for this block, however the process dies.

    A `finally:` runs for a Ctrl-C and for nothing else, and `atexit` does not run
    on a signal either — so a run killed while the line is up leaves it up, with
    only HUPCL-on-last-close under it, which `core.ptt` records as unproven on this
    hardware. The handler goes to `Rig.panic`: retire, arm a deadman, unkey, exit.

    The rig is read at signal time rather than passed, because the rig that needs
    bringing down is usually built inside the block being guarded. Dispositions are
    given back on the way out: they are process-global and belong to no one command.
    """
    def down(signum, _frame):
        current = rig()
        if current is not None:
            current.panic()             # retires, unkeys, exits — does not return
        raise SystemExit(128 + signum)

    prior = {sig: signal.signal(sig, down) for sig in FATAL_SIGNALS}
    try:
        yield
    finally:
        for sig, handler in prior.items():
            signal.signal(sig, handler)


class RigError(Exception):
    """The rig could not be reached or refused a command."""


class RigBusy(RigError):
    """The key is down or a contact pins the dial; the retune can go once it lets go."""


class IdentityMismatch(RigError):
    """CAT read the radio's identity, and it is not the configured one."""


class StuckTransmitter(RigError):
    """Every path to unkey has been tried and none was confirmed.

    Loud on purpose. Raised only after `retired` is already set, so the program
    has stopped being able to key even if nobody catches this.
    """


@dataclass(frozen=True, slots=True)
class KeyToken:
    """Proof that this caller is the one holding the key."""

    seq: int
    at: float
    deadline: float | None
    why: str
    card_index: int | None = None
    card_deadline: int | None = None

    @property
    def generation(self):
        return self.seq


@dataclass
class CatAttempt:
    token: KeyToken
    protection: object
    on: object = None
    off: object = None
    off_at: float | None = None
    cleanup_timer: object = None
    failure: str = ""
    accounted: bool = False
    off_count: int = 0
    lease: Callable[[], None] | None = None


@dataclass(frozen=True, slots=True)
class ArmReport:
    model: str
    dial_hz: int
    ptt_proven: bool
    ptt_owner_checked: bool
    notes: tuple[str, ...] = ()
    ptt_proof_run: bool = True

    def __str__(self) -> str:
        proof = ("PTT PROVEN" if self.ptt_proven else "PTT UNPROVEN" if self.ptt_proof_run
                 else "PTT not keyed at arm (no keyed proof on this arm)")
        lines = [f"rig {self.model}, dial {self.dial_hz / 1e6:.6f} MHz", proof,
                 "PTT line ownership verified" if self.ptt_owner_checked
                 else "PTT line ownership NOT verified"]
        return "\n".join(lines + list(self.notes))


def __getattr__(name):
    if name == "Cat":
        from .cat import RigctldCat

        class Cat(RigctldCat):
            trusted = property(lambda self: self.cache_free)
            ptt_readable = property(lambda self: self.reads_ptt)
            model_name = RigctldCat.identify

        globals()[name] = Cat
        return Cat
    raise AttributeError(name)


class Rig:
    def __init__(self, *, model: str, cat: CatDriver | None, ptt: Ptt | None, profile: Profile,
                 control: Control, mycall: str = "", transmit: bool = False,
                 max_key_s: float = 30.0, voice_max_key_s: float = 180.0,
                 tune_max_key_s: float = 20.0, identity: str | None = None,
                 dial_max_age_s: float = 30.0, identity_advisory: bool = False,
                 configured_dial_hz: int | None = None, clock=None) -> None:
        if transmit and (cat is None or ptt is None):
            raise RigError("transmit requires CAT and a keying line")
        if (type(dial_max_age_s) not in (int, float)
                or not math.isfinite(dial_max_age_s) or dial_max_age_s <= 0):
            raise ValueError("dial_max_age_s must be finite and positive")
        self.identity = ("" if model == "generic" else model) if identity is None else identity
        self.clock = clock or time.monotonic
        self.dial_max_age_s = dial_max_age_s
        self.model = model
        self.cat = cat
        self.ptt = ptt
        self.profile = profile
        self.identity_advisory = identity_advisory
        #: The keying line's PTT ON and OFF, for the owner's loop to print:
        #: key() holds the CAT hold and the settle the arbiter timed, and a
        #: print waits on its reader.
        self.advisories: deque[str] = deque(maxlen=32)
        self.control = control
        self.mycall = mycall
        #: A hard interlock, not a preference. False and nothing can key.
        self.transmit = transmit
        # Callers pass limits already clamped to any profile key ceiling.
        for setting, value in (("max_key_s", max_key_s), ("voice_max_key_s", voice_max_key_s),
                               ("tune_max_key_s", tune_max_key_s)):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{setting} must be finite and positive")
            setattr(self, setting, value)
        self.operations = OperationGate()
        if cat is not None:
            cat.operations = self.operations
        self.fatal = None
        self.stop_audio = None
        self._fatal_handoff = False

        self._armed = False
        self._retired_why = ""
        self._panicked = False
        self._panic_confirmed: bool | None = None
        #: Whether the radio's own ports have left the computer, asked when its
        #: line fails; None where nobody waits for them to come back.
        self.unplugged: Callable[[], bool] | None = None
        #: Retired only until `regain` proves the radio is back and receiving.
        self.adrift = False
        self._adrift_lock = threading.Lock()
        #: The signal path is under way: a later signal is asked again, not a first.
        self._panic_exiting = False
        self._seq = 0
        self._keyed = ReentrantEvent() if self.asynchronous else threading.Event()
        self._keyed_since = 0.0
        #: "pending" while a key drives the line outside the lock, "overtaken"
        #: once an unkey lands in that window and leaves the key state to it.
        self._drive: str | None = None
        self._timer: threading.Timer | None = None
        #: When the watchdog brings the key down, by `time.monotonic`.
        self._key_ends: float | None = None
        self._dial_hz = 0
        self._dial_at: float | None = None
        self._dial_pins = 0
        #: The reading `dial_aside` has under way.
        self._aside: Future | None = None
        self._idle_refresh_at = self.clock() + 10.0
        self._dial_protection = None
        self.configured_dial_hz = configured_dial_hz
        self.dial_provenance = None
        self.attempts = {}
        self._protection = None
        #: Gives back the Windows deadman's deadline for the key in hand.
        self._key_lease: Callable[[], None] | None = None
        self.line_state = "unconfirmed" if ptt is not None else "none"
        self.released_low: bool | None = None
        self._lock = threading.RLock() if self.asynchronous else threading.Lock()
        #: Held only by the panic path. A lock no caller and no CAT path takes
        #: cannot reintroduce the deadlock the panic path exists to avoid, and a
        #: check-then-set on a bare flag lets two threads both close the same fd.
        self._panic_lock = threading.Lock()

        if cat is not None:
            cat.keyed_probe = self._keyed.is_set

    # -- state -------------------------------------------------------------

    @property
    def asynchronous(self):
        return bool(getattr(self.ptt, "asynchronous", False))

    @property
    def keyed(self) -> bool:
        return self._keyed.is_set()

    @property
    def receiver_free(self) -> bool:
        """No dial pin, key or outstanding CAT release."""
        with self._lock:
            return not self._dial_pins and self._filter_free()

    @property
    def filter_free(self) -> bool:
        """A dial pin fixes frequency but permits a receive filter change."""
        with self._lock:
            return self._filter_free()

    def _filter_free(self):
        last = self.attempts.get(self._seq)
        return (not self.keyed and not self.retired
                and (last is None or last.accounted and last.off is not None
                     and last.off.state == "accepted"))

    @property
    def retired(self) -> bool:
        """A transmitter nobody has confirmed is down is not one we may key."""
        return bool(self._retired_why)

    @property
    def retired_why(self) -> str:
        return self._retired_why

    def _retire(self, why: str) -> None:
        if not self._retired_why:
            self._retired_why = why

    # -- a radio whose USB connection went away ------------------------------

    def cast_off(self) -> bool:
        """Stop using a radio whose ports have left the computer; True if they have.

        No path is left to unkey by, so the rig is retired as after an unconfirmed
        unkey, and `panic_unkey` follows by itself where nothing regains it in time.
        """
        # Its own lock: `unkey` asks while it holds the key lock.
        with self._adrift_lock:
            if self.adrift:
                return True
            if self.asynchronous or self.retired or self.unplugged is None or not self.unplugged():
                return False
            self.adrift = True
            self._retire(UNPLUGGED)
            self.line_state = "unconfirmed"
            self._clear_key()
            self._arm_watchdog(ADRIFT_S, UNPLUGGED)
            return True

    def receiving(self) -> bool:
        """The radio's own word that it receives; the keying line only answers for its adapter."""
        state = self.cat.ptt_state()
        # Hamlib has no PTT to report where this station keys the line. Its models
        # 1001 to 1999 are Yaesu's, whose `TX;` asks; another maker's may key.
        if state is None and self.cat.profile.get("model", 0) // 1000 == 1:
            state = {"0": False}.get(self.cat.read("TX;", "TX"))
        return state is False

    def regain(self) -> None:
        """Undo `cast_off`: only a line that reads low and a radio that says it receives do."""
        if self.ptt.sense() is not False or not self.receiving():
            raise RigError("the radio is not confirmed to be receiving")
        with self._lock, self._panic_lock:
            if self._panicked or not self.adrift:
                raise RigError(f"this rig is retired: {self._retired_why}")
            self._clear_key()
            self._return_key()
            self.line_state = "low"
            self.adrift, self._retired_why = False, ""

    # -- arming ------------------------------------------------------------

    def _windows_tx_admission(self, *, armed=False):
        if os.name != 'nt' or not self.transmit:
            return
        try:
            posix.require_native_deadman(armed=armed)
        except OSError as exc:
            raise RigError(str(exc)) from exc

    def _check_windows_ports(self):
        """Checked at arm and not at each key: listing the ports takes milliseconds
        that a scheduled answer does not have, and the ports are held open from there."""
        # A radio keyed by CAT names its port by answering Hamlib on it.
        if os.name != 'nt' or not self.transmit or self.asynchronous:
            return
        from . import serialline
        port = getattr(self.ptt, 'port', None)
        try:
            serialline.require_roles(getattr(self.cat, 'serial_port', None),
                                     None if port == VOX_DEVICE else port)
        except OSError as exc:
            raise RigError(str(exc)) from exc

    def _borrow_key(self, bound_s: float):
        """The native deadman behind this key's own watchdog: it acts only once
        that has had its time to unkey, and it ends the process."""
        if os.name != 'nt':
            return None
        try:
            return posix.borrow_key(bound_s + KEY_BACKSTOP_S)
        except OSError as exc:
            raise RigError(str(exc)) from exc

    def _return_key(self) -> None:
        lease, self._key_lease = self._key_lease, None
        if lease is not None:
            lease()

    @leased
    def arm(self, *, prove_ptt: bool = True) -> ArmReport:
        self._windows_tx_admission()
        if self.asynchronous:
            prove_ptt = False
        self._armed = False
        self._check_windows_ports()
        if prove_ptt:
            if not self.transmit:
                raise RigError("proving the PTT line keys the radio, and transmit = false")
            if self.retired:
                raise RigError(f"this rig is retired: {self._retired_why}")
        if self.cat is None:
            return ArmReport("none", 0, False, False, ("No CAT or keying line owned.",))
        self.cat.open()
        notes: list[str] = []
        if not self.cat.cache_free:
            notes.append("rigctld would not disable its cache, so `t` reports "
                         "hamlib's memory of its own last command rather than the "
                         "radio.")

        want = rigs.RIGS.get(self.model, {}).get("note", self.model)
        try:
            got = self.cat.identify()
        except RigError as exc:
            if not self.identity_advisory or isinstance(exc, IdentityMismatch):
                raise
            got = ""
        if got == hamlib.NET_NAME and self.model == "generic":
            notes.append("warning: rigctld names another rigctld and not the radio; identity unverified.")
            got = self.identity or got
        unreadable = not got or (self.identity_advisory and got == "?")
        if self.identity and unreadable and self.identity_advisory:
            notes.append("warning: rig model via rigctld is unreadable; identity unverified.")
        elif self.identity and unreadable:
            raise RigError(
                "rigctld would not say what radio it is driving; not keying.")
        elif self.identity and not rigs.model_identity_matches(self.identity, got):
            raise RigError(
                f"CAT reports {got!r}, configured for {self.identity!r}; "
                f"not keying. ({want})")

        if not self.identity:
            notes.append("Rig identity is unchecked; no identity configured.")
        if self.model == "generic":
            notes.append("Transmit power is the operator's responsibility.")

        if self.asynchronous:
            f = self._read_dial()
        else:
            f = self.cat.freq()
        if not 1_000_000 <= f <= 60_000_000:
            raise RigError(
                f"CAT reports {f} Hz, which is not an HF dial. Check the "
                "serial port.")
        if not self.asynchronous:
            self._cache_dial(f)
        elif self.dial_provenance != "read":
            notes.append(f"warning: dial frequency is {self.dial_provenance}, not read from the radio")

        if not self.asynchronous and self.cat.ptt_state(_arming=True) is True:
            raise RigError("the radio is already transmitting. Someone else has it.")

        # Once per rig, and only after the radio reads unkeyed: no CAT traffic while transmitting.
        if (not self.asynchronous and getattr(self.ptt, "_line", None) in ("rts", "dtr")
                and not getattr(self, "_line_mode_checked", False)):
            self._line_mode_checked = True
            try:
                mode = self.cat.mode().mode.upper()
            except (RigError, OSError, AttributeError):
                mode = ""
            if mode in ("CW", "CWR", "AM", "FM", "PKTFM"):
                notes.append(f"Line PTT in {mode}: a port-open RTS/DTR pulse can key a carrier.")

        proven = owner_checked = False
        if prove_ptt:
            # No callsign is required for the proof: keying a sideband
            # transmitter with no audio emits nothing to identify — see
            # _prove_ptt.
            owner_checked = self._check_ptt_owner(notes)
            if not owner_checked:
                notes.append("PTT line ownership is unverified; continuing with the PTT proof.")
            with self.cat.hold() as held:
                if not held:
                    raise RigError("CAT hold refused")
                proven = self._prove_ptt(notes)
        elif self.transmit:
            owner_checked = self._check_ptt_owner(notes)
        else:
            notes.append("PTT proof skipped — the line has not been shown to "
                         "reach the radio.")

        if self.retired:
            # _prove_ptt's finally can panic, which retires. Returning a report
            # that reads like success for a rig that will refuse every burst is
            # worse than raising.
            raise RigError(f"the rig retired while arming: {self._retired_why}")
        if self.ptt is not None:
            low = self.ptt.sense() is False
            asynchronous = getattr(self.ptt, 'asynchronous', False)
            self.line_state = "low" if low and not asynchronous else "unconfirmed"
            if self.transmit and not low and not asynchronous:
                raise RigError("keying line not confirmed low at arm")
            if asynchronous:
                notes.append("CAT PTT armed without a proof key; daemon acceptance and RF state remain separate")
            elif self.transmit and not prove_ptt:
                notes += ["keying line reads LOW at arm",
                          f"PTT is the keying line on {self.ptt.port}"
                          + ("; CAT tunes only" if owner_checked else "")]
        self._armed = self.transmit and self.ptt is not None
        return ArmReport(got or self.model, self._dial_hz, proven, owner_checked,
                         tuple(notes), ptt_proof_run=prove_ptt)

    def _check_ptt_owner(self, notes: list[str]) -> bool:
        return self.cat.sole_ptt_owner(notes)

    def _admission_pause(self, seconds=0):
        """Observe STOP between operations on the owning thread.

        Cancellation waits at most for the in-flight operation before normal
        unkey begins: CAT exchanges have a 1 s deadline; a line ioctl has no
        finite kernel deadline. Settle waits are interruptible by the event.
        """
        cancel = getattr(self, "admission_cancel", None)
        if cancel is None:
            if seconds:
                time.sleep(seconds)
        elif wait_until(cancel.wait, time.monotonic() + seconds):
            raise RigError("ownership cancelled by STOP")

    def _prove_ptt(self, notes: list[str]) -> bool:
        if self.ptt is None:
            self.released_low = None
            return False
        self._admission_pause()
        if self.ptt.sense() is not False:
            self.line_state = "unconfirmed"
            raise RigError("keying line is not confirmed low before the proof")
        self._admission_pause()
        self.line_state = "low"
        hold = 0.20
        self._keyed.set()
        self._keyed_since = time.monotonic()
        self._arm_watchdog(hold + _WATCHDOG_SLACK_S, "arm-gate PTT proof")
        try:
            self.ptt.assert_(True)
            self._admission_pause(0.05)
            state = self.cat.ptt_state(_arming=True)
            self._admission_pause(max(0.0, hold - 0.05))
            if state is True and self.cat.cache_free:
                return True
            if state is False:
                notes.append(
                    "our line is up and the radio reports PTT down. Either the PTT "
                    "cable is on the wrong interface, or rigctld cannot see this "
                    "line — check which." if self.cat.cache_free
                    else "the radio reports PTT down, but this daemon serves `t` "
                         "from its own cache.")
            elif not self.cat.reads_ptt:
                notes.append(
                    "the line was asserted; this daemon answers `t` with ENAVAIL, "
                    "so watch for the receiver to mute.")
            else:
                notes.append("the radio will not report PTT; the line was asserted "
                             "and nothing confirms it arrived.")
            return False
        finally:
            self.unkey()

    # -- tuning ------------------------------------------------------------

    @leased
    def tune(self, centre_hz: float) -> int:
        """Point the radio at a published channel centre.

        The dial is derived, never configured. Re-read afterwards because it does
        not stay where you left it — a real and repeated observation, not caution.
        """
        if self.cat is None:
            raise RigError("no CAT configured")
        if self.asynchronous:
            return self._tune_cat(centre_hz)
        with self.cat.hold(), self._lock:
            if self.keyed:
                raise RigBusy("refusing to retune while keyed")
            if self._dial_pins:
                raise RigBusy("refusing to retune a pinned dial")
            dial = band.dial_hz(centre_hz)
            from .dialcheck import point
            self._cache_dial(point(dial, self.cat.freq, self.cat.set_freq))
            if abs(self._dial_hz - dial) > band.QSY_TOLERANCE_HZ:
                raise RigError(
                    f"asked for dial {dial} Hz, the radio reports {self._dial_hz}.")

            return self._dial_hz

    def _tune_cat(self, centre_hz):
        dial = band.dial_hz(centre_hz)
        with self.cat.hold():
            with self._lock:
                if self.keyed:
                    raise RigBusy("refusing to retune while keyed")
                if self._dial_pins:
                    raise RigBusy("refusing to retune a pinned dial")
                generation = self._seq
                self.configured_dial_hz = dial
                if self._dial_at is None:
                    self._dial_hz = dial
                    self.dial_provenance = "configured"
            from .dialcheck import point

            def preempted():
                with self._lock:
                    return self._dial_pins or self.keyed or generation != self._seq

            def read():
                if preempted():
                    return None
                hz = self._read_dial()
                return hz if self.dial_provenance == "read" else None

            def write(hz):
                if not preempted():
                    self.cat.set_freq(hz)

            actual = point(dial, read, write)
            if actual is None:
                with self._lock:
                    if preempted() and self._dial_hz != dial:
                        raise RigBusy("retune interrupted by a key or dial pin")
                    return self._fallback_dial()
            if abs(actual - dial) > band.QSY_TOLERANCE_HZ:
                raise RigError(f"asked for dial {dial} Hz, the radio reports {actual}.")

            return actual

    def _cache_dial(self, hz: int) -> None:
        self._dial_hz = audio_copy.dial_hz = hz
        self._dial_at = self.clock()
        self.dial_provenance = "read"

    def _fallback_dial(self):
        hz = (self._dial_hz if self._dial_at is not None or self._dial_pins
              else self.configured_dial_hz) or self.configured_dial_hz
        if not hz or not 1_000_000 <= hz <= 60_000_000:
            raise RigError("no dial frequency available; operator must supply the frequency")
        self._dial_hz = int(hz)
        self.dial_provenance = "configured" if self._dial_at is None else "pinned"
        return self._dial_hz

    def _read_dial(self):
        with self._lock:
            generation = self._seq
        try:
            hz = self.cat.freq()
            if not 1_000_000 <= hz <= 60_000_000:
                raise RigError(f"invalid dial read {hz}")
        except RigError as exc:
            with self._lock:
                hz = self._fallback_dial()
                self.advisories.append(f"CAT dial unavailable ({exc}); using {self.dial_provenance} {hz} Hz")
                return hz
        with self._lock:
            if self._dial_pins or self.keyed or generation != self._seq:
                return self._fallback_dial()
            self._cache_dial(hz)
            return hz

    @property
    def dial_age_s(self) -> float:
        return math.inf if self._dial_at is None else self.clock() - self._dial_at

    @property
    def dial_read(self) -> tuple[float, int] | None:
        """How many seconds ago the radio last gave its dial, and what it was."""
        return None if self._dial_at is None else (self.dial_age_s, self._dial_hz)

    @property
    def panic_confirmed(self) -> bool | None:
        return self._panic_confirmed

    @contextlib.contextmanager
    def pin_dial(self):
        with self._lock:
            if self.asynchronous:
                self._fallback_dial()
            if self._dial_at is None and not self.asynchronous:
                raise RigError("no dial reading has succeeded")
            if self.asynchronous and not self._dial_pins:
                self._dial_protection = self.cat.protect(int(self.cat.clock()), None)
            self._dial_pins += 1
        try:
            yield self._dial_hz
        finally:
            with self._lock:
                self._dial_pins -= 1
                if self.asynchronous and not self._dial_pins:
                    self.cat.unprotect(self._dial_protection)
                    self._dial_protection = None

    @leased
    def dial(self) -> int:
        if self.cat is None:
            raise RigError("no CAT configured")
        aside = self._aside
        if aside is not None and not self.keyed and not self._dial_pins:
            # Its answer, if it gets one, comes sooner than one asked for now.
            if aside.result():
                return self._dial_hz
        if self.asynchronous:
            with self._lock:
                if self._dial_pins or self.keyed:
                    self.dial_provenance = "pinned"
                    return self._fallback_dial()
            with self.hold() as held:
                if not held:
                    with self._lock:
                        hz = self._fallback_dial()
                        self.advisories.append(f"CAT busy/quiet; using {self.dial_provenance} {hz} Hz")
                        return hz
                return self._read_dial()
        with self.cat.hold(), self._lock:
            if not self.keyed and not self._dial_pins:
                self._cache_dial(self.cat.freq())
            return self._dial_hz

    def dial_aside(self) -> None:
        """Read the dial with neither the key lock nor the CAT held, so that a key goes ahead at once.

        The reading is let go where a key, a pin, a tune or another reading came
        meanwhile. A receiver whose CAT cannot be read so is asked in the ordinary
        way; a transmitter's is left alone."""
        read = getattr(self.cat, "freq_aside", None)
        if read is None:
            if not self.transmit:
                self.dial()
            return
        with self._lock:
            if self.keyed or self._dial_pins or self._aside is not None:
                return
            before = self._seq, self._dial_at
            aside = self._aside = Future()
        kept = False
        try:
            hz = read()
            with self._lock:
                kept = not self.keyed and not self._dial_pins and before == (self._seq, self._dial_at)
                if kept:
                    self._cache_dial(hz)
        finally:
            self._aside = None
            aside.set_result(kept)

    def hold(self, deadline_index=None):
        if self.cat is None:
            raise RigError("no CAT configured")
        if self.asynchronous:
            return self.cat.try_hold(deadline_index)
        return self.cat.hold(deadline_index)

    def refresh_idle_dial(self):
        if not self.asynchronous:
            return
        with self._lock:
            if (self.clock() < self._idle_refresh_at or self._dial_pins or self.keyed
                    or any(a.off_at is not None and a.off is not None and not a.off.done
                           for a in self.attempts.values())):
                return
            self._idle_refresh_at = self.clock() + 10.0
        self.dial()

    # -- keying ------------------------------------------------------------

    def permit(self, emission: Emission, *, responding: bool = False) -> None:
        """Raise RigError for a refusal key() would give that waiting cannot lift.

        The arbiter asks before it hands the card any audio, because the card plays
        what is armed whether or not the line comes up. key() asks again under its lock.
        """
        if not self.transmit:
            raise RigError("transmit is disabled for this station")
        self._windows_tx_admission()
        if self.retired:
            raise RigError(f"this rig is retired: {self._retired_why}")
        if self.asynchronous and not self._dial_hz:
            self._fallback_dial()
        if self._dial_at is None and not self.asynchronous:
            return              # key() refuses a rig with no dial reading
        checked = Emission(self._dial_hz, emission.audio_lo_hz, emission.audio_hi_hz,
                           power_w=emission.power_w, designator=emission.designator,
                           technique=emission.technique,
                           symbol_rate_bd=emission.symbol_rate_bd,
                           drift_hz=emission.drift_hz)
        try:
            self.profile.check(checked, control=self.control, responding=responding)
        except NotPermitted as exc:
            raise RigError(f"refused by {self.profile.name}: {exc}") from None

    @leased
    def key(self, emission: Emission, *, why: str, duration_s: float | None = None,
            settle_s: float = 0.0, responding: bool = False,
            sample_now=None, deadline_index=None, attended: bool = False,
            open: bool = False, key_limit_s: float | None = None,
            key_kind: str = "voice", beacon_limit_s: float | None = None) -> KeyToken:
        """Key for `duration_s`, at most `max_key_s`. `beacon_limit_s` takes its place for
        a mode whose every transmission is longer, and is that mode's own length."""
        if key_kind not in ("voice", "tune"):
            raise ValueError("key_kind must be voice or tune")
        cap = getattr(self, f"{key_kind}_max_key_s") if attended else self.max_key_s
        if key_limit_s is not None:
            if type(key_limit_s) not in (int, float) or not math.isfinite(key_limit_s) or key_limit_s <= 0:
                raise ValueError("key_limit_s must be finite and positive")
            cap = min(cap, key_limit_s)
        if beacon_limit_s is not None:
            if type(beacon_limit_s) not in (int, float) or not math.isfinite(beacon_limit_s) or beacon_limit_s <= 0:
                raise ValueError("beacon_limit_s must be finite and positive")
            if open or duration_s is None or attended:
                raise ValueError("beacon_limit_s is for a transmission of known length")
            cap = float(beacon_limit_s)
        if duration_s is None and not open:
            raise TypeError("finite key requires duration_s")
        if not self.transmit:
            raise RigError("transmit is disabled for this station")
        self._windows_tx_admission()
        if self.asynchronous:
            return self._key_cat(emission, why=why, duration_s=duration_s, settle_s=settle_s,
                responding=responding, sample_now=sample_now, deadline_index=deadline_index,
                cap=cap, open=open)
        with self.cat.hold(deadline_index) as held:
            if not held:
                raise RigError("CAT hold missed the key deadline")
            with self._lock:
                if self.retired:
                    raise RigError(f"this rig is retired: {self._retired_why}")
                if not self._armed:
                    raise RigError("arm() has not passed")
                if self.keyed:
                    raise RigError("already keyed")
                if self.line_state == "unconfirmed":
                    raise RigError("keying line is unconfirmed")
                if self._dial_at is None:
                    raise RigError("no dial reading has succeeded")
                if not (attended or self._dial_pins) and self.dial_age_s > self.dial_max_age_s:
                    raise RigError("cached dial is stale")
                self.permit(emission, responding=responding)
                # The lease normally unkeys at its cap; the watchdog contains a stalled owner.
                if open:
                    deadline = cap + _WATCHDOG_SLACK_S if attended else None
                else:
                    deadline = self._deadline(duration_s, settle_s,
                        limit_s=cap + _WATCHDOG_SLACK_S if attended else beacon_limit_s)
                self._key_lease = self._borrow_key(cap + _WATCHDOG_SLACK_S if deadline is None else deadline)
                try:
                    self._windows_tx_admission(armed=True)
                    self._seq += 1
                    now = time.monotonic()
                    index = int(self.cat.clock())
                    end = None if deadline is None else index + int(deadline * 48000)
                    self._protection = self.cat.protect(index, end)
                    if deadline is not None:
                        self._arm_watchdog(deadline, why)
                except BaseException:
                    self._return_key()
                    raise
                self._keyed.set()
                self._keyed_since = now
                self._drive = "pending"
            try:
                self.ptt.assert_(True)
            except PttError as exc:
                if not self.cast_off():
                    self.panic_unkey(f"the keying line refused to assert: {exc}")
                raise RigError(f"cannot key: {exc}") from None
            finally:
                with self._lock:
                    overtaken, self._drive = self._drive == "overtaken", None
            if overtaken:
                self._abandon_key("an unkey overtook a key")
                raise RigError(f"an unkey overtook this key; the keying line is {self.line_state}")
            if self.retired:
                raise RigError(f"this rig is retired: {self._retired_why}")
            with self._lock:
                live = self._keyed.is_set() and not self.retired
                if live:
                    self.line_state = "high"
                    self.advisories.append(f"PTT ON -> line ({why})")
            if not live:
                self._abandon_key("an unkey overtook a key")
                raise RigError(f"an unkey overtook this key; the keying line is {self.line_state}")
            if self.retired:
                # panic_unkey takes no lock, so it can land between the verdict and here.
                raise RigError(f"this rig is retired: {self._retired_why}")
            try:
                card_index = int(sample_now()) if sample_now is not None else None
            except BaseException:
                self._abandon_key("the key's card sample failed")
                raise
            card_end = (card_index + int(max(0, now + deadline - time.monotonic()) * 48000)
                        if card_index is not None and deadline is not None else None)
            return KeyToken(self._seq, now, deadline, why, card_index, card_end)

    def _key_cat(self, emission, *, why, duration_s, settle_s, responding,
                 sample_now, deadline_index, cap, open):
        with self.hold(deadline_index) as held, self._lock:
            if not held:
                self.advisories.append("CAT hold busy or deadline missed; ON queued; audio schedule unchanged, queue delay possible")
            recent = getattr(self.cat, "ordinary_at", None)
            if recent is not None and self.clock() - recent < 1.40:
                self.advisories.append("CAT quiet window violated; ON queued on schedule, queue delay possible")
            if getattr(self.cat, "ordinary_uncertain", False):
                self.advisories.append("CAT quietness unverified after an ordinary request failed; ON queued on schedule, queue delay possible")
            if self.retired:
                raise RigError(f"this rig is retired: {self._retired_why}")
            if not self._armed:
                raise RigError("arm() has not passed")
            if self.keyed:
                raise RigError("already keyed")
            self._fallback_dial()
            if not self._dial_pins and self.dial_age_s > self.dial_max_age_s:
                self.advisories.append("cached dial is stale; using assumed frequency for this CAT transmission")
            self.permit(emission, responding=responding)
            deadline = cap if open else self._deadline(duration_s, settle_s, limit_s=cap)
            lease = self._borrow_key(deadline)
            try:
                self._windows_tx_admission(armed=True)
                self._seq += 1
                now = self.clock()
                index = int(self.cat.clock())
                card = int(sample_now()) if sample_now is not None else None
            except BaseException:
                if lease is not None:
                    lease()
                raise
            token = KeyToken(self._seq, now, deadline, why, card,
                             None if card is None else card + int(deadline * 48000))
            attempt = CatAttempt(token, None, lease=lease)
            self.attempts[token.seq] = attempt
            try:
                attempt.protection = self.cat.protect(index, None)
                self._prune_cat_attempts()
                # The helper's cap is independent of the receipt-drain protection.
                self.cat.set_key_limit(deadline)
                self._keyed.set()
                self._keyed_since = now
                self.line_state = "unconfirmed"
                if os.name == 'nt':
                    try:
                        attempt.on = posix.submit_native_key(self.ptt.submit, True, token.seq)
                    except OSError as exc:
                        raise RigError(str(exc)) from exc
                else:
                    attempt.on = self.ptt.submit(True, token.seq)
                if attempt.off_at is not None or not self.keyed:
                    attempt.failure = attempt.failure or "an unkey overtook this CAT key"
                else:
                    self._arm_cat_watchdog(token)
            except BaseException as exc:
                attempt.failure = f"ON submission/watchdog failed: {exc}"
                self.advisories.append(f"Transmission {token.seq}: {attempt.failure}; next request remains available")
                self._unkey_cat(token)
                if isinstance(exc, PttError):
                    raise RigError(attempt.failure) from None
                raise
        attempt.on.add_done_callback(lambda receipt: self._cat_on_done(token, receipt))
        with self._lock:
            if attempt.off_at is not None:
                attempt.failure = attempt.failure or "an unkey overtook this CAT key"
        return token

    def owns_key(self, token):
        with self._lock:
            return token.seq == self._seq and self.keyed

    def _cat_on_done(self, token, receipt):
        if receipt.state == "accepted":
            return
        with self._lock:
            attempt = self.attempts.get(token.seq)
            if attempt is None:
                return
            attempt.failure = f"ON {receipt.state}: {receipt.detail}; {receipt.raw}; {receipt.provenance}"
            self.advisories.append(f"Transmission {token.seq}: {attempt.failure}; success accounting fenced for this attempt; next request remains available")
            self._unkey_cat(token)
        if self.stop_audio is not None:
            self.stop_audio(token)

    def attempt_failed(self, token):
        with self._lock:
            attempt = self.attempts.get(token.seq)
            return attempt.failure if attempt is not None else ""

    def record_truncation(self, token, why):
        with self._lock:
            attempt = self.attempts.get(token.seq)
            if attempt is None:
                return
            attempt.failure = why
            self.advisories.append(f"Transmission {token.seq}: {why}; success accounting fenced for this attempt; next request remains available")

    def _report_off(self, attempt, state):
        text = f"Transmission {attempt.token.seq}: OFF {state}, RF state unknown."
        text += f" OFF attempt {attempt.off_count}/{OFF_ATTEMPTS}."
        if state in ("expired", "failed"):
            text += " success accounting fenced for this attempt; next request remains available."
        self.advisories.append(text)

    def _cat_off_done(self, attempt, receipt):
        with self._lock:
            if (self.attempts.get(attempt.token.seq) is not attempt or attempt.accounted
                    or receipt is not attempt.off):
                return
            if attempt.cleanup_timer is not None:
                attempt.cleanup_timer.cancel()
                attempt.cleanup_timer = None
            state = ("accepted" if receipt.state == "accepted" else
                     "expired" if receipt.state == "expired" else "failed")
            if state != "accepted":
                attempt.failure = f"OFF {receipt.state}: {receipt.detail}; {receipt.raw}; {receipt.provenance}"
                self.advisories.append(f"Transmission {attempt.token.seq}: {attempt.failure}")
            self._report_off(attempt, state)
            if state != "accepted" and attempt.off_count < OFF_ATTEMPTS:
                if self._start_cat_off(attempt, previous=receipt):
                    return
            if state != "accepted" and attempt.off_count == OFF_ATTEMPTS:
                self._report_off(attempt, "failed")
                self.advisories[-1] += " Failed after retries; no further OFF writes for this generation."
            self.cat.unprotect(attempt.protection)
            attempt.accounted = True
            if state == "accepted" and attempt.lease is not None:
                attempt.lease()
            self._prune_cat_attempts()

    def _prune_cat_attempts(self):
        for generation, attempt in list(self.attempts.items()):
            if generation < self._seq - 1 and attempt.accounted:
                self.attempts.pop(generation, None)

    def _unkey_cat(self, token=None):
        with self._lock:
            generation = self._seq if token is None else token.seq
            attempt = self.attempts.get(generation)
            if attempt is None:
                if generation < self._seq:
                    self.advisories.append(f"Transmission {generation}: OFF retired; no further OFF writes for this generation")
                return
            if generation == self._seq:
                self._keyed.clear()
                self._cancel_watchdog()
            if attempt.off_at is not None:
                if attempt.accounted and (attempt.off is None or attempt.off.state != "accepted"):
                    self.advisories.append(f"Transmission {generation}: OFF failed after retries; no further OFF writes for this generation")
                return
            attempt.off_at = self.clock()
            self._start_cat_off(attempt)

    def _start_cat_off(self, attempt, previous=None):
        generation = attempt.token.seq
        while attempt.off_count < OFF_ATTEMPTS:
            attempt.off_count += 1
            try:
                receipt = self.ptt.submit(False, generation)
            except PttError as exc:
                attempt.failure = f"OFF submission failed: {exc}"
                self.advisories.append(f"Transmission {generation}: {attempt.failure}")
                self._report_off(attempt, "failed")
                continue
            if receipt is previous:
                attempt.off_count -= 1
                return False
            age = (max(0, time.monotonic() - receipt.submitted)
                   if receipt.submitted is not None else 0)
            attempt.off_at = self.clock() - age
            attempt.off = receipt
            attempt.off_count = max(attempt.off_count, receipt.attempt + 1)
            self._report_off(attempt, "pending")
            timer = Timer(max(0, attempt.off_at + 3.0 - self.clock()),
                          lambda: receipt.update("expired", "OFF accounting expired"))
            timer.daemon = True
            timer.finished = ReentrantEvent()
            attempt.cleanup_timer = timer
            timer.start()
            receipt.add_done_callback(lambda result: self._cat_off_done(attempt, result))
            return True
        self.advisories.append(f"Transmission {generation}: OFF failed after retries; no further OFF writes for this generation")
        self.cat.unprotect(attempt.protection)
        attempt.accounted = True
        self._prune_cat_attempts()
        return True

    def _drain_cat(self, *, stop_audio=False):
        with self._lock:
            attempt = self.attempts.get(self._seq) if self.keyed else None
        if stop_audio and attempt is not None and self.stop_audio is not None:
            self.stop_audio(attempt.token)
        self._unkey_cat()
        for attempt in list(self.attempts.values()):
            while not attempt.accounted:
                receipt = attempt.off
                if receipt is None:
                    break
                remaining = max(0, attempt.off_at + 3.0 - self.clock())
                sleep_until(lambda: receipt._accounted.is_set(), time.monotonic() + remaining)
                if not receipt.done:
                    receipt.update("expired", "OFF accounting expired")
                self._cat_off_done(attempt, receipt)

    def _arm_cat_watchdog(self, token):
        self._cancel_watchdog()
        timer = Timer(max(0, token.at + token.deadline - self.clock()),
                      self._cat_watchdog_fired, args=(token,))
        timer.finished = ReentrantEvent()
        timer.daemon = True
        self._timer, self._key_ends = timer, time.monotonic() + timer.interval
        timer.start()

    def _cat_watchdog_fired(self, token):
        with self._lock:
            if token.seq != self._seq or not self.keyed:
                return
            attempt = self.attempts[token.seq]
            attempt.failure = f"key reached its {token.deadline:g} s limit; transmission truncated"
            self.advisories.append(f"Transmission {token.seq}: {attempt.failure}")
            self._unkey_cat(token)
        if self.stop_audio is not None:
            self.stop_audio(token)

    def _abandon_key(self, why: str) -> None:
        """Drop a key that will not be handed out.

        A line that does not read low after is fenced, not panicked: this
        transmission is refused and the station carries on. unkey() still
        panics where the line refuses to drop or reads high.
        """
        if self.asynchronous:
            self._unkey_cat()
            return
        try:
            self.unkey()
        except Exception:
            self.line_state = "unconfirmed"
        if self.line_state != "low":
            self.advisories.append("*** PTT OFF NOT CONFIRMED — the keying line was not "
                                   "confirmed low; transmission refused ***")

    def _deadline(self, duration_s: float, settle_s: float, *, limit_s=None) -> float:
        """Per burst, not a flat ceiling.

        shrike derives it this way, and the reason is arithmetic: a flat 30 s cap
        lets a 1.25 s burst whose audio never arrives hold an unmodulated carrier
        for twenty-nine seconds of someone else's channel.
        """
        want = settle_s + duration_s + max(_WATCHDOG_SLACK_S,
                                           _WATCHDOG_FRACTION * duration_s)
        return min(want, self.max_key_s if limit_s is None else limit_s)

    def _clear_key(self) -> None:
        self._keyed.clear()
        self._cancel_watchdog()
        if self._protection is not None:
            self.cat.unprotect(self._protection)
            self._protection = None

    @leased
    def unkey(self, token: KeyToken | None = None) -> None:
        if self.asynchronous:
            self._unkey_cat(token)
            return
        if self.ptt is None:
            self.released_low = None
            return
        with self._lock:
            if token is not None and token.seq != self._seq:
                return
            try:
                self.ptt.assert_(False)
                state = self.ptt.sense()
            except PttError as exc:
                if not self.cast_off():
                    self.panic_unkey(f"the keying line refused to deassert: {exc}")
                return
            if state is None and self.cast_off():
                return
            if state is True:
                self.panic_unkey("the keying line reads high after deassert")
                return
            self.line_state = "low" if state is False else "unconfirmed"
            if self._drive:
                self._drive = "overtaken"
            else:
                if self._keyed.is_set() and state is False:
                    self.advisories.append("PTT OFF -> line (reads low)")
                self._clear_key()
                if state is False:
                    self._return_key()

    # -- panic -------------------------------------------------------------

    def panic_unkey(self, why: str) -> None:
        """Every independent path down, in order, holding no lock.

        No `keyed` guard anywhere on this path: a guard that can suppress the
        panic is not a safety mechanism.
        """
        if self.asynchronous:
            self.advisories.append(f"CAT cleanup requested: {why}; RF state unknown")
            self._drain_cat(stop_audio=True)
            return
        if self.ptt is None:
            self.released_low = None
            return
        if self.fatal is not None and self.operations.active and not self._fatal_handoff:
            self._fatal_handoff = True
            self.fatal(f"panic overlapped an admitted operation: {why}")
        with self._panic_lock:
            first, self._panicked = not self._panicked, True
            self.adrift = False
        if not first:
            # Nothing left to DO: the line is released and the rig is retired.
            # Re-entry is ordinary rather than catastrophic — a watchdog armed
            # before an earlier panic will still fire — so it does not take the
            # process down. But it must still SAY what the first panic found. A
            # bare return dropped that verdict, and `panic()` initialises
            # `confirmed = True` and only clears it by catching this exception:
            # a first panic that never confirmed the transmitter down, followed
            # by the operator's Ctrl-C, exited 0 in silence. Exit 0 is the one
            # status that invites a supervisor to restart into a keyed radio. A
            # panic still RUNNING reads `None` here rather than False, and that
            # case belongs to `panic()`, which exits non-zero on finding one.
            if self._panic_confirmed is False:
                raise StuckTransmitter(
                    f"{why}: an earlier panic never confirmed the transmitter "
                    "is down. Check the radio and remove power.")
            return
        self._retire(why)
        self._cancel_watchdog()
        started = time.monotonic()
        fatal_write(f"!! unkeying: {why}\n".encode())

        line = threading.Thread(target=self._release_line, daemon=True)
        line.start()
        if not sleep_until(lambda: not line.is_alive(), time.monotonic() + RELEASE_BUDGET_S):
            fatal_write(b"   the keying line has not answered; going on to CAT\n")

        # The keying line answers first, because on this station it is the only
        # witness that can answer at all. `release()` reads it back between the
        # clear and the close; a driver reporting the line low is more direct
        # evidence than asking a daemon about a PTT it does not own. CAT stays as
        # the second path for a station wired the other way.
        confirmed = getattr(self.ptt, "released_low", None) is True
        if confirmed:
            fatal_write(b"   keying line reads low\n")
        self.released_low = getattr(self.ptt, "released_low", None)
        self.line_state = "low" if self.released_low is True else "unconfirmed"
        for attempt in range(PANIC_ATTEMPTS):
            backoff = 0.05 * attempt
            if time.monotonic() - started + backoff + 0.4 > PANIC_BUDGET_S:
                break
            if backoff:
                time.sleep(backoff)
            if time.monotonic() - started + 0.4 > PANIC_BUDGET_S:
                break
            try:
                if self.cat is not None and self.cat.emergency_unkey() is False:
                    confirmed = True
                    break
            except (OSError, RigError):
                pass
        self._clear_key()
        if confirmed:
            self._return_key()
        self._panic_confirmed = confirmed
        if not confirmed:
            fatal_write(b"!! UNKEY NOT CONFIRMED. CHECK THE RADIO AND REMOVE POWER.\n")
            if self.cat is not None and not self.cat.reads_ptt:
                # Naming the reason costs one write and stops the loudest message
                # in the program from meaning nothing: this daemon answers `T 0`
                # and `t` with ENAVAIL, so the CAT leg could not have confirmed
                # anything, on this configuration, ever.
                fatal_write(b"   (rigctld has no PTT of its own here, so `t` could "
                            b"not have confirmed it either way)\n")
            raise StuckTransmitter(
                f"{why}: no path confirmed the transmitter is down. "
                "Check the radio and remove power.")
        fatal_write(b"   confirmed down\n")

    def _release_line(self) -> None:
        """The keying line's leg of the ladder, on a thread so it can be left behind.

        `release()` is an ioctl, a readback and a close on a USB serial adapter, and
        an adapter that has stopped answering blocks all three in the kernel with the
        line still asserted — unbounded, uninterruptible, and standing in front of
        the one leg that does not go through it. A `setitimer` bound is no use here:
        `panic()` already has one pending for the deadman and setitimer replaces
        rather than stacks, and the watchdog arrives off the main thread, where no
        handler is installable at all.

        A new thread, which `arm_deadman` avoids on the signal path, because this
        is not the last resort and does not have to be unblockable. On the signal path the
        deadman is still underneath. On the watchdog's there is none — a watchdog
        panic is not a request to end the process — and what must be reached instead
        is CAT.
        """
        if self.ptt is None:
            self.released_low = None
            return
        try:
            self.ptt.release()          # deassert, close, and do not reopen
        except Exception as exc:        # noqa: BLE001 — nothing may escape here
            fatal_write(f"   the keying line could not be released: {exc}\n".encode())

    def panic(self) -> None:
        """The signal path. Unkey first; drain nothing.

        An operator who reached for Ctrl-C is entitled to a dead transmitter and a
        dead process in about a second, whatever rigctld is doing — and that is
        exactly the moment rigctld is least likely to answer. The deadman is armed
        *before* the unkey, because a Python signal handler runs between bytecodes
        and cannot preempt a C extension holding the GIL.

        A second signal while the first panic is still working means the operator
        has asked twice and is done asking — and so does one signal arriving on top
        of a watchdog's panic, which is the emergency this whole path exists for.
        Either way the ladder below is already running and its verdict is not in
        yet, so there is nothing to wait for and nothing that can be called clean.
        """
        global _settled
        if self.asynchronous:
            # A second signal while this branch cleans up or seals is asked again; it never
            # re-arms the deadman or runs the cleanup twice.
            if self._panic_exiting:
                asked_again(None, b"!! asked again during a panic: exiting with the "
                                  b"unkey unconfirmed. CHECK THE RADIO.\n")
            self._panic_exiting = True
            arm_deadman(5.0)
            self._retire("a signal arrived")
            try:
                self._drain_cat(stop_audio=True)
                self.cat.close()
            finally:
                try:
                    seal_recordings("signal")
                finally:
                    os._exit(1)
        # A watchdog's confirmed panic leaves the process running; the first signal
        # after it still settles and seals. Anything else already under way is asked again.
        if self._panic_exiting or self._panicked and self._panic_confirmed is not True:
            asked_again(self._panic_confirmed, b"!! asked again during a panic: exiting with the "
                                               b"unkey unconfirmed. CHECK THE RADIO.\n")
        self._panic_exiting = True
        self._retire("a signal arrived")
        arm_deadman(PANIC_BUDGET_S)
        confirmed = True
        try:
            self.panic_unkey("signal")
        except StuckTransmitter:
            confirmed = False
        # Non-zero on an unconfirmed unkey: exit 0 tells a supervisor everything is
        # well, which is the one status that invites a restart into a keyed radio.
        status = 0 if confirmed else 1
        # The verdict is said (panic_unkey); the deadman now exits with it. Its deadline stays put.
        _settled = (status, b"recording seal cut short\n")
        try:
            seal_recordings("signal")
        finally:
            os._exit(status)

    # -- watchdog ----------------------------------------------------------

    @property
    def key_left_s(self) -> float | None:
        """Seconds until the watchdog ends the transmission on the air, negative past it; None without one."""
        ends = self._key_ends
        return None if ends is None else ends - time.monotonic()

    def _arm_watchdog(self, deadline_s: float, why: str) -> None:
        self._cancel_watchdog()
        t = Timer(deadline_s, self._watchdog_fired, args=(why, deadline_s))
        t.daemon = True
        self._timer, self._key_ends = t, time.monotonic() + deadline_s
        t.start()

    def _cancel_watchdog(self) -> None:
        t, self._timer, self._key_ends = self._timer, None, None
        if t is not None:
            t.cancel()

    def _watchdog_fired(self, why: str, deadline_s: float) -> None:
        try:
            self.panic_unkey(why if self.adrift else f"keyed past {deadline_s:.2f} s ({why})")
        except StuckTransmitter:
            pass      # already reported on fd 2; excepthook would swallow it here

    # -- teardown ----------------------------------------------------------

    def close(self) -> bool | None:
        if self.asynchronous:
            with self._lock:
                self._armed = False
                self._retire("closed")
            self._drain_cat(stop_audio=True)
            self.operations.close(1.5)
            self.ptt.release()
            self.cat.close()
            self.released_low = None
            return None
        # A failed drain can leave PTT up even when no Station fatal handler is
        # installed (CLI and preflight use this object too). Always attempt the
        # bounded line release, and retain the watchdog until a clean drain.
        drain_error = None
        try:
            self.operations.close(self.max_key_s + 5)
        except LeaseTimeout as exc:
            drain_error = exc
            self._retire(f"close timed out: {exc}")

        # Even after a clean drain, a USB ioctl can wedge in release().  Bound
        # this leg so Station.shutdown can reach its deadman and independent CAT
        # unkey path.  Keep the watchdog until the line has actually answered.
        errors: list[Exception] = []

        def release() -> None:
            try:
                if self.ptt is not None:
                    self.ptt.release()
            except Exception as exc:  # noqa: BLE001 — report on the caller
                errors.append(exc)

        line = threading.Thread(target=release, daemon=True)
        line.start()
        if not sleep_until(lambda: not line.is_alive(), time.monotonic() + RELEASE_BUDGET_S):
            self._retire("keying line did not release during close")
            raise LeaseTimeout("keying line did not release during close")
        if errors:
            self._retire(f"keying line release failed during close: {errors[0]}")
            raise LeaseTimeout(f"keying line release failed during close: {errors[0]}")
        self.released_low = getattr(self.ptt, "released_low", None)
        if self.ptt is not None:
            self.line_state = "low" if self.released_low is True else "unconfirmed"
            if self.released_low is not True:
                self._retire("keying line unconfirmed at close")
        if drain_error is not None:
            raise drain_error
        self._clear_key()
        if self.released_low is True:
            self._return_key()
        if self.cat is not None:
            self.cat.close()
        return self.released_low


if os.environ.get("HFMODEM_COEXIST_HARNESS") == "1" and os.environ.get("HFMODEM_COEXIST_INSTRUMENT") == "1":
    from .coexist import instrument_rig
    instrument_rig(Rig)
