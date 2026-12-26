# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Keying the transmitter, and bringing it down.

PTT is a modem control line on a serial port, asserted with one ioctl. On the
FT-891 the CP2105 presents two interfaces: CAT on the first, and the second one's
RTS wired to the rig's PTT input. That split is what lets `rigctld` own the CAT
port exclusively while this module owns the keying line, so there is exactly one
owner of each by construction rather than by convention.

Three things about serial ports will key a radio if you do not know them, and all
three are handled here explicitly rather than inherited.

**Opening a tty raises RTS and DTR.** hamlib carries this in two comments and two
code paths, and the XNU tty layer does it too. So the first ioctl after `open()`
is an unconditional deassert of both lines, before any other configuration. Not
doing this means `arm()` can key the transmitter, and it means anything that
reopens the port mid-session keys it again — which is why `release()` closes and
does not reopen. A "close and reopen to force a deassert" step sounds safe and is
the opposite.

**`HUPCL` governs deassert-on-last-close, and it is not safe to inherit.** hamlib
explicitly clears it (`serial.c`), so a port configured by hamlib and inherited
here would not drop the line when the process dies. We set it, and `CLOCAL` with
it. Note "last close": if anything else holds the port open — a forked child, a
terminal program — our death drops nothing. Hence `O_CLOEXEC`, and the rule that
the station process must not `fork()` without `exec()`.

**`CRTSCTS` gives RTS to the driver as a flow-control signal.** It is cleared, or
the kernel will move the line out from under us.

## What a readback does and does not prove

`sense()` reads `TIOCMGET` on POSIX or `IOCTL_SERIAL_GET_DTRRTS` on Windows,
which return the driver's view of the output lines.
That proves the ioctl was accepted. It does **not** prove a pin moved, that a
cable is attached, or that a rig keyed. The only evidence about the far end is a
CAT readback through `Cat.ptt_state()`, and even that is only as good as the
radio's own reporting.

On Windows pyserial disables RTS/DTR and hardware flow control in the first
DCB, then explicitly clears both outputs. The driver owns the interval between
CreateFile and that DCB; absence of an open transient is unproven on real adapters.
GetCommModemStatus reports inputs only; IOCTL_SERIAL_GET_DTRRTS reads outputs.
The CP2105 supports this IOCTL, and its answer is accurate: the change itself is
asynchronous. EscapeCommFunction returns before the adapter has applied the
change over USB, so a read straight after a clear can find RTS still high. A
Windows readback therefore waits, at most `_READBACK_SETTLE_S`, for the line to
reach its commanded state; a line still in the other state at that bound is a
real failure and is reported as read. An unsupported driver reads as unreadable
and refuses to key.

## Kill path status

Deasserting on our own fd is immediate and reliable. Deasserting **because the
process died** is the only mechanism here that survives SIGKILL, OOM and panic —
and it is **UNPROVEN on this hardware.** `HUPCL` is set, which is necessary and
may not be sufficient: the CP2105 driver's behaviour on last close has not been
measured, and it cannot be measured with a pty, because Darwin returns `ENOTTY`
for `TIOCMGET` on both ends of one. Proving it needs a second USB-serial adapter
with its CTS jumpered to this port's RTS, read from another process. Until that
exists, treat process death as a hope rather than a guarantee, and do not let the
documentation imply otherwise.

Windows has no HUPCL equivalent. Whether a CP210x/FTDI driver lowers RTS when
TerminateProcess closes the handle is unmeasured. The proof needs a second
adapter's CTS wired to this port's RTS, read from another process; com0com can
prove only its own driver's behaviour.
"""
from __future__ import annotations

import re
import os
import stat
import struct
import time
from dataclasses import dataclass
from typing import Callable, Protocol

from . import posix, quiet, serialline, windeadman

fcntl = posix.module("fcntl")
termios = posix.module("termios")

#: The two output lines a serial PTT can use. RTS is the convention here. Windows
#: uses a separate driver mask rather than the POSIX modem-control bits.
_RTS, _DTR = (termios.TIOCM_RTS, termios.TIOCM_DTR) if os.name == "posix" else (None, None)

#: How long a Windows drive may take to complete. On 2026-10-30 the CP2105 still
#: read RTS high straight after a clear, and the FT-891 reported TX0 some 10-20 ms
#: after the unkey.
_READBACK_SETTLE_S = 0.2

#: How long after its longest key a transmitter still up ends a Windows process.
#: The watchdog above it needs this long to unkey and read the line back.
KEY_BACKSTOP_S = 5.0

#: The longest key of a line keyer whose owner names none.
LINE_KEY_S = 55.0


def _settled_outputs(ser, mask: int, want: bool) -> int | None:
    deadline = time.monotonic() + _READBACK_SETTLE_S
    seen = None
    while True:
        state = serialline.read_outputs(ser, max(0.0, deadline - time.monotonic()))
        if state is None:
            return seen
        # A line seen in the wrong state stays the answer; agreement that
        # arrived after the bound confirms nothing.
        late = time.monotonic() > deadline
        if bool(state & mask) is want:
            return seen if late else state
        seen = state
        if late or time.monotonic() >= deadline:
            return seen
        time.sleep(0.002)


#: Keying devices that are no serial port: the CAT connection, and the radio's own VOX.
CAT_DEVICE, VOX_DEVICE = "cat", "vox"


class PttError(Exception):
    """The keying line could not be reached. Always fatal to a transmission."""


class PortHeld(PttError):
    """Another process holds the keying port open."""


class Ptt(Protocol):
    """A transmit-enable line."""

    port: str

    def assert_(self, on: bool) -> None:
        """Key or unkey. Raises `PttError` if the ioctl was refused."""
        ...

    def sense(self) -> bool | None:
        """Our line as the driver reports it; None if unknowable.

        Evidence that the ioctl landed, not that a rig keyed.
        """
        ...

    def release(self) -> None:
        """Drop the line and let go of the port. Never reopens, never raises."""
        ...


def _registered_com(name: str) -> bool:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
            count = winreg.QueryInfoKey(key)[1]
            return any(winreg.EnumValue(key, i)[1].casefold() == name.casefold()
                       for i in range(count))
    except OSError:
        return False


def require_char_device(path: str) -> None:
    """Refuse, loudly and by name, a path with no keying line behind it.

    A stat and not an open, because probing a keying line by opening it asserts
    RTS — that is a key-down. `RtsPtt.open` runs it so a wrong path dies naming
    itself rather than as a failed ioctl, and the transmit tools run it at their
    arm gates, before a session starts: a path that exists on no machine would
    otherwise log a session of carrier without touching the radio.

    On Windows, where os.stat cannot inspect a COM port, the name is looked up
    in HARDWARE\\DEVICEMAP\\SERIALCOMM instead: every serial driver that is up
    registers its port there, com0com's pairs included, which the SetupAPI
    port class and the per-session DOS device names do not reliably show.
    The null device still uses stat.

    Construction stays permissive on purpose: preflight builds an `RtsPtt` on
    whatever the config names and reports the refusal from `open()` as one line
    of its findings, which a constructor that raises would turn into a crash.
    """
    if os.name == "nt" and path.casefold() != os.devnull.casefold():
        name = serialline.device_name(path).removeprefix("\\\\.\\")
        if not re.fullmatch(r"COM[0-9]+", name, re.IGNORECASE):
            raise PttError(f"PTT port {path}: not a COM port or character device")
        if not _registered_com(name):
            raise PttError(f"PTT port {path}: COM port does not exist")
        return
    try:
        mode = os.stat(path).st_mode
    except OSError as exc:
        raise PttError(f"PTT port {path}: {exc.strerror or exc}") from None
    if not stat.S_ISCHR(mode):
        raise PttError(f"PTT port {path} is not a character device")


def arming_refusal(ptt_device: str | None) -> str | None:
    """Why `--arm` must be refused with this keying line, or None to proceed.

    The one gate every transmit tool runs before arming, kept here so the flag
    names, the stat and the refusal wording cannot drift apart per tool — each
    caller keeps its own exit convention and prints what this returns. Without
    `--ptt-device`, an unkey that rigctld never answers leaves the last resort
    nothing to pull down, and the transmitter keyed.
    A stat and never an open, as `require_char_device` says.
    """
    if not ptt_device:
        return ("--arm requires --ptt-device: without the keying line, nothing "
                "can unkey a transmitter once rigctld stops answering")
    if ptt_device in (CAT_DEVICE, VOX_DEVICE):
        return None
    try:
        require_char_device(ptt_device)
    except PttError as exc:
        return (f"REFUSING TO ARM: {exc} — the last-resort unkey would have "
                f"no line to pull down")
    return None


class RtsPtt:
    """RTS on a dedicated serial interface.

    The port is held from `open()` to `release()`. Holding it is deliberate:
    hamlib's model opens the PTT port on the session's *first* key-down, so the
    connect burst — the one burst a called station has to lock onto — pays a
    serial open that no later burst does. Here that cost is paid at arm time.

    `open()` refuses a path that is not a character device before touching it,
    so a wrong port dies naming itself instead of as a failed ioctl.
    """

    def __init__(self, port: str, *, line: str = "rts", max_key_s: float | None = None) -> None:
        if line not in ("rts", "dtr"):
            raise ValueError(f"line must be rts or dtr, got {line!r}")
        self.port = port
        #: The longest key its owner allows; None where the owner arms the Windows deadman itself.
        self.max_key_s = max_key_s
        self._line = line
        self._serial = None
        self._deadman_token = None
        self._key_lease = None
        self._bit = _RTS if line == "rts" else _DTR
        self._fd: int | None = None
        self._commanded = False

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> None:
        """Open with both lines down; POSIX also sets hangup-on-last-close."""
        quiet.check(PttError)
        if os.name == "nt":
            self._open_windows()
            return
        if self._fd is not None:
            return
        require_char_device(self.port)
        try:
            fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError as exc:
            refusal = PortHeld if serialline.held(exc) else PttError
            raise refusal(f"cannot open PTT port {self.port}: {exc}") from None
        try:
            # Before anything else. The open itself has already raised these.
            self._clear(fd, _RTS | _DTR)
            self._configure(fd)
            self._clear(fd, _RTS | _DTR)
        except Exception:
            # This close runs only when an ioctl has already failed — an
            # adapter dying mid-open — which is exactly when a close plausibly
            # raises OSError too. Bare, that OSError replaced the PttError and
            # escaped every `except PttError` in the never-raises contract.
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        self._fd = fd

    def _open_windows(self, *, cleanup: bool = False) -> None:
        quiet.check(PttError)
        if self._serial is not None:
            return
        require_char_device(self.port)
        import serial

        ser = token = None
        try:
            if not cleanup:
                posix.require_native_deadman()
            serialline.require_role(self.port, 'ptt')
            ser = serialline.open_port(serial.Serial, self.port, baudrate=9600,
                                       rts=False, dtr=False, write_timeout=0.25)
            token = windeadman.register_handle(ser._port_handle)
            serialline.drive(ser, 'rts', False)
            serialline.drive(ser, 'dtr', False)
        except (OSError, serial.SerialException) as exc:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
                else:
                    windeadman.unregister_handle(token)
            refusal = PortHeld if serialline.held(exc.__cause__ or exc) else PttError
            raise refusal(f"cannot open PTT port {self.port}: {exc}") from None
        self._serial, self._deadman_token = ser, token
        self._commanded = False

    def _configure(self, fd: int) -> None:
        try:
            attrs = termios.tcgetattr(fd)
        except termios.error as exc:
            raise PttError(f"{self.port} is not a tty: {exc}") from None
        cflag = attrs[2]
        cflag &= ~termios.CRTSCTS      # or the driver owns RTS
        cflag |= termios.HUPCL         # drop the lines on last close
        cflag |= termios.CLOCAL        # no modem-control on open/read
        attrs[2] = cflag
        # `termios.error` subclasses Exception, not OSError: left bare, it
        # sails past `except PttError` in every caller that trusts the
        # never-raises contract, `drop_rts` first among them.
        try:
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
        except termios.error as exc:
            raise PttError(f"cannot configure {self.port}: {exc}") from None

    #: What the lines read after the last `release()`: True when the driver
    #: confirmed *both* output lines low — the release clears RTS and DTR
    #: together, so a rig keyed by either is covered, and a DTR-keyed rig is
    #: never proved down off the one pin that did not key it. False when either
    #: read high, the readback was refused, *or* the deassert itself was; None
    #: until a release has happened. Unreadable and refused collapse into False
    #: deliberately — only a positive answer is confirmation, and a driver that
    #: will not answer the output readback has not given one, so there is no third
    #: state for a caller to get wrong on the one path where being wrong keys a
    #: transmitter. The panic path needs that answer from *this* line rather
    #: than from CAT, because on the only daemon configuration this station
    #: accepts, rigctld owns no PTT and answers `t` with ENAVAIL — so the CAT leg
    #: could never confirm anything, and the loudest message in the program fired
    #: on every ordinary shutdown.
    released_low: bool | None = None

    def release(self) -> None:
        """Deassert both lines, read them back, then close. **Never reopens** — a
        reopen raises RTS — and **never raises**: it is the last act on a port
        whose adapter may already be gone, and the callers that reach it from
        `finally` and atexit have their own account of the failure to protect.
        A deassert the driver refuses collapses into `released_low = False`,
        the same collapse an unreadable readback gets.

        The readback happens between the clear and the close because that is the
        only moment it can: it needs the descriptor, and the descriptor is gone
        a line later. It covers RTS and DTR both, since both were cleared and
        either can be the one wired to PTT — which line keys a given rig is a
        measurement (2026-07-30: this station's receiver went deaf on RTS and
        not on DTR), not something this readback may assume.
        """
        if os.name == "nt":
            ser, self._serial = self._serial, None
            if ser is None:
                return
            token, self._deadman_token = self._deadman_token, None
            self.released_low = False
            try:
                cleared = True
                for line in ("rts", "dtr"):
                    try:
                        serialline.drive(ser, line, False)
                    except Exception:
                        cleared = False
                state = _settled_outputs(ser, serialline.SERIAL_RTS_STATE
                                         | serialline.SERIAL_DTR_STATE, False)
                self.released_low = (cleared and state is not None
                                     and not state & (serialline.SERIAL_RTS_STATE
                                                      | serialline.SERIAL_DTR_STATE))
            except Exception:
                pass
            finally:
                closed = False
                try:
                    ser.close()
                except Exception:
                    pass
                else:
                    closed = True
                if closed or self.released_low is True:
                    windeadman.unregister_handle(token)
                if self.released_low is True:
                    self._release_key_lease()
            return
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            try:
                self._clear(fd, _RTS | _DTR)
            except PttError:
                self.released_low = False   # a refused deassert confirmed nothing
            else:
                self.released_low = self._sense_fd(fd, _RTS | _DTR) is False
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    # -- the line ----------------------------------------------------------

    def assert_(self, on: bool) -> None:
        if on:
            quiet.check(PttError)
        if os.name == "nt":
            if self._serial is None:
                raise PttError(f"{self.port} is not open")
            import serial
            try:
                if on:
                    posix.require_native_deadman()
                    if self._key_lease is None:
                        watchdog = posix._windows_deadman
                        if self.max_key_s is None and watchdog.armed:
                            token = watchdog.borrow(0, armed=True)
                        else:
                            token = watchdog.borrow_key((self.max_key_s or LINE_KEY_S) + KEY_BACKSTOP_S)
                        self._key_lease = (watchdog, token)
                    posix.require_native_deadman(armed=True)
                    try:
                        posix.submit_native_key(serialline.drive, self._serial, self._line, True,
                                                undo=self._lower_refused)
                    except BaseException:
                        if self.sense() is False:
                            self._release_key_lease()
                        raise
                else:
                    serialline.drive(self._serial, self._line, False)
            except (OSError, serial.SerialException) as exc:
                raise PttError(f"cannot drive PTT port {self.port}: {exc}") from None
            self._commanded = on
            return
        if self._fd is None:
            raise PttError(f"{self.port} is not open")
        if on:
            self._set(self._fd, self._bit)
        else:
            self._clear(self._fd, self._bit)

    def _release_key_lease(self):
        if self._key_lease is not None:
            watchdog, token = self._key_lease
            watchdog.release(token)
            self._key_lease = None

    def _lower_refused(self) -> None:
        # The key window refused an ON the driver may already hold. The caller's
        # own unkey still follows the refusal and reads the line back.
        try:
            serialline.drive(self._serial, self._line, False)
        except Exception:
            pass

    def sense(self) -> bool | None:
        """The configured output as the driver reports it; None if unreadable or closed."""
        if os.name == "nt":
            if self._serial is None:
                return None
            bit = (serialline.SERIAL_RTS_STATE if self._line == "rts"
                   else serialline.SERIAL_DTR_STATE)
            state = _settled_outputs(self._serial, bit, self._commanded)
            high = bool(state & bit) if state is not None else None
            if high is False and not self._commanded:
                self._release_key_lease()
            return high
        if self._fd is None:
            return None
        return self._sense_fd(self._fd)

    def _sense_fd(self, fd: int, bits: int | None = None) -> bool | None:
        try:
            packed = fcntl.ioctl(fd, termios.TIOCMGET, struct.pack("I", 0))
        except OSError:
            return None
        return bool(struct.unpack("I", packed)[0]
                    & (self._bit if bits is None else bits))

    # -- ioctls ------------------------------------------------------------

    @staticmethod
    def _set(fd: int, bits: int) -> None:
        quiet.check(PttError)
        try:
            fcntl.ioctl(fd, termios.TIOCMBIS, struct.pack("I", bits))
        except OSError as exc:
            raise PttError(f"TIOCMBIS failed: {exc}") from None

    @staticmethod
    def _clear(fd: int, bits: int) -> None:
        try:
            fcntl.ioctl(fd, termios.TIOCMBIC, struct.pack("I", bits))
        except OSError as exc:
            raise PttError(f"TIOCMBIC failed: {exc}") from None

    def __repr__(self) -> str:
        closed = self._serial is None if os.name == "nt" else self._fd is None
        if closed:
            state = "closed"
        else:
            sensed = self.sense()
            state = "unknown" if sensed is None else ("asserted" if sensed else "down")
        return f"RtsPtt({self.port!r}, {state})"


#: Daemon money. An unkey may spend this long asking a transport before the
#: verdict has to come from somewhere else; the key-up clock below is tighter
#: because failing a key-up costs a burst where failing it quietly costs the
#: slot. One pair of numbers for every modem — each of the three keying paths
#: once carried its own answer, and the answers diverged by accident. These are
#: the bridge's, the pair most recently sized against a real incident: on
#: 2026-07-28 an unkey spent three seconds waiting on one blocked read and so
#: asked exactly once in six — a budget spent that way is a single attempt
#: wearing a retry loop's clothes, and it held an FT-891 keyed 7.84 s past its
#: last sample.
UNKEY_BUDGET_S = 6.0
KEY_BUDGET_S = 3.0
#: Unlike ``T 0``, re-sending ``T 1`` is not free: a rig that answered a refusal
#: has answered, and asking it fifteen more times inside the budget -- the loop
#: sleeps 0.2 s a pass -- buries the
#: refusal it already gave in its own log. Three passes covers a dropped packet
#: or a serial line busy with the last command, which is what a retry is for.
KEY_TRIES = 3


@dataclass(slots=True)
class Attempt:
    """One drive of a transport, reported as what was read back, never what was sent.

    ``confirmed`` — the far end was read back in the commanded state. ``taken`` —
    the transport accepted the command and nothing on that path can read the
    result; real for a one-shot whose whole verdict is its exit status, and said
    out loud rather than dressed as confirmation. ``failed`` carries the split
    the ladder turns on: ``quiet`` is a transport that did not answer — refused,
    silent, cut off mid-verdict — where not-quiet is a transport that answered
    and reported the rig still up, which is worth asking again. ``why`` is one
    sentence naming the failure; ``detail`` is the wire record behind it — the
    bytes or argv, per-read timings, errno, exit status — the instrument that can
    say afterwards which way a daemon went, where the 2026-08-09 log's one
    sentence covered half a dozen failures and grew two days of theory.
    """

    verdict: str                # "confirmed" | "taken" | "failed"
    why: str = ""
    detail: str = ""
    state: bool | None = None   # PTT as read back, where the transport can ask
    state_read: bool = False
    quiet: bool = False


class LineTransport:
    """RTS on a port this process holds: one ioctl, and the driver's own readback.

    Not paced — there is no reply to wait for, and repeating an ioctl the driver
    already applied would only spend time with the rig up — and never the drop
    rung's target: `drop_rts` OPENS a port to work, an open raises RTS, and this
    port is already open with the descriptor in hand.
    """

    place = "line"
    peer = "the keying line"
    paced = False
    reads_back = True

    def __init__(self, device: str, *, line: str = "rts", max_key_s: float | None = None) -> None:
        self.device = device
        self._ptt = RtsPtt(device, line=line, max_key_s=max_key_s)

    def arm(self) -> None:
        self._ptt.open()

    def sense(self) -> bool | None:
        return self._ptt.sense()

    @property
    def released_low(self) -> bool | None:
        """The driver's readback recorded when the port was handed back."""
        return self._ptt.released_low

    def drive(self, on: bool, timeout: float | None = None, *,
              confirm_silence: bool = True) -> Attempt:
        try:
            self._ptt.assert_(on)
            state = self._ptt.sense()
        except PttError as exc:
            return Attempt("failed", detail=str(exc), quiet=True)
        if state is on:
            return Attempt("confirmed", state=state, state_read=True)
        return Attempt("failed", state=state, state_read=state is not None)

    def release(self) -> bool | None:
        self._ptt.release()
        return self._ptt.released_low


def alarm_unconfirmed_unkey(alarm: Callable[[str], None], detail: str) -> None:
    """One escalation for an unconfirmed OFF, whether keyed by line or CAT."""
    alarm(f"*** {detail}; TRANSMITTER MAY BE STUCK. Unkey it manually now. ***")


class Keyer:
    #: Whether `key` returns with the radio's switching time already given.
    settled = False

    def __init__(self, transport, log: Callable[[str], None],
                 alarm: Callable[[str], None] | None = None, *,
                 abort: Callable[[], bool] | None = None,
                 on_retire: Callable[[], None] | None = None) -> None:
        self.transport = transport
        self._log = log
        self._alarm = alarm if alarm is not None else log
        self._abort = abort
        self._on_retire = on_retire
        self.must_retire = False
        self.released_low: bool | None = None
        self.last_key: Attempt | None = None
        self.last_drive: Attempt | None = None
        self.last_on: bool | None = None
        self._armed = False
        self._closed = False
        self._unkeys = 0

    def _aborted(self) -> bool:
        return self._closed or (self._abort is not None and self._abort())

    def arm(self) -> None:
        if self.must_retire or self._aborted():
            raise PttError("the keying line has been retired")
        if self._armed:
            return
        try:
            self.transport.arm()
            state = self.transport.sense()
            self.last_on = False
            self.last_drive = Attempt(
                "confirmed" if state is False else "failed",
                state=state, state_read=state is not None)
            if state is not False:
                raise PttError("keying line not confirmed low at arm")
            if self.must_retire or self._aborted():
                raise PttError("arming overtaken by stop")
            self._armed = True
        except BaseException:
            self._retire()
            self.hand_back()
            raise
        self._log(f"PTT is the keying line on {self.transport.device}; "
                  f"CAT tunes only")

    def _retire(self) -> None:
        self.must_retire = True
        if self._on_retire is not None:
            self._on_retire()

    def _drive(self, on: bool) -> Attempt:
        self.last_on = on
        self.last_drive = self.transport.drive(on)
        return self.last_drive

    def key(self, on: bool, note: str = "") -> bool:
        if not on:
            return self.unkey()
        self.last_key = None
        if self.must_retire or self._aborted() or not self._armed:
            return False
        unkeys = self._unkeys
        a = self._drive(True)
        self.last_key = a
        if self.must_retire or self._aborted() or unkeys != self._unkeys:
            self._retire()
            self.unkey()
            return False
        tag = f" ({note})" if note else ""
        if a.verdict == "confirmed" and a.state_read and a.state is True:
            self._log(f"PTT ON -> line{tag}")
            return True
        if a.detail:
            self._alarm(f"keying line: {a.detail}")
        self._alarm(f"*** PTT ON NOT CONFIRMED — the line did not go high; "
                    f"NOT TRANSMITTING{tag}; dropping PTT to be sure ***")
        self.unkey()
        return False

    def unkey(self) -> bool:
        self._unkeys += 1
        if not self._armed:
            return not self.must_retire
        a = self._drive(False)
        if a.verdict == "confirmed" and a.state_read and a.state is False:
            self._log("PTT OFF -> line (reads low)")
            return True
        if a.detail:
            self._alarm(f"keying line: {a.detail}")
        alarm_unconfirmed_unkey(self._alarm, "PTT OFF NOT CONFIRMED — the line will not go low")
        self._retire()
        return False

    def hand_back(self) -> None:
        self._closed = True
        self._armed = False
        low = self.transport.release()
        self.released_low = low
        if low is None:
            return
        self.last_on = False
        self.last_drive = Attempt("confirmed" if low else "failed",
                                  state=False if low else None, state_read=bool(low))
        if low:
            self._log("keying line handed back — reads LOW (PTT down)")
        else:
            self._retire()
            self._alarm("*** keying line handed back NOT CONFIRMED LOW — "
                        "THE TRANSMITTER MAY STILL BE UP ***")


class LineKeyer(Keyer):
    def __init__(self, device: str, log: Callable[[str], None],
                 alarm: Callable[[str], None] | None = None, *,
                 line: str = "rts", max_key_s: float | None = None,
                 abort: Callable[[], bool] | None = None,
                 on_retire: Callable[[], None] | None = None) -> None:
        super().__init__(LineTransport(device, line=line, max_key_s=max_key_s or LINE_KEY_S), log, alarm,
                         abort=abort, on_retire=on_retire)
        self.device = device


#: A CP2105 enumerates one device node per interface, distinguished by a trailing
#: interface letter and index on a shared serial number: `...usbserial-<serial>B0`
#: carries CAT (Enhanced), `...B1`'s RTS is the rig's PTT input (Standard).
#:
#: The pattern is deliberately narrow. A looser rule that advanced any trailing
#: digit would turn `/dev/ttyUSB0` into `/dev/ttyUSB1`, and on Linux those are two
#: *different adapters* — quite possibly another radio's CAT port. Pointing a
#: keying line at hardware nobody asked about is worse than refusing to guess.
_CP210X = re.compile(r"^(?P<head>.*usbserial-[0-9A-Za-z]+B)(?P<iface>\d)$")


def derive_ptt_port(cat_port: str) -> str:
    """The PTT interface of a two-interface adapter, given its CAT interface.

    Only derives for the naming convention it recognises; anything else must be
    named explicitly. Even when it does derive, the result is a suggestion a human
    should confirm — the arm gate proves the line before anything transmits.
    """
    m = _CP210X.match(cat_port or "")
    if m:
        return f"{m['head']}{int(m['iface']) + 1}"
    raise ValueError(
        f"cannot derive a PTT port from {cat_port!r} — name the keying port "
        "explicitly. A wrong guess can key a different radio.")


def drop_rts(device: str | None, log: Callable[[str], None]) -> bool:
    """Take the keying line down without asking a daemon to. True when it reads low.

    The escape hatch from a key that went through hamlib. A daemon can stop
    answering while the radio transmits, though it answers every request with the
    transmitter down. The path that has to work when the
    daemon has stopped answering must not travel the link that fails only then,
    and this one does not: `RtsPtt.open` deasserts before it does anything else,
    and `release` deasserts again, reads the line back, and closes.

    Never raises. It runs after everything else has already failed, and an exception
    here would lose the caller's own account of why. `release` shares the promise,
    so an adapter that vanishes between the open and the deassert is a False and a
    log line, not a traceback over the original failure.

    Both output lines are taken down and both are read back: which one is wired to
    PTT differs per rig, and a rig keyed by DTR must not be proved down off RTS.

    Only for that case. Opening the port is what makes this work and also what makes
    it unsuitable as a routine unkey: a station that owns its keying line should hold
    an `RtsPtt` open and use `assert_` instead.
    """
    if not device:
        log("no PTT device known — cannot take the keying line down directly")
        return False
    ptt = RtsPtt(device)
    try:
        if os.name == 'nt':
            # Missing TX protection must not disable the last-resort OFF path.
            # assert_(True) still checks protection on this handle.
            ptt._open_windows(cleanup=True)
        else:
            ptt.open()
    except PttError as exc:
        log(f"keying line: {exc}")
        return False
    ptt.release()
    # Two verdicts, two stems: the failure is read at the moment a transmitter
    # may be stuck, and it must not open by asserting the outcome it retracts.
    if ptt.released_low:
        log(f"keying line on {device} taken down directly — RTS and DTR read "
            f"LOW (PTT down)")
        return True
    log(f"NOT CONFIRMED LOW: the keying line on {device} was commanded down "
        f"but did not read back low — the transmitter may still be keyed")
    return False


def drop_unheld_line(device: str | None, log: Callable[[str], None]) -> bool:
    """Take down a keying line this process does not hold; True when it reads low.

    The one route a modem has to `drop_rts`: a caller with no line open (disarmed,
    or handed back) may still be asked to make sure. No device named means no line
    this process could have raised, so there is nothing to take down.
    """
    return drop_rts(device, log) if device not in (None, "", CAT_DEVICE, VOX_DEVICE) else True


if os.environ.get("HFMODEM_COEXIST_HARNESS") == "1" and os.environ.get("HFMODEM_COEXIST_INSTRUMENT") == "1":
    from .coexist import instrument_ptt
    instrument_ptt(RtsPtt)
