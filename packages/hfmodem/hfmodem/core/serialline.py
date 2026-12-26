# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Serial byte I/O without exposing platform handles to CAT.

On Windows `rts` and `dtr` are set before `open()` so pyserial's first
SetCommState writes them disabled. CreateFile precedes that call, and what the
driver does with the lines in between is its own. A CP210x or FTDI adapter
is unmeasured until the rig-attached open test.
"""
from __future__ import annotations

import errno
import os
import re
import select
import time
import weakref

from . import posix

fcntl = posix.module('fcntl')
termios = posix.module('termios')


def device_name(port):
    if os.name == 'nt':
        match = re.fullmatch(r'(?:\\\\\.\\)?COM([0-9]+)', port, re.IGNORECASE)
        if match:
            return '\\\\.\\COM' + match[1]
    return port


def same_port(a, b):
    if os.name == 'nt':
        return device_name(a).casefold() == device_name(b).casefold()
    # macOS gives each adapter two names, one for calling out and one for waiting on carrier.
    a, b = (os.path.realpath(port).replace('/dev/tty.', '/dev/cu.') for port in (a, b))
    return a == b


def require_role(port, role):
    """Validate a manual Windows CP2105 selection without opening it.

    The Enhanced interface (0) carries CAT/flow control; Standard (1) is
    the dedicated PTT interface. Use USB identity, never friendly-name guesses.
    pyserial's SetupAPI enumeration exposes MI in the location suffix.
    Other adapters keep their explicitly configured RTS/DTR/CAT profiles;
    this does not assert any driver's physical line or close behaviour.
    """
    if role not in ('cat', 'ptt'):
        raise ValueError('unknown serial role')
    if os.name != 'nt':
        return
    from serial.tools import list_ports
    matches = [p for p in list_ports.comports() if same_port(port, p.device)]
    if len(matches) > 1:
        raise OSError(f'serial role identity ambiguous for {port}')
    if not matches:
        raise OSError(f'serial role identity unavailable for {port}')
    device = matches[0]
    if device.vid is None or device.pid is None:
        raise OSError(f'serial role identity unavailable for {port}: missing USB VID/PID')
    if (device.vid, device.pid) != (0x10c4, 0xea70):
        return device
    interface = re.search(r':[^:.]+\.([01])$', device.location or '')
    expected = '0' if role == 'cat' else '1'
    if interface is None or interface[1] != expected:
        raise OSError(f'serial role mismatch for {port}: {role} requires CP2105 '
                      + ('Enhanced' if role == 'cat' else 'Standard') + ' interface')
    return device


def require_roles(cat_port, ptt_port):
    """Check both roles and a dual-interface adapter's parent identity."""
    if os.name != 'nt':
        return
    if cat_port and ptt_port and same_port(cat_port, ptt_port):
        raise OSError('CAT and PTT must not share a serial port')
    cat = require_role(cat_port, 'cat') if cat_port else None
    ptt = require_role(ptt_port, 'ptt') if ptt_port else None
    if cat is not None and ptt is not None and all(
            (p.vid, p.pid) == (0x10c4, 0xea70) for p in (cat, ptt)):
        if not cat.serial_number or cat.serial_number != ptt.serial_number:
            raise OSError('serial role pair has missing or different CP2105 USB identities')


#: Bounds the driver-owned interval of a Windows open; an open is milliseconds.
OPEN_GUARD_S = 5.0


def open_port(factory, port, *, baudrate, rts, dtr, write_timeout, stopbits=1):
    if os.name != 'nt':
        return _open_port(factory, port, baudrate=baudrate, rts=rts, dtr=dtr,
                          write_timeout=write_timeout, stopbits=stopbits)
    if rts or dtr:
        # A raised line is a key-up, and those go through drive() in a key window.
        raise OSError('a Windows serial port opens with RTS and DTR low')
    with posix.open_guard(OPEN_GUARD_S):
        return _open_port(factory, port, baudrate=baudrate, rts=False, dtr=False,
                          write_timeout=write_timeout, stopbits=stopbits)


def held(exc):
    """Whether an open was refused because another process holds the port:
    access denied on Windows, whose serial ports are exclusive, and EBUSY
    from a POSIX port under TIOCEXCL."""
    if os.name == 'nt':
        return getattr(exc, 'winerror', None) == 5 or 'PermissionError(13,' in str(exc)
    return getattr(exc, 'errno', None) == errno.EBUSY


def _open_port(factory, port, *, baudrate, rts, dtr, write_timeout, stopbits):
    options = dict(rtscts=False, dsrdtr=False) if os.name == 'nt' else {}
    ser = factory(port=None, baudrate=baudrate, bytesize=8, parity='N',
                  stopbits=stopbits, timeout=0, write_timeout=write_timeout, **options)
    try:
        ser.rts, ser.dtr = rts, dtr
        ser.port = device_name(port)
        try:
            ser.open()
        except OSError as exc:
            if os.name == 'nt' and held(exc):
                deadline = time.monotonic() + 1
                from . import winproc
                raise type(exc)(winproc.port_refusal(port, deadline=deadline)) from exc
            raise
        if os.name == 'posix':
            fcntl.ioctl(ser.fileno(), termios.TIOCEXCL)
            os.set_blocking(ser.fileno(), False)
        else:
            from . import winproc
            try:
                retire = winproc.record_port(ser.port)
            except winproc.ClaimError as exc:
                raise OSError(f'cannot record {port} holder: {exc}') from exc
            if retire is not None:
                finalized = weakref.finalize(ser, retire)
                close = ser.close
                def close_port():
                    close()
                    finalized()
                ser.close = close_port
    except BaseException:
        if os.name == 'nt':
            try:
                ser.close()
            except Exception:
                pass
        else:
            ser.close()
        raise
    return ser


_ESCAPE = {('rts', True): 3, ('rts', False): 4, ('dtr', True): 5, ('dtr', False): 6}
IOCTL_SERIAL_GET_DTRRTS = 0x1B0078
SERIAL_DTR_STATE, SERIAL_RTS_STATE = 1, 2
_pending_readbacks = []


class _ReadbackRequest:
    __slots__ = ('overlapped', 'state', 'returned', 'abandoned')

    def __init__(self, overlapped, state, returned):
        self.overlapped = overlapped
        self.state = state
        self.returned = returned
        self.abandoned = False


def drive(ser, line, on):
    """Set RTS or DTR, raising when the driver refuses.

    pyserial's Windows setters discard EscapeCommFunction's result, so a refused
    clear would pass for an accepted one. Windows only; POSIX keying is ptt.py's.
    Raising a line is a key-up, whoever asks: the only way to the driver is the
    native deadman's gate, which admits it inside a live key window alone."""
    import ctypes

    if on:
        accepted = posix.key_line(ser._port_handle, _ESCAPE[line, True])
    else:
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        accepted = kernel32.EscapeCommFunction(ctypes.c_void_p(ser._port_handle), _ESCAPE[line, False])
    if not accepted:
        raise ctypes.WinError(ctypes.get_last_error())
    # These are DCB inputs, not output readback. Timeout/baud reconfiguration
    # calls SetCommState outside the gate; it must always carry disabled lines.
    setattr(ser, '_' + line + '_state', False)


def read_outputs(ser, wait_s=0.25):
    """Windows driver's DTR/RTS mask, or None when it cannot be read within `wait_s`."""
    for request in tuple(_pending_readbacks):
        if request.abandoned and request.overlapped.Internal != 0x103:  # STATUS_PENDING
            try:
                _pending_readbacks.remove(request)
            except ValueError:
                pass
    handle = getattr(ser, '_port_handle', None)
    if not handle or handle == -1:
        return None
    import ctypes
    from serial.win32 import OVERLAPPED

    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    pointer, ulong = ctypes.c_void_p, ctypes.c_uint32
    kernel32.CreateEventW.argtypes = [pointer, ctypes.c_int, ctypes.c_int, pointer]
    kernel32.CreateEventW.restype = pointer
    kernel32.DeviceIoControl.argtypes = [pointer, ulong, pointer, ulong, pointer,
                                        ulong, pointer, pointer]
    kernel32.GetOverlappedResult.argtypes = [pointer, pointer, pointer, ctypes.c_int]
    kernel32.WaitForSingleObject.argtypes = [pointer, ulong]
    kernel32.WaitForSingleObject.restype = ulong
    kernel32.CancelIoEx.argtypes = [pointer, pointer]
    kernel32.CloseHandle.argtypes = [pointer]
    overlapped, state, returned = OVERLAPPED(), ulong(), ulong()
    request = _ReadbackRequest(overlapped, state, returned)
    event, pending = None, False
    try:
        event = kernel32.CreateEventW(None, True, False, None)
        if not event:
            return None
        overlapped.hEvent = event
        _pending_readbacks.append(request)
        pending = True
        if not kernel32.DeviceIoControl(handle, IOCTL_SERIAL_GET_DTRRTS, None, 0,
                                        ctypes.byref(state), 4, ctypes.byref(returned),
                                        ctypes.byref(overlapped)):
            if ctypes.get_last_error() != 997:  # ERROR_IO_PENDING
                pending = False
                _pending_readbacks.remove(request)
                return None
            if kernel32.WaitForSingleObject(event, max(0, int(wait_s * 1000))) != 0:
                return None
        completed = kernel32.GetOverlappedResult(handle, ctypes.byref(overlapped),
                                                ctypes.byref(returned), False)
        pending = False
        _pending_readbacks.remove(request)
        if not completed:
            return None
        return state.value if returned.value == 4 else None
    except OSError:
        return None
    finally:
        if pending:
            # Cancellation requests completion; it does not wait for driver writes.
            try:
                kernel32.CancelIoEx(handle, ctypes.byref(overlapped))
            except OSError:
                pass
            request.abandoned = True
        if event:
            try:
                kernel32.CloseHandle(event)
            except OSError:
                pass


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('CAT deadline expired')
    return remaining


def _set_timeout(ser, name, value):
    """Change only COMMTIMEOUTS. pyserial's setters also rewrite the DCB,
    which would lower a deliberately high CAT line even with our low cache.
    Keep pyserial's timeout cache in step for its read/write completion logic.
    """
    import ctypes
    from serial.win32 import COMMTIMEOUTS, SetCommTimeouts

    read = value if name == 'timeout' else ser.timeout
    write = value if name == 'write_timeout' else ser.write_timeout
    timeouts = COMMTIMEOUTS()
    if read == 0:
        timeouts.ReadIntervalTimeout = 0xffffffff
    elif read is not None:
        timeouts.ReadTotalTimeoutConstant = max(int(read * 1000), 1)
    interval = getattr(ser, '_inter_byte_timeout', None)
    if read != 0 and interval is not None:
        timeouts.ReadIntervalTimeout = max(int(interval * 1000), 1)
    if write == 0:
        timeouts.WriteTotalTimeoutConstant = 0xffffffff
    elif write is not None:
        timeouts.WriteTotalTimeoutConstant = max(int(write * 1000), 1)
    if not SetCommTimeouts(ser._port_handle, ctypes.byref(timeouts)):
        raise ctypes.WinError(ctypes.get_last_error())
    setattr(ser, '_' + name, value)


def write(ser, raw, deadline):
    if os.name == 'nt':
        remaining = _remaining(deadline)
        if ser.write_timeout != remaining:
            _set_timeout(ser, 'write_timeout', remaining)
        if ser.write(raw) != len(raw):
            raise OSError('CAT short write')
        return
    while raw:
        _remaining(deadline)
        _, writable, _ = select.select([], [ser.fileno()], [], min(0.01, _remaining(deadline)))
        if not writable:
            continue
        try:
            count = os.write(ser.fileno(), raw)
        except BlockingIOError:
            continue
        if count <= 0:
            raise OSError('CAT write made no progress')
        raw = raw[count:]


def read(ser, wait):
    wait = max(0, wait)
    if os.name == 'nt':
        if ser.timeout != wait:
            _set_timeout(ser, 'timeout', wait)
        chunk = ser.read(1)
        if not chunk:
            return b''
        waiting = ser.in_waiting
        if waiting:
            if ser.timeout != 0:
                _set_timeout(ser, 'timeout', 0)
            chunk += ser.read(waiting)
        return chunk
    readable, _, _ = select.select([ser.fileno()], [], [], wait)
    if not readable:
        return b''
    chunk = os.read(ser.fileno(), 4096)
    if not chunk:
        raise EOFError('CAT serial disconnected')
    return chunk
