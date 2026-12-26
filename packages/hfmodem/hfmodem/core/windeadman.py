# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A process deadman prepared before Windows can touch a keying line.

Arming publishes one 64-bit interrupt-time deadline shared by both deadmen.
A precreated reentrant lock serializes deadline changes with every key-up.
The native backstop never takes this lock and still contains a stalled key-up. Arming starts no thread; same-thread signal cleanup can
reenter the deadline lock.

A key-up happens only inside a key window. submit_key holds the deadline lock,
checks live protection and publishes the unwind deadline as a second native
word, the permit. The line ioctl that raises RTS or DTR is reached only through
a native gate, which reads the permit and the interrupt clock and enters the
driver with a native in-flight count. No permit, a revoked one, or one
within 50 ms of expiry refuses admission. A thread suspended after that check
rechecks on return and clears its own late key before dropping the count.
Expiry clears independently and again after the count drains. A cancellation, stop or rearm
inside the window revokes the permit at once; the cancellation is recorded
without clearing native protection. The window then seals itself or refuses:
a refused key is lowered before the window closes, with the deadline retained.
Polling keeps Event locks out of the possibly interrupted arming caller. It
wakes every 50 ms, or at the deadline when that is sooner: a budget is seconds,
so noticing an arm late by 50 ms costs nothing, and a modem's decoder does not
pay a GIL handoff every few milliseconds for a timer that is almost never armed.
On Windows AMD64 a private native pool checks that word at a nominal 20 ms
interval. Termination at deadline + 0.25 s requires drained ON gates and a subsequent
confirmed socket OFF dispatch; unconfirmed OFF retries have a deadline + 2 s hard ceiling. This
works during finalization or while an extension holds the GIL. The native callback clears the in-flight serial line
on every expiry tick; termination also closes our handles. com0com lowers CTS about 1 ms after
TerminateProcess; the FT-891's CP2105 (driver 11.2.0.167) returned TX0 after
12.5–13.9 ms in the keyed run on 2026-10-30.
FTDI adapters are unmeasured.
If the backstop is unavailable, the Python worker remains for cleanup, but
Windows transmit admission refuses to open PTT or submit a key-up.
A timer whose expiry has already committed cannot be revoked: it is ending
the process, even if a caller subsequently cancels or replaces the deadline.

This ends our process; child containment belongs to the lifecycle owner's Job.
"""
from __future__ import annotations

import os
import ctypes
from contextlib import contextmanager
import math
import platform
import socket
import sys
import threading
import time
import warnings


_handles = ()
_handles_lock = threading.Lock()
_CLEAR_TIMEOUT = 0.1
_BACKSTOP_GRACE = 0.25
# Bound a wedged ON sender while allowing ordinary preemption to release its
# native lock. Measured from committed expiry, never extended by retries.
_RIG_OFF_CEILING = 2.0
_PERIOD_MS = 20
_TICKS_PER_SECOND = 10_000_000
_INTERRUPT_TIME = 0x7FFE0008
#: The gate refuses a permit this close to expiry. The shared clock it reads can
#: be a timer tick (15.6 ms) stale, and the driver call still has to be entered.
_KEY_MARGIN = 0.05
_REFUSED = -1


def _bind_precise():
    precise = ctypes.PyDLL('kernelbase').QueryInterruptTimePrecise
    precise.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    precise.restype = None
    return precise


_escape = _precise = _sleep = None
if os.name == 'nt':
    _escape = ctypes.WinDLL('kernel32', use_last_error=True).EscapeCommFunction
    _escape.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _escape.restype = ctypes.c_int
    # The same timebase as the shared word the native check reads, but interpolated:
    # that word advances a clock tick at a time and would fire Python up to a tick early.
    _precise = _bind_precise()
    _sleep = ctypes.WinDLL('kernel32', use_last_error=True).Sleep
    _sleep.argtypes, _sleep.restype = [ctypes.c_uint32], None


def _pause(seconds):
    # CPython sleep creates an IRTimer per call, and Event.wait creates a
    # semaphore per wait. Sleep keeps the polling worker's kernel objects stable.
    if _sleep is None:
        time.sleep(seconds)
    else:
        _sleep(math.ceil(seconds * 1000))


def _clock():
    if _precise is None:
        return time.monotonic_ns() // 100
    now = ctypes.c_uint64()
    _precise(ctypes.byref(now))
    return now.value


def _thunk(word, terminate, hooks=0, *, grace=_BACKSTOP_GRACE, ceiling_event=0):
    if hooks:
        # OFF runs at the unwind deadline, before checking the process grace.
        # Even a pool worker scheduled late must send OFF before terminating.
        pieces = [
            ('committed', b'\x48\xb8' + (word + 8).to_bytes(8, 'little')),
            ('commit-load', b'\x48\x8b\x00\x48\x85\xc0'),
            ('already', b'\x0f\x85\0\0\0\0'),
            ('clock', b'\x48\xba' + _INTERRUPT_TIME.to_bytes(8, 'little')),
            ('sample', b'\x48\x8b\x12'),
            ('word', b'\x48\xb8' + word.to_bytes(8, 'little')),
            ('load', b'\x48\x8b\x00\x48\x85\xc0'),
            ('disarmed', b'\x0f\x84\0\0\0\0'),
            ('compare', b'\x48\x39\xc2'),
            ('early', b'\x0f\x82\0\0\0\0'),
            # Commit the deadline/latch pair atomically. A cancellation or
            # replacement since sampling makes this fail; once it succeeds,
            # Python and both gates immediately observe irrevocable expiry.
            ('validate-address', b'\x49\xba' + word.to_bytes(8, 'little')),
            ('pair', bytes.fromhex('53 48 89 c3 48 89 c1 31 d2')),
            ('commit-pair', bytes.fromhex('f0 49 0f c7 0a 5b')),
            ('changed', b'\x0f\x85\0\0\0\0'),
            ('frame', bytes.fromhex('53 56 57 48 83 ec 20 31 ff')),
            ('hooks', b'\x48\xbb' + hooks.to_bytes(8, 'little')),
            ('count', b'\xbe\x40\0\0\0'),
            ('loop', b'\x48\x8b\x03\x48\x85\xc0'),
            ('empty', b'\x74\x09'),
            ('call', b'\xff\xd0'),
            ('result', bytes.fromhex('85 c0 7f 03 83 cf 01')),
            ('next', b'\x48\x83\xc3\x08\xff\xce'),
            ('again', b'\x75\0'),
            # Every registered socket must confirm a complete OFF write. Busy or
            # failed dispatch returns on this tick so the pool retries at 20 ms.
            ('pending', bytes.fromhex('85 ff')),
            ('sent', b'\x0f\x84' + bytes(4)),
            ('pending-unframe', bytes.fromhex('48 83 c4 20 5f 5e 5b')),
            ('ceiling', _thunk(word + 8, terminate, grace=_RIG_OFF_CEILING, ceiling_event=ceiling_event)),
            ('unframe', bytes.fromhex('48 83 c4 20 5f 5e 5b')),
            ('backstop', _thunk(word + 8, terminate)),
            ('done', b'\xc3'),
        ]
        code, offsets = bytearray(), {}
        for name, data in pieces:
            offsets[name] = len(code)
            code.extend(data)
        for name in ('disarmed', 'early', 'changed'):
            end = offsets[name] + 6
            code[end - 4:end] = (offsets['done'] - end).to_bytes(4, 'little', signed=True)
        end = offsets['already'] + 6
        code[end - 4:end] = (offsets['frame'] - end).to_bytes(4, 'little', signed=True)
        end = offsets['sent'] + 6
        code[end - 4:end] = (offsets['unframe'] - end).to_bytes(4, 'little', signed=True)
        code[offsets['again'] + 1] = (offsets['loop'] - offsets['again'] - 2) & 255
        return bytes(code)
    # The clock is read before the word, and x86 does not reorder loads: a cancel or
    # extension that lands while the callback is suspended can only meet an expiry
    # that was already due when the word was read.
    pieces = [
        ('clock', b'\x48\xba' + _INTERRUPT_TIME.to_bytes(8, 'little')),
        ('sample', b'\x48\x8b\x12'),
        ('deadline', b'\x48\xb8' + word.to_bytes(8, 'little')),
        ('load', b'\x48\x8b\x00'),
        ('test', b'\x48\x85\xc0'),
        ('disarmed', b'\x0f\x84' + bytes(4)) if ceiling_event else ('disarmed', b'\x74\x00'),
        ('grace', b'\x48\x05' + int(grace * _TICKS_PER_SECOND).to_bytes(4, 'little')),
        # Interrupt time and deadlines are unsigned counts, not signed intervals.
        ('compare', b'\x48\x39\xc2'),
        ('early', b'\x0f\x82' + bytes(4)) if ceiling_event else ('early', b'\x72\x00'),
        # Record the ceiling in preallocated native storage. No I/O, locks or
        # calls may precede termination here: even stderr can be a full pipe.
        ('ceiling-event', (b'\x49\xbb' + ceiling_event.to_bytes(8, 'little')
                           + bytes.fromhex('41 c7 03 01 00 00 00')) if ceiling_event else b''),
        ('process', b'\x48\xc7\xc1\xff\xff\xff\xff'),
        ('status', b'\xba\x01\x00\x00\x00'),
        ('terminate', b'\x48\xb8' + terminate.to_bytes(8, 'little')),
        ('jump', b'\xff\xe0'),
        # RSP is untouched, so ret returns to the pool worker's original frame.
        ('done', b'\xc3'),
    ]
    code, offsets = bytearray(), {}
    for name, data in pieces:
        offsets[name] = len(code)
        code.extend(data)
    for name in ('disarmed', 'early'):
        size = 6 if ceiling_event else 2
        end = offsets[name] + size
        code[end - (4 if ceiling_event else 1):end] = (offsets['done'] - end).to_bytes(4 if ceiling_event else 1, 'little', signed=True)
    return bytes(code)


def _assemble(pieces, branches):
    """Resolve signed rel32 branches in the reviewed AMD64 instruction lists."""
    code, offsets = bytearray(), {}
    for name, data in pieces:
        offsets[name] = len(code)
        code.extend(data)
    sizes = dict(pieces)
    for name, target in branches:
        end = offsets[name] + len(sizes[name])
        code[end - 4:end] = (offsets[target] - end).to_bytes(4, 'little', signed=True)
    return bytes(code)


def _gate_thunk(permit, target, committed=0, inflight=0, undo=0):
    """Count before admission; recheck after the effect and undo a late key.

    The counter remains nonzero through undo. Expiry clears independently and
    must clear again after this count reaches zero. All four Win64 arguments
    and nonvolatile registers survive the calls; no Python/GIL is involved.
    The counter's next two words publish the current line handle/operation.
    """
    inflight = inflight or permit + 8
    imm = lambda value: value.to_bytes(8, 'little')
    pieces = [
        ('frame', bytes.fromhex('53 56 57 41 54 41 55 41 56 41 57 48 83 ec 30')),
        ('save', bytes.fromhex('49 89 cc 49 89 d5 4d 89 c6 4d 89 cf')),
        ('permit', b'\x48\xbb' + imm(permit)),
        ('counter', b'\x48\xbe' + imm(inflight)),
        ('target', b'\x48\xbf' + imm(target)),
        ('enter', bytes.fromhex('f0 ff 06 4c 89 66 08 4c 89 6e 10')),
    ]
    branches = []
    def check(prefix, failure, margin):
        if committed:
            pieces.extend([(prefix+'commit', b'\x49\xbb' + imm(committed)),
                           (prefix+'latched', bytes.fromhex('49 83 3b 00')),
                           (prefix+'expired', b'\x0f\x85' + bytes(4))])
            branches.append((prefix+'expired', failure))
        pieces.extend([
            (prefix+'clock', b'\x49\xba' + imm(_INTERRUPT_TIME)),
            (prefix+'sample', bytes.fromhex('4d 8b 12')),
            (prefix+'margin', bytes.fromhex('49 81 c2') + margin.to_bytes(4, 'little')),
            (prefix+'load', bytes.fromhex('48 8b 03 48 85 c0')),
            (prefix+'closed', b'\x0f\x84' + bytes(4)),
            (prefix+'compare', bytes.fromhex('49 39 c2')),
            (prefix+'late', b'\x0f\x83' + bytes(4)),
        ])
        branches.extend([(prefix+'closed', failure), (prefix+'late', failure)])
    check('pre-', 'refuse', int(_KEY_MARGIN * _TICKS_PER_SECOND))
    pieces.extend([
        ('args', bytes.fromhex('4c 89 e1 4c 89 ea 4d 89 f0 4d 89 f9')),
        ('call', bytes.fromhex('ff d7 89 44 24 20')),
    ])
    check('post-', 'undo', 0)
    pieces.extend([('result', bytes.fromhex('8b 44 24 20')),
                   ('success', b'\xe9' + bytes(4)),
                   ('undo', bytes.fromhex('4c 89 e1 49 8d 55 01')),
                   ('undo-call', (b'\x48\xb8' + imm(undo) + b'\xff\xd0') if undo else b'\xff\xd7'),
                   ('undo-result', bytes.fromhex('85 c0')),
                   ('retry', b'\x0f\x8e' + bytes(4)),
                   ('refuse', bytes.fromhex('83 c8 ff')),
                   ('leave', bytes.fromhex('f0 ff 0e')),
                   ('return', bytes.fromhex('48 83 c4 30 41 5f 41 5e 41 5d 41 5c 5f 5e 5b c3'))])
    branches.extend([('success', 'leave'), ('retry', 'undo')])
    return _assemble(pieces, branches)


def _key_gate(kernel32, target=None, *, permit=None, arguments=None, committed=0, inflight=0, undo=0):
    """A permit and native gate; socket sends reuse the line gate's permit."""
    pointer, dword = ctypes.c_void_p, ctypes.c_uint32
    kernel32.VirtualAlloc.argtypes = [pointer, ctypes.c_size_t, dword, dword]
    kernel32.VirtualAlloc.restype = pointer
    kernel32.VirtualProtect.argtypes = [pointer, ctypes.c_size_t, dword, ctypes.POINTER(dword)]
    kernel32.FlushInstructionCache.argtypes = [pointer, pointer, ctypes.c_size_t]
    if target is None:
        target = ctypes.cast(kernel32.EscapeCommFunction, pointer).value
    # Never freed: the gate must stay valid for the life of the process.
    word = (kernel32.VirtualAlloc(None, 4096, 0x3000, 0x04) if permit is None
            else ctypes.addressof(permit))
    page = kernel32.VirtualAlloc(None, 4096, 0x3000, 0x04)
    if not word or not page:
        raise OSError('VirtualAlloc failed')
    if not inflight:
        inflight = kernel32.VirtualAlloc(None, 4096, 0x3000, 0x04)
        if not inflight:
            raise OSError('VirtualAlloc failed')
    code = _gate_thunk(word, target, committed, inflight, undo)
    ctypes.memmove(page, code, len(code))
    if not kernel32.VirtualProtect(page, 4096, 0x20, ctypes.byref(dword())):
        raise OSError('VirtualProtect failed')
    if not kernel32.FlushInstructionCache(-1, page, len(code)):
        raise OSError('FlushInstructionCache failed')
    gate = ctypes.WINFUNCTYPE(ctypes.c_int, *(arguments or (pointer, dword)),
                             use_last_error=True)(page)
    gate.page = page
    gate.inflight = ctypes.c_uint32.from_address(inflight)
    return (ctypes.c_uint64.from_address(word) if permit is None else permit), gate


def _line_off_thunk(inflight, target):
    return _assemble([
        ('state', b'\x48\xb8' + inflight.to_bytes(8, 'little')),
        ('handle', bytes.fromhex('48 8b 48 08 48 85 c9')),
        ('empty', b'\x0f\x84' + bytes(4)),
        ('operation', bytes.fromhex('8b 50 10 ff c2')),
        ('target', b'\x48\xb8' + target.to_bytes(8, 'little')),
        ('jump', bytes.fromhex('ff e0')),
        ('return', b'\xc3'),
    ], [('empty', 'return')])


class _CallbackFlags(ctypes.Union):
    _fields_ = [('Flags', ctypes.c_uint32)]


class _TP_CALLBACK_ENVIRON_V3(ctypes.Structure):
    # winnt.h's inline initializers are not exports; mirror their x64 ABI.
    _fields_ = [
        ('Version', ctypes.c_uint32),
        ('Pool', ctypes.c_void_p),
        ('CleanupGroup', ctypes.c_void_p),
        ('CleanupGroupCancelCallback', ctypes.c_void_p),
        ('RaceDll', ctypes.c_void_p),
        ('ActivationContext', ctypes.c_void_p),
        ('FinalizationCallback', ctypes.c_void_p),
        ('u', _CallbackFlags),
        ('CallbackPriority', ctypes.c_int32),
        ('Size', ctypes.c_uint32),
    ]


class _FILETIME(ctypes.Structure):
    _fields_ = [('dwLowDateTime', ctypes.c_uint32), ('dwHighDateTime', ctypes.c_uint32)]


class _NativeBackstop:
    permit = gate = None

    def __init__(self, kernel32, *, memmove=ctypes.memmove):
        assert ctypes.sizeof(_TP_CALLBACK_ENVIRON_V3) == 72
        pointer, dword, boolean = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int
        for name, args, result in (
                ('VirtualAlloc', [pointer, ctypes.c_size_t, dword, dword], pointer),
                ('VirtualProtect', [pointer, ctypes.c_size_t, dword, ctypes.POINTER(dword)], boolean),
                ('FlushInstructionCache', [pointer, pointer, ctypes.c_size_t], boolean),
                ('CreateThreadpool', [pointer], pointer),
                ('SetThreadpoolThreadMaximum', [pointer, dword], None),
                ('SetThreadpoolThreadMinimum', [pointer, dword], boolean),
                ('CreateThreadpoolTimer', [pointer, pointer,
                                          ctypes.POINTER(_TP_CALLBACK_ENVIRON_V3)], pointer),
                ('SetThreadpoolTimer', [pointer, ctypes.POINTER(_FILETIME), dword, dword], None)):
            function = getattr(kernel32, name)
            function.argtypes, function.restype = args, result
        address = ctypes.cast(kernel32.TerminateProcess, pointer).value
        # VirtualAlloc storage survives Python finalization and is never freed.
        word_page = kernel32.VirtualAlloc(None, 4096, 0x3000, 0x04)
        if not word_page:
            raise OSError('VirtualAlloc failed')
        self.word = ctypes.c_uint64.from_address(word_page)
        self.committed = ctypes.c_uint64.from_address(word_page + 8)
        self.off_slots = (ctypes.c_uint64 * 64).from_address(word_page + 16)
        self.inflight = ctypes.c_uint32.from_address(word_page + 528)
        # Keep the ceiling flag outside the serial gate record at 528..551.
        self.off_unconfirmed = ctypes.c_uint32.from_address(word_page + 1024)
        thunk = _thunk(word_page, address, ctypes.addressof(self.off_slots),
                       ceiling_event=ctypes.addressof(self.off_unconfirmed))
        page = kernel32.VirtualAlloc(None, 4096, 0x3000, 0x04)
        if not page:
            raise OSError('VirtualAlloc failed')
        self._page = page
        memmove(page, thunk, len(thunk))
        old = dword()
        if not kernel32.VirtualProtect(page, 4096, 0x20, ctypes.byref(old)):
            raise OSError('VirtualProtect failed')
        if not kernel32.FlushInstructionCache(-1, page, len(thunk)):
            raise OSError('FlushInstructionCache failed')
        self._pool = kernel32.CreateThreadpool(None)
        if not self._pool:
            raise OSError('CreateThreadpool failed')
        kernel32.SetThreadpoolThreadMaximum(self._pool, 1)
        if not kernel32.SetThreadpoolThreadMinimum(self._pool, 1):
            raise OSError('SetThreadpoolThreadMinimum failed')
        self._environ = _TP_CALLBACK_ENVIRON_V3(
            Version=3, Pool=self._pool, CallbackPriority=1,
            Size=ctypes.sizeof(_TP_CALLBACK_ENVIRON_V3))
        self._timer = kernel32.CreateThreadpoolTimer(page, None, ctypes.byref(self._environ))
        if not self._timer:
            raise OSError('CreateThreadpoolTimer failed')
        ticks = -_PERIOD_MS * 10_000
        due = _FILETIME(ticks & 0xFFFFFFFF, (ticks >> 32) & 0xFFFFFFFF)
        # Native wakes need no GIL; 20 ms is a nominal interval, not a scheduling bound.
        kernel32.SetThreadpoolTimer(self._timer, ctypes.byref(due), _PERIOD_MS, 0)


def _native_backstop():
    if os.name != 'nt':
        return None
    try:
        if platform.machine().upper() not in ('AMD64', 'X86_64') or ctypes.sizeof(ctypes.c_void_p) != 8:
            raise OSError('native deadman requires Windows AMD64')
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        backstop = _NativeBackstop(kernel32)
        try:
            backstop.permit, backstop.gate = _key_gate(
                kernel32, committed=ctypes.addressof(backstop.committed),
                inflight=ctypes.addressof(backstop.inflight))
            line_code = _line_off_thunk(ctypes.addressof(backstop.inflight),
                                       ctypes.cast(kernel32.EscapeCommFunction, ctypes.c_void_p).value)
            line_page = kernel32.VirtualAlloc(None, 4096, 0x3000, 0x04)
            if not line_page:
                raise OSError('VirtualAlloc failed')
            ctypes.memmove(line_page, line_code, len(line_code))
            if not kernel32.VirtualProtect(line_page, 4096, 0x20, ctypes.byref(ctypes.c_uint32())):
                raise OSError('VirtualProtect failed')
            if not kernel32.FlushInstructionCache(-1, line_page, len(line_code)):
                raise OSError('FlushInstructionCache failed')
            # A serial driver can block a clear. Its private pool must never
            # hold up the socket/termination pool.
            dispatch = _rig_off_thunk(ctypes.addressof(backstop.committed), line_page)
            dispatch_page = kernel32.VirtualAlloc(None, 4096, 0x3000, 0x04)
            if not dispatch_page:
                raise OSError('VirtualAlloc failed')
            ctypes.memmove(dispatch_page, dispatch, len(dispatch))
            if not kernel32.VirtualProtect(dispatch_page, 4096, 0x20, ctypes.byref(ctypes.c_uint32())):
                raise OSError('VirtualProtect failed')
            if not kernel32.FlushInstructionCache(-1, dispatch_page, len(dispatch)):
                raise OSError('FlushInstructionCache failed')
            backstop._line_pool = kernel32.CreateThreadpool(None)
            if not backstop._line_pool:
                raise OSError('CreateThreadpool failed')
            kernel32.SetThreadpoolThreadMaximum(backstop._line_pool, 1)
            if not kernel32.SetThreadpoolThreadMinimum(backstop._line_pool, 1):
                raise OSError('SetThreadpoolThreadMinimum failed')
            backstop._line_environ = _TP_CALLBACK_ENVIRON_V3(
                Version=3, Pool=backstop._line_pool, CallbackPriority=1,
                Size=ctypes.sizeof(_TP_CALLBACK_ENVIRON_V3))
            backstop._line_timer = kernel32.CreateThreadpoolTimer(
                dispatch_page, None, ctypes.byref(backstop._line_environ))
            if not backstop._line_timer:
                raise OSError('CreateThreadpoolTimer failed')
            ticks = -_PERIOD_MS * 10_000
            due = _FILETIME(ticks & 0xFFFFFFFF, (ticks >> 32) & 0xFFFFFFFF)
            kernel32.SetThreadpoolTimer(backstop._line_timer, ctypes.byref(due), _PERIOD_MS, 0)
        except Exception:
            # Partial preparation must never leave a gate admitting keys.
            backstop.permit = backstop.gate = None
        return backstop
    except Exception as exc:
        try:
            warnings.warn(f'Windows native deadman unavailable: {exc}; using Python alone',
                          RuntimeWarning, stacklevel=2)
        except RuntimeWarning:
            # A warnings-as-errors policy must not disable the Python fallback.
            pass
        return None


def _rig_send_thunk(sock, send, state, sleep, *, on=False, sync=False):
    """One native-owned TCP stream; never interleave partial command writes.

    State offsets: lock 0, OFF/ON cursors 4/8, in-flight gate 16 (with
    handle/operation at 24/32), ON/OFF bytes 48/56, send failures 64.
    Sync cursor/bytes occupy 72/80; its read-only extended query uses the same
    lock and completes any partial OFF before dispatch. Like ON, it retains the
    lock until complete, bounded independently by native process termination.
    OFF tries the native send lock once per tick. ON retains it until its full
    command is dispatched (or process termination closes the owned socket).
    OFF progress is retained on errors. An OFF during an in-flight key resets
    its cursor, requiring another complete OFF after the last key returns.
    """
    imm = lambda value: value.to_bytes(8, 'little')
    pieces = [
        ('frame', bytes.fromhex('53 56 48 83 ec 28')),
        ('state', b'\x48\xbe' + imm(state)),
        ('lock', bytes.fromhex('31 c0 ba 01 00 00 00 f0 0f b1 16')),
        ('busy', b'\x0f\x85' + bytes(4)),
    ]
    branches = [('busy', 'wait' if on or sync else 'failed')]
    if on or sync:
        # Expiry may have sent a prefix before a preempted gate reaches us.
        # Complete that OFF under the same lock before starting a new command.
        pieces.extend([
            ('pending-off', bytes.fromhex('8b 5e 04 85 db')),
            ('no-prefix', b'\x0f\x84' + bytes(4)),
            ('finish-off', bytes.fromhex('83 fb 04')),
            ('off-complete', b'\x0f\x83' + bytes(4)),
            ('off-socket', b'\x48\xb9' + imm(sock)),
            ('off-buffer', bytes.fromhex('48 8d 54 1e 38')),
            ('off-length', bytes.fromhex('41 b8 04 00 00 00 41 29 d8 45 31 c9')),
            ('off-send', b'\x48\xb8' + imm(send) + b'\xff\xd0'),
            ('off-result', bytes.fromhex('85 c0')),
            ('off-error', b'\x0f\x8e' + bytes(4)),
            ('off-advance', bytes.fromhex('01 c3 89 5e 04')),
            ('off-again', b'\xe9' + bytes(4)),
            ('off-retry', bytes.fromhex('ff 46 40') + b'\xb9\x01\0\0\0\x48\xb8' + imm(sleep) + b'\xff\xd0'),
            ('off-retry-send', b'\xe9' + bytes(4)),
            ('reset', bytes.fromhex('c7 46 04 00 00 00 00 c7 46')
             + bytes([72 if sync else 8]) + bytes(4)),
        ])
        branches.extend([('no-prefix', 'reset'), ('off-complete', 'reset'),
                         ('off-error', 'off-retry'), ('off-again', 'finish-off'),
                         ('off-retry-send', 'finish-off')])
    if not (on or sync):
        # Sample before the write. A gate that drains during send still owes
        # a subsequent complete OFF; never cache that pre-drain command.
        pieces.append(('snapshot', bytes.fromhex('8b 46 10 89 44 24 20')))
    offset, buffer = (72, 80) if sync else (8, 48) if on else (4, 56)
    pieces.extend([
        ('cursor', bytes([0x8b, 0x5e, offset])),
        ('loop', bytes.fromhex('83 fb 04')),
        ('complete', b'\x0f\x83' + bytes(4)),
        ('socket', b'\x48\xb9' + imm(sock)),
        ('buffer', bytes([0x48, 0x8d, 0x54, 0x1e, buffer])),
        ('length', bytes.fromhex('41 b8 04 00 00 00 41 29 d8 45 31 c9')),
        ('send', b'\x48\xb8' + imm(send) + b'\xff\xd0'),
        ('result', bytes.fromhex('85 c0')),
        ('error', b'\x0f\x8e' + bytes(4)),
        ('advance', bytes([0x01, 0xc3, 0x89, 0x5e, offset])),
        ('again', b'\xe9' + bytes(4)),
        ('sent', b''),
    ])
    if not (on or sync):
        pieces.extend([
            ('inflight', bytes.fromhex('83 7c 24 20 00')),
            ('settled', b'\x0f\x84' + bytes(4)),
            ('repeat', bytes.fromhex('c7 46 04 00 00 00 00')),
        ])
        branches.append(('settled', 'accepted'))
    pieces.extend([
        ('accepted', bytes.fromhex('b8 04 00 00 00')),
        ('unlock-success', b'\xe9' + bytes(4)),
        ('send-failed', bytes.fromhex('ff 46 40')),
    ])
    if on or sync:
        pieces.extend([
            ('retry-sleep', b'\xb9\x01\0\0\0\x48\xb8' + imm(sleep) + b'\xff\xd0'),
            ('retry-send', b'\xe9' + bytes(4)),
            ('wait', b'\xb9\x01\0\0\0\x48\xb8' + imm(sleep) + b'\xff\xd0'),
            ('retry-lock', b'\xe9' + bytes(4)),
        ])
        branches.extend([('retry-send', 'loop'), ('retry-lock', 'lock')])
    pieces.extend([
        ('zero', bytes.fromhex('31 c0')),
        ('unlock', bytes.fromhex('c7 06 00 00 00 00')),
        ('exit', b'\xe9' + bytes(4)),
        ('failed', bytes.fromhex('31 c0')),
        ('return', bytes.fromhex('48 83 c4 28 5e 5b c3')),
    ])
    branches.extend([('complete', 'sent'), ('error', 'send-failed'),
                     ('again', 'loop'), ('unlock-success', 'unlock'), ('exit', 'return')])
    return _assemble(pieces, branches)


def _rig_off_thunk(word, callback, *, inflight=0):
    # Called only by the expiry pool, after it has committed the deadline.
    if inflight:
        # A write during ON admission/rollback is useful but cannot settle
        # expiry. Snapshot BEFORE dispatch: even if the last ON drains during
        # this call, a subsequent tick must confirm an OFF after that drain.
        # Keep the raw OFF writer's positive result for the gate's own undo,
        # which deliberately holds its in-flight count until undo succeeds.
        return _assemble([
            ('committed', b'\x48\xb8' + word.to_bytes(8, 'little')
             + bytes.fromhex('48 83 38 00')),
            ('dormant', b'\x0f\x84' + bytes(4)),
            ('frame', bytes.fromhex('53 48 83 ec 20')),
            ('counter', b'\x48\xbb' + inflight.to_bytes(8, 'little')),
            ('snapshot', bytes.fromhex('8b 1b')),
            ('callback', b'\x48\xb8' + callback.to_bytes(8, 'little') + bytes.fromhex('ff d0')),
            ('pending', bytes.fromhex('85 db')),
            ('settled', b'\x0f\x84' + bytes(4)),
            ('unconfirmed', bytes.fromhex('31 c0')),
            ('unframe', bytes.fromhex('48 83 c4 20 5b')),
            ('return', b'\xc3'),
        ], [('dormant', 'return'), ('settled', 'unframe')])
    return (b'\x48\xb8' + word.to_bytes(8, 'little') + bytes.fromhex('48 83 38 00 74 0c')
            + b'\x48\xb8' + callback.to_bytes(8, 'little') + bytes.fromhex('ff e0 c3'))


class _RigctldOff:
    """Native owner of the only PTT stream, retained until acknowledged OFF."""

    def __init__(self, watchdog, host, port, timeout):
        self._watchdog = watchdog
        self._lock = threading.RLock()
        self._kernel = kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.WaitForThreadpoolTimerCallbacks.argtypes = [ctypes.c_void_p, ctypes.c_int]
        kernel.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
        self._slot = self._page = self._cursor_page = None
        self._send_page = self._off_page = self._key_page = self._sync_page = None
        self._timeout = timeout
        self._buffer = b''
        self._uncertain = False
        self._sync_failed = False
        self._socket = None
        sock = socket.create_connection((host, port), timeout=timeout)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setblocking(False)
            # Python finalization must not close the PTT stream before expiry.
            self._socket = sock.detach()
            # Reuse the backstop's already configured allocator and private pool.
            kernel.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                           ctypes.c_uint32, ctypes.c_uint32]
            kernel.VirtualAlloc.restype = ctypes.c_void_p
            kernel.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                             ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
            kernel.FlushInstructionCache.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            self._page = kernel.VirtualAlloc(None, 4096, 0x3000, 0x04)
            if not self._page:
                raise OSError('VirtualAlloc failed')
            # Native storage and the detached socket survive Python finalization.
            self._cursor_page = kernel.VirtualAlloc(None, 4096, 0x3000, 0x04)
            if not self._cursor_page:
                raise OSError('VirtualAlloc failed')
            self._cursor = ctypes.c_uint32.from_address(self._cursor_page + 4)
            self._inflight = ctypes.c_uint32.from_address(self._cursor_page + 16)
            ctypes.memmove(self._cursor_page + 48, b'T 1\n', 4)
            ctypes.memmove(self._cursor_page + 56, b'T 0\n', 4)
            ctypes.memmove(self._cursor_page + 80, b'+t \n', 4)
            send = ctypes.cast(ctypes.WinDLL('ws2_32').send, ctypes.c_void_p).value
            sleep = ctypes.cast(kernel.Sleep, ctypes.c_void_p).value
            def executable(code):
                page = kernel.VirtualAlloc(None, 4096, 0x3000, 0x04)
                if not page:
                    raise OSError('VirtualAlloc failed')
                ctypes.memmove(page, code, len(code))
                if not kernel.VirtualProtect(page, 4096, 0x20, ctypes.byref(ctypes.c_uint32())):
                    raise OSError('VirtualProtect failed')
                if not kernel.FlushInstructionCache(-1, page, len(code)):
                    raise OSError('FlushInstructionCache failed')
                return page
            self._off_page = executable(_rig_send_thunk(
                self._socket, send, self._cursor_page, sleep))
            self._send_page = executable(_rig_send_thunk(
                self._socket, send, self._cursor_page, sleep, on=True))
            self._sync_page = executable(_rig_send_thunk(
                self._socket, send, self._cursor_page, sleep, sync=True))
            self._sync = ctypes.WINFUNCTYPE(ctypes.c_int)(self._sync_page)
            _, self._key = _key_gate(
                kernel, target=self._send_page, permit=watchdog._permit,
                arguments=(ctypes.c_size_t, ctypes.c_char_p, ctypes.c_int, ctypes.c_int),
                committed=ctypes.addressof(watchdog._backstop.committed),
                inflight=ctypes.addressof(self._inflight), undo=self._off_page)
            self._key_page = self._key.page
            self._off = ctypes.WINFUNCTYPE(ctypes.c_int)(self._off_page)
            code = _rig_off_thunk(ctypes.addressof(watchdog._backstop.committed), self._off_page,
                                  inflight=ctypes.addressof(self._inflight))
            ctypes.memmove(self._page, code, len(code))
            if not kernel.VirtualProtect(self._page, 4096, 0x20, ctypes.byref(ctypes.c_uint32())):
                raise OSError('VirtualProtect failed')
            if not kernel.FlushInstructionCache(-1, self._page, len(code)):
                raise OSError('FlushInstructionCache failed')
            slots = watchdog._backstop.off_slots
            self._slot = next((i for i in range(len(slots)) if not slots[i]), None)
            if self._slot is None:
                raise OSError('native rigctld OFF registry full; transmit refused')
            slots[self._slot] = self._page
        except BaseException:
            sock.close()
            self.close()
            raise

    def _dispatch_off(self):
        # Only reset a complete cursor, never a partial wire command.
        if self._cursor.value == 4:
            self._cursor.value = 0
        limit = time.monotonic() + self._timeout
        while not self._off():
            if time.monotonic() >= limit:
                raise OSError('native rigctld OFF dispatch unconfirmed')
            _pause(.001)

    def _read_reply(self, borrowed, limit):
        while b'\n' not in self._buffer:
            remaining = limit - time.monotonic()
            if remaining <= 0:
                raise OSError('rigctld PTT reply timed out')
            borrowed.settimeout(remaining)
            chunk = borrowed.recv(4096)
            if not chunk:
                raise OSError('rigctld closed the PTT stream')
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b'\n', 1)
        return line.decode('ascii', 'replace').strip()

    def _resynchronize(self, borrowed):
        # Never reuse a marker from an interrupted sentinel. Its response may
        # itself be partially consumed: further exchanges must fail closed.
        if self._sync_failed:
            raise OSError('PTT sentinel interrupted; reply ownership is unconfirmed')
        self._sync_failed = True
        if self._sync() != 4:
            raise OSError('native rigctld sentinel dispatch unconfirmed')
        limit = time.monotonic() + self._timeout
        # Only this extended query produces get_ptt:. Ordinary ON/OFF replies,
        # including delayed and coalesced ones, cannot establish the boundary.
        while self._read_reply(borrowed, limit) != 'get_ptt:':
            if time.monotonic() >= limit:
                raise OSError('rigctld PTT sentinel timed out')
        value = self._read_reply(borrowed, limit)
        if value not in ('PTT: 0', 'PTT: 1', 'PTT: 2', 'PTT: 3'):
            raise OSError('rigctld PTT sentinel value unconfirmed')
        if self._read_reply(borrowed, limit) != 'RPRT 0':
            raise OSError('rigctld PTT sentinel reply unconfirmed')
        self._sync_failed = False

    def command(self, text, *, _key_send=None):
        """Trust a reply only after a complete, uninterrupted exchange."""
        if text not in ('T 1', 'T 0'):
            raise ValueError('PTT stream accepts only T 1 and T 0')
        with self._lock:
            uncertain = self._uncertain
            # Publish BEFORE any send or borrowed-wrapper operation. Every
            # BaseException, including cleanup failures, retains uncertainty.
            self._uncertain = True
            try:
                if uncertain and text == 'T 0':
                    # Lower immediately during rollback; none of its replies
                    # can acknowledge cleanup until the sentinel has drained.
                    self._dispatch_off()
                if uncertain and self._watchdog.expired:
                    raise OSError('committed expiry retains native OFF protection')
                borrowed = socket.socket(fileno=self._socket)
                try:
                    borrowed.settimeout(self._timeout)
                    if uncertain:
                        self._resynchronize(borrowed)
                    if text == 'T 1':
                        if _key_send is None:
                            raise OSError('native key gate required')
                        _key_send(self, b'T 1\n')
                    else:
                        self._dispatch_off()
                    reply = self._read_reply(borrowed, time.monotonic() + self._timeout)
                    if text == 'T 0' and reply != 'RPRT 0' and self._cursor.value == 4:
                        self._cursor.value = 0  # expiry must retry a refused OFF
                finally:
                    # A failed mode change must not close the native handle.
                    try:
                        borrowed.setblocking(False)
                    finally:
                        borrowed.detach()
            except BaseException:
                self._uncertain = True
                raise
            self._uncertain = False
            return reply

    def key(self, raw):
        if raw != b'T 1\n' or self._key(self._socket, raw, 4, 0) != 4:
            raise OSError('Windows native socket key gate refused or send failed')

    def fire(self):
        # The worker cannot exit ahead of the native OFF send. The same pool
        # callback sends OFF and enforces process expiry, so late scheduling
        # waits for OFF even while the GIL is held, up to the logged 2 s
        # hard ceiling when dispatch remains impossible.
        with self._lock:
            if self._page:
                warned = False
                started = time.monotonic()
                while self._cursor.value < 4 or self._inflight.value:
                    if not warned and time.monotonic() - started >= .05:
                        _stop_write(b'hfmodem: native rigctld OFF dispatch unconfirmed; retrying until termination\n')
                        warned = True
                    _pause(.001)

    def close(self):
        with self._lock:
            if self._slot is not None and self._watchdog.expired:
                raise OSError('committed expiry retains native OFF retries')
            if self._slot is not None:
                self._watchdog._backstop.off_slots[self._slot] = 0
                # A callback that already loaded our pointer must finish before
                # code/storage or the socket number can be freed and reused.
                self._kernel.WaitForThreadpoolTimerCallbacks(self._watchdog._backstop._timer, False)
                self._slot = None
            if self._socket is not None:
                winsock = ctypes.WinDLL('ws2_32')
                winsock.closesocket.argtypes = [ctypes.c_size_t]
                winsock.closesocket(self._socket)
                self._socket = None
            for name in ('_page', '_key_page', '_send_page', '_off_page', '_sync_page', '_cursor_page'):
                page = getattr(self, name)
                if page:
                    self._kernel.VirtualFree(page, 0, 0x8000)
                    setattr(self, name, None)


def register_handle(handle):
    global _handles
    token = object()
    with _handles_lock:
        _handles = (*_handles, (token, handle))
    if sys.platform == 'win32':
        from . import winproc
        try:
            winproc.install_channels()
        except BaseException as exc:
            unregister_handle(token)
            if isinstance(exc, Exception):
                raise OSError(f'cannot install stop channels: {exc}') from exc
            raise
    return token


def unregister_handle(token):
    global _handles
    with _handles_lock:
        _handles = tuple(entry for entry in _handles if entry[0] is not token)
    if sys.platform == 'win32':
        from . import winproc
        if winproc._channels is not None:
            try:
                winproc.install_channels()
            except Exception:
                # Keeping the shorter published grace is safe; release must finish cleanup.
                pass


def drop_lines():
    """Best-effort clears on a lock-free snapshot of the keying handles."""
    # A registered number may have been reused; clearing serial outputs is safe
    # and fails on any other handle.
    for _, handle in _handles:
        for operation in (4, 6):  # CLRRTS, CLRDTR
            try:
                _escape(handle, operation)
            except Exception:
                pass


_KEY_OVERRUN = b"hfmodem: a key outlasted its watchdog; lines dropped, exiting\n"


def _stop_write(message):
    try:
        blocking = os.get_blocking(2)
        try:
            os.set_blocking(2, False)
            os.write(2, message)
        finally:
            os.set_blocking(2, blocking)
    except OSError:
        pass


class Watchdog:
    # Process-wide, like the native deadman; initialized before any signal path.
    _deadline_lock = threading.RLock()
    _stop_deadline = 0
    _timer_deadline = 0
    _key_submission = None
    _permit = ctypes.c_uint64()
    _gate = None
    _send_gate = None
    _leases = ()
    _borrowed_deadline = 0
    _pending_cancel = 0
    _rigctld_off = ()
    _generation = 0

    def __init__(self):
        self._record = (None, None)
        self._fired = None
        self._backstop = _native_backstop()
        if self._backstop is not None and self._backstop.gate is not None:
            self._permit, self._gate = self._backstop.permit, self._backstop.gate
        self._word = self._backstop.word if self._backstop is not None else ctypes.c_uint64()
        self._clock = _clock
        self._clear_requested = threading.Event()
        self._clear_done = threading.Event()
        self._clearer = threading.Thread(target=self._clear, name="windows-deadman-clearer",
                                        daemon=True)
        self._clearer.start()
        self.thread = threading.Thread(target=self._run, name="windows-deadman", daemon=True)
        self.thread.start()

    def arm(self, seconds, message=None, write=None, status=None):
        with self._deadline_lock:
            if self.expired:
                return  # committed expiry cannot be cancelled or extended
            deadline = self._clock() + math.ceil(seconds * _TICKS_PER_SECOND) if seconds else 0
            if deadline < 0 or deadline + int(_BACKSTOP_GRACE * _TICKS_PER_SECOND) >= 2**64:
                raise ValueError("deadline must fit in uint64 with room for grace")
            submission = self._key_submission
            if submission is not None:
                self._permit.value = 0
                # RLock deliberately admits a signal on the keying thread.
                # It must not revoke protection after armed has been sampled,
                # including inside submit itself. Keep the native deadline until
                # the window has lowered the key; a later cancel can clear it.
                # A sealed window has finished: its cancellation is ordinary.
                if not deadline and submission.setdefault('verdict', 'cancelled') == 'cancelled':
                    return
            if not deadline and self._leases:
                self._pending_cancel = self._timer_deadline
                return
            self._pending_cancel = 0
            # Cancelling the unwind timer cannot discard a pending stop's cleanup
            # verdict. A later stop expiry still needs to distinguish unconfirmed
            # OFF/close from a completed cleanup, including a live status callback.
            if deadline or not self._stop_deadline or status is not None:
                self._record = (message, write) if status is None else (message, write, status)
            self._timer_deadline = deadline
            self._publish()

    def _publish(self):
        timer, stop = self._timer_deadline, self._stop_deadline
        # No calls or backward edges: CPython retains the GIL through this publication.
        self._word.value = stop if stop and (not timer or stop < timer) else timer
        self._generation += 1

    def stop(self, seconds):
        with self._deadline_lock:
            deadline = self._clock() + math.ceil(seconds * _TICKS_PER_SECOND)
            if not 0 < deadline < 2**64 - int(_BACKSTOP_GRACE * _TICKS_PER_SECOND):
                raise ValueError("deadline must fit in uint64 with room for grace")
            self._permit.value = 0
            if self._key_submission is not None:
                # An unsealed window refuses its key; a sealed one has finished.
                self._key_submission.setdefault('verdict', 'cancelled')
            if not self._stop_deadline or deadline < self._stop_deadline:
                self._stop_deadline = deadline
            self._publish()

    def submit_key(self, submit, *args, undo=None):
        """Run one key-up inside a key window, or refuse it.

        The window publishes the permit only over live protection and revokes
        it on any deadline change, so the native gate admits a line only while
        that protection is live. A window that cannot seal lowers its key with
        `undo` before it closes: a cancellation that
        arrives meanwhile stays deferred, so a blocked or failed OFF is still
        bounded by the deadline. A caller without `undo` lowers the key on the
        refusal. Call only after CAT holds/protection setup; none of that
        blocking work belongs under this lock. OFF and the native backstop
        remain independent.
        """
        with self._deadline_lock:
            if self._key_submission is not None:
                raise OSError('Windows native deadman key submission reentered; transmit refused')
            window = {'thread': threading.get_ident()}
            try:
                self._key_submission = window
                # Published before the check: a cancellation after it revokes
                # the permit itself, and one before it fails the check.
                self._permit.value = self._timer_deadline
                if not self.native or not self.armed or 'verdict' in window:
                    raise OSError('Windows native deadman not armed for key; transmit refused')
                try:
                    result = submit(*args)
                    # A signal can cancel, stop or outlast the deadline within
                    # submission, with ON already accepted. Sealing is one step:
                    # a cancellation lands wholly before it, deferred, or wholly
                    # after it, as an ordinary one over a key that stands.
                    if not self.armed or window.setdefault('verdict', 'sealed') != 'sealed':
                        raise OSError('Windows native deadman cancelled during key submission; '
                                      'transmit refused')
                except BaseException:
                    self._permit.value = 0
                    if undo is not None:
                        undo()
                    raise
            finally:
                self._permit.value = 0
                self._key_submission = None
            return result

    def require_key_window(self):
        """Refuse a key-up effect that is not inside its own thread's live window."""
        window = self._key_submission
        if (window is None or window['thread'] != threading.get_ident() or 'verdict' in window
                or not self.native or not self.armed):
            raise OSError('Windows native deadman key window not open; transmit refused')

    def key_line(self, handle, operation):
        """SETRTS or SETDTR through the native gate; the driver's own result."""
        self.require_key_window()
        if self._gate is None:
            raise OSError('Windows native key gate unavailable; transmit refused')
        result = self._gate(handle, operation)
        if result == _REFUSED:
            raise OSError('Windows native deadman key window not open; transmit refused')
        return result

    def key_socket(self, sock, raw):
        """Only the registered native owner can submit a PTT command."""
        self.require_key_window()
        if not isinstance(sock, _RigctldOff):
            raise OSError('native-owned PTT stream required')
        return sock.key(raw)

    @contextmanager
    def guard(self, seconds, *, safe=None):
        """Borrow protection for a bounded step. Failure retains it unless
        `safe` confirms cleanup completed; closing a handle is not that proof.
        """
        token = self.borrow(seconds)
        completed = False
        try:
            yield
            completed = True
        finally:
            if completed or (safe is not None and safe()):
                self.release(token)

    def borrow(self, seconds, *, armed=False):
        """Join shared protection before a dependent effect; no deadline extension."""
        with self._deadline_lock:
            if not armed and not self._timer_deadline:
                self.arm(seconds)
                self._borrowed_deadline = self._timer_deadline
            token = object()
            self._leases = (*self._leases, token)
            return token

    def borrow_key(self, seconds):
        """Protection for one key of up to `seconds`, or a refusal.

        A key may join another lease's deadline, never move it, so one that ends
        too soon refuses this key. A stop or an unwind deadline admits none.
        """
        with self._deadline_lock:
            if self._stop_deadline or self.expired:
                raise OSError('Windows native deadman not armed for key; transmit refused')
            fresh = not self._timer_deadline
            if fresh:
                self.arm(seconds, _KEY_OVERRUN, _stop_write)
                self._borrowed_deadline = self._timer_deadline
            elif (self._timer_deadline != self._borrowed_deadline
                    or self._timer_deadline - self._clock() < seconds * _TICKS_PER_SECOND):
                raise OSError('Windows native deadman already armed for less than this key; transmit refused')
            if not self.armed:
                if fresh:
                    self.arm(None)
                    self._borrowed_deadline = 0
                raise OSError('Windows native deadman not armed for key; transmit refused')
            return self.borrow(seconds, armed=True)

    @property
    def lent(self):
        """Whether the deadline that counts protects a borrowed step, not an unwind."""
        return bool(self._borrowed_deadline) and self._word.value == self._borrowed_deadline

    def release(self, token):
        """Return a lease only after confirmed OFF/safe completion."""
        with self._deadline_lock:
            self._leases = tuple(t for t in self._leases if t is not token)
            if not self._leases:
                if self._timer_deadline in (self._borrowed_deadline, self._pending_cancel):
                    self.cancel()
                self._borrowed_deadline = self._pending_cancel = 0

    def protect_rigctld(self, host, port, timeout):
        if not self.native:
            raise OSError('Windows native rigctld OFF unavailable')
        off = _RigctldOff(self, host, port, timeout)
        self._rigctld_off = (*self._rigctld_off, off)
        return off

    def release_rigctld(self, off):
        off.close()
        self._rigctld_off = tuple(entry for entry in self._rigctld_off if entry is not off)

    @property
    def native(self):
        """Whether construction provided the periodic native backstop."""
        return self._backstop is not None

    @property
    def expired(self):
        committed = getattr(getattr(self, '_backstop', None), 'committed', None)
        return (bool(committed is not None and committed.value)
                or bool(getattr(self, '_fired', None) is not None and self._rigctld_off))

    @property
    def armed(self):
        """A live unwind deadline, with no stop already retiring this process.

        Read the native word, not left(): left deliberately reports an expired
        deadline as armed for cleanup, which must never admit a new key.
        """
        deadline = self._word.value
        return (not self.expired and not self._stop_deadline and not self._pending_cancel and deadline != 0
                and deadline == self._timer_deadline and deadline > self._clock())

    def left(self):
        """Remaining seconds; an expired deadline the worker has not yet acted on
        still reads as armed, so no caller mistakes it for none and renews it."""
        deadline = self._word.value
        return max(1e-6, (deadline - self._clock()) / _TICKS_PER_SECOND) if deadline else 0.0

    def reschedule(self, seconds):
        self.arm(seconds, *(self._record if self._word.value else (None, None)))

    def cancel(self):
        self.arm(None)

    def _clear(self):
        while True:
            self._clear_requested.wait()
            self._clear_requested.clear()
            try:
                drop_lines()
            finally:
                self._clear_done.set()

    def _run(self):
        while True:
            generation = self._generation
            deadline = self._word.value
            if deadline and deadline != self._fired and self._clock() >= deadline:
                committed = getattr(self._backstop, 'committed', None)
                # The clock call may release the GIL. A rearm/cancel during it
                # supersedes this observation, even if it republishes the same
                # tick. Validate before latching: expired makes OFF ownership
                # irreversible. No calls/backward edges between checks/latch.
                if (self._generation == generation and self._word.value == deadline
                        and (committed is None or committed.value in (0, deadline))):
                    self._fired = deadline
                    message, write, *statuses = self._record
                    status = 1
                    if self._stop_deadline and deadline == self._stop_deadline:
                        message = b"hfmodem: stop deadline expired\n"
                        write = _stop_write
                    if settled := getattr(sys.modules.get("hfmodem.core.rig"), "_settled", None):
                        # An unkey verdict already said; the recording seal after it overran.
                        status = settled[0]
                        if not (self._stop_deadline and deadline == self._stop_deadline):
                            message = settled[1]
                    if statuses:
                        status = statuses[0]() if callable(statuses[0]) else statuses[0]
                    try:
                        if message is not None:
                            write(message)
                    finally:
                        try:
                            for off in self._rigctld_off:
                                off.fire()
                            # Only the watchdog and clearer use these locks, outside signal handlers.
                            self._clear_done.clear()
                            self._clear_requested.set()
                            self._clear_done.wait(_CLEAR_TIMEOUT)
                            inflight = getattr(self._backstop, 'inflight', None)
                            while inflight is not None and inflight.value:
                                _pause(.001)
                            if inflight is not None:
                                # The final clear follows the last late ON/undo.
                                self._clear_done.clear()
                                self._clear_requested.set()
                                self._clear_done.wait(_CLEAR_TIMEOUT)
                        finally:
                            os._exit(status)
            _pause(0.05 if not deadline else min(0.05, max(0.0,
                       (deadline - self._clock()) / _TICKS_PER_SECOND)))
