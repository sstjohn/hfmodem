# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The Windows deadline and cancellation seam without terminating pytest."""
import ctypes
import os
import signal
import threading
import time
import warnings
from types import SimpleNamespace

import pytest

from hfmodem.tests.timing import within

from hfmodem.core import posix, rig, windeadman


class _Retired(BaseException):
    pass


class _RetiredWord:
    @property
    def value(self):
        raise _Retired


def retire(watchdog):
    # A started watchdog polls forever; left running, it spins under any later
    # test in this process that patches time.sleep away.
    if not watchdog.thread.is_alive():
        return
    hook = threading.excepthook
    threading.excepthook = lambda args: None if args.exc_type is _Retired else hook(args)
    try:
        watchdog._word = _RetiredWord()
        watchdog.thread.join(10)
    finally:
        threading.excepthook = hook
    assert not watchdog.thread.is_alive()


@pytest.fixture(autouse=True)
def retire_watchdogs(monkeypatch):
    started = []
    init = windeadman.Watchdog.__init__
    def tracked(self):
        started.append(self)
        init(self)
    monkeypatch.setattr(windeadman.Watchdog, '__init__', tracked)
    yield
    for watchdog in started:
        if hasattr(watchdog, 'thread'):
            retire(watchdog)


@pytest.fixture(scope='module')
def worker():
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(windeadman, '_native_backstop', lambda: None)
        watchdog = windeadman.Watchdog()
    yield watchdog
    retire(watchdog)


@pytest.fixture
def windows(worker, monkeypatch):
    worker.cancel()
    monkeypatch.setattr(windeadman, '_handles', ())
    platform = SimpleNamespace(**{**vars(os), 'name': 'nt'})
    monkeypatch.setattr(posix, 'os', platform)
    monkeypatch.setattr(rig, 'os', platform)
    monkeypatch.setattr(posix, '_windows_deadman', worker)
    exited, calls = threading.Event(), []
    def exit(code):
        calls.append((code, time.monotonic()))
        exited.set()
    monkeypatch.setattr(windeadman, 'os', SimpleNamespace(_exit=exit))
    yield exited, calls
    worker.cancel()


@pytest.mark.wall_clock
def test_fires_at_deadline_and_writes_message(windows, monkeypatch):
    exited, calls = windows
    messages = []
    monkeypatch.setattr(rig.os, 'get_blocking', lambda fd: True)
    monkeypatch.setattr(rig.os, 'set_blocking', lambda fd, value: None)
    monkeypatch.setattr(rig.os, 'write', lambda fd, msg: messages.append((msg, time.monotonic())))
    start = time.monotonic()
    rig.arm_deadman(.05, message=b'deadman exhausted\n')
    assert exited.wait(10)
    assert len(calls) == 1 and calls[0][0] == 1
    within(calls[0][1] - start, 'deadman firing', at_least=.05, at_most=1)
    assert messages[0][0] == b'deadman exhausted\n'
    assert messages[0][1] <= calls[0][1]


@pytest.mark.parametrize('status', [8, lambda: 8])
def test_explicit_exit_status_survives_rescheduling(windows, status):
    exited, calls = windows
    rig.arm_deadman(.2, status=status)
    posix.set_itimer(.03)
    assert exited.wait(10)
    assert [code for code, _ in calls] == [8]


def test_cancelled_deadman_does_not_fire(windows):
    exited, calls = windows
    rig.arm_deadman(.03)
    assert 0 < posix.itimer_left() <= .03
    posix.cancel_itimer()
    assert posix.itimer_left() == 0
    assert not exited.wait(.08)
    assert calls == []


def test_arm_starts_no_thread_and_takes_no_thread_lock(windows, monkeypatch):
    exited, _ = windows
    count = threading.active_count()
    def forbidden(*args, **kwargs):
        pytest.fail('arming used a threading primitive')
    with monkeypatch.context() as patcher:
        patcher.setattr(threading, 'Thread', forbidden)
        patcher.setattr(threading, 'Lock', forbidden)
        patcher.setattr(threading, 'Event', forbidden)
        rig.arm_deadman(.03)
        assert threading.active_count() == count
    assert exited.wait(10)


def test_replacing_deadline_and_rescheduling_preserves_message(windows, monkeypatch):
    exited, calls = windows
    messages = []
    monkeypatch.setattr(rig, 'fatal_write', messages.append)
    rig.arm_deadman(.03, message=b'old')
    rig.arm_deadman(.2, message=b'new')
    assert not exited.wait(.06)
    assert 0 < posix.itimer_left() <= .2
    posix.set_itimer(.03)
    assert exited.wait(10)
    assert len(calls) == 1 and messages == [b'new']


def test_zero_reschedule_cancels(windows):
    exited, _ = windows
    rig.arm_deadman(.03)
    posix.set_itimer(0)
    assert not exited.wait(.08)
    assert posix.itimer_left() == 0


def test_reschedule_before_first_arm_still_terminates(windows):
    exited, calls = windows
    posix.set_itimer(.03)
    assert exited.wait(10)
    assert calls[0][0] == 1


def test_register_unregister_and_lock_free_drop(monkeypatch):
    monkeypatch.setattr(windeadman, '_handles', ())
    calls = []
    def clear(handle, operation):
        calls.append((handle, operation))
        if (handle, operation) == (123, 4):
            raise OSError('closed handle')
        return False
    monkeypatch.setattr(windeadman, '_escape', clear)
    first = windeadman.register_handle(123)
    other = windeadman.register_handle(456)
    reused = windeadman.register_handle(123)
    assert first is not reused
    snapshot = windeadman._handles
    assert snapshot == ((first, 123), (other, 456), (reused, 123))
    windeadman.drop_lines()
    assert calls == [(123, 4), (123, 6), (456, 4), (456, 6), (123, 4), (123, 6)]
    calls.clear()
    windeadman.unregister_handle(first)
    windeadman.unregister_handle(other)
    windeadman.unregister_handle(object())
    assert snapshot == ((first, 123), (other, 456), (reused, 123))
    assert windeadman._handles == ((reused, 123),)
    class ForbiddenLock:
        def __enter__(self):
            pytest.fail('drop took the registry lock')
        def __exit__(self, *args):
            pass
    monkeypatch.setattr(windeadman, '_handles_lock', ForbiddenLock())
    windeadman.drop_lines()
    assert calls == [(123, 4), (123, 6)]


@pytest.mark.parametrize('platform', ['darwin', 'win32'])
def test_handle_channels_use_platform_with_patched_os(monkeypatch, platform):
    from hfmodem.core import winproc

    calls = []
    monkeypatch.setattr(windeadman, '_handles', ())
    monkeypatch.setattr(windeadman, 'os', SimpleNamespace())
    monkeypatch.setattr(windeadman, 'sys', SimpleNamespace(platform=platform))
    monkeypatch.setattr(winproc, '_channels', object())
    monkeypatch.setattr(winproc, 'install_channels', lambda: calls.append(windeadman._handles))
    token = windeadman.register_handle(123)
    windeadman.unregister_handle(token)
    assert windeadman._handles == ()
    assert calls == ([((token, 123),), ()] if platform == 'win32' else [])


def test_firing_drops_every_registered_handle_before_exit(windows, monkeypatch):
    exited, calls = windows
    clears = []
    monkeypatch.setattr(windeadman, '_escape',
                        lambda *args: clears.append((*args, time.monotonic())) or False)
    tokens = [windeadman.register_handle(handle) for handle in (123, 456, 789)]
    windeadman.unregister_handle(tokens[1])
    rig.arm_deadman(.03)
    assert exited.wait(10)
    assert [(h, op) for h, op, _ in clears] == [(123, 4), (123, 6), (789, 4), (789, 6)]
    assert all(at <= calls[0][1] for _, _, at in clears)


@pytest.mark.wall_clock
def test_blocked_driver_cannot_hold_deadman_exit(windows, worker, monkeypatch):
    exited, calls = windows
    entered, unblock = threading.Event(), threading.Event()
    clearer_threads = []
    def clear(handle, operation):
        clearer_threads.append(threading.current_thread())
        entered.set()
        unblock.wait()
    monkeypatch.setattr(windeadman, '_escape', clear)
    windeadman.register_handle(123)
    start = time.monotonic()
    rig.arm_deadman(.03)
    try:
        assert entered.wait(10)
        assert exited.wait(10)
        assert calls[0][0] == 1
        within(calls[0][1] - start, 'deadman exit despite blocked driver', at_least=.1, at_most=.5)
        assert clearer_threads == [worker._clearer]
        assert worker._clearer.daemon
        assert not worker._clear_done.is_set()
    finally:
        unblock.set()
        assert worker._clear_done.wait(10)
        assert exited.wait(10)


@pytest.mark.parametrize('handler', [lambda signum, frame: None, signal.SIG_DFL])
def test_station_worker_drops_and_publishes_windows_fatal_request(windows, monkeypatch, handler):
    from hfmodem.station import process

    calls = []
    class Handoff(BaseException):
        pass
    def sleep(seconds):
        assert seconds == .1
        calls.append(('sleep',))
        raise Handoff
    def forbidden(*args, **kwargs):
        pytest.fail('Windows worker used os.kill or a threading primitive')
    def arm(seconds, *, message):
        calls.append(('arm', seconds, message))
        rig.arm_deadman(seconds, message=message)
    def getsignal(signum):
        calls.append(('getsignal', signum))
        return handler
    monkeypatch.setattr(process, 'os', SimpleNamespace(name='nt', kill=forbidden))
    monkeypatch.setattr(process, 'time', SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(process, 'signal', SimpleNamespace(
        SIGTERM=signal.SIGTERM, getsignal=getsignal,
        raise_signal=lambda signum: calls.append(('raise', signum))))
    monkeypatch.setattr(process, 'arm_deadman', arm)
    monkeypatch.setattr(process, 'threading', SimpleNamespace(
        current_thread=threading.current_thread, main_thread=threading.main_thread,
        Thread=forbidden, Lock=forbidden, Event=forbidden))
    monkeypatch.setattr(windeadman, '_escape', lambda *args: calls.append(('clear', *args)))
    windeadman.register_handle(123)
    class WorkerStation(process.Station):
        @property
        def _signals(self):
            pytest.fail('worker touched _signals')
        @_signals.setter
        def _signals(self, value):
            pytest.fail('worker touched _signals')
    station = object.__new__(WorkerStation)
    def fail():
        try:
            station.fatal_shutdown('worker failure')
        except Handoff:
            pass
    thread = threading.Thread(target=fail)
    thread.start()
    thread.join(10)
    assert not thread.is_alive()
    message = b'fatal_shutdown confirmed=false reason=deadman budget exhausted\n'
    assert calls == [('arm', 5.0, message), ('getsignal', signal.SIGTERM),
                     *([('raise', signal.SIGTERM)] if callable(handler) else []),
                     ('clear', 123, 4), ('clear', 123, 6), ('sleep',)]
    assert 4 < posix.itimer_left() <= 5
    assert station._fatal_reason == 'worker failure'
    assert posix._windows_deadman._record[0] == message


def test_station_worker_publishes_before_blocked_drop(windows, monkeypatch):
    from hfmodem.station import process

    entered, unblock, published = threading.Event(), threading.Event(), threading.Event()
    calls = []
    class Handoff(BaseException):
        pass
    def arm(seconds, *, message):
        calls.append(('arm', seconds, message))
        rig.arm_deadman(seconds, message=message)
    def publish(signum):
        calls.append(('raise', signum))
        published.set()
    def drop():
        calls.append(('drop',))
        entered.set()
        unblock.wait()
    def sleep(seconds):
        raise Handoff
    def forbidden(*args):
        pytest.fail('Windows worker used os.kill')
    monkeypatch.setattr(process, 'os', SimpleNamespace(name='nt', kill=forbidden))
    monkeypatch.setattr(process, 'arm_deadman', arm)
    monkeypatch.setattr(process, 'signal', SimpleNamespace(
        SIGTERM=signal.SIGTERM, getsignal=lambda signum: lambda *args: None,
        raise_signal=publish))
    monkeypatch.setattr(process, 'time', SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(windeadman, 'drop_lines', drop)
    station = object.__new__(process.Station)
    station._signals = 0
    def fail():
        try:
            station.fatal_shutdown('worker failure')
        except Handoff:
            pass
    thread = threading.Thread(target=fail, daemon=True)
    thread.start()
    try:
        assert entered.wait(10)
        assert thread.is_alive() and published.is_set()
        assert calls == [
            ('arm', 5.0, b'fatal_shutdown confirmed=false reason=deadman budget exhausted\n'),
            ('raise', signal.SIGTERM), ('drop',)]
        assert 4 < posix.itimer_left() <= 5
        assert station._signals == 0
    finally:
        unblock.set()
        thread.join(10)
        assert not thread.is_alive()


@pytest.mark.parametrize('after', [None, .2])
def test_ota_hold_reschedules_or_cancels_windows_deadline(windows, monkeypatch, after):
    from hfmodem.shrike import ota

    monkeypatch.setattr(ota, '_pending', None)
    monkeypatch.setattr(ota, '_depth', 0)
    rig.arm_deadman(.5)
    with ota.signals_held(after_s=after):
        assert posix.itimer_left() > 0
    if after is None:
        assert posix.itimer_left() == 0
    else:
        assert 0 < posix.itimer_left() <= after


def test_an_expired_deadline_still_reads_as_armed():
    """The worker polls, so a deadline can be past and not yet acted on. Read as
    zero there, it looked unarmed, and the unwind armed a fresh budget over it."""
    watchdog = SimpleNamespace(_word=ctypes.c_uint64(1), _clock=lambda: 10_000_001)
    assert windeadman.Watchdog.left(watchdog) > 0


class FakeKernel32:
    address = 0x123456789ABCDEF0

    def __init__(self, failure=None):
        self.calls = []
        self.pages = []
        self.failure = failure
        self.TerminateProcess = ctypes.c_void_p(self.address)
        self.WriteFile = ctypes.c_void_p(0x12340000)
        for name in ('VirtualAlloc', 'VirtualProtect', 'FlushInstructionCache',
                     'CreateThreadpool', 'SetThreadpoolThreadMaximum',
                     'SetThreadpoolThreadMinimum', 'CreateThreadpoolTimer', 'SetThreadpoolTimer', 'GetStdHandle'):
            setattr(self, name, self.function(name))

    def function(self, name):
        def call(*args):
            self.calls.append((name, *args))
            if self.failure == name:
                return 0
            if name == 'VirtualAlloc':
                self.pages.append(ctypes.create_string_buffer(4096))
                return ctypes.addressof(self.pages[-1])
            if name == 'CreateThreadpool':
                return 456
            if name == 'CreateThreadpoolTimer':
                return 123
            if name == 'SetThreadpoolTimer' and args[1] is not None:
                due = ctypes.cast(args[1], ctypes.POINTER(windeadman._FILETIME)).contents
                ticks = ctypes.c_int64(due.dwLowDateTime | due.dwHighDateTime << 32).value
                self.calls[-1] = (name, args[0], ticks, *args[2:])
            return 1
        return call

    @property
    def page(self):
        return ctypes.addressof(self.pages[1])

    def write(self, page, data, size):
        self.calls.append(('write', page, data, size))


def test_native_ceiling_never_binds_stderr_io():
    kernel = FakeKernel32()
    windeadman._NativeBackstop(kernel, memmove=kernel.write)
    assert not any(call[0] == 'GetStdHandle' for call in kernel.calls), 'ceiling binds blocking stderr'
    installed = next(call[2] for call in kernel.calls if call[0] == 'write' and call[1] == kernel.page)
    assert kernel.WriteFile.value.to_bytes(8, 'little') not in installed


def test_native_ceiling_event_does_not_alias_serial_gate_state():
    kernel = FakeKernel32()
    backstop = windeadman._NativeBackstop(kernel, memmove=kernel.write)
    handle = ctypes.c_uint64.from_address(ctypes.addressof(backstop.inflight) + 8)
    operation = ctypes.c_uint64.from_address(ctypes.addressof(backstop.inflight) + 16)
    handle.value, operation.value = 0x1122334455667788, 3
    assert backstop.off_unconfirmed.value == 0
    backstop.off_unconfirmed.value = 1
    assert handle.value == 0x1122334455667788 and operation.value == 3


def test_native_thunk_protection_and_timer_creation():
    kernel = FakeKernel32()
    backstop = windeadman._NativeBackstop(kernel, memmove=kernel.write)
    assert backstop.off_unconfirmed.value == 0
    assert ctypes.addressof(backstop.off_unconfirmed) == ctypes.addressof(backstop.word) + 1024
    calls = kernel.calls
    thunk = (bytes.fromhex('48 ba 08 00 fe 7f 00 00 00 00 48 8b 12 48 b8')
             + ctypes.addressof(backstop.word).to_bytes(8, 'little')
             + bytes.fromhex('48 8b 00 48 85 c0 74 23 48 05 a0 25 26 00 '
                             '48 39 c2 72 18 '
                             '48 c7 c1 ff ff ff ff ba 01 00 00 00 48 b8 '
                             'f0 de bc 9a 78 56 34 12 ff e0 c3'))
    assert len(thunk) == 67
    assert thunk == windeadman._thunk(ctypes.addressof(backstop.word), kernel.address)
    assert 29 + 2 + thunk[30] == 66
    assert 40 + 2 + thunk[41] == 66
    assert thunk[66:] == b'\xc3'
    # The original grace/termination proof is still the tail of the installed
    # callback; native OFF dispatch precedes it even if the pool wakes late.
    installed = windeadman._thunk(ctypes.addressof(backstop.word), kernel.address,
                                  ctypes.addressof(backstop.off_slots),
                                  ceiling_event=ctypes.addressof(backstop.off_unconfirmed))
    committed_tail = windeadman._thunk(ctypes.addressof(backstop.committed), kernel.address)
    assert installed.endswith(committed_tail + b'\xc3')
    assert not any(backstop.off_slots) and len(backstop.off_slots) == 64
    assert backstop.word.value == 0
    assert ctypes.addressof(backstop.word) % 8 == 0
    assert [call[0] for call in calls] == [
        'VirtualAlloc', 'VirtualAlloc', 'write', 'VirtualProtect', 'FlushInstructionCache',
        'CreateThreadpool', 'SetThreadpoolThreadMaximum',
        'SetThreadpoolThreadMinimum', 'CreateThreadpoolTimer', 'SetThreadpoolTimer']
    assert calls[0] == calls[1] == ('VirtualAlloc', None, 4096, 0x3000, 0x04)
    assert calls[-1] == ('SetThreadpoolTimer', 123, -200000, 20, 0)
    calls = calls[1:-1]
    assert calls[1] == ('write', kernel.page, installed, len(installed))
    assert calls[2][1:4] == (kernel.page, 4096, 0x20)
    assert ctypes.cast(calls[2][4], ctypes.POINTER(ctypes.c_uint32))[0] == 0
    assert calls[3] == ('FlushInstructionCache', -1, kernel.page, len(installed))
    assert calls[4:7] == [('CreateThreadpool', None),
                          ('SetThreadpoolThreadMaximum', 456, 1),
                          ('SetThreadpoolThreadMinimum', 456, 1)]
    assert calls[7][1:3] == (kernel.page, None)
    env = ctypes.cast(calls[7][3], ctypes.POINTER(windeadman._TP_CALLBACK_ENVIRON_V3)).contents
    assert ctypes.sizeof(env) == 72 and ctypes.alignment(env) == 8
    assert [(name, getattr(type(env), name).offset) for name, _ in env._fields_] == [
        ('Version', 0), ('Pool', 8), ('CleanupGroup', 16),
        ('CleanupGroupCancelCallback', 24), ('RaceDll', 32), ('ActivationContext', 40),
        ('FinalizationCallback', 48), ('u', 56), ('CallbackPriority', 60), ('Size', 64)]
    assert (env.Version, env.Pool, env.u.Flags, env.CallbackPriority, env.Size) == (3, 456, 0, 1, 72)
    assert all(getattr(env, name) is None for name in (
        'CleanupGroup', 'CleanupGroupCancelCallback', 'RaceDll',
        'ActivationContext', 'FinalizationCallback'))
    assert backstop._timer == 123
    pointer, dword = ctypes.c_void_p, ctypes.c_uint32
    signatures = {
        'VirtualAlloc': ([pointer, ctypes.c_size_t, dword, dword], pointer),
        'VirtualProtect': ([pointer, ctypes.c_size_t, dword, ctypes.POINTER(dword)], ctypes.c_int),
        'FlushInstructionCache': ([pointer, pointer, ctypes.c_size_t], ctypes.c_int),
        'CreateThreadpool': ([pointer], pointer),
        'SetThreadpoolThreadMaximum': ([pointer, dword], None),
        'SetThreadpoolThreadMinimum': ([pointer, dword], ctypes.c_int),
        'CreateThreadpoolTimer': ([pointer, pointer,
                                  ctypes.POINTER(windeadman._TP_CALLBACK_ENVIRON_V3)], pointer),
        'SetThreadpoolTimer': ([pointer, ctypes.POINTER(windeadman._FILETIME), dword, dword], None),
    }
    for name, (args, result) in signatures.items():
        assert getattr(kernel, name).argtypes == args
        assert getattr(kernel, name).restype is result


def unstarted_worker(kernel=None, clock=lambda: 100_000_000):
    worker = object.__new__(windeadman.Watchdog)
    worker._backstop = (windeadman._NativeBackstop(kernel, memmove=kernel.write)
                        if kernel else None)
    worker._word = worker._backstop.word if kernel else ctypes.c_uint64()
    worker._clock = clock
    worker._record = (None, None)
    worker._fired = None
    return worker


@pytest.mark.parametrize('stop,expected', [
    (0, [100_501_000, 101_000_000, 100_251_000, 0, 0, 0, 0]),
    (.04, [100_400_000, 100_400_000, 100_251_000,
           100_400_000, 100_400_000, 100_400_000, 100_400_000]),
    (.075, [100_501_000, 100_750_000, 100_251_000,
            100_750_000, 100_750_000, 100_750_000, 100_750_000]),
    (.2, [100_501_000, 101_000_000, 100_251_000,
          102_000_000, 102_000_000, 102_000_000, 102_000_000]),
])
def test_native_arm_rearm_cancel_and_reschedule_are_single_stores(monkeypatch, stop, expected):
    kernel = FakeKernel32()
    worker = unstarted_worker(kernel)
    word, stores = worker._word, []
    class Word:
        @property
        def value(self):
            return word.value
        @value.setter
        def value(self, value):
            stores.append(value)
            word.value = value
    worker._word = Word()
    kernel.calls.clear()
    def forbidden(*args, **kwargs):
        pytest.fail('arming used a threading primitive')
    for name in ('Thread', 'Lock', 'Event'):
        monkeypatch.setattr(threading, name, forbidden)
    if stop:
        worker.stop(stop)
        assert stores == [100_000_000 + round(stop * windeadman._TICKS_PER_SECOND)]
        stores.clear()
    worker.arm(.0501, 'message', print)
    assert worker.left() == pytest.approx(min(.0501, stop) if stop else .0501)
    worker.arm(.1, 'replacement', print)
    worker.reschedule(.0251)
    assert worker._record == ('replacement', print)
    worker.cancel()
    assert worker.left() == stop
    worker.arm(0)
    worker.arm(None)
    worker.reschedule(0)
    assert stores == expected
    assert word.value == expected[-1] and kernel.calls == []
    assert worker.native
    with pytest.raises(AttributeError):
        worker.native = False


def test_deadline_defaults_are_independent_between_workers():
    stopped = unstarted_worker()
    timer = unstarted_worker()
    stopped.stop(.2)
    assert stopped._word.value == 102_000_000
    assert stopped._timer_deadline == 0
    timer.arm(.3)
    assert timer._word.value == 103_000_000
    assert timer._stop_deadline == 0
    timer.cancel()
    assert timer._word.value == 0
    assert stopped._word.value == 102_000_000


@pytest.mark.parametrize('seconds,ticks', [(.00000001, 1), (.00000011, 2), (.3, 3000000)])
def test_deadline_rounds_up(seconds, ticks):
    worker = unstarted_worker(clock=lambda: 1)
    worker.arm(seconds)
    assert worker._word.value == 1 + ticks


@pytest.mark.parametrize('inner', [None, .2])
def test_arm_from_reentrant_clock_publishes_one_state(inner):
    kernel = FakeKernel32()
    worker = unstarted_worker(kernel)
    entered = False
    def clock():
        nonlocal entered
        if not entered:
            entered = True
            worker.arm(inner, 'inner', print)
        return 100_000_000
    worker._clock = clock
    kernel.calls.clear()
    worker.arm(.1, 'outer', print)
    assert worker._word.value == worker._backstop.word.value == 101_000_000
    assert worker._record == ('outer', print)
    assert kernel.calls == []


def test_worker_reads_word_fires_once_and_can_rearm_in_callback(monkeypatch):
    worker = unstarted_worker(clock=lambda: 100_000_000)
    worker._word.value = 99_000_000
    calls = []
    def write(message):
        calls.append(message)
        worker.arm(.1, 'new', calls.append)
    worker._record = ('old', write)
    worker._clear_done = SimpleNamespace(clear=lambda: None, wait=lambda timeout: None)
    worker._clear_requested = SimpleNamespace(set=lambda: None)
    class Stop(BaseException):
        pass
    sleeps = 0
    def sleep(seconds):
        nonlocal sleeps
        sleeps += 1
        if sleeps == 2:
            worker._clock = lambda: 102_000_000
        if sleeps == 5:
            raise Stop
    monkeypatch.setattr(windeadman, 'os', SimpleNamespace(_exit=lambda code: calls.append(code)))
    monkeypatch.setattr(windeadman, '_pause', sleep)
    with pytest.raises(Stop):
        worker._run()
    assert calls == ['old', 1, 'new', 1]
    assert worker._word.value == 101_000_000
    assert worker._record == ('new', calls.append)


def test_clock_reads_precise_interrupt_time_or_monotonic_ticks(monkeypatch):
    def precise(pointer):
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_uint64))[0] = 123456
    monkeypatch.setattr(windeadman, '_precise', precise)
    assert windeadman._clock() == 123456
    monkeypatch.setattr(windeadman, '_precise', None)
    monkeypatch.setattr(windeadman, 'time', SimpleNamespace(monotonic_ns=lambda: 12345678))
    assert windeadman._clock() == 123456


@pytest.mark.parametrize('failure', ['VirtualAlloc', 'VirtualProtect',
                                   'FlushInstructionCache', 'CreateThreadpool',
                                   'SetThreadpoolThreadMinimum', 'CreateThreadpoolTimer'])
def test_native_construction_failure_warns_once_and_python_still_fires(monkeypatch, failure):
    native = windeadman._NativeBackstop
    kernel = FakeKernel32(failure)
    exited, codes = threading.Event(), []
    def exit(code):
        codes.append(code)
        exited.set()
    monkeypatch.setattr(windeadman, 'os', SimpleNamespace(name='nt', _exit=exit))
    monkeypatch.setattr(windeadman.platform, 'machine', lambda: 'AMD64')
    monkeypatch.setattr(ctypes, 'WinDLL', lambda *a, **k: kernel, raising=False)
    monkeypatch.setattr(windeadman, '_NativeBackstop',
                        lambda k: native(k, memmove=kernel.write))
    with pytest.warns(RuntimeWarning, match=f'{failure} failed') as warnings:
        worker = windeadman.Watchdog()
    assert len(warnings) == 1 and not worker.native
    try:
        worker.arm(.02)
        assert exited.wait(10) and codes == [1]
    finally:
        worker.cancel()


def test_non_amd64_warns_without_loading_kernel32(monkeypatch):
    monkeypatch.setattr(windeadman, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(windeadman.platform, 'machine', lambda: 'ARM64')
    def forbidden(*args, **kwargs):
        pytest.fail('unsupported architecture touched native APIs')
    monkeypatch.setattr(ctypes, 'WinDLL', forbidden, raising=False)
    with pytest.warns(RuntimeWarning, match='requires Windows AMD64') as warnings:
        worker = windeadman.Watchdog()
    assert len(warnings) == 1 and not worker.native


def test_off_windows_never_loads_native_apis(monkeypatch):
    monkeypatch.setattr(windeadman, 'os', SimpleNamespace(name='posix'))
    def forbidden(*args, **kwargs):
        pytest.fail('POSIX touched native APIs')
    monkeypatch.setattr(ctypes, 'WinDLL', forbidden, raising=False)
    assert windeadman.Watchdog()._backstop is None


def test_warning_as_error_does_not_prevent_python_fallback(monkeypatch):
    exited = threading.Event()
    monkeypatch.setattr(windeadman, 'os', SimpleNamespace(name='nt', _exit=lambda code: exited.set()))
    monkeypatch.setattr(windeadman.platform, 'machine', lambda: 'ARM64')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        worker = windeadman.Watchdog()
    assert not worker.native
    try:
        worker.arm(.02)
        assert exited.wait(10)
    finally:
        worker.cancel()


def test_amd64_constructs_native_timer_before_workers_start(monkeypatch):
    native = windeadman._NativeBackstop
    kernel = FakeKernel32()
    monkeypatch.setattr(windeadman, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(windeadman.platform, 'machine', lambda: 'AMD64')
    loads = []
    def load(name, **kwargs):
        loads.append((name, kwargs))
        return kernel
    monkeypatch.setattr(ctypes, 'WinDLL', load, raising=False)
    monkeypatch.setattr(windeadman, '_NativeBackstop',
                        lambda k: native(k, memmove=kernel.write))
    def start(thread):
        assert kernel.calls[-1] == ('SetThreadpoolTimer', 123, -200000, 20, 0)
    monkeypatch.setattr(threading.Thread, 'start', start)
    worker = windeadman.Watchdog()
    assert worker.native
    assert loads == [('kernel32', {'use_last_error': True})]


@pytest.mark.parametrize('replacement', [0, 20_000_000])
def test_native_snapshot_cancel_or_extend_between_loads(replacement):
    word_address, terminate = 0x1000, 0x2000
    code = windeadman._thunk(word_address, terminate)
    memory = {windeadman._INTERRUPT_TIME: 12_000_000, word_address: 10_500_000}
    registers = {'rax': 0, 'rdx': 0}
    pc, zero, below, suspended = 0, False, False, False
    while True:
        op = code[pc:pc + 3]
        if code[pc:pc + 2] in (b'\x48\xba', b'\x48\xb8'):
            reg = 'rdx' if code[pc + 1] == 0xba else 'rax'
            registers[reg] = int.from_bytes(code[pc + 2:pc + 10], 'little')
            pc += 10
        elif op in (b'\x48\x8b\x12', b'\x48\x8b\x00'):
            reg = 'rdx' if op[-1] == 0x12 else 'rax'
            registers[reg] = memory[registers[reg]]
            pc += 3
            if not suspended:
                suspended = True
                memory[word_address] = replacement
                memory[windeadman._INTERRUPT_TIME] = 14_000_000
        elif op == b'\x48\x85\xc0':
            zero = registers['rax'] == 0
            pc += 3
        elif code[pc:pc + 2] == b'\x48\x05':
            registers['rax'] += int.from_bytes(code[pc + 2:pc + 6], 'little')
            pc += 6
        elif op == b'\x48\x39\xc2':
            below = registers['rdx'] < registers['rax']
            pc += 3
        elif code[pc] in (0x74, 0x72):
            taken = zero if code[pc] == 0x74 else below
            pc += 2 + (code[pc + 1] if taken else 0)
        else:
            assert suspended and code[pc:] == b'\xc3', 'stale snapshot reached termination'
            break


def test_precise_clock_binding_uses_pydll(monkeypatch):
    precise = SimpleNamespace()
    loads = []
    def load(name):
        loads.append(name)
        return SimpleNamespace(QueryInterruptTimePrecise=precise)
    monkeypatch.setattr(ctypes, 'PyDLL', load)
    assert windeadman._bind_precise() is precise
    assert loads == ['kernelbase']
    assert precise.argtypes == [ctypes.POINTER(ctypes.c_uint64)]
    assert precise.restype is None


@pytest.mark.skipif(os.name != 'nt', reason='requires Windows kernelbase')
def test_precise_clock_binding_keeps_gil():
    assert windeadman._bind_precise()._flags_ & ctypes._FUNCFLAG_PYTHONAPI


@pytest.mark.parametrize('offset', [0, 1, 2_500_000, 2**64])
def test_deadline_overflow_preserves_existing_publication(offset):
    grace = int(windeadman._BACKSTOP_GRACE * windeadman._TICKS_PER_SECOND)
    worker = unstarted_worker(clock=lambda: 2**64 - grace - 10 + offset)
    worker._word.value = 123
    worker._record = ('existing', print)
    with pytest.raises(ValueError, match='uint64'):
        worker.arm(.000001, 'replacement', None)
    assert worker._word.value == 123
    assert worker._record == ('existing', print)


def test_deadline_with_last_available_grace_tick_is_accepted():
    grace = int(windeadman._BACKSTOP_GRACE * windeadman._TICKS_PER_SECOND)
    worker = unstarted_worker(clock=lambda: 2**64 - grace - 11)
    worker.arm(.000001)
    assert worker._word.value == 2**64 - grace - 1


@pytest.mark.parametrize('seconds,milliseconds', [(0, 0), (.00001, 1), (.0011, 2), (.05, 50)])
def test_native_poll_wait_rounds_up_without_allocating_timer_handles(monkeypatch, seconds, milliseconds):
    calls = []
    monkeypatch.setattr(windeadman, '_sleep', calls.append, raising=False)
    monkeypatch.setattr(windeadman.time, 'sleep', lambda _: pytest.fail('transient timer sleep'))
    windeadman._pause(seconds)
    assert calls == [milliseconds]


def test_off_wait_does_not_return_without_dispatch_confirmation(monkeypatch):
    off = windeadman._RigctldOff.__new__(windeadman._RigctldOff)
    off._lock = threading.RLock()
    off._page = 1
    off._cursor = ctypes.c_uint32()
    off._inflight = ctypes.c_uint32()
    messages, pauses = [], []
    monkeypatch.setattr(windeadman, '_stop_write', messages.append)
    now = [0.0]
    monkeypatch.setattr(windeadman.time, 'monotonic', lambda: now[0])
    def pause(seconds):
        pauses.append(seconds)
        now[0] += .1
        if len(pauses) == 12:
            off._cursor.value = 4
    monkeypatch.setattr(windeadman, '_pause', pause)
    off.fire()
    assert off._cursor.value == 4, 'expiry returned while zero OFF bytes were dispatched'
    assert messages and b'OFF' in b''.join(messages)


def test_hook_callback_samples_clock_before_mutable_deadline():
    word = 0x1122334455667700
    code = windeadman._thunk(word, 0x2000, 0x3000)
    clock = b'\x48\xba' + windeadman._INTERRUPT_TIME.to_bytes(8, 'little')
    deadline = b'\x48\xb8' + word.to_bytes(8, 'little')
    assert code.index(clock) < code.index(deadline), 'suspension commits a stale deadline'


@pytest.mark.parametrize('replacement', [0, 20_000_000])
@pytest.mark.parametrize('suspend', ['sample', 'load', 'compare'])
def test_hook_snapshot_cannot_commit_a_superseded_deadline(replacement, suspend):
    word, hooks = 0x1000, 0x3000
    code = windeadman._thunk(word, 0x2000, hooks)
    memory = {windeadman._INTERRUPT_TIME: 11_000_000, word: 10_000_000, word + 8: 0}
    regs = {'rax': 0, 'rdx': 0, 'r10': 0}
    pc, zero, below, suspended = 0, False, False, False
    for _ in range(100):
        op = code[pc:pc + 3]
        event = None
        if code[pc:pc + 2] in (b'\x48\xb8', b'\x48\xba', b'\x49\xba'):
            reg = {b'\x48\xb8': 'rax', b'\x48\xba': 'rdx', b'\x49\xba': 'r10'}[code[pc:pc+2]]
            regs[reg] = int.from_bytes(code[pc+2:pc+10], 'little')
            pc += 10
        elif op in (b'\x48\x8b\x00', b'\x48\x8b\x12'):
            reg = 'rax' if op[-1] == 0 else 'rdx'
            address = regs[reg]
            regs[reg] = memory[address]
            event = 'sample' if address == windeadman._INTERRUPT_TIME else 'load' if address == word else None
            pc += 3
        elif op == b'\x48\x85\xc0':
            zero = regs['rax'] == 0
            pc += 3
        elif op == b'\x48\x39\xc2':
            below = regs['rdx'] < regs['rax']
            event = 'compare'
            pc += 3
        elif code[pc:pc+9] == bytes.fromhex('53 48 89 c3 48 89 c1 31 d2'):
            regs['rbx'] = regs['rcx'] = regs['rax']
            regs['rdx'] = 0
            pc += 9
        elif code[pc:pc+6] == bytes.fromhex('f0 49 0f c7 0a 5b'):
            address = regs['r10']
            zero = (memory[address], memory[address + 8]) == (regs['rax'], regs['rdx'])
            if zero:
                memory[address], memory[address + 8] = regs['rbx'], regs['rcx']
            else:
                regs['rax'], regs['rdx'] = memory[address], memory[address + 8]
            pc += 6
        elif code[pc:pc+2] in (b'\x0f\x84', b'\x0f\x85', b'\x0f\x82'):
            take = {0x84: zero, 0x85: not zero, 0x82: below}[code[pc+1]]
            pc += 6 + (int.from_bytes(code[pc+2:pc+6], 'little', signed=True) if take else 0)
        elif code[pc] == 0xc3:
            assert not memory[word + 8]
            return
        else:
            pytest.fail('superseded deadline reached commit: ' + code[pc:pc+8].hex())
        if event == suspend and not suspended:
            suspended = True
            memory[word] = replacement
            memory[windeadman._INTERRUPT_TIME] = 15_000_000
    pytest.fail('callback did not return')


@pytest.mark.parametrize('error', [KeyboardInterrupt, SystemExit, BaseException, RuntimeError, OSError])
@pytest.mark.parametrize('level', ['T 1', 'T 0'])
@pytest.mark.parametrize('stage', ['send', 'wrapper', 'timeout', 'recv', 'split', 'decode',
                                   'nonblocking', 'detach', 'append', 'receive-timeout', 'clock'])
def test_native_ptt_interruption_poisoning(monkeypatch, error, level, stage):
    """Every send/reply boundary must fail closed, including BaseException."""
    off = windeadman._RigctldOff.__new__(windeadman._RigctldOff)
    off._lock = threading.RLock()
    off._watchdog = SimpleNamespace(expired=False)
    off._uncertain = False
    off._sync_failed = False
    off._cursor = ctypes.c_uint32()
    off._timeout, off._socket, off._buffer = 1, 123, b''
    detached, sent, injected = [], [], []
    real_clock = time.monotonic
    def clock():
        if sent:
            fault('clock')
        return real_clock()
    monkeypatch.setattr(windeadman, 'time', SimpleNamespace(**dict(vars(time), monotonic=clock)))
    def fault(at):
        if stage == at and not injected:
            injected.append(at)
            raise error('injected ' + at)
    class Line(bytes):
        def decode(self, *args):
            fault('decode')
            return super().decode(*args)
    class Buffer(bytes):
        def split(self, *args):
            fault('split')
            return Line(b'RPRT 0'), b''
    class Borrowed:
        def settimeout(self, value):
            fault('receive-timeout' if sent else 'timeout')
        def recv(self, size):
            fault('recv')
            if stage == 'append':
                class Chunk:
                    def __radd__(self, other):
                        fault('append')
                return Chunk()
            return b'RPRT 0\n'
        def setblocking(self, value):
            fault('nonblocking')
        def detach(self):
            detached.append(True)
            fault('detach')
    def wrapper(**kwargs):
        fault('wrapper')
        return Borrowed()
    def send(*args):
        sent.append(True)
        fault('send')
        off._buffer = b'' if stage in ('recv', 'append', 'receive-timeout') else Buffer(b'RPRT 0\n')
        return 4
    off._off = send
    monkeypatch.setattr(windeadman.socket, 'socket', wrapper)
    with pytest.raises(error):
        off.command(level, _key_send=send)
    assert off._uncertain, stage
    if stage not in ('send', 'wrapper'):
        assert detached, 'borrowed native handle was not detached after interruption'


def test_native_owner_never_accepts_a_stale_reply_after_rollback(monkeypatch):
    off = windeadman._RigctldOff.__new__(windeadman._RigctldOff)
    off._lock = threading.RLock()
    off._watchdog = SimpleNamespace(expired=False)
    off._uncertain, off._sync_failed = False, False
    off._cursor = ctypes.c_uint32(4)
    off._timeout, off._socket, off._buffer = 1, 123, b''
    wire, replies = [], []
    fail = [True]
    def send(owner, raw):
        wire.append(raw)
        replies.append(b'RPRT 0\n')
    def lower():
        wire.append(b'T 0\n')
        off._cursor.value = 4
        replies.append(b'RPRT -1\n' if wire.count(b'T 1\n') == 2 else b'RPRT 0\n')
        return 4
    def sync():
        wire.append(b'+t \n')
        replies.append(b'get_ptt:\nPTT: 0\nRPRT 0\n')
        return 4
    class Borrowed:
        def settimeout(self, value): pass
        def setblocking(self, value): pass
        def detach(self): pass
        def recv(self, size):
            if fail[0]:
                fail[0] = False
                raise KeyboardInterrupt('ON reply interrupted')
            return replies.pop(0)
    monkeypatch.setattr(windeadman.socket, 'socket', lambda **kw: Borrowed())
    off._off, off._sync = lower, sync
    with pytest.raises(KeyboardInterrupt):
        off.command('T 1', _key_send=send)
    assert off._uncertain
    # The key window's rollback OFF must drain ON's stale successful reply.
    assert off.command('T 0') == 'RPRT 0'
    assert off.command('T 1', _key_send=send) == 'RPRT 0'
    assert off.command('T 0') == 'RPRT -1', 'stale ON acknowledgement confirmed refused OFF'
    assert wire == [b'T 1\n', b'T 0\n', b'+t \n', b'T 0\n', b'T 1\n', b'T 0\n']


@pytest.mark.parametrize('result,elapsed,terminated', [(0, .9, False), (-1, .9, False),
                                                     (4, .3, True), (0, 2.01, True)])
@pytest.mark.parametrize('record_event', [False, True])
def test_expiry_executes_dispatch_result_before_termination(result, elapsed, terminated, record_event):
    """Decode the installed AMD64 path with a committed expiry and busy OFF.

    Native loopback acceptance separately executes these bytes on Windows.
    This decoder makes the dispatch/ceiling decision testable on macOS too.
    """
    word, hooks, callback, terminate = 0x1000, 0x3000, 0x4000, 0x5000
    event = 0x6000
    code = windeadman._thunk(word, terminate, hooks, **({'ceiling_event': event} if record_event else {}))
    memory = {word + 8: 10_000_000,
              windeadman._INTERRUPT_TIME: 10_000_000 + int(elapsed * windeadman._TICKS_PER_SECOND),
              **{hooks + i * 8: callback if i in (0, 63) else 0 for i in range(64)}}
    memory[event] = 0
    regs = dict(rax=0, rbx=0, rcx=0, rdx=0, rsi=0, rdi=0, r11=0)
    pc, zero, below, greater, calls = 0, False, False, False, 0
    for _ in range(2000):
        tail = code[pc:]
        if tail[0] == 0xc3:
            assert not terminated and calls == 2
            assert memory[event] == 0
            return
        if tail[:2] == b'\xff\xe0':
            assert regs['rax'] == terminate and terminated and calls == 2
            assert memory[event] == (1 if record_event and result <= 0 else 0)
            return
        if tail[:2] == b'\x49\xbb':
            regs['r11'] = int.from_bytes(tail[2:10], 'little')
            pc += 10
        elif tail[:7] == bytes.fromhex('41 c7 03 01 00 00 00'):
            memory[regs['r11']] = 1
            pc += 7
        elif tail[:2] in (b'\x48\xb8', b'\x48\xbb', b'\x48\xba'):
            register = {0xb8: 'rax', 0xbb: 'rbx', 0xba: 'rdx'}[tail[1]]
            regs[register] = int.from_bytes(tail[2:10], 'little')
            pc += 10
        elif tail[:3] in (b'\x48\x8b\x00', b'\x48\x8b\x03', b'\x48\x8b\x12'):
            dest, source = {0: ('rax', 'rax'), 3: ('rax', 'rbx'), 0x12: ('rdx', 'rdx')}[tail[2]]
            regs[dest] = memory[regs[source]]
            pc += 3
        elif tail[:3] == bytes.fromhex('48 85 c0'):
            zero = regs['rax'] == 0
            pc += 3
        elif tail[:2] in (bytes.fromhex('85 c0'), bytes.fromhex('85 ff')):
            value = regs['rax' if tail[1] == 0xc0 else 'rdi']
            zero, greater = value == 0, value > 0
            pc += 2
        elif tail[:2] in (b'\x0f\x84', b'\x0f\x85', b'\x0f\x82'):
            take = {0x84: zero, 0x85: not zero, 0x82: below}[tail[1]]
            pc += 6 + (int.from_bytes(tail[2:6], 'little', signed=True) if take else 0)
        elif tail[0] in (0x74, 0x75, 0x72, 0x7f):
            take = {0x74: zero, 0x75: not zero, 0x72: below, 0x7f: greater}[tail[0]]
            pc += 2 + (int.from_bytes(tail[1:2], 'little', signed=True) if take else 0)
        elif tail[:2] == b'\xff\xd0':
            assert regs['rax'] == callback
            calls += 1
            regs['rax'] = result if calls == 1 else 4  # a later success must not erase busy
            pc += 2
        elif tail[:3] == bytes.fromhex('83 cf 01'):
            regs['rdi'] |= 1
            pc += 3
        elif tail[:2] == bytes.fromhex('31 ff'):
            regs['rdi'] = 0
            pc += 2
        elif tail[0] == 0xbe:
            regs['rsi'] = int.from_bytes(tail[1:5], 'little')
            pc += 5
        elif tail[:4] == bytes.fromhex('48 83 c3 08'):
            regs['rbx'] += 8
            pc += 4
        elif tail[:2] == bytes.fromhex('ff ce'):
            regs['rsi'] -= 1
            zero = regs['rsi'] == 0
            pc += 2
        elif tail[:2] == bytes.fromhex('48 05'):
            regs['rax'] += int.from_bytes(tail[2:6], 'little')
            pc += 6
        elif tail[:3] == bytes.fromhex('48 39 c2'):
            below = regs['rdx'] < regs['rax']
            pc += 3
        elif tail[:3] == bytes.fromhex('48 c7 c1'):
            regs['rcx'] = -1
            pc += 7
        elif tail[0] == 0xba:
            regs['rdx'] = int.from_bytes(tail[1:5], 'little')
            pc += 5
        elif tail[:3] in (bytes.fromhex('48 83 ec'), bytes.fromhex('48 83 c4')):
            pc += 4  # shadow space; nonvolatile saves are balanced by the native test
        elif tail[0] in (0x53, 0x56, 0x57, 0x5b, 0x5e, 0x5f):
            pc += 1
        else:
            pytest.fail('unreviewed native expiry instruction: ' + tail[:10].hex())
    pytest.fail('native expiry did not return or terminate')


@pytest.mark.parametrize('error', [KeyboardInterrupt, SystemExit, BaseException, RuntimeError, OSError])
@pytest.mark.parametrize('stage', ['dispatch', 'header', 'value', 'end'])
def test_interrupted_sentinel_never_reuses_its_own_stale_marker(monkeypatch, error, stage):
    off = windeadman._RigctldOff.__new__(windeadman._RigctldOff)
    off._lock = threading.RLock()
    off._watchdog = SimpleNamespace(expired=False)
    off._uncertain, off._sync_failed = True, False
    off._cursor = ctypes.c_uint32(4)
    off._timeout, off._socket, off._buffer = 1, 123, b''
    dispatched, syncs, reads = [], [], []
    def lower():
        dispatched.append(True)
        return 4
    def sync():
        syncs.append(True)
        if stage == 'dispatch':
            raise error('sentinel dispatch')
        return 4
    class Borrowed:
        def settimeout(self, value): pass
        def setblocking(self, value): pass
        def detach(self): pass
        def recv(self, size):
            index = len(reads)
            reads.append(True)
            if index == {'header': 0, 'value': 1, 'end': 2}[stage]:
                raise error('sentinel receive')
            return [b'get_ptt:\n', b'PTT: 0\n', b'RPRT 0\n'][index]
    off._off, off._sync = lower, sync
    monkeypatch.setattr(windeadman.socket, 'socket', lambda **kw: Borrowed())
    with pytest.raises(error):
        off.command('T 0')
    assert off._uncertain and off._sync_failed
    for level in ('T 1', 'T 0'):
        with pytest.raises(OSError, match='reply ownership'):
            off.command(level, _key_send=lambda *a: pytest.fail('uncertain ON admitted'))
    assert len(syncs) == 1 and len(dispatched) == 2


@pytest.mark.parametrize('reply', [b'RPRT 0\n', b'get_ptt:\nRPRT -1\n',
                                    b'get_ptt:\nPTT: 0\nRPRT -1\n',
                                    b'get_ptt:\nPTT: 99\nRPRT 0\n'])
def test_sentinel_requires_complete_unambiguous_extended_reply(monkeypatch, reply):
    off = windeadman._RigctldOff.__new__(windeadman._RigctldOff)
    off._lock = threading.RLock()
    off._watchdog = SimpleNamespace(expired=False)
    off._uncertain, off._sync_failed = True, False
    off._cursor = ctypes.c_uint32(4)
    off._timeout, off._socket, off._buffer = 1, 123, reply
    off._off, off._sync = lambda: 4, lambda: 4
    class Borrowed:
        def settimeout(self, value): pass
        def setblocking(self, value): pass
        def detach(self): pass
        def recv(self, size): return b''
    monkeypatch.setattr(windeadman.socket, 'socket', lambda **kw: Borrowed())
    with pytest.raises(OSError):
        off.command('T 0')
    assert off._uncertain and off._sync_failed


def test_committed_expiry_lowers_without_resynchronizing_or_confirming(monkeypatch):
    off = windeadman._RigctldOff.__new__(windeadman._RigctldOff)
    off._lock = threading.RLock()
    off._watchdog = SimpleNamespace(expired=True)
    off._uncertain, off._sync_failed = True, False
    off._cursor = ctypes.c_uint32(4)
    off._timeout, off._socket, off._buffer = 1, 123, b'RPRT 0\n'
    sent = []
    off._off = lambda: sent.append('OFF') or 4
    monkeypatch.setattr(windeadman.socket, 'socket', lambda **kw: pytest.fail('expiry borrowed a reply stream'))
    with pytest.raises(OSError, match='committed expiry'):
        off.command('T 0')
    assert sent == ['OFF'] and off._uncertain
    with pytest.raises(OSError, match='committed expiry'):
        off.command('T 1', _key_send=lambda *a: pytest.fail('expiry admitted ON'))
    assert sent == ['OFF'] and off._uncertain
