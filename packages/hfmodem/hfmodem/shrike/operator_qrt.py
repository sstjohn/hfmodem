# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The standalone operator's finite close request, independent of link timers."""
import contextlib
from functools import wraps
import os
import select
import signal
import sys
import threading
import time

from hfmodem.core import cwid


class QrtStop(BaseException):
    pass


class QrtExpired(BaseException):
    pass


def flight_lifetime(method):
    @wraps(method)
    def run(args):
        previous = getattr(args, '_operator_interrupts', None)
        with contextlib.ExitStack() as lifetime:
            args._operator_interrupts = lifetime
            try:
                return method(args)
            except (QrtStop, QrtExpired):
                qrt = getattr(args, '_operator_qrt_state', None)
                if qrt is not None:
                    qrt.phase = 'cleanup'
                    qrt.report()
                return 1
            finally:
                args._operator_interrupts = previous
                args._operator_qrt_state = None
    return run


class OperatorQrt:
    seconds = 30.
    cleanup_s = 5.

    def __init__(self, tx, call, *, clock=time.monotonic):
        self.tx, self.call, self.clock = tx, call, clock
        self.requested = self.started = self.confirmed = self.reported = False
        self.target = None
        self.phase = 'protocol'
        self.wall = self.sample = None
        self.signals_done = threading.Event()
        self.signals_stopped = threading.Event()
        self.finished = threading.Event()
        self.expiring = self.exhausted = False
        self.restore_terminal = lambda: None
        self.watchdog = None
        # Five short slots cover ID projection aging and slot alignment;
        # reserve the waveform and teardown before the operator deadline too.
        self.reserve = self.cleanup_s + 6.25 + cwid.duration(
            call, wpm=getattr(tx, '_host_cw_lpm', cwid.WPM * 5) / 5) + tx.settle
        self.protocol_s = max(0., self.seconds - self.reserve)

    def now_sample(self):
        live = getattr(self.tx, 'live', None)
        return max(live.pos, int(live.sample_now())) if live is not None else 0

    def request(self, *, watchdog=True):
        if self.requested:
            print('QRT already in progress', flush=True)
            return
        self.wall, self.sample = self.clock(), self.now_sample()
        self.requested = True
        if watchdog:
            self.watchdog = threading.Thread(target=self._watch, name='operator-qrt-limit', daemon=True)
            self.watchdog.start()

    def _watch(self):
        for elapsed, flag in ((self.protocol_s, 'expiring'),
                              (self.seconds - self.cleanup_s, 'exhausted')):
            if self.signals_done.wait(max(0., self.wall + elapsed - self.clock())):
                break
            setattr(self, flag, True)
            os.kill(os.getpid(), signal.SIGUSR2)
        self.signals_stopped.set()
        if not self.finished.wait(max(0., self.wall + self.seconds - .1 - self.clock())):
            # A blocked decoder, output writer or teardown cannot extend an
            # explicit operator limit. Restore the tty even on this last exit.
            self.restore_terminal()
            if not self.reported:
                self.reported = True
                with contextlib.suppress(OSError):
                    os.set_blocking(1, False)
                    os.write(1, b'QRT not confirmed in 30 s; stopped locally\n')
            os._exit(3)

    def signal(self, _signum, _frame):
        if self.signals_done.is_set():
            return
        if self.exhausted:
            raise QrtExpired
        if self.expiring:
            if self.phase == 'protocol':
                raise QrtStop
            return
        self.request()

    def check(self, *, end=None, identification=False):
        if not self.requested:
            return
        if self.phase == 'cleanup':
            raise QrtExpired
        elapsed = max(self.clock() - self.wall, (self.now_sample() - self.sample) / 48000)
        if end is not None:
            elapsed = max(elapsed, (end - self.sample) / 48000)
        if elapsed >= self.seconds - self.cleanup_s:
            raise QrtExpired
        if not identification and self.phase == 'protocol' and elapsed >= self.protocol_s:
            raise QrtStop

    def service(self, arq=None, turn=None):
        """Whether this opportunity belongs to the operator's close."""
        self.check()
        target = turn if turn is not None else arq
        if not self.requested:
            return False
        if self.started and self.target is target:
            return True
        self.started = True
        self.target = target
        if turn is not None:
            turn.finish_application(self.now_sample(), operator=True)
        elif arq is not None:
            arq.on_host_disconnect(local=True)
        return True

    def report(self):
        if self.requested and not self.reported:
            self.reported = True
            if not self.confirmed and getattr(self.target, 'close_held', False):
                print('QRT never keyed: the peer kept refusing our last packet (Z27)', flush=True)
            print('closed cleanly' if self.confirmed else
                  'QRT not confirmed in 30 s; stopped locally', flush=True)


@contextlib.contextmanager
def flight_interrupt(tx, call, *, stdin=None):
    if not hasattr(signal, 'SIGUSR2') or threading.current_thread() is not threading.main_thread():
        yield
        return
    qrt = OperatorQrt(tx, call)
    tx._operator_qrt = qrt
    previous = signal.signal(signal.SIGUSR2, qrt.signal)
    stop = threading.Event()
    reader = None
    fd = saved = None
    stdin = sys.stdin if stdin is None else stdin

    def restore():
        if saved is not None:
            import termios
            with contextlib.suppress(OSError, termios.error):
                termios.tcsetattr(fd, termios.TCSANOW, saved)

    def read():
        while not stop.is_set():
            try:
                ready, _, _ = select.select([fd], [], [], .05)
                if ready:
                    data = os.read(fd, 64)
                    if not data:
                        return
                    for char in data:
                        if char == 7:
                            if qrt.requested:
                                qrt.request()
                            else:
                                os.kill(os.getpid(), signal.SIGUSR2)
                                while not qrt.requested and not stop.wait(.005):
                                    pass
            except OSError:
                return

    qrt.restore_terminal = restore
    try:
        print('Ctrl-G: QRT (clean close, 30 s max)', flush=True)
        if stdin.isatty():
            import termios
            fd = stdin.fileno()
            saved = termios.tcgetattr(fd)
            changed = termios.tcgetattr(fd)
            changed[3] = (changed[3] & ~(termios.ICANON | termios.ECHO)) | termios.ISIG
            changed[6][termios.VMIN], changed[6][termios.VTIME] = 1, 0
            termios.tcsetattr(fd, termios.TCSANOW, changed)
            reader = threading.Thread(target=read, name='operator-qrt-input', daemon=True)
            reader.start()
        yield qrt
    finally:
        qrt.signals_done.set()
        stop.set()
        try:
            if reader is not None:
                reader.join(.2)
        finally:
            try:
                restore()
                if qrt.watchdog is not None:
                    qrt.signals_stopped.wait()
            finally:
                signal.signal(signal.SIGUSR2, previous)
                tx._operator_qrt = None
                qrt.finished.set()
