# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The standalone operator's finite close request, independent of link timers."""
import contextlib
from functools import wraps
import os
import signal
import threading
import time

from hfmodem.core import cwid, goodbye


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
            os._exit(goodbye.STUCK)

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

    def press():
        if qrt.requested:
            qrt.request()
        else:
            os.kill(os.getpid(), signal.SIGUSR2)
            while not qrt.requested and not qrt.signals_done.wait(.005):
                pass

    try:
        print(goodbye.announcement(qrt.seconds, interrupt_closes=False), flush=True)
        with goodbye.keys(press, stdin=stdin) as qrt.restore_terminal:
            try:
                yield qrt
            finally:
                qrt.signals_done.set()
    finally:
        qrt.signals_done.set()
        try:
            if qrt.watchdog is not None:
                qrt.signals_stopped.wait()
        finally:
            signal.signal(signal.SIGUSR2, previous)
            tx._operator_qrt = None
            qrt.finished.set()
