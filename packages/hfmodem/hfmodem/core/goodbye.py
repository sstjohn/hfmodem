# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Leaving a call from the keyboard: Ctrl-G, or the first Ctrl-C, closes the link.

The request only sets a mark, which the call reads where it can stop. Ctrl-C during
the close, or the end of the time allowed, takes the handler SIGTERM has, which
unkeys and leaves.
"""
import contextlib
import math
import os
import select
import signal
import sys
import threading
import time

SECONDS = 30.
#: The longest close a call may announce; a launcher waits this long and its own cleanup.
LONGEST_S = 60.
#: What a launcher allows a call to close in, before it ends the modem itself.
LAUNCHER_S = LONGEST_S + 10.
#: Kept back from a close for the teardown after it.
CLEANUP_S = 5.
#: What a stop may take to unkey and close the audio before the process is ended under it.
STOP_S = 20.
#: What a stop may take to begin. A modem whose main thread is stuck does not begin it.
ANSWER_S = 2.
#: What a launcher leaves a modem after a second Ctrl-C, to unkey and to close its files.
LAUNCHER_ANSWER_S = 8.
#: How long after a launcher's copy the terminal's own Ctrl-C may still come: two threads can
#: take the two signals in either order.
COPY_S = .5
#: How a modem ends that could not stop itself. No launcher takes it for a transmitter seen unkeyed.
STUCK = 9

CLOSED = 'closed cleanly'
NOT_LINKED = 'stopped calling; no link was up'
AT_ONCE = 'stopped at once; the link was not closed'
#: For a call that waits for its channel to clear.
WAITING = 'Ctrl-C: stop at once; nothing is keyed until the call begins'
CLOSING = 'Closing the link.'
STOPPING = 'Stopping the call.'
STILL = 'Still closing the link,'
INTERRUPT_STOPS = 'Ctrl-C: unkey and stop now'


def announcement(seconds, *, interrupt_closes=True, ctrl_g=True):
    """What each key does in this call, for its first line."""
    close = f'close the link cleanly ({seconds:g} s max)'
    ctrl_g = ctrl_g and os.name != 'nt'
    if interrupt_closes:
        return f'{"Ctrl-G or " if ctrl_g else ""}Ctrl-C: {close}. Ctrl-C again: unkey and stop now'
    return f'Ctrl-G: {close}. {INTERRUPT_STOPS}' if ctrl_g else INTERRUPT_STOPS


def unconfirmed(seconds):
    return f'QRT not confirmed in {seconds:g} s; stopped locally'


class Goodbye:
    """Whether the operator has asked to leave, and how long is left to do it in.

    `reserve` is what the call still needs after its link is down: the closing
    identification and the teardown. While `waiting`, nothing has been keyed.
    """

    def __init__(self, seconds=SECONDS, reserve=CLEANUP_S, *, waiting=False, clock=time.monotonic):
        self.seconds, self.reserve, self.waiting, self.clock = seconds, reserve, waiting, clock
        self.at = self.stopped_at = self.answered_at = None
        self.outcome = self.copied_at = None
        self.calling = False
        self._said = False
        self._remind_at = 0.
        self._output = threading.Lock()

    @property
    def requested(self):
        return self.at is not None

    @property
    def overdue(self):
        return self.at is not None and self.clock() >= self.at + self.seconds - self.reserve

    def request(self):
        if self.at is None:
            self.at = self.clock()

    def copy(self):
        if not self.requested:
            self.request()
            self.copied_at = self.at

    def is_copy(self, at=None):
        if self.copied_at is not None and (self.clock() if at is None else at) < self.copied_at + COPY_S:
            self.copied_at = None
            return True
        return False

    def press(self, on_first=None):
        """Only the first Ctrl-G can request a close. Called on the input thread."""
        first = not self.requested
        self.request()
        if first and self.waiting:
            self.stopped_at = self.at
            os.kill(os.getpid(), signal.SIGINT)
        elif first and on_first:
            on_first()
        self.notice(repeat=not first)
        return first

    def notice(self, *, repeat=False):
        """Acknowledge outside signal handlers, on a line above the live status."""
        if self.waiting or not self.requested or (self._said and not repeat):
            return
        with self._output:
            if not self._said:
                self._said = True
                action = STOPPING if self.calling else CLOSING
                print(f'{action} This can take up to {self.seconds:g} s. Ctrl-C stops at once.\n', end='', flush=True)
            if repeat and (now := self.clock()) >= self._remind_at:
                self._remind_at = now + 1
                left = max(0, math.ceil(self.at + self.seconds - now))
                print(f'{STILL} up to {left} s left. Ctrl-C stops at once.\n', end='', flush=True)

    def begin(self):
        """The wait for the channel is over: from here a request closes the call."""
        if self.waiting:
            self.waiting = False
            self.announce()

    def announce(self):
        # On Windows the launcher ends the call on Ctrl-C.
        print(WAITING if self.waiting else announcement(self.seconds, interrupt_closes=os.name != 'nt'), flush=True)

    def report(self):
        if self.requested:
            early = self.stopped_at is not None and self.stopped_at < self.at + self.seconds
            print(self.outcome or (AT_ONCE if early else unconfirmed(self.seconds)), flush=True)


#: For a call nobody can ask to leave.
STAY = Goodbye()


def _in_background(fd):
    """Whether this process may not change the terminal without being stopped for it."""
    try:
        return os.tcgetpgrp(fd) != os.getpgrp()
    except OSError:
        return False                    # not our controlling terminal, so no job control


@contextlib.contextmanager
def keys(press, *, stdin=None):
    """Call `press` on a thread for each Ctrl-G typed, and yield what restores the terminal.

    Ctrl-C stays a signal. Nothing is read when standard input is not a terminal.
    """
    stdin = sys.stdin if stdin is None else stdin
    try:
        import termios
        fd = stdin.fileno() if stdin is not None and stdin.isatty() else None
    except (ImportError, OSError, ValueError):
        fd = None
    if fd is None or _in_background(fd):
        yield lambda: None
        return
    done = threading.Event()
    saved = termios.tcgetattr(fd)

    def restore():
        with contextlib.suppress(OSError, termios.error):
            if not _in_background(fd):
                termios.tcsetattr(fd, termios.TCSANOW, saved)

    def read():
        background = False
        while not done.is_set():
            try:
                if background:
                    if done.wait(.05):
                        return
                    if _in_background(fd):
                        continue
                    # The shell may have put the terminal back in line mode.
                    termios.tcsetattr(fd, termios.TCSANOW, changed)
                ready = select.select([fd], [], [], .05)[0]
                background = _in_background(fd)
                if ready and not background:
                    data = os.read(fd, 64)
                    if not data:
                        return
                    for _ in range(data.count(b'\x07')):
                        press()
            except (OSError, termios.error):
                return

    reader = threading.Thread(target=read, name='operator-qrt-input', daemon=True)
    try:
        changed = termios.tcgetattr(fd)
        changed[3] = (changed[3] & ~(termios.ICANON | termios.ECHO)) | termios.ISIG
        changed[6][termios.VMIN], changed[6][termios.VTIME] = 1, 0
        termios.tcsetattr(fd, termios.TCSANOW, changed)
        reader.start()
        yield restore
    finally:
        done.set()
        try:
            if reader.is_alive():
                reader.join(.2)
        finally:
            restore()


@contextlib.contextmanager
def terminal_kept(stdin=None):
    """Put the terminal back as it was, for a reader of keys that was ended before it could."""
    stdin = sys.stdin if stdin is None else stdin
    try:
        import termios
        fd = stdin.fileno() if stdin is not None and stdin.isatty() else None
    except (ImportError, OSError, ValueError):
        fd = None
    if fd is None:
        yield
        return
    saved = termios.tcgetattr(fd)
    try:
        yield
    finally:
        with contextlib.suppress(OSError, termios.error):
            if not _in_background(fd) and termios.tcgetattr(fd) != saved:
                termios.tcsetattr(fd, termios.TCSANOW, saved)


@contextlib.contextmanager
def flight(seconds=SECONDS, reserve=CLEANUP_S, *, waiting=False, stdin=None, stuck=STUCK):
    """One call's `Goodbye`, asked for by Ctrl-G, the first SIGINT or SIGUSR2.

    A terminal sends its Ctrl-C to the launcher too, which passes SIGUSR2 on, so
    SIGUSR2 only ever asks and never counts as the second request.

    A call that is `waiting` for its channel stops on the first request, until `begin()`.
    `stuck` is the exit status of a process whose main thread never answers a stop.
    """
    leaving = Goodbye(seconds, reserve, waiting=waiting)
    if threading.current_thread() is not threading.main_thread():
        yield leaving
        return
    over = threading.Event()
    restore = lambda: None
    waiting, taken = [], False
    checking = threading.Lock()
    polled = answered = leaving.clock()

    def stop(frame):
        leaving.stopped_at = leaving.stopped_at or leaving.clock()
        leaving.answered_at = leaving.answered_at or leaving.clock()
        handler = signal.getsignal(signal.SIGTERM)
        if callable(handler):
            handler(signal.SIGTERM, frame)
        else:
            raise KeyboardInterrupt

    def interrupt(_signum, frame):
        nonlocal answered, taken
        answered = leaving.clock()
        if taken:
            taken = False               # the watcher has asked for this one already
        elif not leaving.waiting and leaving.is_copy():
            return
        elif leaving.waiting:
            leaving.request()
            leaving.outcome = NOT_LINKED
            stop(frame)
        elif leaving.requested or over.is_set():
            stop(frame)
        else:
            leaving.request()

    def ask(_signum, _frame):
        nonlocal answered
        answered = leaving.clock()
        leaving.copy()

    def press():
        if not leaving.requested:
            # A Ctrl-C can be pending between watchdog polls.
            with checking:
                unanswered()
        if not over.is_set():
            leaving.press()

    def unanswered():
        """Acknowledge a first signal promptly. Allow ANSWER_S to answer a stop."""
        nonlocal polled, taken
        since, polled = polled, leaving.clock()
        with contextlib.suppress(BlockingIOError):
            for number in sorted(os.read(arrived, 64)):
                if number not in handlers:
                    continue
                # Count the first request as soon as it arrives. Otherwise a Ctrl-G
                # during a blocked Ctrl-C could make that Ctrl-C look like a second.
                if not leaving.requested and not leaving.waiting:
                    if number == signal.SIGINT:
                        taken = True
                        leaving.request()
                    else:
                        leaving.copy()
                elif number == signal.SIGINT and since > answered:
                    if not leaving.waiting and leaving.is_copy(polled):
                        taken = True
                    else:
                        waiting.append(since)
        while waiting and polled >= waiting[0] + ANSWER_S:
            at = waiting.pop(0)
            if answered < at:
                leaving.stopped_at = leaving.stopped_at or at
                leaving.at = leaving.at or at

    def watch():
        late = False
        while not over.wait(.1):
            with checking:
                unanswered()
            leaving.notice()
            if not leaving.requested:
                continue
            now, end = leaving.clock(), leaving.at + leaving.seconds
            if now >= (leaving.answered_at + STOP_S if leaving.answered_at else
                       (leaving.stopped_at or end) + ANSWER_S):
                # The main thread is not answering its signals. The launcher proves the line low.
                restore()
                with contextlib.suppress(OSError):
                    os.set_blocking(1, False)
                    os.write(1, unconfirmed(leaving.seconds).encode() + b'\n')
                os._exit(stuck)
            if now >= end and not late:
                late, leaving.copied_at = True, None
                os.kill(os.getpid(), signal.SIGINT)

    handlers = {signal.SIGINT: interrupt}
    if hasattr(signal, 'SIGUSR2'):
        handlers[signal.SIGUSR2] = ask
    previous = {}
    watcher = threading.Thread(target=watch, name='operator-qrt-limit', daemon=True)
    # Python writes each signal's number here even while its handler cannot run.
    arrived, tripped = os.pipe()
    os.set_blocking(arrived, False)
    os.set_blocking(tripped, False)
    wakeup = signal.set_wakeup_fd(tripped, warn_on_full_buffer=False)
    try:
        for sig, handler in handlers.items():
            previous[sig] = signal.signal(sig, handler)
        leaving.announce()
        with keys(press, stdin=stdin) as restore:
            watcher.start()
            yield leaving
    finally:
        over.set()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        signal.set_wakeup_fd(wakeup)
        if watcher.ident is not None:
            watcher.join()
        os.close(arrived)
        os.close(tripped)
        leaving.notice()
        leaving.report()
