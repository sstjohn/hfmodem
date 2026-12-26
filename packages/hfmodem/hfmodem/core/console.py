# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A modem's stdout and stderr, written from a thread of their own.

A print from a modem's thread is a queue entry: a terminal, pipe or disk that
stops taking the log holds up the writer and nothing that keys.
"""
from collections.abc import Callable
from functools import partial, wraps
import itertools
import os
import queue
import sys
import threading
import traceback


class Console:
    """The session's stdout and stderr: whole lines go to a thread that writes them.

    The hold loop prints every cycle and reads none of it back, so a pipe or a
    disk that stops taking the log is no reason for a slot to wait. Written in
    line, a stalled console held the loop -- and every key behind it -- for as
    long as it stalled. Each thread's text is gathered into whole lines before
    it is handed over, so a line from the capture writer or a keyer never lands
    inside one of the loop's, and both streams share the one queue, so an error
    line never overtakes the log lines written before it.

    THE THREAD WRITES TO THE FILE DESCRIPTOR, never through the stream object.
    A write blocked in the kernel then holds no lock of the interpreter's, so a
    drain that times out leaves the thread behind and nothing else: blocked
    inside the buffered writer, it took that writer's lock into interpreter
    shutdown, and the process aborted with the end of its log unwritten.
    """

    def __init__(self):
        self._q = queue.SimpleQueue()
        self.closed = self._writing = False
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="console")
        self._thread.start()

    def put(self, stream: "ConsoleStream", text: str | Callable[[], str]) -> None:
        if self.closed:
            # A logger outlives the session; its last lines have no thread to write them.
            stream.emit(text() if callable(text) else text)
            return
        self._q.put((stream, text))

    @property
    def idle(self) -> bool:
        """Whether every line handed over has been written."""
        return not self._writing and self._q.empty()

    def sync(self, timeout: float) -> bool:
        """Wait until every line queued before this call is written."""
        written = threading.Event()
        self._q.put(written)
        return written.wait(timeout)

    def _run(self) -> None:
        done = False
        while not done:
            self._writing = False
            batch = [self._q.get()]
            self._writing = True
            while not self._q.empty():
                batch.append(self._q.get())
            if None in batch:
                done, batch = True, batch[:batch.index(None)]
            for synced, items in itertools.groupby(
                    batch, key=lambda b: isinstance(b, threading.Event)):
                if synced:
                    for written in items:
                        written.set()
                    continue
                for stream, lines in itertools.groupby(items, key=lambda b: b[0]):
                    try:
                        stream.emit("".join(text() if callable(text) else text
                                            for _, text in lines))
                    except (OSError, ValueError):
                        # A console that has gone away takes the log with it; the
                        # session it was logging still has a transmitter to unkey.
                        pass
                    except Exception:
                        try:
                            os.write(2, traceback.format_exc().encode())
                        except OSError:
                            pass

    def close(self, streams, timeout: float) -> None:
        for stream in streams:
            for text in stream.unfinished():
                self.put(stream, text)
        self._q.put(None)
        self._thread.join(timeout)
        self.closed = not self._thread.is_alive()


class ConsoleStream:
    """One standard stream of the session, handed to its `Console` a line at
    a time."""

    def __init__(self, console: Console, out):
        self.console, self.out = console, out
        self._parts = {}        # each writing thread's unfinished line

    def write(self, text: str) -> int:
        who = threading.get_ident()
        head, nl, self._parts[who] = (self._parts.get(who, "")
                                      + text).rpartition("\n")
        if nl:
            self.console.put(self, head + nl)
        return len(text)

    def flush(self) -> None:
        pass

    def unfinished(self) -> list[str]:
        parts, self._parts = self._parts, {}
        return [text for text in parts.values() if text]

    def emit(self, text: str) -> None:
        try:
            fd = self.out.fileno()
        except (AttributeError, OSError, ValueError):
            self.out.write(text)
            self.out.flush()
            return
        # Escaped rather than refused: a line the encoding cannot carry is
        # still the log, and nothing on the loop is left to raise it to.
        errors = getattr(self.out, "errors", None)
        data = text.encode(getattr(self.out, "encoding", None) or "utf-8",
                           errors if errors == "surrogateescape" else "backslashreplace")
        while data:
            data = data[os.write(fd, data):]

    def __getattr__(self, name):
        return getattr(self.out, name)


# How long a finished session waits for its console to take the last lines.
DRAIN_S = 10.0
# How long a verdict line may hold the session's unwind before a step that can fail.
SYNC_S = 1.0


def sync() -> None:
    """Put the lines printed so far on the console before a step that may fail.

    Only off the hold loop: the loop's lines are queued so that it never waits
    for a console."""
    if isinstance(sys.stdout, ConsoleStream):
        sys.stdout.console.sync(SYNC_S)


def defer(formatter, *args):
    """Queue formatting as well as output; direct output is for offline callers.

    The live entry point owns a `ConsoleStream`. Its unbounded SimpleQueue
    never waits for the writer, even when the destination has stopped reading.
    """
    stream = sys.stdout
    if isinstance(stream, ConsoleStream):
        stream.console.put(stream, partial(formatter, *args))
    else:
        stream.write(formatter(*args))


def off_thread(function):
    """Run `function` with stdout and stderr written from a thread of their own."""
    @wraps(function)
    def owned(*args, **kwargs):
        console = Console()
        saved = sys.stdout, sys.stderr
        for out in saved:
            out.flush()
        streams = ConsoleStream(console, saved[0]), ConsoleStream(console, saved[1])
        sys.stdout, sys.stderr = streams
        try:
            return function(*args, **kwargs)
        finally:
            if sys.stdout is streams[0]:
                sys.stdout = saved[0]
            if sys.stderr is streams[1]:
                sys.stderr = saved[1]
            console.close(streams, DRAIN_S)
    return owned
