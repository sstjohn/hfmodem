# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One flushed, timestamped session stream, shared by its published contacts."""
from contextlib import contextmanager
from datetime import datetime, timezone
import codecs
import os
import queue
import sys
import threading


ENVIRONMENT = 'HFMODEM_SESSION_TRANSCRIPT'


def one_line(text):
    """`text` with every character that could end a line, or move a cursor, written as an escape."""
    return ''.join(c if c.isprintable() else c.encode('unicode_escape').decode('ascii') for c in text)


class Said(str):
    """Words from a person or a peer: lines on the screen, one quoted line in a log.

    A log is read back line by line, so somebody else's words must never start one.
    """

    def __new__(cls, before, text, after=''):
        first, *rest = text.replace('\r\n', '\n').split('\n')
        said = super().__new__(cls, '\n'.join([before + first, *(' ' * len(before) + line for line in rest)]) + after)
        said.logged = f'{one_line(before)}"{one_line(text)}"{one_line(after)}'
        return said


def logged(text):
    """What a log keeps of one thing said: always a single line."""
    return getattr(text, 'logged', None) or one_line(text)


class SessionTranscript:
    def __init__(self, output):
        self.output = output
        self._line_start = True
        self._after_cr = False
        self._lock = threading.RLock()
        self._local = threading.local()

    def write(self, text):
        # Leave payload lines intact: tx_event and other transcript readers use
        # their original prefixes. A separate marker dates each following line.
        with self._lock:
            count = len(text)
            # A CRLF may straddle writes (or UTF-8 transport blocks). Never
            # insert a timestamp between its two bytes.
            if self._after_cr and text.startswith('\n'):
                self.output.write('\n')
                text = text[1:]
                self._after_cr = False
            for part in text.splitlines(keepends=True):
                if self._line_start:
                    self.output.write(f'[transcript {datetime.now(timezone.utc).isoformat()}]\n')
                self.output.write(part)
                self._line_start = part.endswith(('\n', '\r'))
                self._after_cr = part.endswith('\r')
            self.output.flush()
        return count

    def flush(self):
        with self._lock:
            self.output.flush()

    @contextmanager
    def screen_output(self):
        """The raw launcher line is already saved before View renders it."""
        previous = getattr(self._local, 'screen', False)
        self._local.screen = True
        try:
            yield
        finally:
            self._local.screen = previous

    @contextmanager
    def console(self, path):
        stdout, stderr = sys.stdout, sys.stderr
        previous = os.environ.get(ENVIRONMENT)
        os.environ[ENVIRONMENT] = str(path)
        out, err = _Tee(stdout, self), _Tee(stderr, self)
        sys.stdout, sys.stderr = out, err
        try:
            yield
        finally:
            sys.stdout, sys.stderr = out.stream, err.stream
            if previous is None:
                os.environ.pop(ENVIRONMENT, None)
            else:
                os.environ[ENVIRONMENT] = previous
            self.flush()


class _Tee:
    def __init__(self, stream, transcript):
        self.stream, self.transcript = stream, transcript

    def write(self, text):
        if not getattr(self.transcript._local, 'screen', False):
            self.transcript.write(text)
        try:
            return self.stream.write(text)
        except BrokenPipeError:
            self.stream = _ClosedDisplay(self.stream)
            return len(text)

    def show(self, text):
        """Put `text` on the screen, and its logged form in the transcript."""
        with self.transcript.screen_output():
            self.write(text + '\n')
        if not getattr(self.transcript._local, 'screen', False):
            self.transcript.write(logged(text) + '\n')

    def flush(self):
        self.transcript.flush()
        try:
            self.stream.flush()
        except BrokenPipeError:
            self.stream = _ClosedDisplay(self.stream)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def __getattr__(self, name):
        return getattr(self.stream, name)


class _ClosedDisplay:
    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        return len(text)

    def flush(self):
        pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


def copy_stream(source, output, screen):
    """Drain the modem independently of disk/terminal I/O, then flush through EOF.

    As in the console's pipe reader, the queue is deliberately unbounded: a
    slow transcript must neither stall a PACTOR timing loop nor drop evidence.
    """
    blocks = queue.SimpleQueue()
    def read():
        try:
            while block := source.read1(65536):
                blocks.put(block)
        except BaseException as error:
            blocks.put(error)
        finally:
            blocks.put(None)
    reader = threading.Thread(target=read, name='transcript-reader', daemon=True)
    reader.start()
    transcript = SessionTranscript(output)
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    error = None
    while (block := blocks.get()) is not None:
        if isinstance(block, BaseException):
            error = block
            continue
        transcript.write(decoder.decode(block))
        if screen is not None:
            try:
                screen.write(block)
                screen.flush()
            except BrokenPipeError:
                # A closed downstream display cannot discard the saved tail.
                screen = None
    transcript.write(decoder.decode(b'', final=True))
    reader.join()
    if error is not None:
        raise error
