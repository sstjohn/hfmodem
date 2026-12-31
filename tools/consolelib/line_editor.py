# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Readline input with station output above the line being edited."""
from contextlib import contextmanager, suppress
import os
import sys

from hfmodem.core import posix


class LineEditor:
    PROMPT = '> '

    def __init__(self, screen, history, complete=None):
        # libedit checks descriptors 0 and 1 when readline is imported.
        import readline
        self.edit = readline
        self.screen, self.history, self.editing = screen, history, False
        editline = getattr(readline, 'backend', '') == 'editline' or 'libedit' in (readline.__doc__ or '')
        if editline:
            readline.parse_and_bind('bind ^R em-inc-search-prev')
        if complete:
            self.complete = complete
            readline.set_completer(self._complete)
            readline.set_completer_delims(' \t')
            readline.parse_and_bind('bind ^I rl_complete' if editline else 'tab: complete')
        readline.set_history_length(1000)
        with suppress(OSError):
            readline.read_history_file(history)

    def _complete(self, text, index):
        if index == 0:
            before = self.edit.get_line_buffer()[:self.edit.get_begidx()]
            self.matches = [word for word in self.complete(before.split())
                            if word.lower().startswith(text.lower())]
        return self.matches[index] if index < len(self.matches) else None

    def read_line(self):
        self.editing = True
        try:
            line = input(self.PROMPT) + '\n'
        except EOFError:
            return ''
        finally:
            self.editing = False
        if line.strip():
            with suppress(OSError):
                self.edit.write_history_file(self.history)
        return line

    def _draft(self):
        # libedit keeps the last submitted line until the next keystroke.
        text = self.edit.get_line_buffer() if self.editing else ''
        return '' if text.endswith('\n') else text

    def typing(self):
        return bool(self._draft())

    def write(self, text):
        if self.editing:
            text = '\r\x1b[K' + text + self.PROMPT + self._draft()
        self.screen.write(text)

    def flush(self):
        self.screen.flush()


@contextmanager
def station_editor(screen, prompt, history, complete):
    if os.name == 'nt' or not sys.stdin.isatty() or not screen.isatty():
        yield None
        return
    try:
        import readline
    except ImportError:
        yield None
        return
    termios = posix.module('termios')
    fd = sys.stdin.fileno()
    attrs = termios.tcgetattr(fd)
    previous, delimiters = readline.get_completer(), readline.get_completer_delims()
    readline.clear_history()
    try:
        with suppress(OSError):
            history.parent.mkdir(parents=True, exist_ok=True)
        editor = LineEditor(screen, history, complete)
        editor.PROMPT = prompt
        yield editor
    finally:
        readline.set_completer(previous)
        readline.set_completer_delims(delimiters)
        with suppress(termios.error):
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
