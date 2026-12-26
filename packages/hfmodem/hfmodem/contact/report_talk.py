# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`/report` in a chat: `hfmodem report`, talked to a line at a time.

It runs as a process of its own at the lowest priority. Reading back a recording
and packing it must not take time from the modem this process answers with.
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading

STARTED = 'Preparing a contact report. Answer its questions with /report ANSWER; /report alone presses Enter.'


class ReportTalk:
    def __init__(self, say, *, command=None):
        self.say = say
        self.command = command or ['-m', 'hfmodem', 'report', '--piped']
        self._child, self._lines = None, queue.SimpleQueue()

    def line(self, text):
        """The words after `/report`: they start a report, or answer the one under way."""
        if self._child is not None and self._child.poll() is None:
            try:
                self._child.stdin.write(text + '\n')
                self._child.stdin.flush()
            except OSError:
                self.say('The report has already ended; /report starts another.')
            return
        self.say(STARTED)
        command, options = [sys.executable, *self.command], {}
        if os.name == 'nt':
            from hfmodem.core.winproc import python_command
            command, options['env'] = python_command(self.command)
            options['creationflags'] = subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS
        self._child = subprocess.Popen(
            [*command, *([text] if text.isdecimal() else [])], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', **options)
        threading.Thread(target=self._read, args=(self._child,), name='contact-report', daemon=True).start()

    def _read(self, child):
        for text in child.stdout:
            self._lines.put(text.rstrip())
        child.wait()

    def tick(self):
        """Say what has arrived; called from the chat's own loop, whose `say` this is."""
        while True:
            try:
                self.say(self._lines.get_nowait())
            except queue.Empty:
                return
