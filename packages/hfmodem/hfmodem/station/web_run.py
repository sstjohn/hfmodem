# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A console command that a page started: its output for every browser, and its STOP.

It is the command a terminal would run, in a process of its own with no terminal,
so the claim, the recording, the keying and the cleanup are its own. There is one
at a time, because the radio does one thing at a time.

It writes to a file, and a note beside that file says which process it is. A page
that is closed, or a console that ends, leaves it running with the radio in its
own hands, and it lets go when it is done. A console that starts again finds it by
the note, and STOP reaches it as before; `hfmodem down` does with no console.
"""
from __future__ import annotations

from collections import deque
from itertools import islice
import json
import os
import re
import signal
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlsplit

from hfmodem.core.progress import transmitting
from hfmodem.core import claim, down
from hfmodem.core.contactlog import atomic_json
from . import ending
from .web_chat import Stopped

PREFIX = '/run'
KEPT = 2000
#: How long an interrupted command has to turn the transmitter off, and then to save what it did.
OFF_S = 12
SAVE_S = 60
NOISE = re.compile(r'\x1b\[[0-9;?]*[ -/]*[@-~]|[\x00-\x08\x0b-\x1f\x7f-\x9f]')


class WebRun:
    def __init__(self, service, command):
        self.service, self.command = service, list(command)
        self.down = [*self.command[:1], '-m', 'hfmodem', 'down', '--prove-only', service.station_file]
        self.run = self._key = None
        self.lines, self.seq = deque(maxlen=KEPT), 0
        self._process = self._child = None
        #: When STOP was asked of this command, whether it was asked again, and what came of it.
        self._asked, self._hurry, self._stopped = None, threading.Event(), None
        self._changed = threading.Condition()
        self._starting, self._stopping = threading.Lock(), threading.Lock()
        if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
            # An ignored signal stays ignored in a child, and a caught one does not: STOP is a SIGINT,
            # and has to reach a command that has not got as far as asking for it.
            signal.signal(signal.SIGINT, lambda *_: None)
        self._adopt()

    @property
    def _log(self):
        return claim.state_dir() / 'web-run.log'

    @property
    def _note(self):
        return claim.state_dir() / 'web-run.json'

    def running(self):
        return self._process is not None and self.run['ended'] is None

    def start(self, words, what, *, env=None, **about):
        """Run `console.py WORDS` under the label `what`. Returns why it was not started, if it was not.

        Nothing else is ended to make room. `about` is kept beside it for the page that asked.
        """
        with self._starting:
            if self.running():
                return f'{self.run["what"]} is still running'
            if self.service.web is not None and self.service.web.chat is not None:
                return 'a chat is running'
            holder = claim.current_holder()
            if holder is not None and holder.pid != os.getpid():
                return f'the radio is in use by {holder.operation} (pid {holder.pid})'
            self._log.parent.mkdir(parents=True, exist_ok=True)
            # A new file each time: a reader of the last one cannot meet this one's lines.
            self._log.unlink(missing_ok=True)
            with open(os.open(self._log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as log:
                child = subprocess.Popen(
                    [*self.command, *words], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                    env=dict(os.environ, HFMODEM_STATION=self.service.station_file, HFMODEM_RUN_HEADLESS='1',
                             PYTHONUNBUFFERED='1', **(env or {})))
            run = dict(id=f'{time.time_ns():x}', what=what, words=list(words), pid=child.pid,
                       process=claim.process_started(child.pid), started=time.time(), ended=None, code=None, **about)
            atomic_json(self._note, run)
            with self._changed:
                self.lines.clear()
                self._key = None
                self.seq, self.run, self._child = 0, run, child
                self._asked = self._stopped = None
                self._hurry.clear()
                self._process = ending.process(child.pid, run['process'])
            self._follow()

    def _adopt(self):
        try:
            run = json.loads(self._note.read_text(encoding='utf-8'))
            process = ending.process(run['pid'], run['process'])
            if run['ended'] is None and not process.alive():
                run['ended'] = self._log.stat().st_mtime
            self.run, self._process = run, process
        except (OSError, ValueError, KeyError, TypeError, claim.ClaimError):
            return
        self._follow()

    def _follow(self):
        threading.Thread(target=self._read, args=(self.run, self._child), name='web-run', daemon=True).start()

    def _read(self, run, child):
        held = ''
        try:
            with self._log.open(encoding='utf-8', errors='replace', newline='') as stream:
                while True:
                    over = run['ended'] is not None or not self._alive(child)
                    held += stream.read()
                    *lines, held = re.split(r'\r?\n|\r', held)
                    self._add(lines)
                    if over:
                        break
                    if self.service.closing.wait(.2):
                        return
        except OSError as error:
            self._add([f'The output cannot be read: {error}'])
            while run['ended'] is None and self._alive(child):
                if self.service.closing.wait(1):
                    return
        self._add([held] if held else [])
        if run['ended'] is None:
            with self._changed:
                run.update(ended=time.time(), code=child.returncode if child is not None else None)
                self._changed.notify_all()
            atomic_json(self._note, run)

    def _alive(self, child):
        if child is not None:
            return child.poll() is None
        try:
            return self._process.alive()
        except claim.ClaimError:
            return True

    def _add(self, lines):
        with self._changed:
            for line in lines:
                if match := re.fullmatch(r'  tx clock: (\d+\.\d+) (\d+(?:\.\d+)?)', line):
                    self._key = (float(match[1]), float(match[2])) if float(match[2]) else None
                    continue
                self.seq += 1
                self.lines.append(NOISE.sub('', line))
            if lines:
                self._changed.notify_all()

    def seen(self, run=None, after=0):
        """The command as a page shows it, with the lines that page has not had."""
        with self._changed:
            if self.run is None:
                return None
            first = self.seq - len(self.lines)
            fresh = max(after, first) if run == self.run['id'] and after <= self.seq else first
            clock = ''
            if self._key and self.running():
                start, seconds = self._key
                clock = 'TX ' + transmitting(time.time() - start, seconds)
            return dict(self.run, clock=clock, seq=self.seq, first=fresh, stopping=self._asked is not None and self.running(),
                        lines=list(islice(self.lines, fresh - first, None)))

    def stop(self):
        """STOP for this command alone, or None when none is running.

        It is interrupted at once, as by Ctrl-C: it unkeys, proves the line low, and saves what it did.
        One that has not proved the line low in time, or is asked again, is ended with everything under
        it, and the transmitter is read from here.
        """
        pressed = self.running()
        if pressed and self._asked is not None:
            self._hurry.set()
        with self._stopping:
            if not self.running():
                if self._stopped is not None and not self._stopped.done:
                    self._stopped = self._leftover()
                    return self._stopped
                return self._stopped if pressed else None
            what, began, child = self.run['what'], time.time(), self._child or _Adopted(self._process)
            try:
                if self._asked is None:
                    self._asked = began
                    self._process.interrupt()
                held = self._held()
                ending.wait(lambda: not self.running() or self._hurry.is_set() or ending.proved(self._asked), OFF_S)
                off = ending.proved(self._asked)
                if off and self.running() and not self._hurry.is_set():
                    threading.Thread(target=self._outstay, args=(self.run, child), name='web-run-end', daemon=True).start()
                    self._stopped = Stopped(True, f'{what} was stopped and the transmitter is off; '
                                                  'it is saving what it did', held)
                elif not self.running() and (off or held is None):
                    self._stopped = Stopped(True, f'{what} was stopped', None)
                else:
                    self._end(child)
                    self._stopped = Stopped(True, f'{what} was ended by force; the transmitter is off', None)
            except (OSError, claim.ClaimError, subprocess.SubprocessError) as error:
                self._stopped = Stopped(False, f'{what} (pid {child.pid}) may still be transmitting: {error}. '
                                               f'Run: hfmodem down "{self.service.station_file}"', self._held())
            return self._stopped

    def _leftover(self):
        """The command is gone and its STOP failed: read the transmitter. None when somebody else has the radio now."""
        try:
            if claim.current_holder() is not None:
                return None
            ending.prove(self.down)
        except (OSError, claim.ClaimError, subprocess.SubprocessError) as error:
            return Stopped(False, f'{self.run["what"]} has ended, but the transmitter could not be read: {error}. '
                                  f'Run: hfmodem down "{self.service.station_file}"', None)
        return Stopped(True, f'{self.run["what"]} has ended; the transmitter is off', None)

    def _end(self, child):
        """End it and everything under it, and read the transmitter."""
        began, held = time.time(), self._held()

        def end():
            if child.poll() is None:
                ending.end_tree(child)
        if held is not None:
            down.end_and_prove(self.service.station_file, held.nonce, end)
        else:
            end()
            if not ending.proved(began):
                ending.prove(self.down)
        ending.wait(lambda: not self.running(), 2)

    def _outstay(self, run, child):
        if ending.wait(lambda: run['ended'] is not None or self.service.closing.is_set(), SAVE_S):
            return
        with self._stopping:
            try:
                self._end(child)
            except (OSError, claim.ClaimError, subprocess.SubprocessError) as error:
                self._add([f'It did not end by itself, and ending it failed: {error}'])

    def _held(self):
        """The claim, if this command has the radio."""
        held = claim.published()
        return held if held is not None and (held.pid, held.started) == (self.run['pid'], self.run['process']) else None

    def handle(self, request):
        """`/run` for any page: what is running, and STOP for it alone."""
        url = urlsplit(request.path)
        if not self.service.web.admits(request.headers):
            return request.reply(403, {'error': 'open the console page first'})
        if request.command == 'GET' and url.path == PREFIX:
            asked = {k: v[0] for k, v in parse_qs(url.query).items()}
            return request.reply(200, {'run': self.seen(asked.get('id'), int(asked.get('after', 0)))})
        if request.command == 'POST' and url.path == f'{PREFIX}/stop':
            if self.service.web.body(request) is None:
                return
            stopped = self.stop()
            return request.reply(200, dict(state='done' if stopped is None or stopped.done else 'failed',
                                           detail='nothing was running' if stopped is None else stopped.detail))
        request.reply(404, {'error': 'not found'})


class _Adopted:
    """A command an earlier console started, with what `ending.end_tree` asks of a child."""

    def __init__(self, process):
        self.process, self.pid, self.kill = process, process.pid, process.kill

    def poll(self):
        return None if self.process.alive() else 0
