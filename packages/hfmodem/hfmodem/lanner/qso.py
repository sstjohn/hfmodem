# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Keyboard contacts on the station radio. The operator opens each over."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import queue
import re
import signal
import socket
import sys
import threading
import time
from uuid import uuid4

import numpy as np

from hfmodem.core import posix, rsid, tx_events
from hfmodem.core.audio import CARD_RATE_HZ, BurstInvalidated, StreamLane
from hfmodem.core.rsid_reader import RsidReader
from hfhost.waits import join, wait_until
from hfmodem.lanner import fsk, ita2, rtty

FS = CARD_RATE_HZ
CENTRE_HZ = 2210.0
#: About one character at 45.45 Bd: a typed character is on the air within two.
QUEUE_S = 0.15
CAPACITY_S = 1.0
STARVED_S = 1.0
VOICE_KEY_S = 180.0                         # without a station file
STEP_S = 0.01
RX_BLOCK_S = 0.1
ACQUIRE_S = 3.0
ACQUIRE_SPAN_HZ = 250.0
AFC_EVERY_S = 2.0
#: Both tones stay in what a sideband radio passes.
AUDIO_HZ = 200, 3200
AFC_STEP_HZ = 5.0
AFC_BOUND_HZ = 100.0
NUDGE_HZ = 10.0
SQUELCH_FRAMES = 16
SQUELCH_OPEN = 0.8
SQUELCH_DROP = 0.5
GAP_CAP_S = 1.0
DIAL_EVERY_S = 2.0
RETRY_S = 5.0
OWNER_ENV = 'HFMODEM_OWNER_FD'
SET_ASIDE = 'a contact set aside earlier'
PIPE_LINES = 2000
DISK_JOBS = 1000
RST = '599'

MACROS = (
    ('CQ', 'CQ CQ DE {MYCALL} {MYCALL} K'),
    ('Answer', '{CALL} DE {MYCALL}'),
    ('Exchange', '{CALL} DE {MYCALL} UR {RST} {RST} QTH {GRID} {GRID} BK'),
    ('contest', '{CALL} {RST} {SERIAL} {SERIAL}'),
    ('73', '{CALL} 73 DE {MYCALL} SK'),
    ('ID', 'DE {MYCALL}'),
    ('QRZ', 'QRZ DE {MYCALL} K'),
)

CALLSIGN = re.compile(r'\b(?:[A-Z]{1,2}|\d[A-Z]|[A-Z]\d)\d[A-Z]{1,4}(?:/[A-Z0-9]{1,4})?\b')


class _Tape:
    """On the FTDX10 the monitored transmit audio is the record of our own side of the
    QSO, so the half-duplex flush must not reach the recording."""

    def __init__(self, lane, tx, audio, mode):
        self.mode = mode.upper()
        self.lane, self.rate, self.tx, self.audio = lane, lane.rate, tx, audio

    def push(self, block):
        try:
            self.lane.push(block.n0, block.samples,
                           timing=dict(monotonic_origin=block.adc_time - block.n0 / self.rate,
                                       # Unknown, not zero, where stamps carry no converter time.
                                       clock_uncertainty_s=None if getattr(
                                           self.audio, 'timestamp_limitation', None) else 0.))
        except Exception as exc:
            self.lane.session.report_later(f'Recording {self.mode} RX: {exc}')

    def push_tx(self, first_sample, pcm):
        try:
            self.tx.push(first_sample, pcm)
        except Exception as exc:
            self.tx.session.report_later(f'Recording {self.mode} TX: {exc}')

    def flush_to(self, card_index: int) -> None:
        pass

    def resync(self, card_index: int) -> None:
        pass


class _Writer:
    """One sink's writes, in order, on a thread of its own behind a bounded queue. A
    write that finds the queue full or the writer closed is refused at once, so a
    stalled pipe or disk costs that sink its backlog and never holds the caller or
    grows memory. `SimpleQueue.put` is re-entrant, so a signal handler that logs
    while its own thread is mid-put cannot deadlock; the bound is approximate."""

    def __init__(self, limit, warn):
        self._jobs = queue.SimpleQueue()
        self._limit = limit
        self._warn = warn
        self.closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def put(self, job, *args, force=False) -> bool:
        if self.closed or not force and self._jobs.qsize() >= self._limit:
            return False
        self._jobs.put((job, args))
        return True

    def _run(self):
        while (item := self._jobs.get()) is not None:
            job, args = item
            try:
                job(*args)
            except Exception as exc:
                self._warn(f'could not write ({job.__name__}): {exc}; the session goes on')

    def flush(self, timeout=None) -> bool:
        done = threading.Event()
        return self.put(done.set, force=True) and (
            done.wait() if timeout is None else wait_until(done.wait, time.monotonic() + timeout))

    def close(self, timeout) -> bool:
        if not self.closed:
            self._jobs.put(None)
        self.closed = True
        return join(self._thread, time.monotonic() + timeout)


class _Contacts:
    """ADIF records on a thread of their own, never behind stdout.
    A record stays held until it is written, retried while the session runs; one
    still held at the end is set aside beside the log, where the next session
    counts its serial and writes it."""

    def __init__(self, log, note):
        self.log = log
        self._note = note
        self._held: deque[tuple[str, str]] = deque((SET_ASIDE, record) for record in log.kept())
        self._warned = None
        self._passes = [0, 0]
        self._kept = None
        self._done = threading.Condition()
        self._wake = threading.Event()
        self._running = True
        self._wake.set()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def add(self, call, record):
        self._held.append((call, record))
        self._wake.set()

    def _run(self):
        while self._running:
            self._wake.wait(RETRY_S)
            self._wake.clear()
            with self._done:
                self._passes[0] += 1
                started = self._passes[0]
            self._write()
            with self._done:
                self._passes[1] = started
                self._done.notify_all()
        left = [record for _, record in self._held]
        self._kept = left and (str(self.log.held) if self.log.keep(left) else '')

    def flush(self, timeout=None) -> bool:
        """Wait for one attempt at everything held, begun after this call."""
        with self._done:
            after = self._passes[0] + 1
            self._wake.set()
            return self._done.wait_for(lambda: self._passes[1] >= after, timeout)

    def _write(self):
        while self._held:
            call, record = self._held[0]
            try:
                if (call == SET_ASIDE or self._warned == record) and self.log.logged(record):
                    self.log.sync()
                else:
                    self.log.write(record)
            except OSError as exc:
                if self._warned != record:
                    self._warned = record
                    self._note(f'NOT LOGGED {call} yet: {exc}. Held and retried every '
                               f'{RETRY_S:g}s. The record: {record.strip()}')
                return
            self._held.popleft()
            if call == SET_ASIDE and not self.log.keep(
                    [kept for label, kept in self._held if label == SET_ASIDE]):
                self._note(f'could not update {self.log.held}; the next session will find '
                           f'{call} already in the log and skip it')
            self._note(f'logged {call}')

    def close(self, timeout) -> tuple[list[str], str]:
        """The records still unwritten, and where they were set aside: nowhere when
        the set-aside write failed or the disk outlasted `timeout`."""
        self._running = False
        self._wake.set()
        join(self._thread, time.monotonic() + timeout)
        left = [record for _, record in list(self._held)]
        return left, ('' if self._thread.is_alive() else self._kept or '')


class Session:
    mode = 'rtty'
    macros = MACROS
    rx_block_s = RX_BLOCK_S
    queue_s = QUEUE_S
    signal_label = 'mark RF'
    receive_label = 'the receive pair'
    paused = False

    def __init__(self, audio, keyer, log, *, rate=rtty.AMATEUR, centre_hz=CENTRE_HZ,
                 dial_hz=None, drive=0.5, settle_s=0.04, tr_switch_s=0.07,
                 mycall='', grid='', directory=None, out=None, variant='us',
                 usos=True, dial_reader=None, warnings=(), shout=None, owner=None, parent=None,
                 recording_selection=None, announce=False):
        self.audio = audio
        self.keyer = keyer
        self.log = log
        self.rate = rate
        self.dial_hz = dial_hz
        self._dial_reader = dial_reader
        self.tx_centre = self._home = centre_hz
        self.net = 'auto'
        self._cq_run = False
        self.rx_centre = centre_hz
        self.drive = self.drive_ceiling = drive
        self.mycall = mycall.upper()
        self.grid = grid
        self.variant = variant
        self.state = 'rx'
        self.ptt_unconfirmed = False
        self.alarm_text = ''
        self.recording_trouble = ''
        self.warnings = tuple(warnings)
        self.on_screen = False
        self.squelch = SQUELCH_OPEN
        self.typeahead: list[str] = []
        self._flight: deque[list] = deque()
        self.pieces: deque[tuple[str, str, bool]] = deque()
        self.lane = audio.subscribe(StreamLane(FS))
        self._receiver(usos)
        self._sense = None
        self._out = out or sys.stdout
        self._shout = shout or (lambda line: print(line, file=sys.stderr, flush=True))
        warn = lambda text: self.pieces.append(('note', text, False))
        self._pipe = _Writer(PIPE_LINES, warn)
        self._disk = _Writer(DISK_JOBS, warn)
        self._lost: dict[str, list[int]] = {}
        self._contacts = _Contacts(log, self.note)
        self._lock = threading.RLock()
        self._settle_n = round(settle_s * FS)
        self._tr_n = round(tr_switch_s * FS)
        self._tx = None
        self._tx_stream = None
        self._lead = np.zeros(0, np.float32)
        self._lead_n = 0
        self._rsid_code = rsid_code(rate) if announce else None
        self._rsid = RsidReader(FS) if announce else None
        self._key_index = None
        self._keying_since = 0.0
        self._halted = None
        self._failed = None
        from hfmodem.core.pipeio import Owner
        self._owner = Owner(owner) if owner is not None else None
        self._parent = parent
        self._halts = 0
        self._cut = None
        self._beat = time.monotonic()
        self._mute_until = 0
        self._rx_next = None
        self._rx_pending: list[tuple[np.ndarray, np.ndarray]] = []
        self._rx_pending_n = 0
        self._recent: deque[np.ndarray] = deque()
        self._recent_n = 0
        self._acquire = (int(audio.samples) + round(ACQUIRE_S * FS), self.tx_centre)
        self._afc_due = 0
        self._frames: deque[bool] = deque(maxlen=SQUELCH_FRAMES)
        self._heard = ''
        #: Called on the session thread with every frame the squelch passes, rejected
        #: ones included; for a station with no screen.
        self.hear = None
        self._sent_tail = ''
        self.id_at = None
        self._lines = {'RX': '', 'TX': ''}
        self._events = tx_events.TxEvents(self.mode)
        self._tx_id = 0
        self._threads: list[threading.Thread] = []
        self._running = False
        directory = Path(directory) if directory else None
        self._news = directory / 'recorders.log' if directory else None
        self._news_read = 0
        self._transcript = (directory / 'transcript.txt').open('a', buffering=1) if directory else None
        from hfmodem.core.recording import RecordingSession, resolve_recording
        selection = recording_selection or resolve_recording()
        self.recording = RecordingSession(selection.policy,
            directory or log.path.parent / f'{self.mode}-{uuid4().hex}',
            source=selection.source, report=self.recording_note)
        self._recording_closed = False
        self._record_rx = self.recording.stream('monitored-rx', rate=FS, clock='card')
        self._record_tx = self.recording.stream('submitted-tx', rate=FS, clock='card')
        self._tape_lane = audio.subscribe(_Tape(self._record_rx, self._record_tx, audio, self.mode))
        self._candidate = None
        self._candidate_peer = None
        self._candidate_rx = self._candidate_tx = False
        self._candidate_heard = ''
        self._tx_candidate = None
        #: How many characters of this over the transmitter was handed, and how many have gone out.
        self.pulled = self.sent = 0
        #: Why the last over ended.
        self.ended = ''
        #: Says why nobody holds the key any more, for an operator who is not at this keyboard.
        self.lapse = None
        #: The longest over, where the platform ends the process on a longer key.
        self.max_over_s = None
        self._submitted_text = ''
        self._over_cq = False
        self._describe()
        for warning in self.warnings:
            self.alarm(warning, current=False)

    def _receiver(self, usos):
        self.stream = rtty.Stream(baud=self.rate.baud, mark_hz=self.rx_mark, space_hz=self.rx_space,
                                  variant=self.variant, fs=FS, unshift_on_space=usos, reverse=None)

    def _describe(self):
        self._annotate(f'{self.rate}, mark {self.tx_mark:g} space {self.tx_space:g} Hz audio'
                       + (f', mark RF {self.mark_rf_hz} Hz on dial {self.dial_hz}' if self.dial_hz else '')
                       + f', drive {self.drive:.3f}')

    @property
    def tx_mark(self):
        return self.tx_centre + self.rate.shift / 2

    @property
    def tx_space(self):
        return self.tx_centre - self.rate.shift / 2

    @property
    def rx_mark(self):
        return self.rx_centre + self.rate.shift / 2

    @property
    def rx_space(self):
        return self.rx_centre - self.rate.shift / 2

    @property
    def polarity(self):
        """The sense being read, and whether it was chosen automatically."""
        return ('reverse' if self.stream.reverse else 'normal') + (' (auto)' if self.stream.automatic else '')

    @property
    def mark_rf_hz(self):
        return None if self.dial_hz is None else round(self.dial_hz + self.tx_mark)

    def _retune(self, centre, why):
        self.rx_centre = centre
        self.stream.retune(self.rx_mark, self.rx_space)
        self.say(f'{self.mode}: receive pair {self.rx_centre:.1f} Hz '
                 f'({self.rx_centre - self.tx_centre:+.1f} from ours), {why}')

    def _put(self, writer, kind, job, *args, at=None, size=1):
        lost = self._lost.get(kind)
        if not writer.put(job, *args):
            if lost:
                lost[1] += size
            else:
                self._lost[kind] = [at, size]
            return
        if lost and self._lost.pop(kind, None):
            self._lost_note(kind, *lost)

    def _lost_note(self, kind, at, size):
        what = (f'{size} samples ({size / FS:.1f}s) of {kind} from card {at}' if at is not None
                else f'{size} {kind} lines')
        self.note(f'recording gap: {what} not written; the writer fell behind')

    def say(self, line):
        stamp = datetime.now(timezone.utc).strftime('%H:%M:%S.%f')[:-3]
        line = f'{stamp}Z {line}'
        if self._pipe.closed:
            self._shout(line)
        else:
            self._put(self._pipe, 'event log', self._print, line)

    def _print(self, line):
        try:
            print(line, file=self._out, flush=True)
        except BrokenPipeError:
            if self.state != 'rx' and self._halted is None:
                self._drop('the console stopped reading the event log')
            raise

    def flush(self, timeout=None):
        ready = threading.Event()
        if not self._recording_closed:
            self.recording.after_pending(ready.set)
            if not wait_until(ready.wait, time.monotonic() + (10 if timeout is None else timeout)):
                return False
        return all([self._contacts.flush(timeout), self._disk.flush(timeout),
                    self._pipe.flush(timeout)])

    def note(self, text):
        self.pieces.append(('note', text, False))
        self.say(f'{self.mode}: {text}')

    def recording_note(self, text):
        """The recorder's warnings go to the event log and to a row of the screen
        of their own, the latest in place of the one before: in the pane they would
        land between the characters of an over.

        Known limits: two warnings landing between redraws while the event log is
        also failing leave only the second on screen and in neither log, and the
        screen row cuts a long storage warning at its width."""
        self.recording_trouble = text
        self.say(f'{self.mode}: {text}')

    def alarm(self, text, current=True):
        if current:
            self.alarm_text = text
        self.pieces.append(('alarm', text, False))
        self.say(f'{self.mode}: ALARM {text}')
        if not self.on_screen and not self._pipe.closed:
            self._shout(f'!! {text}')

    def _show(self, kind, text, dim=False):
        self.pieces.append((kind.lower(), text, dim))
        line = self._lines[kind] + text
        *done, self._lines[kind] = line.split('\n')
        for finished in done:
            self._write_line(kind, finished)

    def _annotate(self, text):
        self.say(f'{self.mode}: {text}')
        self._transcribe(f'-- {text}')

    def _write_line(self, kind, text):
        self.say(f'{kind.lower()}: {text}')
        self._transcribe(f'{kind} {text}')

    def _transcribe(self, text):
        if self._transcript:
            stamp = datetime.now(timezone.utc).strftime('%H:%M:%S')
            self._put(self._disk, 'transcript', self._transcript.write, f'{stamp}Z {text}\n')

    def unsupported(self, text):
        return ita2.Encoder(self.variant).feed(text)[1]

    def type(self, ch: str) -> bool:
        """Append to the typeahead; False for a character the mode cannot send."""
        with self._lock:
            ch = ch.upper()
            if self.unsupported(ch) or self.mode == 'cw' and len(ch) != 1:
                return False
            self.typeahead.append(ch)
            return True

    def backspace(self):
        with self._lock:
            if self.typeahead:
                self.typeahead.pop()

    def clear(self):
        """Drop the typeahead; what has already been handed to the transmitter still goes."""
        with self._lock:
            self.typeahead.clear()

    def interject(self, text: str):
        """Put text ahead of the typeahead, next after what the transmitter already holds."""
        with self._lock:
            self.typeahead[:0] = text.upper()

    def retype(self, text: str):
        """Put `text` in place of the typeahead of the over being sent. Returns whether it is there:
        an over that is ending takes no change."""
        with self._lock:
            if self.state != 'tx' or self._halted is not None:
                return False
            self.typeahead[:] = text
            return True

    def fill(self, text: str) -> str:
        return self.log.substitute(text.replace('{MYCALL}', self.mycall)
                                   .replace('{GRID}', self.grid).replace('{RST}', RST))

    def macro(self, index: int):
        with self._lock:
            name, text = self.macros[index]
            text = self.fill(text)
            if '{CALL}' in self.macros[index][1] and self.log.current is None:
                self.note('no {CALL} yet: Ctrl-K takes it from what was received')
            for ch in f'\n{text}\n':
                self.type(ch)
            if index == 0 and self.state == 'rx':
                self.key()

    def _audio_trouble(self):
        if getattr(self.keyer, 'must_retire', False):
            return ('the keying line could not be confirmed down earlier this session; '
                    'restart the terminal to key again')
        if self._failed is None and (gone := self._orphaned()):
            self._failed = gone
        if self._failed:
            return self._failed
        if (fault := self.audio.fault()) is not None:
            return f'the audio stream faulted: {fault}'
        if self.audio.failure is not None:
            return f'the audio callback failed: {self.audio.failure}'
        if self.audio.callback_age() > STARVED_S:
            return f'the audio callbacks stopped {self.audio.callback_age():.1f}s ago'
        if self._running and time.monotonic() - self._beat > STARVED_S:
            return f'the session thread stopped {time.monotonic() - self._beat:.1f}s ago'
        return None

    def halt(self, why):
        """PTT down from any thread, at once: no lock, no pipe, no disk. Whoever holds
        the session next settles the over's books against the instant taken here."""
        cut = self.audio.cut_now()
        if self._cut is None:
            self._cut = cut
        self._halted = why
        self._halts += 1
        if not self.keyer.key(False):
            self.ptt_unconfirmed = True
            return False
        return True

    def key(self):
        """Key an over. Returns why it did not start, if it did not."""
        with self._lock:
            if self.state != 'rx':
                return 'an over is already running'
            return self._burst(resume=False)

    def _check_key(self, centre):
        return self._audio_trouble()

    def _transmitter(self):
        return rtty.Transmitter(self.rate, self.tx_mark, self.tx_space,
                                pull=self._pull, variant=self.variant, fs=FS,
                                amplitude=self.drive)

    def _burst(self, *, resume):
        halts = self._halts
        follow = self.tx_centre if resume else self.next_centre
        if trouble := self._check_key(follow):
            self.note(f'{trouble}; nothing transmitted')
            if resume:
                self.ended = trouble
                self._settle(True)
            return f'{trouble}; nothing transmitted'
        if not resume:
            self._halted, self._cut = None, None
            self.alarm_text, self._sent_tail = '', ''
        try:
            if self._halted is not None or self._halts != halts:
                raise _Overtaken(self._halted)
            self.state, self._keying_since = 'keying', time.monotonic()
            if not self.keyer.key(True, f'{self.mode} over'):
                raise _Unconfirmed('PTT did not confirm on key-up')
            if self._halts != halts:
                raise _Overtaken(self._halted)
            now = int(self.audio.sample_now())
            self._key_index = now
            if not resume:
                self._tx_candidate = self._candidate
                self.pulled, self.sent, self._submitted_text = 0, 0, ''
                self._over_cq = bool(re.search(r'\bCQ\b', ''.join(self.typeahead)))
                self._cq_run |= self._over_cq
                self._over_since = self._keying_since
            if follow != self.tx_centre:
                self.say(f'{self.mode}: transmit centre {follow:.1f} Hz '
                         f'({follow - self.tx_centre:+.1f}), following {self.receive_label}')
                self.tx_centre = follow
            self._tx = self._transmitter()
            self._tx_stream = self.audio.arm_stream(now + self._settle_n,
                                                    round(CAPACITY_S * FS))
            if self._rsid_code and self._over_cq:
                self._lead = rsid.audio(self._rsid_code, self.tx_centre, FS, self.drive)
            self._lead_n = len(self._lead)
            self.state = 'tx'
            self._annotate(f'key-down at card {now}, audio from {self._tx_stream.at}, '
                           + (f'RSID {rsid.MODES[self._rsid_code]} first, ' if self._lead_n else '')
                           + (f'{self.signal_label} {self.mark_rf_hz} Hz, ' if self.dial_hz else '')
                           + f'drive {self.drive:.3f}')
            self._pump()
        except BaseException as exc:
            self._abandon(exc)
            if not isinstance(exc, Exception):
                raise
            return f'key-up failed: {exc}'

    def _abandon(self, exc):
        down = self.halt(f'key-up failed: {exc}')
        if self._tx_stream is not None:
            try:
                self.audio.finish_burst()
            except Exception:
                pass
        self._settle(down)
        if isinstance(exc, _Overtaken) or isinstance(exc, _Unconfirmed) and down:
            return
        why = exc if isinstance(exc, Exception) else 'interrupted'
        self.alarm(f'key-up failed ({why}); PTT ' + ('dropped' if down else
                   'DOWN NOT CONFIRMED -- unkey the rig by hand'))

    def end_over(self):
        """Finish an active over after the typed text.
        Return False without keying if the over has already stopped."""
        with self._lock:
            if self.state != 'tx' or self._halted is not None:
                return False
            if self.mode == 'rtty':
                self.typeahead.append('\n')
            self._tx.finish()
            self.state = 'turnover'
            return True

    def turn_over(self):
        """Esc at the terminal: finish the over, or key one for the text that waits."""
        with self._lock:
            if self.state == 'rx':
                if not self.typeahead:
                    return
                self.key()
                if self.state == 'rx':
                    return
            self.end_over()

    def toggle(self):
        """Tab: key from receive, otherwise turn the over exactly as Esc does. One lock
        hold, so an over that ends on its own between the press and the read is not
        mistaken for one still up."""
        with self._lock:
            if self.state == 'rx':
                self.key()
            else:
                self.turn_over()

    def abort(self):
        if self.state == 'rx':
            if self.ptt_unconfirmed and self.keyer.key(False):
                self.ptt_unconfirmed = False
                self.alarm_text = ''
                self.note('PTT reads down now')
            return
        self.halt('stopped by the operator')
        with self._lock:
            if self.state != 'rx':
                self._unkey('stopped by the operator')

    @property
    def contact(self):
        """The id of the contact in progress, or None."""
        return self._candidate

    def drop_call(self):
        with self._lock:
            self._end_candidate('partner replaced')
            self.log.current = None

    def set_call(self, call=None):
        """Begin a contact with `call`, or with the station heard last."""
        with self._lock:
            if call is None:
                calls = [c for c in CALLSIGN.findall(self._heard) if c != self.mycall]
                if not calls:
                    self.note('no callsign heard yet')
                    return None
                call = calls[-1]
            if self._candidate is not None and self._candidate_peer == call:
                return call
            self._end_candidate('partner replaced')
            self.log.start(call)
            self._candidate = uuid4().hex
            self._candidate_peer = call
            self._candidate_rx = self._candidate_tx = False
            self._candidate_heard = ''
            self.recording.begin(self._candidate, {'card': int(self.audio.samples)},
                                 provisional=True, peer=call, protocol=self.mode)
            self.note(f'QSO with {call}, serial {self.log.serial:03d}')
            return call

    def commit(self, *, call=None, started=None, freq_hz=None, rst_sent=RST, rst_rcvd=RST, srx=None):
        """Log the contact in progress, with what the operator changed in it."""
        with self._lock:
            self._cq_run = False
            if self.log.current is None:
                self.note('no QSO in progress to log (Ctrl-K starts one)')
                return None
            self._end_candidate('disconnect', operator=True)
            current = self.log.current
            self.log.current = replace(current, call=call or current.call, started=started or current.started)
            qso, record = self.log.record(mode=self.mode.upper(), freq_hz=freq_hz or self.mark_rf_hz or 0,
                                          rst_sent=rst_sent, rst_rcvd=rst_rcvd, srx=srx)
            self.recording.after_pending(
                lambda: self._contacts.add(f'{qso.call}, serial {qso.serial:03d}', record))
            return qso

    def _end_candidate(self, reason, *, operator=False):
        candidate, self._candidate = self._candidate, None
        if candidate is not None:
            keep = operator or self._candidate_rx and (
                self._candidate_tx or self._submitted_over(candidate))
            self.recording.enrich(candidate, keep=keep)
            self.recording.end(candidate, {'card': int(self.audio.samples)},
                               keep=keep, reason=reason)
        self._candidate_peer = None
        self._candidate_rx = self._candidate_tx = False

    def _submitted_over(self, candidate):
        if candidate is None or self._tx_candidate != candidate:
            return False
        text = self._submitted_text
        if self._tx_stream is not None:
            progress = self._tx_stream.progress
            cut = self._cut if self._cut is not None else self.audio.sample_now()
            text += ''.join(ch for ch, end in self._flight if end is not None
                            and (done := progress.card_end(end)) is not None and done <= cut)
        return bool(text.strip()) and not self._over_cq and not re.search(r'\bCQ\b', text)

    def toggle_reverse(self):
        """Automatic, then normal, then reverse, then automatic again."""
        stream = self.stream
        self.set_polarity(False if stream.automatic else None if stream.reverse else True)

    def set_polarity(self, reverse):
        with self._lock:
            stream = self.stream
            stream.set_polarity(reverse)
            self._sense = stream.reverse, stream.automatic
            self.say(f'{self.mode}: reading {self.polarity}')

    def toggle_usos(self):
        with self._lock:
            self.stream.unshift_on_space = not self.stream.unshift_on_space
            self.note('USOS ' + ('on' if self.stream.unshift_on_space else 'off'))

    @property
    def net_follows(self):
        """Whether the next over keys at the receive pair: always on NET, never on FIX,
        and on auto unless we are running, since a run station keeps its frequency."""
        return self.net == 'on' or self.net == 'auto' and not self._cq_run

    @property
    def next_centre(self):
        """Where the next over keys."""
        if not self.net_follows:
            return self._inside(self.tx_centre)
        return self._inside(min(max(self.rx_centre, self._home - ACQUIRE_SPAN_HZ), self._home + ACQUIRE_SPAN_HZ))

    def _inside(self, centre):
        """The centre nearest to `centre` that has both tones in the passband."""
        low, high = AUDIO_HZ
        return min(max(centre, low + self.rate.shift / 2), high - self.rate.shift / 2)

    def cycle_net(self):
        self.set_net({'auto': 'on', 'on': 'off', 'off': 'auto'}[self.net])

    def set_net(self, net):
        with self._lock:
            self.net = net
            self.note(f'NET {self.net}: transmit ' + self._net_description())

    def _net_description(self):
        return 'follows the receive pair' if self.net_follows else 'stays on its tones'

    def reacquire(self):
        with self._lock:
            self._acquire = (0, self.rx_centre)

    def nudge(self, sign: int):
        with self._lock:
            self._retune(self.rx_centre + sign * NUDGE_HZ, 'nudged')

    def tune(self, hz: float, *, snap=False):
        """Listen where the operator points; `snap` takes the keyed pair there, if there is one."""
        with self._lock:
            audio = self.recent(ACQUIRE_S)
            if snap and len(audio) >= ACQUIRE_S * FS / 2:
                centre, db = fsk.tone_pair(audio, FS, shift=self.rate.shift, near=hz,
                                           span=self.rate.shift, keyed=True)
                hz = centre if db > 10 else hz
            self._acquire, self._home = (None, None), hz
            self._frames.clear()
            self._retune(hz, 'chosen')

    def set_rate(self, rate):
        with self._lock:
            if self.state != 'rx':
                raise ValueError('the speed and shift cannot change during an over')
            code = rsid_code(rate) if self._rsid is not None else None
            self.rate, self._rsid_code, old = rate, code, self.stream
            self._home, self.tx_centre = self._inside(self._home), self._inside(self.tx_centre)
            if (centre := self._inside(self.rx_centre)) != self.rx_centre:
                self.rx_centre = centre
                self.note(f'receive centre moved to {centre:g} Hz, to keep both tones in the passband')
            self.stream = rtty.Stream(baud=rate.baud, mark_hz=self.rx_mark, space_hz=self.rx_space,
                                      variant=self.variant, fs=FS, unshift_on_space=old.unshift_on_space,
                                      reverse=None if old.automatic else old.reverse)
            self._frames.clear()
            self._annotate(f'{rate}, mark {self.tx_mark:g} space {self.tx_space:g} Hz audio')

    def adjust_drive(self, db: float):
        with self._lock:
            self.drive = min(1.0, self.drive * 10 ** (db / 20))
            if self._tx is not None:
                self._tx.amplitude = self.drive
            self.say(f'{self.mode}: drive {self.drive:.3f}'
                     + (f', above the chain tx_drive {self.drive_ceiling:.3f}'
                        if self.drive > self.drive_ceiling else ''))

    def adjust_squelch(self, step: float):
        with self._lock:
            self.squelch = min(1.0, max(SQUELCH_DROP, self.squelch + step))

    @property
    def unsent(self) -> str:
        with self._lock:
            return ''.join(ch for ch, _ in self._flight) + ''.join(self.typeahead)

    def _pull(self):
        if self._flight and self._flight[-1][1] is None:
            self._flight[-1][1] = self._lead_n + self._tx.scheduled
        if not self.typeahead:
            return ''
        self._flight.append([self.typeahead.pop(0), None])
        self.pulled += 1
        return self._flight[-1][0]

    def display(self, ch):
        return ch

    def _sent(self, progress, cut):
        """Characters whose last frame left the card before capture index `cut`."""
        while self._flight and self._flight[0][1] is not None:
            done = progress.card_end(self._flight[0][1])
            if done is None or done > cut:
                return
            ch = self._flight.popleft()[0]
            self.sent += 1
            self._submitted_text = (self._submitted_text + ch)[-2000:]
            self._over_cq |= bool(re.search(r'\bCQ\b', self._submitted_text))
            self._cq_run |= self._over_cq
            self._show('TX', self.display(ch))
            self._sent_tail = (self._sent_tail + ch)[-32:]
            if self.mycall and self._sent_tail.endswith(self.mycall):
                self.id_at = done

    def _pump(self):
        tx, stream = self._tx, self._tx_stream
        if stream.closed:
            return
        want = round(self.queue_s * FS) - stream.queued
        if want <= 0:
            return
        if len(self._lead):
            chunk, self._lead = self._lead[:want], self._lead[want:]
            stream.write(chunk)
            return
        start = tx.position
        chunk = tx.render(want)
        if self.mode == 'cw' and self._flight:
            self._flight[-1][1] = tx.scheduled
        if tx.end is not None:
            chunk = chunk[:max(0, tx.end - start)]
        stream.write(chunk)
        if tx.end is not None and tx.position >= tx.end:
            stream.close()

    def _transmit(self):
        if self.state == 'rx':
            return
        if self._halted is not None:
            self._unkey(self._halted)
            return
        self._pump()
        stream, now = self._tx_stream, self.audio.cut_now()
        if self._cut is not None:
            now = min(now, self._cut)
        progress = stream.progress
        self._sent(progress, now)
        if stream.drained_at(progress) and now >= progress.end:
            self._unkey('turned over')

    def _tx_fields(self):
        return dict(rate=str(self.rate), mark_hz=self.tx_mark, space_hz=self.tx_space,
                    mark_rf_hz=self.mark_rf_hz)

    def _unkey(self, why, *, pause=False):
        if not pause:
            self.ended = why
        cut = self._cut if self._cut is not None else self.audio.cut_now()
        down = self.keyer.key(False)
        stream, outcome = self._tx_stream, 'sent'
        if stream is None:
            if not down:
                self.alarm(f'PTT DOWN NOT CONFIRMED ({why}) -- unkey the rig by hand')
            self._settle(down)
            return
        progress = stream.progress
        try:
            end = self.audio.finish_burst()
        except BurstInvalidated as exc:
            end, outcome = stream.end, 'error'
            self.note(f'the over had a hole in it: {exc}')
        self._sent(progress, cut)
        if self._submitted_over(self._candidate):
            self._candidate_tx = True
        self._tx_id += 1
        logged_end = end
        if self._cut is not None and self._cut < end:
            # The audio ran on to its end, but the carrier dropped at the halt.
            outcome, logged_end = 'interrupted', int(self._cut)
        self._events.record('completed', self._tx_id, outcome=outcome, start_index=stream.at,
                            end_index=logged_end, key_index=self._key_index, drive=self.drive,
                            **self._tx_fields())
        for line in self._events.lines():
            self._put(self._pipe, 'event log', self._print, line)
        if down:
            self.say(f'{self.mode}: unkeyed at card {int(cut)}, audio {stream.at}-{end}: {why}')
        else:
            self.alarm(f'PTT DOWN NOT CONFIRMED at card {int(cut)} ({why}) '
                       '-- unkey the rig by hand')
        self._mute_until = end + self._tr_n
        apart = abs(self.rx_centre - self.tx_centre) > ACQUIRE_SPAN_HZ
        self._acquire = (self._mute_until + round(ACQUIRE_S * FS), self.rx_centre if apart else self.tx_centre)
        if pause and down and outcome == 'sent' and self._halted is None:
            self._tx = self._tx_stream = None
            return
        if pause:
            self.ended = self._halted or 'break-in failed'
        self._settle(down)

    def _settle(self, down):
        self.ptt_unconfirmed = not down
        self.typeahead[:0] = [ch for ch, _ in self._flight]
        self._flight.clear()
        self._tx = self._tx_stream = None
        self._lead = self._lead[:0]
        self._tx_candidate = None
        self._halted = self._cut = None
        self.state = 'rx'

    def watchdog(self):
        """Lock-free, and `Keyer` never waits: the thread that would hold the lock is
        the one this exists to outlive."""
        state, stream = self.state, self._tx_stream
        if self._failed is None and (gone := self._orphaned()):
            self._failed = gone
            if state == 'rx':
                self.alarm(f'{gone}; keying is declined')
            else:
                self._drop(f'WATCHDOG -- {gone}')
            return
        if state == 'rx' or self._halted is not None:
            return
        if state == 'keying':
            held = time.monotonic() - self._keying_since
            why = f'key-up still unfinished after {held:.1f}s' if held > STARVED_S else None
        elif self.max_over_s is not None and time.monotonic() - self._keying_since > self.max_over_s:
            why = f'the over reached its {self.max_over_s:g} s limit'
        else:
            why = self._audio_trouble()
        if why is None and state != 'keying' and time.monotonic() - self._beat > STARVED_S:
            why = f'the transmit thread stopped {time.monotonic() - self._beat:.1f}s ago'
        if (why is None and stream is not None and stream.starved_at is not None
                and self.audio.samples - stream.starved_at >= STARVED_S * FS):
            why = f'transmit audio starved for {(self.audio.samples - stream.starved_at) / FS:.1f}s'
        if why is None and self.lapse is not None:
            why = self.lapse()
        if why is not None:
            self._drop(f'WATCHDOG -- {why}')

    def screen_failed(self, exc):
        failed = f'the screen failed ({type(exc).__name__}: {exc})'
        down = self.halt(failed)
        self.alarm(f'{failed}; ' + ('unkeyed and left' if down else
                                    'PTT DOWN NOT CONFIRMED -- unkey the rig by hand'))
        return 1

    def _orphaned(self):
        """Why nobody supervises this session any more: the console that owns it
        has gone (its end of the ownership pipe closed, as it does however the
        console ended), or the launcher that started it has."""
        if self._owner is not None and self._owner.gone():
            return 'the console that owns this session is gone'
        if self._parent is not None and os.getppid() != self._parent:
            return 'the launcher that started this session is gone'
        return None

    def _drop(self, why):
        if self.halt(why):
            self.alarm(f'{why}; PTT dropped')
        else:
            self.alarm(f'{why}; PTT DOWN NOT CONFIRMED -- unkey the rig by hand')

    def _receive(self):
        for chunk in self.lane.poll():
            at, samples = chunk.at, chunk.samples
            if self._rx_next is not None and at > self._rx_next:
                gap = min(at - self._rx_next, round(GAP_CAP_S * FS))
                self._queue(np.zeros(gap, np.float32), np.zeros(gap, bool))
            self._rx_next = at + len(samples)
            index = at + np.arange(len(samples))
            keyed_from = self._key_index if self.state != 'rx' and not self.paused else math.inf
            valid = (index >= self._mute_until) & (index < keyed_from)
            for fault in chunk.faults:
                if fault.cause != 'flush':
                    valid[min(max(fault.index - at, 0), len(valid) - 1)] = False
            heard = np.where(valid, samples, 0).astype(np.float32)
            self._queue(heard, valid)
            self._remember(heard)
        if self._rx_pending_n >= self.rx_block_s * FS:
            audio = np.concatenate([a for a, _ in self._rx_pending])
            valid = np.concatenate([v for _, v in self._rx_pending])
            self._rx_pending, self._rx_pending_n = [], 0
            self._read(audio, valid)

    def _read(self, audio, valid):
        self.stream.feed(audio, valid=valid)
        self._decoded(self.stream.events)
        if self._rsid is not None:
            self._identified(self._rsid.push(audio))
        sense = self.stream.reverse, self.stream.automatic
        if sense != self._sense:
            if self._sense is not None or self.stream.reverse:
                self.say(f'{self.mode}: reading {self.polarity}')
            self._sense = sense

    def _identified(self, bursts):
        for burst in bursts:
            centre = burst['centre_hz']
            self.note(f'RSID {burst["kind"]} at {centre:.0f} Hz')
            if (burst['grade'] == 'confirmed' and burst['kind'] == rsid.MODES[self._rsid_code]
                    and self.state == 'rx' and abs(centre - self.tx_centre) <= ACQUIRE_SPAN_HZ):
                self._retune(centre, 'RSID')
                self._frames.clear()
                self._acquire = (self.audio.samples + round(ACQUIRE_S * FS), centre)

    def _queue(self, audio, valid):
        self._rx_pending.append((audio, valid))
        self._rx_pending_n += len(audio)

    def _remember(self, audio):
        self._recent.append(audio)
        self._recent_n += len(audio)
        while self._recent_n - len(self._recent[0]) >= ACQUIRE_S * FS:
            self._recent_n -= len(self._recent.popleft())

    def recent(self, seconds: float) -> np.ndarray:
        if not self._recent:
            return np.zeros(0, np.float32)
        return np.concatenate(self._recent)[-round(seconds * FS):]

    def _decoded(self, events):
        for event in events:
            self._frames.append(event.accepted)
            read = sum(self._frames) / len(self._frames)
            if read < self.squelch - (SQUELCH_OPEN - SQUELCH_DROP):
                continue
            if self.hear is not None:
                self.hear(event)
            if not (event.accepted and event.text):
                continue
            self._received(event.text, read < self.squelch or not event.shift_known)

    def _received(self, text, dim=False):
        self._heard = (self._heard + text)[-2000:]
        if self._candidate is not None and self.mycall:
            self._candidate_heard = (self._candidate_heard + text)[-2000:]
            addressed = re.search(rf'(?<![A-Z0-9/]){re.escape(self.mycall)}'
                                  rf'(?:\s+{re.escape(self.mycall)})*'
                                  rf'\s+DE\s+{re.escape(self._candidate_peer)}(?=[\s.,;:!?])',
                                  self._candidate_heard)
            if addressed:
                self._candidate_rx = True
        self._show('RX', text, dim)

    def _track(self):
        if self.state != 'rx':
            return
        due, near = self._acquire
        if due is not None and self.audio.samples >= due and self._recent_n >= ACQUIRE_S * FS / 2:
            self._acquire = (None, None)
            # Only a keyed pair: the skirts of a strong station beyond the span
            # can pair up at its edge, and the receive pair would stay there.
            centre, db = fsk.tone_pair(self.recent(ACQUIRE_S), FS, shift=self.rate.shift,
                                       near=near, span=ACQUIRE_SPAN_HZ, keyed=True)
            if db > 10:
                self._retune(centre, f'acquired at {db:.0f} dB')
        if self.audio.samples < self._afc_due:
            return
        self._afc_due = self.audio.samples + round(AFC_EVERY_S * FS)
        if len(self._frames) < SQUELCH_FRAMES or sum(self._frames) / len(self._frames) < self.squelch:
            return
        centre = self._fit(self.recent(AFC_EVERY_S))
        if (abs(centre - self.rx_centre) > AFC_STEP_HZ
                and abs(centre - self.tx_centre) <= AFC_BOUND_HZ):
            self._retune(centre, 'AFC')

    def _fit(self, audio):
        """The centre within ±20 Hz that puts the most energy in a unit-wide band at each tone,
        or the current one over digital silence, where every candidate ties at zero."""
        power = np.abs(np.fft.rfft(audio * np.hanning(len(audio)))) ** 2
        freqs = np.fft.rfftfreq(len(audio), 1 / FS)
        total = np.concatenate(([0.0], np.cumsum(power)))
        if not total[-1]:
            return self.rx_centre

        def band(hz):
            lo, hi = np.searchsorted(freqs, [hz - self.rate.baud / 2, hz + self.rate.baud / 2])
            return total[hi] - total[lo]

        offsets = self.rx_centre + np.arange(-20, 21)
        energy = [band(c + self.rate.shift / 2) + band(c - self.rate.shift / 2) for c in offsets]
        return float(offsets[int(np.argmax(energy))])

    def spectrum(self, width: int):
        """A strip of ±400 Hz around our transmit centre, and the markers to draw on it as
        (column, letter) pairs: M and S at the tones the receiver decodes, and m and s at
        ours when they sit more than a column from those. The uppercase pair comes last."""
        with self._lock:
            audio = self.recent(0.5)
        if len(audio) < FS // 10:
            audio = np.zeros(FS // 2)
        power = np.abs(np.fft.rfft(audio * np.hanning(len(audio)))) ** 2 + 1e-12
        freqs = np.fft.rfftfreq(len(audio), 1 / FS)
        edges = np.linspace(self.tx_centre - 400, self.tx_centre + 400, width + 1)
        cells = np.array([power[(freqs >= lo) & (freqs < hi)].max(initial=1e-12)
                          for lo, hi in zip(edges[:-1], edges[1:])])
        db = 10 * np.log10(cells / np.median(cells))
        shades = ' .:-=+*#'
        strip = ''.join(shades[int(np.clip(d / 4, 0, len(shades) - 1))] for d in db)

        def column(hz):
            return int(np.clip((hz - edges[0]) / 800 * width, 0, width - 1))

        tx, rx = self._markers()
        apart = any(abs(t - r) > 800 / width for (t, _), (r, _) in zip(tx, rx))
        return strip, [(column(hz), letter) for hz, letter in (*tx * apart, *rx)]

    def _markers(self):
        return ((self.tx_mark, 'm'), (self.tx_space, 's')), ((self.rx_mark, 'M'), (self.rx_space, 'S'))

    def step(self):
        self._beat = time.monotonic()
        with self._lock:
            self._transmit()
            self._receive()
            self._track()

    def refresh_dial(self):
        """Admission, asked just before the request is sent, rejects a read when it
        sees keying; a dispatch can race that transition, and a late reply is
        discarded. PTT is the RTS line, which a CAT read cannot hold or delay."""
        if self.state != 'rx' and not self.paused:
            return
        hz = self._dial_reader(lambda: self.state == 'rx' or self.paused)
        with self._lock:
            if hz and hz != self.dial_hz and (self.state == 'rx' or self.paused):
                moved = self.dial_hz is not None
                self.dial_hz = hz
                self._annotate(f'dial {hz}, {self.signal_label} {self.mark_rf_hz} Hz')
                if moved:
                    # Tuning brings a station onto our tones: listen there again.
                    if self.rx_centre != self.tx_centre:
                        self._retune(self.tx_centre, 'dial moved')
                    self._acquire = (self.audio.samples + round(ACQUIRE_S * FS), self.tx_centre)

    def _follow_dial(self):
        while self._running:
            time.sleep(DIAL_EVERY_S)
            self.refresh_dial()

    def start(self):
        self._running = True
        for target in (self._work, self._guard) + ((self._follow_dial,) if self._dial_reader else ()):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self._threads.append(thread)

    def read_news(self):
        try:
            with self._news.open('rb') as said:
                said.seek(self._news_read)
                text = said.read()
        except OSError:
            return
        whole = text[:text.rfind(b'\n') + 1]
        self._news_read += len(whole)
        for line in whole.decode(errors='replace').splitlines():
            self.note(line)

    def _work(self):
        try:
            self.audio.breathe()
            news_due = 0.0
            while self._running:
                self.step()
                if self._news is not None and time.monotonic() >= news_due:
                    news_due = time.monotonic() + 1.0
                    self.read_news()
                time.sleep(STEP_S)
        except Exception as exc:
            self._failed = (f'the session thread failed ({type(exc).__name__}: {exc}); receive '
                            'has stopped')
            self.alarm(f'{self._failed} and keying is declined')
            raise
        finally:
            if self.state != 'rx':
                self._drop('the session thread stopped while keyed')

    def _guard(self):
        while self._running:
            self.watchdog()
            time.sleep(0.1)

    def close(self):
        """Unkey and stop the threads. The writers stay up, so an alarm from handing
        the hardware back still has somewhere to go; `finish` ends them."""
        if self.state != 'rx':
            self.halt('session closed')
        elif self.ptt_unconfirmed:
            self.abort()
        with self._lock:
            if self.state != 'rx':
                self._unkey('session closed')
            self._running = False
            self._end_candidate('owner closed')
            for kind, text in self._lines.items():
                if text:
                    self._write_line(kind, text)
            if lost := self._lost.pop('transcript', None):
                self._lost_note('transcript', *lost)
        for thread in self._threads:
            thread.join(timeout=2)
        if self._owner is not None and not self._owner.close():
            raise RuntimeError("owner reader did not stop")

    def finish(self, timeout=10):
        """Close the records and give back, as lines for the screen, anything that
        could not be written: above all, contacts."""
        deadline = time.monotonic() + timeout
        self._recording_closed = True
        if (marker := getattr(self.audio, 'tx_fault', lambda: None)()) is not None:
            self._record_tx.row['not_sent'] = marker
        self.recording.close()
        left, kept = self._contacts.close(timeout)
        if self._transcript is not None:
            self._disk.put(self._transcript.close, force=True)
        disk = self._disk.close(max(0.1, deadline - time.monotonic()))
        pipe = self._pipe.close(max(0.1, deadline - time.monotonic()))
        said = [f'NOT LOGGED: {record.strip()}' for record in left]
        if left:
            said.append(f'those {len(left)} contact(s) are set aside in {kept}, and the next '
                        'session writes them to the log' if kept else
                        f'those {len(left)} contact(s) are NOT in {self.log.path}: copy them in by hand')
        if not disk:
            said.append('the transcript writer had not finished; its end may be missing')
        if not pipe:
            said.append('the event log (stdout) had not drained; arm.log may end early')
        return said


def rsid_code(rate):
    code = rsid.RTTY.get((rate.baud, rate.shift))
    if code is None:
        known = ', '.join(f'{baud:g}/{shift:g}' for baud, shift in rsid.RTTY)
        raise ValueError(f'RSID has no code for RTTY at {rate}; it has {known}')
    return code


class _Overtaken(Exception):
    pass


class _Unconfirmed(Exception):
    pass


def parser():
    ap = argparse.ArgumentParser(prog='python -m hfmodem.lanner.qso',
                                 description='keyboard-to-keyboard RTTY or CW on the station rig; '
                                             'the operator keys every over')
    from hfmodem.core.morse import hang_seconds
    ap.add_argument('--cw', action='store_true', help='send and read Morse')
    ap.add_argument('--tone', type=int, default=700)
    ap.add_argument('--wpm', type=int, default=20)
    ap.add_argument('--hang', type=hang_seconds)
    ap.add_argument('--power', type=float)
    ap.add_argument('--rate', default=str(rtty.AMATEUR), metavar='BAUD/SHIFT[/STOP]')
    ap.add_argument('--centre', type=float, default=CENTRE_HZ, metavar='HZ',
                    help='audio centre of our tones; mark is centre + shift/2')
    ap.add_argument('--rsid', action='store_true',
                    help='send RSID ahead of an over that calls CQ, and tune to one heard')
    ap.add_argument('--dial', type=int, metavar='HZ', help='the dial, for the mark RF figure')
    ap.add_argument('--rig', help='rig profile; default HFMODEM_RIG, else ft891')
    ap.add_argument('--audio-in', required=True)
    ap.add_argument('--audio-out', required=True)
    ap.add_argument('--ptt-device', required=True, help='the serial line whose RTS keys the rig')
    ap.add_argument('--mycall', default='', help='default [station] mycall')
    ap.add_argument('--contest', help='contest id for serials and the ADIF record')
    ap.add_argument('--adif', required=True, help='the QSO log, appended as ADIF')
    ap.add_argument('--session', type=Path, help='directory for transcript and recording lanes')
    from hfmodem.core.recording import add_recording_argument
    add_recording_argument(ap)
    ap.add_argument('--drive', type=float, help='default the chain tx_drive')
    ap.add_argument('--launcher', type=int, metavar='PID',
                    help='the shell that started this terminal, which must stay its parent')
    ap.add_argument('--warn', action='append', default=[], metavar='TEXT',
                    help="the launcher's warning, held on the status line all session")
    ap.add_argument('--page', action='store_true',
                    help='no terminal: the station console serves the session to browsers')
    return ap


def rigctld_dial(admit=lambda: True, *, port=None):
    from hfmodem.core.hamlib import rigctld_port
    port = rigctld_port() if port is None else port
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=0.5) as cat:
            if not admit():
                return None
            cat.sendall(b'f\n')
            return int(cat.recv(64).split()[0])
    except (OSError, ValueError, IndexError):
        return None


def owner_fd():
    from hfmodem.core import claim
    if os.name == 'nt':
        return claim.extra('owner', optional=True)
    return int(os.environ[OWNER_ENV]) if os.environ.get(OWNER_ENV) else None


def main(argv=None) -> int:
    from hfmodem.core.claim import ClaimError, received
    from hfmodem.core.recording import resolve_recording

    ap = parser()
    args = ap.parse_args(argv)
    try:
        args.recording_selection = resolve_recording(args.recording)
    except ValueError as exc:
        ap.error(str(exc))
    try:
        admission = received(launch=True)
    except ClaimError as exc:
        print(f'CLAIM NOT ADMITTED: {exc}', flush=True)
        return 2
    try:
        return _run(args, admission)
    finally:
        admission.failed()


def _run(args, admission) -> int:
    from contextlib import ExitStack
    with ExitStack() as held:
        return _run_session(args, admission, held)


def _stream_profile(cfg, platform=sys.platform) -> dict:
    """The station's configured stream profile on Windows; elsewhere the
    terminal opens the card as it always has."""
    if cfg is None or platform != 'win32':
        return {}
    return dict(blocksize=cfg.audio.blocksize, latency=cfg.audio.latency,
                wasapi_mode=cfg.audio.wasapi_mode,
                wasapi_auto_convert=cfg.audio.wasapi_auto_convert)


def _run_session(args, admission, held) -> int:
    from hfmodem.core import config, keying, levels, rigs
    from hfmodem.core.audio import StationAudio
    from hfmodem.core.devices import find_device
    from hfmodem.core.ptt import CAT_DEVICE, VOX_DEVICE
    from hfmodem.lanner import page, terminal
    from hfmodem.station.qsolog import QsoLog

    path = os.environ.get(config.STATION_ENV)
    cfg = config.load(path, rig_name=args.rig) if path and Path(path).is_file() else None
    if args.cw:
        from .cw import CwSession
        from hfmodem.core.morse import check
        check(args.wpm, args.tone, args.dial, cfg, args.power)
        session_class = CwSession
        options = dict(wpm=args.wpm, tone=args.tone, hang=args.hang, cfg=cfg, power=args.power)
    else:
        rate = rtty.Rate.parse(args.rate)
        if args.rsid:
            rsid_code(rate)
        session_class = Session
        options = dict(rate=rate, centre_hz=args.centre, announce=args.rsid)
    profile = cfg.resolved_profile if cfg else rigs.resolve_profile(args.rig)[1]
    timing = rigs.resolve_tx_timing(rig=args.rig, station_path=path if cfg else '')
    mycall = (args.mycall or (cfg.station.mycall if cfg else '')).upper()
    grid = cfg.station.grid if cfg else ''
    if args.drive is not None:
        drive = args.drive
    else:
        drive = cfg.contact_drive(power_w=args.power) if cfg else levels.TX_DRIVE
    if not mycall:
        print('warning: no callsign: [station] mycall is unset and --mycall was not given, '
              'so {MYCALL} sends nothing', file=sys.stderr)
    if not grid:
        print('warning: no grid: [station] grid is unset, so {GRID} sends nothing',
              file=sys.stderr)
    if args.session:
        args.session.mkdir(parents=True, exist_ok=True)
    face = page if args.page else terminal
    out = sys.stdout if args.page else terminal.claim_tty(held) if os.name == "nt" else terminal.claim_tty()
    session = None

    later = []

    def shout(line):
        """Held until the hardware is handed back, so a terminal or pipe that will not
        take a write cannot hold teardown."""
        later.append(line)

    def tell(lines):
        for line in lines:
            for sink in (sys.__stdout__, sys.stderr):
                try:
                    print(line, file=sink, flush=True)
                except (OSError, ValueError):
                    pass

    def log(line):
        if session is None:
            tell([line])
        else:
            session.say(line)

    def alarm(line):
        if session is None:
            tell([line])
        else:
            session.alarm(line)

    longest = cfg.rig.voice_max_key_s if cfg else VOICE_KEY_S
    by_line = args.ptt_device not in (CAT_DEVICE, VOX_DEVICE)
    keyer = keying.keyer(args.ptt_device, log, alarm, claim_fd=admission.claim, technique=session_class.mode,
                         max_key_s=longest if cfg or by_line else None)
    audio = StationAudio(input_device=find_device(args.audio_in, 'in', required=True),
                         output_device=find_device(args.audio_out, 'out', required=True),
                         tx_latency_n=timing.latency_samples, **_stream_profile(cfg))

    stopping = False

    def down(signum, _frame):
        nonlocal stopping
        first = not stopping
        # A group signal also reaches the launcher's forwarding trap. Repeated
        # delivery still unkeys, but must not interrupt the cleanup already begun.
        stopping = True
        if session is not None:
            session.halt(f'signal {signum}')
        if first:
            raise SystemExit(128 + signum)

    def halt_only(signum, _frame):
        if session is not None:
            session.halt(f'signal {signum}')

    for sig in (signal.SIGTERM, posix.SIGHUP, signal.SIGINT):
        signal.signal(sig, down)
    try:
        keyer.arm()
        audio.open()
        admission.opened()
        session = session_class(audio, keyer, QsoLog(args.adif, mycall, grid=grid, contest=args.contest),
                          **options, dial_hz=args.dial, drive=drive,
                          settle_s=0. if args.ptt_device == CAT_DEVICE else profile['settle'], tr_switch_s=profile['tr_switch_s'],
                          mycall=mycall, grid=grid, directory=args.session, out=out,
                          dial_reader=rigctld_dial if args.dial else None,
                          warnings=args.warn, shout=shout,
                          owner=owner_fd(),
                          parent=args.launcher,
                          recording_selection=getattr(args, 'recording_selection', None))
        if args.cw or os.name == 'nt' and by_line:
            session.max_over_s = longest
        try:
            return face.run(session)
        except Exception as exc:
            return session.screen_failed(exc)
    finally:
        stopping = True
        for sig in (signal.SIGTERM, posix.SIGHUP, signal.SIGINT):
            signal.signal(sig, halt_only)
        steps = [session.close] if session else []
        for step in steps + [audio.close, keyer.hand_back]:
            try:
                step()
            except Exception as exc:
                shout(f'!! shutdown: {type(exc).__name__}: {exc}')
        if session is not None:
            later.extend(f'!! {line}' for line in session.finish())
        tell(later)


if __name__ == '__main__':
    raise SystemExit(main())
