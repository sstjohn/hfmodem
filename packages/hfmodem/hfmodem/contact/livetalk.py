# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One attended over. The terminal owns PTT, the worker owns the encoder."""
from collections import deque
import queue
import threading
import time

import numpy as np

from hfmodem.core import levels, vox
from .audio import PLAYBACK_LATENCY_S, RATE
from .streaming import EMPTY, Level


class LiveOver:
    #: A Bluetooth headset sends zeros until its microphone is on.
    wake_s = 8.

    def __init__(self, session, keyboard=None):
        self.session = session
        self.keyboard = keyboard
        self.approved = time.monotonic()
        self.deadline = self.opened = self.drain_by = None
        self.stop = threading.Event()
        self.abort = threading.Event()
        self.ready = threading.Event()
        self.input = queue.Queue(maxsize=50)
        self.recorded = []
        self.peak = self.loudest = 0.
        self.error = self.notice = ''
        self.radio = deque()
        self.part = EMPTY
        self.produced = self.consumed = self.position = self.gaps = 0
        self.buffering = True
        self.done = False

    def _capture(self):
        give_up = time.monotonic() + self.wake_s
        try:
            for block in self.session.microphone(self.stop):
                if self.abort.is_set():
                    return
                if not len(block) or not np.isfinite(block).all():
                    raise OSError('Invalid microphone audio')
                if not self.ready.is_set() and not block.any():
                    if time.monotonic() > give_up:
                        raise OSError('The microphone sends only silence. Check that it is on and not muted.')
                    continue
                self.peak = max(.94 * self.peak, float(abs(block).max()))
                self.loudest = max(self.loudest, float(abs(block).max()))
                self.recorded.append(block)
                try:
                    self.input.put_nowait(block)
                except queue.Full:
                    self.notice = 'Microphone running ahead. Audio dropped.'
                self.ready.set()
        except (Exception, SystemExit) as exc:
            self.notice = str(exc)
        finally:
            if not self.ready.is_set():
                self.error = self.notice or 'No microphone audio'
            elif not self.stop.is_set() and not self.notice:
                self.notice = 'Microphone disconnected'
            self.stop.set()
            while not self.abort.is_set():
                try:
                    self.input.put(None, timeout=.1)
                    break
                except queue.Full:
                    pass

    def poll(self):
        """Only the terminal may move from a request to a live transmission."""
        session = self.session
        now = time.monotonic()
        if self.error:
            raise RuntimeError(self.error)
        if self.deadline is not None:
            if now + .05 >= self.deadline:
                session.playing['truncation'] = 'Voice key limit reached. Transmission stopped.'
                session.finish_playback(cancelled=True)
                return
            if self.keyboard:
                self.keyboard.tick(now)
            if self.stop.is_set() or self.keyboard and self.keyboard.drained:
                if self.drain_by is None:
                    self.drain_by = now + 4
                if now > self.drain_by:
                    raise RuntimeError('Speech output stalled. Stopped.')
            return
        if now > self.approved + session.APPROVAL_S:
            raise RuntimeError('Still waiting. Start again when the frequency is clear.')
        if not session.clear_to_send(now):
            if self.opened:
                raise RuntimeError('The other station started sending. Try again after the over.')
            return
        if not self.keyboard:
            if self.opened is None:
                self.opened = now
                threading.Thread(target=self._capture, daemon=True, name='voice-mic').start()
            if not self.ready.is_set():
                return
        wave = session.mode(session.reply_mode())
        settings = session.cfg.voice
        drive = levels.TX_DRIVE if settings.drive is None else settings.drive
        self.tx = wave.transmitter(drive, callsign=session.contact.own_call,
                                   grid=session.cfg.station.grid, compression=settings.compression)
        session.play(live=self)

    def start(self):
        if self.keyboard:
            self.keyboard.start()
        threading.Thread(target=self._encode, daemon=True, name='voice-encode').start()

    def _blocks(self):
        while (block := self.input.get()) is not None:
            yield block

    def _encode(self):
        level = Level()
        try:
            source = self.keyboard.blocks(self.abort) if self.keyboard else self._blocks()
            speakers = self.session.speakers
            # A microphone would come back as an echo.
            hear = speakers.decoded if self.keyboard and speakers is not None else None
            for block in source:
                if self.abort.is_set():
                    return
                if hear:
                    hear(block)
                self._queue(self.tx.push(level.apply(block)))
            if not self.abort.is_set():
                if hear:
                    hear(None)
                self._queue(self.tx.finish())
        except Exception as exc:
            self.error = f'Live speech failed: {exc}'
        finally:
            self.done = True

    def _queue(self, block):
        if len(block):
            if not np.isfinite(block).all():
                raise ValueError('Invalid transmit samples')
            self.radio.append(block)
            self.produced += len(block)

    def callback(self, playing, submitted):
        import sounddevice as sd

        lead = None
        tail = round(PLAYBACK_LATENCY_S * RATE)
        def fill(out, frames, times, status):
            nonlocal lead, tail
            out.fill(0)
            if self.abort.is_set() or vox.silent():
                playing['audio_status'] = 'unkeyed'
                raise sd.CallbackAbort
            if status:
                playing['underruns'] += 1
            done = self.done
            if done or self.produced - self.consumed >= round(.08 * RATE):
                self.buffering = False
            if not self.position:
                lead = vox.lead(RATE)
            at = 0
            if lead is not None and len(lead):
                at = min(frames, len(lead))
                out[:at, 0], lead = lead[:at], lead[at:]
            before = at
            while not self.buffering and at < frames:
                if not len(self.part):
                    if not self.radio:
                        self.buffering = True
                        if not done:
                            self.gaps += 1
                        break
                    self.part = self.radio.popleft()
                n = min(frames - at, len(self.part))
                out[at:at + n, 0] = self.part[:n]
                self.part = self.part[n:]
                at += n
            self.consumed += at - before
            submitted(self.position, out[:, 0])
            self.position += frames
            if done and not self.radio and not len(self.part):
                tail -= frames - at
                if tail > 0:
                    return
                playing['audio_complete'] = not self.error
                raise sd.CallbackStop
        return fill

    def cancel(self):
        self.abort.set()
        self.stop.set()
        try:
            self.input.put_nowait(None)
        except queue.Full:
            pass
        if self.keyboard:
            self.keyboard.cancel()

    def status(self):
        if self.deadline is None:
            return 'Opening microphone…' if self.opened else 'Waiting to send — Esc cancels'
        left = max(0., self.deadline - time.monotonic())
        limit = ('KEY LIMIT ' if left <= 10 else '') + f'{left:.0f}s left'
        if self.keyboard:
            state = self.keyboard.status()
        elif self.stop.is_set():
            state = self.notice or 'Finishing…'
        else:
            n = int(np.clip(12 + 5 * np.log10(max(self.peak, .001)), 0, 12))
            hint = ' too loud' if self.peak >= .97 else ' too quiet' if self.peak < .02 else ''
            state = 'talk now [' + '#' * n + '-' * (12 - n) + ']' + hint
        return f'ON AIR | {limit} | {state}'


class Keyboard:
    """Prepare one editable phrase ahead of the one going through the encoder."""

    idle_s = 8.
    pause_s = .65

    def __init__(self, session):
        self.session = session
        self.sent = self.waiting = self.phrase = ''
        self.changed = self.idle = None
        self.pending = None
        self.turning = self.finished = self.identified = False
        self.audio = deque()
        self.remaining = 0

    def edit(self, text):
        if self.turning:
            return
        self.waiting = text
        self.changed = time.monotonic()
        if self.pending and not text.startswith(self.phrase):
            self.cancel()

    def cancel(self):
        if self.pending:
            self.pending.cancel()
            self.pending = None

    def start(self):
        self.changed = 0.
        self.tick(time.monotonic())

    @property
    def drained(self):
        return self.finished and not self.audio and not self.remaining

    def turn(self):
        self.turning = True

    def status(self):
        if self.turning:
            return 'Finishing…'
        if self.idle is not None:
            return f'Silence {time.monotonic() - self.idle:.1f}/{self.idle_s:g}s'
        return 'Speaking'

    def _synthesize(self, phrase):
        import re
        from .calls import BASE_CALL
        from .audio import resample
        session = self.session

        def say(match):
            return session.codec.phonetic(match[0].upper(), session.cfg.voice.phonetics)

        spoken = re.sub(rf'\b{BASE_CALL}(?:/(?:P|M|MM|AM|[0-9]|{BASE_CALL}))?\b', say, phrase, flags=re.I)
        result = session.speech.request('synthesize', text=spoken.strip())
        samples = np.asarray(result['audio'], np.float32)
        if not len(samples) or not np.isfinite(samples).all() or not samples.any():
            raise ValueError('Synthesizer returned no speech')
        return resample(samples, result['rate'], 16000)

    def tick(self, now):
        if self.finished:
            return
        if self.audio or self.remaining:
            self.idle = None
        elif self.idle is None:
            self.idle = now
        elif now - self.idle >= self.idle_s:
            if self.pending:
                raise RuntimeError('No speech for eight seconds. Stopped.')
            self.turn()
            self.idle = now
        if self.pending:
            if not self.pending.done() or self.audio or self.remaining > 1280:
                return
            block = self.pending.result()
            self.pending = None
            self.audio.append(block)
            self.idle = None
            self.sent += self.phrase
            self.waiting = self.waiting[len(self.phrase):]
        if not self.waiting.strip():
            if not self.turning:
                return
            if self.sent.strip() and not self.identified:
                self.identified = True
                call = self.session.contact.own_call
                if call not in self.session.waveform.callsigns(self.sent):
                    self.waiting = ' ' + self.session.codec.identify('', call)
            if not self.waiting.strip():
                self.finished = True
                return
        end = len(self.waiting)
        if not self.turning and now - self.changed < self.pause_s:
            end = 1 + max(self.waiting.rfind(c) for c in '.,?!:;\n')
            if not self.waiting[:end].strip():
                return
        self.phrase = self.waiting[:end]
        self.pending = self.session.executor.submit(self._synthesize, self.phrase)

    def blocks(self, abort):
        silence = np.zeros(320, np.float32)
        current = EMPTY
        due = time.monotonic()
        while not abort.wait(max(0., due - time.monotonic())):
            if not len(current):
                if self.audio:
                    current = self.audio.popleft()
                elif self.finished:
                    return
                else:
                    current = silence
            piece, current = current[:320], current[320:]
            self.remaining = len(current)
            yield piece
            due += len(piece) / 16000
