# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Live Morse with word break-in on the keyboard terminal."""
from __future__ import annotations

import time

import numpy as np

from hfmodem.core import morse
from .qso import ACQUIRE_SPAN_HZ, FS, Session

IDLE_S = 60
MACROS = (
    ('CQ', 'CQ CQ CQ DE {MYCALL} {MYCALL} K'),
    ('Answer', '{CALL} DE {MYCALL} {MYCALL} ('),
    ('Exchange', '{CALL} DE {MYCALL} UR RST {RST} {RST} = QTH {GRID} ! ('),
    ('contest', '{CALL} {RST} {SERIAL} {SERIAL}'),
    ('73', '{CALL} DE {MYCALL} TU 73 *'),
    ('ID', 'DE {MYCALL}'),
    ('QRZ', 'QRZ DE {MYCALL} K'),
)


class CwSession(Session):
    mode = 'cw'
    macros = MACROS
    signal_label = 'signal'
    receive_label = 'the receive tone'
    rx_block_s = .015

    def __init__(self, *args, wpm=20, tone=700, hang=None, cfg=None, power=None, **kwargs):
        self.wpm, self.hang = wpm, hang
        self.cfg, self.power = cfg, power
        self._idle_since = None
        self._muted = False
        morse.check(wpm, tone, kwargs.get('dial_hz'), cfg, power)
        super().__init__(*args, centre_hz=tone, **kwargs)
        self.queue_s = max(.025, 2 * getattr(self.audio, 'blocksize', 0) / FS)

    def _receiver(self, usos):
        self.stream = morse.Reader(FS, self.rx_centre, self.wpm)

    def _describe(self):
        self._annotate(f'CW {self.wpm} WPM, tone {self.tx_centre:g} Hz, '
                       f'dial {self.dial_hz}, signal {self.mark_rf_hz} Hz, drive {self.drive:.3f}')

    def unsupported(self, text):
        return [ch for ch in text if ch not in morse.LETTERS]

    def display(self, ch):
        return morse.SHORTCUTS.get(ch, ch)

    @property
    def mark_rf_hz(self):
        return None if self.dial_hz is None else round(self.dial_hz + self.tx_centre)

    def _tx_fields(self):
        return dict(wpm=self.wpm, tone_hz=self.tx_centre, signal_hz=self.mark_rf_hz)

    def _check_key(self, centre):
        if trouble := super()._check_key(centre):
            return trouble
        if self.ptt_unconfirmed:
            return 'PTT down not confirmed'
        try:
            morse.check(self.wpm, centre, self.dial_hz, self.cfg, self.power)
        except ValueError as exc:
            return str(exc)

    def _transmitter(self):
        self._idle_since = None
        if self._lines['RX']:
            self._show('RX', '\n')
        return morse.Transmitter(self.wpm, self.tx_centre, FS, self.drive, self._pull)

    @property
    def paused(self):
        return self.state == 'tx' and self._tx_stream is None

    def end_over(self):
        with self._lock:
            if self.paused and self._halted is None:
                if not self.typeahead:
                    self.ended = 'turned over'
                    self._settle(True)
                    return True
                if self._burst(resume=True):
                    return False
            return super().end_over()

    def _settle(self, down):
        super()._settle(down)
        if self._lines['TX']:
            self._show('TX', '\n')

    def _transmit(self):
        if self.paused and self._halted is None:
            if self.typeahead:
                self._burst(resume=True)
        else:
            super()._transmit()
        if self.state != 'tx' or self._halted is not None or self.typeahead or self._flight:
            self._idle_since = None
            return
        now = time.monotonic()
        if self._idle_since is None:
            self._idle_since = now
        elif now - self._idle_since >= IDLE_S:
            self.note(f'Nothing typed for {IDLE_S} s. Ending the over.')
            self.end_over()
            return
        if not self.paused:
            stream = self._tx_stream
            last = self._tx.last_mark
            end = stream.progress.card_end(last) if last else stream.at
            hang = 8 * 1.2 / self.wpm if self.hang is None else self.hang
            if end is not None and self.audio.cut_now() >= end + hang * FS:
                self._unkey('listening', pause=True)

    def _read(self, audio, valid):
        if not valid.all():
            # The other station may still be sending when we key. Discard
            # the cut mark and start again with the last reading speed.
            self._muted = True
            if not valid[-1]:
                return
            audio = audio[np.flatnonzero(~valid)[-1] + 1:]
        if self._muted:
            self.stream = morse.Reader(FS, self.rx_centre, self.stream.wpm)
            self._muted = False
        if text := self.stream.feed(audio, self.squelch):
            self._received(text)

    def _track(self):
        # Stay on the chosen carrier until the operator asks to find another.
        pass

    def _inside(self, centre):
        return min(max(centre, morse.TONES[0]), morse.TONES[1])

    def _markers(self):
        return ((self.tx_centre, 't'),), ((self.rx_centre, 'R'),)

    def _net_description(self):
        return 'follows receive' if self.net_follows else 'stays on its tone'

    def _retune(self, centre, why):
        self.rx_centre = self._inside(centre)
        self.stream = morse.Reader(FS, self.rx_centre, self.stream.wpm)
        self.say(f'cw: listening at {self.rx_centre:g} Hz, {why}')

    def reacquire(self):
        self.tune(self.rx_centre, snap=True)

    def tune(self, hz, *, snap=False):
        with self._lock:
            hz = self._inside(hz)
            audio = self.recent(1)
            if snap and len(audio) >= FS // 10:
                power = abs(np.fft.rfft(audio * np.hanning(len(audio)))) ** 2
                freq = np.fft.rfftfreq(len(audio), 1 / FS)
                band = abs(freq - hz) <= ACQUIRE_SPAN_HZ
                if power[band].max() > 20 * np.median(power[band]):
                    hz = round(freq[band][power[band].argmax()])
            self._retune(hz, 'chosen')
            self._home = self.rx_centre

    def set_speed(self, wpm):
        with self._lock:
            morse.check(wpm, self.tx_centre)
            self.wpm = wpm
            if self._tx:
                self._tx.wpm = wpm

    def set_tone(self, hz):
        with self._lock:
            if self.state != 'rx':
                raise ValueError('End the over before changing the transmit tone')
            morse.check(self.wpm, hz, self.dial_hz, self.cfg, self.power)
            self._home = self.tx_centre = hz
            self._retune(hz, 'tone changed')
            self._describe()
