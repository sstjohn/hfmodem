# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Morse for contacts. The identification keyer has its own speed limit."""
from __future__ import annotations

from collections import deque
import math

import numpy as np

from . import cwid
from .regulatory import NotPermitted, centred

PROSIGNS = {'<SK>': '...-.-', '<KN>': '-.--.', '<AR>': '.-.-.', '<BT>': '-...-'}
ALPHABET = {**cwid.MORSE, '?': '..--..', '.': '.-.-.-', ',': '--..--', '=': '-...-'}
DECODE = {code: ch for ch, code in (ALPHABET | PROSIGNS).items()}
SHORTCUTS = {'*': '<SK>', '(': '<KN>', '!': '<AR>', '=': '<BT>'}
LETTERS = ''.join(ALPHABET | SHORTCUTS) + ' \n'
MIN_WPM, MAX_WPM = 10, 40
TONES = 301, 2499


def hang_seconds(value):
    if value == 'off':
        return math.inf
    seconds = float(value)
    if not 0 < seconds < math.inf:
        raise ValueError('Choose a positive hang time in seconds or off')
    return seconds


def check(wpm, tone, dial=None, cfg=None, power=None):
    if not MIN_WPM <= wpm <= MAX_WPM:
        raise ValueError('CW speed must be 10–40 WPM')
    if not TONES[0] <= tone <= TONES[1]:
        raise ValueError('CW tone must be between 301 and 2499 Hz')
    if cfg is None:
        return
    low, high = cfg.resolved_profile.get('tx_passband_hz', (0, 3000))
    if not low + cwid.BANDWIDTH_HZ / 2 <= tone <= high - cwid.BANDWIDTH_HZ / 2:
        raise ValueError(f'CW signal outside the {low}–{high} Hz transmit passband')
    if dial is not None:
        emission = centred(dial, cwid.BANDWIDTH_HZ, centre_hz=tone, technique='CW',
                           designator='150HJ2A', power_w=power or cfg.declared_power_w)
        try:
            cfg.profile.check(emission, control=cfg.control)
        except NotPermitted as error:
            raise ValueError(str(error)) from error


def envelope(code, dit, rate):
    ramp = max(1, round(min(cwid.RAMP_S, dit / 4) * rate))
    rise = .5 - .5 * np.cos(np.pi * np.arange(ramp) / ramp)
    pieces = []
    for i, element in enumerate(code):
        if i:
            pieces.append(np.zeros(round(dit * rate)))
        pulse = np.ones(round((3 if element == '-' else 1) * dit * rate))
        pulse[:ramp], pulse[-ramp:] = rise, rise[::-1]
        pieces.append(pulse)
    return np.concatenate(pieces)


class Transmitter:
    """Pull one letter at a time. Idle samples count toward the next gap."""

    def __init__(self, wpm, tone, fs, amplitude, pull):
        self.wpm, self.tone, self.fs = wpm, tone, fs
        self.amplitude, self.pull = amplitude, pull
        self.position = self.scheduled = 0
        self.end = None
        self._next = 0
        self._finishing = False
        self._pending = np.empty(0)
        self.last_mark = None

    def finish(self):
        self._finishing = True

    def render(self, n):
        start = self.position
        out = np.zeros(n, np.float32)
        while self.position < start + n:
            if not len(self._pending):
                # Leave the next character editable throughout the mandatory gap.
                self.position = min(start + n, max(self.position, self._next))
                if self.position == start + n:
                    break
                token = self.pull()
                if not token:
                    if self._finishing:
                        self.end = self.position
                    self.position = start + n
                    break
                dit = 1.2 / self.wpm
                if token.isspace():
                    if self.last_mark is not None:
                        self._next = self.last_mark + round(7 * dit * self.fs)
                    self.scheduled = max(1, self.position)
                else:
                    code = PROSIGNS.get(SHORTCUTS.get(token, token)) or ALPHABET[token]
                    self._pending = envelope(code, dit, self.fs)
                    self.scheduled = self.last_mark = self.position + len(self._pending)
                    self._next = self.last_mark + round(3 * dit * self.fs)
                continue
            at = self.position - start
            count = min(n - at, len(self._pending))
            phase = 2 * np.pi * self.tone * (self.position + np.arange(count)) / self.fs
            out[at:at + count] = self.amplitude * self._pending[:count] * np.sin(phase)
            self._pending = self._pending[count:]
            self.position += count
        return out


class Track:
    """Carrier and two adjacent noise bands, sampled at a fixed hop."""

    def __init__(self, fs, centre_hz, hop_s, band_hz, side_hz):
        self.fs = fs
        self.centre_hz = float(centre_hz)
        self.hop = int(round(hop_s * fs))
        self.box = int(round(fs / band_hz))
        self._freqs = self.centre_hz + np.array([0.0, -side_hz, side_hz])
        self._zprev = np.zeros((3, self.box), complex)
        self._n = 0
        self._tail = np.zeros(0)

    def _envelope(self, x: np.ndarray) -> np.ndarray:
        """Band power at the end of each hop, through a boxcar of 40 Hz noise bandwidth.

        A boxcar settles in exactly its own length, which is what lets a 40 ms
        element gap at 30 WPM reach the floor; a recursive filter of the same
        bandwidth rings across it.
        """
        n = self._n + np.arange(len(x))
        self._n += len(x)
        z = x * np.exp(-2j * np.pi * np.outer(self._freqs, n) / self.fs)
        z = np.concatenate([self._zprev, z], axis=1)
        self._zprev = z[:, -self.box:]
        c = np.cumsum(z, axis=1)
        ends = np.arange(self.box + self.hop - 1, z.shape[1], self.hop)
        y = (c[:, ends] - c[:, ends - self.box]) / self.box
        return 2 * np.abs(y.T) ** 2 + 1e-20


class Reader(Track):
    """Read a single carrier as soon as its gaps distinguish letters and words."""

    HOP = .005

    def __init__(self, fs, tone, wpm=20):
        super().__init__(fs, tone, self.HOP, 40, 120)
        self.unit = 1.2 / wpm
        self._widths = deque(maxlen=16)
        self._marks = []
        self._gaps = []
        self._down = False
        self._start = self._tick = 0
        self._peak = self._noise = 0.
        self._space = False
        self._change = 0

    def _learn(self, width, gap=False):
        # Fit element, letter and word intervals jointly. Dits and dahs overlap
        # at the extremes of the speed range until a second interval is heard.
        self._widths.append((width, gap))
        units = np.arange(.030, .121, .002)
        cost = .10 * np.log(units / self.unit) ** 2
        for seconds, space in self._widths:
            ratio = seconds / units
            error = np.minimum(abs(ratio - 1), abs(ratio / 3 - 1))
            if space:
                error = np.minimum(error, abs(ratio / 7 - 1))
            cost += np.minimum(error, .5) ** 2
        self.unit = float(units[cost.argmin()])

    @property
    def wpm(self):
        return round(1.2 / self.unit)

    def _letters(self):
        # A first 90–120 ms mark can be a fast dah or a slow dit. A
        # different mark also resolves the earlier gaps in the same group.
        code = ''
        for i, width in enumerate(self._marks):
            if i and self._gaps[i - 1] > 2 * self.unit:
                yield DECODE.get(code, '?')
                if self._gaps[i - 1] > 5 * self.unit:
                    yield ' '
                code = ''
            code += '-' if width > 2 * self.unit else '.'
        yield DECODE.get(code, '?')
        self._marks.clear()
        self._gaps.clear()

    def feed(self, samples, squelch=.8):
        x = np.concatenate([self._tail, samples])
        whole = len(x) // self.hop * self.hop
        self._tail = x[whole:]
        out = []
        for power, low, high in self._envelope(x[:whole]):
            self._tick += 1
            noise = (low + high) / 2
            self._noise += max(.04, 1 / self._tick) * (noise - self._noise)
            self._peak = max(power, self._peak * .99)
            # Half the carrier amplitude locates a shaped edge. The side
            # bands set a second threshold when the carrier disappears.
            listening = not self._down and (self._tick - self._start) * self.HOP > 1
            floor = self._noise * 10 ** (squelch + (.18 if listening else 0))
            threshold = max(self._peak * .24, floor, 1e-16)
            down = power > threshold * (.7 if self._down else 1.2)
            elapsed = (self._tick - self._start) * self.HOP
            self._change = self._change + 1 if down != self._down else 0
            if self._change >= (2 if self.unit < .05 else 3):
                self._change = 0
                self._down, self._start = down, self._tick
                if down:
                    if elapsed > .9:
                        self._widths.clear()
                    elif self._widths:
                        self._learn(elapsed - cwid.RAMP_S, gap=True)
                    if self._marks:
                        self._gaps.append(elapsed - cwid.RAMP_S)
                elif (.015 if self.unit < .05 else .020) <= elapsed <= .48:
                    # Raised edges shorten a mark by about one ramp.
                    self._learn(elapsed + cwid.RAMP_S)
                    self._marks.append(elapsed + cwid.RAMP_S)
                else:
                    self._marks.clear()
                    self._gaps.clear()
                elapsed = 0
            if not self._down and not self._change:
                if self._marks and elapsed >= 2 * self.unit:
                    if (len(self._widths) < 6 and elapsed < .25
                            and all(.08 <= w <= .13 for w in self._marks)):
                        continue
                    out.extend(self._letters())
                    self._space = True
                if self._space and elapsed >= 5 * self.unit:
                    out.append(' ')
                    self._space = False
        return ''.join(out)
