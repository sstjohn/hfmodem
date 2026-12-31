# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One over at a time. push accepts mono 16 kHz, finish drains it. Both return mono card samples."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from hfmodem.caracara import speech, text, waveform
from hfmodem.caracara.nora import waveform as nora
from hfmodem.caracara.pace import waveform as pace
from hfmodem.caracara.sender import Limiter
from hfmodem.macagua.chain import compress
from .audio import RATE, resample
from .digital_voice import _AFTER_S, _BEFORE_S, _LEVEL, _TAIL_S

EMPTY = np.empty(0, np.float32)


class Level:
    """Follow active speech over about a second. Freeze below -46 dBFS."""

    def __init__(self):
        self.gain = 1.

    def apply(self, samples):
        rms = np.sqrt(np.mean(samples ** 2))
        if rms < .005:
            return samples * self.gain
        target = np.clip(_LEVEL / rms, .1, 8.)
        seconds = .25 if target < self.gain else 1.5
        gain = target + (self.gain - target) * np.exp(-len(samples) / (speech.RATE * seconds))
        y = samples * np.linspace(self.gain, gain, len(samples), endpoint=False)
        self.gain = gain
        return y


class Digital:
    def __init__(self, sender, drive):
        self.sender = sender
        self.drive = drive
        self.analysis = speech.Analysis()
        self.states = {}
        self.pending = self.history = EMPTY
        self.peak = 0.

    def push(self, samples):
        return self._take(samples, False)

    def finish(self):
        return self._take(EMPTY, True)

    def _take(self, samples, final):
        x = self.encode(samples, final)
        if not len(x):
            return EMPTY
        # resample_poly uses ten input samples either side for integer interpolation.
        before = len(self.history)
        joined = np.concatenate((self.history, x))
        stop = len(joined) - (0 if final else 10)
        first = max(0, before - 10)
        up = RATE // waveform.RATE
        y = resample(joined, waveform.RATE, RATE)[first * up:stop * up]
        self.history = joined[-20:].copy()
        self.peak = max(self.peak, abs(y).max())
        y *= self.drive / max(self.peak, 1e-9)
        return np.pad(y, (0, round(_TAIL_S * RATE))) if final else y


class Rade(Digital):
    frame = 4 * speech.HOP

    def __init__(self, sender, drive, call):
        super().__init__(sender, drive)
        self.bits = text.encode(call, sender._code)
        self.draw = np.random.default_rng(0)
        self.limiters = Limiter(), Limiter()
        self.pending = self.draw.normal(0, 3e-5, round(_BEFORE_S * speech.RATE))

    def encode(self, samples, final):
        if final:
            samples = np.zeros(round(_AFTER_S * speech.RATE))
        self.pending = np.concatenate((self.pending, samples + self.draw.normal(0, 3e-5, len(samples))))
        count = (len(self.pending) - (0 if final else self.analysis.ahead)) // self.frame
        if count <= 0:
            return EMPTY
        end = count * self.frame
        x = self.pending[:end] if final else self.pending
        features = self.analysis.take(x, count * 4).reshape(count, speech.ROW)
        self.pending = self.pending[end:]
        values = self.sender.values(features, self.bits, self.states)
        self.bits = np.roll(self.bits, -count)
        y = waveform.modulate(values, end=final)
        for limiter in self.limiters:
            y = limiter.take(y, final)
        return y.real


class Bidirectional(Digital):
    # Each reverse GRU sees the rest of the over offline. Revisit the next
    # twelve 30 ms rows on each step, committing only four forward states.
    future = 12
    frame = 12 * speech.HOP

    def __init__(self, sender, drive):
        super().__init__(sender, drive)
        self.said = np.empty((0, speech.SHAPE + 2), np.float32)
        self.mel = np.empty((0, speech.MELS), np.float32)
        self.pauses = []

    def encode(self, samples, final):
        x = np.concatenate((self.pending, samples))
        if final:
            hops = (len(x) + 479) // 480 * 3
            x = np.pad(x, (0, (hops + 3) // 4 * 640 - len(x)))
        else:
            hops = max(0, (len(x) - self.analysis.ahead) // self.frame) * 12
            if not hops:
                self.pending = x
                return EMPTY
        if hops:
            said, mel = self.analysis.take(x, hops, mel=True)
            self.said = np.concatenate((self.said, said))
            self.mel = np.concatenate((self.mel, mel))
            end = hops * speech.HOP
            blocks = np.pad(x[:end], (0, -end % self.frame)).reshape(-1, self.frame)
            self.pauses.extend(np.mean(blocks ** 2, axis=1) < .003 ** 2)
            self.pending = x[end:]
        count = len(self.said) // 3 if final else len(self.said) // 3 - self.future
        if count <= 0 and not final:
            return EMPTY
        values = np.empty(((count + 3) // 4 * 4, self.sender.encoder.width), np.complex64)
        if count:
            for start in range(0, count, 4):
                advance = min(4, count - start)
                rows = slice(start * 3, (start + advance + self.future) * 3)
                values[start:start + advance] = self.sender.encoder.values(
                    self.said[rows], self.mel[rows], self.states, advance)
            values[count:] = 0
            self.said, self.mel = self.said[count * 3:], self.mel[count * 3:]
        n = len(values) // 4
        frames = self.frames.take(values, self.pauses[:n], final=final)
        del self.pauses[:n]
        return self.modulator.take(frames, final=final)


class Nora(Bidirectional):
    def __init__(self, sender, drive, call, grid):
        super().__init__(sender, drive)
        self.frames = nora.Frames(sender.tables, call, grid[:4] or None)
        self.modulator = nora.Modulator()


class Pace(Bidirectional):
    def __init__(self, sender, drive, call, grid):
        super().__init__(sender, drive)
        self.frames = pace.Frames(call, grid[:4] or None, closing_grid=True)
        self.modulator = pace.Modulator()


class SSB:
    """Overlap the zero-phase filters by 40 ms. Track the highest speech peak so far."""

    guard = 640

    def __init__(self, drive, compression):
        self.drive, self.compression = drive, compression
        self.peak = .2
        self.makeup = .1
        self.band = butter(6, [300, 2700], 'bandpass', fs=RATE, output='sos')
        self.pending = self.history = EMPTY

    def push(self, samples):
        self.pending = np.concatenate((self.pending, samples))
        if len(self.pending) < 2 * self.guard:
            return EMPTY
        return self._take(len(self.pending) - self.guard, False)

    def finish(self):
        return self._take(len(self.pending), True) if len(self.pending) else EMPTY

    def _take(self, count, final):
        x = np.concatenate((self.history, self.pending))
        if len(x) < 64:
            x = np.pad(x, (0, 64 - len(x)))
        y = sosfiltfilt(self.band, resample(x, speech.RATE, RATE))
        self.peak = max(self.peak, abs(y).max())
        y /= self.peak
        if self.compression == 'soft':
            y = np.tanh(1.7 * y) / np.tanh(1.7)
        elif self.compression != 'off':
            params = (-18., 3.) if self.compression == 'medium' else (-24., 4.)
            y = sosfiltfilt(self.band, compress(y, *params))
            self.makeup = max(self.makeup, abs(y).max())
            y /= self.makeup
        start = len(self.history)
        stop = start + count
        out = y[start * 3:stop * 3]
        fade = min(480, len(out) // 2)
        if not start:
            out[:fade] *= np.linspace(0, 1, fade)
        if final:
            out[-fade:] *= np.linspace(1, 0, fade)
        keep = self.guard if self.compression in ('soft', 'off') else speech.RATE // 2
        self.history = x[max(0, stop - keep):stop]
        self.pending = self.pending[count:]
        return (np.clip(out, -1, 1) * self.drive).astype(np.float32)
