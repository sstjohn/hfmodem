# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""OHFD: 172 symbols of eight-tone FSK that may begin at any moment, at three speeds.

With no slot to look in, the receiver keeps the last two minutes of audio and looks every
few seconds for transmissions that have just ended. What it reads it takes out of the
audio it keeps, so that a weaker one beneath can be read then or later.

Every message ends in a check of 24 bits. The decoder takes the check as part of the code,
which reads weaker signals than testing it afterwards would. A message then stands when the
audio speaks for it, over chance, with more bits than the message has.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from itertools import permutations, product

import numpy as np
from scipy import fft
from scipy.ndimage import maximum_filter
from scipy.special import i0e

from hfmodem.core.resample import FirDecimator
from hfmodem.harrier import ldpc
from hfmodem.harrier.message import Impossible, Message
from hfmodem.harrier.ohfd_message import BITS, unpack
from hfmodem.harrier.window import RATE, Window, pieces

SYMBOLS = 172
ARRAYS_AT = np.array([0, 55, 110, 165])
SYNC_AT = (ARRAYS_AT[:, None] + np.arange(7)).ravel()
DATA_AT = np.setdiff1d(np.arange(SYMBOLS), SYNC_AT)
GRAY = np.array([0, 1, 3, 2, 6, 7, 5, 4])
_UNGRAY = np.argsort(GRAY)
#: Where each coded bit goes in the transmission.
INTERLEAVE = (np.arange(ldpc.OHFD.n) * 137 + 19) % ldpc.OHFD.n
#: The usual place in the audio, and how far the band reaches either way.
CENTRE_HZ, REACH_HZ = 2600.0, 110.0
#: The raised edges at the start and the end.
EDGE_S = 0.01


def _most_shared(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    """The most tones two arrays, or an array and a shifted self, share at any time and frequency."""
    met = Counter((i - j, x - y) for (i, x), (j, y) in product(enumerate(a), enumerate(b)))
    if a == b:
        del met[0, 0]
    return max(met.values())


def _sync_arrays(count: int, size: int = 7) -> list[tuple[int, ...]]:
    """The first Costas arrays, in order, that share no more than two tones with those before."""
    found: list[tuple[int, ...]] = []
    for tones in permutations(range(size)):
        if len(found) == count:
            break
        if all(_most_shared(tones, other) <= 2 for other in found) and _most_shared(tones, tones) == 1:
            found.append(tones)
    return found


#: The tones each speed is known by, sent four times.
COSTAS = dict(zip((30, 60, 120), _sync_arrays(3)))


def _whitening() -> np.ndarray:
    register, out = 0xACE1, []
    for _ in range(ldpc.OHFD.n):
        out.append(register & 1)
        register = register >> 1 | ((register ^ register >> 2 ^ register >> 3 ^ register >> 5) & 1) << 15
    return np.array(out, dtype=np.uint8)


WHITE = _whitening()


def crc(info: int) -> int:
    register = 0xB704CE
    for at in range(BITS - 1, -1, -1):
        register = register << 1 & 0xFFFFFF ^ (0x864CFB if (register >> 23 ^ info >> at) & 1 else 0)
    return register


def _bits(info: int) -> np.ndarray:
    message = info << 24 | crc(info)
    return np.array([int(c) for c in f"{message:0{ldpc.OHFD.k}b}"], dtype=np.uint8)


#: The codeword of a message of zeros, and the code of what the other messages differ from it by.
_ZERO = ldpc.OHFD.encode(_bits(0))
_CODE = ldpc.Linear(np.array([ldpc.OHFD.encode(_bits(1 << at)) ^ _ZERO for at in range(BITS - 1, -1, -1)]))


def symbols(info: int, seconds: int) -> np.ndarray:
    """The 172 tones that carry a 120-bit message."""
    sent = np.empty(ldpc.OHFD.n, dtype=np.int64)
    sent[INTERLEAVE] = ldpc.OHFD.encode(_bits(info)) ^ WHITE
    out = np.empty(SYMBOLS, dtype=np.int64)
    out[SYNC_AT] = COSTAS[seconds] * 4
    out[DATA_AT] = GRAY[sent.reshape(-1, 3) @ (4, 2, 1)]
    return out


#: The audio kept, which holds the longest transmission and the time between two looks.
KEPT_S = 128.0
LOOK_S = 10.0
#: The change of frequency looked for, in hertz a minute.
DRIFT = 4.0
#: How many of the 28 sync symbols' worth of power makes a candidate, and how many it must
#: have once its time, frequency and drift are refined; noise gives three and a half.
SYNC_MIN, SYNC_SURE = 6.0, 6.3
MAX_CANDIDATES = 24
PASSES = 4
#: Data symbols detected together, tried in turn: more read weaker signals, and fewer a path
#: that turns the phase from one symbol to the next.
BLOCKS = (4, 2, 1)
DEEP = 30
#: The bits of evidence asked for from the data symbols, and with those of the sync symbols,
#: which have to pay for all the places looked in. In noise and beside strong signals a wrong
#: message has not been seen to reach 125.
EVIDENCE, IN_ALL = BITS + 10, BITS + 24

_PER = 32
_HOPS = 4
#: The steps in a tone that a frequency is refined to, and how many of them either way.
_FINE, _FAR = 16, 10
_EXTRA = 6
_SMOOTH = np.hanning(25)[1:-1] / np.hanning(25).sum()


def _combined(size: int) -> tuple[np.ndarray, np.ndarray]:
    """The tones of every block of `size` symbols, and the bits each stands for."""
    values = np.arange(8 ** size)[:, None]
    return GRAY[values >> 3 * np.arange(size - 1, -1, -1) & 7], values >> np.arange(3 * size - 1, -1, -1) & 1


_COMBINED = {size: _combined(size) for size in BLOCKS}


def _log_mean(like: np.ndarray) -> np.ndarray:
    top = like.max(axis=1, keepdims=True)
    return top[:, 0] + np.log(np.exp(like - top).mean(axis=1))


@dataclass(frozen=True)
class Speed:
    """One of the three, by the seconds in its name."""
    seconds: int

    @property
    def symbol_s(self) -> float:
        return self.seconds / 187.5

    @property
    def spacing_hz(self) -> float:
        return 1 / self.symbol_s

    @property
    def duration_s(self) -> float:
        return SYMBOLS * self.symbol_s

    @cached_property
    def costas(self) -> np.ndarray:
        return np.array(COSTAS[self.seconds])

    def phase(self, tones: np.ndarray, rate: float) -> np.ndarray:
        """Turns of the waveform's phase, less its carrier, at every sample."""
        per = round(self.symbol_s * rate)
        held = np.repeat(tones, per)
        return (np.cumsum(held) - held / 2) / per

    def waveform(self, tones: np.ndarray, hz: float, rate: int) -> np.ndarray:
        """The audio of a transmission at unit amplitude, its lowest tone at `hz`."""
        phase = self.phase(tones, rate)
        out = np.cos(2 * np.pi * (phase + hz * np.arange(len(phase)) / rate))
        n = round(EDGE_S * rate)
        ramp = (1 - np.cos(np.pi * (np.arange(n) + 0.5) / n)) / 2
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
        return out

    @cached_property
    def window(self) -> Window:
        return Window(seconds=KEPT_S, lead_s=0.0, base=_PER / self.symbol_s, per=_PER)

    @cached_property
    def _drifts(self) -> np.ndarray:
        """The changes of frequency over a transmission that are looked for, in tones."""
        most = int(np.ceil(DRIFT * self.duration_s / 60 / self.spacing_hz))
        return np.arange(-most, most + 1)

    def _shares(self, spectrum: np.ndarray, low_hz: float, high_hz: float) -> list[np.ndarray]:
        """What each of eight tones has of their power, the lowest from `low_hz` up by half
        tones, every quarter symbol."""
        per = 16 * int(np.ceil((high_hz - low_hz + 8 * self.spacing_hz) / (16 * self.spacing_hz)))
        low = round(low_hz * KEPT_S)
        band = fft.ifft(spectrum[low:low + round(KEPT_S / self.symbol_s) * per])
        frames = np.lib.stride_tricks.sliding_window_view(band, per)[::per // _HOPS]
        count = round((high_hz - low_hz) / (self.spacing_hz / 2)) + 1
        power = fft.fft(frames, 2 * per, axis=1)[:, :count + 14]
        power = power.real ** 2 + power.imag ** 2
        tones = [power[:, 2 * k:2 * k + count] for k in range(8)]
        total = sum(tones)
        total = np.maximum(total, 1e-9 * max(float(total.max()), 1e-20))
        return [tone / total for tone in tones]

    def _candidates(self, spectrum: np.ndarray, low_hz: float, high_hz: float,
                    since_s: float) -> tuple[np.ndarray, ...]:
        """Start times, middle frequencies and drifts where the Costas arrays stand out, best first."""
        hop, step = self.symbol_s / _HOPS, self.spacing_hz / 2
        margin = int(self._drifts[-1])
        shares = self._shares(spectrum, low_hz - margin * step, high_hz + margin * step)
        first = max(int(since_s / hop), 0)
        count = int((KEPT_S - self.duration_s) / hop) + 1 - first
        width = shares[0].shape[1] - 2 * margin
        score = np.zeros((len(self._drifts), count, width), dtype=np.float32)
        for d, drift in enumerate(self._drifts):
            moved = np.round(2 * drift * ((SYNC_AT + 0.5) / SYMBOLS - 0.5)).astype(int)
            for at, tone, shift in zip(SYNC_AT, np.tile(self.costas, 4), moved):
                rows = slice(first + _HOPS * at, first + _HOPS * at + count)
                score[d] += shares[tone][rows, margin + shift:margin + shift + width]
        best = score.max(axis=0)
        t, f = np.nonzero((best == maximum_filter(best, (9, 3))) & (best > SYNC_MIN))
        order = np.argsort(-best[t, f])[:MAX_CANDIDATES]
        t, f = t[order], f[order]
        return (first + t) * hop, low_hz + f * step, self._drifts[score[:, t, f].argmax(axis=0)] * self.spacing_hz

    def _level(self, base: np.ndarray, start: np.ndarray, offset: np.ndarray, drift: np.ndarray,
               extra: int = 0) -> np.ndarray:
        """Each transmission with its lowest tone brought to zero and held there."""
        whole = SYMBOLS * _PER
        t = (np.arange(-extra, whole + extra) + 0.5) / whole - 0.5
        turns = (offset[:, None] * t + drift[:, None] * t ** 2 / 2) * self.duration_s
        return pieces(base, start[:, None] - extra, whole + 2 * extra)[:, 0] \
            * np.exp(-2j * np.pi * turns).astype(np.complex64)

    @cached_property
    def _templates(self) -> np.ndarray:
        """The Costas array over the frequencies an array may be off by."""
        fine = np.arange(-_FAR, _FAR + 1)[:, None] / _FINE
        turns = self.phase(self.costas, self.window.base) + fine * (np.arange(7 * _PER) + 0.5) / _PER
        return np.exp(-2j * np.pi * turns).astype(np.complex64)

    def _refine(self, base: np.ndarray, start: np.ndarray, offset: np.ndarray,
                drift: np.ndarray) -> tuple[np.ndarray, ...]:
        """The start sample, frequency and drift where the four Costas arrays correlate best."""
        level = self._level(base, start, offset, drift, _EXTRA)
        shifts = np.arange(2 * _EXTRA + 1)
        at = np.broadcast_to(ARRAYS_AT[:, None] * _PER + shifts, (len(base), 4, len(shifts)))
        got = pieces(level, at, 7 * _PER) @ self._templates.T
        got = got.real ** 2 + got.imag ** 2
        offsets, drifts = np.arange(-5, 6), np.arange(-10, 11, 2)
        middle = (ARRAYS_AT + 3.5) / SYMBOLS - 0.5
        score = sum(got[:, a][:, :, _FAR + offsets[:, None] + np.round(drifts * middle[a]).astype(int)]
                    for a in range(4))
        s, o, d = np.unravel_index(score.reshape(len(base), -1).argmax(axis=1), score.shape[1:])
        fine = self.spacing_hz / _FINE
        return start + shifts[s] - _EXTRA, offset + offsets[o] * fine, drift + drifts[d] * fine

    def _tones(self, base: np.ndarray, start: np.ndarray, offset: np.ndarray, drift: np.ndarray) -> np.ndarray:
        """The complex correlation of every symbol with each of the eight tones."""
        level = self._level(base, start, offset, drift)
        return fft.fft(level.reshape(-1, SYMBOLS, _PER), axis=2)[:, :, :8]

    def search(self, spectrum: np.ndarray, low_hz: float, high_hz: float, since_s: float) -> list[_Found]:
        """One pass: what the spectrum gives up of the transmissions that began at `since_s` or later."""
        t, hz, drift = self._candidates(spectrum, low_hz, high_hz, since_s)
        if not len(t):
            return []
        base, near = self.window.baseband(spectrum, hz)
        start, offset, drift = self._refine(base, np.round(t * self.window.base).astype(np.int64),
                                            hz - near, drift)
        tones, hz = self._tones(base, start, offset, drift), near + offset
        power = tones[:, SYNC_AT].real ** 2 + tones[:, SYNC_AT].imag ** 2
        named = power[:, np.arange(28), np.tile(self.costas, 4)]
        lean = (named / np.maximum(power.sum(axis=2), 1e-20)).sum(axis=1)
        found: list[_Found] = []
        for k in np.argsort(-lean):
            if lean[k] < SYNC_SURE:
                break
            # What lies this close to a signal is mostly its own edges until it is taken out.
            if any(abs(f.hz - hz[k]) < 8 * self.spacing_hz for f in found):
                continue
            read = self._read(_weighed(tones[k], named[k].sum(), power[k].sum()))
            if read is not None:
                found.append(_Found(self, *read, float(hz[k]), int(start[k]), float(drift[k])))
        return found

    def _read(self, tones: np.ndarray) -> tuple[int, Message] | None:
        """The message in these symbols, if the evidence for one is enough."""
        sync = _evidence(_likely(tones[SYNC_AT], 1), np.tile(self.costas, 4), 1)
        if sync < 0:
            return None
        likely = {size: _likely(tones[DATA_AT], size) for size in BLOCKS}
        for size, like in likely.items():
            word, _ = _CODE.ordered(_soft(like, size) * (1 - 2.0 * _ZERO), DEEP)
            info = int("".join(map(str, (word ^ _ZERO)[:BITS])), 2)
            sent = symbols(info, self.seconds)[DATA_AT]
            data = max(_evidence(like, sent, size) for size, like in likely.items())
            if data < EVIDENCE or data + sync < IN_ALL:
                continue
            try:
                return info, unpack(info, display=True)
            except Impossible:
                continue
        return None


SPEEDS = {seconds: Speed(seconds) for seconds in COSTAS}


@dataclass(frozen=True)
class _Found:
    speed: Speed
    info: int
    message: Message
    hz: float
    start: int
    drift: float

    @property
    def begun_s(self) -> float:
        return self.start / self.speed.window.base

    def take_out(self, spectrum: np.ndarray) -> float:
        """Subtract the signal, in place, and return its power."""
        speed = self.speed
        phase = speed.phase(symbols(self.info, speed.seconds), speed.window.base)
        t = (np.arange(len(phase)) + 0.5) / len(phase) - 0.5
        phase = phase + self.drift * t ** 2 / 2 * speed.duration_s
        return speed.window.take_out(spectrum, np.exp(2j * np.pi * phase), self.hz, self.start)


def _weighed(tones: np.ndarray, named: float, total: float) -> np.ndarray:
    """The symbols scaled for `_likely`: by the noise, as the sync symbols show it, and by
    the strength of the signal, which follows its fading as far as that shows above the noise."""
    noise = max((total - named) / (28 * 7), 1e-20)
    mean = max(named / 28 / noise - 1, 0.5)
    power = (tones.real ** 2 + tones.imag ** 2).sum(axis=1) / noise - 8
    reach = len(_SMOOTH) // 2
    around = np.convolve(np.pad(power, reach, mode="reflect"), _SMOOTH, "valid")
    chance = (_SMOOTH ** 2).sum() * (8 + 2 * mean)
    fades = max(1 - chance / max(float(around.var()), 1e-9), 0)
    strength = np.maximum(mean + fades * (around - mean), mean / 4)
    return tones * np.sqrt(strength / noise)[:, None]


def _likely(tones: np.ndarray, size: int) -> np.ndarray:
    """The log-likelihood of every combination of tones in each block of `size` symbols."""
    named, _ = _COMBINED[size]
    blocks = tones.reshape(-1, size, 8)
    total = 2 * np.abs(sum(blocks[:, k][:, named[:, k]] for k in range(size)))
    return total + np.log(i0e(total))


def _soft(like: np.ndarray, size: int) -> np.ndarray:
    """Log-likelihood ratios of the bits of the codeword."""
    like = np.exp(like - like.max(axis=1, keepdims=True))
    one = like @ _COMBINED[size][1].astype(np.float32)
    out = np.log(np.maximum(one, 1e-30) / np.maximum(like.sum(axis=1, keepdims=True) - one, 1e-30))
    return (out.ravel()[INTERLEAVE] * (1 - 2.0 * WHITE)).astype(np.float32)


def _evidence(like: np.ndarray, sent: np.ndarray, size: int) -> float:
    """How many bits the blocks speak for these tones, over tones drawn at random."""
    at = _UNGRAY[sent].reshape(-1, size) @ 8 ** np.arange(size - 1, -1, -1)
    return float((like[np.arange(len(like)), at] - _log_mean(like)).sum() / np.log(2))


@dataclass(frozen=True)
class Decode:
    """`hz` is the lowest tone halfway through, `drift_hz` its change from end to end, `begun`
    the sample the transmission began at, and `snr_db` the signal over the noise in 2500 Hz."""
    seconds: int
    message: Message
    info: int
    snr_db: float
    hz: float
    begun: int
    drift_hz: float


class Receiver:
    """Every transmission in a stream, each told within `LOOK_S` of its end."""

    def __init__(self, rate: int, *, centre_hz: float = CENTRE_HZ):
        if not 200 <= centre_hz <= 5000:
            raise ValueError("the centre is between 200 and 5000 Hz")
        self.rate = rate
        self.low_hz, self.high_hz = centre_hz - REACH_HZ, centre_hz + REACH_HZ
        self._decimator = FirDecimator(rate, RATE, cutoff=5000) if rate != RATE else None
        self._audio = np.zeros(round(KEPT_S * RATE), dtype=np.float32)
        self._fresh: list[np.ndarray] = []
        self._heard = self._waiting = 0
        self._told: list[Decode] = []

    def push(self, samples: np.ndarray) -> list[Decode]:
        if self._decimator is not None:
            samples = self._decimator.push(samples)
        out, look = [], round(LOOK_S * RATE)
        while len(samples):
            block, samples = np.split(samples, [look - self._waiting])
            self._fresh.append(block)
            self._waiting += len(block)
            if self._waiting == look:
                out += self._look()
        return out

    def flush(self) -> list[Decode]:
        """What has ended since the last look."""
        return self._look() if self._waiting else []

    def _look(self) -> list[Decode]:
        fresh = np.concatenate(self._fresh)
        self._audio = np.concatenate([self._audio, fresh])[-len(self._audio):].astype(np.float32)
        self._fresh, self._waiting = [], 0
        self._heard += len(fresh)
        spectrum = fft.rfft(self._audio)
        since = {s: KEPT_S - s.duration_s - len(fresh) / RATE - 2 * s.symbol_s for s in SPEEDS.values()}
        taken: list[tuple[_Found, float]] = []
        for _ in range(PASSES):
            found = [f for speed, s in since.items()
                     for f in speed.search(spectrum, self.low_hz, self.high_hz - 8 * speed.spacing_hz, s)]
            if not found:
                break
            taken += [(f, f.take_out(spectrum)) for f in found]
            earliest = min(f.begun_s for f in found)
            since = {s: earliest - s.duration_s for s in SPEEDS.values()}
        if not taken:
            return []
        self._audio = fft.irfft(spectrum, len(self._audio))
        return [d for f, power in taken if (d := self._decode(f, power, spectrum)) is not None]

    def _decode(self, f: _Found, power: float, spectrum: np.ndarray) -> Decode | None:
        begun = self._heard - len(self._audio) + round(f.begun_s * RATE)
        # A trace left by the first subtraction is the same transmission.
        if any(d.info == f.info and d.seconds == f.speed.seconds and abs(d.begun - begun * self.rate // RATE) < 2 * self.rate
               for d in self._told):
            return None
        held = min(self._heard, len(self._audio)) / RATE
        snr = f.speed.window.snr_db(spectrum, power, f.hz + 3.5 * f.speed.spacing_hz, 150, held)
        d = Decode(f.speed.seconds, f.message, f.info, snr, f.hz, begun * self.rate // RATE, f.drift)
        self._told = [*self._told, d][-50:]
        return d


def decode(audio: np.ndarray, rate: int, *, centre_hz: float = CENTRE_HZ) -> list[Decode]:
    """Every message heard in a recording, in the order they began."""
    receiver = Receiver(rate, centre_hz=centre_hz)
    return sorted(receiver.push(np.asarray(audio)) + receiver.flush(), key=lambda d: d.begun)
