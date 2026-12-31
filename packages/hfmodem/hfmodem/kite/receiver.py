# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Aether HF frames out of audio.

`Receiver.feed` takes audio as it comes and gives each frame once its last
symbol is in. Every frame's CRC holds, so a false detection costs only time.
"""
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.signal import firwin, lfilter
from scipy.special import i0e, logsumexp

from . import draft
from .draft import FFT, PERIOD, PREFIX, RATE, TONE_KINDS, TONE_SYMBOL
from .fec import Soft

_HOP = TONE_SYMBOL // 4
_BINS = 4 * TONE_SYMBOL
_BIN_HZ = RATE / _BINS
_SYNC = 8
_SPACING = RATE // FFT


@dataclass(frozen=True)
class Frame:
    kind: str
    payload: bytes
    #: The first sample, at 8 kHz since the receiver began.
    start: int
    length: int
    offset_hz: float
    snr_db: float
    version: int = 0
    #: Frames of its transmission still to come, 3 for three or more; None untold.
    follows: int | None = None
    #: The air an OFDM frame is on; a tone-floor frame may be on either.
    air: int | None = None
    control: bool = field(default=False)

    @property
    def end(self):
        return self.start + self.length


class _Filter:
    """A symmetrical FIR over a stream."""

    def __init__(self, taps):
        self.taps, self.delay = taps, len(taps) // 2
        self._state = np.zeros(len(taps) - 1, complex)

    def feed(self, samples):
        if not len(samples):        # a report of lost audio brings none
            return np.zeros(0, complex)
        out, self._state = lfilter(self.taps, 1, samples, zi=self._state)
        return out


class Baseband:
    """Complex samples at 8 kHz about the passband centre."""

    def __init__(self, rate, centre=draft.AUDIO_CENTRE_HZ):
        if rate % RATE:
            raise ValueError(f'the audio rate must be a multiple of {RATE} Hz')
        self.step, self.rate, self.centre = rate // RATE, rate, centre
        # The rotation leaves the image 3 kHz down, outside every detector's bins.
        self._filter = _Filter(firwin(20 * self.step + 1, 3700, fs=rate) if self.step > 1 else np.ones(1))
        self._at = 0

    def feed(self, audio):
        when = np.arange(self._at, self._at + len(audio))
        mixed = self._filter.feed(2 * np.asarray(audio, float)
                                  * np.exp(-2j * np.pi * self.centre * (when % self.rate) / self.rate))
        self._at += len(audio)
        # Sample n of the output is n steps after the first sample in.
        return mixed[(when >= self._filter.delay) & ((when - self._filter.delay) % self.step == 0)]


def _shifted(samples, hz):
    return samples * np.exp(-2j * np.pi * hz * np.arange(len(samples)) / RATE)


# -- the tone floor

def _starts(kind):
    """The sample each sync symbol begins at, and each data slot."""
    slots = kind.slots + 3 * _SYNC
    sync = np.concatenate([np.arange(block, block + _SYNC) for block in kind.blocks])
    data = np.setdiff1d(np.arange(slots), sync)
    return sync * TONE_SYMBOL, data * TONE_SYMBOL, slots * TONE_SYMBOL


def _tone_energy(samples, starts, frequencies, length):
    """Energy at each frequency (columns) from each start, over its own noise unit."""
    pieces = samples[np.asarray(starts)[:, None] + np.arange(length)]
    return np.abs(pieces @ np.exp(-2j * np.pi * np.outer(np.arange(length), frequencies) / RATE)) ** 2 / length


class _ToneSync:
    """The tone kinds' sync blocks, found as the last of them arrives."""

    #: The offsets searched, and the hops a block spans.
    REACH = int(draft.TONE_OFFSET_HZ / _BIN_HZ)
    SPAN = 4 * (_SYNC - 1)

    def __init__(self, kinds):
        self.kinds = kinds
        self.hold = max(4 * kind.blocks[-1] for kind in kinds)
        self.offsets = np.arange(-self.REACH, self.REACH + 1)
        self._bins = (4 * np.arange(16)[:, None] - 30 + self.offsets) % _BINS
        self._patterns = sorted({kind.pattern + version for kind in kinds for version in range(kind.versions)})
        place = {pattern: at for at, pattern in enumerate(self._patterns)}
        # For the kinds whose blocks lie alike: where, each kind and version, and the columns of
        # `_block` with its own pattern and with those its middle block may name.
        self._layouts = []
        for blocks, versions in dict.fromkeys((kind.blocks, kind.versions) for kind in kinds):
            names = [(kind, version) for kind in kinds if (kind.blocks, kind.versions) == (blocks, versions)
                     for version in range(versions)]
            self._layouts.append((4 * np.array(blocks[1:]), names,
                                  [place[kind.pattern + version] for kind, version in names],
                                  np.array([[place[kind.pattern + (version + count) % versions]
                                             for count in range(versions)] for kind, version in names])))
        self._samples = np.empty(0, complex)
        # By hop: each tone's standing over the others, then each pattern's block from there.
        shape = (0, 16, len(self.offsets))
        self._ratio, self._strongest = np.empty(shape, np.float32), np.empty(shape, bool)
        self._block = np.empty((0, len(self._patterns), len(self.offsets), 2), np.float32)
        self._first = 0             # hop of row 0 of `_block`

    @property
    def receiving(self):
        # A complete first sync block can precede the last by five seconds.
        # Silence ties for strongest on every tone, with a ratio of one.
        block = self._block
        return bool(np.any((block[..., 1] == _SYNC) & (block[..., 0] >= _SYNC * draft.TONE_THRESHOLD)))

    def _energy(self, samples):
        self._samples = np.concatenate([self._samples, samples])
        hops = max(0, (len(self._samples) - TONE_SYMBOL) // _HOP + 1)
        if not hops:
            return
        pieces = np.lib.stride_tricks.sliding_window_view(self._samples, TONE_SYMBOL)[::_HOP][:hops]
        energy = np.abs(np.fft.fft(pieces, _BINS)[:, self._bins]) ** 2
        self._samples = self._samples[hops * _HOP:]
        others = (energy.sum(1, keepdims=True) - energy) / 15
        ratio = np.divide(energy, others, out=np.ones_like(energy), where=others > 0)
        self._ratio = np.concatenate([self._ratio, np.minimum(ratio, draft.TONE_CLIP).astype(np.float32)])
        self._strongest = np.concatenate([self._strongest, energy == energy.max(1, keepdims=True)])

    def feed(self, samples):
        """(statistic, kind, version, start, offset) of every likely frame now whole, best first."""
        self._energy(samples)
        count = len(self._ratio) - self.SPAN
        if count <= 0:
            return []
        rows = np.arange(count)[:, None] + 4 * np.arange(_SYNC)
        block = np.empty((count, *self._block.shape[1:]), np.float32)
        for at, pattern in enumerate(draft.PATTERNS[self._patterns]):
            block[:, at, :, 0] = self._ratio[rows, pattern].sum(1)
            block[:, at, :, 1] = self._strongest[rows, pattern].sum(1)
        self._ratio, self._strongest = self._ratio[count:], self._strongest[count:]
        known = len(self._block)
        self._block = np.concatenate([self._block, block])
        found = []
        for (middle, last), names, own, turned in self._layouts:
            # The starts whose last block is among the new rows.
            fresh = np.arange(max(0, known - last), len(self._block) - last)
            for starts in np.split(fresh, range(256, len(fresh), 256)):
                before, after = self._block[starts][:, own], self._block[starts + last][:, own]
                middles = self._block[starts + middle][:, turned]
                best = middles[..., 0].argmax(2, keepdims=True)
                named = np.take_along_axis(middles, best[..., None], 2)[:, :, 0]
                total = (before[..., 0] + after[..., 0] + named[..., 0]) / 24
                good = total >= draft.TONE_THRESHOLD
                if not good.any():
                    continue
                hits = np.stack([before[..., 1], after[..., 1], named[..., 1]])
                good &= (hits.sum(0) >= draft.TONE_HITS) & (np.sort(hits, 0)[1] >= draft.TONE_SECOND_BLOCK_HITS)
                for which, row, bin_ in zip(*np.nonzero(good.swapaxes(0, 1))):
                    found.append((float(total[row, which, bin_]), *names[which],
                                  (self._first + int(starts[row])) * _HOP, float(self.offsets[bin_] * _BIN_HZ)))
        extra = max(0, len(self._block) - self.hold)
        self._block, self._first = self._block[extra:], self._first + extra
        return sorted(found, key=lambda one: -one[0])


def _refine(samples, kind, version, start, offset):
    """The start to a sample or two and the offset to a fraction of a hertz."""
    sync, _, length = _starts(kind)
    pattern = draft.PATTERNS[kind.pattern + version]
    # The middle block may name another version, so only the outer two serve.
    outer = np.r_[0:_SYNC, 2 * _SYNC:3 * _SYNC]
    tones = (np.tile(pattern, 2) - 7.5) * 25
    turns = np.exp(-2j * np.pi * np.outer(tones, np.arange(TONE_SYMBOL)) / RATE)

    def energy(at, hz):
        begins = sync[outer] + at
        if begins[0] < 0 or begins[-1] + TONE_SYMBOL > len(samples):
            return -1.
        pieces = samples[begins[:, None] + np.arange(TONE_SYMBOL)] * turns
        return float((np.abs(pieces @ np.exp(-2j * np.pi * hz * np.arange(TONE_SYMBOL) / RATE)) ** 2).sum())
    for time_step, hz_step in ((40, 3.), (20, 1.5), (10, .8), (5, .4), (2, .2), (1, .1)):
        for _ in range(4):
            near = [(energy(start + dt * time_step, offset + df * hz_step), dt, df)
                    for dt in (-1, 0, 1) for df in (-1, 0, 1)]
            _, dt, df = max(near, key=lambda one: (one[0], one[1:] == (0, 0)))
            if not dt and not df:
                break
            start, offset = start + dt * time_step, offset + df * hz_step
    return start, offset


def _count(energy, kind, version):
    """How many frames follow, by the pattern in the middle block."""
    strongest = energy.argmax(1)[_SYNC:2 * _SYNC]
    hits = [int((strongest == draft.PATTERNS[kind.pattern + (version + count) % 4]).sum()) for count in range(4)]
    order = sorted(hits)
    if order[-1] >= draft.COUNT_HITS and order[-1] - order[-2] >= draft.COUNT_LEAD:
        return hits.index(order[-1])
    return None


def _tone_soft(samples, kind, version, start, offset):
    """The data's likelihoods, the SNR and the count."""
    sync, data, _ = _starts(kind)
    own = _shifted(samples, offset)
    energy = _tone_energy(own, start + sync, (np.arange(16) - 7.5) * 25, TONE_SYMBOL)
    follows = _count(energy, kind, version) if kind.versions > 1 else None
    pattern = np.tile(draft.PATTERNS[kind.pattern + version], 3)
    if follows:
        pattern[_SYNC:2 * _SYNC] = draft.PATTERNS[kind.pattern + (version + follows) % 4]
    signal = energy[np.arange(24), pattern]
    away = np.abs(np.arange(16) - pattern[:, None]) >= 3
    noise = np.median(energy[away]) / np.log(2)
    noise = max(noise, 1e-4 * signal.mean(), 1e-30)
    level = np.maximum(signal.reshape(3, _SYNC).mean(1) - noise, noise * .1)
    # What one tone's steady power gives a symbol, by the time it is sent.
    middles = sync.reshape(3, _SYNC).mean(1)
    length = TONE_SYMBOL // kind.split
    begins = (data[:, None] + np.arange(kind.split) * length).ravel()
    power = np.exp(np.interp(begins, middles, np.log(level))) * length / TONE_SYMBOL
    spacing = 25 * kind.split
    heard = _tone_energy(own, start + begins, (np.arange(kind.tones) - (kind.tones - 1) / 2) * spacing, length)
    # A short symbol's glides spill into its neighbours, a noise of their own.
    floor = noise + power * (.02 if kind.split > 1 else .002)
    argument = 2 * np.sqrt(power[:, None] * heard) / floor[:, None]
    metric = np.log(i0e(argument)) + argument
    labels = np.arange(kind.tones) ^ (np.arange(kind.tones) >> 1)
    llr = np.empty((len(heard), kind.bits))
    for bit in range(kind.bits):
        one = (labels >> (kind.bits - 1 - bit)) & 1 == 1
        llr[:, bit] = logsumexp(metric[:, ~one], 1) - logsumexp(metric[:, one], 1)
    snr = 10 * np.log10(level.mean() / TONE_SYMBOL / noise * RATE / draft.SNR_BANDWIDTH_HZ) - draft.TONE_LEVEL_DB
    return np.clip(llr, -40, 40).ravel(), snr, follows


# -- OFDM

class _Grid:
    """One air's carriers, and which of them carry what."""

    def __init__(self, air):
        self.air = air
        self.index = np.arange(air.carriers) - air.carriers // 2
        # Twelve carriers sit from -240 to 200 Hz, as the published waveform has them.
        self.hz = self.index * _SPACING
        self.pilot = np.array([c for c in range(air.carriers) if c % draft.PILOT_EVERY == 0 or c == air.carriers - 1])
        self.data = np.setdiff1d(np.arange(air.carriers), self.pilot)
        self.preambles = {}
        when = np.tile(np.arange(-PREFIX, FFT), draft.PREAMBLE_SYMBOLS)
        for control, signs in ((False, air.data_preamble), (True, air.control_preamble)):
            wave = np.exp(2j * np.pi * np.outer(when, self.hz[::2]) / RATE) @ signs
            self.preambles[control] = wave / np.linalg.norm(wave)


_GRIDS = {width: _Grid(air) for width, air in draft.AIRS.items()}


class _OfdmSync:
    """One air's preambles, found as each ends."""

    SPAN = PERIOD * draft.PREAMBLE_SYMBOLS
    POINTS = 2048
    REACH_HZ = 250

    def __init__(self, grid):
        self.grid = grid
        self._samples = np.zeros(0, complex)
        self._first = 0
        size = self.POINTS
        self._shifts = np.arange(-round(self.REACH_HZ * size / RATE), round(self.REACH_HZ * size / RATE) + 1, 2)
        self._waves = {control: np.fft.fft(wave, size).conj() for control, wave in grid.preambles.items()}
        self._turns = (np.arange(size) + self._shifts[:, None]) % size
        self._loudest = 0.

    def feed(self, samples, last=False):
        """(statistic, control, start, offset) of every preamble, by whole blocks of `POINTS`.

        The shortest frame is longer than a block, so none is found too late to read."""
        self._samples = np.concatenate([self._samples, samples])
        found = []
        while (count := min(self.POINTS, len(self._samples)) - self.SPAN + 1) > (0 if last else self.POINTS - self.SPAN):
            found += self._look(self._samples[:self.SPAN + count - 1], count)
            self._samples = self._samples[count:]
            self._first += count
        return found

    def _look(self, samples, count):
        energy = np.concatenate([[0], np.cumsum(np.abs(samples) ** 2)])
        energy = energy[self.SPAN:] - energy[:-self.SPAN]
        self._loudest = max(self._loudest * .99, float(energy.max()))
        energy = np.sqrt(np.maximum(energy, 1e-6 * self._loudest + 1e-30))
        spectrum = np.fft.fft(samples, self.POINTS)[self._turns]
        found = []
        for control, wave in self._waves.items():
            peaks = np.abs(np.fft.ifft(spectrum * wave)[:, :count]) / energy
            best, where = peaks.max(0), peaks.argmax(0)
            while best.max(initial=0) >= self.grid.air.threshold:
                at = int(best.argmax())
                offset = self._shifts[where[at]] * RATE / self.POINTS
                found.append((float(best[at]), control, self._first + at, float(offset)))
                best[max(0, at - self.SPAN):at + self.SPAN] = 0
        return found


def _symbols(samples, grid, start, offset, count):
    """Each symbol's carriers, from a window that opens a little inside the prefix."""
    early = 8
    own = _shifted(samples[start:start + PERIOD * count], offset)
    begins = np.arange(count) * PERIOD + PREFIX - early
    carriers = np.exp(-2j * np.pi * np.outer(np.arange(-early, FFT - early), grid.hz) / RATE) / FFT
    return own[begins[:, None] + np.arange(FFT)] @ carriers


def _channel(symbols, grid):
    """The gain of every carrier in every data symbol, from the comb pilots."""
    pilots = symbols[:, grid.pilot] / grid.air.pilots[grid.pilot]
    # A late window turns the carriers; taken out, what is left interpolates.
    step = np.diff(grid.pilot)
    even = step == draft.PILOT_EVERY
    turn = np.angle((pilots[:, 1:] * pilots[:, :-1].conj())[:, even].sum()) / draft.PILOT_EVERY
    pilots = pilots * np.exp(-1j * turn * grid.pilot)
    smooth = pilots.copy()
    smooth[1:-1] = (pilots[:-2] + pilots[1:-1] + pilots[2:]) / 3
    smooth[0], smooth[-1] = (pilots[0] + pilots[1]) / 2, (pilots[-1] + pilots[-2]) / 2
    noise = np.mean(np.abs(pilots[1:-1] - smooth[1:-1]) ** 2, 1) * 1.5
    noise = np.concatenate([noise[:1], noise, noise[-1:]])
    everywhere = np.arange(grid.air.carriers)
    gain = np.array([np.interp(everywhere, grid.pilot, row.real) + 1j * np.interp(everywhere, grid.pilot, row.imag)
                     for row in smooth])
    return gain * np.exp(1j * turn * everywhere), np.maximum(noise, np.mean(noise) * .3 + 1e-30)


def _residual(symbols, grid):
    """The offset left, from how far the pilots turn from symbol to symbol."""
    pilots = symbols[:, grid.pilot]
    return float(np.angle((pilots[1:] * pilots[:-1].conj()).sum()) / (2 * np.pi * PERIOD / RATE))


def _ofdm_frame(samples, grid, control, start, offset):
    """Its codeword's likelihoods and everything else about it, or None."""
    air = grid.air
    count = draft.SHORT if control else draft.LONG
    length = PERIOD * (draft.PREAMBLE_SYMBOLS + count)
    if start < 0 or start + length > len(samples):
        return None
    # The two preamble symbols are alike, so their turn is the offset's.
    both = _symbols(samples, grid, start, offset, 2)[:, ::2]
    offset += float(np.angle((both[1] * both[0].conj()).sum()) / (2 * np.pi * PERIOD / RATE))
    for _ in range(2):
        symbols = _symbols(samples, grid, start, offset, 2 + count)[2:]
        offset += _residual(symbols, grid)
    gain, noise = _channel(symbols, grid)
    full = np.arange(0, count, draft.FULL_PILOT_EVERY)
    rest = np.setdiff1d(np.arange(count), full)
    weight = gain.conj() / noise[:, None]
    follows, version, kind = None, 0, air.control
    if not control:
        chips = (symbols * weight)[full][:, grid.data].ravel()
        scores = {name: complex(row @ chips) for name, row in air.chips.items()}
        named = max(scores, key=lambda name: abs(scores[name]))
        if abs(scores[named]) < .4 * np.abs(chips).sum():
            return None
        follows = round(np.angle(scores[named]) / (np.pi / 2)) % 4
        kind, version = air.modes[named[0]], named[1]
    heard, gain = symbols[rest][:, grid.data], gain[rest][:, grid.data]
    points = draft.CONSTELLATIONS[kind.bits]
    distance = -(np.abs(heard[..., None] - gain[..., None] * points) ** 2) / noise[rest][:, None, None]
    labels = np.arange(len(points))
    llr = np.empty((*heard.shape, kind.bits))
    for bit in range(kind.bits):
        one = (labels >> (kind.bits - 1 - bit)) & 1 == 1
        llr[..., bit] = logsumexp(distance[..., ~one], -1) - logsumexp(distance[..., one], -1)
    power = np.mean(np.abs(gain) ** 2) * air.carriers
    snr = 10 * np.log10(power / (noise.mean() * draft.SNR_BANDWIDTH_HZ / _SPACING))
    return (Soft(kind).add(np.clip(llr, -40, 40).ravel(), version),
            Frame(kind.name, b'', start, length, offset, float(snr), version, follows, air.width, control))


class _Tail:
    """The last `keep` samples of a stream, by their numbers in it."""

    def __init__(self, keep, first=0):
        self.keep, self.first, self.samples = keep, first, np.empty(0, complex)

    @property
    def end(self):
        return self.first + len(self.samples)

    def add(self, samples):
        self.samples = np.concatenate([self.samples, samples])
        extra = max(0, len(self.samples) - self.keep - len(samples))
        self.samples, self.first = self.samples[extra:], self.first + extra


class _Combiner:
    """Copies that did not decode alone, each tried with the next of its kind.

    Nothing says which codeword an unread copy is of; the CRC tells when two are
    of the same one."""

    COPIES = 4
    AGE = 60 * RATE

    def __init__(self):
        self._kept = []

    def read(self, soft, frame):
        payload = soft.payload_bytes()
        if payload is not None:
            return replace(frame, payload=payload)
        if frame.control:
            return None
        self._kept = [one for one in self._kept if one[1].start > frame.start - self.AGE]
        for one in reversed(self._kept):
            if soft.kind is one[0].kind and (payload := soft.plus(one[0]).payload_bytes()) is not None:
                self._kept.remove(one)
                # A count is believed only from a copy that decoded alone.
                return replace(frame, payload=payload, follows=None)
        self._kept = [*self._kept, (soft, frame)][-self.COPIES:]
        return None


class Receiver:
    """Both airs, or those named, over a stream of audio."""

    #: The longest frame and the detectors' margins.
    KEEP = _starts(TONE_KINDS[1])[2] + 4 * PERIOD
    #: Tone detections read in one feed; a frame gives a few and noise hardly any.
    TRIES = 8
    #: Hops of audio past a tone frame's apparent end before it is read.
    RIPE = 3

    def __init__(self, rate, *, airs=tuple(draft.AIRS), centre=draft.AUDIO_CENTRE_HZ, extra_tones=()):
        self._rate, self._widths, self._centre = rate, airs, centre
        self._baseband = Baseband(rate, centre)
        self._heard = _Tail(self.KEEP)
        self._extra_tones = extra_tones
        self._tones = _ToneSync(tuple(kind for kind in TONE_KINDS
                                      if kind.air is None or kind.air in airs or kind in extra_tones))
        self._airs = []
        for width in airs:
            band = _Filter(firwin(129, width / 2 + 300, fs=RATE))
            self._airs.append((_GRIDS[width], band, _Tail(self.KEEP, -band.delay), _OfdmSync(_GRIDS[width]), []))
        self._combiner = _Combiner()
        self._waiting, self._told, self._spoilt = [], [], []

    @property
    def receiving(self):
        return bool(self._waiting or any(waiting for *_, waiting in self._airs) or self._tones.receiving)

    def feed(self, audio):
        """More audio, as floats; the frames that ended in it."""
        return self.take(self._baseband.feed(audio))

    def resumed(self, skipped):
        """A receiver for the audio after `skipped` samples at 8 kHz since this one's first, with its unread copies."""
        fresh = Receiver(self._rate, airs=self._widths, centre=self._centre, extra_tones=self._extra_tones)
        fresh._combiner._kept = [(soft, replace(frame, start=frame.start - skipped)) for soft, frame in self._combiner._kept]
        return fresh

    def flush(self):
        """The frames in what the filters still hold, once the audio is over."""
        return self.take(np.zeros(PERIOD, complex), last=True)

    def take(self, samples, last=False):
        """More of the passband as complex samples at 8 kHz."""
        if not len(samples):
            return []
        self._heard.add(samples)
        frames = self._tone_frames(self._tones.feed(samples))
        for grid, band, heard, sync, waiting in self._airs:
            limited = band.feed(samples)
            heard.add(limited)
            waiting += [(start - band.delay, control, offset) for _, control, start, offset in sync.feed(limited, last)]
            frames += self._ofdm_frames(grid, heard, waiting)
        self._told = [one for one in self._told if one.end > self._heard.first]
        self._spoilt = [one for one in self._spoilt if one[2] > self._heard.first]
        return sorted(frames, key=lambda frame: frame.end)

    def _tell(self, soft, frame):
        frame = self._combiner.read(soft, frame)
        if frame is None:
            return []
        self._told.append(frame)
        return [frame]

    def _tone_frames(self, candidates):
        # A frame's start shows best a hop or two after it first shows at all.
        self._waiting += candidates
        ends = [start + _starts(kind)[2] for _, kind, _, start, _ in self._waiting]
        ripe = [end for end in ends if end + self.RIPE * _HOP <= self._heard.end]
        if not ripe:
            return []
        last = max(ripe) + (self.RIPE - 1) * _HOP
        candidates = sorted((one for one, end in zip(self._waiting, ends) if end <= last), key=lambda one: -one[0])
        self._waiting = [one for one, end in zip(self._waiting, ends) if end > last]
        frames, tries = [], self.TRIES
        for _, kind, version, start, offset in candidates:
            length = _starts(kind)[2]
            if any(frame.kind in _TONE_NAMES and start < frame.end - TONE_SYMBOL
                   and frame.start < start + length - TONE_SYMBOL and abs(offset - frame.offset_hz) < 400
                   for frame in self._told):
                continue
            # One frame's candidates lie round its start; the best has been tried.
            if any(kind is other and version == turned and abs(start - at) <= 2 * _HOP and abs(offset - hz) < 15
                   for other, turned, at, hz in self._spoilt):
                continue
            if tries <= 0:
                break
            tries -= 1
            self._spoilt.append((kind, version, start, offset))
            samples, first = self._heard.samples, self._heard.first
            at, hz = _refine(samples, kind, version, start - first, offset)
            if at < 0 or at + length > len(samples):
                continue
            llr, snr, follows = _tone_soft(samples, kind, version, at, hz)
            frames += self._tell(Soft(kind).add(llr, version), Frame(
                kind.name, b'', at + first, length, hz, float(snr), version, follows, kind.air, kind.versions == 1))
        return frames

    def _ofdm_frames(self, grid, heard, waiting):
        frames = []
        for one in sorted(waiting):
            start, control, offset = one
            length = PERIOD * (draft.PREAMBLE_SYMBOLS + (draft.SHORT if control else draft.LONG))
            if start + length > heard.end:
                continue
            waiting.remove(one)
            if any(frame.air == grid.air.width and frame.kind not in _TONE_NAMES and start < frame.end - PERIOD
                   and frame.start < start + length for frame in self._told):
                continue
            read = _ofdm_frame(heard.samples, grid, control, start - heard.first, offset)
            if read is not None:
                soft, frame = read
                frames += self._tell(soft, replace(frame, start=start))
        return frames


_TONE_NAMES = {kind.name for kind in TONE_KINDS}
