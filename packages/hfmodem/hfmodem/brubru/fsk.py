# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""HF packet: AX.25 at 300 baud on two tones 200 Hz apart, sent and received.

A one keeps the tone and a zero changes it, so either sideband reads the same. IL2P
sends its bits as they are, the lower tone for a one, and is read both ways up.

The receiver listens on a comb of centres 25 Hz apart, each read in three ways: the
level of each tone over one bit, the same with each tone measured against its own
strength (a fade often takes one tone and spares the other), and the best path of a
continuous-phase signal through three bits. Every reading keeps its own bit clock. A
frame counts once however many of them read it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve, firwin, resample_poly

from hfmodem.ax25 import fx25, hdlc, il2p
from hfmodem.ax25.frame import parse

RATE = 9600
BAUD = 300
SPS = RATE // BAUD
CENTRE = 1500.0
SHIFT = 200.0
FORMS = ('ax25', 'fx25', 'il2p')


def line(raw: bytes, form: str = 'ax25', *, lead: int = 90) -> np.ndarray:
    """The tone of each bit, +1 for the upper, with at least `lead` bits ahead of the frame."""
    parse(raw)
    if form == 'il2p':
        return np.array([1 if bit == '0' else -1 for bit in '01' * -(-lead // 2) + il2p.encode(raw) + '01'])
    if form not in FORMS:
        raise ValueError(f'packet frames are sent as {", ".join(FORMS)}')
    body = fx25.encode(raw) if form == 'fx25' else hdlc.stuffed(raw)
    flags = hdlc.FLAG * max(1, -(-lead // 8))
    return np.array([1 if bit == '1' else -1 for bit in hdlc.nrzi(flags + body + 2 * hdlc.FLAG)])


#: Bits ahead of a frame that a receiver's clock needs, whatever the radio does.
LEAST_LEAD = 24

#: How long a tone takes to change: it trims the far skirts and costs the receiver little.
EASE = np.hanning(SPS // 2 + 2)[1:-1]


def modulate(tones: np.ndarray, centre: float = CENTRE) -> np.ndarray:
    """Continuous-phase audio of steady level, with short ramps at its ends."""
    eased = fftconvolve(np.repeat(np.asarray(tones, float), SPS), EASE / EASE.sum(), 'same')
    sound = np.cos(2 * np.pi * np.cumsum(centre + SHIFT / 2 * eased) / RATE)
    ramp = np.sin(np.linspace(0, np.pi / 2, SPS)) ** 2
    sound[:SPS] *= ramp
    sound[-SPS:] *= ramp[::-1]
    return sound


@dataclass(frozen=True)
class Decoded:
    """One frame: the 9600 Hz sample its bits begin at, and the centre it was read on."""
    ref: int
    centre: float
    frames: tuple[bytes, ...]
    form: str
    #: Whether one bit was put right on the word of the checksum.
    repaired: bool = False


@dataclass
class _Block:
    """An FX.25 or IL2P block arriving: where it begins, and the bit it is whole at."""
    start: int
    needs: int
    code: int | None = None
    reader: il2p.Reader | None = None
    #: Which tone an IL2P one is.
    one: int = 0


@dataclass
class _Stream:
    """One reading's place in the bits: where its last flag ended, and a block arriving."""
    opened: int | None = None
    flags: int = 0
    block: _Block | None = None

    @property
    def receiving(self):
        return (self.opened is not None and self.flags >= 3
                or self.block is not None and (self.block.code is not None or self.block.reader.head is not None))


#: Samples of the mixed-down signal in a bit.
FINE = 8
LOW_RATE = BAUD * FINE
OFFSETS = np.arange(-150, 151, 25)
READINGS = 3
STREAMS = READINGS * len(OFFSETS)
#: Bits either side of a bit that set its clock.
CLOCK = 20
#: The longest frame kept: 330 bytes, stuffed, or an IL2P frame of 512 with its checks.
MOST_BITS = 8 * 600
#: How many of the least certain bits a repair may try, and how weak each must be
#: beside the middle one of its frame.
TRIES, WEAK = 3, 0.35
#: Columns looked back over for a pattern: the longest is an FX.25 tag and the bit before it.
TAG_LOOK = fx25.TAG_BITS + 1
_SIGNS = {'0': -1, '1': 1}
_FLAG = np.array([_SIGNS[b] for b in hdlc.FLAG], np.float32)
_SYNC = np.array([_SIGNS[b] for b in f'{il2p.SYNC:024b}'], np.float32)
_CODES = tuple(fx25.TAGS)
_TAGS = np.array([[_SIGNS[b] for b in hdlc.bits_of(fx25.TAGS[c].to_bytes(8, 'little'))]
                  for c in _CODES], np.float32)


def _fir():
    taps = firwin(129, 420, fs=RATE)
    return taps / taps.sum()


class Receiver:
    """Audio at 9600 Hz in, frames out, about a tenth of a second after each ends."""
    STEP = 960
    TAPS = _fir()
    DOWN = RATE // LOW_RATE
    #: Bits kept from one step to the next so that every filter sees both its sides.
    BEHIND = CLOCK + 14

    def __init__(self, centre: float = CENTRE, *, repair: bool = True):
        self.centre, self.repair = centre, repair
        self.reset()

    def reset(self, start: int = 0) -> None:
        self._begin = start
        self._audio = np.zeros(len(self.TAPS) - 1)
        self._taken = 0
        self._pending = np.empty(0)
        self._low = np.zeros(2 * self.BEHIND * FINE, complex)
        #: The bit that the kept part of `_low` starts at.
        self._low_bit = -2 * self.BEHIND
        self._phase = np.zeros(STREAMS)
        #: The tones read so far, and how sure each is; the first column is bit `_first`.
        self._tones = np.zeros((STREAMS, TAG_LOOK), np.uint8)
        self._sure = np.zeros((STREAMS, TAG_LOOK), np.float32)
        self._first = -TAG_LOOK
        self._doubtful = []
        self._streams = [_Stream() for _ in range(STREAMS)]
        self._recent = deque(maxlen=32)
        self.events = deque(maxlen=64)
        self.preambles = deque(maxlen=64)

    @property
    def held(self) -> bool:
        """A frame is being received: three flags in a row and no end yet, or a block under way."""
        return any(stream.receiving for stream in self._streams)

    def feed(self, samples: np.ndarray) -> list[Decoded]:
        samples = np.asarray(samples, float)
        if samples.ndim != 1 or not np.isfinite(samples).all():
            raise ValueError('finite mono audio required')
        self._pending = np.concatenate((self._pending, samples))
        out = []
        whole = len(self._pending) // self.STEP * self.STEP
        for at in range(0, whole, self.STEP):
            out += self._step(self._pending[at:at + self.STEP])
        self._pending = self._pending[whole:]
        return out

    def finish(self) -> list[Decoded]:
        return self.feed(np.zeros(self.STEP * 4))

    def _step(self, samples):
        at = self._taken + np.arange(len(samples))
        mixed = samples * np.exp(-2j * np.pi * self.centre / RATE * at)
        whole = np.concatenate((self._audio, mixed))
        self._audio = whole[-(len(self.TAPS) - 1):]
        self._taken += len(samples)
        low = fftconvolve(whole, self.TAPS, 'valid')[::self.DOWN]
        self._low = np.concatenate((self._low, low))
        bits = len(self._low) // FINE - 2 * self.BEHIND
        tones, sure = self._read(bits)
        keep = bits * FINE
        self._low = self._low[keep:]
        self._low_bit += bits
        return self._hunt(tones, sure)

    def _read(self, count):
        """`count` bits of every reading: the tone of each, and how sure it is."""
        n = np.arange(len(self._low)) + self._low_bit * FINE
        base = self._low * np.exp(-2j * np.pi * OFFSETS[:, None] / LOW_RATE * n)
        turn = np.exp(-1j * np.pi * SHIFT / LOW_RATE * n)
        # One bit's worth of each tone about every sample.
        both = np.stack((base * turn, base * turn.conj()))
        total = np.cumsum(both, axis=-1)
        tone = np.zeros_like(both)
        tone[..., FINE // 2:-(FINE - FINE // 2)] = (total[..., FINE:] - total[..., :-FINE]) / FINE
        upper, lower = np.abs(tone)
        plain = upper - lower
        # Each tone against its own strength: the level it has when it is the one sent.
        span = 24 * FINE
        level = np.stack((upper, lower))
        sent = level > level[::-1]
        weight = uniform_filter1d(sent.astype(float), span, axis=-1) + 1e-6
        high = uniform_filter1d(level * sent, span, axis=-1) / weight
        rest = uniform_filter1d(level * ~sent, span, axis=-1) / (1 + 2e-6 - weight)
        reach = np.maximum(high - rest, 0)
        alone = reach * (level - (high + rest) / 2)
        own = (alone[0] - alone[1]) / np.maximum(np.sqrt((reach ** 2).sum(0)), 1e-30)
        # Three bits of continuous phase. Turned to the phase it has in the middle of its
        # bit, each neighbour stands off from the one between them by the half bits they
        # ran through, 60 degrees each, one way or the other.
        middle = np.exp(1j * np.pi * SHIFT / LOW_RATE * (n + 0.5))
        spun = tone * np.stack((middle, middle.conj()))[:, None]
        before, after = np.roll(spun, FINE, -1), np.roll(spun, -FINE, -1)
        half = np.exp(1j * np.pi * SHIFT / BAUD / 2)
        ways = (half, half.conj())
        three = np.stack([np.max([np.abs(spun[here] + before[a] * ways[a] * ways[here]
                                         + after[b] * (ways[here] * ways[b]).conj())
                                  for a in (0, 1) for b in (0, 1)], axis=0) for here in (0, 1)])
        three = three[0] - three[1]
        metric = np.concatenate((plain, own, three))
        return self._clocked(metric, count)

    def _clocked(self, metric, count):
        """Sample each reading where its own bit clock says the bits are whole."""
        strength = metric ** 2
        turn = np.exp(-2j * np.pi * np.arange(metric.shape[1]) / FINE)
        beat = np.add.reduceat(strength * turn, np.arange(0, metric.shape[1], FINE), axis=1)
        power = np.add.reduceat(strength, np.arange(0, metric.shape[1], FINE), axis=1)
        kernel = 2 * CLOCK + 1
        smooth = uniform_filter1d(beat.real, kernel, axis=1) + 1j * uniform_filter1d(beat.imag, kernel, axis=1)
        steady = np.abs(smooth) / np.maximum(uniform_filter1d(power, kernel, axis=1), 1e-30)
        first = self.BEHIND
        wanted = -np.angle(smooth[:, first:first + count])
        track = np.unwrap(np.concatenate((self._phase[:, None], wanted), 1), axis=1)[:, 1:]
        # A clock that has wandered a whole bit from its place is put back, while there is
        # nothing to lose by it.
        idle = steady[:, first:first + count].max(1) < 0.12
        far = np.abs(track[:, -1]) > 2 * np.pi
        limit = np.abs(track[:, -1]) > 12 * np.pi
        self._phase = np.where(idle & far | limit, np.angle(np.exp(1j * track[:, -1])), track[:, -1])
        places = (first + np.arange(count)) * FINE + track / (2 * np.pi) * FINE
        low = np.floor(places).astype(int)
        part = places - low
        rows = np.arange(STREAMS)[:, None]
        value = metric[rows, low] * (1 - part) + metric[rows, low + 1] * part
        return (value > 0).astype(np.uint8), np.abs(value)

    def _hunt(self, tones, sure):
        """Find what ends or begins in the newest bits, and take whatever is whole."""
        fresh = tones.shape[1]
        self._tones = np.concatenate((self._tones, tones), 1)
        self._sure = np.concatenate((self._sure, sure.astype(np.float32)), 1)
        spare = self._tones.shape[1] - (MOST_BITS + TAG_LOOK + fresh)
        if spare > 1000:
            self._tones, self._sure = self._tones[:, spare:], self._sure[:, spare:]
            self._first += spare
        end = self._first + self._tones.shape[1]
        recent = self._tones[:, -(fresh + TAG_LOOK):].astype(np.float32) * 2 - 1
        kept = recent[:, 1:] * recent[:, :-1]
        windows = np.lib.stride_tricks.sliding_window_view
        newest = end - fresh
        found = []
        for kind, line_bits, patterns, least in (
                ('flag', kept, _FLAG[None], 8), ('abort', kept, np.ones((1, 7), np.float32), 7),
                ('fx25', kept, _TAGS, fx25.TAG_BITS - 2 * fx25.TAG_ERRORS),
                ('il2p', recent, np.stack((_SYNC, -_SYNC)), il2p.SYNC_BITS - 2 * il2p.SYNC_ERRORS)):
            size = patterns.shape[1]
            score = windows(line_bits, size, axis=1)[:, -fresh:] @ patterns.T
            found += [(newest + int(at), int(row), kind, int(which), int(score[row, at, which]) == size)
                      for row, at, which in np.argwhere(score >= least)]
        out = []
        for at, row, kind, which, exact in sorted(found, key=lambda one: one[:2]):
            stream = self._streams[row]
            if kind == 'flag':
                self._flag(stream, row, at, out)
            elif kind == 'abort':
                stream.opened, stream.flags = None, 0
            elif stream.block is None:
                self._block(stream, at + 1, kind, which, exact)
        for row, stream in enumerate(self._streams):
            self._arrived(stream, row, end, out)
        return self._settled(out)

    def _line(self, row, start, stop):
        """Tones from bit `start` up to `stop`, as text: '1' is the upper."""
        return (self._tones[row, start - self._first:stop - self._first] + 48).tobytes().decode()

    def _kept(self, row, start, stop):
        """The bits that NRZI makes of the same tones."""
        tones = self._tones[row, start - 1 - self._first:stop - self._first]
        return ((tones[1:] == tones[:-1]) + np.uint8(48)).tobytes().decode()

    def _flag(self, stream, row, at, out):
        start, stop = stream.opened, at - 7
        if start is not None and stop - start > MOST_BITS:
            start = None
        stream.opened = at + 1
        if start is None or 0 < stop - start < hdlc.LEAST_BITS:
            stream.flags = 1
        elif stop - start <= 0:
            stream.flags += 1
            if stream.flags == 3:
                self.preambles.append(self._sample(at))
        else:
            stream.flags = 1
            bits = self._kept(row, start, stop)
            if (raw := hdlc.read(bits)) is not None:
                out.append((start, stop, row, raw, 'ax25', False))
            elif self.repair and (raw := self._repaired(row, start, stop, bits)) is not None:
                out.append((start, stop, row, raw, 'ax25', True))

    def _repaired(self, row, start, stop, bits):
        """The frame that one doubtful tone, read the other way, makes good."""
        sure = self._sure[row, start - self._first:stop - 1 - self._first]
        weakest = np.argpartition(sure, TRIES)[:TRIES]
        for place in weakest[sure[weakest] < WEAK * np.median(sure)]:
            turned = ''.join('10'[int(bit)] for bit in bits[place:place + 2])
            if (raw := hdlc.read(bits[:place] + turned + bits[place + 2:])) is not None:
                return raw
        return None

    def _block(self, stream, start, kind, which, exact):
        if kind == 'fx25':
            code = _CODES[which]
            stream.block = _Block(start, start + fx25.block_bits(code), code=code)
        else:
            stream.block = _Block(start, start + il2p.HEADER_BITS, reader=il2p.Reader(exact), one=1 - which)

    def _arrived(self, stream, row, end, out):
        while (block := stream.block) is not None and end >= block.needs:
            if block.code is not None:
                raws = fx25.decode(block.code, self._kept(row, block.start, block.needs))
                out += [(block.start, block.needs, row, raw, 'fx25', False) for raw in raws]
                stream.block = None
                return
            bits = self._line(row, block.start, block.needs)
            if not block.one:
                bits = bits.translate({48: 49, 49: 48})
            if block.reader.head is None:
                if not block.reader.header(bits) or block.reader.needs > MOST_BITS:
                    stream.block = None
                    return
                block.needs = block.start + block.reader.needs
                self.preambles.append(self._sample(block.start))
                continue
            if (raw := block.reader.frame(bits)) is not None:
                out.append((block.start, block.needs, row, raw, 'il2p', False))
            stream.block = None

    def _sample(self, bit):
        return self._begin + bit * SPS - len(self.TAPS) // 2

    def _clear(self, one):
        """How clearly its centre heard a frame, so that the nearest one is named."""
        start, stop, row, *_ = one
        return float(self._sure[row % len(OFFSETS), start - self._first:stop - self._first].mean())

    def _settled(self, found):
        """Each frame once. A repaired one waits a step for a reading that needed no repair."""
        out = []
        found.sort(key=lambda one: -self._clear(one))
        held, self._doubtful = self._doubtful, [one for one in found if one[5]]
        for start, stop, row, raw, form, repaired in [one for one in found if not one[5]] + held:
            if any(start < b and stop > a and (raw == other or repaired) for a, b, other in self._recent):
                continue
            self._recent.append((start, stop, raw))
            out.append(Decoded(self._sample(start), self.centre + float(OFFSETS[row % len(OFFSETS)]),
                               (raw,), form, repaired))
        if out:
            # The burst is read: what other readings still hope for is its tail.
            for stream in self._streams:
                stream.flags = min(stream.flags, 1)
        return out


def receive(samples: np.ndarray, rate: int = RATE, **options) -> list[Decoded]:
    samples = np.asarray(samples, float)
    if rate != RATE:
        samples = resample_poly(samples, RATE, rate)
    receiver = Receiver(**options)
    return receiver.feed(samples) + receiver.finish()
