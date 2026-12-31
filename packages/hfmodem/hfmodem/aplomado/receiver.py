# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Streaming burst receiver. Times inside the receiver are at 9,600 samples/s."""
from dataclasses import dataclass
from math import gcd
from zlib import crc32

import numpy as np
from scipy.signal import resample_poly

from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.resample import FirDecimator
from . import demod, fec
from .air import Beacon, Header, Heard
from .demod import RATE, STEP, WINDOW
from .format import GEARS, crc24, unpack
from .wave import BAUD, FRONT, UW

NARROW_CARRIERS = (600., 1150., 1500., 1700., 2250.)


class _Input:
    def __init__(self, rate):
        self.rate = rate
        self.decimator = FirDecimator(rate, RATE) if rate % RATE == 0 and rate > RATE else None
        self.delay = 6 if self.decimator else 0
        self.period = rate // gcd(rate, RATE)
        self.tail = np.empty(0)
        self.sent = 0

    def push(self, x):
        if self.decimator:
            return self.decimator.push(x)
        if self.rate == RATE:
            return x
        # Only trim whole polyphase periods. Keep both wings of the
        # interpolation filter, emitting every sample with complete support.
        x = np.concatenate((self.tail, x))
        wing = 11 * max(self.rate, RATE) // RATE + 1
        stop = max(0, (len(x)-wing)*RATE // self.rate)
        if stop <= self.sent:
            self.tail = x
            return np.empty(0)
        y = resample_poly(x, RATE, self.rate)[self.sent:stop]
        cut = max(0, (len(x)-2*wing-2) // self.period * self.period)
        self.tail = x[cut:].copy()
        self.sent = stop - cut*RATE // self.rate
        return y


class _Repeats:
    def __init__(self):
        self.saved = {}

    def payload(self, head, soft, retry):
        g = GEARS[head.gear]
        rv = 0 if head.rv == 3 else head.rv
        words = g.words(head.length)
        count = words * (288 if rv else 576)
        metrics = fec.undo(soft[:count], head.rv + 1).reshape(words, -1)
        key = head.call, head.sequence, head.gear, head.length
        versions = self.saved.pop(key, {})
        if len(self.saved) >= 16:
            del self.saved[next(iter(self.saved))]
        self.saved[key] = versions
        versions[rv] = versions.get(rv, 0.) + metrics
        if 0 not in versions:
            return None, None
        extensions = tuple(sorted(versions.keys() - {0}))
        rows = np.hstack([versions[i] for i in (0, *extensions)])
        data, ok = self._decode(head, rows, extensions)
        if not ok and not rv and g.bits >= 3:
            # Never combine two estimates of the same samples.
            alt = fec.undo(retry()[:count], head.rv + 1).reshape(words, -1)
            other, ok = self._decode(head, alt, ())
            if ok:
                data = other
        if ok:
            del self.saved[key]
            return data, None
        return None, data

    @staticmethod
    def _decode(head, rows, extensions):
        g = GEARS[head.gear]
        last = 8*(head.length + 4) - (len(rows)-1)*g.k
        rows[-1, last:g.k] = 30.
        raw = b''.join(fec.decode(g.k, row, extensions) for row in rows)
        data = raw[:head.length]
        return data, crc32(data).to_bytes(4, 'big') == raw[head.length:head.length+4]


def _ack(soft, robust):
    k = 384 if robust else 288
    llr = np.full(576, 30.)
    sent = fec.undo(soft, 0)
    llr[:96], llr[k:] = sent[:96], sent[96:]
    raw = fec.decode(k, llr)[:12]
    if raw[0] & 0xf4 == (0xa4 if robust else 0xa0) and crc24(raw[:9]) == raw[9:]:
        return raw
    return None


@dataclass
class _Candidate:
    start: float
    hz: float
    narrow: bool
    head: Header | None = None
    symbols: int = 0
    partial: Heard | None = None

    def __post_init__(self):
        self.symbols = 592 if self.narrow else FRONT[False]

    @property
    def sps(self):
        return RATE // BAUD[self.narrow]

    @property
    def end(self):
        return self.start + self.symbols * self.sps


class Receiver:
    def __init__(self, rate=48000, *, wide=(1500.,), narrow=(1500.,), monitor=False):
        self._input = _Input(rate)
        self._monitor = monitor
        self._centres = wide, narrow
        self._session = None
        self._repeats = _Repeats()
        self._missed = []
        self._pending = []
        self._early = self._hold = 0
        self._scan = [-STEP * (RATE // baud) for baud in BAUD]
        self._base = min(self._scan)
        self._stop = 0
        self._buffer = np.zeros(2*RATE)

    def resumed(self):
        """After a local transmission, keep the soft bits for repeats."""
        receiver = Receiver(self._input.rate, wide=self._centres[0], narrow=self._centres[1])
        receiver._repeats, receiver._session = self._repeats, self._session
        return receiver

    def session(self, number, hz=None):
        self._early, self._hold = self._stop, 0
        self._session = None if number is None else (number, hz)
        self._repeats = _Repeats()
        self._missed.clear()

    @property
    def carrier(self):
        return bool(self._pending) or self._stop < self._hold

    def _listen_ahead(self):
        # A full narrow search can lag a turn by 1.28 s. Hold a prefix
        # only until that search can confirm or dismiss the burst.
        sps = RATE // BAUD[True]
        while self._early + 128*sps <= self._stop:
            at = self._early - self._base
            if not self._pending and demod.narrow_prefix(self._buffer[at:at+128*sps], self._session[1]):
                self._hold = self._early + (WINDOW + 40)*sps
            self._early += 32*sps

    def _append(self, x):
        # Keep the preamble until the last block has arrived.
        keep = [pos for pos, centres in zip(self._scan, self._centres) if centres]
        keep.extend(int(c.start) - 12*c.sps for c in self._pending)
        first = max(self._base, min(keep, default=self._stop))
        if self._stop + len(x) - self._base > len(self._buffer):
            size = self._stop - first
            buf = np.empty(max(len(self._buffer), 2*(size + len(x))))
            buf[:size] = self._buffer[first-self._base:self._stop-self._base]
            self._buffer, self._base = buf, first
        i = self._stop - self._base
        self._buffer[i:i+len(x)] = x
        self._stop += len(x)

    def _search(self, narrow, centres):
        sps = RATE // BAUD[narrow]
        while self._scan[narrow] + WINDOW*sps <= self._stop:
            pos = self._scan[narrow]
            self._scan[narrow] += STEP*sps
            i = pos - self._base
            x = self._buffer[i:i+WINDOW*sps]
            for offset, hz in demod.search(x, narrow, centres):
                if offset < 4*sps or any(c.narrow == narrow and abs(c.hz-hz) < 30 and
                                         abs(c.start-pos-offset) < 64*sps for c in self._pending):
                    continue
                offset, hz = demod.refine(x, offset, narrow, hz)
                self._pending.append(_Candidate(pos + offset, hz, narrow))

    def _header(self, c, soft):
        metrics = fec.undo(soft, 0)
        head = unpack(fec.decode(144, metrics), c.narrow)
        self._missed = [(n, f, t, m) for n, f, t, m in self._missed if c.start-t < 45*RATE]
        same = [m for n, f, _, m in self._missed if n == c.narrow and abs(f-c.hz) < 10]
        if head is None and same:
            head = unpack(fec.decode(144, metrics + np.sum(same[-3:], axis=0)), c.narrow)
        if head is None:
            self._missed.append((c.narrow, c.hz, c.start, metrics))
        else:
            self._missed = [entry for entry in self._missed
                            if entry[0] != c.narrow or abs(entry[1]-c.hz) >= 10]
        return head

    def _read(self, c):
        n = c.narrow
        while self._stop >= c.end:
            first = max(self._base, int(c.start) - 12*c.sps)
            x = self._buffer[first-self._base:min(self._stop, int(c.end)+12*c.sps)-self._base]
            damaged = None
            if c.head is not None:
                g = GEARS[c.head.gear]
                v = demod.demodulate(x, c.start-first, n, c.hz, FRONT[n]-UW[n],
                                     g.data, c.head.blocks, g.bits)
                payload, damaged = self._repeats.payload(
                    c.head, v.soft, lambda: demod.retry(x, c.start-first, c.hz, c.head, v.clock))
            elif c.symbols < FRONT[n]:
                robust = c.symbols == 752
                v = demod.demodulate(x, c.start-first, n, c.hz, 256, 24,
                                     12 if robust else 8, 1 if robust else 2)
                payload = _ack(v.soft, robust)
                if payload is None:
                    c.symbols = FRONT[n] if robust else 752
                    continue
                if not self._monitor:
                    if self._session is None:
                        return None
                    number, hz = self._session
                    if int.from_bytes(payload[1:3], 'big') != number or abs(c.hz-hz) > 150:
                        return None
            else:
                data = 24 if n else 96
                v = demod.demodulate(x, c.start-first, n, c.hz, 256, data, 576//data, 1)
                c.head = self._header(c, v.soft)
                if c.head is None:
                    return None
                if not isinstance(c.head, Beacon):
                    c.symbols += c.head.blocks * (GEARS[c.head.gear].data + UW[n])
                    if self._monitor:
                        c.partial = self._heard(c, v, None, None)
                    continue
                payload = b''
            return self._heard(c, v, payload, damaged)
        return c

    def _heard(self, c, v, payload, damaged):
        scale = CARD_RATE_HZ // RATE
        start = round((c.start-self._input.delay)*scale)
        end = start + round(c.symbols*c.sps*(1+v.clock)*scale)
        return Heard(c.head, payload, damaged, v.snr, v.evm, float(c.hz), start, end, c.narrow)

    def finish(self):
        """At the end of a recording, keep checked headers of unfinished bursts."""
        partial = [c.partial for c in self._pending if c.partial is not None]
        self._pending.clear()
        return partial

    def feed(self, samples) -> list[Heard]:
        x = np.asarray(samples, dtype=float)
        if not len(x):
            return []
        self._append(self._input.push(x))
        for narrow, centres in zip((False, True), self._centres):
            if centres:
                self._search(narrow, centres)
        if self._session and self._centres[True]:
            self._listen_ahead()
        results = [self._read(c) for c in sorted(self._pending, key=lambda c: c.start)]
        self._pending = [c for c in results if isinstance(c, _Candidate)]
        return sorted((r for r in results if isinstance(r, Heard)), key=lambda r: r.end)
