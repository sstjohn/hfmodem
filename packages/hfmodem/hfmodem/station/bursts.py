# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What went out and what was heard, burst by burst, for a chat to show.

The arbiter reports each key, the modems what they read, and `BurstMeter` each
burst the channel's energy shows, read or not. Reporting appends to a bounded
queue and returns; the chat takes the reports on its own thread.
"""
from collections import deque
import time

import numpy as np

from hfmodem.core.rates import CARD_RATE_HZ


def carrying(data, otherwise='control'):
    """Source bytes in this key, before coding and padding."""
    if data:
        return dict(packet_kind='data', payload_bytes=len(data), payload=bytes(data))
    return dict(packet_kind=otherwise)


class Bursts:
    """The station's bursts as `(kind, wall time, fields)`, for one reader:

    `key` and `unkey` for each transmission, `rise` and `heard` for each burst
    on the channel, `read` for what a modem made of one, `sent` for what VARA
    says of the control it just sent.
    """

    def __init__(self, audio=None, *, tap=None):
        self._audio, self._tap = audio or tap, tap
        self._began = None
        if tap is not None:
            tap.meter = BurstMeter(self, band=tap.band)
        self._reports = deque(maxlen=1024)

    def when(self, sample):
        """Wall time at a card index."""
        return time.time() - (self._audio.sample_now() - sample) / CARD_RATE_HZ

    def put(self, kind, *, sample=None, **fields):
        # Called on the keying and decoding threads: the sample's time is the reader's to work out.
        self._reports.append((kind, time.time() if sample is None else None, sample, fields))

    def diagnostic(self, kind, details):
        """The same reports from a VARA modem that keys for itself."""
        protocol = 'ident' if details.get('identification') else 'vara'
        if kind == 'tx_start':
            self._began = time.monotonic()
            self.put('key', protocol=protocol, about=details)
        elif kind == 'tx_end' and self._began is not None:
            seconds, self._began = time.monotonic() - self._began, None
            self.put('unkey', protocol=protocol, about=details, seconds=round(seconds, 2), cut=False, unkeyed=None,
                     note={'error': 'cut short', 'dry_run': 'the transmitter is not armed', 'refused': 'not sent',
                           'unconfirmed': 'key not confirmed'}.get(details['outcome'], ''))
        elif kind == 'rx_protocol':
            self.put('read', protocol='vara', said='rx ' + details['text'])
        elif kind == 'tx_protocol':
            self.put('sent', said=details['text'])

    def take(self):
        if self._tap is not None:
            self._tap.drain()
        while True:
            try:
                kind, at, sample, fields = self._reports.popleft()
            except IndexError:
                return
            yield kind, self.when(sample) if at is None else at, fields


class Tap:
    """The meter's audio in a console without a recording worker. Capture leaves
    blocks here, bounded; the reader of the reports measures them."""

    def __init__(self, keyed, *, band=(1250, 1750)):
        self.keyed, self.band, self.meter = keyed, band, None
        self._blocks = deque(maxlen=2048)
        self._at = 0

    def push(self, block):
        self._blocks.append((block.n0, block.samples, bool(self.keyed())))

    def fault(self, card_index, cause):
        pass

    resync = flush_to = lambda self, card_index: None

    def __call__(self, frame):
        """A frame from a stream that numbers none; `gap` tells what it left out."""
        self._blocks.append((self._at, np.array(frame, np.float32), bool(self.keyed())))
        self._at += len(frame)

    def gap(self, samples):
        self._at += samples

    def sample_now(self):
        return self._at

    def recent(self, count):
        """The newest `count` samples, on a tap nothing drains."""
        blocks = [samples for _, samples, _ in self._blocks.copy()]
        return np.concatenate(blocks)[-count:] if blocks else np.zeros(0, np.float32)

    def drain(self):
        while self._blocks:
            self.meter.push(*self._blocks.popleft())


class BurstMeter:
    """Brackets every burst in the contact's passband by its energy alone.

    Runs on the recording worker. The noise floor is a low percentile of the
    last half minute between bursts, so a peer that fills the channel does not
    raise it. A burst with no end is taken for noise that rose.
    """
    FRAME = 2048
    FRAME_S = FRAME / CARD_RATE_HZ
    #: Power over the noise that opens a burst, and that keeps it open.
    OPEN, HOLD = 6., 4.
    #: Frames that open a burst, and that end one.
    OPENING, ENDING = 2, 5
    LONGEST_S = 30.
    QUANTILE, OF_MEAN = 25, .84
    #: Our own transmission's tail in the receiver.
    ECHO = CARD_RATE_HZ // 10

    def __init__(self, bursts, *, band=(1250, 1750)):
        self.bursts, self.band = bursts, band
        self._window = np.hanning(self.FRAME).astype(np.float32)
        self._floor = deque(maxlen=round(30 / self.FRAME_S))
        self._noise = None
        self._due = 0
        self._rest, self._at = np.zeros(0, np.float32), None
        self._deaf_until = 0
        self._start = self._last = None
        self._loud = 0
        self._powers = []

    def push(self, at, samples, keyed):
        if keyed:
            self._close()
            self._rest, self._at = self._rest[:0], None
            self._deaf_until = at + len(samples) + self.ECHO
            return
        skip = min(len(samples), max(0, self._deaf_until - at))
        at, samples = at + skip, samples[skip:]
        if self._at is None or at != self._at + len(self._rest):
            self._rest, self._at = self._rest[:0], at
        self._rest = np.concatenate((self._rest, samples))
        frames = len(self._rest) // self.FRAME
        if not frames:
            return
        used = frames * self.FRAME
        spectra = np.fft.rfft(self._rest[:used].reshape(frames, self.FRAME) * self._window)
        low, high = (round(hz / CARD_RATE_HZ * self.FRAME) for hz in self.band)
        powers = np.square(np.abs(spectra[:, low:high + 1])).sum(axis=1)
        for k, power in enumerate(powers):
            self._frame(self._at + k * self.FRAME, float(power))
        self._rest, self._at = self._rest[used:], self._at + used

    def _frame(self, at, power):
        if power <= 0:
            return      # Silence a gap was filled with.
        if self._noise is None or self._start is None and power <= self.OPEN * self._noise:
            self._floor.append(power)
        self._due -= 1
        if self._due <= 0 and len(self._floor) >= 12:
            self._noise, self._due = float(np.percentile(self._floor, self.QUANTILE)) / self.OF_MEAN, 12
        if self._noise is None:
            return
        if self._start is None:
            self._loud = self._loud + 1 if power > self.OPEN * self._noise else 0
            self._powers = [*self._powers, power][-self._loud:] if self._loud else []
            if self._loud >= self.OPENING:
                self._start, self._last = at - (self._loud - 1) * self.FRAME, at
                self.bursts.put('rise', sample=self._start)
            return
        if power > self.HOLD * self._noise:
            self._last = at
            self._powers.append(power)
        endless = at - self._start >= self.LONGEST_S * CARD_RATE_HZ
        if endless:
            self._floor.extend(self._powers)
            self._due = 0
        if endless or at - self._last >= self.ENDING * self.FRAME:
            self._close()

    def _close(self):
        if self._start is None:
            return
        over = max(float(np.mean(self._powers)) / self._noise - 1, .1)
        self.bursts.put('heard', sample=self._start, db=round(10 * np.log10(over)),
                        seconds=round((self._last + self.FRAME - self._start) / CARD_RATE_HZ, 2))
        self._start = self._last = None
        self._loud, self._powers = 0, []
