# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""RTTY stations on one in-process channel and one sample clock, with no device.

Each `Card` is what a `qso.Session` sees of a sound card: it hears every other
station's transmit stream, never its own, and the clock moves only when `Air.step`
renders the next block. `Air.burst` adds wideband noise at one receiver, strong
enough in the RTTY bandwidth to damage what it covers.
"""
from __future__ import annotations

import numpy as np

from hfmodem.core.audio import CARD_RATE_HZ, Block, TxStream

BLOCK = 480


class Card:
    timestamp_limitation = None
    failure = None

    def __init__(self):
        self._lanes = []
        self.samples = 0
        self._tx = None
        self.keyed: list[tuple[int, int]] = []

    def subscribe(self, lane, *, removable=False):
        self._lanes.append(lane)
        return lane

    def sample_now(self):
        return float(self.samples)

    cut_now = sample_now

    def fault(self):
        return None

    def callback_age(self):
        return 0.0

    def breathe(self):
        pass

    def arm_stream(self, at, capacity):
        self._tx = TxStream(max(at, self.samples), capacity)
        return self._tx

    def finish_burst(self):
        stream, self._tx = self._tx, None
        if stream is None:
            return self.samples
        stream.close()
        self.keyed.append((stream.at, stream.end))
        for lane in self._lanes:
            lane.flush_to(stream.end)
        return stream.end

    def _emit(self, n):
        out = np.zeros(n, np.float32)
        stream = self._tx
        if stream is not None and stream.at < self.samples + n:
            start = max(self.samples, stream.at)
            got = stream._read(self.samples + n - start)
            out[start - self.samples:start - self.samples + len(got)] = got
            if len(got):
                stream._emitted(len(got), start)
        return out

    def _hear(self, samples):
        block = Block(self.samples / CARD_RATE_HZ, self.samples, samples)
        for lane in self._lanes:
            lane.push(block)
        self.samples += len(samples)


class Air:
    def __init__(self, *, seed=0):
        self.cards: list[Card] = []
        self.rng = np.random.default_rng(seed)
        self._bursts: list[tuple[Card, int, float]] = []

    def card(self):
        card = Card()
        card.samples = self.cards[0].samples if self.cards else 0
        self.cards.append(card)
        return card

    @property
    def samples(self):
        return self.cards[0].samples

    @property
    def now(self):
        return self.samples / CARD_RATE_HZ

    def burst(self, card, seconds, level=20.0):
        self._bursts.append((card, self.samples + round(seconds * CARD_RATE_HZ), level))

    def step(self, n=BLOCK):
        out = [card._emit(n) for card in self.cards]
        total = np.sum(out, axis=0)
        self._bursts = [b for b in self._bursts if b[1] > self.samples]
        for card, sent in zip(self.cards, out):
            heard = total - sent
            for target, until, level in self._bursts:
                if target is card:
                    span = min(n, until - self.samples)
                    heard[:span] += level * self.rng.standard_normal(span).astype(np.float32)
            card._hear(heard)


class Keyer:
    """A keying line that always confirms."""

    def __init__(self):
        self.up = False

    def key(self, on, note=''):
        self.up = on
        return True


def station(air, call, root):
    """A `qso.Session` on its own card of `air`, recording off, logging under `root`."""
    from hfmodem.core.recording_policy import ResolvedRecording
    from hfmodem.lanner import qso
    from hfmodem.station.qsolog import QsoLog
    root.mkdir(parents=True, exist_ok=True)
    out = (root / 'events.log').open('a', buffering=1)
    session = qso.Session(air.card(), Keyer(), QsoLog(root / 'log.adi', call), mycall=call,
                          directory=root, out=out, shout=lambda line: None,
                          recording_selection=ResolvedRecording('off', 'explicit'))
    session.events_log = out
    return session


def retire(session):
    session.close()
    session.finish()
    session.events_log.close()
