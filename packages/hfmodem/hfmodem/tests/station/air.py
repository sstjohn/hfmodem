# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two sound cards on one simulated half-duplex channel, at the real sample rate."""
from collections import deque
import threading
import time

import numpy as np

from hfmodem.core.audio import Block, BurstInvalidated, ReplayAudio
from hfmodem.core.rates import CARD_RATE_HZ

BLOCK = 480
#: A live station takes its audio every 50 ms, which its receivers' queues are sized for.
TICK = 2400
#: The channel waits for a station this far behind it, and gives up waiting after `PATIENCE_S`.
BEHIND, PATIENCE_S = 24_000, 20
#: Peak of a received signal, and of the noise's one-sigma level under it.
LEVEL, NOISE = .2, .002


class Card(ReplayAudio):
    """A station's audio whose clock is the channel's: nothing the station does moves it."""

    def __init__(self):
        super().__init__(np.zeros(0, np.float32), blocksize=BLOCK)
        self._moved = threading.Condition(self._lock)
        self._taken = None
        self._closed = False
        #: Receive queues between the station and its decoders.
        self.queues = []

    def exhausted(self):
        return False

    def pump(self, blocks=1):
        with self._moved:
            before = self.samples
            self._taken = before
            self._moved.wait_for(lambda: self.samples - before >= TICK, .2)
            return (self.samples - before) // BLOCK

    def close(self):
        self._closed = True

    def behind(self):
        # The peer still needs the channel clock to finish its closing ID.
        if self._closed:
            return False
        return (self._taken is not None and self.samples - self._taken > BEHIND
                or any(q.qsize() > .75 * q.maxsize for q in self.queues))

    def wait_until(self, card_index, *, healthy=False, deadline=None, cancelled=None):
        with self._moved:
            # A deadline is met or missed on the channel's clock, which a busy machine slows.
            due = None if deadline is None else self.samples + (deadline - time.monotonic()) * CARD_RATE_HZ
            while self.samples < card_index:
                if cancelled is not None and cancelled():
                    raise BurstInvalidated('cancelled')
                if due is not None and (self.samples >= due or time.monotonic() >= deadline + PATIENCE_S):
                    raise BurstInvalidated('audio wait deadline expired')
                self._moved.wait(.02)

    def sent(self):
        """What this station puts on the channel in the next block."""
        out = np.zeros(BLOCK, np.float32)
        with self._lock:
            start, end = self.samples, self.samples + BLOCK
            if self._pending is not None:
                audio, at = self._pending
                a, b = max(start, at), min(end, at + len(audio))
                if b > a:
                    out[a - start:b - start] = audio[a - at:b - at]
            stream = self._tx_stream
            if stream is not None and end > stream.at:
                first = max(start, stream.at)
                got = stream._read(end - first)
                if len(got):
                    out[first - start:first - start + len(got)] = got
                    self._stream_output.append((first, got.copy()))
                    stream._emitted(len(got), first)
                if len(got) < end - first and not stream.closed:
                    stream.starved_at = stream.starved_at or first + len(got)
                else:
                    stream.starved_at = None
        return out

    def hear(self, samples):
        with self._moved:
            block = Block(self.samples / CARD_RATE_HZ, self.samples, samples)
            for lane in self._lanes:
                lane.push(block)
            self.samples += BLOCK
            self._moved.notify_all()


class Path:
    """One direction of an HF path: a keying lost whole now and then, or two rays that fade apart."""

    DELAY = 48                       # 1 ms between the rays
    TAPS = 127

    def __init__(self, rng, loss=0., fade_hz=0.):
        self.rng, self.loss, self.fade_hz = rng, loss, fade_hz
        self.keyed = self.losing = False
        self.keyings = self.lost = 0
        n = np.arange(self.TAPS) - self.TAPS // 2
        with np.errstate(divide='ignore', invalid='ignore'):
            hilbert = np.where(n % 2, 2 / (np.pi * n), 0) * np.hamming(self.TAPS)
        self._tap = 1j * hilbert
        self._tap[self.TAPS // 2] += 1
        self._past = np.zeros(self.TAPS - 1 + self.DELAY)
        self._gain = self._draw() if fade_hz else None

    def _draw(self):
        return self.rng.normal(0, .5, (2, 2)) @ (1, 1j)

    def __call__(self, samples):
        keyed = bool(samples.any())
        if keyed and not self.keyed:
            self.losing = self.rng.random() < self.loss
            self.keyings += 1
            self.lost += self.losing
        self.keyed = keyed
        if self.losing:
            samples = np.zeros_like(samples)
        if not self.fade_hz:
            return samples
        heard = np.concatenate((self._past, samples))
        self._past = heard[len(samples):]
        rays = np.convolve(heard, self._tap, 'valid')
        # Each ray's gain is a slow complex random walk; the two together average unit power.
        keep = np.exp(-2 * np.pi * self.fade_hz * len(samples) / CARD_RATE_HZ)
        after = keep * self._gain + np.sqrt(1 - keep ** 2) * self._draw()
        gains = np.linspace(self._gain, after, len(samples), endpoint=False)
        self._gain = after
        return (rays[self.DELAY:] * gains[:, 0] + rays[:-self.DELAY] * gains[:, 1]).real.astype(np.float32)


class Digipeater:
    """A packet digipeater: hears a frame, waits for a clear channel, and sends it again."""

    WINDOW = 4800
    #: Quiet for this long is clear. The next hop's answer needs the gap.
    CLEAR_S = .3

    def __init__(self, call):
        from hfmodem.ax25.connected import Connection
        from hfmodem.brubru.rx import Receiver
        from hfmodem.brubru.waveform import Decimator
        self.samples = self.repeated = 0
        self.engine = Connection(call, self._key, clock=lambda: self.samples / CARD_RATE_HZ)
        self.engine.repeat_enabled = True
        self._receiver, self._decimator = Receiver(), Decimator()
        self._heard, self._out, self._quiet = [], np.zeros(0, np.float32), 0

    def _key(self, frame):
        from hfmodem.brubru.tx import transmit
        self._out = np.concatenate([burst.card_audio() for burst in transmit([frame])]).astype(np.float32)
        self.repeated += 1
        return True

    def sent(self):
        out, self._out = self._out[:BLOCK], self._out[BLOCK:]
        return np.pad(out, (0, BLOCK - len(out)))

    def hear(self, samples):
        self._heard.append(np.zeros(BLOCK, np.float32) if len(self._out) else samples)
        self.samples += BLOCK
        if len(self._heard) * BLOCK < self.WINDOW:
            return
        window, self._heard = np.concatenate(self._heard), []
        self._quiet = 0 if np.sqrt(np.mean(window ** 2)) > LEVEL / 10 else self._quiet + len(window)
        _, values = self._decimator.feed(self.samples - len(window), window)
        for burst in self._receiver.feed(values):
            for frame in burst.frames:
                self.engine.on_frame(frame)
        if not len(self._out) and self._quiet >= self.CLEAR_S * CARD_RATE_HZ:
            self.engine.tick()


class Air:
    """Any two ends with `sent()` and `hear(samples)`: `BLOCK` float samples at 48 kHz, both at once.

    A `Card` belongs to a Station; a modem with audio of its own needs only the two
    methods, and may have `behind()`. `cut` takes both signals off the channel and leaves
    the noise. `path_ms` is one way, from card to card: two sound cards, two radios and
    the path between them. A busy machine slows the channel rather than losing audio.
    `loss` is the share of keyings that never arrive, `fade_hz` how fast the path fades.
    With a `relay` the ends hear only that, and it hears them both.
    """

    def __init__(self, *, path_ms=40, seed=1, loss=0., fade_hz=0., noise=NOISE, relay=None):
        self.noise, self.relay = noise, relay
        self.delay = path_ms * CARD_RATE_HZ // (1000 * BLOCK)
        self.ends, self.cut = [], False
        #: Seconds the channel has stood still for a station to catch up.
        self.waited = 0.
        self._peak = {}
        self._rng = np.random.default_rng(seed)
        self.paths = [Path(np.random.default_rng((seed, n)), loss, fade_hz) for n in range(2)]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='air', daemon=True)

    def card(self):
        card = Card()
        self.ends.append(card)
        return card

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join()

    def start(self):
        assert len(self.ends) == 2
        self._thread.start()

    def _run(self):
        due = time.monotonic()
        paths = [deque([np.zeros(BLOCK, np.float32)] * self.delay) for _ in self.ends]
        while not self._stop.is_set():
            self._wait_for_the_slowest()
            sent = [end.sent() for end in self.ends]
            for path, samples in zip(paths, sent):
                path.append(samples)
            arriving = [path.popleft() for path in paths]
            if self.relay is not None:
                relayed = self.relay.sent()
                both = sum(samples * (LEVEL / max(LEVEL, float(np.abs(samples).max()))) for samples in arriving)
                self.relay.hear(both + self._rng.normal(0, self.noise, BLOCK).astype(np.float32))
                arriving = [relayed] * 2
            for i, end in enumerate(self.ends):
                other = arriving[1 - i]
                heard = self._rng.normal(0, self.noise, BLOCK).astype(np.float32)
                peak = self._peak[i] = max(self._peak.get(i, 1e-6), float(np.abs(other).max()))
                if sent[i].any():
                    heard[:] = 0            # a transmitting radio does not receive
                elif not self.cut:
                    heard += self.paths[1 - i](other * (LEVEL / peak))
                end.hear(heard)
            due += BLOCK / CARD_RATE_HZ
            wait = due - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                due = time.monotonic()      # never hurry to make up lost time

    def _wait_for_the_slowest(self):
        since = time.monotonic()
        while (any(getattr(end, 'behind', bool)() for end in self.ends)
               and time.monotonic() - since < PATIENCE_S and not self._stop.wait(.005)):
            pass
        self.waited += time.monotonic() - since
