# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The audio IO callback as a native function, and what Python sees of it.

A host that finds its IO cycle over budget skips the cycle. At 128 frames
CoreAudio's budget is 3.35 ms, and a Python callback spends it waiting for the
interpreter: the client IO ran 2.8-15.8 ms on 0.1 ms of CPU, and every skipped
cycle moved the session's grid, in both directions, by what it dropped. So the
callback PortAudio is given is `_dsp.AudioIo`'s own. It fills rings and plays an
armed burst on the stream's frame counter; Python reads the blocks afterwards,
as late as it likes, with each block's stamps and entry instant as the callback
saw them. A feed is the open-ended burst: written while it plays, and done once
closed and played out. A latch silences the output for good, from the block
whose status or stamps call for it or from the next block after `mute`.

`sounddevice._StreamBase` passes a callback that is already a C pointer straight
to `Pa_OpenStream`, on every host API, so nothing here links PortAudio.
"""
from __future__ import annotations

import contextlib
import math
import threading
from collections import deque
from typing import NamedTuple

import numpy as np

from . import audio_copy, quiet, vox

try:
    from ._dsp import AudioIo
except ImportError:
    AudioIo = None

INPUT_UNDERFLOW, INPUT_OVERFLOW, OUTPUT_UNDERFLOW, OUTPUT_OVERFLOW, PRIMING_OUTPUT = 1, 2, 4, 8, 16
"""PortAudio's callback status bits."""
LATCHED = 1 << 8
"""Set on a block the latch silenced."""
NON_FINITE, BACKSTEP, MUTED = 1 << 9, 1 << 10, 1 << 11
"""Latch reasons beside the status bits."""
_STATUS = dict(input_underflow=INPUT_UNDERFLOW, input_overflow=INPUT_OVERFLOW,
               output_underflow=OUTPUT_UNDERFLOW, output_overflow=OUTPUT_OVERFLOW,
               priming_output=PRIMING_OUTPUT)


def flags(status) -> int:
    return sum(bit for name, bit in _STATUS.items() if getattr(status, name, False))


class Times(NamedTuple):
    """A block's stamps under PortAudio's names, in the order `blocks` gives them."""

    inputBufferAdcTime: float
    currentTime: float
    outputBufferDacTime: float


class Status:
    """A block's status word, read as `sounddevice.CallbackFlags` is."""

    def __init__(self, flags: int) -> None:
        self._flags = flags

    def __getattr__(self, name):
        try:
            return bool(self._flags & _STATUS[name])
        except KeyError:
            raise AttributeError(name) from None

    def __bool__(self) -> bool:
        return bool(self._flags)


class Unwired:
    """What a stream built without a card has: no frames and nowhere to arm."""

    frames = 0

    def arm(self, samples, at, generation) -> bool:
        return True

    def cancel(self, generation) -> None:
        pass


class PyFeed:
    """`AudioFeed` in Python."""

    def __init__(self, capacity: int) -> None:
        self.capacity, self.closed, self.fed = capacity, False, 0
        self._chunks: deque = deque()
        self._queued = 0
        self._lock = threading.Lock()

    @property
    def queued(self) -> int:
        return self._queued

    def write(self, samples) -> bool:
        buf = np.array(samples, np.float32).ravel()
        with self._lock:
            if self._queued + buf.size > self.capacity:
                return False
            self._chunks.append(buf)
            self._queued += buf.size
            return True

    def close(self) -> None:
        self.closed = True

    def _take(self, n: int) -> np.ndarray:
        with self._lock:
            out = []
            while n and self._chunks:
                head = self._chunks.popleft()
                if head.size > n:
                    head, rest = head[:n], head[n:]
                    self._chunks.appendleft(rest)
                out.append(head)
                n -= head.size
                self._queued -= head.size
            return np.concatenate(out) if out else np.zeros(0, np.float32)


class PyIo:
    """`AudioIo` in Python, for an install without the adapter.

    Its callback runs in the interpreter, so it waits for the interpreter: the
    capture this keeps is only as whole as the GIL lets it be.
    """

    def __init__(self, channels_in: int, channels_out: int, capacity: int) -> None:
        self.frames = 0
        self.entered = math.nan
        self.latched, self.silent_from = 0, None
        self._latch_mask, self._latch_stamps, self._last_current = 0, False, None
        self._blocks: deque = deque()
        self._armed = self._playing = None
        self._cancelled = 0
        # `arm` against a whole block, as the native callback's burst is taken.
        self._block = threading.Lock()

    def _publish(self, source, at: int, generation: int) -> bool:
        with self._block:
            if self.latched or at < self.frames:
                return False
            self._armed = source, at, generation
            return True

    def arm(self, samples, at: int, generation: int) -> bool:
        return self._publish(np.array(samples, np.float32), at, generation)

    def arm_feed(self, at: int, generation: int, capacity: int):
        feed = PyFeed(capacity)
        return feed if self._publish(feed, at, generation) else None

    def cancel(self, generation: int) -> None:
        self._cancelled = max(self._cancelled, generation)

    def latch_on(self, mask: int, stamps: bool) -> None:
        self._latch_mask, self._latch_stamps = mask, stamps

    def mute(self) -> int:
        with self._block:
            self.latched = self.latched or MUTED
            if self.silent_from is None:
                self.silent_from = self.frames
            return self.silent_from

    def _latch(self, n0, flags, stamps, input_only) -> bool:
        if not self.latched:
            reason = flags & self._latch_mask
            if self._latch_stamps:
                adc, current, dac = stamps
                now = (current, adc, current if input_only else dac)
                if not all(map(math.isfinite, now)):
                    reason |= NON_FINITE
                elif self._last_current is not None and current < self._last_current:
                    reason |= BACKSTEP
                self._last_current = current
            if not reason:
                return False
            self.latched = reason
        if self.silent_from is None:
            self.silent_from = n0
        return True

    def feed(self, n0, input, output, adc, current, dac, flags, now) -> None:
        with self._block:
            frames, sent = len(input), None
            self.entered = now
            fresh, self._armed = self._armed, None
            # Whole or not at all: one whose first frame has passed never starts.
            if fresh is not None and fresh[1] >= n0:
                self._playing = fresh
            playing = self._playing
            if output is not None:
                output.fill(0)
            if self._latch(n0, flags, (adc, current, dac), output is None):
                flags |= LATCHED
            elif output is not None and playing is not None and playing[2] > self._cancelled:
                source, at, generation = playing
                if isinstance(source, PyFeed):
                    sent, done = self._feed(source, at, generation, n0, output)
                else:
                    lo, hi = max(n0, at), min(n0 + frames, at + source.size)
                    played = source[lo - at:max(hi, lo) - at]
                    output[lo - n0:lo - n0 + played.size] = played[:, None]
                    done = n0 + frames >= at + source.size
                    if played.size or done:
                        sent = generation, lo - at, lo - n0 if played.size else 0, played, done
                if done:
                    self._playing = None
            self._blocks.append((n0, flags, (adc, current, dac), now, input[:, 0].copy(), sent))
            self.frames = n0 + frames

    @staticmethod
    def _feed(feed, at, generation, n0, output):
        frames = len(output)
        if n0 + frames <= at:
            return None, False
        first = max(0, at - n0)
        closed = feed.closed
        played = feed._take(frames - first)
        output[first:first + played.size] = played[:, None]
        source, feed.fed = feed.fed, feed.fed + played.size
        done = closed and not feed.queued
        if played.size or done or first + played.size < frames:
            return (generation, source, first, played, done), done
        return None, done

    def pop(self):
        return self._blocks.popleft() if self._blocks else None


def make(channels_in: int, channels_out: int, capacity: int):
    return (AudioIo or PyIo)(channels_in, channels_out, capacity)


def _plain(block):
    plain = block is None or (block.dtype == np.float32 and block.flags.c_contiguous)
    return block if plain else np.ascontiguousarray(block, np.float32)


def feed(io, n0, indata, outdata, times, status, now) -> None:
    """One block from a card that calls Python: the same core, entered from here."""
    out = _plain(outdata)
    io.feed(n0, _plain(indata), out, float(times.inputBufferAdcTime), float(times.currentTime),
            float(getattr(times, "outputBufferDacTime", 0.0)), flags(status), now)
    if out is not outdata:
        outdata[:] = out
    if outdata is not None:
        vox.shape(outdata)


def blocks(io):
    """Every block waiting, oldest first: (n0, flags, (adc, current, dac),
    entered, capture, sent), where `sent` is (generation, offset in the burst,
    offset in the block, samples, done) for a block the armed burst touched. A
    feed's block that ends short of the block's end and is not done ran dry."""
    while (block := io.pop()) is not None:
        *facts, capture, sent = block
        if sent is not None:
            sent = *sent[:3], np.frombuffer(sent[3], np.float32), sent[4]
        capture = np.frombuffer(capture, np.float32)
        if (copy := audio_copy.offered) is not None and copy.source is io:
            copy.block(facts[0], capture, sent)
        yield *facts, capture, sent


def open_stream(sd, io, callback, *, duplex: bool, **options):
    """A stream on `io`, and whether the host calls `io` itself.

    Where it does not (a `sounddevice` stand-in, a stream class put in place of
    sounddevice's own, a radio keyed by its sound, or no adapter) the stream gets `callback`, which is to
    `feed` each block and drain.
    """
    if duplex:
        quiet.check()
    kind = sd.Stream if duplex else sd.InputStream
    base = next((c for c in getattr(kind, "__mro__", ())[1:] if c.__name__ == "_StreamBase"), None)
    if base is None or not hasattr(io, "callback") or vox._key is not None:
        return kind(callback=callback, **options), False
    try:
        stream = base("duplex" if duplex else "input", callback=io.callback,
                      userdata=sd._ffi.cast("void *", io.userdata()), wrap_callback=None,
                      **options)
    except BaseException:
        io.release()
        raise
    audio_copy.offer(io, options.get("samplerate"))
    return stream, True


def abandon_stream(stream, io, native: bool) -> None:
    """Close the stream of a card that is gone, whatever its host says of it."""
    audio_copy.withdraw(io)
    with contextlib.suppress(Exception):
        stream.abort()
    with contextlib.suppress(Exception):
        stream.close(ignore_errors=False)
        if native:
            io.release()


def close_stream(stream, io, native: bool) -> None:
    """Stop and close `stream`.

    The host's callback holds a bare pointer into `io`, which `userdata` keeps
    alive for it. Only a stream PortAudio says it closed gives that back: one
    that would not close may be called again, so its `io` is never freed.
    """
    audio_copy.withdraw(io)
    try:
        stream.stop()
    finally:
        if native:
            stream.close(ignore_errors=False)
            io.release()
        else:
            stream.close()
