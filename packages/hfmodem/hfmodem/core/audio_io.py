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
saw them.

`sounddevice._StreamBase` passes a callback that is already a C pointer straight
to `Pa_OpenStream`, on every host API, so nothing here links PortAudio.
"""
from __future__ import annotations

import threading
from collections import deque

import numpy as np

try:
    from ._dsp import AudioIo
except ImportError:
    AudioIo = None

INPUT_UNDERFLOW, INPUT_OVERFLOW, OUTPUT_UNDERFLOW, PRIMING_OUTPUT = 1, 2, 4, 16
"""PortAudio's callback status bits."""


def flags(status) -> int:
    return (bool(status.input_underflow) * INPUT_UNDERFLOW
            | bool(status.input_overflow) * INPUT_OVERFLOW
            | bool(status.output_underflow) * OUTPUT_UNDERFLOW
            | bool(getattr(status, "priming_output", False)) * PRIMING_OUTPUT)


class Unwired:
    """What a stream built without a card has: no frames and nowhere to arm."""

    frames = 0

    def arm(self, samples, at, generation) -> bool:
        return True

    def cancel(self, generation) -> None:
        pass


class PyIo:
    """`AudioIo` in Python, for an install without the adapter.

    Its callback runs in the interpreter, so it waits for the interpreter: the
    capture this keeps is only as whole as the GIL lets it be.
    """

    def __init__(self, channels_in: int, channels_out: int, capacity: int) -> None:
        self.frames = 0
        self._blocks: deque = deque()
        self._armed = self._playing = None
        self._cancelled = 0
        # `arm` against a whole block, as the native callback's burst is taken.
        self._block = threading.Lock()

    def arm(self, samples, at: int, generation: int) -> bool:
        with self._block:
            if at < self.frames:
                return False
            self._armed = np.array(samples, np.float32), at, generation
            return True

    def cancel(self, generation: int) -> None:
        self._cancelled = max(self._cancelled, generation)

    def feed(self, n0, input, output, adc, current, dac, flags, now) -> None:
        with self._block:
            frames, sent = len(input), None
            fresh, self._armed = self._armed, None
            # Whole or not at all: one whose first frame has passed never starts.
            if fresh is not None and fresh[1] >= n0:
                self._playing = fresh
            playing = self._playing
            if output is not None:
                output.fill(0)
            if output is not None and playing is not None and playing[2] > self._cancelled:
                samples, at, generation = playing
                lo, hi = max(n0, at), min(n0 + frames, at + samples.size)
                played = samples[lo - at:max(hi, lo) - at]
                output[lo - n0:lo - n0 + played.size] = played[:, None]
                done = n0 + frames >= at + samples.size
                if played.size or done:
                    sent = generation, lo - at, lo - n0, played, done
                if done:
                    self._playing = None
            self._blocks.append((n0, flags, (adc, current, dac), now, input[:, 0].copy(), sent))
            self.frames = n0 + frames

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
            float(times.outputBufferDacTime), flags(status), now)
    if out is not outdata:
        outdata[:] = out


def blocks(io):
    """Every block waiting, oldest first: (n0, flags, (adc, current, dac),
    entered, capture, sent), where `sent` is (generation, offset in the burst,
    offset in the block, samples, done) for a block the armed burst touched."""
    while (block := io.pop()) is not None:
        *facts, capture, sent = block
        if sent is not None:
            sent = *sent[:3], np.frombuffer(sent[3], np.float32), sent[4]
        yield *facts, np.frombuffer(capture, np.float32), sent


def open_stream(sd, io, callback, *, duplex: bool, **options):
    """A stream on `io`, and whether the host calls `io` itself.

    Where it does not (a `sounddevice` stand-in, or no adapter) the stream gets
    `callback`, which is to `feed` each block and drain.
    """
    base = getattr(sd, "_StreamBase", None)
    if base is None or not hasattr(io, "callback"):
        return (sd.Stream if duplex else sd.InputStream)(callback=callback, **options), False
    try:
        return base("duplex" if duplex else "input", callback=io.callback,
                    userdata=sd._ffi.cast("void *", io.userdata()), wrap_callback=None,
                    **options), True
    except BaseException:
        io.release()
        raise


def close_stream(stream, io, native: bool) -> None:
    """Stop and close `stream`.

    The host's callback holds a bare pointer into `io`, which `userdata` keeps
    alive for it. Only a stream PortAudio says it closed gives that back: one
    that would not close may be called again, so its `io` is never freed.
    """
    try:
        stream.stop()
    finally:
        if native:
            stream.close(ignore_errors=False)
            io.release()
        else:
            stream.close()
