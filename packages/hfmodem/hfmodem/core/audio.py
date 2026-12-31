# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The sound card: one stream, one clock, and four lanes reading off it.

Derived from shrike's `_LiveInput`, which is the only audio front end in this
project with measurements behind it, and freed of PACTOR's 1.25 s cycle so the
other three protocols can share it.

## One duplex stream, held open

Two PortAudio streams on one CoreAudio device is the cause of both audio incidents
here: capture RMS fell 0.13 → 0.008 with a second stream open, and a separate
attempt returned err −50. A duplex stream cannot contend with itself.

Holding it open also removes stream-startup latency from the turnaround. A PACTOR
peer answers about 0.29 s after our burst ends; that window was being spent opening
the device, so an answer audible on the speaker never reached the capture at all.

`play_drained` is the same fact seen from the transmit-only tools, which hold no
capture stream to contend with and so open one output stream per burst.

## The grid is made of sample indices, not wall clock

The codec emits 48000 samples a second whatever the scheduler is doing, so a
boundary named by sample index is immune to it. Measured on this machine under
load: sleeping to an absolute deadline lands within 2 ms at the median and **70 ms
at the tail** — and 70 ms is a quarter of the window a peer's answer has to fit
inside. Waiting for sample N asks the OS only to keep a buffer fed.

`holdback` is how far short of a deadline a reader must stop for the final short
sleep to have anything to bridge: a block **plus the input latency**, because the
grid is anchored on the converter's timestamps and a sample exists one latency
before the driver hands it over. Measured before the latency term was there: PTT
went up 0 to 8 ms late, walking cycle to cycle because 1.25 s is 468.75 blocks and
the phase rotates.

## The ADC↔DAC offset is measured, and not from one callback

One frame counter serves both directions, so the capture index our own carrier
came up on is arithmetic rather than an estimate. The offset was measured at 1152
samples with a standard deviation of zero over 22208 callbacks.

That stability is why it is safe to *use*, and it is not a reason to read it once.
A transient in a single callback would make the station either eat the opening
symbols of every reply or feed its own carrier to four decoders — forever, and
self-consistently, because nothing downstream can tell. So it is the median of the
first `_LAT_MEDIAN_N` non-priming callbacks, and the spread is asserted.

WASAPI timestamps carry no converter time, so their difference cannot measure
this offset. On that host `lat` is nominal: PortAudio's reported input plus
output buffering, in samples. Transmit indices remain estimates until the
station's `tx_latency_ms` is measured on this host.

## The callback is not Python

PortAudio is handed `_dsp.AudioIo`'s callback, as shrike's is [see `audio_io`]. It
copies the capture into a ring and plays what is armed, in C, so a thread that
holds the interpreter costs the card nothing: on the Air a Python callback
waiting out a key, an ident or a contact's setup let the duplex ring between the
codec's two CoreAudio devices overflow about once a minute, and every overflow
moved the PACTOR grid. The station's reader takes the blocks afterwards, in
order, with each block's stamps and entry instant as the callback saw them, and
does everything else here off the card's time.

## Lanes, and why the reader fans out

Four protocols read the same capture at up to three different rates. The reader
appends to a bounded `deque` per lane: O(1), atomic under the GIL, no lock, and it
drops the oldest for free — which is the policy we want. `queue.Queue` would raise
`Full` instead of dropping and takes a lock a decode thread can hold.

## Level-blind, everywhere

No RMS gate in the callback or in any lane. besra gated its receive path at 200
int16 while this station's *quiet* channel measures 3935; the gate opened on the
first block and never closed, and a perfect answer would have been discarded ahead
of the demodulator.
"""
from __future__ import annotations

import contextlib
import ctypes
import functools
import gc
import logging
import math
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, NamedTuple, Protocol

import numpy as np

from hfmodem.core import audio_copy, audio_io, gil, levels, quiet, rates, resample, vox
from hfmodem.core.audio_telemetry import Distribution
from hfmodem.core.wasapi_stream import native_stream_format
from hfmodem.core.audio_policy import FormatRefused, StreamPolicy, negotiated, validate_buffer
from hfmodem.core.operations import LeaseTimeout, OperationGate, leased
from hfhost.waits import join, wait_until

CARD_RATE_HZ = rates.CARD_RATE_HZ

# Ordinary scheduling pauses of 30 ms reach a station computer and cost a burst a
# fragment its mode repeats. Only a card that has stopped may end the burst, and
# nothing stays keyed over silence longer than this.
CALLBACK_JITTER_ALLOWANCE_S = 0.25
BLOCKSIZE = 128
LATENCY = "low"
#: The capture ring asked of ALSA. On the FTDX10's codec "low" leaves 10.7 ms
#: past the period in hand, which a GIL hold or decode stall overruns. See
#: `open_stream`.
ALSA_CAPTURE_S = 0.040
#: PortAudio's ALSA periods per buffer, until `PaAlsa_SetNumPeriods` says otherwise.
_ALSA_PERIODS = 4
#: `PaAlsa_SetNumPeriods` is process-wide, so one deepened open at a time.
_ALSA_LOCK = threading.Lock()

#: Callbacks to median the ADC↔DAC offset over before trusting it.
_LAT_MEDIAN_N = 64

#: How long the reader may be away before the card's rings drop capture.
_IO_DEPTH_S = 10

#: PortAudio's xrun bits, by the names telemetry reports them under, in the
#: order a block carrying several reports them.
_XRUNS = dict(input_overflow=audio_io.INPUT_OVERFLOW, output_underflow=audio_io.OUTPUT_UNDERFLOW,
              input_underflow=audio_io.INPUT_UNDERFLOW, output_overflow=audio_io.OUTPUT_OVERFLOW)
_LATCH_REASONS = tuple((bit, name.replace("_", " ")) for name, bit in _XRUNS.items()) + (
    (audio_io.NON_FINITE, "non-finite audio timestamp"),
    (audio_io.BACKSTEP, "audio callback clock backstep"),
    (audio_io.MUTED, "the output was muted"))


def arm_notice(blocksize: int) -> int:
    """Samples ahead of the delivered count that the card can still be given a burst.

    Three blocks, or two of more than 512: PACTOR-3's answer ends about 54 ms
    ahead of the key that follows it, which three blocks of 960 overrun. Two
    leave a whole block to arm in, and the card refuses a burst that misses even
    so rather than play it late.
    """
    return blocksize * (3 if blocksize <= 512 else 2)


def _behind(lag: float) -> str:
    return f"the computer fell {lag:.1f} s behind the sound card"


def _latch_reason(latched: int) -> str:
    return next((name for bit, name in _LATCH_REASONS if latched & bit),
                f"the output latched silent ({latched:#x})")

#: A stream that starts and delivers nothing is the silent-total failure this
#: module exists to make loud. It takes about 15 ms in practice.
STARTUP_DEADLINE_S = 2.0


def settling_s(blocksize: int) -> float:
    """How long the ADC and DAC offset may take to measure, a restart in the middle included."""
    return 2 * _LAT_MEDIAN_N * blocksize / CARD_RATE_HZ


#: WASAPI callbacks silent this long mean the stream is gone. Short dropouts
#: arrive as xrun flags; this catches a device that stops without saying so.
CALLBACKS_STOPPED_S = 0.25

#: The card's frames the reader may leave unread. A thread holding the
#: interpreter delays it by tens of milliseconds; past this it is late, and
#: nothing is keyed until it has caught up [see `catch_up`].
READER_STALL_S = 0.25
#: A reader this far behind is stuck. The card's rings hold `_IO_DEPTH_S`, so
#: until then nothing received is lost.
READER_LOST_S = 3.0

#: The final hop onto a sample boundary, in short sleeps. A long `time.sleep`
#: lands up to 9 ms late, which was two thirds of the observed PTT jitter.
_HOP_S = 0.0005


class AudioError(Exception):
    """The card could not be opened, or started and delivered nothing."""


class BurstInvalidated(Exception):
    """A burst in flight stopped being what was composed, and the message says how.

    A dropout mid-burst is a hole in what we transmitted. The emission is not
    what the protocol composed, so it is abandoned rather than reported as sent —
    ARQ exists to retry.
    """


class BurstDamaged(BurstInvalidated):
    """The card paused or ran dry under a burst that was already going out."""


#: Output streams left running between bursts, by (device, channels), and empty
#: until a caller asks  [see hold_output].
_HELD: dict[tuple[str, int], object] = {}


def playback_callback(samples, *, submitted=None, complete=None, failed=None, underrun=None, tail=0, transmit=True):
    """Callback playback with the same submitted(offset, PCM) hook as play_drained.

    A late callback leaves a short gap and playback goes on. `tail` frames of
    silence follow the samples, since stopping drops what the card still holds.
    """
    index = 0
    lead = None
    def callback(out, frames, times, status):
        nonlocal index, lead
        import sounddevice as sd
        out.fill(0)
        if transmit and vox.silent():
            if failed is not None:
                failed('unkeyed')
            raise sd.CallbackAbort
        if status and underrun is not None:
            underrun()
        if transmit and index == 0:
            if lead is None:
                lead = vox.lead(rates.CARD_RATE_HZ)
            if lead is not None and len(lead):
                n = min(frames, len(lead))
                out[:n, 0], lead = lead[:n], lead[n:]
                if n == frames:
                    return
                out, frames = out[n:], frames - n
        if index < len(samples):
            count = min(frames, len(samples) - index)
            out[:count, 0] = samples[index:index + count]
        if submitted is not None:
            submitted(index, out[:, 0])
        index += frames
        if index >= len(samples) + tail:
            if complete is not None:
                complete()
            raise sd.CallbackStop
    return callback


def _play_out(stream, room: int, samplerate: float) -> None:
    """Wait until `stream` has room for `room` frames again, its ring played out.

    PortAudio's ALSA host stops with `snd_pcm_drop` whether asked to stop or to
    abort, which cut the ring's length, 35-43 ms, off the end of every burst.
    A burst shorter than a period never starts the device, so the wait is bounded
    by the time a full ring takes to play.
    """
    deadline = time.monotonic() + room / samplerate + 0.1
    while stream.write_available < room and time.monotonic() < deadline:
        time.sleep(0.001)


@audio_copy.playing()
def play_drained(samples: np.ndarray, samplerate: float, device, *, cancelled=None, marks=None,
                 submitted=None, uncertain=None, progress=None) -> None:
    """Play one transmission into `device`, returning once it has been emitted.

    `submitted` receives each successful mono write and its submission offset.
    `uncertain` receives the offset and length of writes reporting an underrun.

    The one call in this project that hands audio to a sound card to transmit, so
    that what `tools/ptt_tail_check.py` measures on the radio is the path the
    modems transmit through rather than a second copy of it. That is a checked
    claim rather than an intention:
    `tests/core/test_audio.py::test_only_core_audio_hands_a_transmission_to_a_sound_card`
    walks every module for a PortAudio output stream opened without a callback —
    which is a stream that exists to be written to, and so is a transmission —
    and this is the only one it allows. `samples` is mono or (frames, channels) —
    a mono stream is inaudible on a multi-channel virtual device, so the callers
    that must fill a channel count shape it themselves.

    ``sd.play(..., blocking=True)`` is not this path and cannot be. Its callback
    raises ``CallbackAbort`` when the array runs out (sounddevice's
    ``_CallbackContext.callback_exit``), which is PortAudio's ``paAbort``:
    *terminate immediately, do not wait for pending buffers to complete*. The
    frames PortAudio was still holding are discarded rather than played, so the
    end of the transmission is thrown away before the key is even considered. How
    much depends on the stream's negotiated output latency — this station's USB
    codec reports 3.42 ms low / 12.75 ms high — which is small, and nothing like
    the quarter second the PTT hold that stood in for this was set to.

    An explicit stream has the drain built in and needs no constant for it:
    ``Stream.stop()`` is ``Pa_StopStream``, which waits until all pending audio
    buffers have been played before it returns. PortAudio's ALSA host is the
    exception: its stop drops them, so there the ring is played out first
    [see :func:`_play_out`]. Nothing here estimates how far
    behind the device is, which is the whole point — a fixed hold had to, and
    could only be wrong in one of two directions. Too short cuts the transmission
    off; too long holds an unmodulated carrier on a shared band, and at the 0.25 s
    it once was this station's input measured dead for 0.42 s after every burst,
    which is a peer's whole preamble.

    Opened AND CLOSED per burst unless the caller has said otherwise, and the
    default is not negotiable on a shared device. ``sd.play`` leaves
    sounddevice's module-global output stream open between calls, and a rig whose
    PTT follows audio then stays keyed after CAT has unkeyed. Holding a stream
    open on purpose is worse there: tried on the air 2026-07-28, capture fell from
    ~0.13 RMS to 0.008 — 16x down, "receiver may be DEAF" every cycle, 0 control
    signals in 21 — because two PortAudio streams on one CoreAudio device contend
    for it, and a second one drew err −50 outright. `StationAudio` is the other
    answer to that same fact, one duplex stream that cannot contend with itself;
    this is for the transmit-only paths, which hold no capture stream at all.
    :func:`hold_output` is the third, and it is for the case that measurement is
    about: a transmit device that is not the device the capture holds.

    What remains uncovered is everything below PortAudio: the USB codec's own
    buffering and the rig's audio path, which report nothing. An idle hold past
    the last sample is what covers that, and it is the caller's to hold — a modem
    has work to do between the drain and the unkey, and where that work happens
    is not this function's business.
    """
    import sounddevice as sd

    block = np.ascontiguousarray(np.asarray(samples, dtype=np.float32))
    if block.ndim == 1:
        block = block.reshape(-1, 1)
    if vox.silent():
        block = np.zeros_like(block)
        silenced = lambda: False
    else:
        silenced = vox.silent
    queued = 0
    def phase(name, operation):
        if progress is not None:
            progress(name, operation, queued)

    def submit(offset, pcm):
        nonlocal queued
        queued = offset + len(pcm)
        if submitted is not None:
            phase('queueing', 'submitted hook')
            submitted(offset, pcm)

    def write(stream):
        if (tone := vox.lead(samplerate)) is not None:
            stream.write(np.repeat(tone[:, None], block.shape[1], axis=1))
        if (cancelled is None and marks is None and submitted is None and uncertain is None
                and vox._key is None):
            phase('playback', 'write')
            stream.write(block)
            submit(0, block[:, 0])
            return
        offsets, callback = marks if marks is not None else ([], None)
        k, start, prefix = 0, 0, 0
        step = max(1, int(samplerate * .05))
        origin = 0.0
        def check_cancelled():
            if cancelled is not None and cancelled():
                stream.abort()
                raise InterruptedError('identification cancelled')
            if silenced():
                stream.abort()
                raise InterruptedError('transmit audio stopped: the radio was unkeyed')
        def report():
            nonlocal k
            check_cancelled()
            if not stream.active:
                raise AudioError('output stream stopped during marked playback')
            while k < len(offsets) and offsets[k] < start and stream.time >= origin + offsets[k] / samplerate:
                callback(k)
                k += 1
        if marks is not None and len(block):
            check_cancelled()
            padding = np.zeros((step, block.shape[1]), dtype=block.dtype)
            origin = stream.time + stream.latency + step / samplerate
            phase('playback', 'padding write')
            underflow = stream.write(padding)
            if underflow and uncertain is not None:
                uncertain(0, len(padding))
            prefix = step
            submit(0, padding[:, 0])
            # Marks are read off the DAC clock between writes, each small enough to
            # leave most of the ring playing: ALSA's holds 35-43 ms.
            step = min(step, max(1, int(samplerate * .005)))
        while start < len(block):
            check_cancelled()
            stop = min(start + step, len(block))
            if k < len(offsets):
                phase('playback', 'DAC mark')
                report()
                while stream.write_available < stop - start:
                    time.sleep(_HOP_S)
                    report()
            phase('playback', 'write')
            underflow = stream.write(block[start:stop])
            submit(prefix + start, block[start:stop, 0])
            if underflow and uncertain is not None:
                uncertain(prefix + start, stop - start)
            if underflow and marks is not None:
                # The ring ran dry, so this write is the next sound to reach the DAC.
                origin = stream.time + stream.latency - start / samplerate
            start = stop
        while k < len(offsets) and offsets[k] < start:
            phase('playback', 'DAC mark')
            report()
            time.sleep(_HOP_S)
        check_cancelled()

    if (held := _HELD.get((str(device), block.shape[1]))) is not None:
        # The drain a held stream cannot get from `stop`, in the same currency
        # and not as an estimate of the device's lag: the ring the write fills is
        # what stands between the last sample and the air, and it is empty again
        # exactly when the callback has taken all of it.
        phase('device start', 'held stream')
        room = held.write_available
        try:
            write(held)
        except BaseException as error:
            if marks is not None or isinstance(error, InterruptedError):
                _HELD.pop((str(device), block.shape[1]), None)
                held.close()
            raise
        phase('drain', 'held buffers')
        while held.write_available < room:
            time.sleep(0.001)
        return
    phase('device start', 'open')
    quiet.check()
    stream = sd.OutputStream(samplerate=int(samplerate), device=device,
                             channels=block.shape[1], dtype="float32")
    try:
        phase('device start', 'start')
        stream.start()
        room = stream.write_available if host_api_name(stream) == "ALSA" else None
        write(stream)
        if room is not None:
            phase('drain', 'ring')
            _play_out(stream, room, samplerate)
        phase('drain', 'stop')
        stream.stop()              # returns once the device has played it all
    finally:
        phase('stop', 'close')
        stream.close()


#: How much silence a warm-up plays: long enough that the device is running and
#: not merely opened, short enough to sit in front of a key-down unfelt. Paid once
#: per device per process, so it is in no turnaround.
WARM_S = 0.2

#: Which device-and-shape pairs this process has already warmed. The cost the
#: warm-up pays is the FIRST open, so a second one buys nothing and an ARQ link
#: that paid it per burst would put `WARM_S` into every turnaround — against the
#: 0.29 s a PACTOR peer takes to answer.
_WARMED: set[tuple[str, int]] = set()


def warm_output(device, channels: int = 1, *, submitted=None, uncertain=None) -> None:
    """Open `device` and run silence through it, BEFORE the key. Once per process.

    Two things this buys, and both are the caller's reason for calling it before
    PTT rather than after. A device that will not open refuses here, with the
    transmitter still down. And the first open of a session is the expensive one:
    on the air, six 1 s tones sent in one order and then in reverse had the FIRST
    one truncated both times, whichever settle it carried, because the stream
    startup landed inside the keyed period — and the first burst of a session is
    the connect request, which is all a station being called has to lock onto.
    Pre-opening the device, the first tone came up full length.

    What it does not buy is a burst whose own stream was opened before the key:
    `play_drained` opens per burst and must, so that open is still paid under the
    carrier. `tools/ptt_tail_check.py` sizes it — its key-to-first-sample lead has
    no settle in it at all, so the 0.040 s it measured on this station's FT-891 is
    the whole of the CAT acknowledgement, a COLD stream open and the codec's
    latency together, and a warmed one is inside that.

    `channels` is the shape the caller's own bursts carry, so that what this opens
    is the stream they will open: kestrel fills a multi-channel device and the
    rest of the tree sends mono. Nothing measured separates the device's start
    from the format negotiated on top of it, so the warm-up matches the burst
    rather than picking which half to believe costs.
    """
    key = (str(device), channels)
    if key in _WARMED:
        return
    hooks = {key: value for key, value in dict(submitted=submitted, uncertain=uncertain).items()
             if value is not None}
    play_drained(np.zeros((int(WARM_S * CARD_RATE_HZ), channels), np.float32),
                 CARD_RATE_HZ, device, **hooks)
    _WARMED.add(key)


def hold_output(device, samplerate: float, channels: int = 1) -> None:
    """Keep `device`'s output stream running between bursts, from here on.

    What the warm-up cannot buy. Warming pays the process's first open and no
    later one, and on a virtual cable every later open still costs 0.15 s of
    CoreAudio starting the device before a sample leaves — measured from a second
    process on the cable, 0.150-0.192 s per burst, against 0.016-0.021 s once the
    stream has been running. That 0.15 s stands in front of every answer this
    station keys, and a VARA responder tolerates about one symbol of a late
    answer's tail.

    ONLY WHERE NOTHING ELSE HOLDS THE DEVICE. Two PortAudio streams on one
    CoreAudio device contend, and the caller's capture stream is one of them
    [see :func:`play_drained`] — so this is for a transmit device that is not the
    receive device, which is what a two-cable bench has and a station with one
    codec does not. The caller owns that distinction; nothing here can see it.

    Idempotent, and :func:`drop_output` puts the device back.
    """
    import sounddevice as sd

    key = (str(device), channels)
    if key in _HELD:
        return
    quiet.check()
    stream = sd.OutputStream(samplerate=int(samplerate), device=device,
                             channels=channels, dtype="float32")
    stream.start()
    _HELD[key] = stream


def drop_output() -> None:
    """Close every held output stream. A transmitter left keyed by a stream that
    outlives the session is the failure `play_drained` opens and closes to avoid,
    so whoever holds one is the one who has to let it go."""
    while _HELD:
        _, stream = _HELD.popitem()
        stream.stop()
        stream.close()


@dataclass(frozen=True, slots=True)
class Block:
    """One callback's worth of capture, with where it sits on the card clock."""

    adc_time: float
    n0: int
    samples: np.ndarray


class Lane(Protocol):
    """A decoder's view of the capture, at its own rate."""

    rate: int

    def push(self, block: Block) -> None: ...

    def flush_to(self, card_index: int) -> None:
        """Discard everything up to `card_index` — our own transmission."""
        ...

    def resync(self, card_index: int) -> None:
        """A discontinuity happened at `card_index`. Recover, and say so."""
        ...


class _RemovableLane:
    """Optional subscription barrier; ordinary decoder lanes keep their fast path."""

    def __init__(self, lane):
        self.lane = lane
        self._lock = threading.Lock()
        self._active = True

    def __getattr__(self, name):
        target = getattr(self.lane, name)
        if not callable(target):
            return target

        def invoke(*args, **kwargs):
            with self._lock:
                if self._active:
                    return target(*args, **kwargs)
        return invoke

    def retire(self, timeout):
        acquired = self._lock.acquire() if timeout is None else wait_until(
            lambda r: self._lock.acquire(True, r), time.monotonic() + max(0, timeout))
        if not acquired:
            raise TimeoutError('audio subscription callback still pending')
        try:
            self._active = False
        finally:
            self._lock.release()


def _subscribe(audio, lane, removable):
    audio._lanes.append(_RemovableLane(lane) if removable else lane)
    return lane


def _drop_lane(audio, lane):
    audio._lanes = [item for item in audio._lanes if item is not lane]


def _unsubscribe(audio, lane, timeout):
    for subscribed in audio._lanes:
        if isinstance(subscribed, _RemovableLane) and subscribed.lane is lane:
            subscribed.retire(timeout)
            # Keep an in-flight callback's iterator stable. Its retired wrapper
            # cannot deliver after the barrier, even from an older list snapshot.
            audio._lanes = [item for item in audio._lanes if item is not subscribed]
            return
    if any(item is lane for item in audio._lanes):
        raise ValueError('subscription was not created with removable=True')


class _BaseLane:
    """Shared queue and index bookkeeping.

    The card's reader only ever *appends* a block or *publishes an index*.
    Everything that reads or trims the buffer runs on the consumer's thread. A
    read-modify-write from the reader races the decode thread doing the same, and
    a turnaround is exactly when both happen at once — so the half-duplex flush
    could be silently undone by the very thing it exists to prevent.
    """

    def __init__(self, rate: int, *, depth: int = 4096) -> None:
        self.rate = rate
        self._q: deque[Block] = deque(maxlen=depth)
        self.dropped = 0
        self.resyncs = 0
        self._seen = 0
        #: Published by the reader and the arbiter; consumed on the decode thread.
        self._flush_before = 0
        self._resync_at: int | None = None
        #: Card index of the next sample this lane has not yet accounted for.
        #: None until the first block, because a lane subscribed after the stream
        #: started does not begin at zero — and assuming it does shifts a
        #: sample-locked grid permanently, with nothing to say so.
        self.pos: int | None = None

    def push(self, block: Block) -> None:
        if len(self._q) == self._q.maxlen:
            self.dropped += 1     # oldest goes; a slow decoder cannot stall the card
        self._q.append(block)
        self._seen += 1

    def _drain(self) -> list[Block]:
        """popleft until empty. `list()` then `clear()` silently discards anything
        the reader appended between the two — measured at 12,896 of 60,000 blocks
        under contention, with `dropped` reporting zero. popleft is atomic per item
        under the GIL and under free-threaded CPython."""
        out = []
        while True:
            try:
                out.append(self._q.popleft())
            except IndexError:
                return out

    def _gather(self) -> tuple[np.ndarray, int]:
        """Card-rate float32 from contiguous blocks, and the index it starts at.

        Blocks are assembled by `n0`, so a gap — a deque drop, or a driver
        discontinuity — is detected here rather than spliced silently into the
        buffer. A splice is what makes a lost block invisible to a grid that is
        made of the sample count.
        """
        blocks = self._drain()
        if self._resync_at is not None:
            at, self._resync_at = self._resync_at, None
            blocks = [b for b in blocks if b.n0 >= at]
            self.pos = at
        blocks = [b for b in blocks if b.n0 + len(b.samples) > self._flush_before]
        if not blocks:
            return np.zeros(0, np.float32), self.pos or 0
        if self.pos is None:
            self.pos = blocks[0].n0
        out, at = [], blocks[0].n0
        expect = at
        for b in blocks:
            if b.n0 != expect:          # a hole: start again at this block
                out, at, expect = [], b.n0, b.n0
            out.append(b.samples)
            expect = b.n0 + len(b.samples)
        buf = np.concatenate(out)
        # Trim our own carrier, which is still in flight when finish_burst runs:
        # sample_now leads the delivered count by one input latency, so the last
        # blocks of a burst arrive after the flush index was published.
        if self._flush_before > at:
            skip = min(self._flush_before - at, len(buf))
            buf, at = buf[skip:], at + skip
        return buf, at


class RollingLane(_BaseLane):
    """Overlapping windows, decoded as they fill. besra's measured policy.

    `STEP_S` is how far the stream must advance before decoding again — a
    length gate alone would re-decode the whole buffer on every station tick,
    which measured five times besra's cadence. `OVERLAP_S` is longer than the
    longest frame, so nothing straddles an edge and the resampler's transient
    lands in a neighbouring window's interior. Deduplication is by stream
    position rather than by wall clock, because a frame that sits in a six-second
    buffer is otherwise delivered again on every later poll.
    """

    STEP_S = 0.25
    OVERLAP_S = 6.0

    def __init__(self, rate: int, decode: Callable[[np.ndarray], object],
                 on_frame: Callable[[object], None] | None = None, **kw) -> None:
        super().__init__(rate, **kw)
        self.decode, self.on_frame = decode, on_frame
        self._buf = np.zeros(0, np.float32)
        self._buf_at = 0
        self._decoded_to = 0

    def poll(self) -> list[tuple[int, object]]:
        """Decode what has arrived. Level-blind: nothing is gated.

        Returns (card index, frame) so a position reported by a lane stays an
        exact function of the card's sample count.
        """
        buf, at = self._gather()
        if len(buf):
            if self._buf_at + len(self._buf) != at:
                self._buf, self._buf_at = buf, at       # discontinuity: start over
            else:
                self._buf = np.concatenate([self._buf, buf])
        if not len(self._buf):
            return []
        end = self._buf_at + len(self._buf)
        if end - self._decoded_to < int(self.STEP_S * CARD_RATE_HZ):
            return []
        window = (self._buf if self.rate == CARD_RATE_HZ
                  else resample.from_card(self._buf, self.rate))
        found = [(self._buf_at, f) for f in _iterable(self.decode(window))]
        self._decoded_to = end
        for _, f in found:
            if self.on_frame:
                self.on_frame(f)
        keep = int(self.OVERLAP_S * CARD_RATE_HZ)
        if len(self._buf) > keep:
            self._buf_at += len(self._buf) - keep
            self._buf = self._buf[-keep:]
        return found

    def flush_to(self, card_index: int) -> None:
        self._flush_before = card_index

    def resync(self, card_index: int) -> None:
        self.resyncs += 1
        self._resync_at = card_index


@dataclass(frozen=True)
class StreamFault:
    index: int
    cause: str
    serial: int

    @property
    def at_stream_start(self) -> bool:
        """The overflow flag a stream raises on its first callback, before any
        sample is delivered: not a capture loss, as the flight's loss rule and the
        preflight already judge it (a USB codec on Core Audio raises one)."""
        return self.cause == "resync" and self.index == 0


@dataclass(frozen=True)
class StreamChunk:
    at: int
    samples: np.ndarray
    faults: tuple[StreamFault, ...]
    boundaries: tuple[int, ...]

    def __iter__(self):
        # Existing stream consumers still unpack the card index and samples.
        return iter((self.at, self.samples))

    def __getitem__(self, index):
        return (self.at, self.samples)[index]


class StreamLane(_BaseLane):
    """Every sample once, in order — for a detector that carries state.

    An adaptive noise floor, a hysteresis gate, a burst bracket: each of those
    learns from the stream, so what it is shown has to be the stream. Overlapping
    windows re-teach it the same audio on every poll, and a raster moves its
    boundaries whenever a block is lost. Neither failure is visible from inside
    the detector, which is why the lane makes the choice instead.

    Resampling is refused rather than done. A stateless resample of each chunk
    puts a transient at every chunk edge, and an energy gate reads those as
    onsets — so a lane that quietly resampled would manufacture the bursts it
    exists to find.
    """

    def __init__(self, rate: int, **kw) -> None:
        if rate != CARD_RATE_HZ:
            raise AudioError(
                f"a stream lane runs at the card rate ({CARD_RATE_HZ} Hz), not "
                f"{rate}: chunk-wise resampling would put an edge transient in "
                "front of a stateful detector")
        super().__init__(rate, **kw)
        self.fault_serial = 0
        self._fault_lock = threading.Lock()
        self.faults: deque[StreamFault] = deque(maxlen=64)
        self._fault_read = 0
        self._push_next = None

    def fault(self, card_index: int, cause: str) -> None:
        with self._fault_lock:
            self.fault_serial += 1
            self.faults.append(StreamFault(card_index, cause, self.fault_serial))

    def push(self, block: Block) -> None:
        if self._push_next is not None and block.n0 != self._push_next:
            self.fault(block.n0, "index gap")
        self._push_next = block.n0 + len(block.samples)
        if len(self._q) == self._q.maxlen:
            self.fault(block.n0, "deque drop")
        super().push(block)

    def poll(self) -> list[StreamChunk]:
        """What arrived since the last call, and the card index it starts at.

        A list of at most one, so a caller can treat every lane the same way.
        """
        blocks = self._drain()
        out = []
        expect = self.pos
        if self._resync_at is not None:
            blocks = [b for b in blocks if b.n0 >= self._resync_at]
            expect = self._resync_at
        for block in blocks:
            if expect is not None and block.n0 != expect:
                out.clear()
            out.append(block)
            expect = block.n0 + len(block.samples)
        with self._fault_lock:
            faults = tuple(f for f in self.faults if f.serial > self._fault_read)
        self._resync_at = None
        if not out:
            return []
        self.pos = expect
        at = out[0].n0
        samples = np.concatenate([b.samples for b in out])
        skip = min(len(samples), max(0, self._flush_before - at))
        if skip == len(samples):
            return []
        if faults:
            self._fault_read = faults[-1].serial
        boundaries = tuple(b.n0 + len(b.samples) for b in out)
        return [StreamChunk(at + skip, samples[skip:], faults, boundaries)]

    def flush_to(self, card_index: int) -> None:
        self._flush_before = card_index
        self.fault(card_index, "flush")

    def resync(self, card_index: int) -> None:
        self.resyncs += 1
        self._resync_at = card_index
        self.fault(card_index, "resync")


class CycleLane(_BaseLane):
    """A reader locked to absolute sample positions, for a protocol with a raster.

    PACTOR's cycle is 1.25 s of sample indices, so this hands out samples by
    position rather than by availability. A discontinuity is not survivable the
    way it is for a rolling window: the grid is *made of* the sample count, so a
    lost block moves every later boundary. It re-acquires and says so.
    """

    def __init__(self, rate: int, **kw) -> None:
        super().__init__(rate, **kw)
        self.grid_valid = True
        self._buf = np.zeros(0, np.float32)
        self._buf_at = 0

    def take_until(self, card_index: int) -> np.ndarray:
        """Card-rate samples from `pos` up to `card_index`."""
        buf, at = self._gather()
        if len(buf):
            if not len(self._buf):
                self._buf, self._buf_at = buf, at
            elif self._buf_at + len(self._buf) == at:
                self._buf = np.concatenate([self._buf, buf])
            else:
                self.grid_valid = False
                self._buf, self._buf_at = buf, at
        want = card_index - self._buf_at
        if want <= 0 or not len(self._buf):
            return np.zeros(0, np.float32)
        take = self._buf[:want]
        self._buf = self._buf[len(take):]
        self._buf_at += len(take)
        self.pos = self._buf_at
        return take

    def flush_to(self, card_index: int) -> None:
        self._flush_before = card_index
        self.pos = max(self.pos or 0, card_index)

    def resync(self, card_index: int) -> None:
        self.resyncs += 1
        self.grid_valid = False
        self._resync_at = card_index


def _to_card_scale(samples: np.ndarray) -> np.ndarray:
    """Whatever a recording was stored as, in the units the card delivers.

    The divisor is the negative rail rather than the positive one, matching how
    `core.wav` reads and writes: two's complement is asymmetric, so a sample
    written at full scale reads back at full scale only if both ends agree which
    rail full scale is.
    """
    a = np.asarray(samples)
    if np.issubdtype(a.dtype, np.integer):
        return (a.astype(np.float32) / -float(np.iinfo(a.dtype).min))
    return a.astype(np.float32)


def _iterable(x):
    if x is None:
        return ()
    return x if isinstance(x, (list, tuple)) else (x,)


class Progress(NamedTuple):
    """How far the card has taken a `TxStream`, published whole per block.

    `emitted` samples have been handed to the card; `end` is the capture index just
    past the last of them, holes included; `runs` holds the (stream position,
    capture index) where each hole-free run of emission began.
    """

    emitted: int
    end: int
    runs: tuple[tuple[int, int], ...]

    def card_end(self, position: int) -> int | None:
        """The capture index just past stream sample `position - 1`, once emitted."""
        if not 0 < position <= self.emitted:
            return None
        start, card = next(run for run in reversed(self.runs) if run[0] < position)
        return card + position - start


class TxStream:
    """An open-ended transmission: written ahead of the DAC, drained by the callback.

    `write` refuses to queue past `capacity`, so a producer that keeps it topped
    up holds a bounded lead over the air. After `close` the callback drains what
    is left and the transmission is done. Found empty before then it is an
    underrun, and `starved_at` holds the capture index where the queue ran dry.
    The producer only ever adds to `written`; whoever books the card's blocks
    replaces `progress` in one assignment, so a reader on any thread sees one
    block's account and never half of two.

    On a card with an IO core the samples go to its `feed`, which the callback
    plays from; elsewhere they wait here for `_read`.
    """

    def __init__(self, at: int, capacity: int, feed=None, generation: int = 0) -> None:
        self.at = at
        self.capacity = capacity
        self.written = 0
        self.closed = False
        self.idle = "fault"
        self.starved_at: int | None = None
        self.progress = Progress(0, at, ())
        self._chunks: deque[np.ndarray] = deque()
        self._head = np.zeros(0, np.float32)
        self._feed = feed
        self.generation = generation

    @property
    def emitted(self) -> int:
        return self.progress.emitted

    @property
    def end(self) -> int:
        return self.progress.end

    @property
    def queued(self) -> int:
        return self.written - self.progress.emitted

    def drained_at(self, progress: Progress) -> bool:
        return self.closed and progress.emitted >= self.written

    @property
    def drained(self) -> bool:
        return self.drained_at(self.progress)

    def write(self, samples: np.ndarray) -> None:
        if self.closed:
            raise AudioError("write to a closed transmit stream")
        buf = np.asarray(samples, np.float32)
        if self.queued + len(buf) > self.capacity:
            raise AudioError(f"transmit stream full: {self.queued} queued, "
                             f"{len(buf)} more past its {self.capacity}")
        if self._feed is None:
            self._chunks.append(buf)
        elif not self._feed.write(buf):
            raise AudioError(f"transmit stream full: the card holds {self._feed.queued}, "
                             f"{len(buf)} more past its {self.capacity}")
        self.written += len(buf)

    def close(self) -> None:
        self.closed = True
        if self._feed is not None:
            self._feed.close()

    def _read(self, n: int) -> np.ndarray:
        out = []
        got = 0
        while got < n:
            if not len(self._head):
                try:
                    self._head = self._chunks.popleft()
                except IndexError:
                    break
                continue
            take = self._head[:n - got]
            self._head = self._head[len(take):]
            out.append(take)
            got += len(take)
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def _account(self, got: int, card: int) -> Progress:
        was = self.progress
        runs = was.runs if was.runs and was.end == card else was.runs + ((was.emitted, card),)
        return Progress(was.emitted + got, card + got, runs)

    def _emitted(self, got: int, card: int) -> None:
        self.progress = self._account(got, card)


def timestamp_limitation(host_name: str | None) -> str | None:
    """One host policy for every consumer of PortAudio callback stamps."""
    return ("WASAPI timestamps carry no converter time"
            if host_name == "Windows WASAPI" else None)


def host_api_name(stream) -> str | None:
    """The PortAudio host API behind a stream's input device, or None if it cannot say."""
    try:
        import sounddevice as sd
        device = stream.device
        device = device[0] if isinstance(device, (tuple, list)) else device
        return sd.query_hostapis(sd.query_devices(device)["hostapi"])["name"]
    except Exception:
        return None


def input_latency(latency) -> float:
    return latency[0] if isinstance(latency, tuple) else latency


def open_stream(make, device, blocksize: int, fs: int = CARD_RATE_HZ):
    """`make(latency)` as this device's host API wants it, and the input latency
    a holdback is to be taken from, in seconds.

    `make(LATENCY)` everywhere but ALSA. On ALSA PortAudio's period is
    `blocksize + latency` frames over `PaAlsa_SetNumPeriods`, rounded up to a
    block, and the capture ring is that latency plus a period. Scaling the frames
    and the periods by one factor deepens the ring to `ALSA_CAPTURE_S` and keeps
    the period, so the callback cadence, the delivery lag, and the playback
    buffer (the same period plus the unchanged output latency) are exactly what
    "low" made them. The holdback stays on the "low" stream's figure, opened and
    closed first: the added depth is reserve that a stall spends, not lag that a
    read waits out.

    A duplex stream is still bounded by its playback ring: on a playback xrun
    PortAudio's ALSA host stops and restarts both directions, dropping whatever
    capture the deeper ring held.
    """
    import sounddevice as sd
    try:
        info = sd.query_devices(device, "input")
        alsa = sd.query_hostapis(info["hostapi"])["name"] == "ALSA"
    except Exception:
        alsa = False
    if not alsa:
        stream = make(LATENCY)
        return stream, input_latency(stream.latency)
    with _ALSA_LOCK:
        stream = make(LATENCY)
        delivery, shallow = input_latency(stream.latency), stream.latency
        low = blocksize + max(blocksize, int(info["default_low_input_latency"] * fs))
        scale = -(-(round(ALSA_CAPTURE_S * fs) + blocksize) // low)
        if scale == 1:
            return stream, delivery
        stream.close()
        periods = ctypes.CDLL(sd._libname).PaAlsa_SetNumPeriods
        try:
            periods(_ALSA_PERIODS * scale)
            # Half a frame over, so PortAudio's truncation lands on the frame meant.
            stream = make(((scale * low - blocksize + 0.5) / fs, LATENCY))
        finally:
            periods(_ALSA_PERIODS)
        # A device short of the periods asked for sizes the period another way,
        # which shows as a playback buffer that moved; that geometry stays "low".
        if isinstance(shallow, tuple) and stream.latency[1] != shallow[1]:
            stream.close()
            stream = make(LATENCY)
    return stream, delivery


def choose_wasapi(input_device, output_device, *, blocksize=BLOCKSIZE, latency=LATENCY):
    """Open and inspect the duplex station stream without starting it."""
    import sounddevice as sd

    validate_buffer(blocksize, latency)
    for policy in (StreamPolicy(), StreamPolicy("shared"), StreamPolicy("shared", True)):
        card = StationAudio(input_device=input_device, output_device=output_device,
                            blocksize=blocksize, latency=latency,
                            wasapi_mode=policy.mode, wasapi_auto_convert=policy.auto_convert)
        try:
            settings = policy.settings(sd, input_device, output_device, CARD_RATE_HZ)
            card._open_wasapi(sd, settings)
            return policy
        except FormatRefused:
            if policy.auto_convert:
                raise
        finally:
            card.close()


def _wasapi_failure(error):
    if isinstance(error, FormatRefused):
        return AudioError(f"{error} Run hfmodem console setup to check sound again.")
    return AudioError(str(error))


class StationAudio:
    """The card. One stream, one clock, N lanes.

    `open()` blocks until the stream has delivered a block and the ADC↔DAC offset
    has settled (or has a nominal WASAPI value), or fails inside
    `STARTUP_DEADLINE_S`.

    The callback is `_io`'s, in C. `_block` accounts for each block it filled,
    on the reader thread or, for a card that can only call Python, straight
    after `_callback` has run it through the same core.
    """

    def __init__(self, *, input_device, output_device, gain: float | None = None,
                 blocksize: int = BLOCKSIZE, tx_latency_n: int = 0,
                 trace=None, channels: int = 1, latency: str = LATENCY,
                 wasapi_mode: str = "exclusive", wasapi_auto_convert: bool = False) -> None:
        if not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be an int >= 1")
        self.policy = StreamPolicy(wasapi_mode, wasapi_auto_convert)
        self._requested = dict(rate=CARD_RATE_HZ, channels=channels, dtype="float32",
                               blocksize=blocksize, latency=latency, wasapi_mode=wasapi_mode,
                               wasapi_auto_convert=wasapi_auto_convert)
        #: Set by `open()`. Stream supervision and telemetry exist only on WASAPI.
        self._wasapi = False
        self._negotiated = None
        self._stream_fault: AudioError | None = None
        self._closing = False
        #: The card has left the computer and `attach` has not brought it back.
        self.away = False
        #: What the last block before that said its clock was ahead by.
        self._left_at: float | None = None
        #: When the stream opened: what callbacks are aged from before the first.
        self._started_at = time.monotonic()
        self._watched: float | None = None
        self._stamps = None
        self._backsteps = dict(adc=0, dac=0)
        self._callback_frames = {}
        self._xruns = dict(input_overflow=0, output_underflow=0,
                           input_underflow=0, output_overflow=0)
        self._distributions = {name: Distribution() for name in (
            "input_stamp_age_s", "output_stamp_lead_s", "callback_interval_s")}
        self.channels = channels
        self.input_device = input_device
        self.output_device = output_device
        self._io = audio_io.make(channels, channels, _IO_DEPTH_S * CARD_RATE_HZ)
        self._native = False
        self._reader: threading.Thread | None = None
        self._read_stop = threading.Event()
        #: Held while blocks are being accounted, by the reader or by a caller
        #: that needs the books up to the card's frame counter.
        self._drain_lock = threading.RLock()
        #: Every burst and stream armed takes the next; the card plays the last.
        self._generation = 0
        self._burst_generation = 0
        self.gain = levels.WORKING_POINT if gain is None else gain
        self.blocksize = blocksize
        #: The station's own, from `[audio] tx_latency_ms`. See `loop_lat`.
        self.tx_latency_n = int(tx_latency_n)
        #: `core.cbtrace.CallbackTrace`, or None. Two `time.monotonic()` calls
        #: and eight indexed stores when it is on, and a null test when it is not.
        self.trace = trace
        #: Lines for the station's transcript, written by the reader and printed off it.
        self.notices: deque[str] = deque(maxlen=64)
        self._entered = None
        self._gap = 0.0

        self.samples = 0
        self.holdback = 0
        self.underruns = 0
        #: How late the last burst armed with `gaps_ok` ended, in seconds, or None if it had no gap.
        self.tx_lost_s = None
        self._gaps_ok = self._gapped = False
        self._due = 0.0
        self.overflows = 0
        #: Captured and timestamped by the converter, never handed to Python.
        #: `overflows` is the driver's opinion and it does not cover this.
        self.lost = 0
        # Journals use the delivered card clock, as standalone onair does.
        self.lost_at = []
        self.air_at = []
        self.air_lost = 0
        self.host_api = None
        self._own_cycles = 0
        self._current = None
        self._step_counted = (-10**12, 0)
        #: Stamp-derived excursions on hosts without converter timestamps.
        self.estimated_lost = 0
        self.lat: int | None = None
        #: Why raw input stamps cannot measure converter timing, or None.
        #: Shared by the offset, clock fit and sample_now timing reports.
        self.timestamp_limitation: str | None = None

        self._lanes: list[Lane] = []
        self._stream = None
        self._lat_samples: list[int] = []
        self._lat_restart = 0       # samples taken before the last loss
        self._last: tuple[float, int] | None = None
        self._dac: tuple[float, int] | None = None
        self._ahead: float | None = None
        self._stamp_shift: float | None = None
        self._alsa_loss: rates.AlsaLoss | None = None
        self._longest_fit = []
        self._floor_loss: rates.FloorLoss | None = None
        self._fit: list[tuple[float, int]] = []
        self._burst: tuple[np.ndarray, int] | None = None
        self._tx_stream: TxStream | None = None
        self._emitted = 0
        #: Why the burst in flight is no longer what was composed, or None.
        self._tx_invalid = None
        #: Set by the reader instead of raising. See `_callback`.
        self.failure: BaseException | None = None
        self._lock = threading.Lock()
        self._breathing = contextlib.ExitStack()
        self.operations = OperationGate()
        self.close_budget_s = 35.0
        self.callback_count = 0
        self._consumed = 0
        self._reserved = False

    @property
    def lat_provenance(self) -> str:
        """Offset provenance follows the same stamp limitation as timing reports."""
        return ("nominal" if self.timestamp_limitation and self.output_device is not None
                else "measured")

    @property
    def loop_lat(self) -> int | None:
        """Capture samples from a sample's ADC to an armed sample's emission.

        `lat` is the measured driver timestamp offset, or nominal reported
        input plus output buffering on WASAPI; see `lat_provenance`. It is not
        the whole of the path. The codec's
        own in-and-out delay is not in it, and a burst reaches the air that much
        later than the index it was armed at. Measured twice on the same arm and
        agreeing to 1 ms: 19.8 ms from where the peer's PACTOR-1 answer sat
        against our 960 ms packet, and ~20 ms from what the PACTOR-3 witness
        chain needs to close. `tx_latency_n` is the station's own measurement of
        the residue and this is the sum the scheduler actually owes.
        On WASAPI that residue must be measured on this host against the nominal
        buffering baseline; an earlier codec-delay measurement cannot supply it.
        """
        return None if self.output_device is None else (self.lat or 0) + self.tx_latency_n

    # -- lanes -------------------------------------------------------------

    def subscribe(self, lane: Lane, *, removable=False) -> Lane:
        return _subscribe(self, lane, removable)

    def unsubscribe(self, lane: Lane, *, timeout=None) -> None:
        """Remove an opted-in subscription after its active callbacks finish."""
        _unsubscribe(self, lane, timeout)

    def drop_lane(self, lane: Lane) -> None:
        """Remove a decoder's lane; a callback under way may deliver to it once more."""
        _drop_lane(self, lane)

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> None:
        import sounddevice as sd

        self._stamp_shift = None
        self._own_cycles = 0
        self._current = None
        self._step_counted = (-10**12, 0)
        try:
            settings = self.policy.settings(sd, self.input_device, self.output_device, CARD_RATE_HZ)
            self._wasapi = settings is not None
            if self._wasapi:
                validate_buffer(self.blocksize, self._requested["latency"])
        except ValueError as exc:
            raise _wasapi_failure(exc) from exc
        # What exists now lives as long as the station. Frozen, it drops out of
        # every later collection, and a collection can land on the callback: a
        # full pass over the unfrozen heap held the interpreter 7-18 ms against
        # 2.7 ms blocks [see tests/station/test_callback_collections].
        gc.collect()
        self.freeze()
        if self._wasapi:
            try:
                self._open_wasapi(sd, settings)
            except ValueError as exc:
                self.close()
                raise _wasapi_failure(exc) from exc
            in_lat = input_latency(self._stream.latency)
        else:
            self._stream, in_lat = open_stream(functools.partial(self._make_stream, sd),
                                              self.input_device, self.blocksize)
        if in_lat != input_latency(self._stream.latency):
            logging.getLogger(__name__).info(
                "capture ring: input latency %.1f ms, %.1f ms on \"low\" and in the "
                "holdback; stream latency %s", input_latency(self._stream.latency) * 1e3,
                in_lat * 1e3, self._stream.latency)
        self.host_api = "Windows WASAPI" if self._wasapi else host_api_name(self._stream)
        self.timestamp_limitation = timestamp_limitation(self.host_api)
        if self.trace is not None:
            self.trace.timestamp_limitation = self.timestamp_limitation
            if self.host_api == 'ALSA':
                self.trace.air_at = self.air_at
        self._alsa_loss = None
        self._floor_loss = (rates.FloorLoss(self.blocksize, CARD_RATE_HZ)
                            if self.timestamp_limitation else None)
        if self.lat_provenance == "nominal":
            # PortAudio's reported buffering is deterministic, not a measurement
            # of converter alignment. Its WASAPI stamps cannot establish that
            # alignment, so do not feed their differences to the settling gate.
            self.lat = round(sum(self._stream.latency) * CARD_RATE_HZ)
            logging.getLogger(__name__).warning(
                "WASAPI transmit timing is nominal: offset %s samples from "
                "PortAudio's reported buffering; %s, so transmit indices are "
                "estimates until the station's tx_latency_ms is measured on "
                "this host", self.lat, self.timestamp_limitation)
        if self._wasapi:
            self._io.latch_on(sum(_XRUNS.values()), True)
        self._started_at = time.monotonic()
        # The window opens with the stream, on the opener: everything between here
        # and the station's poll thread -- hosts, PTC startup, the first listens --
        # once ran unbreathed, and the Air's startup burst all fell inside it.
        self._breathing.enter_context(gil.breathing())
        if self.trace is not None:
            self.trace.breathed = time.monotonic()
        if self._native:
            self._read_stop.clear()
            self._reader = threading.Thread(target=self._read, name="station-audio-reader",
                                            daemon=True)
            self._reader.start()
        try:
            self._stream.start()
        except Exception as exc:
            if not self._wasapi:
                self._read_stop.set()
                self._breathing.close()     # a stream that never ran holds no window
                raise
            # An exclusive endpoint left open stays busy for every later attempt.
            self.close()
            raise AudioError(f"WASAPI {self.policy.mode} stream start failed: {exc}") from exc

        allowed = STARTUP_DEADLINE_S + settling_s(self.blocksize)
        deadline = time.monotonic() + allowed
        while self.samples == 0 or (self.output_device is not None and self.lat is None):
            if self.failure is not None:
                self.close()
                raise self._failure()
            if time.monotonic() > deadline:
                self.close()
                raise AudioError(
                    f"the stream on {self.input_device!r}/{self.output_device!r} "
                    f"started but delivered nothing usable in {allowed:.1f} s. "
                    "Transmitting now would be calling into a channel we cannot hear.")
            time.sleep(0.002)

        if self.failure is not None:
            self.close()
            raise self._failure()
        self.holdback = self.blocksize + round(in_lat * CARD_RATE_HZ)

    def _make_stream(self, sd, latency, **options):
        duplex = self.output_device is not None
        stream, self._native = audio_io.open_stream(
            sd, self._io, self._callback if duplex else self._input_callback, duplex=duplex,
            device=(self.input_device, self.output_device) if duplex else self.input_device,
            latency=latency, samplerate=CARD_RATE_HZ, dtype="float32", channels=self.channels,
            **dict(options, blocksize=self.blocksize))
        return stream

    def detach(self, timeout: float = 2.0) -> bool:
        """Let go of a card that has left the computer; False if the host still holds it.

        The lanes, the sample index and the reader stay for `attach`.
        """
        self.away = True
        self.cancel_burst()
        stream, self._stream = self._stream, None
        if stream is None:
            return True
        closer = threading.Thread(target=audio_io.abandon_stream, args=(stream, self._io, self._native),
                                  name="station-audio-detach", daemon=True)
        closer.start()
        return join(closer, time.monotonic() + timeout)

    @leased
    def attach(self, find, timeout: float = 5.0) -> None:
        """Go on with the card that came back, on the same index and lanes.

        `find` names the input and output devices once PortAudio has listed them
        afresh. The time away is booked as air lost at the first new block, as the
        converter's own gaps are, and the ADC and DAC offset is measured again.
        """
        import sounddevice as sd
        sd._terminate()
        sd._initialize()
        self.input_device, self.output_device = find()
        with self._drain_lock:
            self._drain()
            if self._left_at is None:
                self._left_at = self._ahead
            self.failure = self.lat = self._dac = self._alsa_loss = self._stamp_shift = self._current = None
            self._own_cycles, self._step_counted = 0, (-10**12, 0)
            self._lat_samples, self._lat_restart, self._fit = [], 0, []
        self._stream, _ = open_stream(functools.partial(self._make_stream, sd),
                                      self.input_device, self.blocksize)
        self._stream.start()
        deadline = time.monotonic() + timeout + settling_s(self.blocksize)
        while self.lat is None and self.failure is None:
            if time.monotonic() > deadline:
                raise AudioError("the sound card came back but delivered nothing usable")
            time.sleep(0.002)
        if self.failure is not None:
            raise self._failure()
        self.away = False

    def _open_wasapi(self, sd, settings) -> None:
        try:
            self._stream = self._make_stream(sd, self._requested["latency"],
                                             extra_settings=settings, finished_callback=self._finished)
            self._admit_wasapi(sd)
        except Exception as exc:
            raise self.policy.open_error(sd, exc) from exc

    def _admit_wasapi(self, sd) -> None:
        duplex = self.output_device is not None
        self._negotiated = negotiated(self._stream, rate=CARD_RATE_HZ, channels=self.channels,
                                      blocksize=self.blocksize, duplex=duplex)
        native = native_stream_format(sd, self._stream, duplex=duplex)
        self._negotiated["native_format"] = native
        self.policy.admit(native, rate=CARD_RATE_HZ, channels=self.channels)
        if not self.blocksize:
            # Host-selected buffering: every block-sized allowance (TX notice,
            # holdback, loss thresholds) takes the largest buffer the host may hand over.
            self.blocksize = max(n for n in native["host_buffer_frames"] if n)

    def freeze(self) -> None:
        """Freeze what exists now for the stream's life. Hosts built after `open()`
        made each full collection on the Air 9-13 ms, held on the callback's time."""
        gc.freeze()
        self._frozen = True

    def breathe(self) -> None:
        """Nap this thread under the stream's breathing window, until `close()`.

        `open()` claims the window, and `gil.breathing` lets one thread claim it,
        so the thread that runs the readers joins it here; a stream never opened
        (a bench driving the callback itself) is claimed here instead. Scoped to
        one decode it left the readers around it uncovered and the capture lost
        about a thousand samples a listening cycle; held for the life of the
        stream it loses none at any ring depth [see core.gil,
        tests/core/test_capture_loss].
        """
        self._breathing.enter_context(gil.breathing())
        self._breathing.enter_context(gil.joined())
        if self.trace is not None and not self.trace.breathed:
            self.trace.breathed = time.monotonic()

    def close(self) -> None:
        # A stream that had already stopped must not pass for one we stopped.
        self.fault()
        self._closing = True
        deadline = time.monotonic() + self.close_budget_s
        try:
            self.operations.close(self.close_budget_s)
        finally:
            # A lease that outlives the budget still gives the window back, or the
            # hook, the short switch interval and every joiner's naps outlive the stream.
            self._breathing.close()
        if getattr(self, "_frozen", False):
            # A process may open many stations; what the last one froze and has
            # since dropped would otherwise never be collected.
            self._frozen = False
            gc.unfreeze()
        stream = self._stream
        if stream is None:
            self._read_stop.set()
            return
        if getattr(self, "_closing_stream", None) is not stream:
            self._closing_stream = stream
            self._close_errors = []

            def close():
                try:
                    if self._native:
                        audio_io.close_stream(stream, self._io, True)
                    else:
                        stream.stop()
                        stream.close()
                except BaseException as exc:
                    self._close_errors.append(exc)
                finally:
                    self._read_stop.set()

            self._close_thread = threading.Thread(target=close, name="station-audio-close", daemon=True)
            self._close_thread.start()
        if not join(self._close_thread, deadline):
            raise LeaseTimeout("station audio did not close")
        if self._reader is not None and not join(self._reader, deadline):
            raise LeaseTimeout("station audio reader did not stop")
        if self._close_errors:
            raise AudioError(f"station audio close failed: {self._close_errors[0]}")
        self._stream = None

    # -- the callback ------------------------------------------------------

    def _input_callback(self, indata, frames, t, status) -> None:
        self._callback(indata, None, frames, t, status)

    def _callback(self, indata, outdata, frames, t, status) -> None:
        """A card that can only call Python: the IO core's callback entered from
        here, and the block accounted at once. Never raises.

        sounddevice wraps this with `error=paAbort`, so an exception stops the
        stream permanently — no further callbacks — while `sample_now()` keeps
        extrapolating from the last timestamp against the wall clock. The arbiter
        would go on keying into a channel the station can no longer hear, which is
        precisely the silent-and-total failure this module exists to make loud. So
        a failure is stored and the stream keeps running; `open()` and every
        pre-key path check it.
        """
        try:
            audio_io.feed(self._io, self._frames(), indata, outdata, t, status, time.monotonic())
        except BaseException as exc:            # noqa: BLE001 — nothing may escape
            if outdata is not None:
                outdata[:] = 0.0
            self._failed(exc)
            return
        self._drain()

    def _read(self) -> None:
        try:
            while not self._read_stop.is_set():
                self._io.wait(0.1)
                self._drain()
            self._drain()
        except BaseException as exc:            # noqa: BLE001 — said, never swallowed
            self._failed(exc)

    def _reader_lag(self) -> float:
        """Seconds of what the card delivered that the reader has not read. A
        card that calls Python is read in its own callback, and has no reader."""
        return max(0, self._io.frames - self.samples) / CARD_RATE_HZ if self._native else 0.0

    def _caught_up(self, timeout: float) -> bool:
        """Wait for the books to reach what the card has played, or `timeout`."""
        if not self._native:
            return True
        target, deadline = self._io.frames, time.monotonic() + timeout
        while self.samples < target:
            if time.monotonic() >= deadline:
                return False
            time.sleep(_HOP_S)
        return True

    def catch_up(self, timeout: float = math.inf, cancelled=lambda: False) -> bool:
        """Wait for a late reader to read what the card has delivered. False if that
        takes longer than `timeout`; raises once the card or the reader has stopped."""
        began = time.monotonic()
        while (lag := self._reader_lag()) > READER_STALL_S:
            waited = time.monotonic() - began
            if waited >= timeout:
                return False
            if waited >= READER_LOST_S:
                raise AudioError(_behind(lag))
            if cancelled():
                raise BurstInvalidated("cancelled")
            self.check_callbacks()
            self._caught_up(min(0.05, timeout - waited))
        return True

    def _drain(self) -> None:
        """Account for every block the card has filled, oldest first."""
        with self._drain_lock:
            for block in audio_io.blocks(self._io):
                try:
                    self._block(*block)
                except BaseException as exc:    # noqa: BLE001 — the card plays on
                    self._failed(exc)

    def _failed(self, exc: BaseException) -> None:
        if self._wasapi:
            self._fault(f"the audio callback failed: {exc}")
        self.failure = exc

    def _failure(self) -> AudioError:
        if self._stream_fault is not None:
            return AudioError(f"audio timing is invalid: {self._stream_fault}; reopen the stream")
        return AudioError(f"the audio callback failed: {self.failure}")

    @property
    def _callback_at(self) -> float:
        """When the card last entered its callback, or when the stream opened."""
        entered = self._io.entered
        return self._started_at if math.isnan(entered) else entered

    @property
    def silent_s(self) -> float:
        """How long since the card last called."""
        return time.monotonic() - self._callback_at

    # -- WASAPI stream supervision -------------------------------------------

    def _fault(self, reason: str) -> None:
        """Latch a stream fault. Callable from any thread; waits on no lock,
        log or lane.

        The card's latch is the act: from the next block on the callback
        plays silence and books nothing, whatever Python is doing, and nothing
        clears it. Whoever holds PTT finds it by polling `fault()`. A latch
        the callback set first, on a status bit or a stamp, keeps its reason.
        """
        if self._stream_fault is None:
            # The reason is on the record before the card is told, so whoever
            # finds the latch finds why.
            latched = self._io.latched
            self._latched(_latch_reason(latched) if latched else reason)
            if not latched:
                self._io.mute()

    def _latched(self, reason: str) -> None:
        if self._stream_fault is None:
            self._stream_fault = AudioError(reason)
        if self.failure is None:
            # Where every host's pre-key checks already look.
            self.failure = self._stream_fault

    def _finished(self) -> None:
        # PortAudio's stream-finished callback: the stream stopped, and unless
        # this is our own close the device went away.
        if not self._closing:
            self._fault("the audio stream stopped; device removed")

    def fault(self) -> AudioError | None:
        """The latched WASAPI stream fault, or None. Other hosts never have one.

        Atomic reads and one clock compare, so the transmit supervisor asks
        on every pass. Stopped callbacks are found here because nothing else is
        left running to report them, and a latch the callback set is found here
        before the reader reaches its block.
        """
        if not self._wasapi:
            return None
        if self._stream_fault is None:
            if self._io.latched:
                self._latched(_latch_reason(self._io.latched))
            elif not self._closing:
                if time.monotonic() - self._callback_at > CALLBACKS_STOPPED_S:
                    self._fault("the audio callbacks stopped")
                elif (lag := self._reader_lag()) > READER_LOST_S:
                    self._fault(_behind(lag))
        return self._stream_fault

    def _watch(self, n0, flags, frames, t, entered, duplex) -> bool:
        """Record one WASAPI block. False for one the latch silenced."""
        latched = flags & audio_io.LATCHED
        if not latched or n0 == self._io.silent_from:
            # The block that latched is on the record, as its callback was.
            self._callback_frames[frames] = self._callback_frames.get(frames, 0) + 1
            for name, bit in _XRUNS.items():
                if flags & bit:
                    self._xruns[name] += 1
            self.overflows += bool(flags & audio_io.INPUT_OVERFLOW)
            self.underruns += bool(flags & audio_io.OUTPUT_UNDERFLOW)
            stamps = (t.currentTime, t.inputBufferAdcTime,
                      t.outputBufferDacTime if duplex else t.currentTime)
            if all(map(math.isfinite, stamps)) and self._stamps is not None:
                self._distributions["callback_interval_s"].add(entered - self._watched)
                self._backsteps["adc"] += t.inputBufferAdcTime < self._stamps[1]
                self._backsteps["dac"] += duplex and t.outputBufferDacTime < self._stamps[2]
            self._stamps = stamps
        self._watched = entered
        if latched:
            if self._stream_fault is None:
                self._latched(_latch_reason(self._io.latched))
            return False
        self._distributions["input_stamp_age_s"].add(t.currentTime - t.inputBufferAdcTime)
        if duplex:
            self._distributions["output_stamp_lead_s"].add(
                t.outputBufferDacTime - t.currentTime)
        return True

    def telemetry(self) -> dict | None:
        """What a WASAPI stream was asked for, what it negotiated and how it has
        run; None on other hosts. Stamp distributions are callback timestamps,
        not measured converter latency."""
        if not self._wasapi:
            return None
        fault = self.fault()
        return dict(
            schema=1, requested=self._requested, negotiated=self._negotiated,
            blocksize=self.blocksize, xruns=self._xruns.copy(), stamp_backsteps=self._backsteps.copy(),
            callback_frames={str(n): count for n, count in self._callback_frames.copy().items()},
            latency={name: dist.report() for name, dist in self._distributions.items()},
            timing_valid=fault is None,
            fault=None if fault is None else dict(sample=self._silent_from, **self.tx_fault()),
            timing_provenance="nominal" if self.timestamp_limitation else self.lat_provenance,
            converter_timing_proven=False, timestamp_limitation=self.timestamp_limitation,
            measured_lost_samples=self.lost, estimated_lost_samples=self.estimated_lost)

    def alive(self) -> None:
        """Raise if the card has stopped being trustworthy.

        Checked before a burst is armed, because a dead stream and a quiet band
        look identical from above.
        """
        if self._wasapi:
            if self.fault() is not None:
                raise self._failure()
            return
        if self.away:
            raise AudioError("the sound card's USB connection went away")
        if self.failure is not None:
            raise self._failure()
        if self._stream is not None and not self._stream.active:
            raise AudioError("the audio stream is no longer active")
        if (lag := self._reader_lag()) > READER_LOST_S:
            raise AudioError(_behind(lag))

    def _callback_stamp_shift(self, current: float, entered: float) -> float:
        # PortAudio's ALSA host stamps on each PCM's own clock: monotonic for
        # hw, dmix and dsnoop, CLOCK_REALTIME for null, pulse and jack. The
        # offset is latched from precise reads of fresh stamps to limit capture
        # index jumps from slow reads or intervening wall steps. Clocks closer
        # than 0.1 s (a box whose wall clock is not set yet) cannot be told apart
        # by one stamp's age: classify once, refreshing only wall-clock offsets.
        # Ages are as of the callback's entry, however late the reader is.
        candidate = None
        for _ in range(3):
            w0, m, w1 = time.time(), time.monotonic(), time.time()
            w0, w1, m = w0 - m + entered, w1 - m + entered, entered
            if 0 <= w1 - w0 < 1e-4:
                wall = (w0 + w1) / 2
                wall_age, mono_age = wall - current, m - current
                if abs(wall - m) >= .1:
                    if 0 <= wall_age < .05:
                        candidate = m - wall
                    elif 0 <= mono_age < .05:
                        candidate = 0.0
                elif self._stamp_shift is None:
                    self._stamp_shift = m - wall if abs(wall_age) < abs(mono_age) else 0.0
                elif self._stamp_shift != 0.0 and 0 <= wall_age < .05:
                    candidate = m - wall
                break
        if candidate is not None and (
                self._stamp_shift is None or abs(candidate - self._stamp_shift) > 1e-3):
            self._stamp_shift = candidate
        if self._stamp_shift is not None:
            return self._stamp_shift
        return m - w0 if abs(w0 - current) < abs(m - current) else 0.0

    @property
    def pending_loss(self) -> int:
        return self._alsa_loss.pending if self._alsa_loss is not None else 0

    def _block(self, n0, flags, stamps, entered, capture, sent) -> None:
        """Account for one block the card delivered, in order, whenever Python
        gets to it. `entered` is when its callback began; `sent` is what it
        played of the armed burst or stream [see `audio_io.blocks`]."""
        frames, duplex = capture.size, self.output_device is not None
        t = audio_io.Times(*stamps)
        if self._wasapi and not self._watch(n0, flags, frames, t, entered, duplex):
            return
        before_entered, self._entered = self._entered, entered
        before, self._gap = self._gap, (entered - before_entered if before_entered is not None else 0.0)
        shift = self._callback_stamp_shift(t.currentTime, entered)
        adc_time = t.inputBufferAdcTime + shift
        dac_time = t.outputBufferDacTime + shift if duplex else None
        overflow = bool(flags & audio_io.INPUT_OVERFLOW)
        if n0 > self.samples:
            # The reader was away longer than the card's rings are deep. The
            # frames passed uncounted by any lane, so every lane is told.
            dropped = n0 - self.samples
            self.lost += dropped
            self.lost_at.append((self.samples, dropped, self._gap))
            for lane in self._lanes:
                lane.resync(n0)
            self.notices.append(f"capture ring overflow at sample {self.samples}: "
                                f"{dropped} samples the reader never took")
            # What the card played in them is on no books either.
            if self._burst is not None or self._tx_stream is not None:
                self._tx_invalid = "the card's rings dropped blocks the books never saw"
            self.samples = n0 + frames
            self._failed(AudioError(f"the audio reader fell {dropped} samples behind the card"))
        self.samples = n0 + frames

        if overflow:
            self.overflows += 1
            for lane in self._lanes:
                lane.resync(n0)
            if n0 and before_entered is not None:
                # A flag on the stream's first callback is its start, not loss.
                # Over two devices PortAudio's ring fills while the callback
                # before is late, and the flag reaches the next one.
                self.notices.append(
                    f"input overflow at sample {n0}: air lost; this callback and the one "
                    f"before it entered {self._gap * 1e3:.2f} and {before * 1e3:.2f} ms after theirs")
        if flags & audio_io.OUTPUT_UNDERFLOW:
            self.underruns += 1
            burst = self._burst
            if burst is not None and 0 < self._emitted < len(burst[0]):
                # Only while samples are actually going out. The lead before
                # `at` and the tail after the last sample are not part of the
                # emission, and invalidating a burst that went out intact is
                # the wrong direction to be wrong.
                if self._gaps_ok:
                    self._gapped = True
                else:
                    self._tx_invalid = "an output underrun while the burst was in flight"
            stream = self._tx_stream
            if stream is not None and stream.emitted and not stream.drained:
                self._tx_invalid = "an output underrun while the stream was in flight"
        if duplex:
            # The card played this whatever follows, so it is booked first.
            self.callback_count += 1
            pcm = np.zeros(frames, np.float32)
            if sent is not None:
                self._account(n0, frames, pcm, *sent)

        ahead = adc_time - n0 / CARD_RATE_HZ
        silence = self._gap
        if self._left_at is not None:
            lost, lost_at = max(0, round((ahead - self._left_at) * CARD_RATE_HZ)), n0
            self._left_at, self._ahead = None, ahead
        elif self.host_api == "ALSA":
            if self._alsa_loss is None:
                self._alsa_loss = rates.AlsaLoss(self.blocksize, CARD_RATE_HZ)
            alsa = self._alsa_loss
            lost = alsa.update(ahead, self._ahead, n0, frames, overflow, silence)
            lost_at, silence = alsa.at, alsa.silence
            if lost:
                tail = rates.split_fit(self._fit, lost_at)
                if len(self._fit) > len(self._longest_fit):
                    self._longest_fit = self._fit
                self._fit = tail
        elif self._floor_loss is None:
            lost = rates.lost_step(ahead, self._ahead, self.blocksize, CARD_RATE_HZ)
            lost_at = n0
        else:
            # Padding can move either way by a whole period. Only the callback
            # clock can show a sustained gap against the delivered frame count.
            clock = t.currentTime - n0 / CARD_RATE_HZ if self._wasapi else ahead
            lost, lost_at = self._floor_loss.update(clock, n0, frames)
        if lost and self._wasapi:
            # Silence before anything that can wait, the log line included.
            self.estimated_lost += lost
            self._fault("uncertain timestamp gap")
            return
        if self.timestamp_limitation:
            if lost and not self.estimated_lost:
                logging.getLogger(__name__).warning(
                    "uncertain timestamp loss estimate at sample %s: %s samples; "
                    "%s; capture continues", lost_at, lost, self.timestamp_limitation)
            self.estimated_lost += lost
            lost = 0
        if lost:
            if self.host_api == "ALSA":
                self.air_at.append((lost_at, lost))
                self.air_lost += lost
            self.lost_at.append((lost_at, lost, silence))
        self.lost += lost
        own = self._current is not None and t.currentTime - self._current > frames / 2 / CARD_RATE_HZ
        self._own_cycles = self._own_cycles + 1 if own else 0
        self._current = t.currentTime
        if self._alsa_loss is None:
            missing, self._step_counted = rates.missing_air(
                n0, frames, lost, overflow, self._gap,
                fs=CARD_RATE_HZ, host_api=self.host_api,
                timestamp_limitation=self.timestamp_limitation,
                own_cycles=self._own_cycles, step_counted=self._step_counted)
            if missing:
                self.air_at.append((n0, missing))
                self.air_lost += missing
        if lost:
            for lane in self._lanes:
                if hasattr(lane, "fault"):
                    lane.fault(lost_at, "timestamp loss")
        self._ahead = ahead

        raw_adc = adc_time
        if self._wasapi and self._last is not None:
            # Keep the capture clock on delivered samples between callbacks.
            # Follow slow drift without jumping on a change of input padding.
            held, frame = self._last
            elapsed = (n0 - frame) / CARD_RATE_HZ
            drift = elapsed * rates.FloorLoss.DRIFT_PPM * 1e-6
            expected = held + elapsed
            adc_time = min(expected + drift, max(expected - drift, adc_time))
        self._last = (adc_time, n0)
        if duplex:
            dac = dac_time
            if self.timestamp_limitation and self._dac is not None:
                # WASAPI stamps the DAC as callback time plus queued padding, and
                # shared-mode padding falls a whole engine period at a time: a
                # callback early in the period stamps up to that period early,
                # never late. Hold the latest projection, letting it fall only as
                # fast as two clocks drift, so a burst's end waited out on one
                # anchor is not judged unreached on the next.
                held, frame = self._dac
                drift = 1 - rates.FloorLoss.DRIFT_PPM * 1e-6
                dac = max(dac, held + (n0 - frame) / CARD_RATE_HZ * drift)
            self._dac = (dac, n0)
        if lost:
            self._lat_restart = len(self._lat_samples)
        if duplex and self.lat is None and not flags & audio_io.PRIMING_OUTPUT:
            self._lat_samples.append(
                round((dac_time - adc_time) * CARD_RATE_HZ))
            if len(self._lat_samples) >= _LAT_MEDIAN_N:
                self.lat = self._settle_lat()

        # The fit uses the raw input anchor against its sample index, rather
        # than callback-entry time and its load-dependent delivery jitter.
        # It is only an estimate when timestamp_limitation is set: changing
        # capture age can bias that raw stamp even with an exact converter.
        if not self._fit or raw_adc - self._fit[-1][0] >= 1.0:
            self._fit.append((raw_adc, n0))

        # float32 at card rate, as the card delivered it. Converting to int16
        # was a 32768x scale error against `resample.from_card`, which takes
        # float in +/-1.0 — measured at 75% of samples on the rail, i.e. a
        # square wave, for every lane not running at the card rate. And scaling
        # by 32767 wraps above full scale: 1.02 became -32114.
        block = Block(adc_time, n0, capture)
        for lane in self._lanes:
            lane.push(block)

        if duplex:
            for lane in self._lanes:
                if hasattr(lane, 'push_tx'):
                    lane.push_tx(n0, pcm.copy())

        if self.trace is not None:
            self.trace.stamp(entered, time.monotonic(), t, frames, n0, audio_io.Status(flags))

    def _settle_lat(self) -> int | None:
        """The median, with the spread checked; None to go on measuring.

        A spread here is not noise to average away — it means the offset is not a
        constant on this hardware, and everything downstream assumes it is.

        A stream that ran dry and restarted comes back at another constant offset,
        and only what follows describes it: the FTDX10's codec on ALSA went from
        720 to 864 behind one 13 ms callback gap (2026-12-21).
        """
        since = self._lat_samples[self._lat_restart:]
        if (max(self._lat_samples) - min(self._lat_samples) > self.blocksize
                and _LAT_MEDIAN_N // 2 <= len(since) < len(self._lat_samples)
                and max(since) - min(since) <= self.blocksize):
            self._lat_samples, self._lat_restart = since, 0
            return None
        med = int(statistics.median(self._lat_samples))
        spread = max(self._lat_samples) - min(self._lat_samples)
        if spread > self.blocksize:
            raise AudioError(
                f"the ADC/DAC offset varies by {spread} samples over "
                f"{len(self._lat_samples)} callbacks (median {med}), so nothing sent "
                "could be timed. Close whatever is loading this computer or using "
                "the card, then start again; if it repeats, replug the card.")
        return med

    def _account(self, n0, frames, pcm, generation, source, offset, played, done) -> None:
        """Book what the card played of the armed burst or stream in this block.

        The card's output is zero unless something is armed for it. besra closes
        its output stream per burst because `sd.play` leaves a module-global
        stream open and a rig whose PTT follows audio then stays keyed after CAT
        has unkeyed. The invariant it protects is *nothing emitted between
        bursts*, not *no stream* — and the IO core keeps it while keeping the
        transmit index arithmetic.
        """
        pcm[offset:offset + played.size] = played
        got = played.size
        with self._lock:
            stream = self._tx_stream
            if stream is not None and generation == stream.generation:
                if got:
                    stream.progress = stream._account(got, n0 + self.loop_lat + offset)
                if not done and offset + got < frames:
                    if stream.starved_at is None:
                        stream.starved_at = n0
                    if stream.emitted and stream.idle == "fault":
                        self._tx_invalid = "the transmit stream ran dry mid-transmission"
                else:
                    stream.starved_at = None
            elif self._burst is not None and generation == self._burst_generation and got:
                if self._reserved and source != self._consumed:
                    self._tx_invalid = (f"the card took sample {source} of the burst "
                                        f"after {self._consumed}")
                self._consumed += got
                self._emitted = source + got

    # -- the clock ---------------------------------------------------------

    def sample_now(self) -> float:
        """Where the capture is, interpolated from the last block's ADC timestamp.

        With converter stamps this avoids callback-entry delivery jitter (3 ms
        rms — a whole PACTOR bit). On WASAPI the anchor follows delivered
        frames with a drift allowance. Its capture age remains unknown.
        """
        if self._last is None:
            return 0.0
        t0, n0 = self._last
        return n0 + (time.monotonic() - t0) * CARD_RATE_HZ

    def cut_now(self) -> float:
        """Where a transmission stopped now ends: `sample_now()`, held at a
        stream fault because the output has been silent since."""
        now = self.sample_now()
        return now if self._stream_fault is None else min(now, self._silent_from)

    @property
    def _out_end(self) -> int:
        """Capture index the output went silent from, or the card's frame count."""
        silent = self._io.silent_from
        return self._io.frames if silent is None else silent

    @property
    def _silent_from(self) -> int:
        return self._out_end + (self.loop_lat or 0)

    def tx_fault(self) -> dict | None:
        """The marker a submitted-TX recording carries after a stream fault: its
        lane may hold a block from this capture index that never reached the output."""
        fault = self.fault()
        return None if fault is None else dict(reason=str(fault), not_sent_from=self._out_end)

    def disarm(self) -> None:
        """Drop whatever is armed without waiting on anything: plain stores, for
        containing a faulted stream. `cancel_burst` settles the books afterwards."""
        self._io.cancel(self._generation)
        stream = self._tx_stream
        self._burst = self._tx_stream = None
        if stream is not None:
            stream.close()

    def dac_time(self, output_frame: int) -> float:
        if self._dac is None:
            raise AudioError("no DAC clock anchor")
        timestamp, frame = self._dac
        return timestamp + (output_frame - frame) / CARD_RATE_HZ

    def dac_frame_at(self, timestamp: float) -> float:
        if self._dac is None:
            raise AudioError("no DAC clock anchor")
        anchor, frame = self._dac
        return frame + (timestamp - anchor) * CARD_RATE_HZ

    @leased
    def wait_until_dac(self, output_frame: int, *, healthy: bool = False,
                       deadline: float | None = None, cancelled=None) -> None:
        while True:
            if cancelled is not None and cancelled():
                raise BurstInvalidated("cancelled")
            if healthy:
                self.check_callbacks()
            if time.monotonic() >= self.dac_time(output_frame):
                return
            if deadline is not None and time.monotonic() >= deadline:
                raise BurstInvalidated("audio wait deadline expired")
            time.sleep(_HOP_S)

    def clock_ppm(self) -> tuple[float, float]:
        """(ppm, 1 sigma) of the capture clock against the system clock.

        Read beside `lost`, which is what `preflight` does: a slope past a few
        tens of ppm is a shortfall this fit cannot tell from a crystal.
        When `timestamp_limitation` is set, this fits delivery timing, not the
        converter; the result is an estimate, regardless of loss or fit sigma.
        """
        points = max(self._fit, getattr(self, '_longest_fit', ()), key=len)
        return rates.rate_fit(points, CARD_RATE_HZ)

    @leased
    def wait_until(self, card_index: int, *, healthy: bool = False,
                   deadline: float | None = None, cancelled=None) -> None:
        """Block until the card has delivered `card_index`, in short hops."""
        while self.sample_now() < card_index:
            if cancelled is not None and cancelled():
                raise BurstInvalidated("cancelled")
            if healthy:
                self.check_callbacks()
            if deadline is not None and time.monotonic() >= deadline:
                raise BurstInvalidated("audio wait deadline expired")
            time.sleep(_HOP_S)
        if healthy:
            self.check_callbacks()

    def check_callbacks(self) -> None:
        self.alive()
        # Allow one block, negotiated output buffering, and the measured
        # callback delivery margin. The FT-891 input run is still pending.
        latency = (self.lat or 0) / CARD_RATE_HZ
        if self._stream is not None:
            reported = self._stream.latency
            latency = reported[1] if isinstance(reported, tuple) else reported
        timeout = self.blocksize / CARD_RATE_HZ + latency + CALLBACK_JITTER_ALLOWANCE_S
        if time.monotonic() - self._callback_at > timeout:
            raise BurstDamaged("output callbacks stopped")

    def _frames(self) -> int:
        """Frames the card has delivered. `samples` is that count as of the last
        block accounted, and a burst armed against a stale one would aim at
        frames already played."""
        return max(self.samples, self._io.frames)

    def _arm(self, arm, at: int, earliest: Callable[[], int], lead: int):
        """`arm(output frame, generation)` at capture index `at`, or the earliest
        the card can still meet; `lead` is capture minus output index. The card
        refuses a frame it has passed, and then the earliest moves on, and
        refuses everything once its output has latched silent."""
        while True:
            at = max(at, earliest())
            self._generation += 1
            if (armed := arm(at - lead, self._generation)) not in (False, None):
                return at, armed
            if latched := self._io.latched:
                raise AudioError(f"the card's output is latched silent: {_latch_reason(latched)}")

    def callback_age(self) -> float:
        """How stale the newest block on the books is: the card stopping and
        the reader stopping look the same to whoever reads them."""
        return max(time.monotonic() - self._callback_at, self._reader_lag())

    # -- transmit ----------------------------------------------------------

    @leased
    def arm_burst(self, audio: np.ndarray, at: int, *, gaps_ok: bool = False) -> int:
        """Schedule `audio` so its first sample reaches the DAC as capture index
        `at` reaches the ADC. Returns the DAC capture index actually used;
        the on-air index is that index plus `tx_latency_n`.

        The lead is the ADC->DAC offset plus `arm_notice` — not
        `holdback`, which is a *reader's* constant and on this machine is 10986
        samples against an offset of 1152. A request that cannot be met is clamped
        forward and the real index returned, because a caller that records where it
        asked for the carrier rather than where it went has recorded nothing.

        The card takes the burst whole from one atomic slot, so a callback
        landing mid-arm emits either the previous burst or this one.

        With `gaps_ok` an underrun leaves the burst valid and is told in `tx_lost_s`: what
        follows the gap goes out whole, and late by its length.
        """
        if self._wasapi:
            self.alive()
        if self.output_device is None:
            raise AudioError("capture-only audio cannot transmit")
        buf = np.asarray(audio, np.float32)
        lead = self.lat or 0
        with self._lock:
            at, _ = self._arm(lambda frame, generation: self._io.arm(buf, frame, generation), at,
                              lambda: self._frames() + lead + arm_notice(self.blocksize), lead)
            self._tx_invalid = None
            self._reserved = False
            self._consumed = self._emitted = 0
            self._gaps_ok, self._gapped, self.tx_lost_s = gaps_ok, False, None
            self._due = self.dac_time(at - lead) if gaps_ok else 0.0
            self._burst, self._burst_generation = (buf, at), self._generation
            return at

    @leased
    def reserve_burst(self, audio: np.ndarray, at: int, deadline: int) -> int:
        """Reserve an on-air capture index only when the keyed interval fits.

        Both `at` and the returned index are on-air; `deadline` is the key's
        capture-clock deadline, so the fit check removes TX latency.
        """
        if self._wasapi:
            self.alive()
        if self.output_device is None:
            raise AudioError("capture-only audio cannot transmit")
        buf = np.asarray(audio, np.float32)
        lead = self.loop_lat

        def arm(frame, generation):
            actual = frame + lead
            if actual - self.tx_latency_n + len(buf) + round(0.1 * CARD_RATE_HZ) > deadline:
                exc = BurstInvalidated("reserved burst exceeds keyed deadline")
                exc.displacement = actual - at
                raise exc
            return self._io.arm(buf, frame, generation)
        with self._lock:
            actual, _ = self._arm(arm, at, lambda: self._frames() + lead + arm_notice(self.blocksize), lead)
            self._tx_invalid = None
            self._consumed = self._emitted = 0
            self._reserved = True
            self._burst, self._burst_generation = (buf, actual), self._generation
            return actual

    @leased
    def arm_stream(self, at: int, capacity: int) -> TxStream:
        """Open a transmission of no fixed length, its first sample at capture index
        `at` or the earliest this card can still meet. Write to what comes back;
        `finish_burst` ends it, as it ends a burst.
        """
        if self._wasapi:
            self.alive()
        if self.output_device is None:
            raise AudioError("capture-only audio cannot transmit")
        lead = self.loop_lat
        with self._lock:
            at, feed = self._arm(lambda frame, generation: self._io.arm_feed(frame, generation, capacity),
                                 at, lambda: self._frames() + lead + arm_notice(self.blocksize), lead)
            stream = TxStream(at, capacity, feed, self._generation)
            self._tx_invalid = None
            self._tx_stream = stream
        return stream

    def burst_done(self) -> bool:
        stream = self._tx_stream
        if stream is not None:
            return stream.drained
        burst = self._burst
        return burst is None or self._emitted >= len(burst[0])

    @leased
    def cancel_burst(self) -> None:
        """Drop an armed burst that never keyed. Emits nothing and records nothing."""
        with self._lock:
            self._io.cancel(self._generation)
            self._burst = None
            stream, self._tx_stream = self._tx_stream, None
            if stream is not None:
                stream.close()
            self._emitted = self._consumed = 0
            self._tx_invalid = None
            self._reserved = False

    @leased
    def finish_burst(self) -> int:
        """Stop emitting, flush every lane past our own carrier, and report where.

        Advancing the lanes here is the one place that knows the sample index, so
        half-duplex is enforced once — replacing besra's `muted` flag and shrike's
        per-session flush with one mechanism.
        """
        # What the card has played is on the books before they are read, or
        # the reader that keeps them is late and this transmission says so.
        stuck = not self._caught_up(READER_STALL_S)
        with self._lock:
            self._io.cancel(self._generation)
            burst, self._burst = self._burst, None
            stream, self._tx_stream = self._tx_stream, None
            invalid, self._tx_invalid = self._tx_invalid, None
            if stuck:
                invalid = invalid or "the audio reader stopped keeping the books"
            if self._gapped and burst is not None:
                self.tx_lost_s = max(0.0, self.dac_time(burst[1] - (self.lat or 0)) - self._due)
            self._gaps_ok = self._gapped = False
            reserved = self._reserved
            if self._reserved and burst is not None and not stuck:
                self.check_callbacks()
                if self._consumed != len(burst[0]):
                    invalid = invalid or (f"the card took {self._consumed} of "
                                          f"{len(burst[0])} samples before the burst ended")
                elif time.monotonic() < self.dac_time(
                        burst[1] - self.loop_lat + len(burst[0])):
                    invalid = invalid or "the burst ended before its last sample reached the DAC"
            self._reserved = False
        end = (burst[1] + len(burst[0])) if burst is not None else int(self.samples)
        if burst is not None and not reserved:
            end += self.tx_latency_n
        if stream is not None:
            stream.close()
            end = stream.end
        for lane in self._lanes:
            lane.flush_to(end)
        if invalid:
            raise BurstDamaged(f"{invalid} — what went out is not what was composed.")
        return end


class ReplayAudio:
    """The same lane interface, fed from a recording.

    This is how the transmit-adjacent code is exercised without a transmitter:
    the whole station runs, four lanes decode, four host ports accept, and no
    device is opened.

    A recording is whatever it was stored as — usually 16-bit PCM — and the card
    delivers float32 in [-1, 1]. Converting here rather than at each lane is what
    makes the substitution honest: a replay that handed out integer PCM would put
    audio 32768× hot into every decoder, and `resample.from_card` scales by 32768
    again on the way to ARDOP's 12 kHz, so besra's lane saw nothing but rails. A
    decoder tuned against that is tuned against a signal no card produces.

    With ``realtime`` the samples come no faster than a card's, for the modems
    that time a contact by the wall clock.
    """

    def __init__(self, samples: np.ndarray, *, blocksize: int = BLOCKSIZE,
                 realtime: bool = False) -> None:
        self.samples_in = _to_card_scale(samples)
        self.realtime = realtime
        self.ready: Callable[[], bool] | None = None
        self._began: float | None = None
        self.blocksize = blocksize
        self.samples = 0
        self.holdback = 0        # a file has no blocks to hold back for
        self.lat = 0
        self.loop_lat = 0
        self._lock = threading.RLock()
        self._tx_stream = None
        self._stream_output = []
        self.tx_latency_n = 0
        self.underruns = self.overflows = 0
        self.tx_lost_s, self.air_lost = None, 0
        self._lanes: list[Lane] = []
        self._i = 0
        self._reserved = False
        self._pending: tuple[np.ndarray, int] | None = None
        #: (card index, samples) for every burst the station would have sent.
        self.transmitted: list[tuple[int, np.ndarray]] = []

    def subscribe(self, lane: Lane, *, removable=False) -> Lane:
        return _subscribe(self, lane, removable)

    def unsubscribe(self, lane: Lane, *, timeout=None) -> None:
        _unsubscribe(self, lane, timeout)

    def drop_lane(self, lane: Lane) -> None:
        _drop_lane(self, lane)

    def open(self) -> None:
        return None

    def freeze(self) -> None:
        return None

    def breathe(self) -> None:
        return None

    def close(self) -> None:
        return None

    def _ahead(self, target: int, now: float | None = None) -> float:
        """Seconds until the card reaches target, on the shared replay clock."""
        if not self.realtime:
            return 0.0
        if self.ready is not None and not self.ready():
            self._began = None
            return math.inf
        if now is None:
            now = time.monotonic()
        if self._began is None:
            self._began = now - self.samples / CARD_RATE_HZ
        return self._began + target / CARD_RATE_HZ - now

    def pump(self, blocks: int = 1, *, catch_up: bool = False) -> int:
        """Extra blocks must already be due at the start of the tick."""
        cutoff = time.monotonic() if catch_up and self.realtime else None
        sent = 0
        while blocks > 0 or cutoff is not None:
            with self._lock:
                if self.exhausted():
                    break
                # Past the tape's end the clock still runs for the burst in flight;
                # a zero-length step there spins and starves its sender.
                left = len(self.samples_in) - self._i
                target = self.samples + (min(self.blocksize, left) if left else self.blocksize)
                ahead = self._ahead(target, cutoff if blocks <= 0 else None)
                if ahead == math.inf or (blocks <= 0 and ahead > 0):
                    break
                blocks -= 1
                if ahead <= 0:
                    self._advance(target)
                    sent += 1
                    continue
            time.sleep(ahead)
            with self._lock:
                # A transmitter waiting for its DAC may have advanced the same clock.
                if self.samples < target and not self.exhausted():
                    if self._ahead(target) > 0:
                        break
                    self._advance(target)
                    sent += 1
        return sent

    def _advance(self, target):
        count = min(target - self.samples, len(self.samples_in) - self._i)
        if count > 0:
            chunk = self.samples_in[self._i:self._i + count]
            block = Block(self.samples / CARD_RATE_HZ, self.samples,
                          np.asarray(chunk, np.float32))
            for lane in self._lanes:
                lane.push(block)
            self._i += count
        stream = self._tx_stream
        if stream is not None:
            start = max(self.samples, stream.at)
            if target > start:
                got = stream._read(target - start)
                if len(got):
                    self._stream_output.append((start, got.copy()))
                    stream._emitted(len(got), start)
                if len(got) < target - start and not stream.closed:
                    if stream.starved_at is None:
                        stream.starved_at = start + len(got)
                else:
                    stream.starved_at = None
        self.samples = target

    def exhausted(self) -> bool:
        # A burst or stream in flight at the tape's end still completes its over.
        with self._lock:
            return (self._i >= len(self.samples_in)
                    and self._pending is None and self._tx_stream is None)

    def sample_now(self) -> float:
        return float(self.samples)

    def wait_until(self, card_index: int, *, healthy: bool = False,
                   deadline: float | None = None, cancelled=None) -> None:
        while True:
            if cancelled is not None and cancelled():
                raise BurstInvalidated("cancelled")
            with self._lock:
                if self.samples >= card_index:
                    return
                if deadline is not None and time.monotonic() >= deadline:
                    raise BurstInvalidated("audio wait deadline expired")
                target = min(card_index, self.samples + self.blocksize)
                ahead = self._ahead(target)
                if ahead <= 0:
                    self._advance(target)
            # Let the station poll lanes between blocks, outside the audio lock.
            time.sleep(min(max(ahead, 0), .005))

    def wait_until_dac(self, output_frame: int, *, healthy: bool = False,
                       deadline: float | None = None, cancelled=None) -> None:
        self.wait_until(output_frame, healthy=healthy, deadline=deadline, cancelled=cancelled)

    def check_callbacks(self) -> None:
        return None

    # -- transmit, recorded rather than emitted ----------------------------
    #
    # A replay has no transmitter, but it does have an answer to "what would this
    # station have sent?" — which lets a whole ARQ
    # exchange be checked against a recording with no radio in the room. So the
    # burst is kept rather than dropped, and the lanes are still advanced past it,
    # because half-duplex is a property of the protocol rather than of the card.

    def arm_burst(self, audio: np.ndarray, at: int, *, strict_at=False, gaps_ok=False) -> int:
        with self._lock:
            if strict_at and at < self.samples:
                raise BurstInvalidated("requested burst index has passed")
            at = max(at, int(self.samples))
            self._reserved = False
            self._pending = (np.asarray(audio, np.float32).copy(), at)
            return at

    def reserve_burst(self, audio: np.ndarray, at: int, deadline: int) -> int:
        with self._lock:
            actual = max(at, int(self.samples))
            if actual + len(audio) + round(0.1 * CARD_RATE_HZ) > deadline:
                exc = BurstInvalidated("reserved burst exceeds keyed deadline")
                exc.displacement = actual - at
                raise exc
            self.arm_burst(audio, actual)
            self._reserved = True
            return actual

    def arm_stream(self, at: int, capacity: int) -> TxStream:
        with self._lock:
            self._tx_stream = TxStream(max(at, int(self.samples)), capacity)
            self._stream_output = []
            return self._tx_stream

    def alive(self) -> None:
        return None

    def burst_done(self) -> bool:
        with self._lock:
            if self._tx_stream is not None:
                return self._tx_stream.drained
            return self._pending is None or self.samples >= self._pending[1] + len(self._pending[0])

    def cancel_burst(self) -> None:
        with self._lock:
            self._pending = None
            self._reserved = False
            if self._tx_stream is not None:
                self._tx_stream.close()
            self._tx_stream = None
            self._stream_output = []

    def finish_burst(self) -> int:
        with self._lock:
            pending, self._pending = self._pending, None
            stream, self._tx_stream = self._tx_stream, None
            reserved, self._reserved = self._reserved, False
            end = self.samples
            invalid = False
            if pending is not None:
                buf, at = pending
                end = at + len(buf)
                invalid = reserved and self.samples < end
                if not invalid:
                    self.transmitted.append((at, buf))
            if stream is not None:
                stream.close()
                end = stream.end
                self.transmitted.extend(self._stream_output)
                self._stream_output = []
            for lane in self._lanes:
                lane.flush_to(end)
            if invalid:
                raise BurstInvalidated("reserved burst has not completed")
            return end
