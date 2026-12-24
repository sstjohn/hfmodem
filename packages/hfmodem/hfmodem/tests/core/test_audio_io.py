# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The audio IO callback runs without the interpreter, so a held GIL costs no samples.

`_dsp.AudioCard` stands in for the host: a native thread that calls a PortAudio
callback once a block and, like CoreAudio on overload, skips every cycle a late
callback ran through. Against a Python callback a 20 ms hold of the GIL is seven
skipped 128-frame cycles; against `AudioIo`'s own callback it is none.
"""
import ctypes
import gc
import sys
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hfmodem.core import audio_io
from hfmodem.shrike import onair

_dsp = pytest.importorskip("hfmodem.core._dsp")
BLOCK, FS, LATENCY = 128, 48000, 1152


class _Times(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double)
                for name in ("inputBufferAdcTime", "currentTime", "outputBufferDacTime")]


_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong,
                             ctypes.POINTER(_Times), ctypes.c_ulong, ctypes.c_void_p)


class _Stream:
    """The stream of a host whose device is an `AudioCard`."""

    blocksize, latency, device = BLOCK, (0.0, LATENCY / FS), (0, 0)

    def __init__(self, callback, userdata=0):
        self._callback, self._userdata = callback, userdata

    def start(self):
        self.card = _dsp.AudioCard(self._callback, self._userdata, BLOCK, FS, LATENCY)

    def stop(self):
        self.card.close()

    def close(self, ignore_errors=True):
        pass


def _python_host():
    """A `sounddevice` that can only call Python, through a C trampoline."""
    def stream(callback, **_):
        def trampoline(indata, outdata, frames, times, status, _user):
            block = lambda address: np.frombuffer(
                (ctypes.c_float * frames).from_address(address), np.float32).reshape(-1, 1)
            callback(block(indata), block(outdata), frames, times.contents,
                     NS(input_underflow=bool(status & 1), input_overflow=bool(status & 2),
                        output_underflow=bool(status & 4), priming_output=False))
            return 0
        made = _Stream(None)
        made._keep = _CALLBACK(trampoline)
        made._callback = ctypes.cast(made._keep, ctypes.c_void_p).value
        return made
    return NS(Stream=stream)


def _native_host(stream=_Stream):
    """A `sounddevice` whose streams also take a C callback, as the real one's do."""
    class _StreamBase:
        def __new__(cls, kind, callback, userdata, wrap_callback, **_):
            return stream(callback, userdata)

    class Stream(_StreamBase):
        pass

    class InputStream(_StreamBase):
        pass

    return NS(Stream=Stream, InputStream=InputStream, _ffi=NS(cast=lambda _type, address: address))


def _hold_gil(seconds):
    # PyDLL calls keep the GIL, which is the point.
    if sys.platform == "win32":
        ctypes.PyDLL("kernel32").Sleep(round(seconds * 1e3))
    else:
        ctypes.PyDLL(None).usleep(round(seconds * 1e6))


def _session(monkeypatch, host):
    """Three bursts on a raster through `transmit`, the GIL held 20 ms before
    and inside each. Returns the stream, its card and where each burst landed."""
    monkeypatch.setitem(sys.modules, "sounddevice", host)
    live = onair._LiveInput("card", "card", blocksize=BLOCK)
    burst = np.linspace(0.1, 0.9, 2400, dtype=np.float32)
    landed = []
    try:
        card = live._stream.card
        base = live.samples + FS // 4
        stalls = threading.Thread(target=lambda: [
            (time.sleep(0.03), _hold_gil(0.02)) for _ in range(12)])
        stalls.start()
        for k in range(3):
            first, end = live.transmit(burst, at=base + k * FS // 5)
            landed.append((first, live.emitted))
        stalls.join()
        heard = live.read(landed[-1][0] + burst.size + BLOCK - live.pos)
    finally:
        live.close()
    return live, card, burst, landed, heard


def test_a_held_gil_costs_the_native_callback_no_samples(monkeypatch):
    live, card, burst, landed, heard = _session(monkeypatch, _native_host())
    assert card.skipped == 0
    assert (live.lost, live.xruns, live.underruns) == (0, 0, 0)
    assert live.samples == card.cycles * BLOCK
    for first, emitted in landed:
        assert emitted == ("sent", first, first + burst.size)
        np.testing.assert_array_equal(heard[first:first + burst.size], burst)
        assert not heard[first - BLOCK:first].any()


def test_the_same_hold_costs_a_python_callback_whole_cycles(monkeypatch):
    live, card, *_ = _session(monkeypatch, _python_host())
    assert not live._native
    assert card.skipped >= 12 * 5
    assert live.lost >= card.skipped * BLOCK // 2


@pytest.mark.parametrize("make", [audio_io.PyIo, _dsp.AudioIo], ids=["python", "native"])
def test_a_burst_lands_on_its_frame_and_stops_when_cancelled(make):
    io = make(1, 1, 4096)
    burst = np.arange(1, 301, dtype=np.float32)
    io.arm(burst, 200, 1)
    out, blocks = np.empty((BLOCK, 1), np.float32), []
    for k in range(5):
        if k == 3:
            io.cancel(1)
        audio_io.feed(io, k * BLOCK, np.full((BLOCK, 1), k, np.float32), out,
                      NS(inputBufferAdcTime=k, currentTime=k + .5, outputBufferDacTime=k + 1),
                      NS(input_underflow=False, input_overflow=k == 2, output_underflow=False),
                      100.0 + k)
        blocks.append(out[:, 0].copy())
    played = np.concatenate(blocks)
    assert io.frames == 5 * BLOCK
    np.testing.assert_array_equal(played[200:3 * BLOCK], burst[:3 * BLOCK - 200])
    assert not played[:200].any() and not played[3 * BLOCK:].any()
    popped = list(audio_io.blocks(io))
    assert [(n0, flags, stamps, now) for n0, flags, stamps, now, _, _ in popped] == [
        (k * BLOCK, 2 * (k == 2), (k, k + .5, k + 1), 100.0 + k) for k in range(5)]
    assert all((capture == k).all() and capture.size == BLOCK
               for k, (*_, capture, _) in enumerate(popped))
    sent = [block[-1] for block in popped]
    assert sent[0] is None and sent[3] is None and sent[4] is None
    for k, (generation, source, offset, samples, done) in ((1, sent[1]), (2, sent[2])):
        assert (generation, source, offset, done) == (
            1, max(0, k * BLOCK - 200), max(0, 200 - k * BLOCK), False)
        np.testing.assert_array_equal(samples, burst[source:source + samples.size])


@pytest.mark.parametrize("make", [audio_io.PyIo, _dsp.AudioIo], ids=["python", "native"])
def test_a_burst_ending_inside_a_block_is_done_in_that_block(make):
    io = make(1, 1, 4096)
    io.arm(np.ones(100, np.float32), 150, 7)
    out = np.empty((BLOCK, 1), np.float32)
    times = NS(inputBufferAdcTime=0, currentTime=0, outputBufferDacTime=0)
    status = NS(input_underflow=False, input_overflow=False, output_underflow=False)
    for k in range(3):
        audio_io.feed(io, k * BLOCK, np.zeros((BLOCK, 1), np.float32), out, times, status, 0.0)
    sent = [block[-1] for block in audio_io.blocks(io)]
    assert sent[0] is None and sent[2] is None
    generation, source, offset, samples, done = sent[1]
    assert (generation, source, offset, samples.size, done) == (7, 0, 22, 100, True)


def _run(io, blocks, n0=0, stamps=lambda k: (k, k, k), flags=lambda k: 0):
    """`blocks` callbacks from frame `n0`; what each played, and what Python reads of them."""
    played = []
    for k in range(blocks):
        out = np.ones((BLOCK, 1), np.float32)
        adc, current, dac = stamps(k)
        io.feed(n0 + k * BLOCK, np.zeros((BLOCK, 1), np.float32), out, adc, current, dac,
                flags(k), 0.0)
        played.append(out[:, 0])
    return np.concatenate(played), list(audio_io.blocks(io))


@pytest.mark.parametrize("make", [audio_io.PyIo, _dsp.AudioIo], ids=["python", "native"])
def test_a_feed_plays_what_is_written_says_where_it_ran_dry_and_ends_once_closed(make):
    io = make(1, 1, 4096)
    feed = io.arm_feed(200, 3, 1024)
    assert feed.write(np.arange(1, 101, dtype=np.float32))
    assert not feed.write(np.ones(1000, np.float32)) and feed.queued == 100
    played, popped = _run(io, 3)
    np.testing.assert_array_equal(played[200:300], np.arange(1, 101))
    assert not played[:200].any() and not played[300:].any()
    sent = [block[-1] for block in popped]
    assert sent[0] is None
    generation, source, offset, samples, done = sent[1]
    assert (generation, source, offset, samples.size, done) == (3, 0, 72, 56, False)
    generation, source, offset, samples, done = sent[2]
    # Short of the block's end and not done: it ran dry.
    assert (generation, source, offset, samples.size, done) == (3, 56, 0, 44, False)
    assert feed.write(np.full(10, 7, np.float32))
    feed.close()
    played, popped = _run(io, 2, 3 * BLOCK)
    np.testing.assert_array_equal(played[:10], 7)
    assert not played[10:].any()
    assert popped[0][-1][1:3] == (100, 0) and popped[0][-1][4] is True
    assert popped[1][-1] is None


@pytest.mark.parametrize("make", [audio_io.PyIo, _dsp.AudioIo], ids=["python", "native"])
def test_a_feed_armed_behind_the_card_is_refused(make):
    io = make(1, 1, 4096)
    _run(io, 2)
    assert io.arm_feed(BLOCK, 1, 64) is None
    assert io.arm_feed(2 * BLOCK, 2, 64) is not None


@pytest.mark.parametrize("make", [audio_io.PyIo, _dsp.AudioIo], ids=["python", "native"])
@pytest.mark.parametrize("cause", ["flag", "non-finite", "backstep"])
def test_a_latch_silences_the_block_that_calls_for_it_and_every_one_after(make, cause):
    io = make(1, 1, 4096)
    io.latch_on(audio_io.INPUT_OVERFLOW | audio_io.OUTPUT_UNDERFLOW, True)
    io.arm(np.ones(10 * BLOCK, np.float32), 0, 1)
    stamps = {"flag": lambda k: (k, k, k + 1),
              "non-finite": lambda k: (k, float("nan") if k == 2 else k, k + 1),
              "backstep": lambda k: (k if k != 2 else -1, k, k + 1)}[cause]
    played, popped = _run(io, 5, stamps=stamps,
                          flags=lambda k: audio_io.INPUT_OVERFLOW * (k == 2 and cause == "flag"))
    assert played[:2 * BLOCK].all() and not played[2 * BLOCK:].any()
    assert io.latched == {"flag": audio_io.INPUT_OVERFLOW, "non-finite": audio_io.NON_FINITE,
                          "backstep": audio_io.BACKSTEP}[cause]
    assert io.silent_from == 2 * BLOCK
    assert [bool(flags & audio_io.LATCHED) for _, flags, *_ in popped] == [False] * 2 + [True] * 3
    assert all(sent is None for *_, sent in popped[2:])
    assert io.mute() == 2 * BLOCK and io.latched != audio_io.MUTED


@pytest.mark.parametrize("make", [audio_io.PyIo, _dsp.AudioIo], ids=["python", "native"])
def test_mute_silences_from_the_next_block_and_says_where(make):
    io = make(1, 1, 4096)
    io.arm(np.ones(10 * BLOCK, np.float32), 0, 1)
    played, _ = _run(io, 2)
    assert np.isnan(make(1, 1, 64).entered) and io.entered == 0.0
    assert io.mute() == 2 * BLOCK and io.latched == audio_io.MUTED
    played, popped = _run(io, 2, 2 * BLOCK)
    assert not played.any() and io.silent_from == 2 * BLOCK
    assert all(flags & audio_io.LATCHED and sent is None for _, flags, *_, sent in popped)


@pytest.mark.parametrize("make", [audio_io.PyIo, _dsp.AudioIo], ids=["python", "native"])
def test_a_latched_card_refuses_every_burst_and_feed(make):
    io = make(1, 1, 4096)
    io.mute()
    assert io.arm(np.ones(8, np.float32), 4 * BLOCK, 1) is False
    assert io.arm_feed(4 * BLOCK, 2, 64) is None


def test_each_reader_that_waits_is_the_one_woken():
    io = _dsp.AudioIo(1, 1, FS)
    first = threading.Thread(target=lambda: io.wait(0.01))
    first.start()
    first.join()
    took = []

    def second():
        began = time.monotonic()
        io.wait(2.0)
        took.append(time.monotonic() - began)
    reader = threading.Thread(target=second)
    reader.start()
    time.sleep(0.05)
    io.feed(0, np.zeros(BLOCK, np.float32), np.zeros(BLOCK, np.float32), 0.0, 0.0, 0.0, 0,
            time.monotonic())
    reader.join(5)
    assert took and took[0] < 0.5


def test_a_full_ring_drops_whole_blocks_and_counts_them():
    io = _dsp.AudioIo(1, 0, 256)
    times = NS(inputBufferAdcTime=0, currentTime=0, outputBufferDacTime=0)
    status = NS(input_underflow=False, input_overflow=False, output_underflow=False)
    for k in range(4):
        audio_io.feed(io, k * BLOCK, np.full((BLOCK, 1), k, np.float32), None, times, status, 0.0)
    assert (io.frames, io.dropped) == (4 * BLOCK, 2 * BLOCK)
    assert [block[0] for block in audio_io.blocks(io)] == [0, BLOCK]
    audio_io.feed(io, 4 * BLOCK, np.zeros((BLOCK, 1), np.float32), None, times, status, 0.0)
    assert [block[0] for block in audio_io.blocks(io)] == [4 * BLOCK]


def test_frames_the_ring_dropped_reach_the_reader_as_counted_silence(monkeypatch):
    class Card:
        blocksize, latency = BLOCK, 0.0

        def __init__(self, callback, **_):
            self.callback = callback

        def start(self):
            self.callback(np.ones((BLOCK, 1), np.float32), BLOCK,
                          NS(inputBufferAdcTime=0., currentTime=0., outputBufferDacTime=0.),
                          NS(input_underflow=False, input_overflow=False, output_underflow=False))

        stop = close = lambda self: None

    monkeypatch.setitem(sys.modules, "sounddevice", NS(InputStream=Card))
    live = onair._LiveInput("fake", None)
    try:
        live._block(3 * BLOCK, 0, (3 * BLOCK / FS,) * 3, time.monotonic(),
                    np.full(BLOCK, 2, np.float32), None)
        assert (live.samples, live.xruns, live.xrun_at) == (4 * BLOCK, 1, BLOCK)
        heard = live.read(4 * BLOCK)
        np.testing.assert_array_equal(heard, np.repeat([1, 0, 0, 2], BLOCK).astype(np.float32))
    finally:
        live.close()


def _feed(io, k, out=None, value=0.0):
    audio_io.feed(io, k * BLOCK, np.full((BLOCK, 1), value, np.float32), out,
                  NS(inputBufferAdcTime=0, currentTime=0, outputBufferDacTime=0),
                  NS(input_underflow=False, input_overflow=False, output_underflow=False), 0.0)


@pytest.mark.parametrize("make", [audio_io.PyIo, _dsp.AudioIo], ids=["python", "native"])
def test_a_burst_armed_behind_the_card_is_refused_whole_and_the_armed_one_stays(make):
    io = make(1, 1, 8192)
    out, blocks = np.empty((BLOCK, 1), np.float32), []
    first, late = np.full(200, .5, np.float32), np.full(200, .9, np.float32)
    assert io.arm(first, 6 * BLOCK + 7, 1)
    for k in range(4):
        _feed(io, k, out)
    # The card stands at frame 512: 300 is behind it, 512 is the next block's first.
    assert not io.arm(late, 300, 1)
    assert not io.arm(late, 4 * BLOCK - 1, 1)
    for k in range(4, 10):
        _feed(io, k, out)
        blocks.append(out[:, 0].copy())
    played = np.concatenate(blocks)
    np.testing.assert_array_equal(played[2 * BLOCK + 7:2 * BLOCK + 207], first)
    assert np.count_nonzero(played) == first.size
    assert io.arm(late, 10 * BLOCK, 2)
    _feed(io, 10, out)
    np.testing.assert_array_equal(out[:, 0], late[:BLOCK])


def test_the_card_never_starts_a_burst_whose_first_frame_it_has_passed():
    # A card that is not PortAudio may jump its count; the block decides.
    io = audio_io.PyIo(1, 1, 8192)
    out = np.empty((BLOCK, 1), np.float32)
    assert io.arm(np.ones(400, np.float32), 100, 1)
    _feed(io, 2, out)
    assert not out.any()
    _feed(io, 3, out)
    assert not out.any()
    assert all(block[-1] is None for block in audio_io.blocks(io))


def test_a_burst_that_finished_in_a_dropped_block_is_still_said_done():
    io = _dsp.AudioIo(1, 1, 256)
    out = np.empty((BLOCK, 1), np.float32)
    assert io.arm(np.ones(100, np.float32), 2 * BLOCK + 10, 5)
    for k in range(4):
        _feed(io, k, out)
    assert io.dropped == 2 * BLOCK
    assert [block[-1] for block in audio_io.blocks(io)] == [None, None]
    _feed(io, 4, out)
    (*_, sent), = audio_io.blocks(io)
    generation, _source, _offset, samples, done = sent
    assert (generation, samples.size, done) == (5, 0, True)
    _feed(io, 5, out)
    assert [block[-1] for block in audio_io.blocks(io)] == [None]


def _counting_card():
    calls = []
    keep = _CALLBACK(lambda *_: calls.append(1) or 0)
    card = _dsp.AudioCard(ctypes.cast(keep, ctypes.c_void_p).value, 0, BLOCK, FS, LATENCY)
    return card, calls, keep


def test_a_card_let_go_of_has_made_its_last_call():
    card, calls, keep = _counting_card()
    while len(calls) < 3:
        time.sleep(0.001)
    del card
    gc.collect()
    made = len(calls)
    time.sleep(0.02)
    assert len(calls) == made


def test_the_callback_state_outlives_python_until_the_stream_is_closed():
    io = _dsp.AudioIo(1, 1, 30 * FS)
    assert not io.lent
    card = _dsp.AudioCard(io.callback, io.userdata(), BLOCK, FS, LATENCY)
    assert io.lent and io.userdata() == io.userdata()
    del io
    gc.collect()
    before = card.cycles
    time.sleep(0.03)
    assert card.cycles > before
    card.close()


class _Stubborn(_Stream):
    """A stream PortAudio would not close: its card goes on calling."""

    def close(self, ignore_errors=True):
        if not ignore_errors:
            raise RuntimeError("Error closing stream")


def _open(monkeypatch, stream=_Stream):
    monkeypatch.setitem(sys.modules, "sounddevice", _native_host(stream))
    return onair._LiveInput("card", "card", blocksize=BLOCK)


def test_close_gives_the_callback_state_back_only_after_the_stream_closed(monkeypatch, capsys):
    live = _open(monkeypatch)
    io = live._io
    assert live._native and io.lent
    live.close()
    assert not io.lent
    assert "did not close" not in capsys.readouterr().out

    live = _open(monkeypatch, _Stubborn)
    io, card = live._io, live._stream.card
    live._stream.stop = lambda: None        # ...and never stopped it either
    live.close()
    assert io.lent
    assert "did not close" in capsys.readouterr().out
    del live, io
    gc.collect()
    before = card.cycles
    time.sleep(0.03)
    assert card.cycles > before
    card.close()


def test_the_stream_is_closed_whatever_the_burst_teardown_does(monkeypatch):
    live = _open(monkeypatch)
    io, card = live._io, live._stream.card

    def abort():
        raise RuntimeError("keying line gone")
    live.abort = abort
    with pytest.raises(RuntimeError, match="keying line gone"):
        live.close()
    assert not io.lent
    stopped = card.cycles
    time.sleep(0.02)
    assert card.cycles == stopped
    del live.abort
    live.close()


def test_a_stream_class_put_in_place_of_sounddevices_own_gets_the_python_callback():
    host, made = _native_host(), []
    host.Stream = lambda **options: made.append(options) or NS()
    io = _dsp.AudioIo(1, 1, 4096)
    stream, native = audio_io.open_stream(host, io, print, duplex=True, device="card")
    assert not native and not io.lent and made == [dict(callback=print, device="card")]


def test_a_stream_that_cannot_open_lends_nothing(monkeypatch):
    def refuse(*_, **__):
        raise RuntimeError("Invalid device")
    host = _native_host(refuse)
    io = _dsp.AudioIo(1, 1, 4096)
    with pytest.raises(RuntimeError, match="Invalid device"):
        audio_io.open_stream(host, io, None, duplex=True)
    assert not io.lent


def test_a_pump_that_dies_stops_every_reader_and_the_transmitter(monkeypatch, capsys):
    live = _open(monkeypatch)
    try:
        def block(*_):
            raise ZeroDivisionError("books")
        live._block = block
        live._pump_thread.join(2.0)
        assert not live._pump_thread.is_alive()
        assert "capture pump stopped" in capsys.readouterr().out
        for use in (lambda: live.read(BLOCK), lambda: live.take_until(live.pos + FS),
                    lambda: live.wait_until(live.samples + BLOCK),
                    lambda: live.transmit(np.ones(480, np.float32), at=live.samples + FS)):
            with pytest.raises(SystemExit, match="capture pump stopped") as stopped:
                use()
            assert isinstance(stopped.value.__cause__, ZeroDivisionError)
    finally:
        del live._block
        live.close()


class _Stalled:
    """A card whose count runs on while `arm` waits its turn."""

    def __init__(self, live, blocks):
        self._live, self._io, self.blocks = live, live._io, blocks

    def __getattr__(self, name):
        return getattr(self._io, name)

    def arm(self, samples, at, generation):
        for _ in range(self.blocks):
            self._live._stream.step()
        self.blocks = 0
        return self._io.arm(samples, at, generation)


class _Stepped:
    """A duplex card that calls Python, one block a `step`."""

    blocksize, latency, device = BLOCK, (0.0, 0.0), (0, 0)

    def __init__(self, callback, **_):
        self.callback, self.out, self.n = callback, [], 0

    def step(self):
        out = np.empty((BLOCK, 1), np.float32)
        now = time.monotonic()
        self.callback(np.zeros((BLOCK, 1), np.float32), out, BLOCK,
                      NS(inputBufferAdcTime=now, currentTime=now, outputBufferDacTime=now),
                      NS(input_underflow=False, input_overflow=False, output_underflow=False,
                         priming_output=False))
        self.out.append(out[:, 0].copy())
        self.n += BLOCK

    start = step
    stop = close = lambda self: None


def _stepped(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", NS(Stream=_Stepped))
    return onair._LiveInput("card", "card", blocksize=BLOCK)


def test_a_burst_the_card_passed_while_it_was_being_armed_is_a_missed_slot(monkeypatch):
    live = _stepped(monkeypatch)
    keyed = []
    try:
        live._io = _Stalled(live, 5)
        with pytest.raises(onair._MissedTxSlot):
            live.transmit(np.ones(480, np.float32), at=live.samples + 4 * BLOCK,
                          key=lambda on: keyed.append(on))
        assert live._armed is None and live._tx is None and not keyed
        for _ in range(8):
            live._stream.step()
        assert not np.concatenate(live._stream.out).any()
    finally:
        live.close()


def test_a_commit_the_card_passed_leaves_the_armed_burst_to_play_whole(monkeypatch):
    live = _stepped(monkeypatch)
    armed, late = np.full(300, .5, np.float32), np.full(300, .9, np.float32)
    try:
        at = live.samples + 12 * BLOCK
        b = live._queue(armed, at=at, settle=0.0, key=None, max_key=40.0)
        live._io = _Stalled(live, 9)
        live._propose(b, late, at - 5 * BLOCK)
        assert b.missed > 0 and (b.at, b.size) == (at, armed.size)
        assert live._tx is not late and live._tx_at == b.start
        while live._stream.n < at + armed.size + BLOCK:
            live._stream.step()
        played = np.concatenate(live._stream.out)
        np.testing.assert_array_equal(played[b.start:b.start + armed.size], armed)
        assert np.count_nonzero(played) == armed.size
        assert live._tx_done.is_set()
    finally:
        b.done.set()        # no keyer ran to say so, and `close` would wait on it
        live.close()


def _loopback(sd):
    """A BlackHole device with both directions, the widest first: the 2ch one
    is the system's muted default on this station."""
    found = [(-device["max_input_channels"], index)
             for index, device in enumerate(sd.query_devices())
             if "BlackHole" in device["name"]
             and device["max_input_channels"] and device["max_output_channels"]]
    return min(found)[1] if found else None


@pytest.mark.hardware
def test_portaudio_calls_the_native_callback_through_the_installed_sounddevice():
    """The route no stand-in takes: `sounddevice._StreamBase` handing PortAudio
    a callback that is already a C pointer, with our userdata, on a real host.

    Judged on frame counts and stamps. The loop's signal is checked only where
    it comes back: a muted device, or a shell without microphone permission,
    returns silence.
    """
    sd = pytest.importorskip("sounddevice")
    device = _loopback(sd)
    if device is None:
        pytest.skip("no BlackHole loopback device")
    live = onair._LiveInput(device, device, blocksize=BLOCK)
    io = live._io
    try:
        assert live._native and io.lent
        burst = np.linspace(0.1, 0.5, 4800, dtype=np.float32)
        first, end = live.transmit(burst, at=live.samples + FS // 4)
        heard, origin = live.read(end + FS // 10 - live.pos), live.pos
        timing = np.array(live._callback_timing)
        assert live.emitted == ("sent", first, end)
        assert (io.dropped, live.xruns, live.underruns, live.lost) == (0, 0, 0, 0)
        assert 0 <= io.frames - live.samples <= FS // 10
        n0, frames, entered, adc = timing.T
        assert (frames == BLOCK).all() and (np.diff(n0) == BLOCK).all()
        np.testing.assert_allclose(np.diff(adc), BLOCK / FS, atol=BLOCK / FS / 2)
        assert (np.diff(entered) >= 0).all()
        assert live.output_enqueue_sample == first - live._lat
        if heard.any():
            onset = origin - heard.size + int(np.flatnonzero(heard)[0])
            assert abs(onset - first) <= 2 * BLOCK
    finally:
        live.close()
    assert not io.lent and live._stream.closed
