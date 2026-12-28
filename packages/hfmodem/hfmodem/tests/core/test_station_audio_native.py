# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The station's audio callback is `AudioIo`'s, so a thread holding the GIL costs
the card nothing.

`_dsp.AudioCard` stands in for the host, as it does for shrike's capture
[see test_audio_io]: a native thread that calls the stream's callback once a
block, loops its output back to its input, and skips every cycle a late callback
ran through, raising `paInputOverflow` on the next. The same session through a
card that can only call Python skips whole cycles; through `AudioIo` it skips
none.
"""
import sys
import threading
import time

import numpy as np
import pytest

from hfmodem.core import audio
from hfmodem.tests.core.test_audio_io import BLOCK, FS, LATENCY, _native_host, _python_host

pytest.importorskip("hfmodem.core._dsp")


class _Heard:
    """Every block the station hands its lanes, and the thread that handed it."""

    def __init__(self):
        self.blocks, self.threads, self.resyncs = [], set(), []

    def push(self, block):
        self.blocks.append(block)
        self.threads.add(threading.current_thread())

    def push_tx(self, n0, pcm):
        self.threads.add(threading.current_thread())

    def flush_to(self, index):
        pass

    def resync(self, index):
        self.resyncs.append(index)

    def capture(self):
        first = self.blocks[0].n0
        out = np.zeros(self.blocks[-1].n0 + len(self.blocks[-1].samples) - first, np.float32)
        for block in self.blocks:
            out[block.n0 - first:block.n0 - first + len(block.samples)] = block.samples
        return first, out


def _numpy_spin(seconds):
    """Hold the GIL in numpy: an object-dtype reduction adds Python ints one by
    one and keeps the GIL throughout."""
    def took(terms):
        began = time.perf_counter()
        terms.sum()
        return time.perf_counter() - began

    terms = np.ones(4096, dtype=object)
    while took(terms) < seconds:
        terms = np.ones(2 * terms.size, dtype=object)
    held = []
    return lambda: held.append(took(terms)), held


def _open(monkeypatch, host):
    monkeypatch.setitem(sys.modules, "sounddevice", host)
    sa = audio.StationAudio(input_device="card", output_device="card", blocksize=BLOCK)
    heard = sa.subscribe(_Heard())
    sa.open()
    return sa, heard


def _session(monkeypatch, host):
    """Three bursts through the loopback while a thread holds the GIL in numpy
    for 20 ms out of every 50. Returns the station, its card, what it heard,
    where each burst was armed, and how long each hold was."""
    sa, heard = _open(monkeypatch, host)
    burst = np.linspace(0.1, 0.9, 2400, dtype=np.float32)
    hold, held = _numpy_spin(0.025)
    stop = threading.Event()
    stalls = threading.Thread(target=lambda: [hold() for _ in iter(lambda: stop.wait(0.03), True)])
    armed = []
    try:
        card = sa._stream.card
        stalls.start()
        for _ in range(3):
            at = sa.arm_burst(burst, sa._frames() + sa.lat + FS // 10)
            deadline = time.monotonic() + 5
            while sa.samples < at + burst.size + 2 * BLOCK and time.monotonic() < deadline:
                time.sleep(0.005)
            assert sa.burst_done()
            assert sa.finish_burst() == at + burst.size
            armed.append(at)
    finally:
        stop.set()
        stalls.join(5)
        sa.close()
    return sa, card, heard, burst, armed, held


def test_the_card_calls_the_native_callback_and_python_reads_off_its_thread(monkeypatch):
    sa, heard = _open(monkeypatch, _native_host())
    try:
        stream, io = sa._stream, sa._io
        assert sa._native and io.lent
        assert (stream._callback, stream._userdata) == (io.callback, io.userdata())
        sa.arm_burst(np.ones(BLOCK, np.float32), sa._frames() + sa.lat + BLOCK)
        deadline = time.monotonic() + 5
        while not sa.burst_done() and time.monotonic() < deadline:
            time.sleep(0.005)
        assert sa.burst_done()
    finally:
        sa.close()
    assert heard.threads == {sa._reader}
    assert not io.lent and not sa._reader.is_alive()


def test_a_numpy_thread_holding_the_gil_costs_the_native_callback_nothing(monkeypatch):
    sa, card, heard, burst, armed, held = _session(monkeypatch, _native_host())
    assert len(held) >= 6 and min(held) >= 3 * BLOCK / FS
    assert card.skipped == 0
    assert (sa.overflows, sa.underruns, sa.lost, sa._io.dropped) == (0, 0, 0, 0)
    assert not heard.resyncs and not any("overflow" in notice for notice in sa.notices)
    assert sa.samples == card.cycles * BLOCK
    first, capture = heard.capture()
    assert first == 0 and capture.size == sa.samples
    for at in armed:
        # The loopback returns output frame `at - lat` as input frame `at`.
        np.testing.assert_array_equal(capture[at:at + burst.size], burst)
        assert not capture[at - BLOCK:at].any()
        assert not capture[at + burst.size:at + burst.size + BLOCK].any()


def test_the_same_hold_costs_a_python_callback_whole_cycles(monkeypatch):
    sa, card, heard, *_ , held = _session(monkeypatch, _python_host())
    assert not sa._native and len(held) >= 6
    assert card.skipped >= 6 * 5
    assert sa.overflows >= 6 and heard.resyncs
    assert any(notice.startswith("input overflow at sample") for notice in sa.notices)
    assert sa.lat == LATENCY


def test_a_stuck_reader_is_a_dead_card_to_whoever_transmits(monkeypatch):
    monkeypatch.setattr(audio, "READER_LOST_S", 0.3)
    gate = threading.Event()

    class Stuck(_Heard):
        stuck = False

        def push(self, block):
            if self.stuck:
                gate.wait()

    monkeypatch.setitem(sys.modules, "sounddevice", _native_host())
    sa = audio.StationAudio(input_device="card", output_device="card", blocksize=BLOCK)
    lane = sa.subscribe(Stuck())
    sa.open()
    sa._stream.active = True
    try:
        sa.arm_burst(np.ones(FS, np.float32), sa._frames() + sa.lat + 3 * BLOCK)
        lane.stuck = True
        deadline = time.monotonic() + 5
        while sa._io.frames - sa.samples < audio.READER_STALL_S * FS * 1.5:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert sa.callback_age() > audio.READER_STALL_S
        with pytest.raises(audio.AudioError, match="the computer fell .* behind the sound card"):
            sa.check_callbacks()
        began = time.monotonic()
        with pytest.raises(audio.BurstInvalidated, match="reader stopped keeping the books"):
            sa.finish_burst()
        assert time.monotonic() - began < 2 * audio.READER_STALL_S + 0.5
        with pytest.raises(audio.AudioError, match="behind the sound card"):
            sa.alive()
    finally:
        gate.set()
        sa.close()


def test_blocks_the_rings_dropped_fail_the_card_and_the_transmission(monkeypatch):
    sa = audio.StationAudio(input_device="card", output_device="card", blocksize=BLOCK)
    sa.lat = 0
    sa.arm_burst(np.ones(FS, np.float32), 0)
    stamp = lambda n: type("T", (), dict(inputBufferAdcTime=n / FS, currentTime=n / FS,
                                         outputBufferDacTime=n / FS))()
    zeros = np.zeros((BLOCK, 1), np.float32)
    sa._callback(zeros, zeros.copy(), BLOCK, stamp(0), None)
    # The card's next block reaches the reader ten blocks on, as from full rings.
    from hfmodem.core import audio_io
    audio_io.feed(sa._io, 11 * BLOCK, zeros, zeros.copy(), stamp(11 * BLOCK), None, time.monotonic())
    sa._drain()
    assert sa.lost == 10 * BLOCK and "behind the card" in str(sa.failure)
    with pytest.raises(audio.BurstInvalidated, match="rings dropped"):
        sa.finish_burst()


def test_a_latched_card_refuses_to_arm_rather_than_retrying():
    sa = audio.StationAudio(input_device="card", output_device="card", blocksize=BLOCK)
    sa.lat = 0
    sa._io.mute()
    for arm in (lambda: sa.arm_burst(np.ones(8), 0),
                lambda: sa.reserve_burst(np.ones(8), 0, FS),
                lambda: sa.arm_stream(0, 128)):
        with pytest.raises(audio.AudioError, match="latched silent: the output was muted"):
            arm()
