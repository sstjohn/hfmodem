# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A cyclic collection that lands on the station's audio callback stays under a millisecond.

The VE3KPG 11-16 tape plays through `StationAudio._callback` on 128-frame
deadlines, recorded by a `StationCapture` and decoded off a `StreamLane` by the
shrike rolling receiver. Left alone, the collector runs a full pass every few
minutes, on whichever thread's allocation tips it, and a full pass walks the
whole heap with the interpreter held. A 20 s bench cannot wait for one, so the
card makes the callback pay for one every second, the way a tipping allocation
would. Every collection the callback thread runs, forced or not, is timed.
"""
from __future__ import annotations

import gc
import json
import sys
import threading
import time

import numpy as np
import pytest

from hfmodem.core import audio
from hfmodem.core.audio import StationAudio, StreamLane
from hfmodem.shrike.live import RollingRx
from hfmodem.station.capture import StationCapture
from hfmodem.tests.shrike.test_p4_robust_held_1117 import _tape

BLOCK = 128
FS = audio.CARD_RATE_HZ
PERIOD_NS = BLOCK * 1e9 / FS
SECONDS = 20
FORCED_EVERY = FS // BLOCK          # one full pass a second, on the callback


class _Times:
    __slots__ = ('currentTime', 'inputBufferAdcTime', 'outputBufferDacTime')


class _Status:
    input_overflow = output_underflow = priming_output = False

    def __bool__(self):
        return False


class _Card:
    """sounddevice.Stream on absolute deadlines, fed the tape on a loop."""

    blocksize = BLOCK
    latency = (0.0103, 0.012)
    active = True

    def __init__(self, tape, callback=None, **_):
        self.tape, self.callback = tape, callback
        self.blocks = 0
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name='card', daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()

    def close(self):
        pass

    def _run(self):
        indata = np.zeros((BLOCK, 1), np.float32)
        outdata = np.zeros((BLOCK, 1), np.float32)
        status, start, t0 = _Status(), time.perf_counter_ns(), time.monotonic()
        while not self._stop.is_set():
            wait = start + round(self.blocks * PERIOD_NS) - time.perf_counter_ns()
            if wait > 0:
                time.sleep(wait / 1e9)
            at = self.blocks * BLOCK % (len(self.tape) - BLOCK)
            indata[:, 0] = self.tape[at:at + BLOCK]
            t = _Times()
            t.currentTime = time.monotonic()
            t.inputBufferAdcTime = t0 + self.blocks * BLOCK / FS
            t.outputBufferDacTime = t.inputBufferAdcTime + 0.0223
            if self.blocks and self.blocks % FORCED_EVERY == 0:
                gc.collect()
            self.callback(indata, outdata, BLOCK, t, status)
            self.blocks += 1


@pytest.fixture
def frozen_heap_released():
    yield
    gc.unfreeze()


@pytest.mark.wall_clock
def test_a_collection_on_the_callback_never_holds_it_a_millisecond(tmp_path, monkeypatch, record_property,
                                                                   frozen_heap_released):
    tape = _tape()
    made = {}

    class FakeSd:
        @staticmethod
        def Stream(**kw):
            made['card'] = _Card(tape, **kw)
            return made['card']

    monkeypatch.setitem(sys.modules, 'sounddevice', FakeSd)
    monkeypatch.setenv('HFMODEM_RECORDING', 'everything')
    collections, started = [], {}

    def timed(phase, info):
        if threading.current_thread().name != 'card':
            return
        if phase == 'start':
            started['ns'] = time.perf_counter_ns()
        else:
            collections.append((info['generation'], (time.perf_counter_ns() - started['ns']) / 1e6))

    station = StationAudio(input_device='card', output_device='card')
    capture = StationCapture(tmp_path, 'card', audio=station)
    station.subscribe(capture)
    lane = station.subscribe(StreamLane(FS))
    rx = RollingRx(lambda *_: None)
    gc.callbacks.append(timed)
    try:
        station.open()
        station.breathe()
        deadline = time.monotonic() + SECONDS
        while time.monotonic() < deadline:
            for chunk in lane.poll():
                rx.push(chunk.samples)
            time.sleep(0.01)
    finally:
        gc.callbacks.remove(timed)
        made['card'].stop()
        made['card'].thread.join(50)
        station.close()
        capture.close()
    record_property('collections', json.dumps(collections))
    forced = sum(generation == 2 for generation, _ in collections)
    assert forced >= SECONDS - 2, collections
    worst = max(ms for _, ms in collections)
    assert worst < 1.0, (f'a collection held the callback {worst:.2f} ms; '
                         f'{len(collections)} on it: {sorted(collections, key=lambda c: -c[1])[:5]}')
