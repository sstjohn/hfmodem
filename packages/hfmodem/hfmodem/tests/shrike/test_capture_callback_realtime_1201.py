# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One dedicated worker consumes callback facts, never PortAudio or RX readers."""
import copy
import sys
import threading
import time
import wave
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hfmodem.core import recording, wav
from hfmodem.shrike import onair
from hfmodem.tests.station.recording_support import flush

BLOCK, FS = 128, 48000


def _stamp(n=0):
    return NS(inputBufferAdcTime=n / FS, currentTime=n / FS,
              outputBufferDacTime=(n + 256) / FS)


def _status(**changes):
    return NS(**(dict(input_overflow=False, input_underflow=False,
                      output_underflow=False, priming_output=False) | changes))


class _Card:
    blocksize, latency = BLOCK, (0., 0.)

    def __init__(self, callback, **kwargs):
        self.callback = callback

    def start(self):
        self.callback(np.zeros((BLOCK, 1), np.float32),
                      np.empty((BLOCK, 1), np.float32), BLOCK, _stamp(), _status())

    def stop(self):
        pass

    close = stop


@pytest.fixture
def live_factory(monkeypatch, tmp_path):
    monkeypatch.setenv('HFMODEM_RECORDING', 'everything')
    monkeypatch.setitem(sys.modules, 'sounddevice', NS(Stream=_Card))
    opened = []

    def make(name):
        live = onair._LiveInput('fake', 'fake', record=tmp_path / name / 'stream.wav')
        opened.append(live)
        return live

    yield make
    for live in opened:
        live.close()


def test_callback_has_no_lane_calls_or_extra_numpy_functions(live_factory, monkeypatch):
    live = live_factory('guard')
    live.positions()
    flush(live._rec)
    copies = []

    class InputBuffer(np.ndarray):
        def copy(self, *args, **kwargs):
            copies.append('input')
            return super().copy(*args, **kwargs)

    class OutputBuffer(np.ndarray):
        def copy(self, *args, **kwargs):
            raise AssertionError('output copy in callback')

    ind = np.ones((BLOCK, 1), np.float32).view(InputBuffer)
    out = np.empty((BLOCK, 1), np.float32).view(OutputBuffer)
    live._tx = np.ones(BLOCK + 32, np.float32)
    live._tx_at = live.samples + 16
    active = set()
    calls = []

    class NumpyGuard:
        def __getattr__(self, name):
            value = getattr(np, name)
            if threading.get_ident() in active and callable(value):
                calls.append(name)
                raise AssertionError(f'numpy.{name} in callback')
            return value

    def guard(method):
        def checked(*args, **kwargs):
            if threading.get_ident() in active:
                calls.append(method.__name__)
                raise AssertionError(f'Lane.{method.__name__} in callback')
            return method(*args, **kwargs)
        return checked

    errors = []
    with monkeypatch.context() as patch:
        patch.setattr(onair, 'np', NumpyGuard())
        patch.setattr(recording, 'np', NumpyGuard())
        for name, method in vars(recording.Lane).items():
            if callable(method):
                patch.setattr(recording.Lane, name, guard(method))

        def drive():
            active.add(threading.get_ident())
            try:
                for k in range(3):
                    live._stream.callback(ind, out, BLOCK, _stamp((k + 1) * BLOCK),
                                          _status(input_overflow=k == 1,
                                                  output_underflow=k == 1))
            except BaseException as exc:
                errors.append(exc)
            finally:
                active.remove(threading.get_ident())

        thread = threading.Thread(target=drive)
        thread.start()
        thread.join(5)
        assert not thread.is_alive()
    assert not errors, errors
    assert calls == []
    assert copies == ['input'] * 3
    live.positions()
    assert live._rx_lane.delivered == 4 * BLOCK
    assert live._tx_lane.delivered == 4 * BLOCK


def _verdict(lane):
    return copy.deepcopy((lane.position, lane.gaps, lane._adc_facts,
                          lane._adc_fit, lane._adc_previous, lane._adc_monotonic,
                          list(lane._adc_residuals), lane.timing()))


def _row(lane):
    # File identities differ between two runs; all recording facts must agree.
    def facts(value):
        if isinstance(value, dict):
            return {k: facts(v) for k, v in value.items()
                    if k not in {'source_id', 'index_id', 'source', 'pending_source'}}
        if isinstance(value, list):
            return [facts(v) for v in value]
        return value
    return facts(lane.row)


def _recorded(lane):
    # A lane with ADC loss deliberately has holes. wav.read(family) requires
    # continuity and rejects even the legacy recording; read indexed segments
    # individually and compare their coordinates as well as their PCM bytes.
    rec = lane.session
    segments = sorted((row for row in rec.index['segments']
                       if row['lane'] == lane.name and 'contact_id' not in row),
                      key=lambda row: row['actual'])
    result = []
    for row in segments:
        assert row['state'] == 'finalized'
        with wav.opened_source(rec.directory / row['source']) as stream, wave.open(stream) as src:
            assert (src.getnchannels(), src.getsampwidth(), src.getframerate()) == (1, 2, FS)
            pcm = src.readframes(src.getnframes())
            assert len(pcm) == 2 * row['samples']
        result.append((row['actual'], row['spans'], pcm))
    return result


def test_first_tx_block_keeps_post_fill_time(live_factory, monkeypatch):
    now = [1000.]
    clock = NS(**vars(onair.time))
    clock.monotonic = lambda: now[0]
    monkeypatch.setattr(onair, 'time', clock)

    class OutputBuffer(np.ndarray):
        def fill(self, value):
            super().fill(value)
            now[0] += .025  # distinguish callback entry from output completion

    class TimedCard(_Card):
        def start(self):
            self.callback(np.zeros((BLOCK, 1), np.float32),
                          np.empty((BLOCK, 1), np.float32).view(OutputBuffer),
                          BLOCK, _stamp(), _status())

    monkeypatch.setitem(sys.modules, 'sounddevice', NS(Stream=TimedCard))
    live = live_factory('delayed-start')
    # Independent legacy reference: Lane.push sampled time after output fill.
    rec = NS(policy='off', _closing=False, _input_lock=threading.Lock())
    old = recording.Lane(rec, 'submitted-tx', FS, 'dac', None)
    with monkeypatch.context() as patch:
        patch.setattr(recording, 'time', clock)
        old.push(0, np.zeros(BLOCK, np.float32))
    now[0] = 1010.
    live.positions()
    assert live._tx_lane.timing() == old.timing()
    assert live._tx_lane.timing()['monotonic_origin'] == pytest.approx(1000.025)
    assert live._rx_lane.timing()['monotonic_origin'] == pytest.approx(1000.)
    assert live._tx_lane.origin == old.origin == 0


@pytest.mark.parametrize('limited', [False, True])
@pytest.mark.parametrize('drain', ['positions', 'close'])
def test_worker_matches_old_callback_stamps(live_factory, monkeypatch, limited, drain):
    clock = NS(**vars(onair.time))
    clock.monotonic = lambda: 1000.
    # Clock proxies leave worker synchronization on the real clock.
    monkeypatch.setattr(onair, 'time', clock)
    old, live = live_factory('old'), live_factory('worker')
    for stream in (old, live):
        stream.positions()
        stream.timestamp_limitation = 'synthetic unavailable stamps' if limited else None
        flush(stream._rec)
    expected, actual = [], []
    push_adc = recording.Lane.push_adc

    def observed(lane, *args, **kwargs):
        result = push_adc(lane, *args, **kwargs)
        if lane is live._rx_lane:
            actual.append(_verdict(lane))
        return result

    monkeypatch.setattr(recording.Lane, 'push_adc', observed)
    live._tx_at = BLOCK + 17
    live._tx = np.arange(3 * BLOCK + 11, dtype=np.float32) / 32768
    out = np.empty((BLOCK, 1), np.float32)
    for k in range(1, 101):
        n = k * BLOCK
        jitter = (0, 2, -2, 8, -8, -2, 2, 0)[k % 8]
        # A stall with loss, followed later by a backward clock step.
        step = (512 if k >= 60 else 0) - (256 if k >= 85 else 0)
        stamp = _stamp(n + step + jitter)
        now = 1000. + (n + (512 if k >= 60 else 0)) / FS
        clock.monotonic = lambda: now
        ind = ((np.arange(BLOCK, dtype=np.float32) + k) / 32768).reshape(-1, 1)
        status = _status(input_overflow=k == 60, input_underflow=k == 85,
                         output_underflow=k == 2)
        # The old callback's exact call order and arguments.
        old._rx_lane.push_adc(ind[:, 0].copy(), None if limited else stamp,
                             overflow=status.input_overflow or status.input_underflow,
                             captured_at=now)
        expected.append(_verdict(old._rx_lane))
        live._stream.callback(ind, out, BLOCK, stamp, status)
        old._tx_lane.push(n, out[:, 0].copy())
        # PortAudio reuses its buffers and stamp/status structs after returning.
        ind.fill(-1)
        out.fill(-1)
        stamp.inputBufferAdcTime = stamp.currentTime = stamp.outputBufferDacTime = -100.
        status.input_overflow = status.input_underflow = False
        flush(old._rec)
    # Receive-window discards and partial reads have no recording ownership.
    live.flush_to(20 * BLOCK)
    live.read(50 * BLOCK + 13)
    live.flush(before=1000. + 75 * BLOCK / FS)
    if drain == 'positions':
        assert live.positions()['dac'] == 101 * BLOCK
        assert actual == expected
    # The manual legacy lane calls do not run the stream's loss accounting.
    # Supply every callback counter that close writes into the RX row.
    for attr in ('lost', 'xruns', 'underruns', 'estimated_lost'):
        setattr(old, attr, getattr(live, attr))
    old.close()
    live.close()  # unread tail must reach both lanes before recorder shutdown
    assert actual == expected
    assert any(gaps for _, gaps, *_ in actual)
    for before, after in ((old._rx_lane, live._rx_lane), (old._tx_lane, live._tx_lane)):
        assert _row(after) == _row(before)
        assert after.delivered == before.delivered == 101 * BLOCK
        assert after.unrecorded() == before.unrecorded() == 0
        assert _recorded(after) == _recorded(before)


@pytest.mark.parametrize('method', ['_queue', '_propose'])
def test_deferred_tx_owns_source_after_playback(live_factory, monkeypatch, method):
    live = live_factory('owned-tx')
    live.positions()
    audio = np.arange(200, dtype=np.float32) / 32768
    start = live.samples + 3 * BLOCK
    at = start + live._lat
    if method == '_queue':
        # This test drives only the duplex callback: no keyer or watchdog.
        with monkeypatch.context() as patch:
            threads = NS(**vars(onair.threading))
            threads.Thread = lambda **kwargs: NS(start=lambda: None)
            patch.setattr(onair, 'threading', threads)
            live._queue(audio, at=at, settle=0., key=None, max_key=1.)
        live._armed = None
    else:
        burst = onair._Burst(at, start, at, audio.size, 0., None)
        live._propose(burst, audio, at)
    expected = [np.zeros(BLOCK, np.float32)]
    for n in range(BLOCK, 8 * BLOCK, BLOCK):
        ind = np.zeros((BLOCK, 1), np.float32)
        out = np.empty_like(ind)
        live._stream.callback(ind, out, BLOCK, _stamp(n), _status())
        expected.append(out[:, 0].copy())
    assert live._tx is None
    audio.fill(-1)  # the caller can reuse its source once playback completes
    live.close()
    got = wav.read(live._rec.directory / live._tx_lane.row['source'])
    np.testing.assert_array_equal(got, np.concatenate(expected))


def _deliver(live, blocks):
    ind = np.zeros((BLOCK, 1), np.float32)
    out = np.empty_like(ind)
    for _ in range(blocks):
        live._stream.callback(ind, out, BLOCK, _stamp(live.samples), _status())


def _hold_next_rx(live, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    push = live._rx_lane.push_adc

    def held(*args, **kwargs):
        entered.set()
        assert release.wait(5), 'test did not release recording worker'
        return push(*args, **kwargs)

    monkeypatch.setattr(live._rx_lane, 'push_adc', held)
    _deliver(live, 1)
    assert entered.wait(5)
    return release


def test_positions_during_callbacks_cannot_reorder_lanes(live_factory, monkeypatch):
    live = live_factory('concurrent')
    live.positions()
    pushed = {'rx': [], 'submitted-tx': []}
    owners = set()
    push = recording.Lane.push

    def observed(lane, first, pcm, **kwargs):
        if lane.session is live._rec:
            owners.add(threading.get_ident())
            pushed[lane.name].append(first)
        return push(lane, first, pcm, **kwargs)

    monkeypatch.setattr(recording.Lane, 'push', observed)
    release = _hold_next_rx(live, monkeypatch)
    barrier_queued = threading.Event()
    record_q = live._record_q

    class ObservedQueue:
        def put(self, item):
            record_q.put(item)
            if isinstance(item, threading.Event):
                barrier_queued.set()

        def get(self):
            return record_q.get()

    monkeypatch.setattr(live, '_record_q', ObservedQueue())
    snapshots = []
    reader = threading.Thread(target=lambda: snapshots.append(live.positions()))
    try:
        reader.start()
        assert barrier_queued.wait(5)
        _deliver(live, 100)
        # Neither positions nor receive read/flush can push the second block
        # around the worker holding the first.
        live.read(BLOCK + 13)
        live.flush()
        assert pushed == {'rx': [], 'submitted-tx': []}
    finally:
        release.set()
        reader.join(5)
    assert not reader.is_alive()
    assert snapshots
    live.close()
    for lane in (live._rx_lane, live._tx_lane):
        assert pushed[lane.name] == list(range(BLOCK, 102 * BLOCK, BLOCK))
        assert lane.position == 102 * BLOCK
        assert lane.gaps == []
        assert lane.unrecorded() == 0
    assert owners == {live._record_thread.ident}


def test_three_second_backlog_records_without_a_reader(live_factory, monkeypatch):
    live = live_factory('backlog')
    live.positions()
    flush(live._rec)
    release = _hold_next_rx(live, monkeypatch)
    # Force a real fact backlog exceeding both lane queues, without relying on
    # the OS scheduling the synthetic producer faster than the worker.
    blocks = 3 * FS // BLOCK
    end = (blocks + 1) * BLOCK
    admitted = threading.Event()
    push = live._tx_lane.push

    def observed(first, pcm, **kwargs):
        result = push(first, pcm, **kwargs)
        if first + len(pcm) == end:
            admitted.set()
        return result

    monkeypatch.setattr(live._tx_lane, 'push', observed)
    try:
        _deliver(live, blocks - 1)
        assert live._record_q.qsize() == blocks - 1
    finally:
        release.set()
    assert admitted.wait(5), 'recording depended on the receive reader'
    assert live.pos == 0
    assert live.positions() == {'card': end, 'dac': end}
    assert live._record_q.empty()
    live.close()
    for lane in (live._rx_lane, live._tx_lane):
        assert lane.position == lane.delivered == end
        assert lane.gaps == [] and lane.dropped == lane.unrecorded() == 0
        assert wav.read(live._rec.directory / lane.row['source']).size == end


def test_close_waits_for_popped_and_queued_facts(live_factory, monkeypatch):
    live = live_factory('close-backlog')
    live.positions()
    release = _hold_next_rx(live, monkeypatch)
    stopped = threading.Event()
    monkeypatch.setattr(live._stream, 'stop', stopped.set)
    _deliver(live, 20)
    errors = []

    def finish_callback():
        try:
            assert stopped.wait(5)
            assert live._record_thread.is_alive()
        except BaseException as exc:
            errors.append(exc)
        finally:
            release.set()

    finisher = threading.Thread(target=finish_callback)
    finisher.start()
    try:
        live.close()
    finally:
        release.set()
        finisher.join(5)
    assert not finisher.is_alive() and not errors
    assert not live._record_thread.is_alive()
    assert live._record_q.empty()
    for lane in (live._rx_lane, live._tx_lane):
        assert lane.position == lane.delivered == 22 * BLOCK
        assert lane.gaps == [] and lane.unrecorded() == 0
        assert wav.read(live._rec.directory / lane.row['source']).size == 22 * BLOCK


def test_position_timeout_does_not_lose_the_owned_fact(live_factory, monkeypatch):
    live = live_factory('bounded-position')
    live.positions()
    release = _hold_next_rx(live, monkeypatch)
    monkeypatch.setattr(onair, 'RECORD_DRAIN_JOIN_S', .1)
    try:
        started = time.monotonic()
        assert live.positions() == {'card': BLOCK, 'dac': BLOCK}
        assert time.monotonic() - started < 1.
        # Boundaries persist these: an unacknowledged snapshot says so.
        assert 'contact boundaries are uncertain' in live._rec_fault
        assert live._rx_lane.dropped == live._tx_lane.dropped == 0
    finally:
        release.set()
    live.close()
    assert live.positions() == {'card': 2 * BLOCK, 'dac': 2 * BLOCK}
    assert live._rx_lane.unrecorded() == live._tx_lane.unrecorded() == 0


def test_close_deadline_marks_unfinished_recording(live_factory, monkeypatch):
    live = live_factory('close-timeout')
    live.positions()
    flush(live._rec)
    release = _hold_next_rx(live, monkeypatch)
    _deliver(live, 20)
    monkeypatch.setattr(onair, 'RECORD_DRAIN_JOIN_S', .01)
    try:
        live.close()
        assert 'Recording drain timed out' in live._rec_fault
        assert live._record_cancel.is_set()
        assert live._rx_lane.disabled and live._tx_lane.disabled
        assert live._rec._closed
    finally:
        release.set()
        live._record_thread.join(5)
    assert not live._record_thread.is_alive()
    assert live._record_q.empty()
    assert live.positions() == {'card': BLOCK, 'dac': BLOCK}
    assert 'INCOMPLETE' in live.stream_report()


@pytest.mark.parametrize('lane_name,method', [('rx', 'push_adc'), ('submitted-tx', 'push')])
def test_recording_exception_disables_recording_and_keeps_draining(
        live_factory, monkeypatch, lane_name, method):
    live = live_factory('fault')
    live.positions()

    def failed(*args, **kwargs):
        raise ValueError('synthetic lane failure')

    monkeypatch.setattr(live._rec.lanes[lane_name], method, failed)
    _deliver(live, 30)
    live.positions()
    assert 'synthetic lane failure' in live._rec_fault
    assert live._rx_lane.disabled and live._tx_lane.disabled
    assert live._record_thread.is_alive()
    assert live.read_ready().size == 31 * BLOCK
    live.close()
    assert not live._record_thread.is_alive()
    assert live._record_q.empty()
    assert 'INCOMPLETE' in live.stream_report()
