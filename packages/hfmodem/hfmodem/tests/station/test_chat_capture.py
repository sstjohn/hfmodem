# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Capture ownership proofs use only replay audio and injected consumers."""
import json
import threading
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from hfmodem.core import gil
from hfmodem.core.audio import Block, ReplayAudio, StationAudio
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.station import chat_capture
from hfmodem.station.chat_capture import ChatCapture, CaptureStartupCleanup


@pytest.fixture(autouse=True)
def owner_drains_only(monkeypatch):
    """Queue-bound proofs schedule by hand; the pump's own tests set it running."""
    monkeypatch.setattr(chat_capture, 'PUMP_S', 3600)


class Recorder:
    def __init__(self):
        self.facts = {}
        self.samples = []
        self.threads = set()
        self.closed = False
        self.drains = 0

    def push(self, samples):
        self.threads.add(threading.get_ident())
        self.samples.extend(samples)

    def drain(self):
        self.threads.add(threading.get_ident())
        self.drains += 1

    def close(self):
        self.threads.add(threading.get_ident())
        self.closed = True


class Monitor:
    def __init__(self):
        self.items = []
        self.closed = False

    def put(self, samples):
        self.items.append(samples)

    def close(self):
        self.closed = True


def test_a_meter_that_fails_is_dropped_and_the_recording_goes_on():
    pushed, reports = [], []

    class Meter:
        bursts = SimpleNamespace(put=lambda kind, **fields: reports.append((kind, fields)))

        def push(self, at, samples, keyed):
            pushed.append(at)
            raise ValueError('bad block')
    audio, recorder = ReplayAudio(np.ones(16), blocksize=4), Recorder()
    capture = ChatCapture(audio, recorder, meter=Meter())
    audio.pump(4)
    assert capture.flush_through(16) == 16
    capture.close()
    assert pushed == [0] and reports == [('failed', {'error': 'ValueError: bad block'})]
    assert len(recorder.samples) == 16 and not recorder.facts['chat_capture_incomplete']


def test_recording_keeps_keyed_audio_monitor_masks_and_callback_copies():
    audio = ReplayAudio(np.zeros(20), blocksize=4)
    audio.pump()
    recorder, monitor = Recorder(), Monitor()
    keyed = [False]
    capture = ChatCapture(audio, recorder, monitor, keyed=lambda: keyed[0])
    try:
        samples = np.array([.1, .2], np.float32)
        capture.push(Block(0, 4, samples))
        samples[:] = .9
        keyed[0] = True
        capture.push(Block(0, 6, np.array([.3, .4], np.float32)))
        capture.flush_to(8)
        assert recorder.samples == []
        assert capture.flush_through(8) == 4
        np.testing.assert_allclose(recorder.samples, [.1, .2, .3, .4])
        assert len(monitor.items) == 1
        np.testing.assert_allclose(monitor.items[0], [.1, .2, 0, 0])
        assert capture.origin == 4
        assert capture.position == 4
        with pytest.raises(ValueError, match='predates'):
            capture.file_offset(3)
    finally:
        capture.close()
    assert recorder.closed and monitor.closed
    assert len(recorder.threads) == 1
    assert threading.get_ident() not in recorder.threads
    assert audio._lanes == []


def test_index_gaps_pad_recording_and_reach_monitor_with_provenance():
    audio = ReplayAudio(np.zeros(10))
    recorder, monitor = Recorder(), Monitor()
    capture = ChatCapture(audio, recorder, monitor)
    capture.push(Block(0, 0, np.array([.1, .2])))
    capture.resync(2)
    capture.push(Block(0, 4, np.array([.5])))
    capture.close()
    np.testing.assert_allclose(recorder.samples, [.1, .2, 0, 0, .5])
    assert monitor.items[1:3] == [('gap', 0), ('gap', 2)]
    assert recorder.facts['station_origin_sample'] == 0
    assert recorder.facts['station_end_sample'] == 5
    assert recorder.facts['capture_gaps'] == [
        {'at': 2, 'end': None, 'cause': 'capture resync'},
        {'at': 2, 'end': 4, 'cause': 'capture index gap'},
    ]


def test_a_batch_reaches_the_monitor_as_one_frame_with_keyed_blocks_zeroed():
    audio = ReplayAudio(np.zeros(10))
    recorder, monitor = Recorder(), Monitor()
    keys = iter([False, True, False, False])
    capture = ChatCapture(audio, recorder, monitor, keyed=lambda: next(keys))
    for n0 in range(0, 8, 2):
        capture.push(Block(0, n0, np.full(2, .1 * (n0 + 1), np.float32)))
    capture.drain().result()
    assert len(monitor.items) == 1
    np.testing.assert_allclose(monitor.items[0], [.1, .1, 0, 0, .5, .5, .7, .7])
    capture.close()


def test_a_gap_mid_batch_splits_the_frame_around_it():
    audio = ReplayAudio(np.zeros(10))
    recorder, monitor = Recorder(), Monitor()
    capture = ChatCapture(audio, recorder, monitor)
    capture.push(Block(0, 0, np.array([.1, .2], np.float32)))
    capture.push(Block(0, 4, np.array([.5], np.float32)))
    capture.drain().result()
    assert [type(item) for item in monitor.items] == [np.ndarray, tuple, np.ndarray]
    np.testing.assert_allclose(monitor.items[0], [.1, .2])
    assert monitor.items[1] == ('gap', 2)
    np.testing.assert_allclose(monitor.items[2], [.5])
    capture.close()


def test_the_monitor_is_fed_and_closed_on_a_breathing_thread():
    audio = ReplayAudio(np.zeros(10))
    breathing = []

    class Joined(Monitor):
        def put(self, samples):
            breathing.append(threading.get_ident() in gil._due)
            super().put(samples)

        def close(self):
            breathing.append(threading.get_ident() in gil._due)
            super().close()

    capture = ChatCapture(audio, Recorder(), Joined())
    capture.push(Block(0, 0, np.array([.1, .2], np.float32)))
    capture.close()
    assert breathing == [True, True]


def test_queue_overflow_drops_its_backlog_says_so_once_and_keeps_recording():
    audio = ReplayAudio(np.zeros(10))
    recorder = Recorder()
    capture = ChatCapture(audio, recorder, capacity_samples=2)
    capture.push(Block(0, 0, np.ones(2)))
    capture.push(Block(0, 2, np.ones(1)))      # over the bound: the backlog goes
    capture.push(Block(0, 3, np.ones(2)))      # recorded again after the gap
    capture.push(Block(0, 5, np.ones(1)))      # over again: the same hole grows
    assert capture.overflow_notice() and capture.overflow_notice() is None
    capture.drain().result()
    capture.push(Block(0, 6, np.full(2, .5)))
    capture.close()
    np.testing.assert_allclose(recorder.samples, [0, 0, 0, 0, 0, 0, .5, .5])
    assert recorder.closed and audio._lanes == []
    assert recorder.facts['chat_capture_incomplete'] and recorder.facts['chat_capture_overflows'] == 1
    assert recorder.facts['capture_gaps'] == [
        {'at': 0, 'end': None, 'cause': 'chat capture queue overflow'},
        {'at': 0, 'end': 6, 'cause': 'capture index gap'},
    ]
    assert recorder.facts['station_end_sample'] == 8


def test_an_overflow_longer_than_the_queue_is_still_padded():
    audio = ReplayAudio(np.zeros(10))
    recorder = Recorder()
    capture = ChatCapture(audio, recorder, capacity_samples=2)
    capture.push(Block(0, 0, np.ones(3)))      # the first block alone overflows
    capture.push(Block(0, 10, np.ones(1)))
    capture.close()
    assert len(recorder.samples) == 11 and recorder.samples[-1] == 1
    assert recorder.facts['chat_capture_incomplete']


def test_active_disk_drain_counts_against_queue_bound_and_close_can_retry():
    audio = ReplayAudio(np.zeros(10))
    started, release = threading.Event(), threading.Event()

    class BlockingRecorder(Recorder):
        def drain(self):
            started.set()
            assert release.wait(20)
            super().drain()

    recorder = BlockingRecorder()
    capture = ChatCapture(audio, recorder, capacity_samples=2)
    try:
        capture.push(Block(0, 0, np.ones(2)))
        future = capture.drain()
        assert started.wait(20)
        assert capture.drain() is future
        with pytest.raises(RuntimeError, match='retirement still pending'):
            capture.close(timeout=0)
        assert capture.saving
        assert not recorder.closed
        assert not future.done()
        assert capture._detached
        # An active batch cannot be hidden by repeatedly scheduling drain().
        assert capture._queued_samples == 2
    finally:
        release.set()
        capture.close()
    assert recorder.closed
    assert all(not worker.is_alive() for worker in capture._worker._threads)


def test_a_disk_stalled_at_close_still_gets_every_sample_and_a_true_sidecar(tmp_path, monkeypatch):
    from hfmodem.core import wav
    started, release = threading.Event(), threading.Event()
    recorder = wav.CaptureRecorder(tmp_path / 'receive.wav', rate=CARD_RATE_HZ)
    monkeypatch.setattr(wav, 'store', lambda path, **_: {'wav': path.name})
    write = recorder._wav.write_converted

    def stalled(*args):
        started.set()
        assert release.wait(20)
        return write(*args)
    monkeypatch.setattr(recorder._wav, 'write_converted', stalled)
    capture = ChatCapture(ReplayAudio(np.zeros(1)), recorder)
    try:
        capture.push(Block(0, 0, np.full(4800, .25, np.float32)))
        capture.drain()
        assert started.wait(20)
        capture.push(Block(0, 4800, np.full(9600, .5, np.float32)))
        with pytest.raises(RuntimeError, match='still pending'):
            capture.close(timeout=.05)
    finally:
        release.set()
    # Nobody has to ask again: the worker finishes on its own.
    for worker in capture._worker._threads:
        worker.join(20)
        assert not worker.is_alive()
    side = json.loads((tmp_path / 'receive.json').read_text())
    assert side['samples'] == 14400 and not side['chat_capture_incomplete']
    np.testing.assert_allclose(wav.read(tmp_path / 'receive.wav'), [.25] * 4800 + [.5] * 9600, atol=1e-4)
    capture.close()
    assert not capture.saving


def test_finalizer_timeout_retains_worker_and_retries():
    audio = ReplayAudio(np.zeros(1))
    started, release = threading.Event(), threading.Event()

    class BlockingRecorder(Recorder):
        def close(self):
            started.set()
            assert release.wait(20)
            super().close()

    recorder = BlockingRecorder()
    capture = ChatCapture(audio, recorder)
    try:
        with pytest.raises(RuntimeError, match='retirement still pending'):
            capture.close(timeout=0)
        assert started.wait(20)
        assert not recorder.closed
    finally:
        release.set()
        capture.close()
    assert recorder.closed


def test_partial_start_consumers_retire_on_bounded_worker_and_continue_after_error():
    started, release = threading.Event(), threading.Event()
    events = []

    class Slots:
        def close(self):
            events.append('slots')
            started.set()
            assert release.wait(20)
            raise RuntimeError('decoder close failed')

    class PartialRecorder:
        def close(self):
            events.append('recorder')

    cleanup = CaptureStartupCleanup(Slots(), PartialRecorder())
    try:
        with pytest.raises(RuntimeError, match='startup cleanup still pending'):
            cleanup.close(timeout=0)
        assert started.wait(20)
    finally:
        release.set()
        with pytest.raises(RuntimeError, match='decoder close failed'):
            cleanup.close()
    assert events == ['slots', 'recorder']
    assert all(not worker.is_alive() for worker in cleanup._worker._threads)


def test_backlog_bound_includes_samples_already_handed_to_recording_worker():
    audio = ReplayAudio(np.zeros(10))
    started, release = threading.Event(), threading.Event()

    class BlockingRecorder(Recorder):
        def drain(self):
            started.set()
            assert release.wait(20)

    recorder = BlockingRecorder()
    capture = ChatCapture(audio, recorder, capacity_samples=2)
    capture.push(Block(0, 0, np.ones(2)))
    future = capture.drain()
    try:
        assert started.wait(20)
        capture.push(Block(0, 2, np.ones(1)))
        assert capture._failure is None and capture.overflows == 1
        assert capture.drain() is future
        assert capture.received_through == 2
    finally:
        release.set()
        capture.close()
    assert recorder.closed and recorder.facts['chat_capture_incomplete']


def test_contact_cutout_starts_after_ending_samples_flush():
    audio = ReplayAudio(np.zeros(20), blocksize=4)
    audio.pump()
    recorder = Recorder()
    calls = []
    finished = threading.Event()

    class ContactLog:
        def update(self, record, **fields):
            calls.append(('update', fields))
            return fields

        def finish(self, native):
            assert len(recorder.samples) >= native['sample']
            calls.append(('finish', native['sample']))
            finished.set()

    capture = ChatCapture(audio, recorder, contact_log=ContactLog())
    try:
        capture.contact({'n': 1}, card_index=4, offset_hz=250)
        capture.push(Block(0, 4, np.ones(4)))
        capture.contact({'n': 1, 'ended_utc': 'now'}, card_index=8, offset_hz=250)
        assert finished.wait(20)
    finally:
        capture.close()
    assert calls[0] == ('update', {'sample': 0, 'sample_rate': 48000, 'offset_hz': 250})
    assert calls[1][1]['sample'] == 4
    assert calls[2] == ('finish', 4)


def test_failed_contact_save_still_closes_owned_consumers():
    audio = ReplayAudio(np.zeros(1))
    recorder, monitor = Recorder(), Monitor()

    class ContactLog:
        def update(self, record, **fields):
            return fields

        def finish(self, native):
            raise ValueError('cutout failed')

    capture = ChatCapture(audio, recorder, monitor, contact_log=ContactLog())
    capture.contact({'ended_utc': 'now'})
    with pytest.raises(RuntimeError, match='cutout failed'):
        capture.close()
    assert recorder.closed and monitor.closed


def test_real_recorder_has_file_offsets_and_keyed_samples(tmp_path, monkeypatch):
    from hfmodem.core import wav
    monkeypatch.setattr(wav, 'store', lambda path, **kwargs: {'wav': path.name})
    audio = ReplayAudio(np.zeros(20), blocksize=4)
    audio.pump()
    path = tmp_path / 'receive.wav'
    recorder = wav.CaptureRecorder(path, rate=48000)
    capture = ChatCapture(audio, recorder, keyed=lambda: True)
    capture.push(Block(0, 4, np.array([.25, -.5])))
    capture.close()
    segment, = recorder._out.paths
    with wave.open(str(segment)) as recording:
        assert recording.getnframes() == 2
        assert list(np.frombuffer(recording.readframes(2), dtype='<i2')) == [8192, -16384]
    side = json.loads(path.with_suffix('.json').read_text())
    assert side['station_origin_sample'] == 4
    assert side['station_end_sample'] == 6


@pytest.mark.parametrize('kind', ['live', 'replay'])
def test_removable_audio_subscription_barrier_and_stale_callback_snapshot(kind):
    audio = (StationAudio(input_device=None, output_device=None) if kind == 'live'
             else ReplayAudio(np.zeros(4), blocksize=4))
    started, release = threading.Event(), threading.Event()
    calls = []

    class Tap:
        def push(self, block):
            started.set()
            assert release.wait(20)
            calls.append(block.n0)

    tap = Tap()
    assert audio.subscribe(tap, removable=True) is tap
    stale = audio._lanes[0]
    worker = threading.Thread(target=stale.push, args=(Block(0, 0, np.ones(4)),))
    worker.start()
    try:
        assert started.wait(20)
        with pytest.raises(TimeoutError, match='callback still pending'):
            audio.unsubscribe(tap, timeout=0)
        assert audio._lanes == [stale]
    finally:
        release.set()
        worker.join(20)
    assert not worker.is_alive()
    audio.unsubscribe(tap, timeout=1)
    stale.push(Block(0, 4, np.ones(4)))
    audio.unsubscribe(tap, timeout=0)
    assert calls == [0]
    assert audio._lanes == []


def _blocks(seconds, start=0):
    for n0 in range(start, start + int(seconds * CARD_RATE_HZ), 128):
        yield Block(0, n0, np.full(128, n0 % 7 / 10, np.float32))


def test_the_pump_records_while_the_owner_is_away(monkeypatch):
    """Three seconds with no owner drain, under the old 0.68 s chunk bound."""
    import time
    monkeypatch.setattr(chat_capture, 'PUMP_S', 0.05)
    audio = ReplayAudio(np.zeros(10))
    recorder = Recorder()
    capture = ChatCapture(audio, recorder, max_chunks=256)
    try:
        for k, block in enumerate(_blocks(3)):
            capture.push(block)
            if k % 20 == 19:
                time.sleep(20 * 128 / CARD_RATE_HZ)
        until = time.monotonic() + 10
        while capture.flushed_through < capture.received_through and time.monotonic() < until:
            time.sleep(0.01)
        assert capture.flushed_through == capture.received_through == 3 * CARD_RATE_HZ
        assert len(recorder.samples) == 3 * CARD_RATE_HZ and capture.overflows == 0
    finally:
        capture.close()
    assert len(recorder.threads) == 1 and not recorder.facts['chat_capture_incomplete']
    assert not capture._pump_thread.is_alive()


def test_nine_seconds_undrained_fit_the_default_bound():
    audio = ReplayAudio(np.zeros(10))
    recorder = Recorder()
    capture = ChatCapture(audio, recorder)
    for block in _blocks(9):
        capture.push(block)
    assert capture.overflows == 0
    capture.close()
    assert len(recorder.samples) == 9 * CARD_RATE_HZ
    assert not recorder.facts['chat_capture_incomplete']


def test_the_wav_header_is_patched_once_per_batch_not_per_block():
    audio = ReplayAudio(np.zeros(10))
    recorder = Recorder()
    capture = ChatCapture(audio, recorder)
    for block in _blocks(0.1):
        capture.push(block)
    capture.drain().result()
    assert len(recorder.samples) == 4864 and recorder.drains == 1
    capture.close()
