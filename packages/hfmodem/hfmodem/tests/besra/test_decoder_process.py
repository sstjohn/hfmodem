# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import asdict
import multiprocessing
import os
import select
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.besra.decoder_process import Decoded, DecoderProcess
from hfmodem.besra.phy.demodulator import DecodedFrame, Demodulator
from hfmodem.besra.phy.modulator import render_frame
from hfmodem.besra.radio import RollingDecoder
from hfmodem.core.audio import Block
from hfmodem.core.resample import to_card
from hfmodem.station.link import BesraLink


def eventually(predicate, timeout=30):
    end = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < end, 'decoder did not make progress'
        time.sleep(.01)


@pytest.fixture
def decoder():
    decoder = DecoderProcess()
    try:
        eventually(lambda: decoder.ready or decoder.failure)
        assert decoder.failure is None
        yield decoder
    finally:
        decoder.close()
    assert not decoder._child.is_alive()
    assert not decoder._reader.is_alive()
    assert not decoder._sender.is_alive()


def assert_same(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_same(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            assert_same(a, e)
    elif isinstance(expected, np.ndarray):
        if expected.dtype.kind in 'fc':
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
        else:
            np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, (float, complex, np.floating, np.complexfloating)):
        assert actual == pytest.approx(expected, rel=1e-6, abs=1e-6)
    else:
        assert actual == expected


def test_child_matches_rolling_frames_positions_and_order(decoder, monkeypatch):
    silence = np.zeros(12000, dtype='<i2')
    clip = to_card(np.concatenate([
        silence,
        render_frame(0x4C, payload=b'first frame', session_id=13), silence,
        render_frame(0x4D, payload=b'second frame', session_id=13), silence,
        render_frame(0x50, payload=b'PSK frame', session_id=13), silence,
    ]), 12000)
    expected, actual, ends = [], [], []
    reference = RollingDecoder(Demodulator(expect_session=lambda: 13, rx_epoch=lambda: 7),
                               lambda pos, frame: expected.append((pos, frame)))
    base = 7 * 48000
    reference._n = reference._pushed = reference._decoded_to = base
    blocks = [(base + at, clip[at:at + 9600]) for at in range(0, len(clip), 9600)]
    for _, samples in blocks:
        reference.push(samples)
        reference.pump()
    assert [frame.payload for _, frame in expected] == [b'first frame', b'second frame', b'PSK frame']

    def no_decode(*args, **kwargs):
        raise AssertionError('decode ran in the parent')
    monkeypatch.setattr(Demodulator, 'decode', no_decode)
    for at, samples in blocks:
        assert decoder.submit(3, 4, 5, at, samples, 13, 7)

    def collect():
        for result in decoder.poll():
            assert (result.serial, result.generation, result.channel_epoch) == (3, 4, 5)
            actual.extend(result.frames)
            ends.append(result.end)
        assert decoder.failure is None
        return decoder._pending == 0

    eventually(collect)
    assert ends == [at + len(samples) for at, samples in blocks]
    assert len(actual) == len(expected)
    for (pos, frame), (want_pos, want) in zip(actual, expected):
        assert pos == want_pos
        assert_same(asdict(frame), asdict(want))


def test_reset_replaces_partial_capture_and_preserves_absolute_positions(decoder):
    native = render_frame(0x4C, payload=b'after reset', session_id=14)
    clip = to_card(np.concatenate([np.zeros(6000), native, np.zeros(12000)]).astype('<i2'),
                   12000)
    assert decoder.submit(1, 1, 1, 0, clip[:48000], 13, 7)
    expected, actual = [], []
    reference = RollingDecoder(Demodulator(expect_session=lambda: 14, rx_epoch=lambda: 8),
                               lambda pos, frame: expected.append((pos, frame)))
    base = 20 * 48000
    reference._n = reference._pushed = reference._decoded_to = base
    for at in range(0, len(clip), 4800):
        samples = clip[at:at + 4800]
        reference.push(samples)
        reference.pump()
        assert decoder.submit(2, 2, 3, base + at, samples, 14, 8)

    def collect():
        for result in decoder.poll():
            if result.serial == 2:
                assert (result.generation, result.channel_epoch) == (2, 3)
                actual.extend(result.frames)
            else:
                assert not result.frames
        assert decoder.failure is None
        return decoder._pending == 0

    eventually(collect)
    assert len(actual) == len(expected) == 1
    assert actual[0][0] == expected[0][0]
    assert_same(asdict(actual[0][1]), asdict(expected[0][1]))


def fake_modem():
    received, faults = [], []
    modem = SimpleNamespace(receive_boundary=(0, 0), channel_epoch=0, active=False, burst=False,
                            expected_session=lambda: 13, rx_epoch=lambda: 7,
                            deliver_frames=lambda frames, **kw: received.append((frames, kw)),
                            receive_fault=lambda: faults.append(True), stop=lambda: None)
    return modem, received, faults


@pytest.fixture
def link():
    modem, received, faults = fake_modem()
    link = BesraLink(SimpleNamespace(audio=SimpleNamespace(samples=0)), modem=modem)
    try:
        eventually(lambda: link._decoder.ready or link._decoder.failure)
        assert link._decoder.failure is None
        yield link, received, faults
    finally:
        link.stop()


@pytest.mark.realtime
def test_poll_handoff_under_five_ms_with_stalled_child(link):
    link, _, faults = link
    if os.name != 'posix':
        pytest.skip('SIGSTOP requires POSIX')
    os.kill(link._decoder._child.pid, signal.SIGSTOP)
    calls = []
    try:
        # A stopped worker fills its input pipe; neither serialization nor pipe
        # capacity may make the station wait for it.
        for i in range(160):
            link.lane.push(Block(0, i * 4800, np.zeros(4800, np.float32)))
            start = time.perf_counter()
            link.poll()
            calls.append(time.perf_counter() - start)
        assert max(calls) < .005
        assert not faults
        # Every block but those handed over after the last overflow.
        assert link.lost_audio and link.lost_audio + link._next - link._read_to == 160 * 4800
    finally:
        os.kill(link._decoder._child.pid, signal.SIGCONT)


def test_audio_a_full_decoder_queue_drops_is_counted_without_our_own_key(link, monkeypatch):
    link, _, faults = link
    monkeypatch.setattr(link._decoder, 'poll', lambda: [])
    monkeypatch.setattr(link._decoder, 'submit', lambda serial, generation, epoch, at, *a: at < 38400)
    link._muted_spans.extend(([4800, 9600], [33600, None]))
    for at in range(0, 48000, 4800):
        link.lane.push(Block(0, at, np.zeros(4800, np.float32)))
        link.poll()
        if at == 33600:
            assert not link.lost_audio
    # Eight blocks waited and the ninth found no room; the last was refused alone.
    assert link.lost_audio == 33600 - 4800 and not faults


def test_burst_audio_dropped_is_logged_and_counted_once(link, monkeypatch, caplog):
    link, _, faults = link
    offered = []
    link.modem.burst = True

    def deliver(samples, *, at, **kw):
        offered.append(at)
        return 0 if at == 24000 else None
    link.modem.deliver_audio = deliver
    monkeypatch.setattr(link._decoder, 'poll', lambda: [])
    monkeypatch.setattr(link._decoder, 'submit', lambda serial, generation, epoch, at, *a: at < 28800)
    link._muted_spans.append([4800, 7200])
    for at in range(0, 28800, 4800):
        link.lane.push(Block(0, at, np.zeros(4800, np.float32)))
        link.poll()
    assert offered[-1] == 24000 and link.lost_audio == 24000 - 2400
    assert ['Burst' in r.message for r in caplog.records] == [True]
    # The decoder then loses the same stretch and one block more.
    link.lane.push(Block(0, 28800, np.zeros(4800, np.float32)))
    link.poll()
    assert link.lost_audio == 33600 - 2400 and not faults


@pytest.mark.skipif(os.name != 'posix', reason='SIGSTOP requires POSIX')
def test_a_decoder_slow_to_start_is_no_receive_fault_and_then_hears(monkeypatch):
    spawn = DecoderProcess.__init__

    def held(self):
        spawn(self)
        # Past the interpreter's own launch, which can drop a stop sent into it.
        time.sleep(.1)
        os.kill(self._child.pid, signal.SIGSTOP)
        assert not self.ready
    monkeypatch.setattr(DecoderProcess, '__init__', held)
    modem, received, faults = fake_modem()
    link = BesraLink(SimpleNamespace(audio=SimpleNamespace(samples=0)), modem=modem)
    call = to_card(np.concatenate([np.zeros(6000), render_frame(0x4C, payload=b'heard', session_id=13),
                                   np.zeros(12000)]).astype('<i2'), 12000)
    at = 0

    def hear(samples):
        nonlocal at
        link.lane.push(Block(0, at, np.asarray(samples, np.float32)))
        link.poll()
        at += len(samples)
    try:
        for _ in range(300):
            hear(np.zeros(2400))
        assert not faults
        os.kill(link._decoder._child.pid, signal.SIGCONT)
        eventually(lambda: link.poll() or link._decoder.ready)
        for start in range(0, len(call), 2400):
            hear(call[start:start + 2400])
        eventually(lambda: link.poll() or received)
        assert [frame.payload for (frame,), _ in received] == [b'heard']
        assert not faults
    finally:
        os.kill(link._decoder._child.pid, signal.SIGCONT)
        link.stop()


@pytest.mark.skipif(os.name != 'posix', reason='SIGSTOP requires POSIX')
def test_a_decoder_that_falls_behind_costs_the_queue_and_hears_the_next_frame(link, caplog):
    link, received, faults = link
    at = 0

    def hear(samples):
        nonlocal at
        link.lane.push(Block(0, at, np.asarray(samples, np.float32)))
        link.poll()
        at += len(samples)
    os.kill(link._decoder._child.pid, signal.SIGSTOP)
    try:
        for _ in range(140):
            hear(np.zeros(2400))
    finally:
        os.kill(link._decoder._child.pid, signal.SIGCONT)
    assert 'ARDOP decoder fell behind' in caplog.text
    call = to_card(np.concatenate([np.zeros(6000), render_frame(0x4C, payload=b'heard', session_id=13),
                                   np.zeros(12000)]).astype('<i2'), 12000)
    for start in range(0, len(call), 2400):
        hear(call[start:start + 2400])
    eventually(lambda: link.poll() or received)
    assert [frame.payload for (frame,), _ in received] == [b'heard']
    assert not faults


def test_link_passes_session_epochs_resets_and_muted_capture(link, monkeypatch):
    link, _, faults = link
    sent = []
    monkeypatch.setattr(link._decoder, 'submit', lambda *args: sent.append(args) or True)
    link.modem.receive_boundary = (2, 4800)
    link.modem.channel_epoch = 3
    link._muted_spans.append([6000, 7200])
    samples = np.full(9600, .1, np.float32)
    link.lane.push(Block(0, 0, samples))
    link.poll()
    serial, generation, channel, at, audio, session, epoch = sent[-1]
    assert (generation, channel, at, session, epoch) == (2, 3, 4800, 13, 7)
    np.testing.assert_allclose(audio[:1200], .1)
    np.testing.assert_array_equal(audio[1200:2400], 0)
    np.testing.assert_allclose(audio[2400:], .1)
    np.testing.assert_allclose(samples, .1)
    link.lane.flush_to(12000)
    link.lane.push(Block(0, 9600, np.zeros(7200, np.float32)))
    link.poll()
    assert sent[-1][0] != serial and sent[-1][3] == 12000
    assert not faults
    serial = sent[-1][0]
    # An input overflow: the lane resyncs past undrained capture. The decoder
    # keeps its stream and hears the lost indices as silence.
    link.lane.push(Block(0, 16800, np.full(2400, .2, np.float32)))
    link.lane.resync(19200)
    link.lane.push(Block(0, 19200, np.full(4800, .2, np.float32)))
    link.poll()
    serial_after, _, _, at, audio, _, _ = sent[-1]
    assert (serial_after, at, len(audio)) == (serial, 16800, 7200)
    np.testing.assert_array_equal(audio[:2400], 0)
    np.testing.assert_allclose(audio[2400:], .2)
    link.lane.fault(24000, 'timestamp loss')
    link.lane.push(Block(0, 24000, np.zeros(4800, np.float32)))
    link.poll()
    assert sent[-1][0] == serial and sent[-1][3] == 24000
    assert not faults


def test_link_starts_its_stream_at_the_first_capture_it_is_handed(link, monkeypatch):
    link, _, faults = link
    sent = []
    monkeypatch.setattr(link._decoder, 'submit', lambda *args: sent.append(args) or True)
    link.lane.push(Block(0, 480000, np.full(4800, .1, np.float32)))
    link.poll()
    link.lane.push(Block(0, 484800, np.full(4800, .1, np.float32)))
    link.poll()
    assert [(args[3], len(args[4])) for args in sent] == [(480000, 4800), (484800, 4800)]
    assert not faults


def test_link_filters_old_results_and_pre_key_ack_even_without_new_capture(link, monkeypatch):
    link, received, _ = link
    ack = DecodedFrame(0xFF, 13, True)
    data = DecodedFrame(0x4C, 13, True, b'data')
    link._keyed_at = 100
    serial = link._decoder_serial
    results = [Decoded(serial - 1, 0, 0, 0, [(200, data)]),
               Decoded(serial, 2, 3, 0, [(99, ack), (99, data), (100, ack)])]
    monkeypatch.setattr(link._decoder, 'poll', lambda: results)
    link.poll()
    assert received == [([data], dict(generation=2, channel_epoch=3)),
                        ([ack], dict(generation=2, channel_epoch=3))]


def test_child_failure_retires_receive_once(link):
    link, _, faults = link
    link._decoder._child.kill()
    link._decoder._child.join(timeout=5)
    eventually(lambda: link._decoder.failure)
    link.poll()
    link.poll()
    assert faults == [True]


def test_close_is_idempotent_and_reaps_stalled_child(decoder):
    if os.name != 'posix':
        pytest.skip('SIGSTOP requires POSIX')
    os.kill(decoder._child.pid, signal.SIGSTOP)
    decoder.close()
    decoder.close()
    assert not decoder._child.is_alive()
    assert not decoder._reader.is_alive()
    assert not decoder._sender.is_alive()


def test_close_stops_idle_child_cleanly(decoder):
    decoder.close()
    assert decoder._child.exitcode == 0


_PARENT = '''
import sys
import threading
from hfmodem.besra.decoder_process import DecoderProcess
from hfmodem.tests.besra.test_decoder_process import eventually
decoder = DecoderProcess()
eventually(lambda: decoder.ready or decoder.failure)
assert decoder.failure is None, decoder.failure
print(decoder._child.pid, flush=True)
sys.stdin.read()
decoder.close()
'''


@pytest.mark.realtime
@pytest.mark.skipif(os.name != 'posix', reason='SIGKILL requires POSIX')
def test_child_exits_after_parent_is_killed():
    parent = subprocess.Popen([sys.executable, '-c', _PARENT], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    child_pid = None
    try:
        assert select.select([parent.stdout], [], [], 30)[0]
        child_pid = int(parent.stdout.readline())
        parent.kill()
        # Spawned workers inherit stdout/stderr. EOF on both proves that the
        # killed parent's worker has closed them too.
        parent.communicate(timeout=10)
        assert parent.returncode == -signal.SIGKILL
        eventually(lambda: _gone(child_pid), timeout=10)
        child_pid = None
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        parent.stdin.close()
        parent.stdout.close()
        parent.stderr.close()


def _gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_audio_that_waited_behind_a_slow_window_joins_the_next_pass(monkeypatch):
    """2026-12-20 03:44Z: windows costing more than the air they added put the
    decoder 26 s behind, and the station's queue refused the capture."""
    from hfmodem.besra import decoder_process
    passes = []

    class Slow:
        def __init__(self, demod, on_frame):
            self.pushed = 0

        def push(self, samples):
            self.pushed += len(samples)

        def pump(self):
            passes.append(self.pushed)
            time.sleep(.3)
    monkeypatch.setattr('hfmodem.besra.radio.RollingDecoder', Slow)
    monkeypatch.setattr('hfmodem.core.childproc.lower_priority', lambda nice: None)
    inbox, feed = multiprocessing.Pipe(duplex=False)
    results, out = multiprocessing.Pipe(duplex=False)
    child = threading.Thread(target=decoder_process._decode, args=(inbox, out), daemon=True)
    child.start()
    assert results.recv() == 'ready'
    n, block = 60, np.zeros(2400, np.float32)
    # Drained while the audio goes in, as the station does: a loaded machine
    # gives a pipe a few KB, and both ends then wait on a full one.
    ends = []
    reader = threading.Thread(target=lambda: ends.extend(results.recv().end for _ in range(n)),
                              daemon=True)
    reader.start()
    start = time.monotonic()
    for i in range(n):
        time.sleep(max(0, start + (i + 1) * .05 - time.monotonic()))
        feed.send((1, 0, 0, i * 2400, block, None, 0))
    sent = time.monotonic()
    reader.join(10)
    assert time.monotonic() - sent < 2
    feed.send(None)
    child.join(5)
    assert ends == [(i + 1) * 2400 for i in range(n)]
    assert passes[-1] == n * 2400 and len(passes) < n / 2
