# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import asdict
import os
import select
import signal
import subprocess
import sys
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
    modem = SimpleNamespace(receive_boundary=(0, 0), channel_epoch=0, active=False,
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
        assert faults
    finally:
        os.kill(link._decoder._child.pid, signal.SIGCONT)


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
    link.lane.push(Block(0, 19200, np.zeros(4800, np.float32)))
    link.poll()
    assert sent[-1][0] != serial and sent[-1][3] == 19200
    assert faults == [True]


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
