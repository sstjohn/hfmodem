# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WASAPI stream faults on the scripted backend: silence, latch, then unkey."""
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import audio
from hfmodem.station.arbiter import TxArbiter
from hfmodem.tests.core.test_arbiter import Card, LineRig, background, joined, lease_of, req
from hfmodem.tests.core.test_wasapi_streams import backend as backend, card

XRUNS = ['input_overflow', 'output_underflow', 'input_underflow', 'output_overflow']
FAULTS = XRUNS + ['backstep', 'non-finite', 'callback', 'removed', 'stalled']


@pytest.fixture
def stream(backend):
    _, made, _ = backend
    opened = []

    def open_(**kw):
        sa = card(**kw) if kw.pop('duplex', True) else audio.StationAudio(
            input_device=0, output_device=None, **kw)
        opened.append(sa)
        sa.open()
        return sa, made[-1]
    yield open_
    for sa in opened:
        sa.close()


class Live:
    """Keeps a scripted stream delivering, as a device does until it is removed."""

    def __init__(self, s):
        self.s, self.k = s, 0
        self.lock, self.stopped = threading.Lock(), threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while not self.stopped.wait(.002):
            self.tick()

    def tick(self, stamp=None, **kw):
        with self.lock:
            self.k += 1
            self.s.tick(100. + self.k * 128 / 48000 if stamp is None else stamp, **kw)

    def stop(self, wait=True):
        self.stopped.set()
        if wait:
            self.thread.join(5)


def inject(fault, sa, s, monkeypatch, live=None):
    tick = s.tick if live is None else live.tick
    if fault in XRUNS:
        tick(100.003 if live is None else None, status=SimpleNamespace(**{fault: True}))
    elif fault == 'backstep':
        tick(99.)
    elif fault == 'non-finite':
        tick(float('nan'))
    elif fault == 'callback':
        monkeypatch.setattr(sa, '_fill', lambda *a: 1 / 0)
        tick(100.003 if live is None else None)
    elif fault == 'removed':
        # PortAudio reports the stop while the last callbacks are still fresh.
        s.active = False
        s.options['finished_callback']()
    else:
        if live is not None:
            live.stop(wait=False)
        monkeypatch.setattr(audio, 'CALLBACKS_STOPPED_S', -1.)


@pytest.mark.parametrize('fault', FAULTS)
@pytest.mark.parametrize('streaming', [False, True])
def test_a_fault_latches_silences_and_refuses_transmit(stream, monkeypatch, fault, streaming):
    sa, s = stream()
    if streaming:
        sa.arm_stream(sa.samples, capacity=4096).write(np.ones(4096, np.float32))
    else:
        sa.arm_burst(np.ones(4096, np.float32), at=sa.samples)
    assert sa.fault() is None and sa.telemetry()['timing_valid']
    inject(fault, sa, s, monkeypatch)
    assert sa.fault() is not None
    for i in range(8):
        s.tick(100.006 + i * .003)
        assert not s.out.any()
    with pytest.raises(audio.AudioError, match='timing is invalid'):
        sa.alive()
    sa.cancel_burst()
    for arm in (lambda: sa.arm_burst(np.ones(8), at=sa.samples),
                lambda: sa.reserve_burst(np.ones(8), sa.samples, sa.samples + 48000),
                lambda: sa.arm_stream(sa.samples, 128)):
        with pytest.raises(audio.AudioError):
            arm()
    report = json.loads(json.dumps(sa.telemetry()))
    assert report['timing_valid'] is False
    assert report['fault']['reason'] == str(sa.fault())
    if fault in XRUNS:
        assert report['xruns'][fault] == 1 and report['fault']['reason'] == fault.replace('_', ' ')


def test_the_callback_latches_without_a_lock_a_lane_or_a_log(stream, monkeypatch, caplog):
    sa, s = stream()
    told = []

    class Lane:
        def push(self, block):
            told.append('push')

        def resync(self, n0):
            told.append('resync')

        def fault(self, at, why):
            told.append('fault')

        def flush_to(self, end):
            pass

    sa.subscribe(Lane())
    sa.arm_burst(np.ones(4096, np.float32), at=sa.samples)
    caplog.clear()
    assert sa._lock.acquire(timeout=1)
    try:
        ticked = threading.Thread(
            target=lambda: s.tick(100.003, status=SimpleNamespace(input_overflow=True)))
        ticked.start()
        ticked.join(5)
        assert not ticked.is_alive(), 'the faulting callback waited on the audio lock'
        assert sa.fault() is not None and not s.out.any()
        assert not told and not caplog.records
    finally:
        sa._lock.release()


def test_the_clock_runs_on_and_the_cut_is_held_at_the_fault(stream, monkeypatch):
    sa, s = stream()
    for i in range(4):
        s.tick(100.003 + i * 128 / 48000)
    silent_from = sa.samples + sa.loop_lat
    t0 = audio.time.monotonic()
    monkeypatch.setattr(audio.time, 'monotonic', lambda: t0)
    assert sa.cut_now() == sa.sample_now()
    s.tick(100.1, status=SimpleNamespace(output_underflow=True))
    assert sa.telemetry()['fault']['sample'] == silent_from
    before = sa.sample_now()
    monkeypatch.setattr(audio.time, 'monotonic', lambda: t0 + 5)
    assert sa.sample_now() == before + 5 * 48000 > silent_from
    assert sa.cut_now() == silent_from


@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('stalls', ['push', 'push_tx', 'trace'])
def test_a_callback_that_resumes_after_the_latch_emits_nothing(stream, monkeypatch,
                                                              streaming, stalls):
    sa, s = stream()
    entered, release, heard = threading.Event(), threading.Event(), []

    def stall(*a):
        entered.set()
        assert release.wait(30)

    class Stuck:
        def push(self, block):
            if stalls == 'push':
                stall()

        def push_tx(self, n0, pcm):
            heard.append((n0, pcm))
            if stalls == 'push_tx':
                stall()

        def flush_to(self, end):
            pass

    if streaming:
        tx = sa.arm_stream(sa.samples, capacity=48000)
        tx.write(np.ones(48000, np.float32))
    else:
        sa.arm_burst(np.ones(48000, np.float32), at=sa.samples)
    for i in range(40):
        s.tick(100.003 + i * 128 / 48000)
    assert s.out.any(), 'the armed audio must be going out before the stall'
    went_out = tx.emitted if streaming else sa._emitted
    silent_from = sa.samples + sa.loop_lat
    sa.subscribe(Stuck())
    if stalls == 'trace':
        sa.trace = SimpleNamespace(stamp=stall)
    stalled = threading.Thread(target=lambda: s.tick(100.2))
    stalled.start()
    try:
        assert entered.wait(10)
        assert (tx.emitted if streaming else sa._emitted) == went_out, \
            'a block that may still be zeroed is not progress'
        if streaming:
            assert tx.progress.end <= silent_from and tx.queued == tx.written - went_out
        monkeypatch.setattr(audio, 'CALLBACKS_STOPPED_S', -1.)
        assert sa.fault() is not None
        cut = sa.cut_now()
        sa.disarm()
    finally:
        release.set()
        stalled.join(10)
    assert not s.out.any()
    assert (tx.emitted if streaming else sa._emitted) == went_out
    assert sa.cut_now() == cut == sa.telemetry()['fault']['sample'] == silent_from
    assert sa.tx_fault() == dict(reason=str(sa.fault()), not_sent_from=silent_from - sa.loop_lat)
    if stalls != 'push':
        assert heard[-1][0] == sa.tx_fault()['not_sent_from'] and heard[-1][1].any(), \
            'the lane keeps the attempted PCM; the marker says it was not sent'


def test_a_rearmed_burst_is_not_charged_a_block_staged_for_the_one_before(stream):
    sa, s = stream()
    entered, release = threading.Event(), threading.Event()

    class Slow:
        def push(self, block):
            pass

        def push_tx(self, n0, pcm):
            if release.is_set():
                return
            entered.set()
            assert release.wait(30)

        def flush_to(self, end):
            pass

    sa.arm_burst(np.ones(48000, np.float32), at=sa.samples)
    for i in range(15):
        s.tick(100.003 + i * 128 / 48000)
    assert sa._emitted
    sa.subscribe(Slow())
    slow = threading.Thread(target=lambda: s.tick(100.2))
    slow.start()
    try:
        assert entered.wait(10)
        sa.cancel_burst()
        sa.arm_burst(np.ones(48000, np.float32), at=sa.samples + 48000)
    finally:
        release.set()
        slow.join(10)
    assert sa.fault() is None and sa._emitted == sa._consumed == 0


@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('raises', ['push', 'push_tx', 'trace'])
def test_a_callback_failure_books_only_the_audio_that_went_out(stream, streaming, raises):
    sa, s = stream()

    class Failing:
        def push(self, block):
            if raises == 'push':
                raise RuntimeError('scripted lane failure')

        def push_tx(self, n0, pcm):
            if raises == 'push_tx':
                raise RuntimeError('scripted lane failure')

        def flush_to(self, end):
            pass

    if streaming:
        tx = sa.arm_stream(sa.samples, capacity=48000)
        tx.write(np.ones(48000, np.float32))
    else:
        sa.arm_burst(np.ones(48000, np.float32), at=sa.samples)
    for i in range(40):
        s.tick(100.003 + i * 128 / 48000)
    went_out = tx.emitted if streaming else sa._emitted
    assert went_out and s.out.any()
    n0 = sa.samples
    sa.subscribe(Failing())
    if raises == 'trace':
        def stamp(*a):
            raise RuntimeError('scripted lane failure')
        sa.trace = SimpleNamespace(stamp=stamp)
    s.tick(100.2)
    assert not s.out.any()
    assert (tx.emitted if streaming else sa._emitted) == went_out
    assert sa.telemetry()['fault']['sample'] == n0 + sa.loop_lat
    assert 'scripted lane failure' in str(sa.fault())
    s.tick(100.203)
    assert not s.out.any()
    assert (tx.emitted if streaming else sa._emitted) == went_out


def test_stopped_callbacks_are_found_by_asking_and_never_by_our_own_close(stream, monkeypatch):
    sa, s = stream()
    monkeypatch.setattr(audio, 'CALLBACKS_STOPPED_S', .25)
    now = sa._entered_at
    monkeypatch.setattr(audio.time, 'monotonic', lambda: now + .2)
    assert sa.fault() is None
    monkeypatch.setattr(audio.time, 'monotonic', lambda: now + .3)
    assert 'callbacks stopped' in str(sa.fault())
    assert sa.failure is sa.fault()

    sa, s = stream()
    sa.close()
    s.options['finished_callback']()
    monkeypatch.setattr(audio.time, 'monotonic', lambda: now + 60)
    assert sa.fault() is None and sa.failure is None


@pytest.mark.parametrize('duplex', [False, True])
def test_close_does_not_hide_callbacks_that_had_already_stopped(stream, monkeypatch, duplex):
    sa, s = stream(duplex=duplex)
    monkeypatch.setattr(audio, 'CALLBACKS_STOPPED_S', .25)
    real = audio.time.monotonic
    monkeypatch.setattr(audio.time, 'monotonic', lambda: real() + 60)
    sa.close()
    report = sa.telemetry()
    assert report['timing_valid'] is False
    assert 'callbacks stopped' in report['fault']['reason']


def test_a_removed_device_never_raises_from_the_clock(stream):
    sa, s = stream()
    s.active = False
    s.options['finished_callback']()
    assert 'device removed' in str(sa.fault())
    assert sa.sample_now() >= 0 and sa.cut_now() >= 0


@pytest.mark.parametrize('clock', ['currentTime', 'inputBufferAdcTime', 'outputBufferDacTime'])
def test_a_timestamp_backstep_cannot_become_loss_on_rebound(stream, clock):
    sa, s = stream()
    t = SimpleNamespace(currentTime=100.003, inputBufferAdcTime=99.993,
                        outputBufferDacTime=100.017)
    setattr(t, clock, getattr(t, clock) - 1.)
    out = np.ones((128, 1), np.float32)
    sa._callback(np.zeros((128, 1), np.float32), out, 128, t, SimpleNamespace())
    assert not out.any()
    for i in range(500):
        s.tick(100.006 + i * 128 / 48000)
    assert sa.lost == sa.estimated_lost == 0
    assert 'backstep' in sa.telemetry()['fault']['reason']


def test_a_sustained_timestamp_gap_invalidates_without_claiming_measured_loss(stream, caplog):
    sa, s = stream()
    sa.arm_burst(np.ones(48000, np.float32), at=sa.samples)
    caplog.clear()
    for i in range(500):
        s.tick(100.1 + (i + 1) * 128 / 48000)
        if sa.fault() is not None:
            assert not s.out.any()
    assert sa.lost == 0 and sa.estimated_lost > 0
    assert 'timestamp gap' in str(sa.fault())
    assert not caplog.records


def test_telemetry_records_the_format_and_whole_run_distributions(stream):
    sa, s = stream(blocksize=0)
    s.tick(100.004, frames=64)
    s.tick(100.010, frames=128)
    report = json.loads(json.dumps(sa.telemetry()))
    assert report['requested'] == dict(rate=48000, channels=1, dtype='float32', blocksize=0,
        latency='low', wasapi_mode='exclusive', wasapi_auto_convert=False)
    assert report['blocksize'] == 128
    assert report['negotiated']['rate'] == 48000
    assert report['negotiated']['channels'] == [1, 1]
    assert report['negotiated']['dtype'] == ['float32', 'float32']
    assert report['negotiated']['latency_s'] == [.010, .014]
    native = report['negotiated']['native_format']
    assert native['input']['rate'] == native['output']['rate'] == 48000
    assert native['host_buffer_frames'] == [128, 128]
    assert report['callback_frames'] == {'128': 2, '64': 1}
    assert report['latency']['input_stamp_age_s']['count'] == 3
    assert report['latency']['callback_interval_s']['count'] == 2
    assert report['latency']['output_stamp_lead_s']['p99'] == pytest.approx(.014, abs=.0001)
    assert report['timing_provenance'] == 'nominal' and report['converter_timing_proven'] is False
    assert report['xruns'] == dict.fromkeys(XRUNS, 0)
    assert report['timing_valid'] is True and report['fault'] is None


def test_capture_only_telemetry_never_claims_measured_converter_timing(stream):
    sa, _ = stream(duplex=False)
    report = sa.telemetry()
    assert report['timing_provenance'] == 'nominal' and report['converter_timing_proven'] is False
    assert report['negotiated']['channels'] == [1, None]
    assert report['negotiated']['dtype'] == ['float32', None]


def test_the_policy_host_stays_nominal_if_the_post_open_host_query_fails(stream, monkeypatch):
    monkeypatch.setattr(audio, 'host_api_name', lambda stream: None)
    sa, _ = stream()
    assert sa.lat_provenance == 'nominal' and sa.lost == 0


# -- the arbiter ---------------------------------------------------------------

@pytest.fixture
def live():
    running = []

    def start(s):
        running.append(Live(s))
        return running[-1]
    yield start
    for ticker in running:
        ticker.stop(wait=False)


@pytest.fixture
def station(stream, live):
    """An arbiter on the WASAPI card, its scripted stream delivering."""
    made = []

    def make():
        sa, s = stream()
        sa.wait_until_dac = lambda *a, **kw: None
        rig = LineRig(Card())
        made.append(TxArbiter(sa, rig))
        return sa, s, made[-1], rig, live(s)
    yield make
    for arb in made:
        arb.close()


@pytest.fixture
def keyed(stream, live):
    """A lease keyed on a scripted clock, then handed the WASAPI card to supervise."""
    made = []

    def make():
        sa, s = stream()
        clock = Card()
        rig = LineRig(clock)
        arb = TxArbiter(clock, rig)
        made.append((arb, clock))
        lease = lease_of(arb).__enter__()
        assert rig.keyed
        ticker = live(s)
        arb.audio = sa
        return sa, s, arb, rig, lease, ticker
    yield make
    for arb, clock in made:
        arb.audio = clock
        arb.close()


@pytest.mark.parametrize('fault', ['input_overflow', 'backstep', 'removed', 'stalled'])
@pytest.mark.parametrize('path', ['lease', 'burst', 'reserved'])
def test_faulted_audio_refuses_every_arbiter_key_path(station, monkeypatch, fault, path):
    sa, s, arb, rig, ticker = station()
    inject(fault, sa, s, monkeypatch, ticker)
    if path == 'reserved':
        assert arb.submit_result(req(lead_s=.02)).outcome == 'error'
    else:
        with pytest.raises(audio.AudioError):
            lease_of(arb).__enter__() if path == 'lease' else arb.submit(req())
    assert not rig.keyed and not any(call[0] == 'key' for call in rig.calls)


@pytest.mark.parametrize('reserved', [False, True])
def test_a_fault_during_final_admission_never_keys(station, monkeypatch, reserved):
    sa, s, arb, rig, ticker = station()

    def admit():
        inject('input_overflow', sa, s, monkeypatch, ticker)
    if reserved:
        assert arb.submit_result(req(lead_s=.02, admit=admit)).outcome == 'error'
    else:
        with pytest.raises(audio.AudioError):
            arb.submit(req(admit=admit))
    assert not rig.keyed and not any(call[0] == 'key' for call in rig.calls)


@pytest.mark.parametrize('fault', ['input_overflow', 'callback', 'removed'])
def test_a_fault_releases_a_keyed_lease(keyed, monkeypatch, fault):
    sa, s, arb, rig, lease, ticker = keyed()
    inject(fault, sa, s, monkeypatch, ticker)
    assert lease._flight.done.wait(10)
    assert not rig.keyed and lease._flight.drained.is_set()
    assert lease._flight.reason == str(sa.fault())


@pytest.mark.parametrize('reserved', [False, True])
@pytest.mark.parametrize('fault', ['input_overflow', 'callback', 'removed', 'stalled'])
def test_a_fault_unkeys_finite_tx_whose_mark_callback_is_stalled(station, monkeypatch,
                                                                reserved, fault):
    sa, s, arb, rig, ticker = station()
    marked, resume = threading.Event(), threading.Event()

    def mark(_):
        marked.set()
        assert resume.wait(30)

    request = req(audio=np.ones(4800, np.float32), marks=([0], mark),
                  lead_s=.02 if reserved else None)
    thread, result = background(lambda: arb.submit_result(request))
    try:
        assert marked.wait(10)
        flight = arb._flight
        assert flight.key_done.is_set() and rig.keyed
        inject(fault, sa, s, monkeypatch, ticker)
        assert flight.done.wait(10), 'the supervisor must unkey without the owner returning'
        assert not resume.is_set() and thread.is_alive()
        assert not rig.keyed and flight.stop.is_set() and flight.drained.is_set()
        assert flight.reason == str(sa.fault())
    finally:
        resume.set()
        joined(thread)
    assert result[0].outcome != 'sent' and arb.sent == 0
    assert arb._owner is None


def test_the_unkey_waits_on_no_stalled_subscriber_and_no_lock(keyed, monkeypatch):
    sa, s, arb, rig, lease, ticker = keyed()
    entered, release = threading.Event(), threading.Event()

    class Stuck:
        def push(self, block):
            entered.set()
            assert release.wait(30)

        def resync(self, n0):
            assert release.wait(30)

        def flush_to(self, end):
            pass

    held = []
    try:
        with arb._admit:
            # Under the admission lock so only the latched removal, not the
            # lease's own stall check, can be what halts the flight.
            sa.arm_burst(np.ones(48000, np.float32), at=sa.samples)
            sa.subscribe(Stuck(), removable=True)
            assert entered.wait(10)
            for lock in (sa._lock, lease._stream_lock):
                assert lock.acquire(timeout=1)
                held.append(lock)
            inject('removed', sa, s, monkeypatch, ticker)
        deadline = audio.time.perf_counter() + .5
        while rig.keyed and audio.time.perf_counter() < deadline:
            audio.time.sleep(.002)
        assert not rig.keyed, 'PTT stayed up behind a stalled subscriber or a held lock'
        assert sa._burst is None, 'containment must drop armed audio without the lock'
        assert lease._flight.reason == str(sa.fault())
    finally:
        release.set()
        for lock in held:
            lock.release()
    assert lease._flight.done.wait(10)


def test_a_fault_cut_is_where_the_silence_began_not_where_the_halt_ran(keyed, monkeypatch):
    sa, s, arb, rig, lease, ticker = keyed()
    with arb._admit:
        ticker.stop()
        silent_from = sa.samples + sa.loop_lat
        s.tick(200., status=SimpleNamespace(input_overflow=True))
        real = audio.time.monotonic
        monkeypatch.setattr(audio.time, 'monotonic', lambda: real() + 2)
        assert sa.sample_now() > silent_from
    assert lease._flight.done.wait(10)
    assert lease._flight.cut == silent_from
    assert not rig.keyed
