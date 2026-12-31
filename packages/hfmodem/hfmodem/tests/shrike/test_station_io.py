# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR's existing producer uses station capture and the real arbiter policy."""
from contextlib import contextmanager
import gc
import threading
import time
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from hfmodem.core.audio import BurstInvalidated, StreamChunk, StreamFault
from hfmodem.shrike import onair, pactor1
from hfmodem.shrike.p4budget import LongDeadline
from hfmodem.shrike.station_io import StationInput
from hfmodem.shrike.timing import ptt_lead_warning
from hfmodem.station.arbiter import LIVE, Refused, TxArbiter, TxRequest
from hfmodem.station.link import Waveform

PTY = pytest.mark.posix_only(
    "the PTC serial endpoint is a pty; Windows has none and refuses a PTC station without a virtual COM bridge")


class Capture:
    def __init__(self):
        self.samples = 0
        self.holdback, self.loop_lat, self.blocksize = 660, 1152, 128
        self.lat, self.tx_latency_n = 1152, 0
        self.closed = False
        self.pending = None
        self.sent, self.cancelled = [], 0
        self.before_wait = lambda: None

    def sample_now(self):
        return float(self.samples)

    def alive(self):
        pass

    def wait_until_dac(self, frame, **options):
        self.wait_until(frame + self.loop_lat, **options)

    def wait_until(self, index, **options):
        self.before_wait()
        self.samples = max(self.samples, index)

    def arm_burst(self, audio, at):
        self.pending = (at, np.array(audio, copy=True))
        return at

    def cancel_burst(self):
        self.pending = None
        self.cancelled += 1

    def finish_burst(self):
        if self.pending is None:
            return self.samples
        at, samples = self.pending
        self.sent.append(self.pending)
        self.pending = None
        return at + len(samples)


class Keyer:
    max_key_s = 40
    retired = keyed = closed = False
    line_state = 'low'

    def __init__(self):
        self.edges = []

    def dial(self):
        return 7100000

    @contextmanager
    def pin_dial(self):
        yield 7100000

    def key(self, *args, **kwargs):
        self.keyed = True
        self.line_state = 'high'
        self.edges.append(True)
        return object()

    def unkey(self, token):
        self.keyed = False
        self.line_state = 'low'
        self.edges.append(False)


class PollingCapture(Capture):
    """Indexed card with the actual wait callback/deadline contract."""
    def __init__(self):
        super().__init__()
        self.wait_options = []

    def wait_until(self, index, **options):
        self.wait_options.append(options)
        self.before_wait()
        while self.samples < index:
            if options.get('cancelled') is not None and options['cancelled']():
                raise BurstInvalidated('cancelled')
            if options.get('deadline') is not None and time.monotonic() >= options['deadline']:
                raise BurstInvalidated('audio wait deadline expired')
            self.samples = min(index, self.samples + 480)


def port(*, capture_factory=Capture, **options):
    audio, rig = capture_factory(), Keyer()
    station = SimpleNamespace(audio=audio, rig=rig,
        cfg=SimpleNamespace(declared_power_w=10, rig=SimpleNamespace(power_w=10)))
    station.arbiter = TxArbiter(audio, rig, drive=.6)
    link = SimpleNamespace(station=station, waveform=Waveform('pactor', 48000), lost_audio=0)
    return StationInput(link, **options), station


def chunk(at, samples, *faults):
    return StreamChunk(at, np.asarray(samples, np.float32), faults, ())


def test_indexed_reads_preserve_partials_and_copy_capture():
    live, st = port()
    first = np.arange(9, dtype=np.float32)
    live.feed(chunk(0, first))
    live.feed(chunk(9, [9, 10, 11]))
    first[:] = -1
    np.testing.assert_array_equal(live.read(4), np.arange(4))
    np.testing.assert_array_equal(live.take_until(10), np.arange(4, 10))
    np.testing.assert_array_equal(live.read(2), [10, 11])
    assert live.pos == 12
    # Reads never advance the station's clock or tick an ARQ engine.
    assert st.audio.samples == 0 and not st.rig.edges
    assert live.key_notice == 1536 and live.holdback == 660
    st.audio.samples = 100
    assert live.backlog_n == 88


def test_capture_handoff_may_cross_threads_but_consumer_state_cannot():
    live, _ = port()
    producer = threading.Thread(target=lambda: live.feed(chunk(0, [1, 2])))
    producer.start()
    producer.join()
    assert live.read(1).tolist() == [1]
    failures = []

    def intruder():
        for operation in (lambda: live.read(1), lambda: live.flush_to(1), live.close):
            try:
                operation()
            except RuntimeError as exc:
                failures.append(str(exc))

    other = threading.Thread(target=intruder)
    other.start()
    other.join()
    assert len(failures) == 3 and not live.closed
    assert live.read(1).tolist() == [2]


@pytest.mark.parametrize('cause', ['flush'])
def test_unauthorized_flush_still_retires_capture(cause):
    live, st = port()
    live.feed(chunk(0, [1, 2], StreamFault(1, cause, 1)))
    with pytest.raises(ConnectionAbortedError, match=cause):
        live.read(2)
    assert live.closed and live._frames.empty()
    assert not st.rig.edges and not st.audio.closed and not st.rig.closed


def test_the_streams_start_up_overflow_is_no_capture_fault():
    live, _ = port()
    live.feed(chunk(0, [1, 2], StreamFault(0, 'resync', 1)))
    assert live.read(2).tolist() == [1, 2] and not live.closed


def test_unreported_index_gap_preserves_card_indices_and_shared_devices():
    live, st = port()
    live.feed(chunk(4, [4, 5]))
    assert live.read(6).tolist() == [0, 0, 0, 0, 4, 5]
    assert live.pos == 6 and live.rx_skipped == 4 and live.xruns == 1
    assert not live.closed and not st.audio.closed and not st.rig.closed


def test_duplicate_capture_never_replays_audio_and_keeps_the_contact():
    live, _ = port()
    live.feed(chunk(0, [0, 1, 2]))
    assert live.read(3).tolist() == [0, 1, 2]
    live.feed(chunk(1, [1, 2, 3]))
    assert live.read(1).tolist() == [3] and live.pos == 4
    assert not live.closed


@pytest.mark.parametrize('skew', [128, -52])
def test_a_flush_after_a_capture_hole_names_our_carriers_end_on_the_moved_grid(skew):
    """12-19 2217Z: 128 samples of air lost under NC3Z's P1 link moved the grid,
    the next burst's flush named its end there (`end - tx_skew`), and refusing it
    failed the session 2.5 s into the link."""
    live, _ = port()
    burst = 4800
    live.feed(chunk(0, np.arange(10000)))
    first, end = live.transmit(np.full(burst, .1, np.float32), at=2000, settle=.01)
    assert (first, end) == (2000, 2000 + burst)
    live.flush_to(end - skew)
    assert live.read(3).tolist() == list(range(end - skew, end - skew + 3))
    live.transmit(np.full(burst, .1, np.float32), at=8000, settle=.01)
    live.flush_to(8000 + burst)
    # One transmission authorizes one flush, and never one a burst away; a
    # refused flush is a fault of this contact's capture.
    with pytest.raises(ConnectionAbortedError, match='completed transmission'):
        live.flush_to(live.pos + 1)
    again, _ = port()
    again.feed(chunk(0, np.arange(10000)))
    first, end = again.transmit(np.full(burst, .1, np.float32), at=2000, settle=.01)
    with pytest.raises(ConnectionAbortedError, match='completed transmission'):
        again.flush_to(end + burst)
    assert again.capture_broken and again.closed


def test_ready_reads_do_not_wait_for_unhanded_capture_or_discard_a_suffix():
    live, st = port()
    st.audio.samples = 10000
    live.feed(chunk(0, [0, 1, 2]))
    assert live.read(1).tolist() == [0]
    live.feed(chunk(3, [3, 4]))
    assert live.read_ready().tolist() == [1, 2, 3, 4]
    assert live.pos == 5 and not live.read_ready().size
    live.feed(chunk(5, [5]))
    assert live.read(1).tolist() == [5]


def test_capture_floor_requires_own_completed_transmit():
    live, _ = port()
    live.feed(chunk(0, [0, 1, 2]))
    assert live.read(1).tolist() == [0]
    with pytest.raises(ConnectionAbortedError, match='completed transmission'):
        live.flush_to(2)
    assert live.capture_broken and live.closed and live.pos == 1


def test_capture_overflow_is_a_missed_interval_but_a_stopped_source_is_explicit():
    live, _ = port(depth=1)
    live.feed(chunk(0, np.zeros(4801)))
    assert live._frames.qsize() == 1
    assert live.read(4800).size == 4800 and not live.closed
    live.feed(chunk(4801, [42]))
    assert live.read(2).tolist() == [0, 42]
    assert live.xruns and live.rx_skipped == live.link.lost_audio == 1
    stalled, _ = port(stall_timeout=.01)
    with pytest.raises(ConnectionAbortedError, match='capture stopped'):
        stalled.read(1)
    assert stalled.closed


def test_our_own_key_is_not_counted_as_lost_audio():
    live, st = port(depth=1)
    live.feed(chunk(0, np.zeros(480)))

    def while_keyed():
        if st.rig.keyed:
            live.feed(chunk(st.audio.samples, np.zeros(480)))
            assert not live.link.lost_audio
            fed.append(st.audio.samples)
    fed, st.audio.before_wait = [], while_keyed
    live.transmit(np.full(4800, .1, np.float32), at=2000, settle=.01)
    assert fed
    released = live.keyed_at + round(live.keyed_s * 48000)
    live.feed(chunk(released - 100, np.zeros(480)))
    assert live.link.lost_audio == 380


def test_external_cancellation_wakes_and_retires_the_capture_on_its_owner():
    live, st = port(stall_timeout=10)
    began, errors = threading.Event(), []

    def owner():
        began.set()
        try:
            live.read(1)
        except ConnectionAbortedError as exc:
            errors.append(str(exc))
        finally:
            live.close()

    worker = threading.Thread(target=owner)
    worker.start()
    assert began.wait(10)
    live.cancel()
    worker.join(10)
    assert not worker.is_alive() and errors == ['PACTOR station input closed']
    assert live.closed and live._frames.empty()
    assert not st.rig.edges and not st.audio.closed and not st.rig.closed


def test_own_transmit_flush_keeps_queued_peer_suffix_and_actual_ptt():
    live, st = port()
    end = 1000 + 8
    live.feed(chunk(0, np.arange(end + 5)))
    forbidden = lambda on: pytest.fail('the protocol must not key the shared rig')
    assert live.transmit(np.full(8, .15, np.float32), at=1000, settle=.01,
                         key=forbidden) == (1000, end)
    assert st.rig.edges == [True, False]
    assert live.keyed_at == 520 and live.keyed_s == (end - 520) / 48000
    assert live.corrected_emission_start == 1000 and live.corrected_emission_end == end
    np.testing.assert_allclose(st.audio.sent[0][1], .15, rtol=0, atol=1e-8)
    live.flush_to(end)
    np.testing.assert_array_equal(live.read(5), np.arange(end, end + 5))
    live.feed(chunk(end + 5, [42], StreamFault(end, 'flush', 1)))
    assert live.read(1).tolist() == [42]
    assert not live.closed
    # An identical later flush cannot reuse a consumed permission.
    live.feed(chunk(end + 6, [43], StreamFault(end, 'flush', 2)))
    with pytest.raises(ConnectionAbortedError, match='flush'):
        live.read(1)


def test_closed_contacts_do_not_retain_completed_requests(monkeypatch):
    old, st = port()
    requests = []
    submit = st.arbiter.submit

    def record(request):
        requests.append(weakref.ref(request))
        return submit(request)

    monkeypatch.setattr(st.arbiter, 'submit', record)
    try:
        assert old.transmit(np.full(8, .15, np.float32), at=1000) == (1000, 1008)
        old.close()
        fresh = StationInput(old.link)
        old_ref = weakref.ref(old)
        del old
        assert fresh.transmit(np.full(8, .15, np.float32), at=3000) == (3000, 3008)
        fresh.close()
    finally:
        # A live supervisor may still hold its last flight until it exits.
        st.arbiter.close()
    gc.collect()
    assert len(requests) == 2 and all(request() is None for request in requests)
    assert old_ref() is None
    assert fresh._birth_tx.sequence == 1 and st.arbiter.transmit_history().sequence == 2


def test_keyed_start_clears_before_next_submit_owner_poll_fails():
    fail = False

    def service():
        if fail:
            raise RuntimeError('owner serial failed before submit')

    live, st = port(capture_factory=PollingCapture, owner_poll=service)
    try:
        assert live.transmit(np.full(4800, .15, np.float32), at=4000) == (4000, 8800)
        assert live.keyed_start == 4000
        samples = st.audio.samples
        fail = True
        with pytest.raises(RuntimeError, match='owner serial failed before submit'):
            live.transmit(np.full(4800, .15, np.float32), at=20000)
        assert live.keyed_start is None
        assert st.arbiter.transmit_history().sequence == 1
        assert st.audio.samples == samples and st.rig.edges == [True, False]
    finally:
        live.close()
        st.arbiter.close()


def test_obsolete_proposal_is_rechecked_after_wait_before_physical_key():
    live, st = port()
    current = [True]
    st.audio.before_wait = lambda: current.__setitem__(0, False)

    def admit():
        if not current[0]:
            raise onair._P3TxCancelled('obsolete P3 proposal')

    with pytest.raises(onair._P3TxCancelled):
        live.transmit(np.ones(100, np.float32) * .2, at=2000, admit=admit)
    assert st.audio.cancelled == 1 and st.audio.pending is None
    assert not st.rig.edges and not st.audio.sent
    assert live.keyed_at is None and live.corrected_emission_end is None


def test_admission_at_key_up_knows_the_burst_is_already_armed():
    live, st = port()
    armed = []
    live.transmit(np.ones(100, np.float32) * .2, at=2000, admit=lambda: armed.append(live.armed))
    assert armed == [False, True]
    assert not live.armed


@pytest.mark.parametrize('block, lat_ms', [(1024, 41.7), (128, 26.4), (480, 26.0), (128, 15.0)])
@pytest.mark.parametrize('settle_ms', [30, 40])
@pytest.mark.parametrize('stall_ms, keys', [(0, True), (29, True), (41, False)])
def test_a_long_answer_keys_until_its_audio_leaves_the_card(block, lat_ms, settle_ms, stall_ms, keys):
    live, st = port()
    card, codec_n = st.audio, 336
    card.blocksize, card.lat, card.tx_latency_n = block, round(lat_ms*48), codec_n
    card.loop_lat = card.lat + codec_n
    # The DAC plays frame `f` as the converter takes sample `f + lat`.
    card.wait_until_dac = lambda frame, **options: card.wait_until(frame + card.lat, **options)
    key = 48000 + round(3.4*48000)
    limit = LongDeadline(48000, 48000, card.sample_now, lead_s=.05, answer_s=3.4,
                         notice_s=live.key_notice/48000, wall_now=lambda: 0.)

    def admit():
        if live.armed:
            card.samples += stall_ms*48
        if not limit.keyable(live.key_spare_n/48000):
            raise onair._MissedTxSlot('late LONG answer')

    card.samples = key - 9600
    send = lambda: live.transmit(np.ones(100, np.float32)*.2, at=key, settle=settle_ms/1000, admit=admit)
    if keys:
        send()
        assert len(card.sent) == 1
    else:
        with pytest.raises(onair._MissedTxSlot):
            send()
        assert not card.sent and not st.rig.edges
    assert not live.armed


def test_a_link_listening_on_a_new_dial_misses_its_slots():
    live, st = port()
    st.arbiter.hush('pactor')
    with pytest.raises(onair._MissedTxSlot):
        live.transmit(np.ones(100, np.float32) * .2)
    assert not st.rig.edges
    st.arbiter.speak('pactor')
    live.transmit(np.ones(100, np.float32) * .2)
    assert st.rig.edges


def test_no_owner_or_unsafe_waveform_cannot_key_or_claim_a_transmission():
    live, st = port()
    for samples in (np.ones(10), np.array([np.nan]), np.empty(0), np.zeros((2, 2))):
        with pytest.raises(ValueError):
            live.transmit(samples)
    st.arbiter.disable('pactor', 'offline test')
    with pytest.raises(Refused, match='disabled'):
        live.transmit(np.ones(10, np.float32) * .2)
    assert not st.rig.edges and not st.audio.sent
    assert live.corrected_emission_end is None


def test_a_missed_explicit_index_is_a_missed_slot_not_a_failed_contact():
    live, st = port()
    st.audio.samples = 50_000
    with pytest.raises(onair._MissedTxSlot) as missed:
        live.transmit(np.ones(100, np.float32) * .2, at=1000)
    assert missed.value.args[0] == 49_000
    assert not st.rig.edges and not st.audio.sent and st.arbiter.dropped_late == 1
    assert live.corrected_emission_end is None and not live.closed
    first, end = live.transmit(np.ones(100, np.float32) * .2, at=60_000)
    assert (first, end) == (60_000, 60_100) and st.rig.edges == [True, False]


def test_an_index_inside_the_output_notice_is_a_missed_slot_by_its_shortfall():
    live, st = port()
    st.audio.samples = 50_000
    arm = st.audio.arm_burst
    # The card's notice is still ahead of `at`, so it has not passed: the arm
    # is what moves it, by the notice it cannot meet.
    st.audio.arm_burst = lambda audio, at: arm(audio, max(at, 50_000 + 1536))
    with pytest.raises(onair._MissedTxSlot) as missed:
        live.transmit(np.ones(100, np.float32) * .2, at=51_000)
    assert missed.value.args[0] == 536
    assert st.audio.cancelled == 1 and st.audio.pending is None
    assert not st.rig.edges and not st.audio.sent and st.arbiter.dropped_late == 1
    assert live.corrected_emission_end is None and not live.closed


def test_existing_native_radio_producer_reaches_only_station_arbiter(tmp_path):
    live, st = port()
    producer_rig = SimpleNamespace(ptt=lambda on: pytest.fail('independent keyer used'),
                                   key_failure=lambda: None)
    tx = onair.RadioTx(producer_rig, transmit=True, outdir=tmp_path, drive=.6, settle=.04)
    tx.live = live
    tx.set_host_control('FSKAMPL', 750)
    tx._tx(pactor1.control_signal(pactor1.CS_SPEED), 'P1 station fixture', tx._fsk_drive)
    assert len(tx.keyed) == 1 and tx.tx_end == live.pos
    assert st.arbiter.sent == 1 and st.rig.edges == [True, False]
    assert np.max(np.abs(st.audio.sent[0][1])) == pytest.approx(.15)
    assert tx.tx_audio_start - tx.tx_key_up == 1920
    live.close()
    assert not st.audio.closed and not st.rig.closed
    live.feed(chunk(live.pos, [0]))
    assert live._frames.empty()


@pytest.mark.parametrize('policy', ['everything', 'contacts', 'off', None])
def test_a_station_contact_names_the_station_capture_and_writes_none_of_its_own(tmp_path, capsys, policy):
    """12-12: a station-path contact kept no audio of its own and named none; the
    station capture already records the session, so its transmissions point there."""
    import json
    from hfmodem.core.recording_policy import ResolvedRecording
    from hfmodem.station.capture import StationCapture
    live, st = port()
    st.capture = None if policy is None else StationCapture(
        tmp_path / 'captures', 'fixture input', resolved=ResolvedRecording(policy, 'station'))
    outdir = tmp_path / 'contact'
    outdir.mkdir()
    producer_rig = SimpleNamespace(ptt=lambda on: None, key_failure=lambda: None)
    tx = onair.RadioTx(producer_rig, transmit=True, outdir=outdir, drive=.6, settle=.04,
                       record_audio=False)
    tx.live = live
    try:
        tx._tx(pactor1.control_signal(pactor1.CS_SPEED), 'P1 station fixture', tx._fsk_drive)
        report = live.stream_report()
    finally:
        live.close()
        if st.capture is not None:
            st.capture.close()
    event, = (json.loads(line[len('tx_event '):]) for line in capsys.readouterr().out.splitlines()
              if line.startswith('tx_event {'))
    assert not any(outdir.iterdir())
    if policy is None:
        assert event['recording'] is None and report.endswith('; no station capture')
    elif policy == 'off':
        assert 'source' not in st.capture.rx.row
        assert event['recording'] is None and report.endswith('; station recording off')
    else:
        assert event['recording'] == str(st.capture.directory / st.capture.rx.row['source'])
        assert report.endswith(f'; recorded by the station capture {st.capture.directory} ({policy})')


def test_owner_io_is_serviced_on_the_same_thread_during_keyed_audio():
    polls = []
    def service():
        polls.append((threading.current_thread(), st.audio.samples, st.rig.keyed))
    live, st = port(capture_factory=PollingCapture, owner_poll=service)
    assert live.transmit(np.full(4800, .15, np.float32), at=4000, settle=.02) == (4000, 8800)
    assert len(polls) > 10 and any(keyed for _, _, keyed in polls)
    assert all(owner is threading.current_thread() for owner, _, _ in polls)
    assert all(o['healthy'] and o['deadline'] > 0 for o in st.audio.wait_options)
    assert not any(at == live.keyed_at and not keyed for _, at, keyed in polls)
    assert st.rig.edges == [True, False] and st.arbiter.sent == 1


@pytest.mark.parametrize('keyed', [False, True])
@pytest.mark.parametrize('clock', ['valid', 'capture_broken', 'capture_retired',
                                   'overflow', 'epoch'])
def test_owner_io_failure_cancels_or_unkeys_and_retires_the_port(keyed, clock):
    def service():
        if st.audio.pending is not None and st.rig.keyed == keyed:
            raise RuntimeError('owner serial failed')
    live, st = port(capture_factory=PollingCapture, owner_poll=service)
    with pytest.raises(RuntimeError, match='owner serial failed'):
        live.transmit(np.full(4800, .15, np.float32), at=4000, settle=.02)
    assert live.closed and not st.rig.keyed and not st.arbiter.sent
    assert st.rig.edges == ([True, False] if keyed else [])
    assert st.arbiter.transmit_history().sequence == int(keyed)
    assert st.arbiter.transmit_history().capture_floor == (8800 if keyed else 0)
    assert st.arbiter.transmit_history().emission_start == (4000 if keyed else None)
    assert live.keyed_start == (4000 if keyed else None)
    assert live.corrected_emission_end is None and not st.audio.pending
    with pytest.raises(ConnectionAbortedError, match='owner I/O failed'):
        live.read_ready()
    if clock == 'epoch':
        st.arbiter._retire_receive()
    elif clock == 'overflow':
        live._overflow.set()
    elif clock != 'valid':
        setattr(live, clock, True)
    assert live.keyed_start == (4000 if keyed and clock == 'valid' else None)
    live.close()
    assert not st.audio.closed and not st.rig.closed


def test_keyed_start_rejects_another_transmission_retired_while_waiting(monkeypatch):
    from hfmodem.station.arbiter import TransmitHistory
    live, st = port()
    other = TxRequest(LIVE, 0, protocol='ident')
    st.arbiter._owner = other
    monkeypatch.setattr(st.arbiter, '_ensure_supervisor', lambda: None)

    def retire_other(timeout):
        assert st.arbiter._owner is other
        st.arbiter._history = TransmitHistory(1, 2000, emission_start=1000,
                                              request_ref=weakref.ref(other))
        st.arbiter._owner = None

    def fail_before_publication(request, flight):
        assert st.arbiter.transmit_history().request_ref() is other
        assert flight.request is request and request is not other
        st.audio.samples = 4000
        request.on_ptt(True)
        raise RuntimeError('call failed before retirement')

    monkeypatch.setattr(st.arbiter._admit, 'wait', retire_other)
    monkeypatch.setattr(st.arbiter, '_send', fail_before_publication)
    with pytest.raises(RuntimeError, match='call failed before retirement'):
        live.transmit(np.full(4800, .15, np.float32), at=4000)
    assert live.keyed_at == 4000
    assert st.arbiter.transmit_history().emission_start == 1000
    assert live.corrected_emission_start is None and live.keyed_start is None
    live.close()


@pytest.mark.parametrize('operation', ['read', 'close'])
def test_owner_poll_cannot_consume_or_close_capture_reentrantly(operation):
    def service():
        (live.read_ready if operation == 'read' else live.close)()
    live, st = port(owner_poll=service)
    live.feed(chunk(0, [1, 2]))
    with pytest.raises(RuntimeError, match='owner I/O poll'):
        live.read(1)
    assert live.closed and live._frames.qsize() == 1
    live.close()
    assert live._frames.empty() and not st.rig.edges


def test_owner_poll_cannot_key_recursively_through_any_arbiter_entry():
    inside, refused = [False], []
    def request():
        return TxRequest(LIVE, 0, protocol='pactor', audio=np.full(10, .1),
                         emission=live.link.waveform.emission(st.rig.dial()))
    def service():
        inside[0] = True
        try:
            with pytest.raises(Refused, match='owner I/O poll'):
                st.arbiter.submit(request())
            result = st.arbiter.submit_result(request())
            assert result.outcome == 'refused' and 'owner I/O poll' in result.reason
            with pytest.raises(Refused, match='owner I/O poll'):
                st.arbiter.identify(request().emission)
            refused.append(True)
        finally:
            inside[0] = False
    live, st = port(capture_factory=PollingCapture, owner_poll=service)
    lock = threading.Lock()
    class GuardedLock:
        def acquire(self, *args, **kwargs):
            assert not inside[0], 'recursive owner tried to wait for the transmit lock'
            return lock.acquire(*args, **kwargs)
        def release(self):
            lock.release()
        def __enter__(self):
            self.acquire()
            return self
        def __exit__(self, *args):
            self.release()
    st.arbiter._lock = GuardedLock()
    live.transmit(np.full(4800, .15, np.float32), at=4000, settle=.02)
    assert len(refused) > 10 and st.rig.edges == [True, False]
    assert st.arbiter.sent == 1


@PTY
def test_real_ptc_serial_poll_is_answered_while_the_station_is_keyed():
    import os
    from hfhost import ptc as client
    from hfmodem.shrike.ptc import PtcHost
    from hfmodem.shrike.serial_endpoint import PtcSerialEndpoint
    decoder, replies, answered_at = client.Deframer(), [], []
    def service():
        if not st.rig.keyed:
            return
        assert endpoint.service()
        try:
            data = os.read(fd, 4096)
        except BlockingIOError:
            return
        replies.extend(decoder.feed(data))
        answered_at.append(st.audio.samples)
    live, st = port(capture_factory=PollingCapture, owner_poll=service)
    host = PtcHost()
    host.tick = lambda *a, **kw: pytest.fail('serial service advanced the ARQ clock')
    endpoint = PtcSerialEndpoint(host)
    name = endpoint.open()
    fd = os.open(name, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        os.write(fd, b'JHOST4\r')
        for _ in range(3):
            assert endpoint.service()
        while True:
            try:
                if not os.read(fd, 4096):
                    break
            except BlockingIOError:
                break
        assert host.hostmode
        os.write(fd, client.Packet(host.ptchn, True, b'L', counter=1).encode())
        live.transmit(np.full(24000, .15, np.float32), at=4000, settle=.02)
        assert len(replies) == 1 and replies[0].code == client.MSG
        assert len(replies[0].data.split()) == 6
        assert answered_at and live.keyed_at <= answered_at[0] < live.corrected_emission_end
        assert st.rig.edges == [True, False]
    finally:
        endpoint.close()
        os.close(fd)
        live.close()


class FeedingCapture(PollingCapture):
    """Card callbacks continue while a native producer is waiting or keyed."""
    feed = lambda self, frame: None
    def wait_until(self, index, **options):
        self.wait_options.append(options)
        self.before_wait()
        while self.samples < index:
            if options.get('cancelled') is not None and options['cancelled']():
                raise BurstInvalidated('cancelled')
            previous = self.samples
            self.samples = min(index, self.samples + 128)
            self.feed(chunk(previous, np.zeros(self.samples - previous, np.float32)))


def test_short_card_callbacks_remain_bounded_during_a_maximum_length_burst():
    from hfmodem.station.arbiter import longest_burst_s
    live, st = port(capture_factory=FeedingCapture)
    st.audio.feed = live.feed
    # The longest watchdog-admitted burst of indexed callbacks exhausts the old queue
    # of 128 items even with 50 ms station chunks. No own capture is discarded
    # until this transmission completes and the producer authorizes its floor.
    count = int(longest_burst_s(st.rig.max_key_s) * 48000)
    _, end = live.transmit(np.full(count, .1, np.float32))
    assert not live._overflow.is_set() and live._frames.qsize() <= live._frames.maxsize
    assert sum(len(frame.samples) for frame in live._frames.queue) == end
    assert live.pos == 0 and not live._rest.size
    live.flush_to(end)
    assert not live.read_ready().size and live.pos == end
    assert st.rig.edges == [True, False] and st.arbiter.sent == 1
    live.close()


def test_queued_coalescing_keeps_faults_and_never_waits_for_a_full_chunk():
    live, _ = port(depth=1)
    live.feed(chunk(0, [1]))
    assert live.read(1).tolist() == [1]  # no batching latency
    live.feed(chunk(1, [2]))
    live.feed(chunk(2, [3], StreamFault(2, 'index gap', 1)))
    assert live._frames.qsize() == 1
    assert live.read(2).tolist() == [2, 3]
    assert live.xruns == 1 and not live.closed


@pytest.mark.parametrize('offset', [0, 120])
def test_native_closing_cw_disposes_of_the_station_identity_interlock(tmp_path, offset):
    from hfmodem.core import cwid, levels
    from hfmodem.core.occupied import occupied_hz
    from hfmodem.station.arbiter import Identity
    from hfhost import ptc
    from hfmodem.shrike.ptc import PtcHost
    from hfmodem.tests.shrike.test_ptc_compatibility import Client
    live, st = port(capture_factory=FeedingCapture)
    st.audio.feed = live.feed
    read = live.read
    def card_read(count):
        st.audio.wait_until(live.pos + count)
        return read(count)
    live.read = card_read
    st.arbiter.identity = Identity('K1ABC', mode='cw')
    rig = SimpleNamespace(ptt=lambda on: pytest.fail('independent PTT'), key_failure=lambda: None)
    tx = onair.RadioTx(rig, transmit=True, outdir=tmp_path, drive=.6, settle=.04)
    tx.live = onair._Retuned(live, offset) if offset else live
    tx.set_host_control('FSKAMPL', 750)
    tx.set_host_control('CWSPEED', 70)
    host = PtcHost(tx, mycall='N0CALL')
    owner = host.enable_owner()
    client = Client(host)
    refused, requests = [], []
    submit = st.arbiter.submit
    def record(request):
        requests.append(request)
        return submit(request)
    st.arbiter.submit = record
    def service():
        if live._identifying is not None and st.rig.keyed and not refused:
            assert client.cmd('C N0NEXT').code == ptc.FAIL
            assert 'OWNER BUSY' in client.retry().text
            refused.append(True)
    live.owner_poll = service
    with owner.contact():
        tx._tx(pactor1.control_signal(pactor1.CS_SPEED), 'P1 data', tx._fsk_drive)
        g = onair._MasterGrid(tx.tx_audio_start, 60000, 0, packet_n=46080,
                             cs_n=5760, d_max_n=6240)
        tx.aim(g, 1)
        st.arbiter.identity.end()
        assert st.arbiter.identity.due
        tx.identify('K1ABC')
    assert not st.arbiter.identity.due and st.arbiter.sent == 2
    assert st.arbiter.last_sent['ident'] == tx.tx_end == live.pos
    assert st.rig.edges == [True, False, True, False]
    centre = sum(occupied_hz('pactor')) / 2
    audio = cwid.audio('K1ABC', wpm=14, tone_hz=centre)
    if offset:
        audio = onair._shift_tones(audio, offset)[0]
    expected = onair._trim_silence(levels.at_drive(audio, .6 * .25 * 10**(-3/20)))
    np.testing.assert_allclose(st.audio.sent[-1][1], expected, atol=2e-8, rtol=1e-6)
    assert live._identifying is None and not live._overflow.is_set()
    assert refused and not owner.contact_active and not host.arq.payload_ledger.confirmed
    assert [request.protocol for request in requests] == ['pactor', 'ident']
    assert requests[-1].emission.audio_lo_hz == centre + offset - 75
    assert requests[-1].emission.audio_hi_hz == centre + offset + 75
    live.close()
    assert not st.audio.closed and not st.rig.closed


@pytest.mark.parametrize('unproto', [False, True])
@pytest.mark.parametrize('invalid', ['missing', 'disabled', 'wrong_call', 'changed', 'mode_changed'])
def test_station_identification_cannot_credit_an_unconfigured_or_changed_identity(invalid, unproto):
    from hfmodem.station.arbiter import Identity
    live, st = port(capture_factory=PollingCapture)
    identity = st.arbiter.identity = Identity('K1ABC')
    identity.end()
    call = 'K1ABC'
    if invalid == 'missing':
        st.arbiter.identity = None
    elif invalid == 'disabled':
        identity.mode = 'none'
    elif invalid == 'wrong_call':
        call = 'N0OTHER'
    elif invalid == 'changed':
        st.audio.before_wait = lambda: setattr(identity, 'mycall', 'N0OTHER')
    elif invalid == 'mode_changed':
        st.audio.before_wait = lambda: setattr(identity, 'mode', 'none')
    with pytest.raises(ValueError, match='station|identity changed'):
        with live.identification_scope(call, centre_hz=1500, unproto=unproto):
            live.transmit(np.full(4800, .1, np.float32), at=4000)
    assert not st.rig.edges and not st.arbiter.sent and live._identifying is None
    assert identity._last < time.monotonic() - identity.interval_s
    live.close()


def test_failed_station_identification_unkeys_without_crediting_the_id():
    from hfmodem.station.arbiter import Identity
    def failed():
        if st.rig.keyed:
            raise OSError('serial lost during CW')
    live, st = port(capture_factory=PollingCapture, owner_poll=failed)
    st.arbiter.identity = Identity('K1ABC')
    st.arbiter.identity.end()
    with pytest.raises(OSError, match='during CW'):
        with live.identification_scope('K1ABC', centre_hz=1500):
            live.transmit(np.full(4800, .1, np.float32), at=4000)
    assert st.arbiter.identity.due and not st.arbiter.sent
    assert st.rig.edges == [True, False] and live._identifying is None and live.closed
    assert st.arbiter.transmit_history().sequence == 1
    live.close()


def test_new_contact_ignores_queued_pre_epoch_pcm_and_old_faults():
    old, st = port()
    old.feed(chunk(0, [1, 2, 3]))
    assert old.read(1).tolist() == [1]
    old.close()
    st.audio.samples = 10000
    fresh = StationInput(old.link, depth=1)
    # Repeated old handoffs neither fill the new queue nor revive the old
    # contact's flush/error. The new PCM is still strictly indexed at birth.
    for _ in range(5):
        fresh.feed(chunk(0, np.ones(10000), StreamFault(9999, 'flush', 3)))
    assert fresh._frames.empty() and not fresh._overflow.is_set()
    fresh.feed(chunk(9998, [8, 9, 10, 11], StreamFault(9999, 'index gap', 4)))
    assert fresh.read(2).tolist() == [10, 11]
    assert fresh.pos == 10002 and old.pos == 1
    assert not st.audio.closed and not st.rig.edges
    fresh.close()


@pytest.mark.parametrize('cause', ['flush', 'index gap', 'resync', 'deque drop'])
def test_new_contact_cannot_ignore_a_fault_at_its_current_epoch_boundary(cause):
    old, st = port()
    old.close()
    st.audio.samples = 10000
    fresh = StationInput(old.link)
    fresh.feed(chunk(9998, [8, 9, 10, 11], StreamFault(10000, cause, 4)))
    if cause == 'flush':
        with pytest.raises(ConnectionAbortedError, match=cause):
            fresh.read(1)
        assert fresh.closed and fresh.pos == 10000
    else:
        assert fresh.read(2).tolist() == [10, 11]
        assert fresh.xruns == 1 and not fresh.closed and fresh.pos == 10002
    assert not st.rig.edges and not st.audio.closed


def test_new_contact_birth_does_not_authorize_an_unowned_capture_flush():
    old, st = port()
    old.close()
    st.audio.samples = 10000
    fresh = StationInput(old.link)
    with pytest.raises(ConnectionAbortedError, match='completed transmission'):
        fresh.flush_to(10001)
    assert fresh.capture_broken and fresh.pos == 10000 and not st.rig.edges


def test_next_contact_waits_for_a_failed_keyings_conservative_retirement_floor():
    def lost():
        if st.rig.keyed:
            raise OSError('contact lost while output pending')
    old, st = port(capture_factory=PollingCapture, owner_poll=lost)
    with pytest.raises(OSError):
        old.transmit(np.full(4800, .1, np.float32), at=4000, settle=.02)
    history = st.arbiter.transmit_history()
    assert history.sequence == 1 and st.audio.samples < history.capture_floor == 8800
    with pytest.raises(ValueError, match='wait past retired station output'):
        StationInput(old.link)
    assert st.rig.edges == [True, False]
    # The new contact begins only when real capture has reached that floor.
    st.audio.samples = history.capture_floor
    fresh = StationInput(old.link)
    fresh.feed(chunk(8798, [8, 9, 10, 11]))
    assert fresh.read(2).tolist() == [10, 11]
    assert fresh.pos == history.capture_floor + 2
    fresh.close()
    old.close()


def test_new_contact_recognizes_only_a_published_pre_birth_transmit_flush():
    from hfmodem.station.arbiter import TransmitHistory
    old, st = port()
    old.close()
    st.audio.samples = 10000
    st.arbiter._history = TransmitHistory(1, 10000)
    old.link.lane = SimpleNamespace(fault_serial=3)
    fresh = StationInput(old.link)
    fresh.feed(chunk(9998, [8, 9, 10, 11], StreamFault(10000, 'flush', 3)))
    assert fresh.read(2).tolist() == [10, 11]
    fresh.feed(chunk(10002, [12], StreamFault(10000, 'flush', 4)))
    with pytest.raises(ConnectionAbortedError, match='flush'):
        fresh.read(1)
    assert fresh.closed and not st.rig.edges


@pytest.mark.parametrize("host", ["Windows WASAPI", "Core Audio", "ALSA"])
def test_stamp_delivery_gap_retires_capture_without_claiming_wasapi_loss(monkeypatch, host, caplog):
    from hfmodem.core import audio
    from hfmodem.tests.core.test_audio import _fix23_station, _fix23_stamps, _Status

    # Exactly 119,936 continuous frames; delivery age rises from 25 to 35 ms.
    stamps = list(_fix23_stamps(ages=(1200,) * 50 + (1680,) * 200, packets=250))
    assert len(stamps) * 128 == 119936
    if host != "Windows WASAPI":
        # On measured hosts these are actual ADC instants, with a real gap.
        stamps = [SimpleNamespace(currentTime=100 + i * 128 / 48000,
                  inputBufferAdcTime=100 + (i * 128 + (480 if i >= 187 else 0)) / 48000,
                  outputBufferDacTime=100 + (i * 128 + 1771) / 48000)
                  for i in range(len(stamps))]
    sa, _ = _fix23_station(monkeypatch, host=host, stamps=stamps[:1])
    if host != "Windows WASAPI":
        sa.lat = 1771  # This regression concerns capture, not offset settling.
    live, _ = port(capture_factory=lambda: sa)
    lane = sa.subscribe(audio.StreamLane(48000))
    sa.open()
    caplog.clear()
    data = np.zeros((128, 1), np.float32)
    got = 0
    try:
        for i, t in enumerate(stamps):
            out = np.ones_like(data)
            if i:
                sa._callback(data, out, 128, t, _Status())
            for block in lane.poll():
                live.feed(block)
            if host == "Windows WASAPI" and sa.fault() is not None:
                # P4B deliberately fails closed on a sustained uncertain gap.
                # It must never promote delivery age to measured missing air.
                assert str(sa.fault()) == "uncertain timestamp gap"
                assert sa.failure is sa.fault()
                assert not out.any() and sa.lost == 0
                assert sa.estimated_lost == live.estimated_lost == 480
                assert got == live.pos == i * 128
                assert sa.samples == (i + 1) * 128
                assert live.timestamp_limitation == sa.timestamp_limitation
                assert live.lat_provenance == "nominal"
                assert not caplog.records
                with pytest.raises(audio.AudioError, match="uncertain timestamp gap"):
                    sa.alive()
                # No more capture is delivered. Expire the reader's bounded
                # stall wait immediately, without sleeping on a fake stream.
                live.stall_timeout = 0
                with pytest.raises(ConnectionAbortedError, match="capture stopped"):
                    live.read(128)
                assert live.closed
                return
            assert sa.failure is None
            if host != "Windows WASAPI" and sa.lost:
                assert live.read(128).size == 128
                assert not live.closed and sa.lost == live.lost == 480
                assert sa.estimated_lost == 0 and live.lost_at[-1][1] == 480
                assert live.air_lost == (480 if host == 'ALSA' else 0)
                return
            got += len(live.read(128))
        pytest.fail(f"{host} accepted a sustained timestamp gap")
    finally:
        live.close()
        sa.close()


def test_wasapi_driver_overflow_still_retires_capture(monkeypatch):
    from hfmodem.core import audio
    from hfmodem.tests.core.test_audio import _fix23_station, _fix23_stamps, _Status

    stamps = list(_fix23_stamps(varying=False))[:2]
    sa, _ = _fix23_station(monkeypatch, stamps=stamps[:1])
    live, st = port(capture_factory=lambda: sa)
    lane = sa.subscribe(audio.StreamLane(48000))
    sa.open()
    try:
        for block in lane.poll():
            live.feed(block)
        assert len(live.read(128)) == 128
        out = np.ones((128, 1), np.float32)
        sa._callback(np.zeros_like(out), out, 128, stamps[1], _Status(overflow=True))
        assert str(sa.fault()) == "input overflow"
        assert sa.failure is sa.fault()
        assert not out.any() and lane.poll() == []
        assert sa.lost == sa.estimated_lost == 0
        assert sa.samples == live.pos == 128
        with pytest.raises(audio.AudioError, match="input overflow"):
            sa.alive()
        live.stall_timeout = 0
        with pytest.raises(ConnectionAbortedError, match="capture stopped"):
            live.read(128)
        assert live.closed and not st.rig.edges
    finally:
        live.close()
        sa.close()


@pytest.mark.parametrize('block, notice', [(128, 384), (480, 1440), (512, 1536), (960, 1920), (1024, 2048)])
def test_large_blocks_ask_two_of_notice_rather_than_three(block, notice):
    live, st = port()
    st.audio.blocksize = block
    assert live.key_notice == 1152 + notice


def test_a_changeover_makes_its_slot_with_1024_frame_blocks():
    """The peer's PACTOR-3 answer is read 56 ms ahead of the changeover's key."""
    live, st = port()
    st.audio.blocksize, st.audio.loop_lat = 1024, 0
    st.audio.samples = 1005 * 1024
    assert live.clamp_late(1_031_808) == 0


def test_blocks_above_512_frames_are_warned_about():
    assert ptt_lead_warning(128) is ptt_lead_warning(512) is None
    assert ptt_lead_warning(1024) == ("Audio blocks of 1024 frames can shorten the PTT lead in PACTOR "
                                      "and slow SITOR-A down; 512 or less does neither.")
