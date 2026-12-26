# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""station owner with synthetic input and a recording arbiter."""
import sys
import threading
import socket
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.kestrel.host.station_runtime import StationTransport
from hfmodem.kestrel.vara import vara_arq as A, vara_mfsk as M, vara_frames as F
from hfmodem.station.arbiter import Refused, TxArbiter
from hfmodem.station.link import KestrelLink
from hfmodem.tests.kestrel.test_vara_host_modem import Observer


class Notices(Observer):
    def __init__(self):
        super().__init__()
        self.ptt = []
        self.pending = 0
        self.cancels = 0
    def modem_ptt(self, on): self.ptt.append(on)
    def modem_bitrate(self, *args): pass
    def modem_pending(self, cancel=False):
        if cancel:
            self.cancels += 1
        else:
            self.pending += 1


def wait_for(predicate):
    until = time.monotonic()+10
    while not predicate():
        assert time.monotonic() < until
        time.sleep(.01)


def station(*, refuse=False):
    sent = []
    st = SimpleNamespace(audio=SimpleNamespace(samples=0),
        rig=SimpleNamespace(dial=lambda: 7100000),
        cfg=SimpleNamespace(declared_power_w=10, station=SimpleNamespace(mycall='W9SSJ'), rig=SimpleNamespace(power_w=10, ptt=SimpleNamespace(settle_s=0))))
    def submit(req):
        if refuse:
            raise Refused('test refusal')
        sent.append((req, threading.current_thread().name))
        if req.on_ptt: req.on_ptt(True)
        st.audio.samples += len(req.audio)
        if req.on_ptt: req.on_ptt(False)
        return st.audio.samples
    st.arbiter = TxArbiter(st.audio, st.rig)
    st.arbiter.submit = submit
    return st, sent


def open_modem(link):
    link.start()
    modem = link.runtime.modem_factory()
    observer = Notices()
    modem.start(observer)
    modem.set_mycall(['W9SSJ'])
    modem.set_bandwidth('500')
    modem.set_compression('OFF')
    return modem, observer


@pytest.mark.parametrize('failure', [False, True])
def test_decoder_worker_joins_capture_yield_and_retires_on_stop_or_error(monkeypatch, failure):
    from hfmodem.core import gil
    st, _ = station()
    link = KestrelLink(st)
    entered, release = threading.Event(), threading.Event()
    observed = []
    def step(**kwargs):
        observed.append((threading.get_ident() in gil._due, gil._tool is not None))
        entered.set()
        release.wait(20)
        link.runtime.transport.stop.set()
        if failure: raise RuntimeError('worker test failure')
    monkeypatch.setattr(link.runtime.owner, 'step', step)
    with gil.breathing():
        link.start()
        try:
            assert entered.wait(20)
            assert observed == [(True, True)]
        finally:
            release.set()
            link.stop()
        assert link.runtime._thread.ident not in gil._due
    assert link.runtime.failure == ('worker test failure' if failure else None)


def test_host_commands_reach_real_owner_and_only_station_arbiter():
    st, sent = station()
    link = KestrelLink(st)
    modem, observer = open_modem(link)
    try:
        modem.connect('W9SSJ', 'K7ABC')
        wait_for(lambda: sent)
        req, thread = sent[0]
        assert thread == 'station-vara-owner'
        assert req.protocol == 'vara' and req.rate == 48000
        assert np.issubdtype(req.audio.dtype, np.floating)
        assert req.emission.audio_lo_hz == 1080
        assert req.emission.audio_hi_hz == 1870
        assert observer.ptt == [True, False]
        assert isinstance(modem.station, A.VaraStationHandshake)
        assert link.active and not modem.connected
        assert link.runtime.failure is None
        modem.stop()
        wait_for(lambda: modem.observer is None)
        assert not link.active
    finally:
        link.stop()
    assert not link.runtime._thread.is_alive()


def test_refusal_has_no_ptt_or_delivery_credit_and_stop_retains_originals():
    st, _ = station(refuse=True)
    link = KestrelLink(st)
    modem, observer = open_modem(link)
    try:
        modem.transmit(b'original before connect')
        modem.connect('W9SSJ', 'K7ABC')
        wait_for(lambda: link.refusals)
        assert not observer.ptt and not modem.connected
        assert modem.confirmed_total == 0
        modem.stop()
        wait_for(lambda: modem.observer is None)
        assert modem.discarded_total == modem.accepted_total == 23
        assert modem.retired[-1]['unconfirmed'] == b'original before connect'
    finally:
        link.stop()


def test_attachment_change_preserves_indexed_ui_capture():
    st, _ = station()
    link = KestrelLink(st)
    transport = link.runtime.transport
    old, received = [], []
    hs = SimpleNamespace(on_rx_stream=old.append, _reset_stream=lambda: None,
                         state=A.VaraState.DISCONNECTED)
    transport.hs = hs
    transport.feed(0, np.ones(4800, np.float32)*.001)
    st.audio.samples = 4800
    next_hs = SimpleNamespace(on_rx_stream=received.append, _reset_stream=lambda: None,
                              state=A.VaraState.DISCONNECTED)
    transport.hs = next_hs
    transport.feed(4800, np.ones(4800, np.float32)*.002)
    transport.next_rx_burst(.01, hs=next_hs)
    assert not old and len(received) == 2
    assert np.allclose(received[0], .001)
    assert np.allclose(received[1], .002)
    link.stop()


def test_receive_energy_detector_publishes_busy_edges_without_a_contact():
    st, sent = station()
    link = KestrelLink(st)
    modem, observer = open_modem(link)
    edges = []
    observer.modem_busy = edges.append
    try:
        wait_for(lambda: link.runtime.transport.hs is modem.station)
        # Feed real indexed PCM through the production owner and segmenter.
        noise = np.random.default_rng(1020).normal(0, .001, 48000)
        tone = .1*np.sin(2*np.pi*1500*np.arange(24000)/48000)
        audio = np.concatenate([noise, tone, noise])
        # BUSY holds and clears on the recorded clock, so the PCM arrives in time.
        for at in range(0, len(audio), 2400):
            link.runtime.transport.feed(at, audio[at:at + 2400])
            time.sleep(.05)
        wait_for(lambda: True in edges and edges[-1] is False)
        assert edges.count(True) == 1
        assert not sent and not modem.connected
        assert modem.confirmed_total == 0 and link.runtime.failure is None
    finally:
        link.stop()


def test_station_flush_retires_old_brackets_without_failing_contact():
    st, _ = station()
    link = KestrelLink(st)
    transport = link.runtime.transport
    received, reset = [], []
    hs = SimpleNamespace(on_rx_stream=received.append, _reset_stream=lambda: reset.append(True),
                         state=A.VaraState.DISCONNECTED)
    transport.hs = hs
    transport.feed(0, np.ones(4800, np.float32)*.001)
    transport.flushed(4800)
    transport.feed(4800, np.ones(4800, np.float32)*.002)
    transport.next_rx_burst(.01, hs=hs)
    assert reset == [True]
    assert len(received) == 1 and np.allclose(received[0], .002)
    assert not transport.fault.is_set()
    link.stop()


def _overflow(link, at):
    """What the card does to every lane on an input overflow at `at`."""
    from hfmodem.core.audio import Block
    link.lane.resync(at)
    link.lane.push(Block(0., at, np.zeros(128, np.float32)))
    link.poll()


def test_capture_fault_before_attach_is_baselined_at_attach():
    st, _ = station()
    link = KestrelLink(st)
    transport = link.runtime.transport
    received = []
    try:
        transport.discontinuity(399232)
        st.audio.samples = 412160
        # The owner steps unattached while the burst drains: no fault is owed.
        assert transport.next_rx_burst(.01, hs=None) is None
        transport.discontinuity(412032)
        st.audio.samples = 471168
        hs = SimpleNamespace(on_rx_stream=received.append, _reset_stream=lambda: None,
                             state=A.VaraState.DISCONNECTED)
        transport.hs = hs
        assert transport.next_rx_burst(.01, hs=hs) is None
        transport.feed(471168, np.full(4800, .001, np.float32))
        transport.next_rx_burst(.01, hs=hs)
        assert len(received) == 1 and np.allclose(received[0], .001)
        assert not transport.fault.is_set()
    finally:
        link.stop()


def test_idle_capture_gap_after_attach_keeps_listening():
    st, _ = station()
    link = KestrelLink(st)
    transport = link.runtime.transport
    modem, observer = open_modem(link)
    try:
        wait_for(lambda: transport.hs is not None)
        st.audio.samples = 480128
        _overflow(link, 480000)
        transport.feed(480128, np.full(4800, .001, np.float32))
        wait_for(lambda: transport._rx_end == 484928)
        assert [m for m in transport.messages if 'capture' in m] == [
            'warning: VARA capture gap at sample 480000: the card index ran on unbroken; '
            'receive continues']
        assert link.runtime.failure is None and not observer.warnings
        assert not transport.fault.is_set() and not modem._stopping
    finally:
        link.stop()


def _push(link, at, n):
    from hfmodem.core.audio import Block
    link.lane.push(Block(0., at, np.full(n, .001, np.float32)))


def test_capture_overflow_mid_link_is_refilled_on_the_card_clock_and_the_link_rides_it():
    st, sent = station()
    link = KestrelLink(st)
    transport = link.runtime.transport
    modem, observer = open_modem(link)
    fed, feed = [], transport.feed
    def record(at, samples):
        fed.append((at, len(samples), bool(np.any(samples))))
        feed(at, samples)
    transport.feed = record
    try:
        modem.connect('W9SSJ', 'K7ABC')
        wait_for(lambda: sent)
        at = st.audio.samples
        _push(link, at, 128)
        link.poll()
        _push(link, at + 128, 128)      # queued when the card flags the overflow
        _overflow(link, at + 256)
        assert fed == [(at, 128, True), (at + 128, 128, False), (at + 256, 128, False)]
        assert [m for m in transport.messages if 'capture' in m] == [
            f'warning: VARA capture gap at sample {at + 256}: 128 samples (2.7 ms) refilled '
            'with silence; receive continues']
        wait_for(lambda: transport.frames.empty())
        assert modem.station.state == A.VaraState.CONNECTING and link.active
        assert not observer.closes and not observer.warnings
        assert link.runtime.failure is None and not transport.fault.is_set()
    finally:
        link.stop()


def test_lost_capture_device_mid_link_still_ends_the_link_and_vara_listens_on():
    from hfmodem.core.audio import AudioError
    st, sent = station()
    lost = threading.Event()
    def alive():
        if lost.is_set():
            raise AudioError('the audio stream is no longer active')
    st.audio.alive = alive
    link = KestrelLink(st)
    transport = link.runtime.transport
    modem, observer = open_modem(link)
    try:
        modem.connect('W9SSJ', 'K7ABC')
        wait_for(lambda: sent)
        lost.set()
        wait_for(lambda: observer.closes)
        assert observer.warnings == ['VARA link ended by a capture fault (VARA station '
                                     'capture ended: the audio stream is no longer active)']
        assert link.runtime.failure is None and not link.active
        assert not [m for m in transport.messages if 'capture gap' in m]
        lost.clear()
        calls = len(sent)
        modem.connect('W9SSJ', 'K7ABC')
        wait_for(lambda: len(sent) > calls)
        assert link.runtime.failure is None
    finally:
        link.stop()


def test_capture_fault_under_a_pending_beacon_costs_the_beacon_only():
    st, sent = station()
    link = KestrelLink(st)
    transport = link.runtime.transport
    modem, observer = open_modem(link)
    step, armed = transport.before_step, threading.Event()

    def fault_behind_the_beacon():
        # On the owner, inside next_rx_burst: the beacon is admitted as the
        # card reports an overflow, before the owner polls the modem again.
        step()
        if armed.is_set() and sys._getframe(1).f_code.co_name == 'next_rx_burst':
            armed.clear()
            modem.send_beacon('20LEN52xsW9SSJ')
            transport.discontinuity(int(st.audio.samples))
    transport.before_step = fault_behind_the_beacon
    try:
        wait_for(lambda: transport.hs is not None)
        st.audio.samples = 480128
        armed.set()
        wait_for(lambda: observer.cancels)
        assert observer.pending == 1 and observer.ptt == [] and sent == []
        assert link.runtime.failure is None and not observer.warnings and not modem._stopping
        assert [m for m in transport.messages if 'capture fault' in m] == [
            'warning: VARA idle capture fault (station capture discontinuity/overflow); '
            'the pending CQ or beacon is not sent; listening again']
        modem.send_beacon('20LEN52xsW9SSJ')
        wait_for(lambda: sent)
        assert observer.cancels == 2 and link.runtime.failure is None
    finally:
        link.stop()


def test_synthetic_incoming_call_is_decoded_and_answered_by_same_owner():
    st, sent = station()
    link = KestrelLink(st)
    modem, observer = open_modem(link)
    try:
        modem.set_listen(True)
        wait_for(lambda: modem.station.state == A.VaraState.LISTENING)
        audio = np.concatenate([np.zeros(48000), M.synth_burst('W9SSJ', F.for_bw(F.CR, '500')),
                                np.zeros(48000)])
        link.runtime.transport.feed(0, audio)
        wait_for(lambda: sent)
        assert observer.pending > 0
        assert modem.station.role == 'responder'
        assert sent[0][1] == 'station-vara-owner'
        assert link.runtime.failure is None
    finally:
        link.stop()


def test_receive_fault_retires_originals_and_reports_the_failed_attempt():
    from hfmodem.core.audio import AudioError
    st, sent = station()
    link = KestrelLink(st)
    modem, observer = open_modem(link)
    try:
        modem.transmit(b'not confirmed')
        modem.connect('W9SSJ', 'K7ABC')
        wait_for(lambda: sent)
        def alive():
            raise AudioError('the audio stream is no longer active')
        st.audio.alive = alive
        # The disconnect notice follows retirement in the same poll iteration.
        wait_for(lambda: observer.closes == 1)
        assert modem.discarded_total == 13
        assert modem.confirmed_total == 0
        assert modem.retired[-1]['unconfirmed'] == b'not confirmed'
        assert observer.warnings
        assert observer.closes == 1
        assert not link.active
    finally:
        link.stop()


def test_station_host_factory_is_the_link_owner_factory():
    from hfmodem.station.hosts import _build_one
    st, _ = station()
    link = KestrelLink(st)
    st.lanes = {'vara': link}
    served = _build_one('vara', SimpleNamespace(host='vara', cmd_port=0, data_port=0, high_speed=True), st)
    assert served.server.modem_factory == link.runtime.modem_factory
    assert served.keys
    modem = served.server.modem_factory()
    modem.transmit(b'unstarted owner')
    link.stop()
    assert modem.discarded_total == 15 and modem.confirmed_total == 0


TICK = 2400       # what one station tick drains from the lane


def _ticks(st, link, n):
    """The card runs on for `n` station ticks and the station drains each."""
    for _ in range(n):
        at = st.audio.samples
        st.audio.samples += TICK
        _push(link, at, TICK)
        link.poll()


def _reader(link):
    heard, missed = [], []
    hs = SimpleNamespace(on_rx_stream=lambda samples, *, sample_start, backlog:
                             heard.append((sample_start, len(samples), backlog)),
                         rx_gap=lambda at: None, rx_missed=missed.append,
                         _reset_stream=lambda: None, retuned=lambda **kw: None,
                         role='initiator', state=A.VaraState.CONNECTING,
                         io=SimpleNamespace(report_ptt=lambda on: None))
    link.runtime.transport.hs = hs
    return hs, heard, missed


def test_a_key_over_a_deep_backlog_leaves_the_link_listening_from_its_end():
    st, sent = station()
    link = KestrelLink(st)
    transport = link.runtime.transport
    submit = st.arbiter.submit
    def key(req):
        end = submit(req)
        st.audio.samples -= len(req.audio)
        _ticks(st, link, len(req.audio) // TICK)
        return end
    st.arbiter.submit = key
    try:
        hs, heard, missed = _reader(link)
        _ticks(st, link, 100)
        transport.tx_metadata(bandwidth_hz=500)
        transport.tx(np.zeros(40 * TICK, np.float32))
        assert transport.tx_went_out() and not transport.fault.is_set()
        end = st.audio.samples
        _ticks(st, link, 4)
        transport.next_rx_burst(.01, hs=hs)
        assert heard[0][0] == end + 4800 and not missed
        assert sum(n for _, n, _ in heard) == 4 * TICK - 4800
    finally:
        link.stop()


def test_a_full_receive_queue_resumes_at_the_newest_audio_and_credits_the_rest():
    st, sent = station()
    link = KestrelLink(st)
    transport = link.runtime.transport
    try:
        hs, heard, missed = _reader(link)
        _ticks(st, link, 1)
        transport.next_rx_burst(.01, hs=hs)
        assert heard == [(0, TICK, 0)]
        _ticks(st, link, 140)
        assert transport.fault.is_set()
        # What it would answer is older than the queue: nothing keys until it has caught up.
        transport.tx_metadata(bandwidth_hz=500)
        transport.tx(np.zeros(TICK, np.float32))
        assert not transport.tx_went_out() and not sent
        newest = st.audio.samples
        transport.next_rx_burst(.01, hs=hs)
        assert missed == [newest - TICK] and len(heard) == 1
        assert link.lost_audio == newest - TICK
        _ticks(st, link, 1)
        transport.next_rx_burst(.01, hs=hs)
        assert heard[1:] == [(newest, TICK, 0)]
        assert [m for m in transport.messages if 'overflow' in m] == [
            f'warning: VARA receive queue overflow: {newest - TICK} samples (7.00 s) unread; '
            'receive continues']
        transport.tx(np.zeros(TICK, np.float32))
        assert transport.tx_went_out() and len(sent) == 1
    finally:
        link.stop()


def test_an_overflow_before_the_first_read_loses_only_what_passed_since_attaching():
    st, _ = station()
    link = KestrelLink(st)
    transport = link.runtime.transport
    st.audio.samples = 3600 * 48000
    try:
        hs, heard, missed = _reader(link)
        _ticks(st, link, 140)
        transport.next_rx_burst(.01, hs=hs)
        assert missed == [140 * TICK] and link.lost_audio == 140 * TICK
    finally:
        link.stop()


def test_a_call_reads_its_answer_after_the_receiver_fell_behind(monkeypatch):
    st, sent = station()
    link = KestrelLink(st)
    transport = link.runtime.transport
    stalled, release = threading.Event(), threading.Event()
    read = A.VaraStationHandshake.on_rx_stream
    def slow(self, *args, **kwargs):
        if len(sent) == 1 and not release.is_set():
            stalled.set()
            release.wait(20)
        return read(self, *args, **kwargs)
    monkeypatch.setattr(A.VaraStationHandshake, 'on_rx_stream', slow)
    kinds, note = [], transport.tx_metadata
    def record(**details):
        kinds.append(details['packet_kind'])
        note(**details)
    transport.tx_metadata = record
    modem, observer = open_modem(link)
    try:
        modem.connect('W9SSJ', 'K7ABC')
        wait_for(lambda: sent)
        wait_for(lambda: not link._transmitting)
        _ticks(st, link, 4)
        wait_for(stalled.is_set)
        _ticks(st, link, 140)
        assert transport.fault.is_set()
        release.set()
        wait_for(lambda: any('overflow' in m for m in transport.messages))
        assert modem.station.state == A.VaraState.CONNECTING and link.active
        assert not observer.closes and not observer.warnings
        answer = np.concatenate([np.zeros(24000), M.synth_burst('K7ABC', F.connect_response('500')),
                                 np.zeros(48000)]).astype(np.float32)
        at = st.audio.samples
        st.audio.samples += len(answer)
        transport.feed(at, answer)
        wait_for(lambda: len(sent) > 1)
        assert kinds[1:] == ['link-setup']
        assert link.runtime.failure is None and not observer.closes
    finally:
        release.set()
        link.stop()


def test_station_capture_queue_is_bounded():
    st, _ = station()
    link = KestrelLink(st)
    transport = StationTransport(link)
    transport.feed(0, np.zeros(4800*129, np.float32))
    assert transport.frames.qsize() == 128
    assert transport.fault.is_set()
    link.stop()


def test_playback_end_maps_dac_frame_and_refusal_clears_evidence():
    st, sent = station()
    st.audio.loop_lat = 2400
    frames = []

    def dac_time(frame):
        frames.append(frame)
        return 1000 + frame / 48000

    st.audio.dac_time = dac_time
    link = KestrelLink(st)
    io = link.runtime.transport
    try:
        io.key(True)
        io.tx_metadata(bandwidth_hz=500)
        io.tx(np.zeros(4800, np.float32))
        io.key(False)
        assert len(sent) == 1 and io.tx_went_out()
        assert frames == [2400]  # Capture end 4800 minus loop latency.
        assert io.tx_playback_end() == 1000.05

        def refuse(req):
            raise Refused('test refusal after successful playback')

        st.arbiter.submit = refuse
        io.key(True)
        assert io.tx_playback_end() is None
        io.tx_metadata(bandwidth_hz=500)
        io.tx(np.zeros(4800, np.float32))
        io.key(False)
        assert not io.tx_went_out() and io.tx_playback_end() is None
        assert link.playback_ended_at is None and frames == [2400]
    finally:
        link.stop()


def test_real_host_sockets_use_station_owner_and_retire_binary_originals():
    from hfmodem.kestrel.host.server import VaraServer
    st, sent = station()
    link = KestrelLink(st)
    link.start()
    server = VaraServer(cmd_port=0, data_port=0, modem_factory=link.runtime.modem_factory)
    server.start_background()
    cmd = data = None
    try:
        cmd = socket.create_connection(('127.0.0.1', server.cmd_port), timeout=3)
        data = socket.create_connection(('127.0.0.1', server.data_port), timeout=3)
        for line in (b'MYCALL W9SSJ', b'BW500', b'COMPRESSION FILES', b'CONNECT W9SSJ K7ABC'):
            cmd.sendall(line+b'\r')
            received = bytearray()
            while b'OK\r' not in received:
                received.extend(cmd.recv(4096))
        wait_for(lambda: sent)
        modem = link.runtime.owner.modem
        original = bytes(range(256))*2
        data.sendall(original)
        wait_for(lambda: modem.station.payload_ledger.accepted == len(original))
        assert modem.station.payload_ledger.unconfirmed == original
        assert modem.confirmed_total == 0
        cmd.close()
        wait_for(lambda: modem.observer is None)
        assert modem.retired[-1]['unconfirmed'] == original
        assert modem.discarded_total == len(original)
        assert data.recv(1) == b''
    finally:
        for conn in (cmd, data):
            if conn is not None: conn.close()
        server.stop()
        link.stop()
