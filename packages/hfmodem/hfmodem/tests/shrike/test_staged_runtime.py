# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Device-free staged P1 acceptance; only PCM travels between owners."""
import numpy as np
import pytest

from hfmodem.shrike.staged_runtime import StagedPactorRuntime


def test_connect_submission_does_not_advance_clock_or_complete():
    station = StagedPactorRuntime(mycall='W9SSJ')
    station.complete(137)
    ack = station.host(137, 0, 'connect', 'W1AW')
    tx, = ack.transmissions
    assert station.sample == 137
    assert tx.start_sample >= 137
    assert not tx.pcm.flags.writeable
    assert station.tx.tx_end is None
    assert station.next_event_sample() == tx.key_sample
    assert next(e for e in station.events() if e.event_id == 'tx:unkey').stage == 'TX-COMPLETE'
    station.complete(tx.key_sample)
    station.complete(tx.start_sample)
    station.complete(tx.end_sample)
    assert station.tx.tx_end is None
    station.complete_tx(tx.token, tx.end_sample)
    assert station.tx.tx_end == tx.end_sample
    with pytest.raises(ValueError):
        station.complete_tx(tx.token, tx.end_sample)


def test_unsupported_levels_are_not_silent_fallbacks():
    for level in (2, 4):
        with pytest.raises(ValueError, match='P1'):
            StagedPactorRuntime(mycall='W9SSJ', level=level)


class Pair:
    def __init__(self, *, block=480, reverse=False, delay=720, **runtime):
        self.stations = [StagedPactorRuntime(mycall=call, **runtime) for call in ('W9SSJ', 'W1AW')]
        self.delay = delay
        self.block, self.reverse, self.sample = block, reverse, 0
        self.transmissions = [[], []]
        self.received = [bytearray(), bytearray()]
        self.trace = []
        self.sequences = [0, 0]
        self.muted = set()

    def record(self, i, ack):
        self.transmissions[i].extend(ack.transmissions)
        self.received[i].extend(ack.delivery)
        self.trace.extend((i, ack.sample, event) for event in ack.observations)

    def command(self, i, command, argument=None):
        station = self.stations[i]
        self.record(i, station.complete(self.sample))
        self.record(i, station.host(self.sample, self.sequences[i], command, argument))
        self.sequences[i] += 1

    def step(self):
        nexts = [s.next_event_sample() for s in self.stations]
        stop = min([self.sample + self.block] + [n for n in nexts if n is not None])
        pcm = [np.zeros(stop - self.sample) for _ in self.stations]
        for dst in range(2):
            if 1 - dst in self.muted:
                continue
            for tx in self.transmissions[1 - dst]:
                start, end = tx.start_sample + self.delay, tx.end_sample + self.delay
                lo, hi = max(self.sample, start), min(stop, end)
                if lo < hi:
                    pcm[dst][lo-self.sample:hi-self.sample] += tx.pcm[lo-start:hi-start]
        order = (1, 0) if self.reverse else (0, 1)
        for i in order:
            s = self.stations[i]
            self.record(i, s.complete(stop))
            if s._pending is not None and s._pending[3] is None:
                emission = s._pending[0]
                self.transmissions[i].remove(emission)
                self.record(i, s.complete_tx(emission.token, stop, 'refused'))
            if s._pending is not None and s._pending[0].end_sample == stop:
                self.record(i, s.complete_tx(s._pending[0].token, stop))
            self.record(i, s.receive(stop, pcm[i]))
            self.record(i, s.dispatch_host(stop))
            self.record(i, s.timers(stop))
            self.record(i, s.barrier(stop))
        self.sample = stop

    def until(self, predicate, seconds=60):
        end = self.sample + round(seconds * 48000)
        count = 0
        while not predicate() and self.sample < end:
            self.step()
            count += 1
            assert count < 100000, 'same-sample event did not quiesce'
        assert predicate(), (self.delay, [(s.ptc.arq.state, s.ptc.arq.role, s.flow()) for s in self.stations],
                             [[(t.key_sample, t.start_sample, t.end_sample) for t in ts[-3:]]
                              for ts in self.transmissions])


def session_trace(*, block=480, reverse=False):
    from hfmodem.shrike.arq import State
    pair = Pair(block=block, reverse=reverse)
    a, b = pair.stations
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    first = b'forward' + bytes(range(256))
    second = b'reverse' + bytes(reversed(range(256)))
    pair.command(0, 'data', first)
    pair.until(lambda: first in pair.received[1] and a.flow().native_pending_original == 0)
    pair.command(1, 'data', second)
    pair.command(0, 'over')
    pair.until(lambda: second in pair.received[0])
    assert all(s.ptc.protocol.value == 'PACTOR-1' for s in pair.stations)
    # Native disconnect drains admitted data before QRT. Ask while the last
    # payload is still awaiting its ACK, as a feeder ending its offer stream does.
    pair.command(1, 'close')
    pair.until(lambda: all(s.ptc.arq.state in (State.DISCONNECTED, State.LISTENING) for s in pair.stations))
    assert bytes(pair.received[0]) == second
    assert bytes(pair.received[1]) == first
    assert a.flow().confirmed_original == a.flow().accepted_original == len(first)
    assert b.flow().confirmed_original == b.flow().accepted_original == len(second)
    assert b.ptc.arq.goodbye_acked
    assert b.flow().native_pending_original == 0
    assert all(not s.ptc.arq.goodbye_unplaceable for s in pair.stations)
    return pair


def test_every_tx_edge_is_a_deadline_and_unadmitted_work_blocks_time():
    s = StagedPactorRuntime(mycall='W9SSJ', ptt_tail_samples=731)
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    assert {(e.event_id, e.sample) for e in s.events()} >= {
        ('tx:key', tx.key_sample), ('tx:start', tx.start_sample),
        ('tx:end', tx.end_sample), ('tx:unkey', tx.unkey_sample)}
    with pytest.raises(ValueError, match='split'):
        s.complete(tx.end_sample)


def test_native_packet_accounting_waits_for_consumed_end():
    from hfmodem.shrike.arq import State
    pair = Pair()
    a = pair.stations[0]
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(0, 'data', b'pending data')
    pair.until(lambda: a._pending is not None and a.ptc.arq._inflight is not None
               and b'pending' in a.ptc.arq._inflight.payload)
    packet = a.ptc.arq._inflight
    assert packet.sent_at_level == 0
    assert a.flow().host_pending_original == 0
    assert a.flow().native_pending_original == len(b'pending data')
    end = a._pending[0].end_sample
    pair.until(lambda: pair.sample >= end)
    assert packet.sent_at_level == 1


def test_completion_callback_failures_are_not_silenced():
    from hfmodem.shrike.completion import then
    s = StagedPactorRuntime(mycall='W9SSJ', settle_samples=0)
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    def failed(_):
        raise RuntimeError('continuation failed')
    then(s._pending[1], failed)
    s.complete(0)
    s.complete(tx.end_sample)
    with pytest.raises(RuntimeError, match='continuation failed'):
        s.complete_tx(tx.token, tx.end_sample)
    assert s._pending is None


def test_failure_after_a_continuation_submits_more_io_is_not_silenced():
    from hfmodem.shrike.completion import Completion, then
    first, second = Completion(), Completion()
    continued = then(first, lambda _: second)
    def failed(_):
        raise RuntimeError('nested continuation failed')
    then(continued, failed)
    first.resolve()
    first.check()
    second.resolve()
    with pytest.raises(RuntimeError, match='nested continuation failed'):
        second.check()


def test_rx_before_key_is_not_erased():
    s = StagedPactorRuntime(mycall='W9SSJ')
    s.complete(137)
    tx, = s.host(137, 0, 'connect', 'W1AW').transmissions
    s.complete(tx.key_sample)
    s.receive(137, np.ones(137))
    np.testing.assert_array_equal(s._buffer, np.ones(137))


def test_two_stations_connect_exchange_and_close():
    session_trace()


def silent_slot_trace(*, block=480, reverse=False):
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.staged_runtime import CYCLE
    pair = Pair(block=block, reverse=reverse)
    receiver = pair.stations[1]
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(0, 'data', b'answer this packet')
    pair.until(lambda: b'answer this packet' in pair.received[1])
    assert receiver._pending is not None
    first = receiver._pending[0]
    slot = receiver.tx.slot
    used = len(receiver.tx.slots_used)
    # The decoded packet has queued its ACK in RX, ahead of TIMERS. All
    # following receive slots are silent, so native ticks must request repeats.
    pair.muted.add(0)
    pair.until(lambda: len(receiver.tx.slots_used) >= used + 4)
    assert receiver.tx.slots_used[used:] == list(range(slot, slot + 4))
    replies = [tx for tx in pair.transmissions[1] if tx.key_sample >= first.key_sample]
    assert len(replies) == 4
    assert [tx.key_sample for tx in replies] == [first.key_sample + i * CYCLE for i in range(4)]
    assert not receiver.ptc.arq._rx_this_cycle
    return pair


@pytest.mark.parametrize('block,reverse', [(480, False), (137, True), (317, False)])
def test_pending_ack_then_silence_keys_every_grid_slot(block, reverse):
    silent_slot_trace(block=block, reverse=reverse)


def test_pending_rx_ack_keeps_its_native_tick_visible(monkeypatch):
    from hfmodem.shrike.arq import State
    from hfmodem.shrike.staged_runtime import Event
    pair = Pair()
    receiver = pair.stations[1]
    receive, replies = receiver.receive, []
    def record_reply(sample, pcm):
        ack = receive(sample, pcm)
        if ack.transmissions:
            replies.append(ack)
        return ack
    monkeypatch.setattr(receiver, 'receive', record_reply)
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(0, 'data', b'answer this packet')
    pair.until(lambda: b'answer this packet' in pair.received[1])
    ack = replies[-1]
    assert ack.delivery == b'answer this packet'
    assert Event(ack.sample, 'link:grid', 'TIMERS') in ack.due


@pytest.mark.parametrize('trace', [session_trace, silent_slot_trace])
def test_repeated_sessions_are_invariant_to_fragmentation_and_station_order(monkeypatch, trace):
    reference = trace()
    # Wall time may be perturbed independently of both admitted sample clocks.
    import hfmodem.shrike.ptc as ptc
    monkeypatch.setattr(ptc.time, 'monotonic', lambda: 10**9)
    for block, reverse in ((480, False), (137, True), (317, False), (480, True)):
        other = trace(block=block, reverse=reverse)
        for i in range(2):
            assert [e for e in other.trace if e[0] == i] == [e for e in reference.trace if e[0] == i]
        assert other.received == reference.received
        for got, want in zip(other.transmissions, reference.transmissions):
            assert len(got) == len(want)
            for a, b in zip(got, want):
                assert (a.key_sample, a.start_sample, a.end_sample, a.unkey_sample) == (
                    b.key_sample, b.start_sample, b.end_sample, b.unkey_sample)
                np.testing.assert_allclose(a.pcm, b.pcm, rtol=1e-7, atol=1e-8)


def test_realtime_emission_never_enters_staged_code(monkeypatch, tmp_path):
    from hfmodem.shrike.completion import Completion
    from hfmodem.tests.shrike.onair_support import _Bench, _Rig
    def forbidden(*args, **kwargs):
        raise AssertionError('real-time runtime entered staged code')
    for name, value in vars(StagedPactorRuntime).items():
        if callable(value):
            monkeypatch.setattr(StagedPactorRuntime, name, forbidden)
    monkeypatch.setattr(Completion, '__init__', forbidden)
    from hfmodem.shrike import arq, completion, onair, ptc
    for module in (arq, completion, onair, ptc):
        monkeypatch.setattr(module, 'then', forbidden, raising=False)
    rig, live = _Rig(), _Bench(seconds=10)
    tx = onair.RadioTx(rig=rig, transmit=True, outdir=tmp_path,
                      record_audio=False, settle=.04)
    tx.live = live
    tx.connect_burst('W9SSJ', 'W1AW')
    tx.send_p1_packet(b'payload', 200, 1)
    tx.send_p1_cs(0)
    tx.send_p1_breakin(b'reverse', 200, 0)
    assert rig.edges == [True, False] * 4
    assert len(tx.keyed) == len(live.emissions) == 4
    assert tx.tx_end == live.emissions[-1][1]


def test_staged_uses_the_realtime_pcm_render(monkeypatch, tmp_path):
    from hfmodem.shrike import onair
    from hfmodem.tests.shrike.onair_support import _Bench, _Rig
    staged = StagedPactorRuntime(mycall='W9SSJ')
    live = _Bench(seconds=10)
    realtime = onair.RadioTx(rig=_Rig(), transmit=True, outdir=tmp_path,
                            record_audio=False, settle=.04)
    realtime.live = live
    recordings = []
    transmit = live.transmit
    def record(pcm, **kwargs):
        recordings.append(pcm.copy())
        return transmit(pcm, **kwargs)
    monkeypatch.setattr(live, 'transmit', record)
    for method, args in (('connect_burst', ('W9SSJ', 'W1AW')),
                         ('send_p1_packet', (b'payload', 200, 1)),
                         ('send_p1_cs', (0,)),
                         ('send_p1_breakin', (b'reverse', 200, 0))):
        # Fresh renderers give both paths the same native initial shift/state.
        staged = StagedPactorRuntime(mycall='W9SSJ')
        realtime.shift_inverted = False
        realtime.p1_status_bits45 = 0
        getattr(realtime, method)(*args)
        getattr(staged.tx, method)(*args)
        pcm = staged._pending[0].pcm
        assert len(pcm) == len(recordings[-1])
        np.testing.assert_allclose(pcm, recordings[-1], rtol=1e-7, atol=1e-8)


def test_refused_key_has_no_key_edge_and_no_success_accounting():
    s = StagedPactorRuntime(mycall='W9SSJ')
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    ack = s.complete(tx.key_sample, key_outcome='refused')
    assert ('key', True) not in ack.observations
    s.complete_tx(tx.token, tx.key_sample, 'refused')
    assert s.tx.tx_end is None
    assert not s.tx.keyed
    assert s.next_event_sample() > s.sample


def test_refused_key_does_not_hide_other_pending_deadlines():
    s = StagedPactorRuntime(mycall='W9SSJ')
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    s.ptc.busy_until = 13 / 48000
    s.complete(tx.key_sample, key_outcome='refused')
    assert {e.event_id for e in s.events()} >= {'tx:refused', 'host:busy_until'}


def test_partial_playback_cancel_releases_key_without_credit():
    s = StagedPactorRuntime(mycall='W9SSJ', ptt_tail_samples=731)
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    s.complete(tx.key_sample)
    s.complete(tx.start_sample)
    stop = tx.start_sample + 100
    s.complete(stop)
    ack = s.complete_tx(tx.token, stop, 'cancelled')
    assert ('key', False) in ack.observations
    assert ('partial', tx.token.sequence, tx.start_sample, stop) in ack.observations
    assert s._pending is None and s._unkey is None
    assert not s.tx.keyed and s.tx.tx_end is None


def test_host_pending_is_bounded_separately_from_native_storage():
    from hfmodem.shrike.arq import State
    pair = Pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    a = pair.stations[0]
    pair.command(0, 'data', b'x' * 65536)
    pair.until(lambda: a.flow().native_pending_original == 65536)
    pair.command(0, 'data', b'y' * 65536)
    assert a.flow().host_pending_original == 65536
    assert a.flow().native_free_original == 0
    with pytest.raises(ValueError, match='capacity'):
        pair.command(0, 'data', b'z')


def test_due_host_timer_remains_visible_until_timers_stage():
    s = StagedPactorRuntime(mycall='W9SSJ')
    s.ptc.busy_until = 13 / 48000
    s.complete(13)
    assert ('host:busy_until', 13) in [(e.event_id, e.sample) for e in s.barrier(13).due]
    s.complete(13)
    s.timers(13)
    assert not any(e.event_id == 'host:busy_until' for e in s.events())


def test_refused_deferred_goodbye_ack_does_not_report_orderly_close():
    from hfmodem.shrike import spec
    from hfmodem.shrike.arq import REFUSED, State
    from hfmodem.shrike.completion import Completion
    pair = Pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    # Component test of the native receiver's post-emission continuation.
    receiver = pair.stations[1].ptc.arq
    pending = Completion()
    receiver.io.send_cs = lambda answer: pending
    receiver.on_rx_packet(1, b'', spec.STATUS_QRT | receiver._expected_seq, True,
                          protocol=spec.Protocol.PACTOR1)
    assert receiver.state == State.CONNECTED
    pending.resolve(REFUSED)
    pending.check()
    assert receiver.state == State.DISCONNECTING
    assert receiver._rx_close_pending


def test_p1_session_does_not_consult_wall_time(monkeypatch):
    from types import SimpleNamespace
    from hfmodem.shrike import onair, ptc
    def forbidden():
        raise AssertionError('staged P1 used wall time')
    clock = SimpleNamespace(monotonic=forbidden, perf_counter=forbidden, time=forbidden)
    monkeypatch.setattr(onair, 'time', clock)
    monkeypatch.setattr(ptc, 'time', clock)
    session_trace()


def test_realtime_session_never_enters_staged_code(monkeypatch, tmp_path):
    from hfmodem.shrike.completion import Completion
    from hfmodem.tests.shrike.test_answer_loopback import test_an_answered_call_carries_data_both_ways
    def forbidden(*args, **kwargs):
        raise AssertionError('real-time session entered staged code')
    for name, value in vars(StagedPactorRuntime).items():
        if callable(value):
            monkeypatch.setattr(StagedPactorRuntime, name, forbidden)
    monkeypatch.setattr(Completion, '__init__', forbidden)
    from hfmodem.shrike import arq, completion, onair, ptc
    for module in (arq, completion, onair, ptc):
        monkeypatch.setattr(module, 'then', forbidden, raising=False)
    test_an_answered_call_carries_data_both_ways(monkeypatch, tmp_path,
        variant='normal', hz=120.0, noise=.05, ppm=0.0)


def test_tail_and_barrier_do_not_dispatch_host_work():
    s = StagedPactorRuntime(mycall='W9SSJ', ptt_tail_samples=731)
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    s.complete(0)
    s.complete(tx.start_sample)
    s.complete(tx.end_sample)
    ack = s.complete_tx(tx.token, tx.end_sample)
    assert ('key', False) not in ack.observations
    s.host(tx.end_sample, 1, 'abort')
    s.barrier(tx.end_sample)
    assert s.ptc.arq.dxcall == 'W1AW'
    ack = s.complete(tx.unkey_sample)
    assert ('key', False) in ack.observations
    assert any(e.event_id == 'host:queue' for e in s.barrier(tx.unkey_sample).due)
    s.complete(tx.unkey_sample)
    s.dispatch_host(tx.unkey_sample)
    assert s.ptc.arq.role is None


def test_bad_admissions_are_rejected_without_consuming_tx():
    s = StagedPactorRuntime(mycall='W9SSJ')
    with pytest.raises(ValueError):
        s.complete(True)
    with pytest.raises(ValueError):
        s.host(0, 1, 'connect', 'W1AW')
    with pytest.raises(ValueError):
        s.host(0, 0, 'connect', ' %W1AW')
    tx, = s.host(0, 0, 'connect', 'W1AW').transmissions
    s.complete(0)
    with pytest.raises(ValueError):
        s.complete_tx(tx.token, 0)
    assert s._pending[0] is tx
    s.complete(0)
    with pytest.raises(ValueError):
        s.receive(0, np.ones(3))
    s.barrier(0)
    with pytest.raises(ValueError):
        s.timers(0)


def test_host_admissions_reject_noninteger_sequences_and_nonbytes_data():
    s = StagedPactorRuntime(mycall='W9SSJ')
    with pytest.raises(ValueError):
        s.host(0, False, 'connect', 'W1AW')
    with pytest.raises(ValueError):
        s.host(0, 0, 'data', 64)


def test_native_collision_guard_refuses_staged_emission():
    from hfmodem.shrike.arq import REFUSED
    from hfmodem.tests.shrike.test_qrmguard import FALLBACK, _sending_grid
    # Reuse a witness-measured P1 collision from the unchanged guard tests.
    _, start, _, peer_start, _ = FALLBACK[0]
    s = StagedPactorRuntime(mycall='W9SSJ')
    grid = _sending_grid(peer_start)
    grid.anchor = round(start * 48000)
    s.tx.raster = grid
    result = s.tx.send_p1_packet(b'collision', 200, 0)
    tx = s._pending[0]
    ack = s.complete(tx.key_sample)
    assert ('key', True) not in ack.observations
    assert any(e.event_id == 'tx:refused' for e in ack.due)
    s.complete_tx(tx.token, tx.key_sample, 'refused')
    assert result.result() == REFUSED
    assert s._pending is None and not s.tx.keyed


def test_pcm_receiver_supplies_native_guard_evidence():
    from hfmodem.shrike.arq import State
    pair = Pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    grid = pair.stations[0].tx.raster
    assert grid.peer_cs is not None
    assert grid.cycles > 0


def test_combined_packet_without_an_onset_is_not_used_as_timing(monkeypatch):
    from hfmodem.shrike import rxfront, spec
    from hfmodem.shrike.arq import State
    pair = Pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    s = pair.stations[0]
    event = rxfront.Event(0, 'packet', 'combined P1', protocol=spec.Protocol.PACTOR1,
                         packet=(1, 0, b'combined', True), start=None, combined=True)
    seen = []
    monkeypatch.setattr(rxfront, 'decode_expected_p1_packet', lambda *args: event)
    monkeypatch.setattr(s.ptc, 'on_rx_event', seen.append)
    s._decode()
    assert len(seen) == 1 and seen[0].combined and seen[0].start is None


def test_old_control_outside_current_window_is_not_replayed(monkeypatch):
    from hfmodem.shrike import pactor1
    from hfmodem.shrike.staged_runtime import CYCLE
    pair = Pair()
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: pair.sample >= 3 * CYCLE)
    s = pair.stations[1]
    # A valid old word can remain in the rolling buffer after its cycle has
    # passed. It must not become a new ARQ input when the current window is quiet.
    s._buffer = np.zeros(2 * CYCLE, np.float32)
    s._origin = s.sample - 2 * CYCLE
    word = pactor1.control_signal(0)
    s._buffer[4800:4800 + len(word)] = word
    seen = []
    monkeypatch.setattr(s.ptc, 'on_rx_event', seen.append)
    s._decode()
    assert not seen
