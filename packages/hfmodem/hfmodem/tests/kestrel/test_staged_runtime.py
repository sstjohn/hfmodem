# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The hfinterop staged contract; all PCM stays in memory."""
import gc

import numpy as np
import pytest

from hfmodem.kestrel.vara import vara_arq as VA
from hfmodem.kestrel.vara import vara_frames as VF
from hfmodem.kestrel.vara import vara_mfsk as MK


@pytest.fixture(autouse=True)
def collect_runtime_cycles():
    yield
    # Runtime observers, transports and continuations refer back to their owner.
    # Collect their PCM buffers before this long-lived worker starts another case.
    gc.collect()


def runtime(**options):
    from hfmodem.kestrel.host.staged_runtime import StagedHostRuntime
    return StagedHostRuntime(mycall='W9SSJ', bandwidth='500', **options)


def test_connect_at_137_waits_for_consumed_pcm():
    owner = runtime()
    owner.complete_interval(137)
    ack = owner.admit_host(137, 0, 'connect', 'W1AW')
    tx, = ack.transmissions
    assert owner.sample == tx.start_sample == 137
    assert tx.end_sample == 137 + len(tx.pcm)
    assert owner.station.step != VA._I_CR_SENT
    assert owner.modem.last_unkey_at is None
    assert owner.modem.unkey_sequence == 0
    assert not tx.pcm.flags.writeable
    with pytest.raises(ValueError):
        tx.pcm.setflags(write=True)
    np.testing.assert_allclose(tx.pcm, MK.synth_burst('W1AW', VF.connect_request('500')),
                               rtol=1e-12, atol=1e-12)
    assert owner.next_event_sample() == tx.end_sample
    owner.complete_interval(tx.end_sample)
    assert owner.station.step != VA._I_CR_SENT
    assert owner.modem.unkey_sequence == 0
    owner.complete_tx(tx.token, tx.end_sample, 'sent')
    assert owner.station.step == VA._I_CR_SENT
    assert owner.modem.unkey_sequence == 1
    assert owner.modem.last_unkey_at == tx.end_sample / MK.FS
    with pytest.raises(ValueError, match='token'):
        owner.complete_tx(tx.token, tx.end_sample, 'sent')


@pytest.mark.parametrize('outcome', ['refused', 'cancelled', OSError('output failed')])
def test_completion_retains_native_failure_cleanup(outcome):
    owner = runtime()
    owner.complete_interval(137)
    tx, = owner.admit_host(137, 0, 'connect', 'W1AW').transmissions
    owner.complete_interval(tx.end_sample)
    if isinstance(outcome, BaseException):
        with pytest.raises(OSError, match='output failed'):
            owner.complete_tx(tx.token, tx.end_sample, outcome)
    else:
        owner.complete_tx(tx.token, tx.end_sample, outcome)
    assert not owner.modem._ptt_active
    assert owner.modem.unkey_sequence == 1


def test_tail_is_a_separate_native_deadline():
    owner = runtime(ptt_tail_samples=73)
    owner.complete_interval(137)
    tx, = owner.admit_host(137, 0, 'connect', 'W1AW').transmissions
    owner.complete_interval(tx.end_sample)
    owner.complete_tx(tx.token, tx.end_sample, 'sent')
    assert owner.sample == tx.end_sample
    assert owner.modem.unkey_sequence == 0
    assert owner.next_event_sample() == tx.end_sample + 73
    owner.complete_interval(tx.end_sample + 73)
    assert owner.modem.unkey_sequence == 0
    owner.dispatch_timers(tx.end_sample + 73)
    assert owner.modem.unkey_sequence == 1
    assert owner.modem.last_unkey_at == (tx.end_sample + 73) / MK.FS


def test_independent_registration_timer_is_visible_during_native_tx_tail():
    owner = runtime(ptt_tail_samples=300000)
    owner.complete_interval(137)
    tx, = owner.admit_host(137, 0, 'connect', 'W1AW').transmissions
    owner.complete_interval(tx.end_sample)
    owner.complete_tx(tx.token, tx.end_sample, 'sent')
    assert owner.next_event_sample() == 5 * MK.FS
    owner.complete_interval(5 * MK.FS)
    ack = owner.dispatch_timers(5 * MK.FS)
    assert [event[2][0] for event in ack.callbacks if event[1] == 'modem_registered'] == [
        'REGISTERED W9SSJ', 'ENCRYPTION DISABLED']
    assert owner.modem.unkey_sequence == 0
    assert owner.next_event_sample() == tx.end_sample + 300000


def test_busy_deadlines_are_separate_from_rx_admission(monkeypatch):
    from hfmodem.kestrel.host.ui_channel import UIChannel
    owner = runtime()
    active = [True]
    monkeypatch.setattr(owner.station, 'on_rx_stream', lambda *args, **kwargs: None)

    def activity(self, pcm, **kwargs):
        self.segmenter.inb = active[0]
        return []

    monkeypatch.setattr(UIChannel, 'push', activity)
    owner.dispatch_timers(0)
    owner.complete_interval(137)
    ack = owner.receive(137, np.zeros(137), sample_start=0)
    assert not any(event[1] == 'modem_busy' for event in ack.callbacks)
    # The exact sum of the native float clock and delay is just past 9737's
    # native clock, even though float addition rounds it back onto that sample.
    assert owner.next_event_sample() == 9738
    owner.complete_interval(9738)
    assert any(event.timer_id == 'host:busy' for event in owner.barrier(9738).due)
    owner.complete_interval(9738)
    ack = owner.dispatch_timers(9738)
    assert [event[2] for event in ack.callbacks if event[1] == 'modem_busy'] == [(True,)]
    active[0] = False
    owner.complete_interval(10000)
    owner.receive(10000, np.zeros(1), sample_start=9999)
    assert owner.next_event_sample() == 10000 + 69600
    owner.complete_interval(79600)
    ack = owner.dispatch_timers(79600)
    assert [event[2] for event in ack.callbacks if event[1] == 'modem_busy'] == [(False,)]


def test_barrier_reports_due_work_without_running_it():
    owner = runtime()
    owner.complete_interval(137)
    tx, = owner.admit_host(137, 0, 'connect', 'W1AW').transmissions
    owner.complete_interval(tx.end_sample)
    ack = owner.barrier(tx.end_sample)
    assert any(event.stage == 'TX-COMPLETE' and event.sample == tx.end_sample
               for event in ack.due)
    assert owner.modem.unkey_sequence == 0


def test_busy_deadline_matches_native_held_time_arithmetic():
    owner = runtime()
    owner.complete_interval(51360)
    owner.modem.report_channel_activity(True, timers=False)
    deadline = owner.next_event_sample()
    owner.complete_interval(deadline)
    ack = owner.dispatch_timers(deadline)
    assert [event[2] for event in ack.callbacks if event[1] == 'modem_busy'] == [(True,)]
    assert not owner.barrier(deadline).due


def test_receive_admission_resume_keeps_its_native_cleanup_pending():
    from types import SimpleNamespace
    from hfmodem.kestrel.vara.completion import Completion
    station = VA.VaraStationHandshake(['W9SSJ'], VA.VaraIO())
    completion = Completion()
    observation = SimpleNamespace(ordinal=1, origin='native-test')
    station.receive_context = SimpleNamespace(input_clock=10)
    station._admit_receive_observation = lambda observation, expired: 'ALLOW'
    station._pending_receive = dict(observations=[observation], deadline=20,
                                    resume=lambda: completion, deferred=[])
    result = station._release_receive_attempt()
    assert isinstance(result, Completion)
    assert station._admission_decisions
    assert not result.done
    completion.resolve()
    assert result.done and result.result() is None
    assert station._admission_decisions == {}


def test_clock_rejects_regression_and_host_sequence_reuse():
    owner = runtime()
    owner.complete_interval(137)
    owner.admit_host(137, 0, 'listen', True)
    with pytest.raises(ValueError):
        owner.complete_interval(136)
    with pytest.raises(ValueError):
        owner.admit_host(137, 0, 'listen', False)


def test_segmented_rx_uses_the_actual_admitted_sample_origin(monkeypatch):
    from hfmodem.kestrel.host.ui_channel import UIChannel
    owner = runtime()
    observed = []
    monkeypatch.setattr(owner.station, 'on_rx_stream', lambda *args, **kwargs: None)
    monkeypatch.setattr(owner.station, 'on_rx_audio',
                        lambda pcm, *, sample_start: observed.append(sample_start))
    monkeypatch.setattr(UIChannel, 'push', lambda self, pcm, **kwargs: [(0, pcm)])
    owner.complete_interval(1000)
    owner.receive(1000, np.zeros(100), sample_start=900)
    assert observed == [900]


def test_equal_sample_stages_cannot_run_backwards_or_consume_host_queue():
    owner = runtime()
    owner.complete_interval(137)
    tx, = owner.admit_host(137, 0, 'connect', 'W1AW').transmissions
    owner.admit_host(137, 1, 'abort')
    owner.complete_interval(tx.end_sample)
    owner.complete_tx(tx.token, tx.end_sample, 'sent')
    assert owner.station.state == VA.VaraState.CONNECTING
    owner.receive(tx.end_sample, np.zeros(0), sample_start=tx.end_sample)
    owner.dispatch_host(tx.end_sample)
    assert owner.station.state == VA.VaraState.DISCONNECTED
    owner.dispatch_timers(tx.end_sample)
    owner.barrier(tx.end_sample)
    with pytest.raises(ValueError, match='stage order'):
        owner.receive(tx.end_sample, np.zeros(0), sample_start=tx.end_sample)


def test_connect_timeout_timers_drain_native_retirement_to_quiescence():
    owner = runtime()
    owner.complete_interval(137)
    pending = list(owner.admit_host(137, 0, 'connect', 'W1AW').transmissions)
    for _ in range(100):
        sample = owner.next_event_sample()
        assert sample is not None and sample < 100 * MK.FS
        owner.complete_interval(sample)
        for tx in list(pending):
            if tx.end_sample == sample:
                pending.remove(tx)
                pending.extend(owner.complete_tx(tx.token, sample, 'sent').transmissions)
        owner.dispatch_host(sample)
        pending.extend(owner.dispatch_timers(sample).transmissions)
        barrier = owner.barrier(sample)
        assert not barrier.due
        if owner.station.state == VA.VaraState.DISCONNECTED:
            break
    assert owner.station.state == VA.VaraState.DISCONNECTED


def test_connect_retry_deadline_is_runnable_after_connect_at_56308():
    owner = runtime()
    owner.complete_interval(56308)
    tx, = owner.admit_host(56308, 0, 'connect', 'W1AW').transmissions
    owner.complete_interval(tx.end_sample)
    owner.complete_tx(tx.token, tx.end_sample, 'sent')
    owner.dispatch_timers(tx.end_sample)
    retry = next(e.sample for e in owner.events() if e.timer_id == 'connect:retry')
    assert retry == 524309
    owner.complete_interval(retry - 1)
    assert not owner.dispatch_timers(retry - 1).transmissions
    owner.complete_interval(retry)
    assert owner.dispatch_timers(retry).transmissions


def test_idle_deadline_is_runnable_after_progress_at_700000(monkeypatch):
    owner = runtime()
    owner.station.state = VA.VaraState.CONNECTED
    called = []
    monkeypatch.setattr(owner.station, 'idle_keepalive', lambda: called.append(owner.sample))
    owner.complete_interval(700000)
    owner.dispatch_timers(700000)
    idle = next(e.sample for e in owner.events() if e.timer_id == 'runtime:idle')
    assert idle == 1180001
    owner.complete_interval(idle - 1)
    owner.dispatch_timers(idle - 1)
    assert not called
    owner.complete_interval(idle)
    owner.dispatch_timers(idle)
    assert called == [idle]
    assert not owner.barrier(idle).due


@pytest.mark.parametrize('timer', [
    'host:busy', 'host:registration', 'protocol:0-close', 'connect:deadline',
    'connect:retry', 'runtime:idle', 'protocol:1-final',
    'protocol:2-intermediate', 'protocol:3-retry', 'protocol:4-poll',
])
def test_all_native_deadlines_round_up_even_when_multiplication_rounds_down(monkeypatch, timer):
    import math
    owner = runtime()
    deadline = math.nextafter(524308 / MK.FS, math.inf)
    assert deadline * MK.FS == 524308
    hs, cadence = owner.station, owner._cadence
    hs.state = VA.VaraState.CONNECTING if timer.startswith('connect:') else VA.VaraState.CONNECTED
    cadence._attempt_end = cadence._request_listen_end = cadence._retry_at = deadline
    cadence._idle_at = deadline
    owner.modem._registration_due = deadline
    owner.modem._closing = True
    for name in ('disconnect_due_in', 'final_request_due_in', 'intermediate_query_due_in',
                 'data_retry_due_in', 'idle_poll_due_in'):
        monkeypatch.setattr(hs, name, lambda: deadline - owner.clock())
    monkeypatch.setattr(owner.modem, 'channel_activity_due_in', lambda: deadline - owner.clock())
    event = next(e for e in owner.events() if e.timer_id == timer)
    assert event.sample == 524309
    assert event.sample / MK.FS >= deadline


def test_deferred_handshake_keeps_station_bank_for_second_tx():
    from hfmodem.kestrel import banks
    from hfmodem.kestrel.vara.completion import Completion
    from hfmodem.tests.kestrel.banks.helpers import IO, copy

    class DeferredIO(IO):
        def __init__(self):
            super().__init__()
            self.completions = []

        def tx(self, samples):
            super().tx(samples)
            completion = Completion()
            self.completions.append(completion)
            return completion

    bank = copy('deferred-handshake', control_offset=1)
    sync_io, deferred_io = IO(), DeferredIO()
    with banks.using(bank):
        stations = [VA.VaraStationHandshake(['W1AW'], io, bw='2300', mfsk_only=True)
                    for io in (sync_io, deferred_io)]
        request = MK.synth_burst('W1AW', VF.connect_request('2300'))
    for station in stations:
        station.listen(True)
    stations[0].on_rx_audio(request)
    result = stations[1].on_rx_audio(request)
    assert isinstance(result, Completion) and not result.done
    assert len(deferred_io.sent) == 1
    assert banks.current() is banks.BUILTIN
    while deferred_io.completions:
        deferred_io.completions.pop(0).resolve()
        assert banks.current() is banks.BUILTIN
    assert result.done and result.result() is None
    assert stations[0].state == stations[1].state == VA.VaraState.CONNECTED
    assert len(sync_io.sent) == len(deferred_io.sent) == 2
    for actual, expected in zip(deferred_io.sent, sync_io.sent):
        assert len(actual) == len(expected)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_final_request_timer_retains_its_native_tx_completion(monkeypatch):
    owner = runtime()
    owner.station.caller, owner.station.called = 'W9SSJ', 'W1AW'
    owner.station.state = VA.VaraState.CONNECTED
    monkeypatch.setattr(owner.station, 'service_final_request',
                        lambda: owner.station._send_burst(VF.SESSION_OVER_NAK))
    owner.complete_interval(137)
    tx, = owner.dispatch_timers(137).transmissions
    assert owner.modem.unkey_sequence == 0
    owner.complete_interval(tx.end_sample)
    owner.complete_tx(tx.token, tx.end_sample, 'sent')
    assert owner.modem.unkey_sequence == 1
    assert owner._cadence._idle_at == tx.end_sample / MK.FS + 10


def deferred_close(kind='quit', *, sample=2200000, deadline=2357960):
    owner = runtime()
    owner.complete_interval(sample)
    hs = owner.station
    hs.caller, hs.called, hs.role = 'W9SSJ', 'W1AW', 'initiator'
    hs.state, hs.step, hs.turn = VA.VaraState.CONNECTED, VA._I_CONNECTED, VA._TURN_OURS
    owner.modem._connected = True
    owner.dispatch_timers(owner.sample)
    if kind == 'quit':
        hs._peer_quit_at = deadline / MK.FS - VA._QUIT_CLOSE_WAIT_S
    elif kind == 'answer':
        hs.turn = VA._TURN_ASKED
        hs._close_asks = VA._TURN_MAX_ASK
        hs._close_answer_by = deadline / MK.FS
    elif kind == 'repeat':
        hs.turn = VA._TURN_ASKED
        hs._close_asked_at = deadline / MK.FS - VA._CLOSE_ASK_REPEAT_S
        while deadline / MK.FS - hs._close_asked_at < VA._CLOSE_ASK_REPEAT_S:
            deadline += 1
    elif kind in ('busy', 'native-busy'):
        hs.state = VA.VaraState.DISCONNECTING
        hs._close_owed_at = deadline / MK.FS - VA._CLOSE_WAIT_S
        hs._band_busy = lambda: True
    owner.modem._closing = kind != 'native-busy'
    return owner, deadline


@pytest.mark.parametrize('kind', ['quit', 'answer', 'repeat', 'busy', 'native-busy'])
def test_every_deferred_close_deadline_is_advertised(kind):
    owner, deadline = deferred_close(kind)
    # Reconcile cadence before asking for the next native deadline.
    owner.complete_interval(owner.sample)
    owner.dispatch_timers(owner.sample)
    assert owner.next_event_sample() == deadline
    owner.complete_interval(deadline - 1)
    assert not owner.dispatch_timers(deadline - 1).transmissions
    assert owner.next_event_sample() == deadline
    owner.complete_interval(deadline)
    assert any(event.timer_id == 'protocol:0-close' for event in owner.barrier(deadline).due)
    owner.complete_interval(deadline)
    assert owner.dispatch_timers(deadline).transmissions


def test_close_deadline_cannot_round_back_to_an_earlier_sample():
    owner, deadline = deferred_close('repeat', sample=1960431, deadline=2147631)
    assert deadline == 2147632
    assert owner.next_event_sample() == deadline
    owner.complete_interval(deadline - 1)
    assert not owner.dispatch_timers(deadline - 1).transmissions
    owner.complete_interval(deadline)
    assert owner.dispatch_timers(deadline).transmissions


def test_close_deadline_after_ask_at_1726_is_native_runnable():
    owner, _ = deferred_close('repeat', sample=59529)
    owner.station._close_asked_at = 1726 / MK.FS
    deadline = next(e.sample for e in owner.events() if e.timer_id == 'protocol:0-close')
    assert deadline / MK.FS - owner.station._close_asked_at >= VA._CLOSE_ASK_REPEAT_S
    owner.complete_interval(deadline)
    assert owner.dispatch_timers(deadline).transmissions


@pytest.mark.parametrize('timer', [
    'host:busy', 'protocol:0-close', 'protocol:1-final',
    'protocol:2-intermediate', 'protocol:3-retry', 'protocol:4-poll',
])
def test_relative_deadlines_never_precede_exact_clock_plus_delay(monkeypatch, timer):
    from fractions import Fraction
    import math
    from random import Random

    owner = runtime()
    hs = owner.station
    hs.state = VA.VaraState.CONNECTED
    owner.modem._closing = True
    delays = [0.0]
    for name in ('disconnect_due_in', 'final_request_due_in', 'intermediate_query_due_in',
                 'data_retry_due_in', 'idle_poll_due_in'):
        monkeypatch.setattr(hs, name, lambda: delays[0])
    monkeypatch.setattr(owner.modem, 'channel_activity_due_in', lambda: delays[0])
    rng = Random(59529)
    # Float addition hides this delay's remainder at sample 188927.
    rounded_down_delay = math.nextafter(188927 / MK.FS - 59529 / MK.FS, math.inf)
    positions = [59529, 0, 137, 1726, 188927, 700000, 2**32, 2**48, 2**53, 2**63]
    positions.extend(rng.randrange(2**40) for _ in range(64))
    for sample in positions:
        owner.sample = sample
        now = Fraction(owner.clock())
        candidates = [rounded_down_delay, 0.0, 0.2, 1.45, VA._CLOSE_ASK_REPEAT_S]
        for distance in [1, 9600, 129398, rng.randrange(1, 10**7)]:
            delay = (sample + distance) / MK.FS - owner.clock()
            candidates.extend((delay, math.nextafter(delay, math.inf)))
        for delay in candidates:
            delays[0] = delay
            event = next(e for e in owner.events() if e.timer_id == timer)
            if delay == 0:
                assert event.sample == sample
            else:
                deadline = now + Fraction(delay)
                assert event.sample / MK.FS >= deadline, (sample, delay, event)
                if sample == 59529 and delay == rounded_down_delay:
                    assert event.sample == 188928


@pytest.mark.parametrize('stage', ['RX', 'HOST', 'TIMERS'])
@pytest.mark.parametrize('kind', ['quit', 'busy'])
def test_deferred_close_runs_only_in_timers(stage, kind):
    owner, deadline = deferred_close(kind)
    owner.complete_interval(deadline)
    if stage == 'RX':
        ack = owner.receive(deadline, np.zeros(1), sample_start=deadline - 1)
        assert not ack.transmissions
    elif stage == 'HOST':
        ack = owner.admit_host(deadline, 0, 'chat', False)
        assert not ack.transmissions
    tx, = owner.dispatch_timers(deadline).transmissions
    assert tx.start_sample == deadline
    assert owner.station.state == VA.VaraState.DISCONNECTING
    owner.complete_interval(tx.end_sample)
    ack = owner.complete_tx(tx.token, tx.end_sample, 'sent')
    assert not owner.modem.connected
    assert any(event[1] == 'modem_disconnected' for event in ack.callbacks)


def test_rx_cannot_service_a_due_final_request(monkeypatch):
    from hfmodem.kestrel.arq import phy
    owner, deadline = deferred_close()
    owner.modem._closing = False
    hs = owner.station
    hs._tx_pending = hs._final_query_for = (phy.vara_body(b'x', hs.caller), 0, 0)
    hs._final_query_at = owner.clock()
    hs._held_final_request = (hs._tx_pending, hs._final_query_at,
                              deadline / MK.FS, deadline / MK.FS + 10, 1000000, 2000000)
    monkeypatch.setattr(hs, '_finish_final_answer', lambda: hs._send_burst(VF.SESSION_OVER_NAK))
    owner.complete_interval(deadline)
    assert not owner.receive(deadline, np.zeros(1), sample_start=deadline - 1).transmissions
    assert owner.dispatch_timers(deadline).transmissions


@pytest.mark.parametrize('stage', ['RX', 'HOST'])
def test_resumed_stage_cannot_drain_a_deferred_close(monkeypatch, stage):
    owner, deadline = deferred_close()
    owner.complete_interval(deadline)
    def transmit(*args, **kwargs):
        return owner.station._send_burst(VF.SESSION_OVER_NAK)
    if stage == 'RX':
        monkeypatch.setattr(owner.station, 'on_rx_stream', transmit)
        ack = owner.receive(deadline, np.zeros(1), sample_start=deadline - 1)
    else:
        monkeypatch.setattr(owner.station, 'send', transmit)
        ack = owner.admit_host(deadline, 0, 'send', b'x')
    tx, = ack.transmissions
    owner.complete_interval(tx.end_sample)
    completed = owner.complete_tx(tx.token, tx.end_sample, 'sent')
    assert not completed.transmissions
    assert owner.modem.connected
    close, = owner.dispatch_timers(tx.end_sample).transmissions
    assert close.start_sample == tx.end_sample


def test_due_close_precedes_connected_cadence(monkeypatch):
    owner, deadline = deferred_close()
    owner._cadence._idle_at = deadline / MK.FS
    def unexpected():
        raise AssertionError('connected keepalive ran before an admitted close')
    monkeypatch.setattr(owner.station, 'idle_keepalive', unexpected)
    owner.complete_interval(deadline)
    assert owner.dispatch_timers(deadline).transmissions


@pytest.mark.parametrize('caller', [0, 1])
def test_realtime_owner_cannot_enter_staged_module(monkeypatch, tmp_path, caller):
    import sys
    from hfmodem.kestrel.host.audio_runtime import AudioHostRuntime
    from hfmodem.kestrel.host import staged_runtime
    from hfmodem.kestrel.vara.completion import Completion

    def pending_is_forbidden(*args, **kwargs):
        raise AssertionError('real-time owner created a pending completion')

    monkeypatch.setattr(Completion, '__init__', pending_is_forbidden)

    from hfmodem.tests.contact.test_kestrel_pair import Channel, Peer
    from hfmodem.contact.bbs import HostCatalog
    from types import SimpleNamespace

    channel = Channel(None, 65536)
    monkeypatch.setattr(VA, 'time', SimpleNamespace(monotonic=channel.clock))

    def guard(frame, event, arg):
        if event == 'call' and frame.f_code.co_filename == staged_runtime.__file__:
            raise AssertionError('real-time owner entered staged runtime')

    previous = sys.getprofile()
    sys.setprofile(guard)
    try:
        peers = [Peer(channel, call, 500, tmp_path / call, HostCatalog())
                 for call in ('N0CALL', 'N1CALL')]
        assert all(isinstance(p.runtime, AudioHostRuntime) for p in peers)
        peers[caller].command(f'/call {peers[1-caller].call} 11')
        channel.until(lambda: all(p.client.connected and p.session.steps is None
                                  for p in peers), 'connect')
        for sender, receiver in (peers, peers[::-1], peers):
            message = f'delivery {sender.call} {len(receiver.said)}'
            sender.command(message)
            channel.until(lambda: any(message in line for line in receiver.said), 'data/changeover')
        peers[caller].command('/bye')
        channel.until(lambda: all(not p.client.connected and p.session.contact is None
                                  and p.session.steps is None for p in peers), 'orderly close')
        assert all(p.modem.accepted_total == p.modem.confirmed_total > 0 for p in peers)
        assert all(p.modem.discarded_total == 0 for p in peers)
        assert not any(e.kind == 'command' and e.raw == 'ABORT' for p in peers for e in p.events)
    finally:
        sys.setprofile(previous)


def sample_channel(*, wall_pause=False, caller=0, bandwidth='500', hang_up_after=None):
    """``hang_up_after``: only the caller sends, and its host hangs up this many
    samples after the last of it is acknowledged."""
    from hfmodem.kestrel.host.staged_runtime import StagedHostRuntime
    endpoints = [StagedHostRuntime(mycall=call, bandwidth=bandwidth) for call in ('W9SSJ', 'W1AW')]
    transmissions = [[], []]
    delivered = [bytearray(), bytearray()]
    sequences = [0, 0]
    history = [[], []]

    def record(index, ack):
        if wall_pause and ack.transmissions:
            import time
            time.sleep(.001)
        transmissions[index].extend(ack.transmissions)
        delivered[index].extend(ack.delivery)
        history[index].extend(ack.callbacks)

    for i, endpoint in enumerate(endpoints):
        endpoint.complete_interval(0)
        record(i, endpoint.admit_host(0, sequences[i], 'listen', True))
        sequences[i] += 1
        record(i, endpoint.dispatch_timers(0))
    for endpoint in endpoints:
        endpoint.complete_interval(137)
    record(caller, endpoints[caller].admit_host(
        137, sequences[caller], 'connect', ('W1AW', 'W9SSJ')[caller]))
    sequences[caller] += 1
    for i, endpoint in enumerate(endpoints):
        record(i, endpoint.dispatch_timers(137))
    at = 137
    sent = False
    closing = False
    payloads = [b'from caller\x00\xff', b'from answerer\x00\xfe']
    if hang_up_after is not None:
        payloads[1 - caller] = b''
    hang_up_at = None
    ended = [None, None]
    for _ in range(12000):
        future = [n for endpoint in endpoints if (n := endpoint.next_event_sample()) is not None and n > at]
        end = min([at + 480, *future])
        outgoing = [np.zeros(end-at), np.zeros(end-at)]
        completed = [[], []]
        for i in range(2):
            for tx in transmissions[i]:
                lo, hi = max(at, tx.start_sample + 2400), min(end, tx.end_sample + 2400)
                if hi > lo:
                    outgoing[i][lo-at:hi-at] += tx.pcm[lo-tx.start_sample-2400:hi-tx.start_sample-2400]
                if tx.end_sample == end:
                    completed[i].append(tx)
        for endpoint in endpoints:
            endpoint.complete_interval(end)
        for i, endpoint in enumerate(endpoints):
            for tx in completed[i]:
                record(i, endpoint.complete_tx(tx.token, end, 'sent'))
        for i, endpoint in enumerate(endpoints):
            record(i, endpoint.receive(end, outgoing[1-i], sample_start=at))
        if not sent and all(endpoint.modem.connected for endpoint in endpoints):
            sent = True
            for i, endpoint in enumerate(endpoints):
                if payloads[i]:
                    record(i, endpoint.admit_host(end, sequences[i], 'send', payloads[i]))
                    sequences[i] += 1
        if hang_up_at is None and delivered == [bytearray(payloads[1]), bytearray(payloads[0])] and (
                hang_up_after is None or not endpoints[caller].modem.station.data_pending):
            hang_up_at = end + (hang_up_after or 0)
        if not closing and hang_up_at is not None and end >= hang_up_at:
            closing = True
            record(caller, endpoints[caller].admit_host(end, sequences[caller], 'disconnect'))
            sequences[caller] += 1
        for i, endpoint in enumerate(endpoints):
            record(i, endpoint.dispatch_host(end))
            record(i, endpoint.dispatch_timers(end))
            barrier = endpoint.barrier(end)
            record(i, barrier)
            assert not barrier.due, barrier.due
            if closing and ended[i] is None and not endpoint.modem.connected:
                ended[i] = end
        at = end
        if closing and all(not endpoint.modem.connected for endpoint in endpoints):
            break
    assert delivered == [bytearray(payloads[1]), bytearray(payloads[0])], history
    assert closing and all(not endpoint.modem.connected for endpoint in endpoints), history
    assert all(any(event[1] == 'modem_disconnected' for event in events) for events in history)
    if hang_up_after is not None:
        return [(at - hang_up_at) / MK.FS for at in ended]
    return history, transmissions


@pytest.mark.parametrize('caller', [0, 1])
def test_native_bidirectional_sample_channel(caller):
    sample_channel(caller=caller)


@pytest.mark.parametrize('bandwidth', ['500', '2300', '2750'])
@pytest.mark.parametrize('hang_up_after', [0, 4800, 28800, 144000])
def test_a_caller_hanging_up_behind_its_last_data_is_heard(bandwidth, hang_up_after):
    ended = sample_channel(bandwidth=bandwidth, hang_up_after=hang_up_after)
    assert max(ended) < 5 and abs(ended[0] - ended[1]) < .5, ended


def test_native_pcm_and_canonical_events_ignore_wall_scheduling(monkeypatch):
    from types import SimpleNamespace

    def forbidden():
        raise AssertionError('staged ARQ consulted wall time')

    monkeypatch.setattr(VA, 'time', SimpleNamespace(monotonic=forbidden))
    events_a, pcm_a = sample_channel()
    events_b, pcm_b = sample_channel(wall_pause=True)
    assert events_a == events_b
    for left, right in zip(pcm_a, pcm_b):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert (a.token.sequence, a.start_sample, a.end_sample, len(a.pcm)) == (
                b.token.sequence, b.start_sample, b.end_sample, len(b.pcm))
            # Two fresh executions in one build, not a stored float reference.
            np.testing.assert_array_equal(a.pcm, b.pcm)


def test_a_declined_timer_waits_for_audio_and_runs_again(monkeypatch):
    from hfmodem.kestrel.host.staged_runtime import DECLINED_RETRY
    from hfmodem.kestrel.vara import vara_arq as VA

    owner = runtime()
    owner.station.state = VA.VaraState.CONNECTED
    owner.complete_interval(48000)
    tried = []
    monkeypatch.setattr(owner.station, 'intermediate_query_due_in',
                        lambda: 0. if len(tried) < 3 else None)
    monkeypatch.setattr(owner.station, 'query_intermediate_answer',
                        lambda: bool(tried.append(owner.sample)))
    waits = []
    while True:
        owner.dispatch_timers(owner.sample)
        due = [e.sample for e in owner.events() if e.timer_id == 'protocol:2-intermediate']
        if not due:
            break
        waits.append(due[0] - owner.sample)
        owner.complete_interval(due[0])
    assert waits and all(0 < wait <= DECLINED_RETRY for wait in waits)
