# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from collections import Counter

import numpy as np
import pytest

from hfmodem.core import levels
from hfmodem.sabir import arq
from hfmodem.sabir.arq import wire
from hfmodem.sabir.arq.modem import HEADER_SAMPLES
from hfmodem.sabir.floor.mfsk import COSTAS, SYM, _plan
from hfmodem.sabir.phy.modem import FS, GUARD_HEAD, GUARD_TAIL, analytic
from hfmodem.sabir.sim import m3

from .test_stream import _read_interval

# The level a peer's burst arrives at; what this station keys leaves at the station drive.
GAIN = 0.125 * np.sqrt(2)


def _feed(modem, pcm, block=480, *, eof=False):
    tx = np.empty(len(pcm), dtype=np.float32)
    for left in range(0, len(pcm), block):
        at, stop = left, min(left + block, len(pcm))
        while at < stop:
            end = min(at + modem._pcm_block_limit, stop)
            tx[at:end] = _read_interval(modem, pcm[at:end])
            at = end
    if eof:
        modem.advance(0, eof=True)
    return tx


def _source(bandwidth=2750):
    return arq.LinkModem(arq.ArqConfig(callsign="ALICE", bandwidth_hz=bandwidth))


def _listener(**kwargs):
    modem = arq.StreamLinkModem(arq.ArqConfig(callsign="BOB", **kwargs))
    modem.fsm.on_host_listen(True)
    return modem


def _beacon(source):
    source.send_beacon(wire.Beacon.build(0, "ALICE"))
    return GAIN * source.outbox.pop().real


def _connect(source, *, reply=False, capabilities=0):
    source.fsm.bootstrap_fast = True
    control = (wire.Control.connect(1, capabilities, "BOB", ack=True, destination="ALICE") if reply else
               wire.Control.connect(1, 0, "ALICE", destination="BOB"))
    source.send_control(control)
    return GAIN * source.outbox.pop().real


def _caller(**kwargs):
    return arq.StreamLinkModem(arq.ArqConfig(callsign="ALICE", turnaround_s=0, **kwargs),
                              session_id_factory=lambda: 1)


def _tier_counts(modem):
    counts = Counter(burst.tier for burst in modem.observe().bursts)
    return {tier: counts[tier] for tier in ("fast", "floor")}


def test_late_reply_does_not_erase_earlier_retry():
    pcm = np.r_[np.zeros(168_000), _connect(_source(), reply=True), np.zeros(8192)]
    observed = []
    for block in (480, 137, len(pcm)):
        modem = _caller()
        modem.fsm.on_host_connect("BOB")
        _feed(modem, pcm, block)
        assert modem.fsm.state == arq.SessionState.CONNECTED
        observed.append(_tier_counts(modem))
    assert observed == [{"fast": 1, "floor": 1}] * 3


def _exchange(a, b, block, reverse):
    if reverse:
        b.exchange(a, block)
    else:
        a.exchange(b, block)


_PARTITION_SAMPLES = 40 * FS


def _partition_run(partition, reverse, *, exchange):
    air = np.empty((2, _PARTITION_SAMPLES), dtype=np.float32)
    trace = []

    class Endpoint(arq.StreamLinkModem):
        def __init__(self, channel, callsign):
            super().__init__(arq.ArqConfig(callsign=callsign, turnaround_s=0, deflate=False,
                                         id_interval_s=497500 / FS),
                             session_id_factory=lambda: 1)
            self.channel = channel

        def _enqueue(self, wav, kinds):
            duration = super()._enqueue(wav, kinds)
            trace.append((self._samples, self._last_enqueue[1], self.channel, kinds, wav.size))
            return duration

        def read_tx(self, count):
            pcm = super().read_tx(count)
            air[self.channel, self._samples:self._samples + count] = pcm
            return pcm

    a, b = Endpoint(0, "ALICE"), Endpoint(1, "BOB")
    b.fsm.on_host_listen(True)
    a.fsm.on_host_data(b"x")
    a.fsm.on_host_connect("BOB")
    a.fsm.on_host_disconnect()
    first, second = (b, a) if reverse else (a, b)
    for block in partition:
        if exchange:
            first.exchange(second, block)
        else:
            while block:
                count = min(block, first._pcm_block_limit)
                tx_first, tx_second = first.read_tx(count), second.read_tx(count)
                first.receive_pcm(tx_second)
                second.receive_pcm(tx_first)
                first.advance(count)
                second.advance(count)
                block -= count
    assert a._samples == b._samples == _PARTITION_SAMPLES
    assert bytes(b.delivered) == b"x"
    assert (a.fsm.state, b.fsm.state) == (arq.SessionState.DISCONNECTED, arq.SessionState.LISTENING)
    assert not any(m.tx_pending or m.observe().rx_pending for m in (a, b))
    return air, (trace, a.observe().events, b.observe().events, a.fsm.stats, b.fsm.stats)


def _uniform_partition(block):
    for at in range(0, _PARTITION_SAMPLES, block):
        yield min(block, _PARTITION_SAMPLES - at)


def _random_partition(seed):
    rng = np.random.default_rng(seed)
    large = 1 << 20
    prefix = int(rng.integers(1, _PARTITION_SAMPLES - large))

    def chunks(remaining):
        while remaining:
            count = min(remaining, int(rng.choice((1, rng.integers(2, 480), rng.integers(480, 32769)))))
            yield count
            remaining -= count

    yield from chunks(prefix)
    yield large
    yield from chunks(_PARTITION_SAMPLES - prefix - large)


@pytest.mark.parametrize("reverse", (False, True))
def test_pcm_partition_invariance(reverse):
    expected_pcm, expected_events = _partition_run([_PARTITION_SAMPLES], False, exchange=True)
    for partition in (_uniform_partition(1), _uniform_partition(137), _uniform_partition(480),
                      *(_random_partition(seed) for seed in (3, 7, 41))):
        actual_pcm, events = _partition_run(partition, reverse, exchange=False)
        assert events == expected_events
        np.testing.assert_array_equal(actual_pcm.view(np.uint32), expected_pcm.view(np.uint32))


@pytest.mark.parametrize("block", (137, 480))
@pytest.mark.parametrize("gap", (5120, 5376, 7168))
def test_connect_after_beacon_in_short_gap(block, gap):
    source, listener = _source(), _listener(turnaround_s=0)
    pcm = np.r_[_beacon(source), np.zeros(gap), _connect(source), np.zeros(8192)]
    _feed(listener, pcm, block)
    assert "BEACON ALICE" in listener.observe().events
    assert listener.fsm.state == arq.SessionState.CONNECTED


def test_reacquire_after_interference_and_bad_header():
    source, listener = _source(), _listener()
    beacon = _beacon(source)
    interference = 0.125 * np.sin(2 * np.pi * 1000 * np.arange(beacon.size) / FS)
    damaged = beacon.copy()
    damaged[8192:] = interference[8192:]
    _feed(listener, np.r_[interference, beacon, damaged, _connect(source), np.zeros(8192)])
    assert listener.observe().events.count("BEACON ALICE") == 1
    assert listener.fsm.state == arq.SessionState.CONNECTED


def test_continuous_input_cannot_hold_retry_or_inactivity():
    caller = _caller()
    caller.fsm.on_host_connect("BOB")
    _feed(caller, np.full(12 * FS, 0.001))
    assert _tier_counts(caller) == {"fast": 1, "floor": 1}
    listener = _listener(inactivity_timeout_s=15, turnaround_s=0)
    _feed(listener, np.r_[_connect(_source()), np.zeros(8192)])
    assert listener.fsm.state == arq.SessionState.CONNECTED
    _feed(listener, np.random.default_rng(7).normal(0, 0.04, FS * 18))
    assert listener.fsm.state == arq.SessionState.LISTENING
    assert listener._rx.buffer_capacity <= 2 * HEADER_SAMPLES


def test_inactivity_expires_in_silence_with_future_beacon_queued():
    listener = _listener(turnaround_s=2, inactivity_timeout_s=16.5)
    connect = _connect(_source())
    _feed(listener, connect)
    assert listener.fsm.state == arq.SessionState.CONNECTED
    for _ in range(3):
        listener.send_beacon(wire.Beacon.build(0, "BOB"))

    deadline = 826112
    assert listener.fsm.next_deadline() == deadline / FS
    tx = _feed(listener, np.zeros(deadline + 32 - connect.size))
    assert not tx[789888 - connect.size:].any()
    assert listener.tx_pending >= 216832
    assert listener.fsm.state == arq.SessionState.LISTENING
    assert "link failed: peer inactivity" in listener.observe().events

    _feed(listener, np.r_[connect, np.zeros(8192)])
    assert listener.fsm.state == arq.SessionState.LISTENING
    assert sum(event.startswith("CONNECTED") for event in listener.observe().events) == 1


def _noisy_fast_control(*, reply=False):
    pcm = _connect(_source(), reply=reply)
    noise = np.random.default_rng(7).normal(0, 0.12, pcm.size)
    return (0.85 * pcm + noise).astype(np.float32)


def test_fast_connect_eof_with_one_sample_sync_error():
    pcm = _noisy_fast_control()
    batch = arq.LinkModem(arq.ArqConfig(callsign="BOB"))
    batch.fsm.on_host_listen(True)
    batch.on_air(analytic(pcm))
    assert batch.fsm.state == arq.SessionState.CONNECTED

    listener = _listener()
    _feed(listener, pcm, 137, eof=True)
    assert listener.fsm.state == batch.fsm.state


def test_fast_connect_eof_with_truncated_symbol_body():
    listener = _listener()
    pcm = _noisy_fast_control()
    _feed(listener, pcm[:-1024], 137, eof=True)
    assert listener.fsm.state == arq.SessionState.LISTENING


def test_validated_fast_reply_can_finish_its_guard_at_retry_deadline():
    caller = _caller()
    caller.fsm.on_host_connect("BOB")
    deadline = round(caller.fsm.next_deadline() * FS)
    reply = _noisy_fast_control(reply=True)
    _feed(caller, np.r_[np.zeros(deadline - reply.size), reply], 137)
    assert caller.tx_pending == 0
    assert not _feed(caller, np.zeros(32)).any()
    assert caller.fsm.state == arq.SessionState.CONNECTED
    assert caller.tx_pending == 0
    assert _tier_counts(caller)["floor"] == 0


@pytest.mark.parametrize("phase", range(32))
def test_one_way_beacon_finishes_at_last_short_block(phase):
    listener = _listener()
    pcm = np.r_[np.zeros(phase), _beacon(_source())]
    _feed(listener, pcm[:-73], 137)
    assert "BEACON ALICE" not in listener.observe().events
    assert listener.observe().rx_pending
    _feed(listener, pcm[-73:])
    listener.advance(0, eof=True)
    assert listener.observe().events.count("BEACON ALICE") == 1
    assert not listener.observe().rx_pending
    assert listener.tx_pending == 0
    assert listener.fsm.state == arq.SessionState.LISTENING


def test_pcm_phases_reject_unbalanced_counts_and_hide_batch_fifo():
    listener = _listener()
    pcm = _beacon(_source())
    with pytest.raises(ValueError):
        listener.receive_pcm(pcm)
    with pytest.raises(ValueError):
        listener.read_tx(1 << 20)
    size = listener._pcm_block_limit
    listener.read_tx(size)
    with pytest.raises(ValueError):
        listener.read_tx(1)
    with pytest.raises(ValueError):
        listener.receive_pcm(pcm)
    listener.receive_pcm(pcm[:size])
    with pytest.raises(ValueError):
        listener.receive_pcm(pcm[:size])
    with pytest.raises(ValueError):
        listener.advance(0)
    listener.advance(size)
    assert "BEACON ALICE" not in listener.observe().events
    assert not hasattr(listener, "outbox")
    assert not hasattr(listener, "on_air")


def test_host_enqueue_respects_an_already_read_interval():
    listener = _listener(turnaround_s=0)
    size = listener._pcm_block_limit
    np.testing.assert_array_equal(listener.read_tx(1), 0)
    listener.send_beacon(wire.Beacon.build(0, "ALICE"))
    listener.receive_pcm(np.zeros(1))
    listener.advance(1)
    source = _source()
    source.send_beacon(wire.Beacon.build(0, "ALICE"))
    beacon = levels.at_drive(source.outbox.pop().real)
    tx = _feed(listener, np.zeros(size - 1 + beacon.size), 137)
    np.testing.assert_array_equal(tx[:size - 1], 0)
    np.testing.assert_allclose(tx[size - 1:], beacon, atol=1e-7)
    assert listener.tx_pending == 0


def test_default_turnaround_holds_reply_for_12000_samples():
    source, listener = _source(), _listener()
    pcm = _connect(source)
    air = np.r_[pcm, np.zeros(12000 + 8192)]
    first = np.flatnonzero(_feed(listener, air))[0]
    assert first == len(pcm) + 12000


def test_nonzero_origin_connect_retry_exact_sample():
    modem = _caller()
    _feed(modem, np.zeros(249120))
    modem.fsm.on_host_connect("BOB")
    _feed(modem, np.zeros(140223))
    assert not modem.tx_pending
    _feed(modem, np.zeros(1))
    assert modem.tx_pending == 418560


def test_fractional_wait_cannot_fire_at_previous_frame():
    modem = _caller(ack_margin_s=1.5 + 0.25 / FS)
    modem.fsm.on_host_connect("BOB")
    assert modem.fsm.next_deadline() == 140225 / FS
    _feed(modem, np.zeros(140224))
    assert modem.tx_pending == 0
    _feed(modem, np.zeros(31))
    assert modem.tx_pending == 0
    _feed(modem, np.zeros(1))
    assert modem.tx_pending == HEADER_SAMPLES


def test_fractional_turnaround_rounds_up_to_the_next_frame():
    pcm = _connect(_source())
    listener = _listener(turnaround_s=12000.25 / FS)
    tx = _feed(listener, np.r_[pcm, np.zeros(12064)])
    assert np.flatnonzero(tx)[0] == len(pcm) + 12032


@pytest.mark.parametrize("block,reverse", ((480, False), (480, True), (137, False),
                                          (137, True), (13, False), (13, True)))
def test_bidirectional_oracle_records_ordered_control_kinds(monkeypatch, block, reverse):
    trace = []
    settings = dict(deflate=False)
    payload, reverse_payload = np.random.default_rng(7).bytes(800), b"return"

    def observe(base, events):
        class Endpoint(base):
            def _enqueue(self, wav, kinds):
                events.append((self.fsm.cfg.callsign, wav.size, kinds))
                return super()._enqueue(wav, kinds)
        return Endpoint

    monkeypatch.setattr(m3, "LinkModem", observe(arq.LinkModem, trace))
    batch = m3.run_pair(payload, None, np.inf, seed=7, cfg_kw=settings,
                        payload_b=reverse_payload)
    assert batch.ok
    assert any(kinds == (wire.ACK, wire.DATA) for _, _, kinds in trace)
    stream = []
    endpoint = observe(arq.StreamLinkModem, stream)
    a = endpoint(arq.ArqConfig(callsign="ALICE", **settings), session_id_factory=lambda: 1)
    b = endpoint(arq.ArqConfig(callsign="BOB", **settings))
    b.fsm.on_host_listen(True)
    b.fsm.on_host_data(reverse_payload)
    a.fsm.on_host_data(payload)
    a.fsm.on_host_connect("BOB")
    a.fsm.on_host_disconnect()
    for _ in range(round((batch.wall_s + 3) * FS / block)):
        _exchange(a, b, block, reverse)
        if all(m.fsm.state in (arq.SessionState.DISCONNECTED, arq.SessionState.LISTENING)
               and not m.tx_pending and not m.observe().rx_pending for m in (a, b)):
            break
    assert bytes(a.delivered) == batch.delivered_a
    assert bytes(b.delivered) == batch.delivered
    assert stream == trace
    piggybacks = [burst for modem in (a, b) for burst in modem.observe().bursts
                  if burst.kinds == (wire.ACK, wire.DATA)]
    assert piggybacks and all(burst.tier == "fast" and "/fast-ack" in burst.mode
                              for burst in piggybacks)


@pytest.mark.parametrize("reverse", (False, True))
def test_single_narrow_round_on_tiny_blocks(reverse):
    settings = dict(bandwidth_hz=500, advertise_gears=("narrow",), data_profile="narrow")
    a, b = _caller(**settings), _listener(turnaround_s=0, **settings)
    a.fsm.on_host_data(b"x")
    a.fsm.on_host_connect("BOB")
    a.fsm.on_host_disconnect()
    batch = m3.run_pair(b"x", None, np.inf, cfg_kw=dict(turnaround_s=0, **settings))
    for _ in range(round((batch.wall_s + 1) * FS / 13)):
        _exchange(a, b, 13, reverse)
        if all(not m.tx_pending and not m.observe().rx_pending for m in (a, b)) and (
                a.fsm.state, b.fsm.state) == batch.terminal_states:
            break
    assert batch.ok and bytes(b.delivered) == batch.delivered
    assert (a.fsm.state, b.fsm.state) == batch.terminal_states
    assert abs(max(a._tx_emitted_until, b._tx_emitted_until) - round(batch.wall_s * FS)) < 128


def test_receive_wins_tie_at_connect_retry_sample():
    caller = _caller()
    caller.fsm.on_host_connect("BOB")
    deadline = round(caller.fsm.next_deadline() * FS)
    reply = _connect(_source(), reply=True)
    _feed(caller, np.r_[np.zeros(deadline - reply.size), reply], deadline)
    assert caller.fsm.state == arq.SessionState.CONNECTED
    assert _tier_counts(caller) == {"fast": 1, "floor": 0}


@pytest.mark.parametrize("fast_header", (False, True))
def test_datagram_body_length_delimits_adjacent_beacon(fast_header):
    source, listener = _source(), _listener(turnaround_s=0)
    payload = b"datagram body"
    source.send_datagram(payload, fast_header=fast_header)
    datagram = GAIN * source.outbox.pop().real
    pcm = np.r_[datagram, _beacon(source)]
    _feed(listener, pcm, 137)
    listener.advance(0, eof=True)
    assert listener.datagrams == [payload]
    assert listener.observe().events.count("BEACON ALICE") == 1
    assert not listener.observe().rx_pending


def test_receive_buffer_releases_capacity_after_long_body():
    source, listener = _source(500), _listener(bandwidth_hz=500)
    payload = np.random.default_rng(71).bytes(960)
    source.send_datagram(payload, "narrow")
    pcm = (GAIN * source.outbox.pop().real).astype(np.float32)
    _feed(listener, pcm[:-32], 1 << 20)
    assert listener._rx.buffer_capacity >= len(pcm)
    _feed(listener, pcm[-32:])
    assert listener.datagrams == [payload]
    assert not listener.observe().rx_pending
    assert listener._rx.buffer_capacity <= 2 * HEADER_SAMPLES


@pytest.mark.parametrize("missing", (0, GUARD_TAIL + 64))
def test_eof_requires_complete_datagram_payload(missing):
    source, listener = _source(500), _listener(bandwidth_hz=500)
    payload = b"finite"
    source.send_datagram(payload, "narrow")
    pcm = np.r_[np.zeros(17), GAIN * source.outbox.pop().real]
    _feed(listener, pcm[:len(pcm) - missing], 137, eof=True)
    assert listener.datagrams == ([] if missing else [payload])
    assert not listener.observe().rx_pending


def test_inconsistent_datagram_releases_receiver_for_following_beacon():
    source, listener = _source(500), _listener(bandwidth_hz=500)
    header = wire.DatagramHeader(wire.GEAR_ID["narrow"], 422, 2, 1, bytes(8))
    bad = GAIN * source.floor.transmit(header.pack()).real
    _feed(listener, np.r_[bad, _beacon(source)], 137)
    listener.advance(0, eof=True)
    assert not listener.datagrams
    assert listener.observe().events.count("BEACON ALICE") == 1


@pytest.mark.parametrize("kind", ("connect", "beacon"))
def test_late_floor_markers_recover_faded_header_on_matched_pcm(kind):
    source = _source(500)
    batch = arq.LinkModem(arq.ArqConfig(callsign="BOB", bandwidth_hz=500))
    batch.fsm.on_host_listen(True)
    stream = _listener(bandwidth_hz=500)
    if kind == "connect":
        source.send_control(wire.Control.connect(1, 18, "ALICE", destination="BOB"))
        pcm = GAIN * source.outbox.pop().real
        fade = [(0, GUARD_HEAD + 65 * SYM)]
    else:
        pcm = _beacon(source)
        markers = _plan(8 * wire.CONNECTIONLESS_BYTES)[0][::len(COSTAS)]
        fade = [(GUARD_HEAD + at * SYM, GUARD_HEAD + (at + len(COSTAS)) * SYM)
                for at in markers[:2]]
    rng = np.random.default_rng(8)
    for lo, hi in fade:
        pcm[lo:hi] = rng.normal(0, 0.02, hi - lo)
    pcm = pcm.astype(np.float32)
    batch.on_air(analytic(pcm))
    _feed(stream, pcm, 137)
    stream.advance(0, eof=True)
    assert batch.fsm.state == stream.fsm.state
    assert tuple(batch.events) == stream.observe().events
    if kind == "connect":
        assert stream.fsm.state == arq.SessionState.CONNECTED
    else:
        assert "BEACON ALICE" in stream.observe().events


def test_batch_outbox_remains_assignable():
    modem = _source()
    _beacon(modem)
    fifo = []
    modem.outbox = fifo
    modem.send_beacon(wire.Beacon.build(0, "ALICE"))
    assert modem.outbox is fifo
    assert len(fifo) == 1


def test_large_capture_never_retries_data_before_first_transmission():
    transmissions = []

    class Caller(arq.StreamLinkModem):
        def _enqueue(self, wav, kinds):
            duration = super()._enqueue(wav, kinds)
            if wire.DATA in kinds:
                transmissions.append((self._last_enqueue[1], wav.size, self._tx_emitted_until))
            return duration

    modem = Caller(arq.ArqConfig(callsign="ALICE", turnaround_s=0, deflate=False),
                   session_id_factory=lambda: 1)
    modem.fsm.on_host_data(b"x")
    modem.fsm.on_host_connect("BOB")
    source = _source()
    reply = _connect(source, reply=True, capabilities=source.fsm._my_capabilities())
    _feed(modem, np.zeros(34112), 34112)
    _feed(modem, np.r_[reply, np.zeros((1 << 20) - reply.size)], 1 << 20)
    first, retry = transmissions
    assert retry[2] == first[0] + first[1]
    assert retry[0] >= retry[2] and modem.fsm.stats["timeouts"] == 1
