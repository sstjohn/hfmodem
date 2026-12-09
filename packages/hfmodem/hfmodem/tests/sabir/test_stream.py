# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Compare the sample-clocked endpoint with batch Sabir on an ideal path."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from hfmodem.core import levels
from hfmodem.sabir import arq
from hfmodem.sabir.arq import ArqConfig, LinkModem, SessionState, wire
from hfmodem.sabir.arq.fsm import DISC_LOCAL, DISC_REMOTE
from hfmodem.sabir.phy.modem import FS
from hfmodem.sabir.sim import m3

QUIET = (SessionState.DISCONNECTED, SessionState.LISTENING)
SEED = 7


def _read_interval(modem, pcm):
    tx = modem.read_tx(len(pcm))
    modem.receive_pcm(pcm)
    modem.advance(len(pcm))
    return tx


def _observed(base, bursts):
    class Endpoint(base):
        def _enqueue(self, wav, kinds):
            bursts.append((self.fsm.cfg.callsign, wav.size, kinds))
            return super()._enqueue(wav, kinds)

    return Endpoint


def _stepped(endpoint, cfg, payload, block, reverse, budget_s):
    rng = np.random.default_rng([SEED, 0x53414249])
    a = endpoint(ArqConfig(callsign="ALICE", **cfg),
                 session_id_factory=lambda: int.from_bytes(rng.bytes(8), "big") or 1)
    b = endpoint(ArqConfig(callsign="BOB", **cfg))
    b.fsm.on_host_listen(True)
    a.fsm.on_host_data(payload)
    a.fsm.on_host_connect("BOB")
    a.fsm.on_host_disconnect()
    for now in range(block, round(budget_s * FS) + block, block):
        if reverse:
            b.exchange(a, block)
        else:
            a.exchange(b, block)
        if all(m.fsm.state in QUIET and not m.tx_pending and not m.observe().rx_pending for m in (a, b)):
            return a, b, now
    pytest.fail(f"stream stalled at {now / FS:.3f}s after delivering {len(b.delivered)} bytes")


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("block", (480, 137))
@pytest.mark.parametrize("bandwidth, size", [(2750, 8192), (500, 512)])
def test_stream_self_pair_matches_run_pair(monkeypatch, record_property, bandwidth, size,
                                          block, reverse):
    payload = np.random.default_rng(SEED).bytes(size)
    cfg = dict(bandwidth_hz=bandwidth, turnaround_s=0, deflate=False)
    if bandwidth == 500:
        cfg.update(advertise_gears=("narrow",), data_profile="narrow", id_interval_s=120)

    batch_bursts = []
    monkeypatch.setattr(m3, "LinkModem", _observed(LinkModem, batch_bursts))
    batch = m3.run_pair(payload, None, np.inf, seed=SEED, cfg_kw=cfg)
    assert batch.ok
    assert batch.timing["turnaround_s"] == batch.timing["timer_idle_s"] == 0
    if bandwidth == 500:
        assert batch.stats_a["ids"] and batch.stats_b["ids"]

    bursts = []
    endpoint = _observed(arq.StreamLinkModem, bursts)
    budget = batch.wall_s + 0.17 * (len(batch_bursts) + 1)
    a, b, now = _stepped(endpoint, cfg, payload, block, reverse, budget)
    assert bytes(a.delivered) == batch.delivered_a
    assert bytes(b.delivered) == batch.delivered == payload
    assert (a.fsm.state, b.fsm.state) == batch.terminal_states
    assert bursts == batch_bursts
    assert (a.fsm.stats["timeouts"], b.fsm.stats["timeouts"]) == (0, 0)
    air_end = max(a._tx_emitted_until, b._tx_emitted_until)
    assert abs(air_end - round(batch.wall_s * FS)) <= 128
    assert now - air_end <= block + 128
    record_property("batch_seconds", batch.wall_s)
    record_property("burst_count", len(bursts))
    record_property("stream_seconds", now / FS)
    record_property("stream_air_end_samples", air_end)


def test_stream_drains_tx_in_order_and_pads_with_silence():
    cfg = ArqConfig(callsign="ALICE", turnaround_s=0)
    modem = arq.StreamLinkModem(cfg)
    modem.send_beacon(wire.Beacon.build(0, "ALICE"))
    modem.send_beacon(wire.Beacon.build(0, "BOB"))
    batch = LinkModem(ArqConfig(callsign="ALICE", turnaround_s=0))
    batch.send_beacon(wire.Beacon.build(0, "ALICE"))
    batch.send_beacon(wire.Beacon.build(0, "BOB"))
    expected = np.concatenate([levels.at_drive(wav.real) for wav in batch.outbox])
    assert modem.tx_pending == expected.size
    assert modem.read_tx(0).size == 0
    first = modem.read_tx(13)
    assert modem.tx_pending == expected.size - 13
    modem.receive_pcm(np.zeros(13))
    modem.advance(13)
    tx = np.empty(expected.size + 137, dtype=np.float32)
    tx[:13] = first
    at = 13
    while at < tx.size:
        count = min(modem._pcm_block_limit, tx.size - at)
        tx[at:at + count] = _read_interval(modem, np.zeros(count))
        at += count
    assert first.dtype == np.float32
    np.testing.assert_allclose(tx[:expected.size], expected, atol=1e-7)
    np.testing.assert_array_equal(tx[expected.size:], 0)
    assert modem.tx_pending == 0


def test_stream_sample_clock_fires_connect_retry_at_deadline():
    modem = arq.StreamLinkModem(ArqConfig(callsign="ALICE", turnaround_s=0),
                            session_id_factory=lambda: 1)
    modem.fsm.on_host_connect("BOB")
    tx_count = modem.tx_pending
    assert tx_count > 0
    deadline = modem.fsm.next_deadline()
    deadline_sample = round(deadline * FS)
    at = 0
    while at < deadline_sample - 1:
        count = min(modem._pcm_block_limit, deadline_sample - 1 - at)
        _read_interval(modem, np.zeros(count))
        at += count
    assert modem.tx_pending == 0
    modem.read_tx(1)
    modem.receive_pcm(np.zeros(1))
    modem.advance(1)
    assert modem.tx_pending > tx_count
    assert modem.fsm.session == 1


def test_stream_observation_and_channel_callback():
    a = arq.StreamLinkModem(ArqConfig(callsign="ALICE", turnaround_s=0, deflate=False),
                            session_id_factory=lambda: 1)
    b = arq.StreamLinkModem(ArqConfig(callsign="BOB", turnaround_s=0, deflate=False))
    b.fsm.on_host_listen(True)
    initial = a.observe()
    assert isinstance(initial, arq.StreamObservation)
    assert (initial.sample, initial.next_deadline, initial.disconnect_reason) == (0, None, None)
    assert initial.host_pending == initial.arq_pending == 0
    assert initial.bursts == initial.controls == initial.events == ()
    for name in ("pcm_block_limit", "rx_pending", "ctrl_sends", "events"):
        assert not hasattr(a, name)

    a.fsm.on_host_data(b"queued")
    a.fsm.on_host_connect("BOB")
    connecting = a.observe()
    assert connecting.sample == 0 and connecting.next_deadline == 140224
    assert (connecting.host_pending, connecting.arq_pending) == (6, 0)
    assert connecting.bursts == (arq.KeyedBurst(0, 0, 34112, (wire.CONNECT,),
                                                "fast", "control/fast"),)
    connect, = connecting.controls
    assert isinstance(connect, arq.ControlFrameEvent)
    assert (connect.direction, connect.sample, connect.tier) == ("tx", 0, "fast")
    assert connect.frame == wire.Control.connect(1, connect.frame.capability_word, "ALICE",
                                                 destination="BOB")
    for obj, attr in ((connecting, "sample"), (connecting.bursts[0], "tier"),
                      (connect, "direction"), (connect.frame, "session")):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, attr, 99)

    end = 0

    def channel(at, local, peer):
        nonlocal end
        assert at == end and local.shape == peer.shape
        assert local.dtype == peer.dtype == np.float32
        end += local.size
        return peer, local

    a.exchange(b, 68224, channel=channel)
    assert end == 68224
    active = a.observe(burst_offset=1, control_offset=1)
    assert (active.sample, active.state, active.peer) == (end, SessionState.CONNECTED, "BOB")
    assert (active.host_pending, active.arq_pending) == (0, 6)
    assert active.next_deadline > end
    assert [(c.direction, c.frame.type) for c in active.controls] == [
        ("rx", wire.CONNECT_ACK), ("tx", wire.DATA)]
    assert active.bursts[0].mode.startswith("data/") and active.bursts[0].tier == "floor"
    assert connecting.host_pending == 6 and len(connecting.bursts) == 1
    assert b.observe().controls[0].frame == connect.frame
    assert b.observe().controls[0].sample == 34112

    a.fsm.on_host_disconnect()
    a.exchange(b, 35 * FS)
    assert bytes(b.delivered) == b"queued"
    closed = a.observe(burst_offset=1, control_offset=1, event_offset=len(active.events))
    assert closed.state == SessionState.DISCONNECTED and closed.disconnect_reason == DISC_LOCAL
    assert b.observe().disconnect_reason == DISC_REMOTE
    assert closed.next_deadline is None and closed.host_pending == closed.arq_pending == 0
    assert "DISCONNECTED" in closed.events
    assert a.observe().events == active.events + closed.events


def test_stream_decodes_contiguous_caps_offer():
    trace = []
    a = _observed(arq.StreamLinkModem, trace)(ArqConfig(callsign="ALICE", turnaround_s=0))
    b = arq.StreamLinkModem(ArqConfig(callsign="BOB", turnaround_s=0))
    b.fsm.on_host_listen(True)
    a.send_control(wire.Control.connect(123, 0, "ALICE", destination="BOB", xh=1))
    a.send_control(wire.Caps.build(123, wire.pack_tlvs([(0x40, b"optional")]), 1, 0))
    a.send_beacon(wire.Beacon.build(0, "ALICE"))
    assert [kinds for _, _, kinds in trace] == [(wire.CONNECT, wire.CAPS),
                                               (wire.BEACON_PRESENCE,)]
    assert a.observe().bursts[0].mode == "control/floor+caps"
    a.exchange(b, a.tx_pending)
    assert b.fsm.state == SessionState.CONNECTED
    assert "BEACON ALICE" in b.observe().events


def test_floor_id_before_ack_does_not_trigger_a_retry(monkeypatch):
    trace = []
    cfg = dict(bandwidth_hz=500, turnaround_s=0, deflate=False, id_interval_s=12,
               advertise_gears=("narrow",), data_profile="narrow")
    monkeypatch.setattr(m3, "LinkModem", _observed(LinkModem, trace))
    batch = m3.run_pair(b"floor", None, np.inf, seed=SEED, cfg_kw=cfg)
    assert batch.ok
    b_kinds = [kinds for call, _, kinds in trace if call == "BOB"]
    assert (wire.ID,) in b_kinds and b_kinds[b_kinds.index((wire.ID,)) + 1] == (wire.ACK,)

    actual = []
    a, b, _ = _stepped(_observed(arq.StreamLinkModem, actual), cfg, b"floor", 480, False,
                       batch.wall_s + 1)
    assert (a.fsm.stats["timeouts"], b.fsm.stats["timeouts"]) == (0, 0)
    assert actual == trace
