# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from collections import Counter, deque

import numpy as np
import pytest
from scipy.fft import fft, ifft

from hfmodem.core import levels
from hfmodem.sabir.arq import ArqConfig, LinkModem, SessionState, StreamLinkModem, wire
from hfmodem.sabir.floor.mfsk import COSTAS, SYM, _plan
from hfmodem.sabir.phy.modem import FS, GUARD_HEAD, analytic
from hfmodem.sabir.sim import m3
from hfmodem.sabir.sim.watterson import Watterson

from .test_stream_regressions import _feed

SEED = 7
PAYLOAD = b"Sabir channel"
# The level the channel delivers to the receiver; the stream keys at the station drive.
GAIN = 0.125 * np.sqrt(2)
TERMINAL = (SessionState.DISCONNECTED, SessionState.LISTENING)


def _multipath(pcm, t):
    delay = 72
    result = 0.85 * pcm
    result[delay:] += (0.43 + 0.29j) * pcm[:-delay]
    return result


def _beacon_with_markers(survivors):
    src = LinkModem(ArqConfig(callsign="ALICE"))
    src.send_beacon(wire.Beacon.build(0, "ALICE"))
    wav = src.outbox.pop()
    faded = wav.copy()
    positions, _, _ = _plan(8 * wire.CONNECTIONLESS_BYTES)
    for i, pos in enumerate(positions[::len(COSTAS)]):
        if i not in survivors:
            start = GUARD_HEAD + pos * SYM
            faded[start:start + len(COSTAS) * SYM] = 0
    return wav, faded


def _beacon_events(pcm, *, live=False):
    cfg = ArqConfig(callsign="BOB")
    batch, stream = LinkModem(cfg), StreamLinkModem(cfg)
    batch.on_air(analytic(pcm))
    _feed(stream, pcm, 137, eof=not live)
    if live:
        _feed(stream, np.zeros(16384, dtype=np.float32))
    return Counter(batch.events), Counter(stream.observe().events)


@pytest.mark.parametrize("survivors", [(0,), (1,), (4,), (2, 4), tuple(range(5))])
def test_stream_recovers_batch_beacon_with_missing_floor_markers(survivors):
    _, faded = _beacon_with_markers(survivors)
    batch, stream = _beacon_events((GAIN * faded.real).astype(np.float32), live=True)
    assert batch == {"BEACON ALICE": 1}
    assert batch <= stream


def _matched_pcm(affected, snr, rng, reference, add_noise):
    noise = add_noise(affected, snr, rng, reference=reference) - affected
    spectrum = fft(noise)
    spectrum[(len(spectrum) + 1) // 2:] = 0
    return ((affected + ifft(spectrum)).real * GAIN).astype(np.float32)


@pytest.mark.parametrize("surviving_marker", (0, 1, 4))
@pytest.mark.parametrize("model", ("awgn", "fading", "multipath"))
@pytest.mark.parametrize("snr2500", (0, 10, 20))
def test_stream_floor_acquisition_contains_batch_across_channels(surviving_marker, model, snr2500):
    wav, faded = _beacon_with_markers((surviving_marker,))
    rng = np.random.default_rng(SEED)
    if model == "fading":
        faded = Watterson("moderate", FS, rng)(faded)
    elif model == "multipath":
        faded = _multipath(faded, 0)
    snr = snr2500 - 10 * np.log10(3000 / 2500)
    pcm = _matched_pcm(faded, snr, rng, wav, m3.add_noise_snr3k)
    batch, stream = _beacon_events(pcm)
    assert batch <= stream


def _observed(base, trace):
    class Endpoint(base):
        def _enqueue(self, wav, kinds):
            bootstrap = kinds[0] in (wire.CONNECT, wire.CONNECT_ACK)
            fast = self.fsm.bootstrap_fast if bootstrap else self.fsm.ctrl_fast
            trace.append((self.fsm.cfg.callsign, kinds, fast, wav.size))
            return super()._enqueue(wav, kinds)

    return Endpoint


class _PcmReplay:
    def __init__(self, bursts, trace, budget, idle_std):
        self._bursts = deque(zip(trace, bursts, strict=True))
        self._idle = [np.random.default_rng([SEED, d]).normal(0, idle_std, budget)
                      .astype(np.float32) for d in range(2)]
        self._active = [None, None]
        self._offsets = [0, 0]

    def receive(self, direction, tx, sent, at):
        idle = self._idle[direction][at:at + tx.size]
        if not sent:
            assert self._active[direction] is None
            return idle
        if self._active[direction] is None:
            assert self._bursts, "stream sent a burst beyond the matched batch trace"
            (sender, _, _, size), (reference, impaired) = self._bursts.popleft()
            assert sender == ("ALICE", "BOB")[direction]
            assert reference.size == impaired.size == size
            self._active[direction] = (reference, impaired, np.empty_like(reference))
        reference, impaired, actual = self._active[direction]
        lo = self._offsets[direction]
        hi = lo + sent
        assert hi <= reference.size
        actual[lo:hi] = tx[:sent]
        if hi == reference.size:
            np.testing.assert_array_equal(actual, reference)
            self._active[direction] = None
            self._offsets[direction] = 0
        else:
            self._offsets[direction] = hi
        if sent == tx.size:
            return impaired[lo:hi]
        return np.concatenate((impaired[lo:hi], idle[sent:]))

    def assert_done(self):
        assert not self._bursts and self._active == [None, None]


@pytest.mark.parametrize("bandwidth", (2750, 500))
@pytest.mark.parametrize("model", ("awgn", "fading", "multipath"))
@pytest.mark.parametrize("snr2500", (0, 10, 20))
def test_stream_noise_grid_matches_run_pair(monkeypatch, bandwidth, model, snr2500, record_property):
    snr = snr2500 - 10 * np.log10(3000 / 2500)
    profile = "moderate" if model == "fading" else None
    transform = _multipath if model == "multipath" else None
    cfg = dict(bandwidth_hz=bandwidth, deflate=False)
    if bandwidth == 500:
        cfg.update(advertise_gears=("narrow",), data_profile="narrow")

    params = dict(seed=SEED, cfg_kw=cfg, channel_transform=transform, max_exchanges=32)
    stock_trace, matched_trace, stream_trace, bursts = [], [], [], []
    monkeypatch.setattr(m3, "LinkModem", _observed(LinkModem, stock_trace))
    stock = m3.run_pair(PAYLOAD, profile, snr, **params)
    add_noise = m3.add_noise_snr3k

    def matched_input(affected, snr_db, rng, *, reference):
        pcm = _matched_pcm(affected, snr_db, rng, reference, add_noise)
        bursts.append((levels.at_drive(reference.real), pcm))
        return analytic(pcm)

    monkeypatch.setattr(m3, "LinkModem", _observed(LinkModem, matched_trace))
    monkeypatch.setattr(m3, "add_noise_snr3k", matched_input)
    matched = m3.run_pair(PAYLOAD, profile, snr, **params)
    assert stock.ok and matched.ok

    source = _observed(StreamLinkModem, stream_trace)
    session_rng = np.random.default_rng([SEED, 0x53414249])
    a = source(ArqConfig(callsign="ALICE", **cfg),
               session_id_factory=lambda: int.from_bytes(session_rng.bytes(8), "big") or 1)
    b = source(ArqConfig(callsign="BOB", **cfg))
    b.fsm.on_host_listen(True)
    a.fsm.on_host_data(PAYLOAD)
    a.fsm.on_host_connect("BOB")
    a.fsm.on_host_disconnect()
    idle_std = 0.125 * np.sqrt(FS / (6000 * 10 ** (snr / 10)))
    budget = int((matched.wall_s + 2) * FS)
    replay = _PcmReplay(bursts, matched_trace, budget, idle_std)

    at = 0
    while at < budget:
        count = min(a._pcm_block_limit, budget - at)
        a_pending, b_pending = a.tx_pending, b.tx_pending
        a_tx, b_tx = a.read_tx(count), b.read_tx(count)
        b.receive_pcm(replay.receive(0, a_tx, a_pending - a.tx_pending, at))
        a.receive_pcm(replay.receive(1, b_tx, b_pending - b.tx_pending, at))
        a.advance(count)
        b.advance(count)
        at += count
        if (a.fsm.state, b.fsm.state) == TERMINAL and all(
                not m.tx_pending and not m.observe().rx_pending for m in (a, b)):
            break

    replay.assert_done()
    assert (a.fsm.state, b.fsm.state) == matched.terminal_states == TERMINAL
    assert not any(m.observe().rx_pending or m.tx_pending for m in (a, b))
    assert (bytes(b.delivered), bytes(a.delivered)) == (matched.delivered, matched.delivered_a)
    assert stream_trace == matched_trace
    for endpoint, stats in ((a, matched.stats_a), (b, matched.stats_b)):
        assert [endpoint.fsm.stats[k] for k in ("timeouts", "rounds", "rebuilds")] == [
            stats[k] for k in ("timeouts", "rounds", "rebuilds")]
        assert [s["round"] for s in endpoint.fsm.stats["sends"]] == [s["round"] for s in stats["sends"]]

    wall = max(a._tx_emitted_until, b._tx_emitted_until) / FS + a.fsm.cfg.turnaround_s
    assert abs(wall - matched.wall_s) <= 0.025
    for name, value in (
        ("stock_seconds", stock.wall_s), ("matched_seconds", matched.wall_s), ("stream_seconds", wall),
        ("delta_seconds", wall - matched.wall_s), ("stock_bursts", len(stock_trace)),
        ("matched_bursts", len(matched_trace)), ("matched_timeouts", matched.stats_a["timeouts"]),
        ("matched_rounds", matched.stats_a["rounds"]), ("stock_timeouts", stock.stats_a["timeouts"]),
        ("stock_bps", stock.throughput_bps), ("matched_bps", matched.throughput_bps),
        ("stream_bps", 8 * len(b.delivered) / wall),
    ):
        record_property(name, value)
