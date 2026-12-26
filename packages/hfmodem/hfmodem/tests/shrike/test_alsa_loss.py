# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""ALSA steps reconstructed from capture journals and independent packet positions."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair
from hfmodem.tests.core.test_rates import _jitter
from hfmodem.tests.shrike.test_capture_gap_loss_1201 import grid, live_for_host
from hfmodem.tests.shrike.test_clockfit import BLOCK, FS

RETURNING = [(25059840, 73), (25122048, 67), (25167360, 68), (25300992, 79),
             (25301760, 64), (25421568, 83), (25968384, 99)]
SHORT_PACKETS = [25061536, 25181552, 25241576, 25361568, 25481632, 25541543,
                 25601542, 25661543, 25721542, 25781543, 25841590, 25901591,
                 26021680, 26081563, 26141552, 26201707, 26261648, 26321707]
MIXED = [(159483136, 74), (159686656, 67), (159879424, 65), (160024576, 67),
         (160358144, 80), (160556800, 71), (160561152, 82)]
LONG_PACKETS = [159279119, 159346399, 161159901]
HOLE = (160962816, 921)
PCM = np.zeros(BLOCK, np.float32)


def deliver(live, rise):
    at = live.samples
    now = at / FS
    live._block(at, 0, ((at + rise) / FS, now, now + .02), now, PCM, None)
    live._q.get_nowait()


def key(live, at, edges):
    burst = onair._Burst(at, at - 960, at, 128, .04, edges.append)
    live._tx_done.set()
    live._key(burst)
    assert burst.played and burst.first == at


def test_every_slot_keys_on_an_unmoved_grid_for_ten_minutes(monkeypatch):
    live, _ = live_for_host(monkeypatch, 'ALSA')
    live._sleep_until = lambda deadline: None
    raster, edges = grid(), []
    evidence = onair._CycleEvidence(live, None, raster, None)
    try:
        slot = 1
        while live.samples < 600 * FS:
            deliver(live, _jitter(live.samples // BLOCK))
            if live.samples >= 60000 * slot:
                assert not evidence.input_loss('pre-key')
                key(live, raster.boundary(slot), edges)
                slot += 1
        assert edges == [True, False] * 480
        assert raster.anchor == raster.tx_skew == 0
        assert onair._loss_epoch(live) == (0, 0)
        assert not live._fits and not live.air_at and not live.lost_at
    finally:
        live.close()


@pytest.mark.parametrize('steps,packets,period,holes', [
    (RETURNING, SHORT_PACKETS, 60000, []), (MIXED, LONG_PACKETS, 67200, [HOLE])],
    ids=['returning', 'mixed'])
def test_packet_raster_and_reconstructed_steps(monkeypatch, steps, packets, period, holes):
    live, _ = live_for_host(monkeypatch, 'ALSA')
    raster = grid()
    raster.slot_n = period
    evidence = onair._CycleEvidence(live, None, raster, None)
    live.samples = min(steps[0][0], packets[0]) // BLOCK * BLOCK - 4 * BLOCK
    try:
        while live.samples <= packets[-1]:
            at = live.samples
            rise = sum(n for edge, n in steps if edge <= at < edge + 3 * BLOCK)
            rise += sum(n for edge, n in holes if edge <= at)
            # Preserve the logged increments exactly at the edges.
            quiet = all(at not in (edge - BLOCK, edge) for edge, _ in steps + holes)
            deliver(live, rise + (at // BLOCK % 6 if quiet else 0))
            if live.lost > evidence.lost:
                assert evidence.input_loss('capture')
        assert [(at, n) for at, n, _ in live.lost_at] == live.air_at
        assert [at for at, _ in live.air_at] == [at for at, _ in holes]
        assert not evidence.input_loss('already read')
        # The size is read against stamps that vary by up to five samples.
        assert live.lost == live.air_lost == -raster.anchor
        assert abs(live.lost - sum(n for _, n in holes)) <= (5 if holes else 0)
        if holes:
            assert raster._p3_loss_after == HOLE[0]
            assert 27 * period - (packets[-1] - packets[1]) == 898
        for packet in packets:
            phase = packet - packets[0] + sum(n for at, n in live.air_at if at <= packet)
            assert abs(phase - round(phase / period) * period) <= 180
    finally:
        live.close()


@pytest.mark.parametrize('steps,packets,stop', [
    (RETURNING, SHORT_PACKETS, SHORT_PACKETS[-1]),
    (MIXED + [HOLE], LONG_PACKETS, HOLE[0]),
], ids=['returning', 'before-hole'])
@pytest.mark.parametrize('alsa', [False, True])
def test_adc_clock_rejects_returning_journal_steps(alsa, steps, packets, stop):
    from hfmodem.core.rates import AlsaLoss
    from hfmodem.core.recording import AdcClock
    clock = AdcClock(FS)
    if alsa:
        clock.alsa_loss = AlsaLoss(BLOCK, FS)
    start = min(steps[0][0], packets[0]) // BLOCK * BLOCK - 4 * BLOCK
    for at in range(start, stop, BLOCK):
        rise = sum(n for edge, n in steps if edge <= at < edge + 3 * BLOCK)
        if all(at not in (edge - BLOCK, edge) for edge, _ in steps):
            rise += at // BLOCK % 6
        clock.push_adc(PCM, SimpleNamespace(inputBufferAdcTime=(at + rise) / FS))
        assert clock.position == at - start + BLOCK
    assert 'uncertain' not in clock.timing()


@pytest.mark.parametrize('steps', [(64,), (100,), (921,), (100, 100, 100)])
def test_pending_at_key_then_each_loss_moves_the_grid_once(monkeypatch, steps):
    live, _ = live_for_host(monkeypatch, 'ALSA')
    live._sleep_until = lambda deadline: None
    raster, edges = grid(), []
    evidence = onair._CycleEvidence(live, None, raster, None)
    tx = SimpleNamespace(live=live, raster=raster, sessrx=None, _cycle_evidence=evidence)
    try:
        total, holes = 0, []
        for n in steps:
            holes.append((live.samples, n))
            total += n
            deliver(live, total)
        assert live.pending_loss == total
        assert onair._loss_epoch(live) == (0, 0)
        blocked = total > 240
        assert onair.RadioTx._observe_input_loss(tx, 'pre-key') == blocked
        if blocked:
            with pytest.raises(onair._MissedTxSlot, match='pending capture loss'):
                key(live, 60000, edges)
            assert not edges
        else:
            key(live, 60000, edges)
            assert edges == [True, False]
        assert raster.anchor == 0
        for _ in range(187):
            deliver(live, total)
        assert not live.pending_loss and live.air_at == holes
        assert evidence.input_loss('confirmed') and not evidence.input_loss('again')
        assert raster.anchor == -total and raster.tx_skew == 0
        assert onair._loss_epoch(live) == (total, 0)
    finally:
        live.close()


def test_pending_sum_falls_back_inside_key_tolerance(monkeypatch):
    live, _ = live_for_host(monkeypatch, 'ALSA')
    live._sleep_until = lambda deadline: None
    raster, edges = grid(), []
    evidence = onair._CycleEvidence(live, None, raster, None)
    try:
        for rise in (80, 160, 241):
            deliver(live, rise)
        assert live.pending_loss == 241
        with pytest.raises(onair._MissedTxSlot, match='pending capture loss'):
            key(live, 60000, edges)
        assert not edges
        deliver(live, 160)
        assert live.pending_loss == 160
        key(live, 120000, edges)
        assert edges == [True, False]
        for _ in range(188):
            deliver(live, 0)
        assert not live.pending_loss and not evidence.input_loss('capture')
        assert raster.anchor == raster.tx_skew == 0
        assert not live.lost_at and not live.air_at
    finally:
        live.close()


def test_recording_gaps_and_fit_follow_the_original_block(monkeypatch, tmp_path):
    from hfmodem.tests.shrike.test_capture_callback_realtime_1201 import _Card
    monkeypatch.setenv('HFMODEM_RECORDING', 'everything')
    monkeypatch.setitem(sys.modules, 'sounddevice', SimpleNamespace(Stream=_Card))
    monkeypatch.setattr(onair, 'host_api_name', lambda stream: 'ALSA')
    live = onair._LiveInput('fake', 'fake', record=tmp_path / 'stream.wav')
    try:
        for i in range(1, 650):
            rise = 921 if i >= 360 else 0
            deliver(live, rise + (99 if 10 <= i < 130 else 48 if i % 6 == 3 else 0))
            if i == 400:
                assert live.positions() == {'card': live.samples, 'dac': live.samples}
        at = 360 * BLOCK
        assert live.positions() == {'card': live.samples + 921, 'dac': live.samples}
        assert live._rx_lane.gaps == [[at, at + 921]]
        assert live._fits[0][-1][1] < at <= live._fit[0][1] < at + 24000
        assert live.air_at == [(at, 921)]
    finally:
        live.close()


@pytest.mark.parametrize('pending', [100, 240, 241, 921])
def test_station_rechecks_pending_loss_after_arming(pending):
    from hfmodem.tests.shrike.test_station_io import port
    live, station = port()
    try:
        card = station.audio
        card.before_wait = lambda: setattr(card, 'pending_loss', pending)
        packet = np.full(100, .2, np.float32)
        if pending > 240:
            with pytest.raises(onair._MissedTxSlot, match='pending capture loss'):
                live.transmit(packet, at=2000)
            assert not card.sent and not station.rig.edges and card.cancelled == 1
        else:
            assert live.transmit(packet, at=2000) == (2000, 2100)
            assert station.rig.edges == [True, False]
    finally:
        live.close()
        station.arbiter.close()
