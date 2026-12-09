# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Delivered air discarded by the carry cap must appear in loss accounting.

The sample-clock bench uses no devices. Stall tests retain trunk's receive
work and cadence; only the reported discarded-air totals change.
"""
from functools import partial
from types import SimpleNamespace

import pytest

from hfmodem.shrike import onair
from hfmodem.tests.shrike.onair_support import _Bench
from hfmodem.tests.shrike.test_grid import _session


@pytest.mark.parametrize('backlog_ms', [256, 398, 526])
def test_skipping_counts_only_the_requested_unread_air(backlog_ms):
    live = _Bench(seconds=10)
    live.now = round(backlog_ms / 1000 * onair.FS)
    live.air_lost = 0
    rx = SimpleNamespace(skipped=0.)
    rx.skip = lambda seconds: setattr(rx, 'skipped', rx.skipped + seconds)
    before = live.samples
    anchor = 2710
    grid = onair._MasterGrid(anchor, 60000, 8880, packet_n=46080,
                             cs_n=5760, d_max_n=6240)
    skipped = round(.020 * onair.FS)
    onair._skip_receive_audio(live, rx, skipped)
    assert live.pos == skipped
    assert onair._capture_backlog(live) == before - skipped
    assert onair._air_lost(live) == skipped
    assert live.lost == 0                 # no driver loss / grid correction
    assert rx.skipped == skipped / onair.FS
    assert grid.anchor == anchor
    assert onair._loss_epoch(live) == (0, 0)
    assert not hasattr(rx, '_p3_presence_gaps')


def test_a_skip_preserves_trunks_unclamped_read_request():
    live = _Bench(seconds=10)
    live.now = round(.035 * onair.FS)
    onair._skip_receive_audio(live, None, onair.FS)
    assert live.pos == live.now == onair.FS
    assert onair._air_lost(live) == onair.FS


@pytest.mark.parametrize('lost', [0, 863])
def test_skipped_air_preserves_the_existing_presence_verdict(lost):
    from hfmodem.tests.shrike.test_p3_presence_progress_1003 import (
        presence_session, rendered,
    )

    audio, row = rendered(2)
    session = presence_session(row)
    session.rx.sync.packet_level = 2
    a = session.host.arq
    session.rx._p3_presence_form = (a._link_generation, 2)
    live = _Bench(seconds=10)
    live.now = onair.FS
    live.lost = lost
    a.begin_receive_opportunity()
    a._receive_opportunity.capture_lost = 0
    onair._skip_receive_audio(live, session.rx, 9600)
    tx = SimpleNamespace(slot=209, live=live)
    raster = SimpleNamespace(boundary=lambda slot: row + 37000)
    onair._p3_qualify_presence(session.rx, raster, tx, audio, 0)
    assert a.peer_qualified == (not lost)
    assert onair._air_lost(live) == lost + 9600


def _stalled(monkeypatch, stall_ms):
    """Stall once behind a linked key, then charge the measured reader costs."""
    from hfmodem.tests.shrike import test_grid as bench

    record = onair._CycleEvidence.record
    stalled = []

    def charged(self, name, audio, origin):
        result = record(self, name, audio, origin)
        if (not stalled and name.startswith('hold_')
                and self.tx.host.arq.state in onair.LINKED
                and len(self.live.emissions) >= 7):
            stalled.append(True)
            self.live.spend(round(stall_ms / 1000 * onair.FS))
            self.live.flush_n, self.live.scan_n = bench.FLUSH_N, bench.SCAN_N
            self.live.cs_n, self.live.upgrade_n = bench.CS_N, bench.UPGRADE_N
            self.live.feed_rate = bench.FEED_RATE
            self.live.scan_rate = bench.SCAN_RATE
            self.live.upgrade_rate = bench.UPGRADE_RATE
            self.live.drain_rate = bench.DRAIN_RATE
        return result

    monkeypatch.setattr(onair._CycleEvidence, 'record', charged)
    result = _session(charge=0, peer=True, cycles=8, hold=12,
                      answer=partial(bench._answer, first_data_emission=5))
    assert stalled
    return result


@pytest.mark.parametrize('stall_ms, shed, slots', [
    (398, 0, [4, 5, 6, 10, 14, 18, 22, 26]),
    (1700, 0, [4, 5, 6, 11, 15, 19, 23, 27]),
    (6000, 167968, [4, 5, 6, 15, 19, 23, 27, 31, 35]),
])
def test_stalled_session_reports_exactly_the_air_skipped(
        monkeypatch, stall_ms, shed, slots):
    result = _stalled(monkeypatch, stall_ms)
    # Accounting must preserve trunk's existing cadence, including lost slots.
    packets = [b for b in result['bursts'] if b['what'].startswith('P1 pkt')
               and not b['refused']]
    assert [b['slot'] for b in packets] == slots
    assert all(b['first'] == b['boundary'] for b in packets)
    bench = result['bench']
    assert getattr(bench, 'rx_skipped', 0) == onair._air_lost(bench) == shed
    assert bench.lost == 0
    said = onair._loss_seen(bench) or ''
    assert (f'{shed} samples ({shed / onair.FS * 1e3:.0f} ms) delivered and '
            'skipped unread' in said) == bool(shed)


def test_skipped_air_is_counted_on_the_stream_that_reports_it():
    # An answered call reads through `_Retuned`; the session's own loss report
    # is the stream's underneath.
    stream = _Bench(seconds=10)
    stream.now = round(.398 * onair.FS)
    live = onair._Retuned(stream, 120.)
    assert onair._skip_receive_audio(live, None, 9600) == 9600
    assert stream.rx_skipped == live.rx_skipped == 9600
    assert onair._air_lost(live) == onair._air_lost(stream) == 9600
    assert '9600 samples (200 ms) delivered and skipped unread' in onair._loss_seen(stream)


@pytest.mark.parametrize('want, carry', [
    (6 * onair.FS, onair.FS),
    (3 * onair.FS, onair.FS),
    (7 * onair.FS, 2 * onair.FS),
])
def test_carry_cap_counts_the_actual_discarded_interval(want, carry):
    from hfmodem.tests.shrike.test_window_carry_cap import _Host, _Rx

    live = _Bench(seconds=10)
    live.now = 6 * onair.FS
    rx = _Rx()
    delivered = live.samples
    discarded = min(want, delivered) - carry
    audio = onair._listen_until_answer(live, want, _Host(), rx, onair.FS,
                                        carry_n=carry)
    assert audio.size == want - discarded
    assert live.pos == want
    assert rx.skipped == discarded / onair.FS
    assert onair._loss_epoch(live) == (0, 0)
    assert getattr(live, 'rx_skipped', 0) == onair._air_lost(live) == discarded


@pytest.mark.parametrize('discarded', [0, 128, 800])
def test_short_discard_preserves_trunks_window_and_rx_clock(discarded):
    from hfmodem.tests.shrike.test_window_carry_cap import _Host, _Rx

    class ShortDiscard(_Bench):
        def read(self, count):
            self.requests.append(count)
            if len(self.requests) == 1:
                count = min(count, discarded)
            return super().read(count)

    live = ShortDiscard(seconds=2)
    live.now = onair.FS
    live.requests = []
    rx = _Rx()
    audio = onair._listen_until_answer(live, 1000, _Host(), rx, 1000,
                                        carry_n=200)
    # Trunk requests 800 discarded samples, then decodes only the 200 left
    # in the requested window, even if that first read returns less.
    assert live.requests == [800, 200]
    assert audio.size == rx.fed == 200
    assert rx.held == 0
    assert live.pos == discarded + 200
    assert live.now == onair.FS
    assert rx.skipped == 800 / onair.FS
    assert getattr(live, 'rx_skipped', 0) == onair._air_lost(live) == discarded
    assert onair._loss_epoch(live) == (0, 0)


@pytest.mark.parametrize('requested, discarded', [(0, 0), (1000, 128)])
def test_accounting_uses_the_short_read_and_accumulates_separately(requested, discarded):
    class ShortRead(_Bench):
        def read(self, count):
            return super().read(min(count, 128))

    live = ShortRead(seconds=2)
    live.now = onair.FS
    live.rx_skipped, live.air_lost, live.lost = 7, 13, 29
    rx = SimpleNamespace(skipped=0.)
    rx.skip = lambda seconds: setattr(rx, 'skipped', rx.skipped + seconds)
    assert onair._skip_receive_audio(live, rx, requested) == discarded
    assert live.pos == discarded and live.now == onair.FS
    assert rx.skipped == requested / onair.FS
    assert live.rx_skipped == 7 + discarded
    assert onair._air_lost(live) == 20 + discarded
    assert onair._capture_air_lost(live) == 13
    assert onair._loss_epoch(live) == (29, 0)
    said = onair._loss_seen(live, details=True)
    assert f'{7 + discarded} samples' in said
    assert '29 samples' in said
