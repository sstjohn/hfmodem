# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A long-cycle IRS keeps reading its CRC clock across one faded packet.

VE3KPG 80 m 2026-11-21 10:46Z (arm eb87d564), PACTOR-3 mail on the 3.75 s
cycle. The gateway's long headers fit at 0.64-0.75, under the blind scan's
gate, so only the tracked SL1 read could take them. Its seq=0 greeting copy
at row 2334094 decoded (hold 23); the copy at 2514094, 52.29 s, was faded and
missed (hold 24). The cycle behind it ran no tracked read, because the
pre-key read and the window close followed only a decoded frame, and every
later copy went unread -- 2694094 (56.04 s) and 3234094 (67.29 s) among them,
CRC-valid offline -- while the log said "RX (quiet)".

The scene is the arm's own stream through `_p3_window_close`, `_scan_frame`
and the post-key `_scan_previous_window`, as the hold loop calls them for a
PACTOR-3 IRS.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import arq, onair, p3frame, placement, rxfront, spec
from hfmodem.tests import evidence
from hfmodem.tests.shrike.onair_support import _Session

CAPTURE = (evidence.OPERATOR_DATA / 'captures'
           / 'onair-20261121T104627459233Z-eb87d564-818e-4b64-aa88-d255bb56475f')
FS = onair.FS
LONG_N = round(spec.CYCLE_LONG_S * FS)
SETTLE_N = round(.04 * FS)
# Data row 0 of the gateway's packet in cycle k, on the stream's clock.
ROW0 = 1249774 + 4320
DECODED, FADED, NEXT, LATER = 6, 7, 8, 11
GREETING = b'remaining with VE3KPG (FN04VE)\r[WL2K'
# The arm's DAC notice, in samples (log:78).
NOTICE = 1476


def row(k):
    return ROW0 + k * LONG_N


def key_at(k):
    """Our CS audio behind cycle k's packet: 2851510 for the copy at 2694094."""
    return row(k) + 157416


def stream(lo, hi):
    evidence.require_input(next(CAPTURE.glob('stream-*.flac'), CAPTURE / 'stream.wav'))
    return wav.read(CAPTURE / 'stream.wav', start=lo, stop=hi).astype(np.float32)


def station():
    s = _Session(role=arq.IRS)
    s.host.arq.cycle_long = True
    s.host.arq.speed_level = 1
    s.rx._p3_cycle_n = LONG_N
    s.rx._p3_span = rxfront._frame_span(placement.LONG_PATHS[1])
    s.rx.sync.packet_level = 1
    s.rx._p3_row0 = row(DECODED - 1)
    live = SimpleNamespace(key_notice=NOTICE, _blk=128, _callback_timing=())
    tx = SimpleNamespace(defer_p3_cs=True)
    raster = SimpleNamespace(sending=False, _p3_command_row0=None)
    return s, live, tx, raster


def hold(s, live, tx, raster, k, flowing, ladder=None):
    """One IRS cycle: close the window, the pre-key read if it opened, and the
    sweep behind the key. `ladder` collects the pre-key `SyncedRx.packet` calls."""
    s.rx.new_cycle()
    at, lo = key_at(k), key_at(k - 1)
    closed = onair._p3_window_close(live, s.rx, s.host, tx, raster, at, SETTLE_N,
                                    flowing)
    before = len(s.packets)
    if closed is not None:
        packet = s.rx.sync.packet

        def spy(*a, **kw):
            if ladder is not None:
                ladder.append((k, s.rx.sync.packet_level))
            return packet(*a, **kw)
        s.rx.sync.packet = spy
        try:
            onair._scan_frame(s.rx, stream(lo, closed), lo, tracked_only=True)
        finally:
            s.rx.sync.packet = packet
    got = s.packets[before:]
    onair._scan_previous_window(s.rx, stream(lo, at), lo, sending=False,
                                flowing=flowing)
    return closed, got


def test_the_copy_behind_a_faded_one_is_read():
    s, live, tx, raster = station()
    _, got = hold(s, live, tx, raster, DECODED, True)
    assert [ev.packet[2] for ev in got] == [GREETING]
    assert s.rx._p3_row0 == row(DECODED)
    _, got = hold(s, live, tx, raster, FADED, s.rx.frame_seen)
    assert got == [] and not s.rx.frame_seen
    closed, got = hold(s, live, tx, raster, NEXT, s.rx.frame_seen)
    assert closed is not None and closed < key_at(NEXT) - NOTICE
    assert len(got) == 1 and s.rx._p3_delivered_at == row(NEXT)
    ev = got[0]
    assert ev.cycle_long and ev.packet[0] == 1 and ev.packet[2] == GREETING
    assert ev.packet[1] & 3 == 0
    # And across two misses in a row, which no decoded frame bridges.
    for k in range(NEXT + 1, LATER):
        assert hold(s, live, tx, raster, k, s.rx.frame_seen)[1] == []
    _, got = hold(s, live, tx, raster, LATER, s.rx.frame_seen)
    assert [ev.packet[2] for ev in got] == [GREETING]
    assert s.rx._p3_delivered_at == row(LATER)


def test_a_held_clock_never_opens_the_ladder_before_the_key():
    """Copies 12 and 13 fade too, and the sweeps behind their keys clear the
    tracked level (`SyncedRx.MAX_MISSES`). From copy 14 on, the pre-key read
    then fell through to the occupancy ladder: 15-39 ms in front of the key."""
    s, live, tx, raster = station()
    ladder, read = [], []
    for k in range(DECODED, 16):
        closed, got = hold(s, live, tx, raster, k, s.rx.frame_seen, ladder)
        assert closed is not None
        read += [k for _ in got]
    assert s.rx.sync.packet_level is None
    assert ladder == []
    assert read == [DECODED, NEXT, LATER]


def on_raster(s, raster, row0):
    raster._p3_raster_corroborated = True
    raster._p3_peer = (row0 - p3frame.DATA_OFFSET * rxfront.SPS, 0, LONG_N, 0)
    s.host.peer.raster = raster


def test_a_stale_long_clock_closes_the_tracked_read():
    s, live, tx, raster = station()
    s.rx._p3_row0 = row(DECODED)
    reach = onair.ONSET_MAX_CYCLES
    s.rx.new_cycle()
    assert s.rx.long_clock_held(row(DECODED) + reach * LONG_N)
    assert not s.rx.long_clock_held(row(DECODED) + reach * LONG_N + 1)
    stale = key_at(DECODED + reach + 1)
    assert onair._p3_window_close(live, s.rx, s.host, tx, raster, stale, SETTLE_N,
                                  False) is None
    on_raster(s, raster, row(DECODED))
    assert s.rx.long_clock_held(stale)
    assert not s.rx.long_clock_held(
        row(DECODED) + onair.RASTER_PROJECT_CYCLES * LONG_N + 1)


def test_the_corroborated_reach_needs_a_run_ending_on_this_clock():
    s, live, tx, raster = station()
    s.rx._p3_row0 = row(DECODED)
    on_raster(s, raster, row(DECODED - 1))
    assert not s.rx.long_clock_held(key_at(DECODED + onair.ONSET_MAX_CYCLES + 1))


@pytest.mark.parametrize('change', ['short', 'iss', 'no clock'])
def test_only_a_long_irs_clock_is_held(change):
    s, live, tx, raster = station()
    s.rx._p3_row0 = row(DECODED)
    if change == 'short':
        s.host.arq.cycle_long = False
        s.rx._p3_cycle_n = round(spec.CYCLE_SHORT_S * FS)
    elif change == 'iss':
        s.host.arq.role = arq.ISS
    else:
        s.rx._p3_row0 = None
    assert not s.rx.long_clock_held(key_at(NEXT))
