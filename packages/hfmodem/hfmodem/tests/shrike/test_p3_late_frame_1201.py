# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A window that closes before the peer's packet ends still hands it over.

VE3KPG 80 m 2026-12-01 00:40Z, from a 1024-frame stream: the cycle's last read
stopped 136 ms in front of the key and VE3KPG's SL1 data ended 64.6 ms in front
of it. The pre-key read named the row before, which it had already declined,
and the next window opened behind our own burst, so no window held a packet
whole: 18 cycles of CS2 on seq 1 read nothing, then the blind sweep found
seq 3 once. The Mac's 128-frame stream stops 49 ms out and never meets it.

Replayed here is the Mac's own VE3KPG-80 IRS train of 2026-11-27 06:08Z
(holds 44 on: SL1 short, one packet a cycle), at each stream's geometry.
"""
import contextlib
import io
import re
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import arq, onair, p3frame, placement, rxfront, spec
from hfmodem.shrike.p3trial import CYCLE, ROTATION, ReplyClock
from hfmodem.tests.shrike.onair_support import _CallbackBench, _Rig, _Session
from hfmodem.tests.shrike.test_p3_control_raster_driver_1111 import control_runs

CAPTURE = 'onair-20261127T060809447656Z-8ad8139c-03d5-4873-a7d5-66e9fb1740bc'
FS = onair.FS
TRAIN = 5867212         # hold 44's packet head, log:968
CYCLES = 8
# Each stream's clocks line: block, holdback, input latency and ADC->DAC.
GEOMETRY = {
    'linux': dict(blk=1024, holdback=2048, lat_in=1024, lat=2000),   # 12-01 log:72
    'mac': dict(blk=128, holdback=916, lat_in=788, lat=756),         # 11-27 log:68
}
#: The 12-01 hold's blind sweep, `scan=` in every one of its timing lines.
SWEEP_S = .225
#: PTT in front of our audio at the arms' 40 ms settle.
KEY_UP = round(.04 * FS)


@pytest.fixture(scope='module')
def train():
    cap, runs = control_runs(CAPTURE)
    first = next(i for i, run in enumerate(runs) if run[0]['phase'] == TRAIN)
    rows = [row for run in runs[first:first + 2] for row in run][:CYCLES]
    origin = (rows[0]['phase'] - CYCLE) // 128 * 128
    stop = rows[-1]['start'] + 2 * CYCLE
    return rows, origin, wav.read(cap / 'stream.wav', start=origin, stop=stop).astype(np.float32)


def replay(train, geometry, tmp_path):
    rows, origin, audio = train
    s = _Session(role=arq.IRS)
    a = s.host.arq
    a.cfg.speed_up, a.cfg.long_cycle, a.dxcall = 'hold', False, 'RECORDED'
    a._expected_seq = rows[0]['status'] & spec.STATUS_SEQ
    # The arm's mail client: an empty invitation is not ours to take.
    s.host.app = SimpleNamespace()
    g = onair._MasterGrid(0, CYCLE, 8880, packet_n=38880, cs_n=10080, d_max_n=6240)
    g.protocol, g.sending = spec.Protocol.PACTOR3, False
    own_start, own_level, own_status, own_long = rows[0]['own']
    own = own_start - origin + min(placement.pulse_lead(placement.link_packet(
        own_level, b'', own_status, swapped=foot, long_cycle=own_long))
        for foot in (False, True))
    g._p3_yield_pulse = own + ROTATION
    g.anchor = rows[0]['phase'] - origin + round(onair.P3_ANSWER_S * FS) - 852 - CYCLE
    geo = GEOMETRY[geometry]
    live = _CallbackBench(seconds=0, blk=geo['blk'], holdback=geo['holdback'],
                          lat_in=geo['lat_in'])
    live.LAT = live._lat = geo['lat']
    live.audio, live.limit = audio, audio.size + 20 * CYCLE
    live.tx_latency_n, live.geometry_n = 336, 0
    tx = onair.RadioTx(rig=_Rig(), transmit=True, outdir=tmp_path, settle=.04,
                       record_audio=False)
    tx.attach(s.host)
    s.host.peer = tx
    tx.live, tx.sessrx, tx.p4_probe = live, s.rx, None
    tx.reply_clock = ReplyClock(entry_phase=own, pulse_epoch=own + ROTATION)
    tx.p3_control_waveform, tx.p3_control_stagger = 'current', 'lead-12'
    tx.p3_follow_offset, tx.defer_p3_cs = 'all', True
    rx = s.rx
    rx.p3_receive_offset_hz = rows[0]['hz'] or -13.3
    rx._p3_row0 = rows[0]['phase'] + p3frame.DATA_OFFSET * rxfront.SPS - origin - CYCLE
    rx._p3_cycle_n, rx._p3_clock_role = CYCLE, arq.IRS
    rx.sync.packet_level = 1
    rx._p3_span = rxfront._frame_span(placement.SPEED_PATHS[1])
    tx.aim(g, 1)
    live.flush_to(rows[0]['phase'] - origin - 2000)

    holds, sweeps, aimed = [0], [], []
    cycle, scan, sweep = rx.new_cycle, onair._scan_frame, onair._scan_previous_window

    def next_cycle():
        cycle()
        holds[0] += 1
        if holds[0] > CYCLES:
            a.on_host_abort()

    def charged(sessrx, audio, at, **kwargs):
        started = time.perf_counter()
        blind = not kwargs.get('tracked_only') and not kwargs.get('upgrade')
        if kwargs.get('p3_row0') is not None:
            aimed.append(kwargs['p3_row0'])
        try:
            return scan(sessrx, audio, at, **kwargs)
        finally:
            took = SWEEP_S if blind else time.perf_counter() - started
            live.spend(round(took * FS))

    def timed(*args, **kwargs):
        before = live.now
        try:
            return sweep(*args, **kwargs)
        finally:
            sweeps.append((live.now - before) / FS)

    said = io.StringIO()
    args = onair.build_parser().parse_args(['--mycall', 'W9SSJ', '--hold', str(CYCLES + 4)])
    identity = SimpleNamespace(cw_call='W9SSJ', closing_required=lambda *a, **kw: False)
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(a, 'on_host_connect', lambda *x: None))
        stack.enter_context(mock.patch.object(onair, '_MasterGrid', lambda *x, **kw: g))
        stack.enter_context(mock.patch.object(onair, '_save_capture_async', lambda *x, **kw: None))
        stack.enter_context(mock.patch.object(onair, '_scan_frame', charged))
        stack.enter_context(mock.patch.object(onair, '_scan_previous_window', timed))
        stack.enter_context(mock.patch.object(rx, 'new_cycle', next_cycle))
        stack.enter_context(contextlib.redirect_stdout(said))
        onair._drive_session(args, tx=tx, host=s.host, sessrx=rx, live=live, rig=None,
                             dx='RECORDED', reply=None, outdir=tmp_path, identity=identity)
    text = said.getvalue()
    return SimpleNamespace(
        rows=[row['phase'] + p3frame.DATA_OFFSET * rxfront.SPS - origin for row in rows],
        frames=[(int(m[1]), m[2]) for m in re.finditer(r'\[p3\] frame @ (\d+) \(([^)]*)\)', text)],
        confirmed=[m[1] == 'from CRC-valid frame' for m in re.finditer(
            r'P3 receive position (from CRC-valid frame|unconfirmed this cycle)', text)],
        cycles_late=[int(m[1]) for m in re.finditer(
            r'P3 key-dataend .*?(\d+) whole cycle', text)],
        sweeps=sweeps, aimed=aimed, text=text)


def read(frames, rows):
    return [row for row in rows if any(abs(at - row) <= 2 * rxfront.SPS for at, _ in frames)]


def test_a_1024_frame_stream_reads_every_packet_by_the_next_cycle(train, tmp_path):
    r = replay(train, 'linux', tmp_path)
    # Its first slot is spent on the seed; every packet from the third on is
    # read by the next cycle's sweep and confirms the receive position.
    assert read(r.frames, r.rows[2:]) == r.rows[2:], r.frames
    assert all(r.confirmed[2:CYCLES]), r.confirmed
    assert set(r.cycles_late) == {1}
    # One tracked read a sweep and never the ladder: its charge is what a
    # stage that measures itself spends on a loaded machine, not 225 ms.
    assert max(r.sweeps[1:]) < SWEEP_S / 4, r.sweeps


def test_a_128_frame_stream_acknowledges_in_the_same_cycle(train, tmp_path):
    r = replay(train, 'mac', tmp_path)
    assert read(r.frames, r.rows[1:]) == r.rows[1:], r.frames
    assert {how for _, how in r.frames} == {'SL1 pre-key'}
    assert set(r.cycles_late) == {0}
    assert all(r.confirmed[:CYCLES])
    assert r.aimed == []


def test_the_kept_tail_hands_the_declined_row_to_one_tracked_read(train, monkeypatch):
    """At 12-01's hold 30 the window ended 5345 samples before our audio
    (12-01 log:712, :709), and the packet's last rows were between it and our
    PTT, a 40 ms settle in front of the audio."""
    rows, origin, audio = train
    row = rows[3]['phase'] + p3frame.DATA_OFFSET * rxfront.SPS - origin
    ours = rows[3]['start'] - origin
    end = ours - 5345
    start = end - round(.9 * FS)
    s = _Session(role=arq.IRS)
    rx = s.rx
    rx.p3_receive_offset_hz = -13.3
    rx._p3_row0 = rx._p3_delivered_at = row - CYCLE
    rx._p3_cycle_n, rx._p3_clock_role = CYCLE, arq.IRS
    rx.sync.packet_level = 1
    rx._p3_span = rxfront._frame_span(placement.SPEED_PATHS[1])
    rx.new_cycle()
    s.host.peer.heard_to_key = (end, audio[end:ours - KEY_UP], onair._loss_epoch(None))
    reads = []
    deep = rx.deep_scan

    def recorded(window):
        reads.append((rx._tracked_only, rx._p3_target_row0))
        return deep(window)

    monkeypatch.setattr(rx, 'deep_scan', recorded)
    found = onair._scan_previous_window(rx, audio[start:end], start, sending=False,
                                        flowing=True)
    assert found and abs(rx._p3_delivered_at - row) <= 2 * rxfront.SPS
    assert reads == [(True, row)]
    assert s.packets[-1].packet[1] == rows[3]['status']


def test_a_packet_the_window_held_is_not_read_again(train, monkeypatch):
    rows, origin, audio = train
    row = rows[3]['phase'] + p3frame.DATA_OFFSET * rxfront.SPS - origin
    ours = rows[3]['start'] - origin
    s = _Session(role=arq.IRS)
    rx = s.rx
    rx._p3_row0 = rx._p3_delivered_at = row
    rx._p3_cycle_n = CYCLE
    rx._p3_span = rxfront._frame_span(placement.SPEED_PATHS[1])
    end = ours - 2352
    s.host.peer.heard_to_key = (end, audio[end:ours - KEY_UP], onair._loss_epoch(None))
    window = audio[end - round(.9 * FS):end]
    got = onair._p3_late_frame(rx, window, end - window.size)
    assert got[0] is window and not got[2]
