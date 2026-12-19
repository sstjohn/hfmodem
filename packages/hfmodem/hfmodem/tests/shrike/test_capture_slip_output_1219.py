# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""NC3Z 12-19 16:05Z, the Air's chat station: capture loss and the output's
clock moved by different amounts, and our keys went with the capture.

The codec opens as two Core Audio devices, so PortAudio carries input to the
output callback through a ring and stamps both ends from the output IOProc's
host time (pa_mac_core.c, "FIXME: take the ring buffer latency into account").
A stamp step is the HAL skipping output cycles; a ring that overflows drops
input the output never skipped. The callback trace:

  4186112  flagged, every stamp stepped 340 (currentTime 9.76 ms after the last)
  4186240  flagged, no step
  4666240  flagged, no step (currentTime 3.14 ms after the last)

The overflow flags were logged as 256 and 128 samples of capture loss, and the
grid moved our keys back by both. The peer's own raster, read off its replies
in the session recording, stood about 384 samples earlier in the capture after
the first event and about 165 after the second; our keys belong where the
output's stamps put them.
"""
import numpy as np

from hfmodem.shrike import arq, onair
from hfmodem.tests.shrike.test_capture_drop_1209 import LEAD, callback
from hfmodem.tests.shrike.test_clockfit import BLOCK, FS, _live_late
from hfmodem.tests.shrike.test_p3_grid_survives_capture_gap import CYCLE, IDENTITY

TOLERANCE_N = round(1e-4 * FS)  # 0.1 ms


def grid():
    return onair._MasterGrid(anchor=0, slot_n=60000, offset_n=8880,
                             packet_n=46080, cs_n=5760, d_max_n=6240)


def on_air(g, slot):
    """The output frame a key for `slot` goes to."""
    return g.boundary(slot) + g.tx_skew


def stream(monkeypatch, events):
    """A Core Audio capture whose callbacks keep their own host cycle, with
    `events` as {callback: (stamp step, flagged)} from the stream's start."""
    monkeypatch.setattr(onair, 'host_api_name', lambda stream: 'Core Audio')
    live, now = _live_late(monkeypatch)
    start = live.samples + LEAD * BLOCK
    g = grid()
    evidence = onair._CycleEvidence(live, None, g, None)
    evidence.loss.skip()
    stepped = 0

    def run(first, last):
        nonlocal stepped
        for k in range(first, last):
            step, flagged = events.get(k, (0, False))
            stepped += step
            adc = (start + (k - 1) * BLOCK + stepped) / FS
            # Entry on its cadence, as the station's interpreter-side callback
            # saw it: a host-cycle skip is in the stamps alone.
            callback(live, now, adc, (start + (k - 1) * BLOCK) / FS + .011,
                     overflow=flagged)
            evidence.input_loss('frame-scan')
    return live, g, run


def test_flags_logged_as_256_with_no_output_step_leave_our_keys_where_they_were(monkeypatch):
    live, g, run = stream(monkeypatch, {6: (0, True), 7: (0, True)})
    run(1 - LEAD, 1)
    before = on_air(g, 9)
    run(1, 8 + onair.FLAG_TRAIL)
    assert live.air_lost == 256 and live.lost == 0
    assert g.boundary(9) == before - 256          # the capture's raster moved
    assert abs(on_air(g, 9) - before) <= TOLERANCE_N


def test_a_real_256_slip_moves_our_keys_with_it(monkeypatch):
    live, g, run = stream(monkeypatch, {6: (256, True), 7: (0, True)})
    run(1 - LEAD, 1)
    before = on_air(g, 9)
    run(1, 8 + onair.FLAG_TRAIL)
    assert live.lost == 256
    assert on_air(g, 9) == before - 256


def test_the_1219_sequence_keeps_our_keys_on_the_output_clock(monkeypatch, capsys):
    live, g, run = stream(monkeypatch, {6: (340, True), 7: (0, True), 40: (0, True)})
    run(1 - LEAD, 1)
    before = on_air(g, 9)
    run(1, 30)
    assert live.air_lost == 256 and live.lost == 340
    assert g.boundary(9) == before - 256
    assert on_air(g, 9) == before - 340
    run(30, 41 + onair.FLAG_TRAIL)
    assert live.air_lost == 384
    assert g.boundary(9) == before - 384
    # Entry 8 on: the logged 128 moved the capture's raster, and our keys
    # stayed where the first event's stamps put them.
    assert on_air(g, 9) == before - 340
    out = capsys.readouterr().out
    assert 'our keys move 340 samples earlier on the output' in out
    assert "our keys stay where they reach the air: the output's stamps did not step" in out


def test_a_reply_keyed_past_a_flagged_hole_reaches_the_output_unmoved(tmp_path):
    """The transmitter gets the output frame; the burst is reported back on the
    grid, where the capture's indices put it."""
    from hfmodem.tests.shrike.test_p3_reply_placement import REPLY_N as PLACED_N, driver
    from hfmodem.tests.shrike.test_p3_reply_placement import irs_grid as placement_grid
    phase = 1500000
    g = placement_grid()
    g.note_p3_packet(phase, 39120, CYCLE, swapped=False, identity=IDENTITY)
    tx = driver(g, tmp_path)
    tx.p3_control_waveform = 'current'
    slot = onair._p3_place_reply(g, tx, round((phase + PLACED_N - g.anchor) / CYCLE)) + 3
    tx.aim(g, slot)
    aimed = tx.boundary
    sent = []
    transmit = tx.live.transmit

    def recorded(audio, *, at=None, **kw):
        sent.append(at)
        return transmit(audio, at=at, **kw)
    tx.live.transmit = recorded
    g.note_capture_loss(128, at=1540000)
    g.cycles += 1
    g.note_p3_packet(phase + CYCLE - 128, 39120, CYCLE, swapped=False, identity=IDENTITY)
    assert tx.boundary == aimed - 128
    g.cycles += 2
    tx.live.now = tx.live.pos = aimed - 128 - 1920
    assert tx._send_p3_control(arq.CS_ACK) is None
    assert sent == [aimed]
    assert tx.tx_audio_start == aimed - 128
