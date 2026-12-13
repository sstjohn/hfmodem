# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A hole in the input moves the peer's raster back by its size, and keying goes on.

0921-1209 hold 84: 153904 samples (3.2 s) of air never reached Python, the
peer's packets were then 706 ms off every projection, and ten CS2 ACKs were
keyed against a raster corroborated before the hole. The 706 ms is exactly the
loss modulo the cycle: the projection was wrong because the raster stayed where
it was. Moved back by the stamped size, it puts the peer where the air did.
"""
import numpy as np

from hfmodem.core import rates
from hfmodem.shrike import onair
from hfmodem.tests.shrike.test_p3_reply_placement import (
    CYCLE, FS, IDENTITY, PACKET_N, REPLY_N, irs_grid)

LOST = 153904


def corroborated():
    g = irs_grid()
    for k in range(3):
        g.note_p3_packet(1_500_000 + k * CYCLE, PACKET_N, CYCLE, identity=IDENTITY)
        g.cycles += 1
    assert g._p3_raster_corroborated and g.p3_control_refusal(32) is None
    return g


def test_a_known_lost_stretch_keeps_keying_on_the_raster_the_hole_moved():
    g = corroborated()
    boundary = g.boundary(32)
    g.note_capture_loss(LOST)
    assert g.p3_control_refusal(32) is None
    assert g.boundary(32) == boundary - LOST
    # The peer turns up 706 ms off the old raster, where the air put it, and
    # that is on the raster the hole moved.
    back = 1_500_000 + 13 * CYCLE - LOST % CYCLE
    assert g._peer_raster_position(back, CYCLE) == back
    g.note_p3_packet(back, PACKET_N, CYCLE, identity=IDENTITY)
    assert g.p3_control_refusal(44) is None
    g.p3_reply_shift(44)
    assert (g.boundary(44) - back - REPLY_N) % g.slot_n == 0


class _Live:
    fs = FS

    def __init__(self):
        self.lost = self.air_lost = self.xruns = 0
        self.lost_at, self.air_at = [], []

    def lose(self, at, step, air=True):
        self.lost += step
        self.lost_at.append((at, step, .0027))
        if air:
            self.air_lost += step
            self.air_at.append((at, step))


def test_the_cycle_says_where_the_input_lost_air_before_it_keys(tmp_path, capsys):
    g, live = corroborated(), _Live()
    evidence = onair._CycleEvidence(live, None, g, tmp_path)
    evidence.input_loss("hold_83")
    assert g.p3_control_refusal(32) is None
    live.lose(5_360_000, LOST)
    evidence.input_loss("hold_84")
    out = capsys.readouterr().out
    assert "the input lost 153904 samples (3206 ms) at hold_84" in out
    assert "153904 samples @5360000 air-missing" in out
    assert g.p3_control_refusal(32) is None
    evidence.input_loss("hold_85")
    assert "hold_85" not in capsys.readouterr().out
    live.lose(5_500_000, 960, air=False)
    evidence.input_loss("hold_86")
    out = capsys.readouterr().out
    assert "960 samples @5500000 clock-step" in out and "CAPTURE LOSS" not in out


def test_fifty_capture_losses_each_print_a_bounded_line(tmp_path, capsys):
    live = _Live()
    evidence = onair._CycleEvidence(live, None, corroborated(), tmp_path)
    for event in range(1, 51):
        step = 960 + event
        live.lose(5_360_000 + event * FS, step)
        evidence.input_loss(f"hold_{event}")
    lines = [line for line in capsys.readouterr().out.splitlines() if "CAPTURE LOSS:" in line]
    assert len(lines) == 50
    assert f"the input lost {step} samples" in lines[-1]
    assert "at hold_50" in lines[-1]
    assert f"{live.lost} samples" in lines[-1]
    assert "for the session so far" in lines[-1]
    assert max(map(len, lines)) < 300


def test_capture_loss_shows_only_the_three_largest_new_gaps(tmp_path, capsys):
    live = _Live()
    evidence = onair._CycleEvidence(live, None, None, tmp_path)
    live.lose(5_360_000, LOST)
    evidence.input_loss("hold_01")
    capsys.readouterr()
    for k, (step, air) in enumerate(
            [(960, True), (4800, True), (1920, True), (3840, False), (2880, True)]):
        live.lose(5_500_000 + k * FS, step, air)
    evidence.input_loss("hold_02")
    line = capsys.readouterr().out.splitlines()[0]
    assert "the input lost 10560 samples" in line
    assert f"{live.air_lost} samples for the session so far" in line
    assert line.endswith("4800 samples @5548000 air-missing, "
                         "3840 samples @5644000 clock-step, "
                         "2880 samples @5692000 air-missing, +2 more")
    assert "5360000" not in line
    assert len(line) < 300
    evidence.input_loss("hold_03")
    assert "CAPTURE LOSS" not in capsys.readouterr().out
    live.lose(5_800_000, 128)
    evidence.input_loss("hold_04")
    line = capsys.readouterr().out.splitlines()[0]
    assert line.endswith("128 samples @5800000 air-missing")
    assert "+2 more" not in line


def test_loss_summary_keeps_the_gate_and_reserves_gap_classifications_for_details():
    live = _Live()
    assert onair._loss_seen(live) is None
    live.lose(5_360_000, LOST)
    live.lose(5_500_000, 960, air=False)
    summary = onair._loss_seen(live)
    assert f"{LOST} samples (3206 ms) of air the stream never got" in summary
    assert f"{live.lost} samples" in summary
    assert "at sample" not in summary
    details = onair._loss_seen(live, details=True)
    assert f"{LOST} samples at sample 5360000, stamped {LOST}: air missing from the stream" in details
    assert ("960 samples at sample 5500000, no block flagged and the callbacks "
            "ran through it: the stream clock stepped, not the air") in details
    live.lost, live.air_lost, live.xruns, live.xrun_at = 0, 0, 1, 1234
    assert onair._loss_seen(live) == "1 driver xrun(s), first at sample 1234"


def test_the_clock_fit_survives_a_loss_step():
    t = np.arange(0, 120.0, 1.0)
    n = np.round(t * FS * (1 + 7e-6)).astype(int)
    points = list(zip(t, n))
    before, after = points[:80], [(s, k - LOST) for s, k in points[80:]]
    ppm, _ = rates.rate_fit(before + after, FS)
    assert ppm < -10_000
    line = rates.clock_report(samples=n[-1] - LOST, lost=LOST, xruns=0, underruns=0,
                              points=before, blocksize=128, fs=FS, breaks=1)
    assert "+7.0" in line and "longest of the 2 unbroken stretches, 79 s" in line
