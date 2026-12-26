# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A receiving PACTOR-1 station returns to its grid after a packet read late.

After a window with no packet in it the next one is read behind its own key,
where an empty read cannot delay the answer. That packet's answer is keyed on
the slot after, and the window in front of that key belongs to the wait for it:
the peer's repeat there is answered without being read. The packet after the
repeat is read in front of its own key again.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import onair, pactor1, spec

FS = onair.FS
SLOT_N = round(spec.CYCLE_SHORT_S * FS)
CYCLES = 18


def _air(lost) -> np.ndarray:
    """A call, then every packet twice on the caller's cycle, less the `lost` cycles."""
    air = np.random.default_rng(1).normal(0, .002, FS + (CYCLES + 8) * SLOT_N)
    bursts = {0: pactor1.connect_signal("W9SSJ", lead_s=0, tail_s=0)}
    for cycle in range(1, CYCLES + 1):
        number = (cycle + 1) // 2
        bursts[cycle] = pactor1.packet_signal(
            b"1k1abc\r " if number == 1 else b"field %02d" % number, 100,
            packet_count=number % 4, invert=bool(cycle % 2), lead_s=0, tail_s=0)
    for cycle, burst in bursts.items():
        if cycle not in lost:
            at = FS + cycle * SLOT_N
            air[at:at + burst.size] += .4 * burst / np.abs(burst).max()
    return air.astype(np.float32)


@pytest.mark.parametrize("lost, late, unread", [
    ((), (), ()),
    ((6,), (7,), (8,)),
    ((6, 7), (8,), (9,)),
    ((6, 9), (7, 10), (8, 11)),
    ((6, 8, 10), (7, 11), (8, 12)),
])
def test_one_late_packet_does_not_make_the_next_late(lost, late, unread, tmp_path, monkeypatch, capsys):
    read, hosts = {}, set()
    deliver = onair._SessionRx._deliver_frame

    def delivered(self, event):
        if event.packet is not None:
            hosts.add(self.host)
            read[round((self._scan_origin + event.start - FS) / SLOT_N)] = self.host.peer.slot
        return deliver(self, event)

    monkeypatch.setattr(onair._SessionRx, "_deliver_frame", delivered)
    wav.write(tmp_path / "air.wav", _air(lost), FS)
    monkeypatch.setattr(sys, "argv", [
        "shrike.onair", "--mycall", "W9SSJ", "--answer", "3", "--pactor1-only",
        "--hold", "22", "--replay", str(tmp_path / "air.wav"), "--outdir", str(tmp_path / "out")])
    assert onair.main() == 0
    capsys.readouterr()
    heard = set(range(1, CYCLES + 1)) - set(lost) - set(unread)
    assert read == {cycle: cycle + (cycle in late) for cycle in sorted(heard)}
    host, = hosts
    # An answer in every slot, the lost, late and unread ones included.
    assert set(range(1, CYCLES + 1)) <= set(host.peer.slots_used)
