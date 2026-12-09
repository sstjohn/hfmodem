# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A control signal through a linear-phase receive filter on a noise-free channel.

hfinterop's filtered control channel (awgn/1, noise off, a 3585-tap 300-2700 Hz
filter) against hf at e98419b5a: the filter rang 60-70 dB down for tens of
milliseconds ahead of each of hf's hard-keyed control signals, the onset detector
read the ringing over a near-zero median as the burst, and the anchored reader,
aimed 30 ms early, read 68 of the 481 answers hf keyed. Its CS4 speed-ups were
among those unread, so the link stayed at 100 Bd at about 1 B/s.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import firwin

from hfmodem.shrike import onair, pactor1, rxfront
from hfmodem.shrike.staged_runtime import CYCLE

FS = rxfront.FS
TAPS = firwin(3585, [300, 2700], pass_zero=False, fs=FS)


@pytest.mark.parametrize("index", [pactor1.CS_ACK_A, pactor1.CS_ACK_B, pactor1.CS_SPEED])
@pytest.mark.parametrize("start", [30000, 30300, 30700])
def test_a_filtered_control_signal_is_read_where_it_starts(index, start):
    air = np.zeros(CYCLE)
    word = pactor1.control_signal(index, amp=0.17)
    air[start:start + word.size] = word
    heard = np.convolve(air, TAPS)[len(TAPS) // 2:][:air.size].astype(np.float32)
    onsets = [round(t * FS) for t in rxfront.p1_burst_onsets(heard)]
    assert len(onsets) == 1 and abs(onsets[0] - start) < round(0.015 * FS), onsets
    ev = onair._SessionRx._p1_cs(heard, onsets[0])
    assert ev is not None and ev.cs == index


@pytest.mark.parametrize("baud", [100, 200])
def test_a_filtered_break_in_head_is_not_read_as_a_speed_change(baud):
    """With the hf speed-up backoff (hfinterop 4f407be) the same ringing
    misplaced the anchor on hf's changeover packet, its CS3 head read as CS4
    31 times, and a turn Shrike had offered was taken for a speed request on
    every cycle until both stations timed out."""
    start = 30000
    air = np.zeros(CYCLE)
    packet = pactor1.breakin_signal(b"", baud)
    air[start:start + packet.size] = packet[:CYCLE - start]
    heard = np.convolve(air, TAPS)[len(TAPS) // 2:][:air.size].astype(np.float32)
    onset = round(rxfront.p1_burst_onsets(heard)[0] * FS)
    ev = onair._SessionRx._p1_cs(heard, onset)
    assert ev is not None and ev.cs == pactor1.CS_CHANGEOVER, (onset, ev)
