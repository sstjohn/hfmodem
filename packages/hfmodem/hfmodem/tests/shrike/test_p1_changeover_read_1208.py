# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""W6IDS's FS Y changeover, read to the floor the live session read it to."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.shrike import onair, rxfront
from hfmodem.shrike.spec import Protocol

CLIPS = Path(__file__).parent / "fixtures" / "w6ids-1208"
SETTLE_N = 1920


class _Live:
    def __init__(self, audio, pos):
        self.audio, self.pos = audio, pos

    def take_until(self, n):
        rest, self.pos = self.audio[self.pos:n], max(self.pos, n)
        return rest


@pytest.mark.xfail(strict=True, reason="changeover tail read 7–43 samples short when the "
                   "settle has no room before key_notice; recovered by the peer's repeat")
@pytest.mark.parametrize("head_early_ms", [0.0, 1.0])
def test_a_changeover_read_to_the_reserve_floor_holds_its_last_bit(monkeypatch, head_early_ms):
    meta = json.loads((CLIPS / "clips.json").read_text())["clips"]["fs-y-breakin"]
    fs, pcm = wavfile.read(CLIPS / "fs-y-breakin.wav")
    audio = pcm.astype(np.float32) / 32768
    seg_start = 2400
    seg = audio[seg_start:seg_start + fs // 2]
    # The live geometry: key less settle less the pre-key reserve fell on the
    # sample the session's read stopped at, 7 samples before the frame's end.
    reserve_n = round(onair.PREKEY_RESERVE_S * fs)
    tx = SimpleNamespace(boundary=meta["rx_end"] + SETTLE_N + reserve_n)
    head = meta["frame_start"] - round(head_early_ms / 1000 * fs)
    sessrx = SimpleNamespace(cs_heard=onair.CS_BREAKIN, cs_at=head,
                             skip=lambda s: None, expect_frame=lambda: None)
    read = []
    monkeypatch.setattr(onair, "_reverse_before_key", lambda *a: "reversed")
    monkeypatch.setattr(onair, "_scan_frame", lambda rx, joined, origin, **kw: read.append(
        rxfront.decode_expected_p1_packet(joined, None)))
    onair._receive_changeover(_Live(audio, seg_start + seg.size), None, tx,
                              SimpleNamespace(protocol=Protocol.PACTOR1), sessrx, 0,
                              seg, seg_start, np.zeros(0, np.float32), 0, SETTLE_N,
                              reserve_s=onair.PREKEY_RESERVE_S)
    assert read and read[0] is not None, "the changeover's frame was cut before its last bit"
    assert read[0].breakin and read[0].packet[2] == b"FS Y\r"
