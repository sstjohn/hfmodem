# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A CS4 speed-up holds 200 Bd until the receiver's word ends it.

The words are W6IDS's own. 2026-12-08 07:32Z and 14:38Z, both after a CS2: one
held CS4, then CS1 (the other word) took the block back to 100, or CS2 (the
same word) acknowledged it at 200. 2026-12-09 03:50Z, after a CS1: CS4 on every
cycle to the end of the link, where we had geared ourselves down on the fifth and
it read none of the thirty 100 Bd blocks behind that.
"""
import pytest

from hfmodem.shrike import pactor1, ptc, rxfront

CS1, CS2, CS4 = pactor1.CS_ACK_A, pactor1.CS_ACK_B, pactor1.CS_SPEED


class Peer:
    def __init__(self):
        self.frames = []

    def send_p1_packet(self, payload, baud, count, **kwargs):
        self.frames.append((count, baud))

    def __getattr__(self, name):
        return lambda *a, **kw: None


def _flown(words):
    peer = Peer()
    host = ptc.PtcHost(peer=peer, mycall="W9SSJ")
    host.stay_in_pactor1 = True
    host.arq.on_host_connect("W9SSJ", "W6IDS")
    for word in words:
        if word is not None:
            host.on_rx_event(rxfront.Event(0, "cs", "", protocol="PACTOR-1", cs=word))
        host.arq.on_cycle()
    return host, peer


AFTER_CS2 = (CS4, CS1, CS2, CS4, CS4)          # #0 at 200, one held CS4
AFTER_CS1 = (CS4, CS1, None, CS4)               # 03:50Z: #3 at 200


@pytest.mark.parametrize("words, frame", [
    (AFTER_CS2 + (CS1,), (0, 100)),             # 07:32Z
    (AFTER_CS2 + (CS2,), (1, 200)),             # 14:38Z
    (AFTER_CS1 + (CS2,), (3, 100)),
    (AFTER_CS1 + (CS1,), (0, 200)),
])
def test_the_receivers_word_ends_the_speed_up(words, frame):
    host, peer = _flown(words)
    assert peer.frames[-1] == frame


def test_w6ids_0350_cs4_train_holds_200():
    host, peer = _flown(AFTER_CS1 + (CS4,) * 34)
    assert host.p1_baud == 200
    assert set(peer.frames[-35:]) == {(3, 200)}
