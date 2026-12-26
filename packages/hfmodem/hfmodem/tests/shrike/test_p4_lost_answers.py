# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Calls that lose the audio of one chosen answer."""
from dataclasses import replace

import pytest

from hfmodem.shrike.arq import State
from hfmodem.shrike.staged_runtime import FS
from hfmodem.tests.shrike.test_p4_self_pair_1215 import P4Pair
from hfmodem.tests.shrike.test_staged_runtime import Pair


class LossyPair(P4Pair):
    """Mutes station 1's first `label` transmission from `cut` seconds on."""

    def __init__(self, label, cut):
        self.lost, self.cut = label, cut
        super().__init__(delay=2400, settle_samples=0, ptt_tail_samples=0,
                         receive_guard_samples=0)

    def record(self, i, ack):
        super().record(i, ack)
        for tx in ack.transmissions:
            if i == 1 and self.stations[i]._pending[2] == self.lost:
                self.lost = None
                pcm = tx.pcm.copy()
                pcm[round(self.cut * FS):] = 0
                self.transmissions[i][-1] = replace(tx, pcm=pcm)

    def until(self, predicate, seconds=60):
        # The ledger takes every keyed word as heard; the bytes are compared here.
        return Pair.until(self, predicate, seconds)


@pytest.mark.parametrize('cut', [.09, .15])
def test_a_request_to_the_offer_takes_it_over_an_unread_ack(cut):
    pair = LossyPair('P4 T27', cut)
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(0, 'data', b'forward' * 30)
    pair.until(lambda: bytes(pair.received[1]) == b'forward' * 30, seconds=120)
    pair.command(1, 'data', b'reverse' * 5)
    pair.command(0, 'over')
    pair.until(lambda: bytes(pair.received[0]) == b'reverse' * 5, seconds=120)
    pair.command(0, 'data', b'next message')
    pair.until(lambda: bytes(pair.received[1]).endswith(b'next message'))
    assert pair.lost is None and bytes(pair.received[1]) == b'forward' * 30 + b'next message'
