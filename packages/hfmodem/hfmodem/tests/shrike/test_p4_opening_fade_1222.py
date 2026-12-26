# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A fade over the PACTOR-4 opening, while the called station has text queued.

A stock called station keys its opening body in every slot until the caller
answers it: K4MSU 2026-11-28 16:53Z, WS8EOC 2026-11-07 15:29Z and KB5LZK
2026-12-19 00:39Z were still keying it in the twelfth and seventh slots."""
import numpy as np
import pytest

from hfmodem.shrike.arq import State
from hfmodem.tests.shrike.test_p4_self_pair_1215 import FS, P4Pair
from hfmodem.tests.shrike.test_staged_runtime import Pair

GREETING = b'Welcome to the bulletin board. H for help, L to list messages, B to sign off.\r\n>'
REPLY = b'Hello from the calling station, with a line of text.\r'


class FadingPair(P4Pair):
    """Neither station hears the other from `start` to `end`, seconds past the first v7."""

    def __init__(self, start, end):
        self.span, self.opening = (start, end), None
        super().__init__(delay=960, settle_samples=0, ptt_tail_samples=0, receive_guard_samples=0)
        for station in self.stations:
            self.fade(station)

    def fade(self, station):
        receive = station.receive

        def faded(sample, pcm):
            if self.opening is not None:
                at = np.arange(sample - len(pcm), sample) - self.opening
                pcm = np.where((at >= self.span[0] * FS) & (at < self.span[1] * FS), 0., pcm)
            return receive(sample, pcm)

        station.receive = faded

    def record(self, i, ack):
        super().record(i, ack)
        if self.opening is None and self.labels and self.labels[-1][1].startswith('P4 ROBUST SHORT v7'):
            self.opening = ack.transmissions[0].start_sample


def exchange(start, length, greeting=GREETING, reply=b''):
    pair = FadingPair(start, start + length)
    pair.command(0, 'connect', 'W1AW')
    # The ledger check in P4Pair.until takes every keyed word as heard.
    Pair.until(pair, lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    for side, text in ((1, greeting), (0, reply)):
        if text:
            pair.command(side, 'data', text)
    Pair.until(pair, lambda: (bytes(pair.received[0]), bytes(pair.received[1])) == (greeting, reply),
               seconds=30)
    return pair


@pytest.mark.parametrize('start', [0., .5, 1., 1.5, 1.9, 2., 2.2, 2.5, 3., 3.5])
def test_text_queued_at_the_called_station_crosses_a_fade_on_the_opening(start):
    exchange(start, 1.3)


@pytest.mark.parametrize('length', [.3, .8, 3., 9.])
def test_a_fade_of_any_length_over_the_first_body_is_ridden_out(length):
    exchange(2.2, length)


def test_the_opening_body_is_keyed_in_every_slot_until_it_is_answered():
    pair = exchange(2.2, 9.)
    keyed = [(label, tx.start_sample) for (_, label), tx in zip(
        [row for row in pair.labels if row[0] == 1], pair.transmissions[1])]
    bodies = [at for label, at in keyed if label == 'P4 BODY']
    assert len(bodies) >= 7
    first = keyed.index(('P4 BODY', bodies[0]))
    assert [label for label, _ in keyed[first:first + len(bodies)]] == ['P4 BODY'] * len(bodies)
    assert set(np.diff(bodies)) == {round(1.25 * FS)}


@pytest.mark.parametrize('greeting', [b'', GREETING], ids=['caller', 'both'])
@pytest.mark.parametrize('start', [0., 2.])
def test_a_caller_with_text_crosses_the_same_fades(start, greeting):
    exchange(start, 1.3, greeting, REPLY)
