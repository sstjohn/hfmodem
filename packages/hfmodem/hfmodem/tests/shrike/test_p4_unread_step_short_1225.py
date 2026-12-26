# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace

import numpy as np
import pytest

from hfmodem.shrike.p4host import P4Host, P4StreamFailure
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike.test_p4_self_pair_1215 import P4Pair


def test_lost_normal_returns_behind_unread_v9_and_v56():
    pair = P4Pair()
    sender, receiver = pair.stations
    pair.command(1, 'connect', sender.ptc.mycall)
    pair.until(lambda: sender.p4 and receiver.p4)
    data = bytes(range(256))
    pair.command(0, 'data', data)
    pair.until(lambda: pair.labels.count((0, 'P4 SL5 SHORT')) == 3)

    bursts = pair.transmissions[0]
    n = len(bursts)
    for _ in range(3):
        pair.until(lambda: len(bursts) > n)
        assert pair.labels[-1] == (0, 'P4 SL5 SHORT')
        bursts.pop()
    pair.until(lambda: len(bursts) > n)
    assert pair.labels[-1] == (0, 'P4 ROBUST SHORT v9/A')
    answer = len(pair.labels)
    pcm = bursts[-1].pcm.copy()
    cut = len(pcm) * 2 // 5
    pcm[cut:] = np.random.default_rng(63).normal(0, np.sqrt(np.mean(pcm**2)), len(pcm) - cut)
    bursts[-1] = replace(bursts[-1], pcm=pcm)

    pair.until(lambda: receiver.p4.reason or sender.flow().confirmed_original == len(data))
    assert receiver.p4.reason is None
    assert pair.received[1] == data
    assert any(e['event'] == 'unmeasured-peer-ack' and e['word'] == 'X27'
               for e in receiver.p4.link_events)
    assert pair.labels[answer:answer + 4] == [
        (1, 'P4 X27'), (0, 'P4 ROBUST SHORT v56/A'), (1, 'P4 U27'), (0, 'P4 SL4 LONG')]


@pytest.mark.parametrize('shorts,repeat', [
    ([(2, 2)], False),
    ([(None, 0), (None, 1), (2, 2)], False),
    ([(2, 1), (None, 2)], False),
    ([(None, 1), (2, 1)], False),
    ([(None, 1), (2, 2)], True),
    ([(None, 0), (2, 1), (None, 2)], False),
    ([(None, 0), (2, 1), (3, 2), (2, 3)], False),
])
def test_unexplained_counter_gap(shorts, repeat):
    host = P4Host()
    host._counted_source(Kind.NORMAL, 3, b'taken', 40)
    for counter, onset in shorts:
        host.peer_short(counter, onset, repeat=repeat)
    with pytest.raises(P4StreamFailure, match='P4 receive gap: c0, c1 missing'):
        host._counted_source(Kind.LONG, 2, b'next', 141)
