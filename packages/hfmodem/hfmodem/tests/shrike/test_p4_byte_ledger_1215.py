# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.shrike.arq import State
from hfmodem.shrike.staged_runtime import FS
from hfmodem.tests.shrike.ledger import Divergence, check_pair, equal
from hfmodem.tests.shrike.p4_channel_1215 import Channel, payload
from hfmodem.tests.shrike.test_p4_self_pair_1215 import InteropP4Pair

# Cell f03e9212c80d19e4acbe1974fc3363a51009d1d9774e12c1c8504a72e81d0422,
# noisy-9a3b341, attempt 000000-0b08b6e1cbb14e75ad0c338835cea39f.
MODEL, SNR_DB = 'watterson-good/1', 10
ROOT_SEED = '00000000000000000000000020261215'
REPLICATE, FIRST_PATH_DELAY, CONNECTED_SAMPLE = 0, 2400, 228000
ARCHIVED_DELIVERY = bytes.fromhex(
    'fffefdfcfbfaf9f8f7f6f5f4f3f2f1f0efeeedecebeae9e8e7e6e5e4e3e2e1'
    'e0dfdedddcdbdad9d8d7d6d5d4d3d2d1d0cfcecdcccbcac9c8c7c6c5c4c3c2c1c0bfbebdbcbbbab9'
    'fffefdfcfbfaf9f8f7f6f5f4f3f2f1f0efeeedecebeae9e8e7e6e5e4e3e2e1'
    'e0dfdedddcdbdad9d8d7d6d5d4d3d2d1d0cfcecdcccbcac9c8c7c6c5c4c3c2c1c0bfbebdbcbb')


@pytest.mark.parametrize('noisy', [True, False], ids=['recorded-10db', 'noise-free-control'])
def test_hfinterop_expired_body_ack_preserves_the_keyed_successor(noisy, monkeypatch):
    pair = InteropP4Pair()
    assert pair.delay == FIRST_PATH_DELAY
    pair.path_offsets = [-pair.delay, -pair.delay]
    for dst, direction in enumerate(('B->A', 'A->B')):
        channel = Channel(MODEL, SNR_DB, direction, seed=ROOT_SEED, replicate=REPLICATE,
                          first_path_delay=FIRST_PATH_DELAY, noise=noisy)
        receive = pair.stations[dst].receive
        def heard(sample, pcm, _channel=channel, _receive=receive):
            return _receive(sample, _channel.process(pcm).astype(np.float32))
        monkeypatch.setattr(pair.stations[dst], 'receive', heard)
    while pair.sample < FS:
        pair.step()
    pair.command(0, 'connect', pair.stations[1].ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    if noisy:
        assert pair.sample == CONNECTED_SAMPLE
    else:
        assert pair.sample < CONNECTED_SAMPLE
    source = payload(0, 16384)
    for offset in range(0, len(source), 256):
        pair.command(1, 'data', source[offset:offset + 256])
    while pair.sample < 20 * FS:
        pair.step()
    # Rule 3 / rows 2,13: f03e9212's 31-byte body and c1's forty bytes stay
    # retired; the cell delivered its first 69 bytes again at 797465.
    # This provisional-expiry recovery has no stock tape.
    assert len(pair.received[0]) >= 71
    check_pair(pair)
    assert pair.stations[1].flow().confirmed_original >= 71
    assert all(s.ptc.arq.state == State.CONNECTED for s in pair.stations)
    if noisy:
        sent = list(pair.stations[1].p4._emissions.values())
        first = next(p for p in sent if p.payload)
        following = [p for p in sent if p.stream_sample > first.stream_sample]
        assert following[0].payload == following[1].payload == source[31:71]
        assert following[1].header == 'B'
        assert all(not p.payload.startswith(source[:31]) for p in following)


def test_ledger_reports_the_archived_corruption_at_the_first_wrong_byte():
    # Rule 3: this cell's delivery through sample 797465 repeats retired source
    # after its 71 correct bytes; the ledger must identify the first duplicate.
    got = ARCHIVED_DELIVERY
    assert len(got) == 140
    with pytest.raises(Divergence, match='offset 71, expected b8, got ff'):
        equal(bytes(reversed(range(256))), got, direction='archived B->A', partial=True)
