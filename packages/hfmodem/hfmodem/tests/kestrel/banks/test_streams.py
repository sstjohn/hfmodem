# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Both streams draw in batches exactly what one draw at a time gives."""
import numpy as np
import pytest

from hfmodem.kestrel.banks.flavors import RndStream, SplitMixStream, permutation
from hfmodem.kestrel.rx import tablegen as tg
from . import keygen_reference as scalar


def scalar_rnd(state, count, m):
    out = []
    for _ in range(count):
        state = tg.step(state)
        out.append(tg.draw(state, m))
    return out


@pytest.mark.parametrize('state,m', [(29318, 129), (1, 2104), (0xFFFFFF, 7), (5613669, 65537)])
def test_rnd_batches_equal_the_scalar_draw(state, m):
    stream = RndStream(state)
    got = np.concatenate([stream.take(3, m), stream.take(10000, m), [stream.draw(m)]])
    assert got.tolist() == scalar_rnd(state, 10004, m)
    assert stream.position == 10004


def test_rnd_keeps_the_binary32_witness():
    assert RndStream(tg.jump(5613669, -1)).take(1, 2104)[0] == 704


@pytest.mark.parametrize('m', [2, 129, 31000, 2**32 - 1])
def test_splitmix_equals_the_scalar_reference_across_batches(m):
    seed = scalar.part_seed('psk', 'NET-7')
    stream, reference = SplitMixStream(seed), scalar.SplitMix64(seed)
    got = np.concatenate([stream.take(1, m), stream.take(5000, m), [stream.draw(m)]])
    assert got.tolist() == [reference.draw(m) for _ in range(5002)]


def test_permutation_leaves_the_rnd_stream_past_its_last_draw():
    stream = RndStream(4242)
    p = permutation(300, stream)
    state, seen, expected, count = 4242, set(), [], 0
    while len(expected) < 300:
        state, count = tg.step(state), count + 1
        v = tg.draw(state, 300)
        if v not in seen:
            seen.add(v)
            expected.append(v)
    assert p.tolist() == expected and stream.position == count
    assert stream.draw(97) == tg.draw(tg.step(state), 97)


def test_permutation_leaves_the_splitmix_stream_past_its_last_draw():
    seed = scalar.part_seed('tables-500', 'NET-7')
    stream, reference = SplitMixStream(seed), scalar.SplitMix64(seed)
    assert permutation(2000, stream).tolist() == scalar.permutation(2000, reference)
    assert stream.position == reference.i
    assert stream.draw(129) == reference.draw(129)
