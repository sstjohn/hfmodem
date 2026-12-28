# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The text channel: blocks of eight characters looped beside the voice."""
import numpy as np
import pytest

from hfmodem.caracara import text
from hfmodem.core.ldpc import AccumulatorCode

_draw = np.random.default_rng(5)
#: Checks of the same form as the channel's own.
ROWS = [sorted(_draw.choice(text._SPARE, 3, replace=False).tolist()) for _ in range(text.BLOCK - text.MESSAGE)]
CODE = AccumulatorCode(text.MESSAGE, ROWS)


def heard(message, frames, skip=0, noise=0., seed=0):
    sent = 1 - 2. * np.resize(text.encode(message, CODE), skip + frames)[skip:]
    return 4 * (sent + noise * np.random.default_rng(seed).normal(size=frames))


@pytest.mark.parametrize('message', ['W9SSJ', 'VE3JQN/P', 'W9SSJ/QRP', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ012345'])
def test_a_message_is_read_from_any_point_in_it(message):
    blocks = -(-len(message) // 8)
    assert len(text.encode(message, CODE)) == 112 * blocks
    for skip in (0, 1, 77, 111 * blocks):
        assert text.decode(heard(message, 112 * blocks + 9, skip), CODE) == message


def test_only_the_alphabet_is_sent():
    assert text.decode(heard('w9ssj de k5tmh!', 224), CODE) == 'W9SSJDEK5TMH'


def test_repeats_add_up():
    assert text.decode(heard('K8RVX', 448, 31, noise=1.1), CODE) == 'K8RVX'


def test_noise_reads_as_nothing():
    draw = np.random.default_rng(2)
    assert not any(text.decode(2 * draw.normal(size=250), CODE) for _ in range(20))
    assert text.decode(np.zeros(0), CODE) is None


def test_a_block_carries_its_place_and_checksum():
    first, last = text.encode('ABCDEFGHIJ', CODE).reshape(2, 112)
    blocks = [text._read(code) for code in (CODE.decode(8 - 16. * block[text._ORDER]) for block in (first, last))]
    assert blocks == [(0, False, 'ABCDEFGH'), (1, True, 'IJ')]


def test_without_the_code_nothing_is_sent_or_read():
    bits = text.encode('W9SSJ', None)
    assert text.decode(4 - 8. * np.resize(bits, 300), CODE) is None
    assert text.decode(heard('W9SSJ', 300), None) is None


def test_bits_that_are_never_set_are_read_as_zero():
    llr = heard('W9SSJ', text.BLOCK)
    llr[text._ORDER[text._SPARE:text.MESSAGE]] = -9
    assert text.decode(llr, CODE) == 'W9SSJ'
