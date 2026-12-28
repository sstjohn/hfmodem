# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion HF link vectors and round trips."""
import math

import pytest

from hfmodem.kahu import link


def test_frame_vector():
    frame = link.data_frame(0x123456, b'ION', turn=True, size=32)
    assert frame.hex() == '030156341203494f4e000000000000000000000000000000000000008a6b948e'
    assert link.read(frame) == link.Frame(link.DATA, link.TURN_FLAG, 0x123456, b'ION')
    damaged = bytearray(frame)
    damaged[10] ^= 1
    with pytest.raises(ValueError, match='check'):
        link.read(damaged)


def test_tiny_vectors():
    ack = link.Ack(3, 0x2d, 12, turn=True)
    assert link.tiny_ack(ack) == (1, 0x64b7)
    assert link.read_tiny_ack(1, 0x64b7) == ack
    assert link.answer(link.Answer(-9, compression=True, slice=2, capabilities=15)) == 0x7d0f
    assert link.user_word(0, 7, tiny=3) >> 12 == 3


def test_full_ack_round_trip():
    ack = link.Ack(2, 0x123456789abcdef0, -7, True, True, True, 2, 0,
                   0xfedcba, -5, 3.25, 7.5, True)
    raw = link.full_ack(ack, 91)
    assert link.read(raw).field == 91
    assert link.read_full_ack(raw) == ack


def test_unknown_spreads_include_nan():
    raw = link.full_ack(link.Ack(
        0, 0, 0, delivered=0, spread_ms=math.nan, doppler_hz=math.nan), 1)
    ack = link.read_full_ack(raw)
    assert ack.spread_ms is None and ack.doppler_hz is None


def test_user_words_all_levels():
    for level in range(17):
        word = link.user_word(level, 0xa5, burst=3, harq=2)
        assert link.read_user(word).session == 0xa5
        assert link.level_of(word, ofdm=level >= 5) == level
        assert link.read_user(word).burst == 3
        assert link.read_user(word).harq == 2


def test_widen_wrap():
    assert link.widen(3, (1 << 24) + 1) == (1 << 24) + 3
    assert link.widen(0xfffffe, 2) == -2
