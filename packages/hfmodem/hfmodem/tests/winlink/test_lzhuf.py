# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The compressed mail body: known bodies, round trips, and input to refuse."""
from __future__ import annotations

import random

import pytest

from hfmodem.winlink import lzhuf
from hfmodem.winlink.lzhuf import (MAX_MESSAGE, WINDOW, LzhufError, compress, crc16,
                                   decompress)

from .corpora import real_pair

HELLO = b"Hello, hello, hello!\r\n"
BODIES = [
    (b"", "00 00 00 00 00 00"),
    (b"A", "3c 6e 01 00 00 00 e6 80"),
    (b"AB", "68 a5 02 00 00 00 e6 f3 80"),
    (b"AAAA", "04 d8 04 00 00 00 e6 e2 e1 c4"),
    (b"AAAA", "49 38 04 00 00 00 e6 c6 00 00"),
    (b"A" * 10, "69 8a 0a 00 00 00 e6 c9 00 00"),
    (b"    ", "cd b8 04 00 00 00 8d 00 00"),
    (b"   ", "db 30 03 00 00 00 8c ce 18"),
    (b"abc" * 4, "41 44 0c 00 00 00 f6 fb bd f2 40 20"),
    (HELLO, "43 63 16 00 00 00 ea 7c 7f 18 7f bd c6 b3 e9 28 06 d6 e6 72 c0"),
]
WORDS = ("the net meets on eighty at seven local and any station with traffic for "
         "the section should check in early").split()


def noise(size: int, seed: int = 1) -> bytes:
    return random.Random(seed).randbytes(size)


def prose(size: int, seed: int = 1) -> bytes:
    return " ".join(random.Random(seed).choices(WORDS, k=size // 2)).encode()[:size]


def body(size: int, code: bytes) -> bytes:
    """A body with a true CRC, whatever its size field claims."""
    rest = size.to_bytes(4, "little") + code
    return crc16(rest).to_bytes(2, "little") + rest


def packed(symbols) -> bytes:
    """Code bytes for (symbol, distance bits) pairs, any choice of them."""
    model, bits = lzhuf._Model(), ""
    for symbol, distance in symbols:
        bits += model.code(symbol) + distance
        model.count(symbol)
    size = (len(bits) + 7) // 8
    return int(bits.ljust(8 * size, "0"), 2).to_bytes(size, "big")


def test_crc_check_value():
    assert crc16(b"123456789") == 0x31C3
    assert crc16(b"") == 0


def test_distance_codes_at_the_edges_of_each_length():
    codes = lzhuf._DISTANCE
    assert len(codes) == 64
    assert {u: codes[u] for u in (0, 1, 3, 4, 11, 12, 23, 24, 31, 47, 48, 63)} == {
        0: "000", 1: "0010", 3: "0100", 4: "01010", 11: "10001", 12: "100100", 23: "101111",
        24: "1100000", 31: "1100111", 47: "1110111", 48: "11110000", 63: "11111111"}


@pytest.mark.parametrize("text, wire", BODIES)
def test_known_bodies_decode(text, wire):
    assert decompress(bytes.fromhex(wire), len(text)) == text


@pytest.mark.parametrize("text", [
    *dict.fromkeys(text for text, _ in BODIES), bytes(range(256)), bytes(range(256)) * 20,
    b"\0" * 5000, b" " * 5000, b"xy" * 3000, noise(3) * 100, prose(9000), noise(WINDOW + 100) * 2,
], ids=lambda text: f"{len(text)}-{text[:6].hex()}")
def test_round_trip(text):
    assert decompress(compress(text), len(text)) == text


def test_random_shapes_round_trip():
    rng = random.Random(7)
    for _ in range(300):
        text = bytes(rng.choices(range(rng.choice((1, 2, 4, 256))), k=rng.randrange(400)))
        assert decompress(compress(text)) == text


def test_noise_crosses_rebuilds():
    text = noise(70_000)
    blob = compress(text)
    assert decompress(blob) == text
    assert len(blob) < 1.05 * len(text)


def test_repetition_and_prose_shrink():
    assert len(compress(b"A" * 6000)) < 200
    assert len(compress(prose(20_000))) < 20_000 * 0.45


def test_references_stay_inside_the_defined_history():
    """A repeat 1988 back is a copy; one byte farther back it is not."""
    marker = b"\x01\x02\x03\x04\x05\x06\x07\x08"
    for gap, match in ((WINDOW - 60, (8, WINDOW - 60)), (WINDOW - 59, (0, 0))):
        text = marker + bytes(b | 0x80 for b in noise(gap - 8)) + marker
        assert lzhuf._longest_match(lzhuf._HISTORY + text, WINDOW - 60 + gap) == match
        assert decompress(compress(text)) == text


def test_longest_then_nearest_match():
    text = lzhuf._HISTORY + b"abcdeXabcYabcdeZabcQabcde"
    assert lzhuf._longest_match(text, len(text) - 5) == (5, 10)


def check_row(model):
    weight, item = model.weight[:-1], model.item
    assert len(item) == len(weight) == 627
    assert weight == sorted(weight)
    assert sorted(item) == list(range(627))
    assert item[626] >= 314
    for at, it in enumerate(item):
        assert model.place[it] == at
        if it >= 314:
            pair = 2 * (it - 314)
            assert weight[at] == weight[pair] + weight[pair + 1]


def test_first_codes_and_the_row_as_it_adapts():
    model = lzhuf._Model()
    codes = {0: "110001100", 1: "110001101", 32: "110101100", 65: "111001101", 115: "111111111",
             199: "01010011", 200: "01010100", 255: "10001011", 256: "10001100", 313: "11000101"}
    assert {s: model.code(s) for s in codes} == codes
    assert sorted(len(model.code(s)) for s in range(314)) == [8] * 198 + [9] * 116
    seen = []
    for _ in range(4):
        code = model.code(65)
        model.count(65)
        seen.append((code, model.place[65], model.weight[model.place[65]]))
    assert [code for code, _, _ in seen] == ["111001101", "11000101", "1100001", "1100010"]
    assert [at for _, at, _ in seen][:3] == [313, 469, 470]
    assert [w for _, _, w in seen] == [2, 3, 4, 5]
    rng = random.Random(3)
    for n in range(40_000):
        model.count(min(int(rng.expovariate(0.03)), 313))
        if n % 1500 == 0:
            check_row(model)
    check_row(model)


def test_rebuilds_come_when_the_top_is_full(monkeypatch):
    model, at = lzhuf._Model(), []
    rebuild = model._rebuild
    monkeypatch.setattr(model, "_rebuild", lambda: (at.append(n), rebuild()))
    for n in range(1, 81_137):
        model.count(65)
    assert at == [32_455, 48_682, 64_909, 81_136]
    check_row(model)


def test_no_code_outgrows_the_padding():
    model = lzhuf._Model()
    a, b = 1, 1
    for symbol in range(21):            # Fibonacci counts make a deep row
        for _ in range(a):
            model.count(symbol)
        a, b = b, a + b
    longest = max(len(model.code(s)) for s in range(314))
    assert 12 < longest <= 21 and longest + 14 <= 8 * len(lzhuf._PADDING)


@pytest.mark.parametrize("wire, reason", [
    ("", "too short"),
    ("00 01 02", "too short"),
    ("49 38 04 00 00 00 e6 c2 00 00", "CRC mismatch"),
    ("08 81 00 00 00 08", "limit"),
    ("ad 1d 00 00 40 00 00", "code ends"),
    ("dc a0 02 00 00 00 e6 80", "code ends"),
])
def test_refused_bodies(wire, reason):
    with pytest.raises(LzhufError, match=reason):
        decompress(bytes.fromhex(wire))


def test_a_copy_past_the_declared_size_is_cut():
    assert decompress(bytes.fromhex("0d dc 07 00 00 00 e6 c9 00 00"), 7) == b"A" * 7


@pytest.mark.parametrize("proposed", [0, len(HELLO) + 1])
def test_the_proposed_size_must_agree(proposed):
    with pytest.raises(LzhufError, match="proposed"):
        decompress(compress(HELLO), proposed)


def test_the_size_limit_holds_even_when_proposed():
    with pytest.raises(LzhufError, match="limit"):
        decompress(body(MAX_MESSAGE + 1, bytes(50)), MAX_MESSAGE + 1)


def test_a_copy_from_before_the_history_is_refused():
    farthest = "1100111" + "111111"        # 2048 back
    with pytest.raises(LzhufError, match="before the history"):
        decompress(body(3, packed([(256, farthest)])))
    symbols = [(65, "")] * 60 + [(256, farthest)]
    assert decompress(body(63, packed(symbols))) == b"A" * 60 + b"   "


def test_a_far_distance_wraps_at_the_history():
    far = "11110000" + "000000"            # 3073 back, so 1025
    assert decompress(body(4, packed([(65, ""), (256, far)]))) == b"A   "


@pytest.mark.parametrize("text", [HELLO * 8, prose(1500), noise(400)],
                         ids=["repeats", "prose", "noise"])
def test_every_truncation_is_refused(text):
    blob = compress(text)
    for cut in range(len(blob)):
        with pytest.raises(LzhufError):
            decompress(blob[:cut])
        if cut >= 6:
            with pytest.raises(LzhufError, match="code ends"):
                decompress(body(len(text), blob[6:cut]))


def test_every_damaged_bit_is_refused():
    blob = compress(HELLO)
    for bit in range(8 * len(blob)):
        bad = bytearray(blob)
        bad[bit // 8] ^= 1 << bit % 8
        with pytest.raises(LzhufError):
            decompress(bytes(bad))


def test_garbage_behind_a_true_crc_ends_in_an_answer_or_an_error():
    rng = random.Random(11)
    for _ in range(300):
        size = rng.randrange(3000)
        try:
            text = decompress(body(size, rng.randbytes(rng.randrange(800))))
        except LzhufError:
            continue
        assert len(text) == size


def test_a_message_compressed_elsewhere():
    plain, compressed = real_pair()
    assert decompress(compressed, len(plain)) == plain
    ours = compress(plain)
    assert decompress(ours) == plain
    assert len(ours) <= 1.01 * len(compressed)
