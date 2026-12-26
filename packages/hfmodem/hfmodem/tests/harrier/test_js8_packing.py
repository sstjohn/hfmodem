# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import random
from string import ascii_uppercase, digits

import pytest

from hfmodem.harrier.js8_packing import (
    decode_word_number,
    encode_word_number,
    pack_callsign,
    unpack_callsign,
)

WORDS = {
    0: "0000",
    6: "0110",
    7: "0111 0000",
    8: "0111 0001",
    13: "0111 0110",
    14: "1000 0000",
    69: "1111 0110",
    70: "0111 0111 0000",
    77: "0111 1000 0000",
    636: "1111 1111 0110",
    637: "0111 0111 0111 0000",
    5_739: "1111 1111 1111 0110",
    10_704: "0111 1111 1101 1110 0001",
    262_143: "1011 1100 1001 1000 1111 0000",
}

CALLS = [
    ("K1ABC", 259_047_992),
    ("W9XYZ", 261_584_827),
    ("W9XYZ/P", 261_584_827),
    ("KA1ABC", 143_705_612),
    ("VK3TIL", 223_672_007),
    ("2E0ABC", 16_927_409),
    ("G4A", 258_320_420),
    ("3DA0AB", 23_816_483),
    ("3DA0XYZ", 23_833_870),
    ("3XA1AB", 186_220_916),
    ("3XY1A", 190_945_511),
    ("3X1A", 27_773_441),
]


@pytest.mark.parametrize("number, spaced", WORDS.items())
def test_word_examples(number, spaced):
    bits = spaced.replace(" ", "")
    assert encode_word_number(number) == bits
    assert decode_word_number(bits) == (number, "")


@pytest.mark.parametrize(
    "first, last, width",
    [
        (0, 6, 4),
        (7, 69, 8),
        (70, 636, 12),
        (637, 5_739, 16),
        (5_740, 51_666, 20),
        (51_667, 465_009, 24),
    ],
)
def test_word_row_edges(first, last, width):
    assert len(encode_word_number(first)) == len(encode_word_number(last)) == width
    assert len(encode_word_number(last + 1)) == width + 4


def test_word_round_trips():
    rng = random.Random(1)
    numbers = [rng.randrange(262_144) for _ in range(20_000)]
    numbers += [rng.getrandbits(80) for _ in range(1_000)]
    for number in numbers:
        tail = "".join(rng.choices("01", k=rng.randrange(9)))
        assert decode_word_number(encode_word_number(number) + tail) == (number, tail)


@pytest.mark.parametrize(
    "bits", ["", "000", "0111", "01110111", "0111000", "000x", "0_10", " 001", "+001", "01112"]
)
def test_word_decode_refuses(bits):
    with pytest.raises(ValueError):
        decode_word_number(bits)


def test_word_encode_refuses_negative():
    with pytest.raises(ValueError):
        encode_word_number(-1)


@pytest.mark.parametrize("call, number", CALLS)
def test_call_examples(call, number):
    packed = number, call.endswith("/P")
    assert pack_callsign(call) == packed
    assert unpack_callsign(*packed) == call


def random_call(rng: random.Random) -> str:
    def letters(low: int, high: int) -> str:
        return "".join(rng.choices(ascii_uppercase, k=rng.randint(low, high)))

    digit = rng.choice(digits)
    match rng.randrange(6):
        case 0:
            call = letters(1, 1) + digit
        case 1:
            call = letters(1, 1) + rng.choice(digits) + digit
        case 2:
            call = rng.choice(digits) + letters(1, 1) + digit
        case 3:
            call = letters(2, 2) + digit
        case 4:
            call = "3DA0"
        case _:
            call = "3X" + letters(0, 1) + digit
    call += letters(0, 3)
    # 3D0... and Q<letter>... are the on-air spellings of 3DA0 and 3X<letter>
    if call.startswith("3D0") or (call[0] == "Q" and call[1] in ascii_uppercase):
        return random_call(rng)
    return call + rng.choice(["", "/P"])


def test_call_round_trips():
    rng = random.Random(2)
    for _ in range(50_000):
        call = random_call(rng)
        packed = pack_callsign(call)
        assert packed is not None, call
        assert 0 <= packed[0] < 262_177_560
        assert unpack_callsign(*packed) == call


def test_every_reported_number_repacks():
    rng = random.Random(3)
    found = 0
    for _ in range(100_000):
        number, portable = rng.getrandbits(28), rng.random() < 0.5
        if (call := unpack_callsign(number, portable)) is not None:
            found += 1
            assert pack_callsign(call) == (number, portable)
    assert found > 50_000


@pytest.mark.parametrize("alias, call", [("3D0AB", "3DA0AB"), ("QA1AB", "3XA1AB")])
def test_on_air_spelling_reads_back_as_the_real_prefix(alias, call):
    assert pack_callsign(alias) == pack_callsign(call)
    assert unpack_callsign(*pack_callsign(alias)) == call


@pytest.mark.parametrize(
    "call",
    [
        "", "/P", "K", "1", "11A", "ABC", "K1ABCD", "KAA1A", "W9XYZ/9", "W9XYZ/P/P",
        "W9XYZ/M", "P/W9XYZ", "K1AB1", " K1ABC", "K1ABC ", "K1ABC\n", "K1 BC", "k1abc",
        "K\u0661ABC", "3XAB1A", "3DA0ABCD",
    ],
)  # fmt: skip
def test_pack_refuses(call):
    assert pack_callsign(call) is None


def test_unpack_refuses():
    gap = pack_callsign("K1ABC")[0] + (26 - 1) * 27  # "K1A C"
    for number in (-1, 0, gap, 262_177_560, 262_177_561, 2**28 - 1, 2**28):
        assert unpack_callsign(number) is None, number
        assert unpack_callsign(number, True) is None, number
