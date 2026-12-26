# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.harrier import message as M
from hfmodem.harrier.calls import Calls, aligned, ft8_hash, standard, unaligned

#: The example message of gen_crc14 in the article's companion files.
PUBLISHED = "00000000000000000000000000100000010011011111110011011100100010100001010000001"


def bits(text):
    return np.array([int(c) for c in text], dtype=np.uint8)


def fields(*parts):
    return bits("".join(f"{value:0{width}b}" for value, width in parts))


def call28(call):
    return int("".join(map(str, M.pack(f"CQ {call}")[29:57])), 2)


def test_the_published_example_is_a_cq():
    assert M.unpack(bits(PUBLISHED)) == M.Message("CQ K1JT FN20", "K1JT", "CQ", "FN20")
    np.testing.assert_array_equal(M.pack("CQ K1JT FN20"), bits(PUBLISHED))


def test_a_message_with_its_check_divides_by_the_polynomial():
    whole = int("".join(map(str, M.with_crc(bits(PUBLISHED)))), 2)
    n = (whole >> 14 << 19) | (whole & 0x3FFF)
    for shift in range(81, -1, -1):
        if n >> shift + 14 & 1:
            n ^= 0x6757 << shift
    assert n == 0


@pytest.mark.parametrize("fragment, value", [
    ("DE", 0), ("QRZ", 1), ("CQ", 2), ("CQ 000", 3), ("CQ 999", 1002), ("CQ A", 1004),
    ("CQ Z", 1029), ("CQ AA", 1031), ("CQ ZZ", 1731), ("CQ AAA", 1760), ("CQ ZZZ", 20685),
    ("CQ AAAA", 21443), ("CQ ZZZZ", 532443)])
def test_table_7_values(fragment, value):
    packed = M.pack(f"{fragment} K1ABC FN42")
    assert int("".join(map(str, packed[:28])), 2) == value


@pytest.mark.parametrize("text, call, to, grid", [
    ("CQ K1ABC FN42", "K1ABC", "CQ", "FN42"),
    ("CQ DX K1ABC FN42", "K1ABC", "CQ DX", "FN42"),
    ("CQ TEST K1ABC/R FN42", "K1ABC/R", "CQ TEST", "FN42"),
    ("CQ W1AW", "W1AW", "CQ", ""),
    ("K1ABC W9XYZ EN37", "W9XYZ", "K1ABC", "EN37"),
    ("K1ABC/R W9XYZ/R R EN37", "W9XYZ/R", "K1ABC/R", "EN37"),
    ("G4ABC/P PA9XYZ JO22", "PA9XYZ", "G4ABC/P", "JO22"),
    ("K1ABC W9XYZ -11", "W9XYZ", "K1ABC", ""),
    ("K1ABC W9XYZ R+09", "W9XYZ", "K1ABC", ""),
    ("K1ABC W9XYZ RRR", "W9XYZ", "K1ABC", ""),
    ("K1ABC W9XYZ RR73", "W9XYZ", "K1ABC", ""),
    ("K1ABC W9XYZ 73", "W9XYZ", "K1ABC", ""),
    ("3D2AB VK9X -01", "VK9X", "3D2AB", ""),
    ("DE W1AW FN31", "W1AW", "DE", "FN31"),
    ("CQ PJ4/K1ABC", "PJ4/K1ABC", "CQ", ""),
    ("CQ YW18FIFA", "YW18FIFA", "CQ", ""),
    ("<W9XYZ> PJ4/K1ABC RRR", "PJ4/K1ABC", "W9XYZ", ""),
    ("<PJ4/K1ABC> W9XYZ -08", "W9XYZ", "PJ4/K1ABC", ""),
    ("W9XYZ <PJ4/K1ABC> 73", "PJ4/K1ABC", "W9XYZ", ""),
    ("TNX BOB 73 GL", "", "", ""),
    ("CQ7ABC W9XYZ -11", "W9XYZ", "CQ7ABC", ""),
    ("CQ7ABC/P W9XYZ R+05", "W9XYZ", "CQ7ABC/P", ""),
    ("CQ CQ7ABC IM58", "CQ7ABC", "CQ", "IM58"),
    ("CQ 3DA0RU KG53", "3DA0RU", "CQ", "KG53"),
    ("3XA1A 3DA0RU R-07", "3DA0RU", "3XA1A", ""),
    ("K1ABC W9XYZ -50", "W9XYZ", "K1ABC", ""),
    ("K1ABC W9XYZ R-31", "W9XYZ", "K1ABC", ""),
    ("K1ABC W9XYZ -30", "W9XYZ", "K1ABC", ""),
    ("K1ABC W9XYZ +50", "W9XYZ", "K1ABC", ""),
])
def test_messages_survive_the_round_trip(text, call, to, grid):
    known = Calls("PJ4/K1ABC", "W9XYZ")
    assert M.unpack(M.pack(text), known) == M.Message(text, call, to, grid)


def test_a_hash_is_a_name_only_once_the_call_has_been_heard():
    calls = Calls()
    answer = M.pack("<PJ4/K1ABC> W9XYZ -08")
    assert M.unpack(answer, calls) == M.Message("<...> W9XYZ -08", "W9XYZ")
    M.unpack(M.pack("CQ PJ4/K1ABC"), calls)
    assert M.unpack(answer, calls).to == "PJ4/K1ABC"


def test_a_call_that_begins_with_cq_is_learnt_like_any_other():
    calls = Calls()
    M.unpack(M.pack("CQ CQ7ABC IM58"), calls)
    assert M.unpack(M.pack("<CQ7ABC> PJ4/K1ABC 73"), calls).to == "CQ7ABC"
    assert M.Message("", to="CQ DX").cq and not M.Message("", to="CQ7ABC").cq


@pytest.mark.parametrize("call,six", [("3DA0RU", "3D0RU "), ("3XA1A", "QA1A  "), ("3XY12", None)])
def test_two_prefixes_go_out_under_ones_no_station_has(call, six):
    if six is None:
        assert not standard(call)
        return
    assert aligned(call) == six and unaligned(six) == call
    assert not standard(six.strip())


def test_a_weak_report_takes_the_place_of_a_very_strong_one():
    bits = M.pack("K1ABC W9XYZ -35")
    assert int("".join(map(str, bits[59:74])), 2) == 32400 + 35 + 66
    with pytest.raises(ValueError):
        M.pack("K1ABC W9XYZ +66")


def test_contest_types_name_who_sent_them():
    k1, w9 = call28("K1ABC"), call28("W9XYZ")
    calls = Calls("KH1/KH7Z", "G4ABC", "PA9XYZ")
    for packed, text, sender in (
            (fields((k1, 28), (w9, 28), (ft8_hash("KH1/KH7Z", 10), 10), (11, 5), (1, 3), (0, 3)),
             "K1ABC RR73; W9XYZ <KH1/KH7Z> -08", "KH1/KH7Z"),
            (fields((k1, 28), (w9, 28), (0, 1), (5, 4), (0, 3), (76, 7), (3, 3), (0, 3)),
             "K1ABC W9XYZ 6A section 76", "W9XYZ"),
            (fields((w9, 28), (k1, 28), (1, 1), (0, 4), (1, 3), (21, 7), (4, 3), (0, 3)),
             "W9XYZ K1ABC R 17B section 21", "K1ABC"),
            (fields((0x123456789ABCDEF012, 71), (5, 3), (0, 3)), "123456789ABCDEF012", ""),
            (fields((0, 1), (k1, 28), (w9, 28), (0, 1), (5, 3), (8049, 13), (3, 3)),
             "K1ABC W9XYZ 579 WI", "W9XYZ"),
            (fields((1, 1), (k1, 28), (w9, 28), (1, 1), (7, 3), (13, 13), (3, 3)),
             "TU; K1ABC W9XYZ R 599 0013", "W9XYZ"),
            (fields((ft8_hash("G4ABC", 12), 12), (ft8_hash("PA9XYZ"), 22), (1, 1), (5, 3),
                    (7, 11), (((9 * 18 + 14) * 100 + 22) * 576 + 3 * 24 + 1, 25), (5, 3)),
             "<G4ABC> <PA9XYZ> R 570007 JO22DB", "PA9XYZ")):
        heard = M.unpack(packed, calls)
        assert (heard.text, heard.call) == (text, sender)


@pytest.mark.parametrize("kind", [(2, 0), (6, 0), (7, 0), (0, 6), (0, 7)])
def test_unassigned_types_are_unread(kind):
    with pytest.raises(M.Unread):
        M.unpack(fields((0, 71), (kind[0], 3), (kind[1], 3)))


def test_values_no_sender_uses_are_refused():
    k1 = call28("K1ABC")
    for packed in (fields((600000, 28), (0, 1), (k1, 28), (0, 1), (0, 1), (32401, 15), (1, 3)),
                   fields((k1, 28), (0, 1), (2, 28), (0, 1), (0, 1), (32401, 15), (1, 3)),
                   fields((k1, 28), (0, 1), (k1, 28), (0, 1), (0, 1), (32767, 15), (1, 3)),
                   fields((0, 71), (0, 6))):
        with pytest.raises(M.Impossible):
            M.unpack(packed)


@pytest.mark.parametrize("text", ["", "THIS TEXT IS TOO LONG", "HELLO, WORLD"])
def test_what_does_not_fit_is_refused(text):
    with pytest.raises(ValueError):
        M.pack(text)
