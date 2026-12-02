# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""TEXT grammar completeness and generated cross-table continuation cases."""
import pytest

from hfmodem.kestrel.coding.crc import crc16_genibus
from hfmodem.kestrel.vara import compression as C
from hfmodem.tests.kestrel.test_compression import packed


@pytest.mark.parametrize('symbols,escapes', [
    (C.LINE_SYMBOLS, []), (C.SYMBOLS, [C.ESC]),
    (C.SFI_SYMBOLS, [C.SFI_ESC]),
    (C.SID_SYMBOLS, [C.SID_ESC, C.SID_COMMENT]),
    (C.WORD_SYMBOLS, [C.WORD_ESC]), (C.NUMBER_SYMBOLS, [C.NUMBER_ESC]),
    (C.FW_SYMBOLS, [C.FW_ESC, C.FW_SPACE]),
])
def test_every_nonraw_dictionary_is_a_complete_prefix_code(symbols, escapes):
    codes = list(symbols)+escapes
    assert len(codes) == len(set(codes))
    assert not any(a != b and b.startswith(a) for a in codes for b in codes)
    assert sum(2**-len(code) for code in codes) == 1


def test_sfi_date_continuations_and_prose_escape_at_each_symbol_boundary():
    # Each pair names the state after its atom, independently of decoder state.
    units = [('0011', 3), ('0110', 3), ('0101', 3), ('11110', 3),
             ('1001', 3), ('0101', 3), ('11100', 3),
             ('101', 3), ('0110', 3), ('00', 3), ('101', 3), ('0101', 3),
             ('00', 3), ('1100', 3), ('0110', 3), ('0101', 3), ('1000', 3),
             ('11110', 3), ('11111', 3), ('1000', 3), ('01001', 3),
             ('11100', 3), ('1100', 3), ('0111', 0),
             (C.PROSE, 1), (C.BYTE_CODES[97], 1)]
    expected = b'{SFI = 123 On 2026-10-20 12:34:56 UTC}\r\na'
    for split in range(1, len(units)+1):
        first = packed('000'+''.join(code for code, _ in units[:split]))
        first_data = C.decode_text(first)
        assert first_data.error is None
        second = packed(f'{units[split-1][1]:03b}'+''.join(
            code for code, _ in units[split:]))
        second_data = C.decode_text(second)
        assert second_data.error is None
        assert first_data.data+second_data.data == expected
    assert C.decode_text(packed('011'+'01000'+C.BYTE_CODES[97])).data == b'a'


@pytest.mark.parametrize('header,literal', [
    ('010', b'[RMS Express-'), ('0010', b'RMS Trimode '),
    ('100010', b'[RMS Relay-'), ('1010111', b'[BPQ-'),
])
def test_sid_headers_suffix_variants_and_numeric_transitions(header, literal):
    bits = ('000'+header+'011'+'11'+'011'+'1011011'
            +'0010'+C.NUMBER_CODES[ord('2')]+C.NUMBER_CODES[13]
            +'1000111'+'10000'+'10101100'+C.FW_CODES[ord('N')]+C.FW_CODES[13])
    result = C.decode_text(packed(bits))
    assert result.error is None
    assert result.data == literal+b'1.1-B2FWIHM$]\r;PQ: 2\r;FR:\r\nde N\r'


def test_new_prose_phrases_change_to_callsign_and_line_tables():
    bits = ('001'+'10000110'+C.BYTE_CODES[97]+'01010010'+'101101111'
            +'111010011'+'110111000'+'1011110010'+'01010001'
            +C.FW_CODES[ord('N')]+C.FW_CODES[13]
            +'101010'+'10000'+'1000110'+'01100100'+'01010'
            +C.PROSE+'101101101'+C.PROSE+'010100000')
    result = C.decode_text(packed(bits))
    assert result.error is None
    assert result.data == (
        b'Welcome to the a RMS Trimode RMS Relay'
        b'forwarded to the recipient via HF radio through the Internet  //WL2K '
        b' minutes remaining with N\r;WL2K-Radio/Internet_Network\r\n'
        b'*** IS0GRB\r Connected to CMS\r >\r')


def test_sid_space_returns_to_prose_and_standalone_cr_starts_a_new_line():
    result = C.decode_text(packed('100'+'1001110'+C.BYTE_CODES[97]
                                 +C.BYTE_CODES[13]+'1110'+'1001000'+'1111'))
    assert result.error is None and result.data == b' a\r[WL2K-\rFF\r'


@pytest.mark.parametrize('table,tail', [
    ('011', '0100'), ('000', '10001'), ('100', '101100'),
])
def test_new_table_truncations_preserve_the_damage_latch(table, tail):
    receiver = C.ReceiveCompression('TEXT')
    data, error = receiver.feed(packed(table+tail), C.TEXT_FLAG, True)
    assert error and receiver.damaged and data == b''
    assert receiver.feed(b'later plain bytes', 0x82, True) == (b'', None)


def test_previously_unknown_prose_leaf_is_now_a_verified_literal():
    result = C.decode_text(bytes.fromhex('29b8ff'))
    assert result.error is None and result.data == b'a through the Internet '


def test_the_eight_books_hold_515_codes():
    coded = (len(C.LINE_SYMBOLS) + len(C.SYMBOLS) + 1 + len(C.SFI_SYMBOLS) + 1
             + len(C.SID_SYMBOLS) + 2 + len(C.WORD_SYMBOLS) + 1
             + len(C.NUMBER_SYMBOLS) + 1 + len(C.FW_SYMBOLS) + 2)
    assert (coded, coded + 256) == (259, 515)


# CRC-clean TEXT overs heard on air between other stations: payload, field, CRC.
@pytest.mark.parametrize('frame,text', [
    ('15b7d7eea9993e63e6319e7f', b'56 I bet it '),
    ('2fb1295f87fc48b0ec315de7', b' directional - '),
    ('3823afe2f3d439ec382dc600', b'Dipol 1:1 -'),
    ('2f0475fc5e2e59b0ff2991f8', b' Dipol LW\r\n'),
    ('3ceda462fd64b3269f312813', b'nd all the bes'),
    ('3eb70d856e0e33aaff310c7e', b't!\r\nDE I'),
    ('39b763e1a5f619b0addac7abce76bff515f749ebb1f0cb76f6fc3eee687cfcdbb1f0c6fb7748d856daa73b'
     'b6758a72d9f4f49e57dd27aec7c32ddbdbf0fbb9a1f3f36ec7c35cdcfbf3615b6a9ef49757b09aa2c7dd5e'
     'c5885e57dd27aec7c32ddbdbf0fbb7a1ef73eec7c35cdc33615b8db588f13fc1f7c87903ab90a4a78b957d'
     'd27b14b8adaf',
     b'4|458\r\nAPRS Bots.txt|2026-04-14|1509\r\nBand_plan_text.txt|2026-04-14|5416\r\n'
     b'Battery Capacity Chart.txt|2026-02-21|548\r\nEAM Monitoring Reference.txtL'),
])
def test_on_air_overs_decode(frame, text):
    frame = bytes.fromhex(frame)
    assert crc16_genibus(frame[:-2]) == int.from_bytes(frame[-2:], 'big')
    assert frame[-3] & C.TEXT_FLAG
    assert C.decode_text(frame[:-3]) == C.Decoded(text)
