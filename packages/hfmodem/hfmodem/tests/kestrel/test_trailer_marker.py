# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The short-frame trailer's marker is the caller's CRC high byte, keyed as 1
when that byte is 0x00 or 0x14: a 0x14 marker would read as the delimiter, and
the receive rule already takes 1 for those callers  [arq.phy.vara_payload].

K0ABS hashes to 0x14 and K0AOD to 0x00; W9SSJ's f6 is keyed as it is."""
import pytest

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.tx import varaofdm_tx, varatone_tx
from hfmodem.kestrel.rx.varatone import ROWS as TONE_ROWS
from hfmodem.kestrel.vara import vara_frames as F

MARKED = [('K0ABS', 1), ('K0AOD', 1), ('W9SSJ', 0xF6)]


@pytest.mark.parametrize('caller,marker', MARKED)
def test_the_marker(caller, marker):
    assert F.trailer_marker(caller) == marker


@pytest.mark.parametrize('caller,marker', MARKED)
def test_a_short_body_keys_the_marker_and_reads_back(caller, marker):
    body = phy.vara_body(b'hello', caller, body_len=44)
    assert body[5:7] == bytes([0x14, marker])
    assert phy.vara_payload(body, caller=caller, body_len=44) == b'hello'


@pytest.mark.parametrize('caller,marker', MARKED)
def test_the_link_setup_keys_the_marker_and_is_read(caller, marker):
    frame = F.link_setup_frame(caller, '500', level=4)
    assert frame[8:10] == bytes([0x14, marker])
    assert F.is_link_setup(frame) and F.caller_from_link_setup(frame) == caller


def test_a_setup_with_the_raw_byte_is_still_read():
    """Released Kestrel keyed K0ABS's raw 0x14 there; it still connects."""
    frame = bytearray(F.link_setup_frame('K0ABS', '500', level=4))[:-2]
    frame[9] = 0x14
    frame = bytes(frame) + F.crc16_genibus(bytes(frame)).to_bytes(2, 'big')
    assert F.is_link_setup(frame)


def test_the_overlapping_close_reads_the_raw_byte():
    """A close whose trailer ran into the field: 0x14 and the caller's CRC byte
    as a kind-00 field. A keyed 1 is kind 01, so the substitution never forms it."""
    assert phy.over_is_last(bytes(42) + bytes([0x14, 0x14]), 'K0ABS')


@pytest.mark.parametrize('caller,marker', MARKED)
def test_the_ofdm_and_tone_short_frames_key_the_marker(caller, marker):
    frame = varaofdm_tx.build_frame(b'hi', 0x82, 2300, 10, caller=caller)
    assert frame[2:4] == bytes([0x14, marker])
    frame = varatone_tx.build_frame(b'hi', 0x82, TONE_ROWS[2300, 5], caller=caller)
    assert frame[2:4] == bytes([0x14, marker])
