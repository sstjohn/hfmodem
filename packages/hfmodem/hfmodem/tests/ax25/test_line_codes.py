# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""HDLC, FX.25 and IL2P against the figures their specifications print."""
import random

import pytest

from hfmodem.ax25 import fx25, hdlc, il2p
from hfmodem.ax25.frame import ui_frame
from hfmodem.core import reedsolomon

#: IL2P draft 0.6, "Example Encoded Packets": without the sync word, with the check.
IL2P = {
    '96 82 64 88 8A AE E4 96 96 68 90 8A 94 6F 81':
        '26 57 4D 57 F1 D2 A8 F0 6A F2 7B AD 23 BD C0 7F 00 1D 2B',
    '86 A2 40 40 40 40 60 96 96 68 90 8A 94 FF 03 F0':
        '6A EA 9C C2 01 11 FC 14 1F DA 6E F2 53 91 BD 47 6C 54 54',
    '96 82 64 88 8A AE E4 96 96 68 90 8A 94 65 B8 CF 30 31 32 33 34 35 36 37 38':
        '26 13 6D 02 8C FE FB E8 AA 94 2D 6A 34 43 35 3C 69 9F 0C 75 5A 38 A1 7F A5 DA D8 F6 EA '
        '57 37 3D B1 2A B0 DE 44 A8 20 D0 1D 5A 2B 38',
}


def flipped(bits, places):
    out = list(bits)
    for place in places:
        out[place] = '10'[int(out[place])]
    return ''.join(out)


def heard(bits, exact=True):
    reader = il2p.Reader(exact)
    return reader.frame(bits[:reader.needs]) if reader.header(bits) else None


@pytest.mark.parametrize('raw,wire', IL2P.items())
def test_il2p_example_frames(raw, wire, monkeypatch):
    raw, wire = bytes.fromhex(raw), bytes.fromhex(wire)
    assert heard(il2p.bits_of(wire)) == raw
    assert heard(il2p.encode(raw)[il2p.SYNC_BITS:]) == raw
    monkeypatch.setattr(il2p, 'SIXTEEN', 0)
    assert il2p.encode(raw) == il2p.bits_of(b'\xf1\x5e\x48' + wire)


def test_il2p_tells_older_receivers_that_every_block_has_sixteen_check_bytes():
    head = il2p.unscrambled(il2p.bytes_of(il2p.encode(ui_frame('N0CALL', 'CQ', b'hello')))[3:16])
    assert head[0] >> 7 == 1


def test_il2p_hamming_tables():
    assert il2p.HAMMING == (0x0, 0x71, 0x62, 0x13, 0x54, 0x25, 0x36, 0x47,
                            0x38, 0x49, 0x5a, 0x2b, 0x6c, 0x1d, 0x0e, 0x7f)
    assert il2p.UNHAMMING[:16] == (0, 0, 0, 3, 0, 5, 14, 7, 0, 9, 14, 11, 14, 13, 14, 14)


@pytest.mark.parametrize('raw', [
    ui_frame('N0CALL-7', 'APRS', b'x' * 500),
    ui_frame('N0CALL', 'CQ', b'by way of others', ('WIDE1-1', 'WIDE2-1')),
    ui_frame('N0CALL', 'CQ', bytes(range(240)))])
def test_il2p_carries_long_and_relayed_frames(raw):
    assert heard(il2p.encode(raw)[il2p.SYNC_BITS:]) == raw


def test_il2p_check_admits_what_the_blocks_alone_would_not():
    bits = il2p.encode(ui_frame('N0CALL', 'CQ', b'hello'))[il2p.SYNC_BITS:]
    one = flipped(bits, [3])
    assert heard(one) == heard(bits) is not None
    raw = bytes.fromhex(next(iter(IL2P)))
    bare = flipped(il2p.encode(raw)[il2p.SYNC_BITS:], [3])
    assert heard(bare) == raw
    assert heard(bare[:-32] + '0' * 32) is None


def test_fx25_tags():
    assert [fx25.TAGS[code] for code in sorted(fx25.TAGS)] == [
        0xB74DB7DF8A532F3E, 0x26FF60A600CC8FDE, 0xC7DC0508F3D9B09E, 0x8F056EB4369660EE,
        0x6E260B1AC5835FAE, 0xFF94DC634F1CFF4E, 0x1EB7B9CDBC09C00E, 0xDBF869BD2DBB1776,
        0x3ADB0C13DEAE2836, 0xAB69DB6A543188D6, 0x4A4ABEC4A724B796]
    assert fx25.TAGS[1].to_bytes(8, 'little').hex() == '3e2f538adfb74db7'


@pytest.mark.parametrize('check', [16, 32, 64])
def test_fx25_corrects_and_an_ordinary_receiver_reads_it(check):
    raw = ui_frame('N0CALL', 'CQ', b'the quick brown fox')
    bits = fx25.encode(raw, check=check)
    assert hdlc.frames(bits) == [raw]
    code = next(c for c, value in fx25.TAGS.items() if hdlc.bits_of(value.to_bytes(8, 'little')) == bits[:64])
    block = bits[64:]
    assert len(block) == fx25.block_bits(code)
    spread = [8 * i + 3 for i in range(check // 2)]
    assert fx25.decode(code, flipped(block, spread)) == [raw]
    assert fx25.decode(code, flipped(block, spread + [8 * check])) == []


def test_hdlc_round_trip_and_damage():
    raw = ui_frame('N0CALL', 'CQ', b'\xff\x7e\x00\xff\xff')
    bits = hdlc.framed(raw)
    assert hdlc.FLAG not in bits[8:-8] and hdlc.frames(bits + bits) == [raw, raw]
    assert hdlc.frames(flipped(bits, [60])) == []
    assert hdlc.nrzi('0110') == '0001'


@pytest.mark.parametrize('first', [0, 1])
@pytest.mark.parametrize('check', [2, 16, 32, 64])
def test_reed_solomon_corrects_half_its_check_bytes(first, check):
    rng = random.Random(check)
    data = rng.randbytes(40)
    sent = bytearray(data + reedsolomon.parity(data, check, first))
    for place in rng.sample(range(len(sent)), check // 2):
        sent[place] ^= rng.randrange(1, 256)
    assert reedsolomon.correct_sent(bytes(sent), check, first) == (data, check // 2)
