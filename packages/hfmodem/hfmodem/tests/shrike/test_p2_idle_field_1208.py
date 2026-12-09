# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Key an empty PACTOR-2 packet byte for byte as the gateways key theirs.

Every stock empty P2 packet on file, 2026-12-07/08, is IDLE to the end of
its field with an 8-bit ASCII status: VE3KPG and KC0TPS at SL1, `1e`x5 at
0x41 (counter 1, handing the turn over); KC0TPS at SL2, `1e`x14 at 0x00;
W6IDS at SL3, `1e`x32 at 0x00. No long or SL4 empty is on file. Ours were
PACTOR-3's template, `0f 8f 87 c7 c3`, at PMC-English 0x1a, 0x5b and 0x99.

Each clip is 76,800 samples of a capture's RX stream starting at the listed
sample: VE3KPG 164935558751Z-6532ee59 at 3213360, KC0TPS 213001157575Z-75805628
at 1413300 and 4593210, W6IDS 211803706243Z-bf00617a at 1292880.
"""
from pathlib import Path
import wave

import numpy as np
import pytest

from hfmodem.shrike import arq, coding, p2rx, pactor2, spec

from .p3_arq_support import linked

FS = p2rx.FS_DEFAULT
FIXTURES = Path(__file__).with_name("fixtures")
STOCK = {
    "ve3kpg-20261208T164935-p2-idle-sl1": (1, "1e1e1e1e1e4104fd"),
    "kc0tps-20261208T213001-p2-idle-sl1": (1, "1e1e1e1e1e4104fd"),
    "kc0tps-20261208T213001-p2-idle-sl2": (2, "1e" * 14 + "006b7c"),
    "w6ids-20261208T211803-p2-idle-sl3": (3, "1e" * 32 + "00bbd2"),
}


def _stock(name):
    with wave.open(str(FIXTURES / f"{name}.wav"), "rb") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (FS, 2, 1)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768
    _, path, field, _ = p2rx.decode_expected_burst(pcm)
    return path, field


def _ours(path, seq: int, hand_over: bool) -> bytes:
    """Our empty packet at `path` as an ISS with nothing queued."""
    fsm, io = linked(role=arq.ISS)
    io.protocol = spec.Protocol.PACTOR2
    if hand_over:
        fsm.on_host_over()
    _, payload, status, _, _ = fsm._next_packet(False, payload_bytes=path.crc_bytes - 3,
                                                seq=seq, preview=True)
    assert payload == b""
    return pactor2.packet_field(payload, status, path)


def _fields(field: bytes) -> dict:
    status = field[-3]
    return {"fill": set(field[:-3]), "counter": status & spec.STATUS_SEQ,
            "type": status >> 2 & 7, "bit5": status >> 5 & 1, "bit6": status >> 6 & 1,
            "bit7": status >> 7 & 1,
            "crc": int.from_bytes(field[-2:], "little") == coding.crc16(field[:-2])}


@pytest.mark.parametrize("name", sorted(STOCK))
def test_our_receiver_reads_every_stock_empty_packet(name):
    level, field = STOCK[name]
    path, got = _stock(name)
    assert (path, got) == (pactor2.PATHS[level - 1], bytes.fromhex(field))
    assert spec.field_payload(got[:-3]) == b""


@pytest.mark.parametrize("name", sorted(STOCK))
def test_our_empty_packet_is_the_stock_one_field_by_field(name):
    path, stock = _stock(name)
    ours = _ours(path, stock[-3] & spec.STATUS_SEQ, bool(stock[-3] & spec.STATUS_CHANGEOVER))
    assert _fields(ours) == _fields(stock) == {**_fields(stock), "fill": {spec.IDLE}}
    assert ours == stock
