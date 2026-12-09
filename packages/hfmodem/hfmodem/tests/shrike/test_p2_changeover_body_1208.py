# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Key the PACTOR-2 changeover body byte for byte as the gateways key theirs.

Every stock changeover body on file, 2026-12-07/08, decodes to one of two
fields. W6IDS keys `52 4d 53 | 20 | 2a 31`: `RMS`, counter 0, 8-bit ASCII and
bit 5 up, its greeting queued behind it. KC0TPS and VE3KPG key
`1e 1e 1e | 00 | 32 0b`: IDLE fill, counter 0, 8-bit ASCII, nothing else.
Ours went out as `;FW` at 0x00 and, empty, as PACTOR-3's template at 0x98;
W6IDS and KC0TPS read the head of each and asked for the body again.

The clips hold one body each, head at the listed sample: W6IDS from
`w6ids-20261208T072542-p2-long.wav`, KC0TPS from
`kc0tps-20261207T213235-p2-turn.wav`, and VE3KPG from capture
164935558751Z-6532ee59, RX stream samples 1363380-1411380.
"""
from pathlib import Path
import wave

import numpy as np
import pytest

from hfmodem.shrike import coding, p2rx, pactor2, spec

from .p3_arq_support import linked

FS = p2rx.FS_DEFAULT
FIXTURES = Path(__file__).with_name("fixtures")
GREETING = b"RMS Trimode 1.4.4.5 Welcome to the W6IDS RMS HYBRID Winlink gateway"
STOCK = {
    "w6ids": ("w6ids-20261208T072542-p2-long.wav", 5_400, True, "524d53202a31"),
    "kc0tps": ("kc0tps-20261207T213235-p2-turn.wav", 6_060, True, "1e1e1e00320b"),
    "ve3kpg": ("ve3kpg-20261208T164935-p2-changeover.wav", 6_000, False, "1e1e1e00320b"),
}


def _stock(station):
    name, head, swapped, _ = STOCK[station]
    with wave.open(str(FIXTURES / name), "rb") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (FS, 2, 1)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768
    return p2rx.changeover_body(pcm, head, bin_pair=p2rx.CENTRE_BIN_PAIR, swapped=swapped)


def _ours(queued: bytes) -> bytes:
    """Our changeover body as an IRS with `queued` waiting, or closing if none."""
    fsm, io = linked()
    io.protocol = spec.Protocol.PACTOR2
    fsm.breakin_bytes_override = pactor2.CHANGEOVER.crc_bytes - 3
    if queued:
        fsm.on_host_data(queued)
        fsm.on_host_breakin()
    else:
        fsm.on_host_disconnect()
    payload, status = fsm.next_breakin_packet(fsm.breakin_bytes_override)
    return pactor2.changeover_field(payload, status)


def _fields(field: bytes) -> dict:
    status = field[3]
    return {"payload": spec.field_payload(field[:3]), "fill": field[:3].strip(bytes([spec.IDLE])) == b"",
            "counter": status & spec.STATUS_SEQ, "type": status >> 2 & 7,
            "bit5": status >> 5 & 1, "bit6": status >> 6 & 1, "bit7": status >> 7 & 1,
            "crc": int.from_bytes(field[4:], "little") == coding.crc16(field[:4])}


@pytest.mark.parametrize("station", sorted(STOCK))
def test_our_receiver_reads_every_gateway_changeover_body(station):
    assert _stock(station) == bytes.fromhex(STOCK[station][3])


@pytest.mark.parametrize("station, queued", [
    ("w6ids", GREETING),
    ("kc0tps", b""),
    ("ve3kpg", b""),
])
def test_our_changeover_body_is_the_stock_one_field_by_field(station, queued):
    stock, ours = _stock(station), _ours(queued)
    assert len(ours) == len(stock) == pactor2.CHANGEOVER.crc_bytes
    assert _fields(ours) == _fields(stock)
    assert ours == stock


def test_a_mail_reply_changeover_differs_from_w6ids_only_in_its_payload():
    stock, ours = _stock("w6ids"), _ours(b";FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r; W6IDS DE W9SSJ\r")
    assert ours[:3] == b";FW"
    assert {**_fields(ours), "payload": b"RMS"} == _fields(stock)
