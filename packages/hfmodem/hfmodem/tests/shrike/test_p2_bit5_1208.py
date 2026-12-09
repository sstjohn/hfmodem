# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Set PACTOR-2 status bit 5 when the gateways set it.

Every stock P2 packet on file, 2026-12-07/08, carries bit 5 exactly when
more than one long field at its level waits behind it: 36 bytes at SL1 and
behind a changeover body, 76 at SL2, 156 at SL3. The queue behind each
packet is the rest of the greeting the full session decodes to. The cycle
does not enter into it: W6IDS keeps bit 5 on its long SL1 frames at 07:25Z.
The changeover bodies are `test_p2_changeover_body_1208.py`'s.

KC0TPS's SL2 run is the sharpest edge: set with 84 bytes behind, clear with
70. W6IDS at SL3 is clear with 100 behind; at SL2 set with 132. Clips are
76,800 samples of each capture's RX stream: KC0TPS 213001157575Z-75805628 at
2913240 and 3222840, W6IDS 211803706243Z-bf00617a at 932940 and 992880.
"""
from pathlib import Path
import wave

import numpy as np
import pytest

from hfmodem.shrike import arq, p2rx, pactor2, spec

from .p3_arq_support import linked

FS = p2rx.FS_DEFAULT
FIXTURES = Path(__file__).with_name("fixtures")
STOCK = {
    "kc0tps-20261208T213001-p2-sl2-minutes": (b" daily minutes", 0x21, 84),
    "kc0tps-20261208T213001-p2-sl2-remaining": (b" remaining wit", 0x02, 70),
    "w6ids-20261208T211803-p2-sl2-ybrid": (b"YBRID Winlink ", 0x22, 132),
    "w6ids-20261208T211803-p2-sl3-gateway": (b"gateway, Richmond IN.\\\r\nW9SSJ ha", 0x03, 100),
}


def _stock(name):
    with wave.open(str(FIXTURES / f"{name}.wav"), "rb") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (FS, 2, 1)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768
    _, path, field, _ = p2rx.decode_expected_burst(pcm)
    return path, field


def _ours(path, payload: bytes, behind: int, seq: int) -> bytes:
    fsm, io = linked(role=arq.ISS, long_cycle=False)
    io.protocol = spec.Protocol.PACTOR2
    fsm._ladder, fsm._sl = arq.P2_LADDER, path.level + 1
    fsm.on_host_data(payload + b"x" * behind)
    _, chunk, status, _, _ = fsm._next_packet(False, payload_bytes=path.crc_bytes - 3,
                                              seq=seq, preview=True)
    return pactor2.packet_field(chunk, status, path)


@pytest.mark.parametrize("name", sorted(STOCK))
def test_our_data_packet_sets_bit_5_as_the_gateway_did(name):
    payload, status, behind = STOCK[name]
    path, stock = _stock(name)
    assert (stock[:-3], stock[-3]) == (payload, status)
    assert _ours(path, payload, behind, status & spec.STATUS_SEQ) == stock

