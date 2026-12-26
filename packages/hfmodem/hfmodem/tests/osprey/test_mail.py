# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import random

import pytest

from hfmodem.winlink.lzhuf import LzhufError, compress, crc16, decompress


def test_mail_stream():
    assert crc16(b"123456789") == 0x31c3
    raw = b" "*120+random.Random(9).randbytes(35555)+b"big text "*400
    blob = compress(raw)
    assert decompress(blob, expected_size=len(raw)) == raw
    with pytest.raises(LzhufError):
        decompress(blob, expected_size=1)
    with pytest.raises(LzhufError):
        decompress(crc16(blob[2:-1]).to_bytes(2, "little")+blob[2:-1])
