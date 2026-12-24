# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import pytest

from hfmodem.contact import slots as S
from hfmodem.kestrel.arq import phy


def test_nc3z_malformed_short_leaves_the_slot_reading_later_text():
    # 20261217T185901145516Z/console.log:444 quotes the validator error,
    # but supplies no PHY body. Recreate that rejection with a delimited next frame.
    monitor = S.SlotMonitor(14_105_000, 14_105_000, mycall='W9SSJ')
    channel = monitor._channels[0]
    evidence = S._Evidence(caller='NC3Z', text='old fragment',
                           last_chunk=('old fragment', 1, 0))
    malformed = b'no delimiter\x00'
    with pytest.raises(ValueError, match='nonfinal short frame has no delimiter'):
        phy.vara_payload(malformed, caller='NC3Z', body_len=len(malformed))
    def frame(body):
        return SimpleNamespace(frame_bytes=body + b'\x00\x00', level=1,
                               crc_ok=True, start=0)
    records = monitor._frame(channel, evidence, frame(malformed))
    assert any(record[2].kind == 'warning' and
               'nonfinal short frame has no delimiter' in record[2].text
               for record in records)
    assert evidence.text == '' and evidence.last_chunk is None
    good = phy.vara_body(b'11 de NC3Z', 'NC3Z', body_len=44)
    records = monitor._frame(channel, evidence, frame(good))
    assert any(record[2].kind == 'text' and record[2].text == '11 de NC3Z'
               for record in records)
    assert evidence.text == '11 de NC3Z'
