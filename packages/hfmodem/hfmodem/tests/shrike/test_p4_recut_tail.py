# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A long taken whole whose sender, not hearing our word, cuts it shorter."""
import numpy as np
import pytest

from hfmodem.shrike import p4frame
from hfmodem.shrike.p4credit import ReceiptContext
from hfmodem.shrike.p4host import P4Host
from hfmodem.shrike.p4turn import Kind


def counted(host, counter, payload):
    frame = p4frame.Frame(payload, p4frame.Status.from_byte(0x60 | counter), 0)
    return host.accept(frame, counted=True, receipt_context=ReceiptContext(None, Kind.LONG))


@pytest.mark.parametrize('taken,cut', [(203, 141), (141, 69), (69, 40), (203, 69), (1031, 514)])
def test_bytes_past_an_unread_shorter_copy_arrive_once(taken, cut):
    source = np.random.default_rng(1222).integers(33, 127, 4000, dtype=np.uint8).tobytes()
    host = P4Host()
    got = b''.join(counted(host, k + 1, part) for k, part in enumerate(
        (source[:taken], source[cut:2 * cut], source[2 * cut:3 * cut])))
    assert got == source[:max(taken, 3 * cut)]


@pytest.mark.parametrize('text', [b' ' * 400, b'line of text\r\n' * 40])
def test_repeating_text_after_a_step_down_is_new_source(text):
    host = P4Host()
    assert counted(host, 1, text[:203]) + counted(host, 2, text[203:344]) == text[:344]
