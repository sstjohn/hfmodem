# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Text in a body that answers our turn request is delivered, whatever we key next.

K4MSU-80 12-16 00:53Z 155.86 sent its FC line in such a body, was answered with
a request, and went on with its F> line: a sender does not send it again."""
from types import SimpleNamespace

import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike.test_p4_client_turn_1125 import at, hear_body
from hfmodem.tests.shrike.test_p4_offered_turn_1128 import offered

FC, NEXT = b'FC EM 69NWV6236KKU 3217 1698 0\r', b'F> 3D\r'
# The 17 gateway bodies from 12-13 to 12-20 which our body answered.
RECORDED = [('FS Y', 0x00, b'FS Y\r'), ('FS Y offered', 0x40, b'FS Y\r'),
            ('FF', 0x00, b'FF\r'), ('FC', 0x00, FC)]


def answer_body(m, rx, data, status):
    onset = m.last.stream_sample + at(.925)
    hear_body(m, rx, onset, data.ljust(31, b'\x1e'), status)
    p = m.decide(onset + at(.925) - m.lead)
    assert p is not None
    return m.keyed()


@pytest.mark.parametrize('status,data', [r[1:] for r in RECORDED], ids=[r[0] for r in RECORDED])
@pytest.mark.parametrize('queued', [b'', b'mail ' * 20])
def test_the_text_is_delivered_once(status, data, queued):
    m, a, rx, _ = offered()
    got = []
    m.adapter.host = SimpleNamespace(deliver=got.append, supervisor=lambda *b: None)
    a._outbuf.clear()
    if queued:
        a.on_host_data(queued)
    first = answer_body(m, rx, data, status)
    assert b''.join(got) == data
    assert (first.kind == Kind.BODY) == bool(queued)
    if queued:
        answer_body(m, rx, data, status)
        assert b''.join(got) == data


def test_the_next_body_goes_on_from_there():
    m, a, rx, _ = offered()
    got = []
    m.adapter.host = SimpleNamespace(deliver=got.append, supervisor=lambda *b: None)
    assert answer_body(m, rx, FC, 0).kind == Kind.BODY
    answer_body(m, rx, NEXT, 0)
    assert b''.join(got) == FC + NEXT
