# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Every session frame is one numbered code of the control codebook."""
from dataclasses import replace

import pytest

from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F


def kinds():
    found = {}
    for value in vars(F).values():
        for v in (value.values() if isinstance(value, dict) else
                  value if isinstance(value, tuple) else (value,)):
            for k in (v.values() if isinstance(v, dict) else (v,)):
                if isinstance(k, F.BurstKind):
                    found.setdefault(k.name, k)
    return list(found.values())


@pytest.mark.parametrize('kind', kinds(), ids=lambda k: k.name)
def test_every_kind_is_a_code_on_its_stream(kind):
    assert 1 <= F.control_code(kind) <= 58


@pytest.mark.parametrize('kind,meaning', [
    (F.SESSION_OVER_RESPONSE, 'ack'), (F.SESSION_INTERMEDIATE_QUERY_ANSWER, 'ack'),
    (F.SESSION_DATA_NAK_QUERY, 'nak'), (F.SESSION_LINK_SETUP_NAK, 'nak'),
    (F.SESSION_DISCONNECT_REQ, 'disconnect'), (F.SESSION_DISCONNECT_REQ_RESPONDER_SHORT, 'disconnect'),
    (F.SESSION_FINAL_ANSWER_QUERY, 'ack-request-0'), (F.SESSION_RESPONDER_IDLE, 'ack-request-0'),
    (F.SESSION_RESPONDER_IDLE_SHORT, 'ack-request-0'), (F.SESSION_RESPONDER_OVER_IDLE, 'ack-request-1'),
    (F.SESSION_ANSWER_QUERIES_SHORT[1], 'ack-request-1'),
    (F.SESSION_DRAINED, 'go-ahead'), (F.SESSION_TURN_RELEASE_RESPONDER, 'go-ahead'),
    (F.SESSION_OVER_NAK, 'nak-missed'), (F.SESSION_OVER_NAK_RESPONDER_SHORT, 'nak-missed'),
    (F.SESSION_KEEPALIVE_B, 'no-traffic'), (F.SESSION_IDLE_RESPONSE, 'no-traffic'),
    (F.SESSION_TURN_IDLE_SHORT, 'no-traffic'),
    (F.SESSION_TURN_REQUEST, 'break'), (F.SESSION_TURN_REQUEST_RESPONDER_SHORT, 'break'),
    (F.SESSION_TURN_IDLE, 'idle'), (F.SESSION_CONNECTED_ACK_SHORT, 'idle'),
    (F.CR, 'connect-request-2300'), (F.CR500, 'connect-request-500'), (F.CR2750, 'connect-request-2750'),
    (F.CONNECT_RESPONSE, 'connect-reply-2300-level-4'), (F.CONNECT_RESPONSE_500, 'connect-reply-500-level-4'),
    (F.CONNECT_RESPONSE_2750, 'connect-reply-2750-level-4'),
    (F.SESSION_CONFIRM, 'start-level-4'), (F.SESSION_KEEPALIVE_A, 'start-level-4'),
], ids=lambda v: getattr(v, 'name', v))
def test_tape_confirmed_codes_carry_their_meaning(kind, meaning):
    assert F.meaning(kind) == meaning


def test_the_confirm_family_counts_its_start_level():
    pairs = [*A._RESPONDER_CONFIRM_START_500.items(),
             *((kind, level) for level, kind in A._RESPONDER_CONFIRM_LONG_500.items())]
    assert {level for _, level in pairs} == set(range(1, 8))
    for kind, level in pairs:
        assert F.meaning(kind) == f'start-level-{level}'


@pytest.mark.parametrize('kind', [F.SESSION_RETRY_QUERY_ANSWER, F.SESSION_RESPONDER_OVER_ANSWER,
                                  F.SESSION_RETRY_QUERY_ANSWER_B, F.SESSION_DISCONNECT_FINAL])
def test_codes_no_tape_settles_carry_no_meaning(kind):
    assert F.control_code(kind) in (5, 6, 7, 46) and F.meaning(kind) is None


def test_a_position_off_the_lattice_is_no_code():
    with pytest.raises(ValueError):
        F.control_code(replace(F.SESSION_DRAINED, preadv=808))
