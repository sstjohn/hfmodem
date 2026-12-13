# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 40 m 12-09 17:49Z: the mail client failed at 24.42 s and a 0x40 body
went out against a status 0x00 packet; the gateway then offered the turn eleven
times (normal short c2, 0x42, 34.7475-47.2475 s) and each body proposed for it
was refused under the request cooldown our Y27 at 28.1725 had started."""

from hfmodem.shrike.p4receiver import Kind
from hfmodem.shrike.p4turn import ANSWER_S, HANDBACK_REOFFER_SECONDS, LONG_ANSWER_S, State
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack

FLYING = dict(breakin='stock', answer_offset=ANSWER_S, long_answer_offset=LONG_ANSWER_S)
CYCLE = round(1.25 * FS)
C0 = round(23.4975 * FS)
ANSWER = round(ANSWER_S * FS)


def failed_client():
    m, _ = machine(role='irs', **FLYING)
    m.managed_application = True
    first = propose_ack(m, ack_frame(C0, b'411\rCMS via WS8EOC >\r', 0))
    assert (first.kind, first.word) == (Kind.WORD, 'X27')
    m.keyed()
    m.finish_application(C0 + round(.9 * FS), failure='prompt received without a remote SID')
    return m


def answers(m, statuses, *, start=1, cooldown_from=None):
    """Key every proposal that can key, one gateway packet a cycle."""
    keyed = []
    for k, status in enumerate(statuses, start):
        at = C0 + k * CYCLE
        if cooldown_from == k:
            m.next_offer_at = round(28.1725 * FS) + round(HANDBACK_REOFFER_SECONDS * FS)
        proposal = propose_ack(m, ack_frame(at, b'', status, header='A' if k == 1 else 'B'))
        assert proposal is not None and proposal.stream_sample == at + ANSWER
        assert m.can_key(proposal), (k, proposal)
        m.keyed()
        keyed.append((proposal.kind, proposal.word, proposal.status))
    return keyed


def test_a_failed_client_keeps_answering_until_the_gateway_offers_the_turn():
    m = failed_client()
    keyed = answers(m, [0x00, 0x01, 0x01, 0x01])
    assert all(kind == Kind.WORD for kind, _, _ in keyed), keyed
    assert m.state == State.IRS_ANSWER
    assert answers(m, [0x42], start=5)[-1] == (Kind.BODY, None, 0x40)
    assert m.state == State.IRS_BREAKIN


def test_an_offer_is_answered_in_its_slot_under_the_request_cooldown():
    m = failed_client()
    keyed = answers(m, [0x00] + [0x01] * 7 + [0x42] * 3, cooldown_from=9)
    assert keyed[8:] == [(Kind.BODY, None, 0x40)] * 3
