# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Stock IRS posture needs ready data; control answers need a confirmed run."""

import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack, word


@pytest.mark.parametrize('entry', ['stock', 'body', 'y27'])
def test_ready_mail_uses_stock_gateway_request_or_legacy_breakin(entry):
    m, a = machine(role='irs', data='chirp', breakin=entry)
    ack = propose_ack(m, ack_frame(FS, b'greeting', 1))
    # The first packet draws X27 off the link-up V27 (k0003 1456.911).
    assert m.keyed().word == 'X27'
    a.on_host_data(b'complete mail reply')
    onset = ack.stream_sample + round(.924 * FS)
    m.observe(word('V27', onset, extent=.245, responds_to=ack.stream_sample),
              now=onset + round(.245 * FS))
    due = ack.stream_sample + round(1.25 * FS)
    if entry == 'stock':
        request = m.decide(due - m.lead)
        assert (request.kind, request.status, request.purpose) == (
            Kind.BODY, 0x40, 'gateway-irs')
    else:
        request = m.decide(due - m.lead)
        assert (request.kind, request.word, request.status, request.purpose) == (
            (Kind.BODY, None, 0x40, None) if entry == 'body'
            else (Kind.WORD, 'Y27', 0, None))
    assert request.state == State.IRS_BREAKIN and request.stream_sample == due


@pytest.mark.parametrize('entry,kind', [('body', Kind.BODY), ('y27', Kind.WORD),
                                       ('stock', Kind.BODY)])
@pytest.mark.parametrize('control', [None, 53])
def test_single_non_ack_word_requests_only_for_legacy_entries(entry, kind, control):
    m, a = machine(role='irs', data='chirp', breakin=entry)
    a.on_host_data(b'waiting')
    m._next = Proposal(Kind.WORD, 2 * FS, word='U27' if control else 'X27',
                       state=State.IRS_ANSWER, peer_control=control)
    last = m.keyed()
    onset = last.stream_sample + round(.924 * FS)
    m.observe(word('V27', onset, extent=.245, responds_to=last.stream_sample),
              now=onset + round(.245 * FS))
    if entry == 'stock':
        assert m._next is None  # One control/unknown word is not a completed turn.
        return
    request = m.keyed()
    assert (request.kind, request.state, request.stream_sample, request.purpose) == (
        kind, State.IRS_BREAKIN, last.stream_sample + round(1.25 * FS), None)
    assert not request.payload
    assert (request.status, request.word) == (
        (0x40, None) if kind == Kind.BODY else (0, 'Y27'))
