# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Arm C belongs to the stock entry; every entry keeps the request after a control answer."""

import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack, word


@pytest.mark.parametrize('entry', ['stock', 'body', 'y27'])
def test_only_stock_takes_gateway_irs_when_legacy_handback_is_disabled(monkeypatch, entry):
    m, _ = machine(role='irs', data='chirp', normal_ack='parity', breakin=entry)
    ack = propose_ack(m, ack_frame(FS, b'greeting', 1))
    assert m.keyed().word == 'V27'
    # The recorded 10:13Z negative control disables the older hand-back path.
    monkeypatch.setattr(m, '_handback_seed', lambda reg, now: False)
    onset = ack.stream_sample + round(.924 * FS)
    m.observe(word('V27', onset, extent=.245, responds_to=ack.stream_sample),
              now=onset + round(.245 * FS))
    due = ack.stream_sample + round(1.25 * FS)
    if entry == 'stock':
        request = m.decide(due - m.lead)
        assert (request.kind, request.status, request.purpose) == (
            Kind.BODY, 0x40, 'gateway-irs')
    else:
        assert m._next is None
        m.silence(due - m.lead, answer_due=due)
        request = m.decide(due - m.lead)
        assert (request.kind, request.word, request.purpose) == (
            Kind.WORD, 'V27', 'repeat-request')


@pytest.mark.parametrize('entry,kind', [('body', Kind.BODY), ('y27', Kind.WORD),
                                       ('stock', Kind.BODY)])
@pytest.mark.parametrize('control', [None, 53])
def test_queued_request_after_a_non_ack_word_needs_no_ack_identity(entry, kind, control):
    m, a = machine(role='irs', data='chirp', normal_ack='parity', breakin=entry)
    a.on_host_data(b'waiting')
    m._next = Proposal(Kind.WORD, 2 * FS, word='U27' if control else 'X27',
                       state=State.IRS_ANSWER, peer_control=control)
    last = m.keyed()
    onset = last.stream_sample + round(.924 * FS)
    m.observe(word('V27', onset, extent=.245, responds_to=last.stream_sample),
              now=onset + round(.245 * FS))
    request = m.keyed()
    assert (request.kind, request.state, request.stream_sample, request.purpose) == (
        kind, State.IRS_BREAKIN, last.stream_sample + round(1.25 * FS), None)
    assert not request.payload
    assert (request.status, request.word) == (
        (0x40, None) if kind == Kind.BODY else (0, 'Y27'))
