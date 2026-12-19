# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace

import pytest

from hfmodem.shrike.p4receiver import Emission, Kind, P4Receiver, Role
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.shrike.test_p4turn import FS, body, machine, word


@pytest.mark.parametrize('proof', ['current', 'stale', 'unread'])
def test_refined_opening_body_needs_current_read_proof(proof):
    # K4MSU 12-10 22:20Z: the confirmed Y27 at 1008557 refines to
    # 1008555 before its current CRC-valid BODY is delivered to the turn.
    onset = 20 * FS
    turn, _ = machine(breakin='stock', answer_offset=.925)
    turn._opening = True
    turn._next = Proposal(Kind.SHORT, onset - round(.925 * FS), value=38,
                          state=State.ISS_LADDER)
    sent = turn.keyed()
    rx = P4Receiver(FS, admitted=True, breakin=True)
    rx.note_emission(Emission(sent.kind, Role.ISS, sent.stream_sample, .76,
        train=True, train_root=sent.stream_sample,
        train_words=frozenset(('X27', 'T27', 'Z27', 'Y27'))))
    head = word('Y27', onset).observation
    turn.observe(rx.register(head), now=onset + round(.26 * FS))
    assert turn.state == State.IRS_ANSWER
    refined = replace(head, stream_sample=onset - 2, first_chip=head.first_chip - 2,
                      extent_s=.8)
    extension = rx.register(refined)
    if proof != 'unread':
        checked = rx.register(body(onset - 2, b'RMS greeting').observation)
        assert checked.replaced is None and checked.response_generation is not None
        if proof == 'stale':
            checked = replace(checked, response_generation=checked.response_generation - 1)
    # The reader batches the extension and BODY; BODY registration has already
    # retired the lease before either reaches the turn, as in the recording.
    turn.observe(extension, now=onset + round(.83 * FS))
    if proof != 'unread':
        turn.observe(checked, now=onset + round(.83 * FS))
    current = proof == 'current'
    # A current unread head may refine the answer clock without moving the
    # source boundary. A stale reader may move neither coordinate.
    answer_onset = onset if proof == 'stale' else onset - 2
    expected_boundary = onset - 2 if current else onset
    due = answer_onset + round(.925 * FS)
    answer = turn.decide(due - turn.lead)
    assert (answer.kind, answer.word, answer.stream_sample) == (
        Kind.WORD, 'X27' if current else 'V27', due)
    assert answer.current_slot_accepted is current
    assert (answer.ack_identity is not None) is current
    assert turn._receive_boundary == expected_boundary
