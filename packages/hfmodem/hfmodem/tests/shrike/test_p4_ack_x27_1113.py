# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""An unread greeting at link-up keys V27, the register a link starts with
(w0913 493.5, k0054a 137.0)."""
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, machine, propose_ack, word
from hfmodem.tests.shrike.test_p4_unread_repeat_request_1107 import V38, decide


def key_packet(turn, at, status, kind=Kind.NORMAL):
    answer = propose_ack(turn, ack_frame(at, b'packet', status, kind))
    assert answer is not None
    turn.keyed()
    return answer


def test_opening_unread_greeting_asks_v27():
    m, _ = machine(data='body', managed_application=True)
    m.seed_opening([dict(audio_start=0, value=7), dict(audio_start=V38, value=38)], [],
                   values=(7, 38))
    at = V38 + round(.92*FS)
    m.observe(word('Y27', at, extent=.8, responds_to=V38), now=at + round(.30*FS))
    proposal = decide(m, at)
    assert (proposal.word, proposal.purpose) == ('V27', 'repeat-request')
    m.keyed()
    assert m.state == State.ISS_LADDER
