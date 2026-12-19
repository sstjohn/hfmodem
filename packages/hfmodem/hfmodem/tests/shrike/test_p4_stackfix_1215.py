# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import P4Turn, State
from hfmodem.tests.shrike import test_p4_fq_close_1215 as close
from hfmodem.tests.shrike.p4_chirp_deadline_support import replay
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n


@pytest.mark.parametrize('head', [False, True])
def test_row22_request_copies_keep_the_grant_across_its_receive_epoch(head):
    # Rows 22/26 / WS8EOC-80 12-16 14:56Z: the four empty requests
    # after FQ still need V27; the following v45 is a new receiver packet.
    turn, queue = close.seed()
    epoch = turn._receive_epoch
    due = close.request(turn, head=head)
    first = turn.decide(due - turn.lead)
    assert (first.kind, first.word, first.purpose, first.stream_sample) == (
        Kind.WORD, 'V27', 'peer-grant', due)
    turn.keyed()
    assert turn._receive_active and turn._receive_epoch == epoch + 1
    for row, obs in close.packets()[1:4]:
        assert obs.frame == close.packets()[0][1].frame
        turn.observe(RegisteredObservation(obs, Registered.ENRICHED,
                     responds_to=row['responds_to']), now=row['received_at_sample'])
        due = obs.stream_sample + n(.925)
        answer = turn.decide(due - turn.lead)
        assert (answer.kind, answer.word, answer.stream_sample) == (Kind.WORD, 'V27', due)
        turn.keyed()
        assert turn._receive_epoch == epoch + 1
        assert turn.hold_slot(due + n(1.25)).word == 'V27'
    row, obs = close.packets()[4]
    assert (obs.kind, obs.value, obs.header) == (Kind.SHORT, 45, 'A')
    turn.observe(RegisteredObservation(obs, Registered.CONFIRMED), now=row['received_at_sample'])
    due = obs.stream_sample + n(.925)
    turn.silence(due - turn.lead, answer_due=due)
    answer = turn.decide(due - turn.lead)
    # Rows 33/38: a grant did not take the gateway's first idle rung.
    assert (answer.kind, answer.word, answer.stream_sample) == (Kind.WORD, 'X27', due)
    turn.keyed()
    assert turn.state == State.IRS_ANSWER and turn.close_context is None
    assert queue.tx_acked_bytes == 3 and queue._buffer_raw == 0


def test_checked_request_repeat_owns_the_1045_deferred_answer(monkeypatch):
    # Rule 1 / K4MSU-40 10-01 15:45Z: a checked copy owns its measured
    # answer phase; an unread head alone cannot move a deferred answer.
    heads, repeats = [], []
    original = P4Turn._repeat_of_deferred

    def repeated(turn, reg, now):
        obs = reg.observation
        before = turn._deferred
        old_due = before[1].get('due') if before else None
        result = original(turn, reg, now)
        if result and obs.kind == Kind.BODY and obs.stream_sample == 3616530:
            repeats.append((obs, old_due, turn._deferred[1]['due']))
        if (obs.kind == Kind.WORD and obs.stream_sample == 3616530
                and reg.outcome == Registered.CONFIRMED):
            heads.append((result, old_due, turn._deferred[1]['due'],
                          turn._deferred[1]['current_slot_accepted']))
        return result

    monkeypatch.setattr(P4Turn, '_repeat_of_deferred', repeated)
    result = replay('onair-1001-1045', stop=n(80))
    obs, old_due, due = repeats[0]
    assert heads == [(False, 3660622, 3660622, False)]
    assert old_due == 3660622 and due == 3660690
    assert due == obs.stream_sample + n(.920)
    assert obs.frame.status.byte == 0x40 and obs.frame.data == b'\x1e' * 31
    keyed, = [e for e in result['events'] if e['event'] == 'Keyed'
              and e.get('kind') == Kind.BODY and e.get('state') == State.ISS_DATA_ACK]
    assert (keyed['at'], keyed['status']) == (due, 0)
    assert bytes.fromhex(keyed['payload']) == bytes.fromhex(result['source'])[:31]
    assert result['buffered'] == len(bytes.fromhex(result['source']))
    assert not [e for e in result['events'] if e['event'] == 'Refused' and e.get('kind') == Kind.BODY]

