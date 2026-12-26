# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.tests.shrike import test_p4_ws8eoc_0524_1216 as w05
from hfmodem.tests.shrike.test_p4_late_answer_1215 import read_word
from hfmodem.tests.shrike.test_p4_slot_api_1216 import ledger
from hfmodem.tests.shrike.test_p4_slotrc3_1216 import receiving, take_short


def test_w05_slot_recovery_owns_its_form_before_unchanged_words_and_unread_slots():
    # Rows 2-3/46, WS8EOC 05:24Z: BODY continuation precedes the
    # 7303863/7363877 receiver run; the first actual recovery key owns
    # the form. The gateway repeats v45 on B at 147.814 and 149.064 s.
    turn, queue = receiving(False)
    turn.data_kind, turn.ladder = Kind.BODY, ()
    for at, completed in ((7095093, 7135529), (7155083, 7195474), (7215105, 7255535)):
        take_short(turn, at, completed)
        turn.keyed()
    audio = w05.recording()[1]
    for at, completed, due, value, header in (
            (7303863, 7317147, 7319505, None, None),
            (7363877, 7377194, 7379505, None, None),
            (7423890, 7437000, 7439505, 13, 'A'),
            (7483875, 7497000, 7499505, 13, 'B'),
            (7543898, 7557000, 7559505, 13, 'B')):
        obs = read_word(audio, at, -3.4)
        assert obs.word == 'V27'
        turn.arm(due, now=due-turn.lead)
        before = ledger(turn, queue)
        answer = turn.replace(due, [(RegisteredObservation(obs, Registered.NEW,
            responds_to=turn.last.stream_sample), completed)], now=completed,
            publishable=lambda: True)
        assert ledger(turn, queue) == before
        if value is None:
            assert (answer.kind, answer.word) == (Kind.WORD, 'X27')
        else:
            assert (answer.kind, answer.value, answer.header, answer.stream_sample) == (
                Kind.SHORT, value, header, due)
        turn.keyed()
    # VE3KPG 2026-12-24 06:18Z: silence keeps the idle short for 30 copies.
    first = 7439505
    for copy in range(3, 30):
        due = first + copy * 60000
        turn.arm(due, now=due-turn.lead)
        answer = turn.keyed()
        assert (answer.kind, answer.value, answer.header, answer.stream_sample) == (
            Kind.SHORT, 13, 'B', due)
    for copy, header in enumerate('ABB', start=30):
        due = first + copy * 60000
        turn.arm(due, now=due-turn.lead)
        answer = turn.keyed()
        assert (answer.kind, answer.status, answer.header, answer.stream_sample) == (
            Kind.NORMAL, 0x41, header, due)
    assert queue.tx_acked_bytes == 0 and turn.close_context is None
