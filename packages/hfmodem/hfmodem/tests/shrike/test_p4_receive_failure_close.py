# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-80 12-20 04:05Z: a mail receive that broke closes its P4 link.

The body at 1028.916 and the long at 1031.416 that repeated it from byte 0
left an unreadable header at 04:23:39Z. The link then carried the message for
140 s more, every packet acknowledged, until 16 cycles went unread.
"""
from types import SimpleNamespace

import pytest

from hfmodem.shrike import onair
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4_downfix_1218 import irs, n
from hfmodem.tests.shrike.test_p4turn import ack_frame, word
from hfmodem.winlink import B2FSession, MailClient

PROPOSAL = b'FC EM 9O97ZIN2BCAF 12497 4669 0\rF> 01\r'
BODY = bytes.fromhex('013852653a20573953534a20504143544f52206c6f6e672074657374207669')
LONG = bytes.fromhex('013852653a20573953534a20504143544f52206c6f6e67207465737420766961'
                     '204b344d535520323032362d31322d313920303435327a00300002fae2b3d130'
                     '0000ecf57a')


def broken_receive():
    client = MailClient(B2FSession('W9SSJ', target='VE3KPG', comment=False), lambda data: None)
    client.on_link_data(b'[WL2K-5.0-B2FWIHJM$]\rCMS via VE3KPG >\r' + PROPOSAL + BODY + LONG[:20])
    assert client.session.stage == 'receiving' and not client.session.failure
    turn, queue = irs('U27', managed_application=True)
    turn.adapter.host = SimpleNamespace(deliver=client.on_link_data, supervisor=lambda *args: None)
    packet = ack_frame(n(1031.416), LONG[20:55], 1, Kind.LONG)
    due = n(1034.841)
    turn.observe(packet, now=due-turn.lead-1)
    assert client.session.receive_failed and 'unreadable SOH header' in client.session.failure
    return client, turn, queue, due


@pytest.mark.parametrize('keyed_first', [False, True])
def test_the_close_takes_the_first_answer_slot_after_the_failure(keyed_first):
    client, turn, queue, due = broken_receive()
    if keyed_first:
        # The failure can surface after its own packet's answer is chosen.
        turn.decide(due-turn.lead)
        turn.keyed()
        due += n(1.25)
    for _ in range(2):
        assert onair._p4_mail_progress(client, turn, due-turn.lead-1, drained=True)
    close = turn.decide(due-turn.lead)
    assert (close.kind, close.status, close.state) == (Kind.BODY, 0x20, State.ISS_CLOSE)
    assert 0 <= close.stream_sample-due <= n(3.75)
    turn.keyed()

    turn.observe(word('X27', close.stream_sample+n(.925), responds_to=close.stream_sample),
                 now=close.stream_sample+n(1.17))
    turn.silence(close.stream_sample+n(1.25)-turn.lead)
    final = turn.keyed()
    assert (final.kind, final.value) == (Kind.SHORT, 37)
    turn.observe(word('V27', final.stream_sample+n(.925), responds_to=final.stream_sample),
                 now=final.stream_sample+n(1.17))
    assert turn.state == State.DOWN and turn.reason == 'close acknowledged'
    assert not queue._outbuf


def test_a_mail_tick_leaves_the_armed_close_repeat_in_its_slot():
    client, turn, queue, due = broken_receive()
    queue._queue(b'FS +\r')
    onair._p4_mail_progress(client, turn, due-turn.lead-1, drained=True)
    assert not queue._outbuf
    turn.decide(due-turn.lead)
    close = turn.keyed()
    turn.silence(close.stream_sample+n(1.25)-turn.lead)
    repeat = turn._next.stream_sample
    turn.arm(repeat, now=repeat-turn.lead)
    assert turn.armed_slot == repeat
    onair._p4_mail_progress(client, turn, repeat-turn.lead+100, drained=True)
    assert turn.armed_slot == repeat
