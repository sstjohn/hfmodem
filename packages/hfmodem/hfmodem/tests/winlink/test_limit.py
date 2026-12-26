# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The clock that ends a mail call: it counts from the last sign of life from the peer."""
import argparse

import pytest

from hfmodem.tests.winlink.test_progress import Wire
from hfmodem.winlink import MailLimit, compose, summarize
from hfmodem.winlink.limit import MAIL_CAP_S, MAIL_STALL_S, seconds


@pytest.fixture
def clock():
    return [0.]


def outbox():
    return [compose('W9SSJ', 'N0CALL', 'one', bytes(range(256)), mid='OWN000000001'),
            compose('W9SSJ', 'N0CALL', 'two', bytes(range(256)), mid='OWN000000002')]


def limited(wire, clock, seconds=300):
    return MailLimit(wire.meter, seconds, clock=lambda: clock[0])


def test_a_slow_exchange_outlasts_the_limit_many_times_over(clock):
    wire = Wire(outbox=outbox())
    limit = limited(wire, clock)
    while not wire.client.traffic.done:
        clock[0] += 100
        assert limit.left() > 0
        wire.step(60)
    assert clock[0] > 4 * 300


def test_a_link_that_moves_nothing_is_ended_and_the_screen_says_what_is_left(clock):
    wire = Wire(outbox=outbox())
    limit = limited(wire, clock)
    while not (wire.client.traffic.outgoing[0][4] == 'sent'
               and wire.meter.read().outgoing[0].confirmed):
        wire.step()
        limit.left()
    clock[0] += 299
    wire.client.poll()                          # our own idle, which nobody answers
    assert limit.left() == 1
    clock[0] += 1
    assert limit.left() <= 0
    said = limit.report()
    assert 'mail: nothing heard from N0CALL for 300 s — closing the link (sending, ' in said
    assert 'bytes not yet acknowledged by N0CALL)' in said
    assert 'mail: OWN000000001 stays in the outbox: N0CALL had accepted it (FS ' in said
    assert 'mail: OWN000000002 stays in the outbox: N0CALL had accepted it (FS ' in said


def test_a_repeat_request_is_a_sign_of_life(clock):
    wire, naks = Wire(outbox=outbox()), [0]
    limit = MailLimit(wire.meter, 240, heard=lambda: naks[0], clock=lambda: clock[0])
    for _ in range(5):
        clock[0] += 200
        naks[0] += 1
        assert limit.left() == 240
    clock[0] += 240
    assert limit.left() <= 0


def test_a_peer_that_only_answers_is_given_seven_minutes(clock):
    wire, heard = Wire(outbox=outbox()), [0]
    limit = MailLimit(wire.meter, 600, heard=lambda: heard[0], clock=lambda: clock[0])
    clock[0] += 100
    limit.restart()
    while limit.left() > 0:
        clock[0] += 10
        heard[0] += 1
    assert clock[0] == 100 + MAIL_STALL_S
    assert 'mail: N0CALL answers, but no mail has moved for 7 minutes — closing the link (' in limit.report()


def test_a_fade_that_clears_leaves_time_to_resume(clock):
    wire, heard = Wire(outbox=outbox()), [0]
    limit = MailLimit(wire.meter, 600, heard=lambda: heard[0], clock=lambda: clock[0])
    clock[0] += 550
    heard[0] += 1
    assert limit.left() == 600


@pytest.mark.parametrize('moves', ['received', 'acknowledged', 'stage'])
def test_one_byte_or_a_new_stage_within_seven_minutes_keeps_the_call(clock, moves):
    wire, heard = Wire(outbox=outbox()), [0]
    limit = MailLimit(wire.meter, 600, heard=lambda: heard[0], clock=lambda: clock[0])
    while clock[0] < MAIL_CAP_S - 10:
        clock[0] += 10
        heard[0] += 1
        if clock[0] % (MAIL_STALL_S - 10) == 0:
            if moves == 'received':
                wire.client.delivered += 1
            elif moves == 'acknowledged':
                wire.confirmed += 1
            else:
                wire.client.traffic = wire.client.traffic._replace(stage=str(clock[0]))
        assert limit.left() > 0
    clock[0] += 10
    assert limit.left() <= 0
    assert '60-minute limit' in limit.reason


@pytest.mark.parametrize('text', ['0', '-5', '0.0', 'nan'])
def test_a_limit_of_no_time_is_refused(text):
    with pytest.raises(argparse.ArgumentTypeError, match='more than 0 seconds'):
        seconds(text)
    assert seconds('300') == 300 and str(seconds('300')) == '300' and seconds('1.5') == 1.5


def test_a_call_that_keeps_moving_ends_at_the_cap_and_says_so(clock):
    wire = Wire(outbox=outbox())
    limit = limited(wire, clock)
    while limit.left() > 0:
        clock[0] += 200
        wire.client.delivered += 1
    assert clock[0] == MAIL_CAP_S
    assert 'the 60-minute limit of one mail call was reached' in limit.report()


def test_only_a_gateway_contact_names_the_cms():
    wire = Wire(outbox=outbox()[:1])
    while not wire.session.sent_mids:
        wire.step()
    wire.session.remote_sid = '[RMS Express-1.7.17.0-B2FHM$]'
    assert 'N0CALL has not confirmed the whole message' in summarize(wire.session)
    wire.session.proposals[0].confirmed = True
    assert 'N0CALL has the message' in summarize(wire.session)
    assert 'CMS' not in summarize(wire.session)
    wire.session.remote_sid = '[WL2K-5.0-B2FWIHJM$]'
    assert 'delivery unconfirmed by the CMS' in summarize(wire.session)
