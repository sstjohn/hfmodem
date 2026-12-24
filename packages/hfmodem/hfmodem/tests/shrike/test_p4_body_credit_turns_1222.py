# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A BODY's byte-zero credit across our own turn.

V27 to a BODY grants the turn and leaves its bytes owed (row 14); X27 takes
them. Recorded gateways sent new bytes after taking our data behind either
word, but an equal text there cannot be told from an owed one behind V27.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hfmodem.shrike import p4frame
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.shrike.test_p4turn import FS, machine

LINE = b'73\r'
HEAD = bytes(range(65, 96))


def packet(kind, at, data, status):
    width = 31 if kind == Kind.BODY else 40
    frame = p4frame.decode_field(p4frame.encode_field(
        data.ljust(width, b'\x1e'), p4frame.Status.from_byte(status)), data_bytes=width)
    obs = Observation(kind, FS, 0, at, at, .796 if kind == Kind.BODY else 3.28, 0., .8, frame=frame)
    return RegisteredObservation(
        obs, Registered.ENRICHED if kind == Kind.BODY else Registered.NEW)


class Link:
    """Our keys on the 1.25 s raster, the peer's packets 0.925 s behind them."""

    def __init__(self):
        self.turn, self.queue = machine(data='body', breakin='stock')
        self.turn._opening = self.turn._opening_source = False
        self.turn._receive_epoch = 1
        self.received = []
        self.turn.adapter.host = SimpleNamespace(deliver=self.received.append,
                                                 supervisor=lambda *a: None)

    @property
    def delivered(self):
        return b''.join(self.received)

    def key(self, kind, *, payload=b'', state=State.ISS_DATA_ACK, **fields):
        turn = self.turn
        at = turn.last.stream_sample + round(1.25*FS) if turn.last else 5*FS
        if payload:
            self.queue.on_host_data(payload)
            assert turn.outbox.transfer(40) == payload
        turn.state = state
        turn._next = Proposal(kind, at, payload=payload, state=state, **fields)
        turn.keyed()
        turn._data_packet = turn.last if payload else None

    def hear(self, reg, at, span, word=None):
        self.at = at
        due = at + round(self.turn.t[reg.observation.kind]*FS)
        self.turn.observe(replace(reg, responds_to=self.turn.last.stream_sample),
                          now=at + round(span*FS))
        proposal = self.turn.decide(due - self.turn.lead)
        if word is not None:
            assert proposal.kind == Kind.WORD
            self.turn._next = replace(proposal, word=word)
        if proposal is not None:
            self.turn.keyed()

    def reply(self, kind, data, status, word=None):
        at = self.turn.last.stream_sample + round(.925*FS)
        self.hear(packet(kind, at, data, status), at, .85, word)

    def word(self, name, *, provisional=False, replaced=None):
        at = self.turn.last.stream_sample + round(.925*FS)
        obs = Observation(Kind.WORD, FS, 0, at, at, .24, 0., .9, word=name, score=.99,
                          provisional=provisional)
        self.turn.observe(RegisteredObservation(
            obs, Registered.CONFIRMED if replaced else Registered.NEW, replaced,
            responds_to=self.turn.last.stream_sample), now=at + round(.31*FS))
        return obs

    def short(self, value):
        at = self.at + round(1.25*FS)
        obs = Observation(Kind.SHORT, FS, 0, at, at, .758, 0., .8, value=value, header='B',
                          walsh_peak=64, placed=True)
        self.hear(RegisteredObservation(obs, Registered.NEW), at, .79)

    def long(self, data, status):
        at = self.at + round(1.25*FS)
        self.hear(packet(Kind.LONG, at, data, status), at, 3.3)


def after_our_mail(answer):
    link = Link()
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.reply(Kind.BODY, LINE, 0, answer)
    assert link.delivered == LINE
    link.turn._heard = 'V27'
    link.key(Kind.NORMAL, payload=b'mail', status=1)
    link.word('X27')
    assert not link.turn.outbox.inflight
    return link


@pytest.mark.parametrize('answer,delivered', [('X27', LINE + LINE), ('V27', LINE)])
def test_an_equal_body_after_our_mail_is_new_unless_v27_left_it_owed(answer, delivered):
    link = after_our_mail(answer)
    link.key(Kind.NORMAL, status=0x42)
    link.reply(Kind.BODY, LINE, 0)
    assert link.delivered == delivered


@pytest.mark.parametrize('answer,delivered', [('X27', LINE + LINE), ('V27', LINE)])
def test_an_equal_announced_head_after_our_mail_is_new_unless_owed(answer, delivered):
    link = after_our_mail(answer)
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.reply(Kind.BODY, b'', 0x40)
    link.short(13)
    link.short(61)
    link.long(LINE + b'more', 0x61)
    assert link.delivered == delivered + b'more'


@pytest.mark.parametrize('payload', [b'', b'mail'])
def test_a_body_repeated_behind_a_key_the_peer_did_not_take_arrives_once(payload):
    # VE3KPG-80 12-20 15:43Z: FS Y at 103.420 and again behind our v48.
    link = Link()
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.reply(Kind.BODY, b'FS Y\r', 0)
    if payload:
        link.key(Kind.NORMAL, payload=payload, status=1)
        link.word('Z27')
        assert link.turn.outbox.arq._outbuf or link.turn.outbox.inflight
    link.key(Kind.SHORT, value=48, header='A', state=State.ISS_LADDER)
    link.reply(Kind.BODY, b'FS Y\r', 0)
    assert link.delivered == b'FS Y\r'


@pytest.mark.parametrize('counter', range(4))
def test_a_body_at_any_counter_behind_our_grant_owns_its_restart(counter):
    link = Link()
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.key(Kind.WORD, word='V27', state=State.IRS_ANSWER, purpose='peer-grant')
    link.reply(Kind.BODY, HEAD, counter)
    after = (counter + 1) % 4
    link.short(60 + after)
    link.long(HEAD + b'tail', 0x60 + after)
    assert link.delivered == HEAD + b'tail'


def test_an_untaken_body_repeats_its_own_bytes_and_new_text_waits():
    turn, queue = machine(data='long', breakin='stock')
    turn._opening = turn._opening_source = False
    sent = []
    for text in (b'one\r', b'two\r'):
        queue.on_host_data(text)
        turn._requeue()
        turn._first_data = True
        turn._data(5*FS + len(sent)*round(1.25*FS), State.ISS_DATA_ACK, Kind.BODY)
        sent.append(turn.keyed().payload)
    assert sent == [b'one\r', b'one\r']
    turn._data_packet = turn.last
    turn._commit_data('X27')
    queue.on_host_data(b'three\r')
    turn._first_data = True
    turn._data(9*FS, State.ISS_DATA_ACK, Kind.BODY)
    assert turn.keyed().payload == b'two\rthree\r'


def test_the_whole_read_of_u27_to_the_last_rung_follows_the_ladders_exit():
    link = Link()
    turn = link.turn
    link.queue.on_host_data(b'x' * 40)
    turn.state = State.ISS_LADDER
    turn._turn_body, turn._turn_values, turn.ladder = turn.last, (52,), ()
    turn._next = Proposal(Kind.SHORT, 5*FS, value=52, header='A', state=State.ISS_LADDER)
    turn.keyed()
    assert turn.last.value == 52
    turn._take_form(Kind.CHIRP)
    turn._turn_body = None
    assert turn.state == State.ISS_LADDER and turn.ladder == ()
    link.word('U27')
    assert turn.link_events[-1]['word'] == 'U27'


def test_a_copy_behind_our_lost_x27_is_answered_afresh():
    # The copy shows the first X27 went unread; V27 to the copy leaves it owed.
    link = Link()
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.reply(Kind.BODY, LINE, 0, 'X27')
    link.reply(Kind.BODY, LINE, 0, 'V27')
    link.turn._heard = 'V27'
    link.key(Kind.NORMAL, payload=b'mail', status=1)
    link.word('X27')
    link.key(Kind.NORMAL, status=0x42)
    link.reply(Kind.BODY, LINE, 0)
    assert link.delivered == LINE


def test_an_empty_request_leaves_a_body_owed():
    link = Link()
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.reply(Kind.BODY, LINE, 0, 'V27')
    link.key(Kind.NORMAL, status=0x41)
    link.reply(Kind.BODY, b'', 0x40)
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.reply(Kind.BODY, LINE, 0)
    assert link.delivered == LINE


def test_a_data_body_behind_our_data_counter_is_taken():
    link = Link()
    link.key(Kind.BODY, payload=b'mail', status=0, state=State.IRS_BREAKIN,
             purpose='counter-body')
    link.reply(Kind.BODY, LINE, 0)
    assert link.delivered == LINE
    assert (link.turn.last.kind, link.turn.last.word) == (Kind.WORD, 'X27')
    assert link.turn.state == State.IRS_ANSWER
    assert link.turn.outbox.queued and not link.turn.outbox.inflight


def test_a_new_body_behind_a_repeated_x27_arrives_once():
    # Row 1: a peer that heard only the repeat of our X27 sends its next body.
    link = Link()
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    for data in (LINE, LINE, b'next\r', b'next\r'):
        link.reply(Kind.BODY, data, 0, 'X27')
    assert link.delivered == LINE + b'next\r'


@pytest.mark.parametrize('text', [LINE, b'more\r'])
def test_a_body_after_the_peers_next_counted_packet_is_new(text):
    link = Link()
    link.key(Kind.BODY, payload=b'mail', status=0, state=State.IRS_BREAKIN,
             purpose='counter-body')
    link.reply(Kind.BODY, LINE, 0)
    link.reply(Kind.NORMAL, b'', 0x41)
    link.reply(Kind.BODY, b'', 0x40)
    link.reply(Kind.BODY, text, 0)
    assert link.delivered == LINE + text


@pytest.mark.parametrize('read,delivered', [(True, LINE), (False, LINE + LINE)])
def test_an_equal_body_behind_an_unread_slot_is_delivered(read, delivered):
    # Reading the peer's request shows it missed our X27; reading nothing does not.
    link = Link()
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.reply(Kind.BODY, LINE, 0, 'X27')
    if read:
        link.reply(Kind.BODY, b'', 0x40)
    link.key(Kind.BODY, status=0x40, state=State.IRS_BREAKIN)
    link.reply(Kind.BODY, LINE, 0)
    assert link.delivered == delivered


def test_an_equal_long_after_the_body_was_read_again_is_new():
    link = Link()
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.key(Kind.WORD, word='V27', state=State.IRS_ANSWER, purpose='peer-grant')
    link.reply(Kind.BODY, LINE, 0)
    for _ in range(2):
        link.short(13)
        link.short(60)
        link.long(LINE, 0x42)
        link.reply(Kind.BODY, b'', 0x40)
    assert link.delivered == LINE + LINE


def test_settling_leaves_a_partly_matched_restart_its_bytes():
    link = Link()
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.reply(Kind.BODY, LINE, 0)
    adapter = link.turn.adapter
    credit = adapter._receipts[adapter._active]
    credit.state, credit.cursor, credit.held = 'matching', 2, LINE[:2]
    assert not adapter.settle()
    assert credit.live and credit.held == LINE[:2]


@pytest.mark.parametrize('fill', [False, True])
def test_the_counted_packet_behind_our_x27_carries_the_next_bytes(fill):
    # Row 13: an equal text there, or in a long after it, is new.
    link = Link()
    link.key(Kind.BODY, status=0x40, state=State.ISS_GRANT)
    link.reply(Kind.BODY, LINE, 0, 'X27')
    link.reply(Kind.NORMAL, b'' if fill else LINE, 0x41)
    if fill:
        link.short(13)
        link.short(60)
        link.long(LINE, 0x42)
    assert link.delivered == LINE + LINE
