# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The word that takes an idle short decides the one after it.

Gateways holding the turn with nothing to send, all recorded calls to 12-24:
v12-v15 taken with T27 led to v8-v11 one counter on 49 times, with a changed
plain word to v12-v15 one counter on 47 times and to v8-v11 never, and v8-v11
taken with T27 to the normal at the same counter 24 times."""
from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State, idle_after, short_counter
from hfmodem.shrike.p4waveforms import cache_key, reachable_keys
from hfmodem.tests.shrike.test_p4_grant_ladder_1222 import heard
from hfmodem.tests.shrike.test_p4turn import FS, body, machine, short, word


class Idle:
    """Our turn from a granted 0x40 body on, with nothing to send."""

    def __init__(self, data='long', **kwargs):
        self.turn, self.queue = machine(data=data, breakin='stock', answer_offset=.925, prekey_lead=.03, **kwargs)
        turn = self.turn
        turn._opening = turn._opening_source = False
        turn._next = Proposal(Kind.BODY, 10*FS, status=0x40, state=State.IRS_BREAKIN)
        turn.keyed()
        self.keys = []
        self.answer('V27')

    def answer(self, name, *, early=True):
        turn, key = self.turn, self.turn.last
        long_cycle = key.kind in (Kind.LONG, Kind.CHIRP)
        at = key.stream_sample + round((3.425 if long_cycle else .925)*FS)
        if name is None:
            turn.silence(at + round(.295*FS))
        else:
            head = Observation(Kind.WORD, FS, 0, at, at, .24, 0., .51, word=name, score=.98,
                               provisional=True)
            if early:
                turn.observe(RegisteredObservation(head, Registered.NEW, responds_to=key.stream_sample),
                             now=at + round(.25*FS))
            whole = replace(head, provisional=False)
            turn.observe(RegisteredObservation(
                whole, Registered.CONFIRMED if early else Registered.NEW, head if early else None,
                responds_to=key.stream_sample), now=at + round(.27*FS))
            if turn._next is None:
                turn.silence(at + round(.295*FS))
        turn.decide(at + round(.295*FS))
        sent = turn.keyed()
        assert sent.stream_sample == key.stream_sample + round((3.75 if long_cycle else 1.25)*FS)
        self.keys.append(f'v{sent.value}' if sent.kind == Kind.SHORT else f'{sent.kind.value}{sent.status:02x}')
        return sent

    def run(self, words):
        for name in words.split():
            self.answer(None if name == '-' else name)
        return ' '.join(self.keys)


@pytest.mark.parametrize('words,keys', [
    # k0003 1483.060, and VE3KPG-40 12-19 22:34Z 34.4 answering ours.
    ('X27 T27 X27 T27', 'v13 v12 v11 v10 normal40'),
    # S5a 12.288: W27 takes v11 and asks for less.
    ('X27 T27 W27', 'v13 v12 v11 v14'),
    ('X27 T27 X27 W27', 'v13 v12 v11 v10 v13'),
    ('X27 W27', 'v13 v12 v15'),
    # VE3KPG-80 12-24 06:18Z: V27 to v12 held under our v11 and Z27 under the normal.
    ('X27 V27', 'v13 v12 v15'),
    # WS8EOC-40 12-12 14:33Z 49.1 keeps to these four under plain words.
    ('X27 V27 X27 V27 X27 V27', 'v13 v12 v15 v14 v13 v12 v15'),
    # VE3KPG 12-24 01:08Z 61.6: the first of v8-v11 not taken in place.
    ('X27 V27 T27 X27 T27 X27 T27', 'v13 v12 v15 v10 v14 v9 v8 normal42'),
    # VE3KPG-80 12-24 01:22Z 572.5: Z27 takes nothing.
    ('V27 X27 Z27 Z27 Z27 Z27 Z27', 'v13 v13 v12 v12 v12 v12 v12 v12'),
    # The same word and silence keep the short.
    ('X27 V27 V27 V27 - - V27 X27', 'v13 v12 v15 v15 v15 v15 v15 v15 v14'),
    # VE3KPG-80 12-20 06:04Z held V27 under v13 from 97.490.
    ('V27 V27 V27 V27 V27 V27', 'v13 v13 v13 v13 v13 v13 v13'),
    # v8-v11 nobody takes goes back.
    ('X27 T27 T27 - Z27', 'v13 v12 v11 v11 v11 v15'),
])
def test_the_word_decides_the_next_idle_short(words, keys):
    assert Idle().run(words) == keys


@pytest.mark.parametrize('flight,start,end,flown,keys', [
    # Behind the V27 that granted each idle turn. The record holds the
    # gateway's words to what was flown; ours part from it at the third short
    # of 06:18Z, the seventh key of 01:22Z and the third of 06:04Z.
    ('20261219T223413', 35, 39.5, 'X27 T27 X27 T27', 'v13 v12 v11 v10 normal40'),
    ('20261224T061852', 68, 74, 'X27 V27 V27 V27', 'v13 v12 v15 v15 v15'),
    ('20261224T012244', 570.5, 576.5, 'V27 X27 Z27 Z27 Z27', 'v13 v13 v12 v12 v12 v12'),
    ('20261220T060352', 98, 103, 'V27 V27 V27 V27', 'v13 v13 v13 v13 v13'),
])
def test_recorded_words_to_our_idle_shorts(flight, start, end, flown, keys):
    words = [w for w, _ in heard(flight, start, end)]
    assert ' '.join(words) == flown
    assert Idle().run(flown) == keys


@pytest.mark.parametrize('words,short,long', [
    ('X27', 63, (3, 0x63)), ('X27 V27', 62, (3, 0x60)), ('X27 T27', 58, (4, 0x60)),
    ('X27 T27 X27', 57, (4, 0x61)),
])
def test_bytes_queued_in_an_idle_turn_are_announced(words, short, long):
    # v13 to v60 (k0003 1461.861), v8 to v59 (S1 93.350).
    idle = Idle()
    idle.run(words)
    mail = bytes(range(33, 127))*4
    idle.queue.on_host_data(mail)
    last = idle.turn._heard
    sent = idle.answer('X27' if last != 'X27' else 'V27' if '27 V' not in words and short > 59 else 'T27')
    assert (sent.value, short_counter(sent.value)) == (short, long[1] & 3)
    sent = idle.answer('U27')
    assert (sent.kind, sent.level, sent.status) == (Kind.LONG, *long)
    assert mail.startswith(sent.payload) and sent.payload


def test_w27_to_v11_prepares_v14_or_announces_sl3_at_c0():
    idle = Idle()
    idle.run('X27 T27')
    prepared = reachable_keys(idle.turn)
    for value in (14, 58, 62):
        assert cache_key(Kind.SHORT, value=value) in prepared
    idle.queue.on_host_data(b'mail')
    assert idle.answer('W27').value == 62
    sent = idle.answer('U27')
    assert (sent.kind, sent.level, sent.status, sent.payload) == (Kind.LONG, 3, 0x40, b'mail')


@pytest.mark.parametrize('words,word,value', [('', 'X27', 52), ('X27 T27', 'W27', 54)])
def test_queued_chirps_follow_the_announcing_short_once(words, word, value):
    idle = Idle(data='chirp')
    idle.run(words)
    assert cache_key(Kind.SHORT, value=value) in reachable_keys(idle.turn)
    mail = bytes(range(33, 90))
    idle.queue.on_host_data(mail)
    assert idle.answer(word).value == value
    packets = [idle.answer(w) for w in ('U27', 'X27', 'V27')]
    counter = short_counter(value)
    assert [(p.kind, p.status) for p in packets] == [
        (Kind.CHIRP, bits | (counter + i) % 4) for i, bits in enumerate((0x60, 0x60, 0x40))]
    assert b''.join(p.payload for p in packets) == mail
    assert not idle.answer('X27').payload
    assert idle.queue.tx_acked_bytes == len(mail)


@pytest.mark.parametrize('words,keys', [('X27 U27', 'v13 v52 chirp42'),
                                        ('V27 V27 U27', 'v13 v13 v49 chirp41')])
def test_a_normal_continuation_does_not_replace_the_chirp_form(words, keys):
    idle = Idle(data='chirp')
    # X27 to a first body leaves the sender in normal shorts.
    idle.turn.data_kind, idle.turn.ladder = Kind.BODY, ()
    idle.queue.on_host_data(b'mail')
    assert idle.run(words) == keys
    assert idle.turn.last.payload == b'mail'


@pytest.mark.parametrize('kind', [Kind.BODY, Kind.NORMAL])
@pytest.mark.parametrize('words', ['X27', 'V27 V27'])
def test_queued_short_data_fills_the_normal_at_the_idle_counter(kind, words):
    idle = Idle(data='body')
    idle.turn._payload_kind = kind
    idle.queue.on_host_data(b'mail')
    idle.run(words)
    sent = idle.turn.last
    assert (sent.kind, sent.status, sent.payload) == (Kind.NORMAL, 0x41, b'mail')


@pytest.mark.parametrize('words,closes', [('X27 V27 X27', 1), ('V27 '*30, 24), ('- '*30, 3)])
def test_a_finished_application_closes_an_idle_turn(words, closes):
    idle = Idle(managed_application=True)
    idle.run('X27 V27')
    idle.turn.finish_application(idle.turn.last.stream_sample + FS//2)
    keys = []
    for name in words.split():
        keys.append(idle.answer(None if name == '-' else name))
        if keys[-1].kind == Kind.BODY:
            break
    assert (keys[-1].kind, keys[-1].status & 0x60, keys[-1].state) == (Kind.BODY, 0x20, State.ISS_CLOSE)
    assert abs(len(keys) - closes) <= 1


@pytest.mark.parametrize('words', ['X27', 'V27 V27 V27', '- - -'])
def test_a_finished_call_with_no_mail_closes_an_idle_turn(words):
    idle = Idle()
    idle.run('X27 V27')
    idle.turn.finish_application(idle.turn.last.stream_sample + FS//2)
    idle.run(words)
    assert idle.turn.last.kind == Kind.BODY and idle.turn.last.status & 0x60 == 0x20


def finished(managed=False):
    idle = Idle(managed_application=managed)
    assert idle.run('X27 V27') == 'v13 v12 v15'
    idle.turn.finish_application(idle.turn.last.stream_sample + FS//2)
    idle.keys.clear()
    return idle


@pytest.mark.parametrize('managed', [False, True])
def test_three_silent_slots_then_the_close_repeats(managed):
    turn = finished(managed).turn
    for kind, value, status, repeat in [
            (Kind.SHORT, 15, 0, True), (Kind.SHORT, 15, 0, True),
            (Kind.BODY, None, 0x20, False), (Kind.BODY, None, 0x20, True),
            (Kind.BODY, None, 0x20, True)]:
        due = turn.last.stream_sample + round(1.25*FS)
        turn.arm(due)
        p = turn.keyed()
        assert (p.stream_sample, p.kind, p.value, p.status, p.repeat) == (due, kind, value, status, repeat)
    assert not turn.close_held
    turn.silence(turn._own_slot() - turn.lead)
    assert turn.state == State.DOWN and turn.reason == 'close silence'


@pytest.mark.parametrize('name', ['V27', 'Z27'])
def test_a_word_that_leaves_the_short_starts_three_silent_slots_again(name):
    assert finished().run(f'- {name} - - -') == 'v15 v15 v15 v15 body20'


@pytest.mark.parametrize('name', ['X27', 'T27', 'W27', 'U27'])
def test_a_word_that_takes_the_short_still_draws_the_close(name):
    assert finished().run(f'- {name} - -') == 'v15 body20 body20 body20'


def test_y27_in_the_second_slot_gets_its_answer():
    idle = finished()
    assert idle.run('-') == 'v15'
    turn = idle.turn
    at = turn.last.stream_sample + round(.925*FS)
    turn.observe(word('Y27', at, responds_to=turn.last.stream_sample), now=at + round(.27*FS))
    turn.silence(turn._own_slot() - turn.lead)
    assert turn.decide(turn._own_slot() - turn.lead) is None
    for slot in range(4):
        due = at + round((.925 + 1.25*slot)*FS)
        if turn.decide(due - turn.lead) is None:
            turn.silence(due - turn.lead, answer_due=due)
        p = turn.keyed()
        assert (p.stream_sample, p.kind, p.word) == (due, Kind.WORD, 'V27')


@pytest.mark.parametrize('text', ['queued', 'lent', 'held', 'waiting'])
def test_unconfirmed_text_holds_the_short(text):
    idle = Idle()
    if text == 'waiting':
        idle.queue.payload_ledger.accept(b'mail')
    else:
        idle.queue.on_host_data(b'mail')
        if text in ('lent', 'held'):
            assert idle.turn.outbox.transfer() == b'mail'
        if text == 'held':
            idle.turn.outbox.hold()
    idle.turn.finish_application(idle.turn.last.stream_sample + FS//2)
    assert idle.run('- - - - -') == 'v13 v13 v13 v13 v13 v13'
    assert idle.queue.payload_ledger.unconfirmed == b'mail'


def test_an_unread_normal_holds_the_short():
    idle = finished()
    assert idle.run('-') == 'v15'
    turn = idle.turn
    start = turn.last.stream_sample
    at = start + round(.925*FS)
    burst = Observation(Kind.NORMAL, FS, 0, at, at, .84, 0., .9, placed=True)
    turn.observe(RegisteredObservation(burst, Registered.NEW), now=at + round(.84*FS))
    assert turn.decide(at + round(.895*FS)) is None
    for slot in range(2, 7):
        due = start + round(slot*1.25*FS)
        turn.silence(due - turn.lead)
        p = turn.keyed()
        assert (p.stream_sample, p.kind, p.value) == (due, Kind.SHORT, 15)


def test_an_unanswered_short_blocks_the_close():
    idle = finished()
    assert idle.run('- -') == 'v15 v15'
    turn = idle.turn
    at = turn.last.stream_sample + round(.925*FS)
    turn._hold_control(short(at, 13), Proposal(Kind.WORD, at + round(.925*FS), word='T27',
                                             peer_control=13))
    assert idle.run('-') == 'v15 v15 v15'


def test_x27_takes_a_repeated_close():
    idle = finished()
    assert idle.run('- - - - X27') == 'v15 v15 body20 body20 v37'
    turn = idle.turn
    at = turn.last.stream_sample + round(.925*FS)
    turn.observe(word('V27', at, responds_to=turn.last.stream_sample))
    assert turn.state == State.DOWN and turn.reason == 'close acknowledged'


@pytest.mark.parametrize('data,status,answer', [(b'mail', 0, 'X27'), (b'', 0x40, 'V27')])
def test_peer_body_behind_a_repeated_close(data, status, answer):
    idle = finished()
    assert idle.run('- - - -') == 'v15 v15 body20 body20'
    turn = idle.turn
    at = turn.last.stream_sample + round(.925*FS)
    reg = replace(body(at, data, status), responds_to=turn.last.stream_sample)
    turn.observe(reg, now=at + round(.8*FS))
    due = at + round(.925*FS)
    turn.decide(due - turn.lead)
    p = turn.keyed()
    assert (p.stream_sample, p.kind, p.word, p.state) == (due, Kind.WORD, answer, State.IRS_ANSWER)


def test_unfinished_silence_offers_the_turn_after_thirty_copies():
    idle = Idle()
    assert idle.run('- '*30).split() == ['v13']*30 + ['normal41']


def test_a_word_that_never_changes_draws_the_offer_and_a_refused_offer_the_short():
    idle = Idle()
    idle.run('V27 '*30)
    assert idle.keys == ['v13']*30 + ['normal41']
    idle.keys.clear()
    assert idle.run('Z27 Z27 Z27 X27') == 'normal41 normal41 v13 v12'


def test_plain_words_never_lead_up():
    for value in range(12, 16):
        assert idle_after(value, 'X27') >= 12 > idle_after(value, 'T27') >= 8
