# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Trimode's ack rule, replayed from the 11-16 and 11-21 WS8EOC arms.

IRS. The peer moves on when our word differs from the last it heard. An
unread changeover body keys the register, V27. A decoded repeat retains its
taking word (rule 3, WS8EOC-80 12-17 14:14:47Z). The tapes answer the words
keyed on the day, so these replays pin our
words up to the first that differs from them and then that every answer slot
is keyed.

ISS. V27 to our first body of a turn is the ack after a grant that was not
itself a V27 word, as at stock k0003 1460.934 after N9VC's Y27 + idle 0x40
grant (0930-0058 is the recorded tape). After a V27 grant it stays open: at 15:49Z
WS8EOC answered all eight copies with V27, and no tape shows that it read the
body (its next frames after the turn came back are empty), so a held V27
there may still be the grant word and the body is kept."""

from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_ack_x27_1113 import key_packet
from hfmodem.tests.shrike.test_p4_irs_slot_fixes_1114 import FS, keyed
from hfmodem.tests.shrike.test_p4turn import ack_frame, body, machine, word
from hfmodem.tests.shrike.test_p4_unread_repeat_request_1107 import decide

TAPES = {
    'ws8eoc-1535': 'onair-20261121T153511521152Z-4a475802-b50e-44b6-a1da-3601d73a44e2',
    'ws8eoc-1549': 'onair-20261121T154904071898Z-7a4af208-183f-437b-863f-de1265649081',
    'ws8eoc-1600': 'onair-20261121T160001007523Z-dfbf7c84-27f1-4119-9c0d-b0ce1157033e',
    'ws8eoc-2208': 'onair-20261116T220806820479Z-13ef68ca-eb46-468b-81c3-bd1c32d02229',
    've3kpg-2215': 'onair-20261116T221506901608Z-7c30f553-975e-40a6-8abb-340b191cc223',
    'k4msu-0518': 'onair-20261117T051845647451Z-926b324c-530b-4a5d-96ec-af4d5dc86288',
}


def replay(name, monkeypatch, **options):
    monkeypatch.setitem(tapes.CAPTURES, name, TAPES[name])
    return tapes.replay(name, **options)


def word_at(probe, at):
    """Our word keyed in the answer slot at `at` seconds."""
    words = [e for e in keyed(probe, at - .05, at + .05) if e['kind'] == 'word']
    assert len(words) == 1, words
    return words[0]['word']


def every_slot_keyed(probe, start, slots=8):
    for k in range(slots):
        word_at(probe, start + 1.25 * k)


def test_1535_c1_after_the_early_v27_draws_x27(monkeypatch):
    probe = replay('ws8eoc-1535', monkeypatch)
    assert word_at(probe, 18.181) == 'V27'   # the unread body's word, the register
    assert word_at(probe, 19.430) == 'X27'   # c1 at 18.510
    every_slot_keyed(probe, 20.680)


def test_1600_c1_draws_x27(monkeypatch):
    probe = replay('ws8eoc-1600', monkeypatch)
    assert word_at(probe, 20.681) == 'V27'
    assert word_at(probe, 23.180) == 'X27'   # c1 at 22.260
    every_slot_keyed(probe, 24.430)


def test_2208_c1_draws_x27(monkeypatch):
    probe = replay('ws8eoc-2208', monkeypatch)
    assert word_at(probe, 14.430) == 'V27'
    assert word_at(probe, 15.681) == 'X27'   # c1 at 14.761
    every_slot_keyed(probe, 16.931)


@pytest.mark.xfail(strict=True, reason='open: after a V27-word grant, a held V27 to our first '
                   'body may be the grant word, not proof the body was read')
def test_1549_first_body_settles_on_the_first_v27_and_the_next_packet_goes_out(monkeypatch):
    probe = replay('ws8eoc-1549', monkeypatch)
    sent = [(str(getattr(e['kind'], 'value', e['kind'])), e.get('payload'), e['at'] / FS)
            for e in keyed(probe, 30., 45.) if e['kind'] != 'word']
    body = sent[0]
    assert body[0] == 'body' and body[1]
    acks = [e for e in probe.link_events if e['event'] == 'IssAck' and e['word'] == 'V27'
            and body[2] < e['at'] / FS < body[2] + 1.25]
    assert [e['verdict'] for e in acks] == ['ack']
    assert sent[1][:2] != body[:2]


def test_ve3kpg_2215_long_chain_still_alternates(monkeypatch):
    probe = replay('ve3kpg-2215', monkeypatch)
    # Row 39 (af297043e): the second distinct clean long asks up with T27
    # where the day's V27 went; past that word the tape no longer answers ours.
    assert [word_at(probe, t) for t in (45.664, 49.414)] == ['X27', 'T27']
    for t in (53.164, 56.914):
        word_at(probe, t)


def test_k4msu_0518_long_chain_still_alternates(monkeypatch):
    probe = replay('k4msu-0518', monkeypatch)
    # Row 39 (af297043e), as above.
    assert [word_at(probe, t) for t in (46.907, 50.657)] == ['X27', 'T27']
    word_at(probe, 54.407)


def test_mid_chain_late_read_keeps_the_chain_word():
    """Past the chain start, the repeat keyed for a late-read copy did not move
    the peer, so the answer that acked it sets the next word."""
    turn, _ = machine(role='irs')
    assert key_packet(turn, FS, 0, Kind.BODY).word == 'X27'
    assert key_packet(turn, FS + 60000, 1).word == 'V27'
    at = FS + 120000
    unread = replace(body(at).observation, kind=Kind.NORMAL, frame=None)
    turn.observe(RegisteredObservation(unread, Registered.NEW))
    repeat = turn.decide(at + round(.92 * FS) - turn.lead)
    assert repeat.word == 'V27' and repeat.purpose == 'repeat-request'
    turn.keyed()
    read = ack_frame(at, b'packet', 2)
    turn.observe(replace(read, outcome=Registered.ENRICHED, replaced=unread),
                 now=at + round(1.0 * FS))
    # Class B synthetic chain: DEFERFIX / row 34, WS8EOC-80 12-17
    # 472.155 -> 479.330 forbids taking an unread later slot. Its own
    # checked same-c2 copy is the proof needed for the original X27 below.
    due = at + 60000 + round(.92 * FS)
    held = turn.held_answer(due)
    assert (held.word, held.ack_identity, held.current_slot_accepted) == ('V27', None, False)
    turn.observe(ack_frame(at + 60000, b'packet', 2), now=due - turn.lead - 1)
    late = decide(turn, at + 60000)
    assert late.word == 'X27', (late.ack_reason, late.purpose)
    turn.keyed()
    assert key_packet(turn, at + 120000, 3).word == 'V27'


def test_v27_after_a_v27_grant_keeps_the_first_body():
    m, a = machine(role='irs', data='body', managed_application=True)
    a.on_host_data(b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;' + b'B' * 200)
    m._begin_data_turn(10 * FS, grant_word='V27')
    first = m.decide(10 * FS - m.lead)
    m.keyed()
    m.observe(word('V27', first.stream_sample + round(.93 * FS), responds_to=first.stream_sample),
              now=first.stream_sample + round(1.2 * FS))
    again = m.decide(first.stream_sample + round(1.25 * FS) - m.lead)
    assert (again.kind, again.payload) == (first.kind, first.payload) and m.counter == 0


def test_a_wrapped_c0_read_late_keeps_the_chain_word():
    """The counter is mod 4: the c0 after c3 is not the chain-start packet."""
    turn, _ = machine(role='irs')
    words = [key_packet(turn, FS, 0, Kind.BODY).word]
    words += [key_packet(turn, FS + 60000 * c, c).word for c in (1, 2, 3)]
    assert words == ['X27', 'V27', 'X27', 'V27']
    at = FS + 4 * 60000
    unread = replace(body(at).observation, kind=Kind.NORMAL, frame=None)
    turn.observe(RegisteredObservation(unread, Registered.NEW))
    repeat = turn.decide(at + round(.92 * FS) - turn.lead)
    assert (repeat.word, repeat.purpose) == ('V27', 'repeat-request')
    turn.keyed()
    read = ack_frame(at, b'packet', 0)
    turn.observe(replace(read, outcome=Registered.ENRICHED, replaced=unread),
                 now=at + round(1.0 * FS))
    # The wrapped c0 has the same class B/current-copy requirement as c2
    # above; the counter wrap never licenses an unread deferred take.
    due = at + 60000 + round(.92 * FS)
    held = turn.held_answer(due)
    assert (held.word, held.ack_identity, held.current_slot_accepted) == ('V27', None, False)
    turn.observe(ack_frame(at + 60000, b'packet', 0), now=due - turn.lead - 1)
    late = decide(turn, at + 60000)
    assert late.word == 'X27'
    turn.keyed()
    assert key_packet(turn, at + 120000, 1).word == 'V27'
