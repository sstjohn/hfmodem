# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Unbroken Z27 walks a long down two copies per form to the chirp.

K4MSU-40 12-20 04:02Z: a weak V27 left SL4 c3 keyed ahead of an unsettled
c2, and eleven Z27 answered its copies; each drew SL4 c3 again. A Z27 takes
nothing and the same bytes go at the same counter one form down, no short
between (row 11, S2 78.712 -> 82.470); each form goes twice, the second
Z27 heard for a cut lowering it (S2 X78.382 Z82.132; S3 1.850-4.350; camp
seg-0029 SL3, SL3, SL2, SL2, chirps). Synthetic onsets on the long raster.
"""
from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.tests.shrike.p4_channel_1215 import payload
from hfmodem.tests.shrike.test_p4_held_word_keeps_form_1219 import keyed_long
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4_walkdown_1219 import gateway_word
from hfmodem.tests.shrike.test_p4turn import FS, machine, word

ANSWER = 169128


def keyed_ahead_under_a_weak_take():
    turn, arq = machine(data='long', long_level=4, prekey_lead=0, response_late_s=.130)
    arq.on_host_data(payload(0, 600))
    turn.counter, turn._first_data, turn._heard = 2, False, 'X27'
    turn._data(994779)
    predecessor = turn.keyed()
    partial = word('V27', predecessor.stream_sample+ANSWER, partial=True,
                   responds_to=predecessor.stream_sample)
    turn.observe(partial, now=predecessor.stream_sample+ANSWER+10392)
    successor = turn.keyed()
    whole = word('V27', predecessor.stream_sample+ANSWER+11, outcome=Registered.CONFIRMED,
                 replaced=partial.observation, answered=successor.stream_sample,
                 responds_to=predecessor.stream_sample)
    turn.observe(replace(whole, observation=replace(whole.observation, weak=True)),
                 now=successor.stream_sample+157538)
    assert turn._data_ahead is not None and turn._data_ahead.expired
    return turn, arq, predecessor, successor


def z27(turn, partial):
    copy = turn.last
    at = copy.stream_sample+ANSWER
    if partial:
        head = word('Z27', at, partial=True, responds_to=copy.stream_sample)
        turn.observe(head, now=at+10392)
        if turn._next is None:
            turn.silence(turn._own_slot()-turn.lead)
        following = turn.keyed()
        turn.observe(word('Z27', at+11, outcome=Registered.CONFIRMED, replaced=head.observation,
                          answered=following.stream_sample, responds_to=copy.stream_sample),
                     now=following.stream_sample+960)
        return following
    turn.observe(word('Z27', at, responds_to=copy.stream_sample), now=at+11760)
    if turn._next is None:
        turn.silence(turn._own_slot()-turn.lead)
    return turn.keyed()


def form(packet):
    return (packet.kind, packet.level, packet.status & 3, len(packet.payload))


@pytest.mark.parametrize('partial', [False, True])
def test_keyed_ahead_long_walks_to_the_chirp_two_copies_per_form(partial):
    turn, arq, predecessor, successor = keyed_ahead_under_a_weak_take()
    assert form(successor) == (Kind.LONG, 4, 3, 141)
    copies = [successor] + [z27(turn, partial) for _ in range(8)]
    assert [form(c) for c in copies] == [
        (Kind.LONG, 4, 3, 141), (Kind.LONG, 4, 3, 141),
        (Kind.LONG, 3, 3, 69), (Kind.LONG, 3, 3, 69),
        (Kind.LONG, 2, 3, 40), (Kind.LONG, 2, 3, 40),
        (Kind.CHIRP, None, 3, 22), (Kind.CHIRP, None, 3, 22), (Kind.CHIRP, None, 3, 22)]
    assert all(c.payload == successor.payload[:len(c.payload)] for c in copies)
    assert arq.tx_acked_bytes == 0
    # The chirp taken settles both loans: c2 whole and c3's first 22 bytes.
    chirp = turn.last
    turn.observe(word('X27', chirp.stream_sample+ANSWER, responds_to=chirp.stream_sample),
                 now=chirp.stream_sample+ANSWER+11760)
    assert arq.tx_acked_bytes == len(predecessor.payload)+22


@pytest.mark.parametrize('partial', [False, True])
def test_held_long_walks_to_the_chirp_two_copies_per_form(partial):
    turn, queue, first = keyed_long(4, 0x63, 141.233, 'X27')
    copies = [first] + [heard(turn, gateway_word('Z27', first.stream_sample/FS+3.425+3.75*i),
                              partial) for i in range(8)]
    assert [form(c) for c in copies] == [
        (Kind.LONG, 4, 3, 141), (Kind.LONG, 4, 3, 141),
        (Kind.LONG, 3, 3, 69), (Kind.LONG, 3, 3, 69),
        (Kind.LONG, 2, 3, 40), (Kind.LONG, 2, 3, 40),
        (Kind.CHIRP, None, 3, 22), (Kind.CHIRP, None, 3, 22), (Kind.CHIRP, None, 3, 22)]
    assert all(c.payload == first.payload[:len(c.payload)] for c in copies)
    assert queue.tx_acked_bytes == 0
