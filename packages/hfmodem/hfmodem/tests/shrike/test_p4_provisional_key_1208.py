# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A word ends about 80 ms before the packet it admits, so that packet keys on
the word's provisional read and the whole read settles it afterwards.

k0003: U27 1477.137 and the long 1477.460, T27 1487.737 and the hand-back
1488.061, X27 1468.111 and the next long 1468.437. S1: V27 111.730 and the
next normal short 112.050. No tape shows a sender whose two reads of one word
disagree; the withdrawals below are the smallest that keep every slot keyed."""
import pytest

from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.shrike.p4turn import LONG_BYTES, Proposal, State
from hfmodem.tests.shrike.test_p4_step_down_1208 import TEXT, answer, long, sending, silent
from hfmodem.tests.shrike.test_p4turn import FS, machine, word

CYCLE = round(1.25 * FS)
LONG_CYCLE = round(3.75 * FS)


def heard(m, name, *, whole=None, keyed=False):
    """A provisional read of the word to our last packet; then, with `whole`,
    the whole read, before our next key or after it."""
    sent = m.last
    at = sent.stream_sample + round((3.4 if sent.kind == Kind.LONG else .92) * FS)
    partial = word(name, at, partial=True, responds_to=sent.stream_sample)
    m.observe(partial, now=at + round(.215 * FS))
    if whole is None:
        return
    answered = m.keyed().stream_sample if keyed else None
    m.observe(word(whole, at, outcome=Registered.CONFIRMED if whole == name
                   else Registered.CONTRADICTED, replaced=partial.observation,
                   answered=answered, responds_to=sent.stream_sample),
              now=at + round(.25 * FS))


def last_rung():
    m, a, _ = sending(data='long')
    v60 = answer(m, 'X27')
    assert v60.value == 60
    return m, a, v60


def test_the_long_keys_on_the_provisional_read_of_the_last_rungs_word():
    m, a, v60 = last_rung()
    heard(m, 'U27')
    sl3 = m.keyed()
    assert (sl3.kind, sl3.payload) == (Kind.LONG, TEXT[:LONG_BYTES[3]])
    assert sl3.stream_sample - v60.stream_sample == CYCLE


@pytest.mark.parametrize('keyed', [False, True])
def test_a_whole_read_that_agrees_leaves_the_long_as_keyed(keyed):
    m, a, v60 = last_rung()
    heard(m, 'U27', whole='U27', keyed=keyed)
    sl3 = m.last if keyed else m.keyed()
    assert (sl3.kind, sl3.stream_sample - v60.stream_sample) == (Kind.LONG, CYCLE)
    assert m._data_packet is sl3 and m.outbox.inflight == sl3.payload
    assert not [e for e in m.link_events if e['event'] == 'ladder-exit-unconfirmed']


def test_a_whole_read_that_disagrees_before_the_key_keys_the_rung_again():
    # The whole read is the X27 that drew v60, so v60 goes again with header B
    # (S2 10.282, 11.532).
    m, a, v60 = last_rung()
    heard(m, 'U27', whole='X27')
    again = m.keyed()
    assert (again.kind, again.value, again.header) == (Kind.SHORT, 60, 'B')
    assert again.stream_sample - v60.stream_sample == CYCLE
    assert bytes(a._outbuf) == TEXT and not m.outbox.inflight
    sl3 = answer(m, 'U27')
    assert (sl3.kind, sl3.payload) == (Kind.LONG, TEXT[:LONG_BYTES[3]])


def test_a_whole_read_that_disagrees_after_the_key_leaves_the_long_to_repeat():
    m, a, v60 = last_rung()
    heard(m, 'U27', whole='V27', keyed=True)
    sl3 = m.last
    assert sl3.kind == Kind.LONG and m.state == State.ISS_DATA and m.close_context is None
    assert [e['word'] for e in m.link_events if e['event'] == 'ladder-exit-unconfirmed'] == ['V27']
    again = silent(m)
    assert (again.kind, again.payload, again.repeat) == (Kind.LONG, sl3.payload, True)
    assert again.stream_sample - sl3.stream_sample == LONG_CYCLE
    after = answer(m, 'X27')
    assert (after.kind, after.status & 3) == (Kind.LONG, (sl3.status + 1) & 3)
    assert after.payload == TEXT[LONG_BYTES[3]:2 * LONG_BYTES[3]]


def test_a_word_never_read_whole_leaves_the_keyed_long_on_its_raster():
    m, a, v60 = last_rung()
    heard(m, 'U27')
    sl3 = m.keyed()
    again = silent(m)
    assert (again.kind, again.payload, again.repeat) == (Kind.LONG, sl3.payload, True)
    assert again.stream_sample - sl3.stream_sample == LONG_CYCLE
    assert m.outbox.inflight == sl3.payload and m.close_context is None


def test_a_long_the_driver_cannot_key_gives_the_slot_after_back_to_the_rung():
    m, a, v60 = last_rung()
    heard(m, 'U27')
    m.refused('waveform not prepared')
    assert m.state == State.ISS_LADDER and bytes(a._outbuf) == TEXT and not m.outbox.inflight
    again = silent(m)
    assert (again.kind, again.value, again.header) == (Kind.SHORT, 60, 'B')


def idle_turn():
    m, a = machine(data='long')
    m._idle_turn(0, Proposal(Kind.BODY, 0, status=0x40))
    m.keyed()
    for value, name in ((12, 'X27'), (11, 'T27'), (10, 'X27')):
        assert answer(m, name).value == value
    return m, m.last


def test_the_hand_back_keys_on_the_provisional_read_of_the_word_to_v10():
    m, v10 = idle_turn()
    heard(m, 'T27')
    offer = m.keyed()
    assert (offer.kind, offer.status, offer.payload) == (Kind.NORMAL, 0x40, b'')
    assert offer.stream_sample - v10.stream_sample == CYCLE


def test_a_refusal_read_whole_before_the_hand_back_keys_v10_again():
    m, v10 = idle_turn()
    heard(m, 'T27', whole='Z27')
    again = m.keyed()
    assert (again.kind, again.value, again.header) == (Kind.SHORT, 10, 'B')
    assert again.stream_sample - v10.stream_sample == CYCLE and m.state == State.ISS_LADDER


def first_long():
    m, a, _ = sending(data='long')
    sl3 = long(m, 3, 0)
    return m, a, sl3


def test_the_next_long_keys_on_the_provisional_read_and_commits_on_the_whole_one():
    m, a, sl3 = first_long()
    heard(m, 'X27')
    ahead = m.keyed()
    assert (ahead.kind, ahead.status & 3) == (Kind.LONG, 1)
    assert ahead.payload == TEXT[LONG_BYTES[3]:2 * LONG_BYTES[3]]
    assert ahead.stream_sample - sl3.stream_sample == LONG_CYCLE
    assert m._data_packet is sl3 and m.outbox.inflight == sl3.payload and not a.tx_acked_bytes


def test_a_whole_read_after_the_next_long_keyed_commits_the_one_before_it():
    m, a, sl3 = first_long()
    heard(m, 'X27', whole='X27', keyed=True)
    ahead = m.last
    assert a.tx_acked_bytes == len(sl3.payload)
    assert m._data_packet is ahead and m.outbox.inflight == ahead.payload
    after = answer(m, 'V27')
    assert (after.status & 3, after.payload) == (2, TEXT[2 * LONG_BYTES[3]:3 * LONG_BYTES[3]])


def test_a_whole_read_before_the_key_decides_the_slot_alone():
    m, a, sl3 = first_long()
    heard(m, 'X27', whole='X27')
    ahead = m.keyed()
    assert (ahead.status & 3, ahead.stream_sample - sl3.stream_sample) == (1, LONG_CYCLE)
    assert a.tx_acked_bytes == len(sl3.payload) and m._data_packet is ahead
    m, a, sl3 = first_long()
    heard(m, 'X27', whole='U27')
    again = m.keyed()
    assert (again.payload, again.repeat) == (sl3.payload, True)
    assert again.stream_sample - sl3.stream_sample == LONG_CYCLE and not a.tx_acked_bytes


def test_a_whole_read_that_disagrees_after_the_key_sends_the_unacknowledged_long_again():
    m, a, sl3 = first_long()
    heard(m, 'X27', whole='U27', keyed=True)
    ahead = m.last
    assert not a.tx_acked_bytes and m._data_packet is sl3 and m.outbox.inflight == sl3.payload
    again = silent(m)
    # Rule 1 / rows 6-7, flutter cells 2b249479/949ba5b8 and
    # test_p4_rollback_raster_1215: the keyed successor owns the retry raster;
    # both loans remain. No stock tape covers contradictory late reads.
    assert (again.payload, again.status, again.repeat) == (ahead.payload, ahead.status, True)
    assert again.stream_sample - ahead.stream_sample == LONG_CYCLE
    assert not a.tx_acked_bytes
    assert m._data_packet is sl3 and m.outbox.inflight == sl3.payload
    assert m._data_ahead is not None and m._data_ahead.expired
    after = answer(m, 'X27')
    assert (after.status & 3, after.payload) == (1, ahead.payload)


def test_the_next_normal_short_keys_on_the_provisional_read():
    m, a = machine(data='body')
    a.on_host_data(TEXT)
    m._begin_data_turn(0)
    m.keyed()
    c1 = answer(m, 'X27')
    heard(m, 'V27', whole='V27', keyed=True)
    c2 = m.last
    assert (c2.kind, c2.status, c2.payload) == (Kind.NORMAL, 2, TEXT[71:111])
    assert c2.stream_sample - c1.stream_sample == CYCLE
    assert m._data_packet is c2 and a.tx_acked_bytes == 71
