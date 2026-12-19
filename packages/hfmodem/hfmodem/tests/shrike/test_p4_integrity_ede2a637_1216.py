# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Registered
from hfmodem.tests.shrike.test_p4turn import machine, word


def keyed_pair():
    modem, arq = machine(data='long', normal_long=True, speed_ladder=True,
                         breakin='stock', prekey_lead=0, response_late_s=.130)
    arq.on_host_data(b'A' * 40 + b'B' * 40 + b'C' * 160)
    modem.data_kind = Kind.BODY
    modem._first_data = False
    modem._heard = 'X27'
    modem.counter = 1
    modem._data(2434774)
    first = modem.keyed()
    assert first.status == 1 and first.payload == b'A' * 40

    partial = word('V27', 2483903, partial=True, responds_to=first.stream_sample)
    modem.observe(partial, now=2494294)
    successor = modem.keyed()
    assert successor.stream_sample == 2494774
    assert successor.status == 2 and successor.payload == b'B' * 40
    return modem, arq, first, partial, successor


@pytest.mark.parametrize('name,weak,outcome', [
    ('V27', True, Registered.CONFIRMED),
    ('X27', False, Registered.CONTRADICTED),
], ids=['recorded-weak', 'disagreeing-control'])
def test_successor_ack_retires_both_loans_after_weak_predecessor_confirmation(name, weak, outcome):
    # Rule 3: hfinterop ede2a637, watterson-good 0 dB,
    # takes c1/c2 once at these samples. No stock tape covers disagreement.
    modem, arq, first, partial, successor = keyed_pair()
    confirmation = word(name, 2483902, outcome=outcome,
                        replaced=partial.observation, answered=successor.stream_sample,
                        responds_to=first.stream_sample)
    confirmation = replace(confirmation, observation=replace(confirmation.observation, weak=weak))
    modem.observe(confirmation, now=2533273)
    assert arq.tx_acked_bytes == 0 and modem.outbox.inflight == first.payload
    partial_successor = word('X27', 2543895, partial=True,
                             responds_to=successor.stream_sample)
    modem.observe(partial_successor, now=2554294)
    if not weak:
        modem.silence(2554294)
    retry = modem.keyed()
    assert retry.stream_sample == 2554774
    # Class B / audit 5, coordinator FAILDOWN: the keyed successor
    # owns this retry; weak predecessor confirmation retires neither loan.
    # ede2a637 is our channel fixture, with no stock rollback tape.
    expected_retry = successor
    assert (retry.kind, retry.status, retry.payload, retry.repeat) == (
        expected_retry.kind, expected_retry.status, expected_retry.payload, True)
    modem.observe(word('X27', 2543895, outcome=Registered.CONFIRMED,
                       replaced=partial_successor.observation, answered=retry.stream_sample,
                       responds_to=successor.stream_sample), now=2593273)
    assert arq.tx_acked_bytes == 80
    assert modem._data_ahead is None
    assert arq._buffer_raw == 160
    following = modem.keyed()
    assert (following.stream_sample, following.status, following.payload) == (
        2614774, 3, b'C' * 40)
    # Class B, FAILDOWN, row 12: the c3
    # normal's step-down goes behind v10 (c0); retired c1/c2 stay retired.
    assert modem._step_down(4294774)
    assert (modem._next.stream_sample, modem._next.kind, modem._next.value) == (
        4294774, Kind.SHORT, 10)
    assert not modem.outbox.inflight and bytes(arq._outbuf) == b'C' * 160
    assert arq.tx_acked_bytes == 80


def test_strong_predecessor_confirmation_keeps_the_ordinary_successor_transfer():
    # Rule 3 / rows 1-2: the strong-word control keeps ede2a637's exact slots.
    modem, arq, first, partial, successor = keyed_pair()
    modem.observe(word('V27', 2483902, outcome=Registered.CONFIRMED,
                       replaced=partial.observation, answered=successor.stream_sample,
                       responds_to=first.stream_sample), now=2533273)
    assert arq.tx_acked_bytes == 40 and modem.outbox.inflight == successor.payload
    assert modem._data_packet is successor and modem._data_ahead is None
    partial_successor = word('X27', 2543895, partial=True,
                             responds_to=successor.stream_sample)
    modem.observe(partial_successor, now=2554294)
    following = modem.keyed()
    assert (following.stream_sample, following.status, following.payload) == (
        2554774, 3, b'C' * 40)
    modem.observe(word('X27', 2543895, outcome=Registered.CONFIRMED,
                       replaced=partial_successor.observation, answered=following.stream_sample,
                       responds_to=successor.stream_sample), now=2593273)
    assert arq.tx_acked_bytes == 80 and arq._buffer_raw == 160
    assert modem.outbox.inflight + bytes(arq._outbuf) == b'C' * 160


def test_unchanged_successor_word_keeps_only_its_owed_bytes_in_the_rollback_slot():
    # Rule 3: an unchanged word cannot retire the successor.
    # No stock tape covers this control of ede2a637's weak confirmation.
    modem, arq, first, partial, successor = keyed_pair()
    confirmation = word('V27', 2483902, outcome=Registered.CONFIRMED,
                        replaced=partial.observation, answered=successor.stream_sample,
                        responds_to=first.stream_sample)
    modem.observe(replace(confirmation, observation=replace(confirmation.observation, weak=True)),
                  now=2533273)
    modem.observe(word('V27', 2543895, responds_to=successor.stream_sample), now=2554294)
    assert arq.tx_acked_bytes == 40
    retry = modem.keyed()
    assert (retry.stream_sample, retry.status, retry.payload, retry.repeat) == (
        2554774, successor.status, successor.payload, True)
    modem._requeue()
    assert not modem.outbox.inflight
    assert bytes(arq._outbuf) == b'B' * 40 + b'C' * 160
    assert arq.tx_acked_bytes == 40 and arq._buffer_raw == 200
