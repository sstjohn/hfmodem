# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which P4 keys take the calibrated answer lead (12-11 witness flights).

A peer times its replies from our packets as it hears them, so a raster of
our own only has to stay regular; a key timed from a peer onset carries the
rig's delay in full. K4MSU 23:26Z keyed a led ladder after an unled probe and
the gateway read none of three v38 copies; WS8EOC 23:22Z led the probe off
the P1 raster and drew no P4 answer.
"""
from types import SimpleNamespace

import pytest

from hfmodem.shrike import onair
from hfmodem.shrike.p4receiver import Kind
from hfmodem.tests.shrike.test_tx_latency_correction import _Stream, _key

FS = onair.FS
LEAD = round(.030 * FS)
CYCLE = round(1.25 * FS)
ANSWER = round(.925 * FS)
GRANT = round(.325 * FS)
PROBE = 10 * FS
# The gateway's word as heard: our key + 0.925 + the air's own 37 ms.
SKEW = round(.037 * FS)


def lead(kind, at, last_at, last_lead):
    return onair._p4_raster_lead(kind, at, last_at, last_lead, LEAD)


def test_ladder_repeats_continue_the_probe_raster_with_no_lead():
    at, taken = PROBE, 0
    for n in (1, 2, 3):
        due = PROBE + n * CYCLE
        taken = lead(Kind.SHORT, due, at, taken)
        assert taken == 0
        at = due


def test_answer_words_and_requests_take_the_lead():
    peer = PROBE + ANSWER + SKEW
    assert lead(Kind.WORD, peer + ANSWER, PROBE, 0) == LEAD
    # A request on a whole cycle of an unled packet is still a word.
    assert lead(Kind.WORD, PROBE + 2 * CYCLE, PROBE, 0) == LEAD


def test_a_body_answering_a_peer_packet_takes_the_lead():
    counter = PROBE + GRANT + SKEW
    assert lead(Kind.BODY, counter + ANSWER, PROBE, 0) == LEAD


def test_first_packet_after_a_grant_and_the_sender_packets_behind_it_keep_the_lead():
    request = 40 * FS
    granted = request + CYCLE + ANSWER + SKEW
    first = granted + GRANT
    taken = lead(Kind.SHORT, first, request, LEAD)
    assert taken == LEAD
    at = first
    for kind in (Kind.SHORT, Kind.NORMAL, Kind.NORMAL, Kind.BODY):
        due = at + CYCLE
        taken = lead(kind, due, at, taken)
        assert taken == LEAD
        at = due
    # A long cycle is three short ones.
    assert lead(Kind.LONG, at + 3 * CYCLE, at, LEAD) == LEAD


def test_a_packet_timed_from_a_peer_head_in_the_ladder_takes_the_lead():
    head = PROBE + CYCLE + GRANT + SKEW
    assert lead(Kind.SHORT, head + ANSWER, PROBE + CYCLE, 0) == LEAD


@pytest.mark.parametrize('taken', [0, LEAD])
def test_the_scheduler_moves_only_the_key_by_the_lead_it_takes(taken):
    base = 336
    stream = _Stream(tx_latency_n=base)
    due = 400 * 128
    plain = _key(stream, due)[0]
    timing = SimpleNamespace(p4_answer_residual_ms=LEAD * 1000 / FS,
                             p4_answer_residual_samples=LEAD, chain='offline',
                             p4_answer_residual_evidence='offline',
                             tx_latency_ms=7, p4_answer_base_tx_latency_ms=7,
                             p4_audio_input=None, p4_audio_output=None)
    tx = SimpleNamespace(p4_link_options=SimpleNamespace(tx_timing_plan=timing,
                                                        p4_answer_offset=.925),
                         p4_probe=SimpleNamespace(link_events=[]))
    got = []

    def run(*_):
        with onair._p4_keyed_lead(stream, taken):
            assert onair._p4_applied_lead(stream) == taken
            got.append(_key(stream, due)[0])
        assert stream.tx_latency_n == base + LEAD
        got.append(_key(stream, due)[0])

    onair._p4_answer_timing_scope(run)(tx, stream, None)
    assert got == [plain - taken, plain - LEAD]
    assert stream.tx_latency_n == base
    assert not hasattr(stream, 'p4_key_lead_n')


def test_an_unscoped_key_is_left_alone():
    stream = _Stream(tx_latency_n=336)
    with onair._p4_keyed_lead(stream, 0):
        assert stream.tx_latency_n == 336
    assert not hasattr(stream, 'p4_key_lead_n')
