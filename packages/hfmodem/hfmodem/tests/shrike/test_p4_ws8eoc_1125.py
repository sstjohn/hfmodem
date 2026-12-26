# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC 80 m 2026-11-25 mail arms replayed under the declared sample clock.

13:24Z (8dfb626e): the gateway held v5/B for 22 copies, each answered X27, and
then sent its greeting in chirps. Our bare Y27 at 71.91 asked for the turn out
of its longs and its V27 at 72.86 granted it; the body owed the 73.16 slot
keyed at 74.41. After our close the gateway keyed Y27 + an empty 0x40 body on
our close raster from 87.86 to 116.61, and we keyed nothing until the close
deadline.

13:47Z (e38fb206, turn ladder): v5/B for 48 copies, each answered X27, then a
V27 at our key + 0.93 every cycle from 76.609 to 119.109 while we held X27, and
normals of no coherence at 128.553 and 129.775 moved the held answer."""

from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Observation, Registered
from hfmodem.shrike.p4turn import HeldAnswer, Kind, Proposal
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as slots
from hfmodem.tests.shrike.test_p4_link_0927 import FS
from hfmodem.tests.shrike.test_p4turn import body as body_obs, machine, word

CYCLE = round(1.25 * FS)
# These replays fly the 11-25 entry's 0.920 answer.
ANSWER = round(.920 * FS)
slots.CAPTURES.update({
    'ws8eoc-1125-replica': 'onair-20261125T132442273475Z-8dfb626e-d68b-4e7a-b0f1-b720643c5ec0',
    'ws8eoc-1125-ladder': 'onair-20261125T134719832455Z-e38fb206-00a9-4a4f-893e-2d6e95f952a3',
})
# The live mail client queued its proposal here (arm.log 13:26:27Z).
REPLICA = dict(queued=(63.5, b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;'))
LADDER = dict(p4_turn_entry='ladder')


def replica(**options):
    return slots.replay('ws8eoc-1125-replica', **REPLICA, **options)


def ladder(**options):
    return slots.replay('ws8eoc-1125-ladder', **{**LADDER, **options})


def events(probe, name, start=0., end=1e9):
    return [e for e in probe.link_events if e['event'] == name and start <= e['at'] / FS < end]


@pytest.mark.parametrize('tape, start, end', [(replica, 14.7, 41.1), (ladder, 15.9, 74.8)])
def test_v5_is_answered_from_the_measured_table_in_every_slot(tape, start, end):
    probe = tape()
    shorts = [h['onset_sample'] for h in probe.heard if h['kind'] == 'short'
              and h['value'] == 5 and not h['provisional'] and start <= h['onset_sample'] / FS < end]
    assert len(shorts) >= 20
    keys = {e['at']: e['word'] for e in slots.keyed(probe, start, end + 1.)}
    # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: every v5 copy
    # retains its first taking word, including a form request.
    words = [keys.get(at + ANSWER) for at in shorts]
    assert words[0] in ('X27', 'V27', 'T27')
    assert words == [words[0]] * len(words)
    assert not events(probe, 'unmeasured-peer-ack', start, end)


def test_first_body_after_a_lone_grant_from_a_long_peer_waits_for_its_span():
    # The gateway expected our body at 73.16, 0.30 s after its V27 began. A
    # lone V27 from a peer keying longs grants only once its span is proven,
    # 35 ms past the word's end; that read misses the 73.16 decision, and the
    # body keys a cycle later rather than on an unproven grant.
    probe = replica()
    turn = next(e for e in probe.link_events if e['event'] == 'turn')
    assert (round(turn['at'] / FS, 2), turn['word']) == (72.86, 'V27')
    first = next(e for e in slots.keyed(probe, 72.) if e['kind'] == 'body')
    assert round(first['at'] / FS, 2) == 74.41


def test_turn_back_request_after_our_close_is_granted_in_its_next_slot():
    # The gateway's first Y27 + 0x40 (87.86) decoded only after its answer
    # instant; its answer falls to the 89.11 copy's slot, 90.03. An operator close at 85.4 stands in for the flight's mail failure,
    # which no longer closes a decoding peer; our last chirp ends first.
    probe = replica(close_at=85.4)
    slots.assert_keyed_prefix(probe, replica(), 85.4)
    close = next(e for e in slots.keyed(probe) if e['kind'] == 'body' and e['status'] & 0x60 == 0x20)
    assert round(close['at'] / FS, 3) == 86.915
    requests = [h['onset_sample'] for h in probe.heard if h['kind'] == 'body'
                and h.get('status') == 0x40 and not h['provisional'] and h['onset_sample'] > close['at']]
    assert [round(at / FS, 2) for at in requests[:2]] == [87.86, 89.11]
    grant = next(e for e in slots.keyed(probe, close['at'] / FS + .1) if e['state'] != 'ISS_CLOSE')
    assert (grant['kind'], grant['word'], grant['purpose']) == ('word', 'V27', 'close-grant')
    assert grant['at'] == requests[1] + ANSWER


def test_peer_v27_run_on_our_held_word_is_logged():
    run = events(ladder(p4_turn_entry='current'), 'peer-v27-run')
    assert run and round(run[0]['at'] / FS, 2) == 77.86


def test_peer_v27_run_cannot_close_incomplete_mail_at_its_copy_bound():
    probe = ladder(p4_turn_entry='current')
    assert not events(probe, 'peer-v27-run-exit')
    after = slots.keyed(probe, 76.609 + 23 * 1.25, 119.2)
    assert after and all(e['kind'] == 'word' and e['state'] == 'IRS_ANSWER' for e in after)


def test_peer_v27_run_under_the_ladder_entry_also_waits_for_mail():
    probe = ladder()
    assert not events(probe, 'peer-v27-run-exit')
    run = slots.keyed(probe, 76.609 + 23 * 1.25, 119.2)
    assert run and all(e['kind'] == 'word' and e['state'] == 'IRS_ANSWER' for e in run)
    assert not events(probe, 'handback-seed', 76.609, 119.2)
    assert not [e for e in events(probe, 'IssAck', 76.609, 119.2) if e['verdict'] == 'ack']


def test_incoherent_provisional_normals_keep_the_held_answer_on_its_raster():
    # 128.553 and 129.775 opened at coherence 0.084 and 0.090 and never read;
    # each moved our answer to its own +0.92 (129.473, 130.695).
    probe = ladder(p4_v27_run_hold=0)
    keys = [round(e['at'] / FS, 2) for e in slots.keyed(probe, 128.5, 131.)]
    assert keys[:2] == [129.43, 130.68]


@pytest.mark.parametrize('coherence, discounted', [(.0, True), (.089, True), (.101, False)])
def test_weak_cut_sits_under_a_real_normal(coherence, discounted):
    # VE3KPG 11-25 14:05Z: a real normal at 34.746, 840 ms of energy that we
    # failed to decode, registered at coherence 0.101. Chirps are not cut: a
    # real one registers at 0.000 before its header is read, as junk does.
    m, _ = machine()
    m._held_answer = HeldAnswer(Kind.SHORT, 0, Proposal(Kind.WORD, 0, word='X27', peer_control=5),
                                {}, m._peer_generation)
    normal = Observation(Kind.NORMAL, FS, 0, FS, FS, .96, 0., coherence, provisional=True)
    assert m.chirp_follows(normal) is discounted


def test_run_v27_after_a_run_taken_turn_grants_without_taking_its_first_body():
    # V27 to the body, whatever run it belongs to, draws v13 and the bytes go
    # again from the first (k0003 1489.910; VE3KPG-40 12-15 15:43Z).
    m, a = machine(role='irs', data='long', managed_application=True, turn_entry='ladder')
    a.on_host_data(b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;' + b'B' * 200)
    run = 100 * FS
    m._run_cadence = run
    m._begin_data_turn(run + round(.32 * FS), word_yield=True, grant_word='V27')
    m.decide(run + round(.32 * FS) - m.lead)
    queued = bytes(a._buffer_raw)
    body = m.keyed()
    at = run + CYCLE
    early = word('V27', at, partial=True, responds_to=body.stream_sample)
    m.observe(early, now=at + round(.1 * FS))
    m.observe(word('V27', at, outcome=Registered.CONFIRMED, replaced=early.observation,
                   responds_to=body.stream_sample), now=at + round(.2 * FS))
    first = m.decide(at + round(.32 * FS) - m.lead)
    assert (first.kind, first.value, first.stream_sample) == (
        Kind.SHORT, 13, body.stream_sample + CYCLE)
    assert a.tx_acked_bytes == 0 and bytes(a._buffer_raw) == queued
    # A word the rest of observe rejects does not end the run.
    stray = word('X27', run + 2 * CYCLE + round(.4 * FS), responds_to=None)
    m.observe(replace(stray, observation=replace(stray.observation, unexpected=True)),
              now=run + 2 * CYCLE + round(.7 * FS))
    # Nor does a read packet observe turns away, here one on a revoked watch.
    packet = body_obs(run + 2 * CYCLE + round(.5 * FS))
    m.observe(replace(packet, peer_watch_generation=999), now=run + 2 * CYCLE + round(.9 * FS))
    at = run + 3 * CYCLE
    m.observe(word('V27', at, responds_to=m.last.stream_sample), now=at + round(.3 * FS))
    assert a.tx_acked_bytes == 0
    # A missed copy ends the run; the next V27 in the body's slot is its ack.
    at = run + 5 * CYCLE
    m.observe(word('V27', at, responds_to=m.last.stream_sample), now=at + round(.3 * FS))
    # It opens the ladder, and the body goes again after it (k0003 1473.710, 1477.460).
    assert a.tx_acked_bytes == 0 and (m._next.kind, m._next.value) == (Kind.SHORT, 13)
