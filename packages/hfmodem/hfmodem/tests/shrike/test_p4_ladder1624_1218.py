# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-18 16:24Z: the proposal's offer rode an SL5 normal long.

Flown on B1.4. After the break-in our 0x41 c1 (the whole FC proposal) went
in SL5; X27 took it, the empty 0x42 SL5 fill drew Z27 from a strong, cleanly
read peer through every normal short and robust rung until v54, and the
gateway, granted the turn, idled with no reply to the proposal."""
from functools import cache

import pytest

from hfmodem.shrike import p4waveforms
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_cutcount_1218 import reachable, recording, row_at, seed
from hfmodem.tests.shrike.test_p4_late_answer_1215 import read_word
from hfmodem.tests.shrike.test_p4_trial27_1217 import respond
from hfmodem.tests.shrike.test_p4turn import FS

FLIGHT = '20261218T162406'
BODY, C1, COPY, FILL = 1861883, 1921883, 2101883, 2281883
DATA = (36*FS, 70*FS)


def probe():
    return recording(FLIGHT)[1]


@cache
def tape():
    return arms.tape(recording(FLIGHT)[0])


def words():
    return [h for h in probe()['heard'] if h['kind'] == Kind.WORD and not h['provisional']
            and BODY < h['onset_sample'] < 65*FS]


def test_record_z27_run_began_on_the_empty_sl5_offer_fill():
    body, c1, copy, fill = (row_at(FLIGHT, at/FS) for at in (BODY, C1, COPY, FILL))
    assert (body['kind'], body['status'], bytes.fromhex(body['payload'])) == (
        'body', 0, b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;')
    proposal = bytes.fromhex(c1['payload'])
    assert len(proposal) == 78 and proposal.endswith(b'FC EM 3JCAMYU0RURT 11608 4190 0\rF> C1\r')
    for row in (c1, copy):
        assert (row['kind'], row['level'], row['status'], row['payload']) == (
            'long', 5, 0x41, c1['payload'])
    assert (fill['kind'], fill['level'], fill['status'], fill['payload']) == ('long', 5, 0x42, '')
    heard = [(h['word'], h['responds_to']) for h in words()]
    assert heard[:4] == [('T27', BODY), ('T27', C1), ('X27', COPY), ('Z27', FILL)]
    assert [w for w, _ in heard[4:]] == ['Z27']*10 + ['U27']
    rungs = [row_at(FLIGHT, at/FS) for _, at in heard[6:]]
    assert [r['value'] for r in rungs] == [11, 11, 58, 58, 62, 62, 50, 50, 54]


def test_record_every_data_window_slot_decided_in_time():
    decisions = [e for e in probe()['link_events']
                 if e['event'] == 'Decision' and DATA[0] < e['at'] < DATA[1]]
    assert len(decisions) == 19
    assert all(e['missed_slots'] == 0 and e['reason'] == 'proposal' for e in decisions)
    # Rule 1: body to chirp, every sender slot keyed on its own raster.
    keys = [e['keyed_at'] for e in probe()['emissions'] if BODY <= e['audio_start'] < 66*FS]
    assert [round((b-a)/FS, 3) for a, b in zip(keys, keys[1:])] == (
        [1.25, 3.75, 3.75, 3.75] + [1.25]*10 + [1.255])


def test_record_granted_gateway_sent_no_reply_to_the_proposal():
    accepted = [e for e in probe()['link_events'] if e['event'] == 'source-accept']
    assert [e['new_source_bytes'] for e in accepted if e['at'] > DATA[1]] == [0, 0, 0, 0]


@pytest.mark.parametrize('index', range(15))
def test_peer_words_read_cleanly_from_tape(index):
    row = words()[index]
    obs = read_word(tape(), row['onset_sample'], row['cfo_hz'])
    assert obs.word == row['word']


@pytest.mark.parametrize('partial', [False, True])
def test_proposal_goes_whole_in_an_sl6_normal_short_offering_the_turn(partial):
    # A T27 to our first body draws the SL6 normal short (9bbf703ee), and the
    # last bytes offer the turn in the form they run in (fbc9e18d9). The 78-byte
    # proposal fits one SL6 field, so it goes whole as the 0x41 offer. The
    # tape's words answer that field only up to its X27; ours differ from there.
    body, c1 = row_at(FLIGHT, BODY/FS), row_at(FLIGHT, C1/FS)
    source = bytes.fromhex(c1['payload'])
    turn, queue, first, _ = seed(body, tail=source)
    turn._first_data, turn._heard, turn._plain_heard = True, 'Y27', None
    sent = []
    for row in words()[:2]:
        keys = p4waveforms.reachable_keys(turn)
        sent.append(respond(turn, row['word'], row['onset_sample']/FS, partial))
        reachable(turn, sent[-1], keys)
    head, again = sent
    assert [p.stream_sample for p in sent] == [C1, COPY]
    assert (head.kind, head.level, head.status, head.final, head.payload) == (
        Kind.NORMAL, 6, 0x41, True, source)
    assert again.repeat and (again.status, again.payload) == (0x41, source)
    assert queue.tx_acked_bytes == len(first)
    row = words()[2]
    respond(turn, row['word'], row['onset_sample']/FS, False)
    assert row['word'] == 'X27' and queue.tx_acked_bytes == len(first) + len(source)
