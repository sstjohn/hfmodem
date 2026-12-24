# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A gateway that broke in with its greeting, had it acked, then keyed robust
shorts and one lone V27 after our answer to the last of them. Each arm took
that V27 as the peer handing over, keyed an idle body offering the turn back
and held the ISS seat until the link dropped, with the greeting half sent:
VE3KPG-80 11-21 04:40Z (13, 60/A, 60/B, V27 35.366), WS8EOC 11-14 05:36Z
(10, 57 x4, 56, V27 39.111) and K4MSU 11-14 15:45Z (52, V27 39.106). WS8EOC
11-14 02:16Z repeats v5 after its greeting, and the replay at the old guard
keyed the same hand-back body at 40.678."""
import json

import pytest

from hfmodem.shrike import p4turn
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_link_0927 import FS

CYCLE = round(1.25 * FS)
# Capture, and when its greeting packet decoded.
ARMS = {
    've3kpg-1121': ('onair-20261121T044009987140Z-bb38a3e9-d3bd-43e2-bbbd-2f3c8d364fa3', 29.769),
    'ws8eoc-0216': ('onair-20261114T021628159445Z-0bbd16cc-ec82-4f2c-8c45-948732a04307', 13.511),
    'ws8eoc-0536': ('onair-20261114T053652836811Z-0e63df0f-fe29-4a22-bb42-5fdf0f7faea5', 16.013),
    'k4msu-1545': ('onair-20261114T154517232441Z-3208d9e3-66a8-4633-8a2f-591913545bf5', 27.257),
}


def after_greeting(monkeypatch, arm, **options):
    # The replay has no mail client; the gate the arms ran under stays shut
    # because no greeting completed, so no client replied.
    monkeypatch.setattr(p4turn.P4Turn, 'allow_breakin',
                        property(lambda self: False, lambda self, value: None), raising=False)
    capture, greeting = ARMS[arm]
    monkeypatch.setitem(tapes.CAPTURES, f'{arm}-wait-greeting', capture)
    return tapes.keyed(tapes.replay(f'{arm}-wait-greeting', **options), greeting)


@pytest.mark.parametrize('arm', ARMS)
def test_lone_v27_inside_the_greeting_keeps_us_answering_with_words(monkeypatch, arm):
    # The replay keys words where these arms keyed bodies, so the gateway's
    # later V27s land on our words' raster; the run bound is not in question.
    after = after_greeting(monkeypatch, arm, p4_v27_run_hold=0)
    assert after and [e['kind'] for e in after] == ['word'] * len(after)


@pytest.mark.parametrize('arm', [arm for arm in ARMS if arm != 'k4msu-1545'])
def test_greeting_answers_key_every_slot(monkeypatch, arm):
    after = after_greeting(monkeypatch, arm)
    if arm == 'ws8eoc-0536':
        # Class B, rows 4/35b/36, rule 1: the 12-12 stock gateways omit
        # intervening short answers. This arm's V27 at 39.111 then ends
        # the packet wait; its word run has the 1.250 s raster (row 46). The
        # sixteenth slot with nothing decoded ends the link (K4MSU-40 12-17 14:27Z).
        tail = [e for e in after if e['at'] >= round(33.180 * FS)]
        assert [e['at'] / FS for e in tail] == pytest.approx(
            [33.181, 36.911, 38.180] + [41.930 + 1.250*i for i in range(40)], abs=.005)
        assert [e['word'] for e in tail] == ['U27']*43
        after = [e for e in after if e['at'] <= round(33.181 * FS)]
    elif arm == 've3kpg-1121':
        # Rows 4/35b/36: VE3KPG-40 12-12 19:39Z, K4MSU-80
        # 12:52Z and WS8EOC-40 14:23Z retain U27 on the long raster.
        # This arm's V27 at 35.366 replaces the packet expectation.
        # Nothing decodes after its last V27, and the sixteenth such slot
        # ends the link (K4MSU-40 12-17 14:27Z).
        assert len(after) == 53
        assert [e['word'] for e in after[2:]] == ['U27']*51
        gaps = [(b['at']-a['at'])/FS for a, b in zip(after, after[1:])]
        assert gaps == pytest.approx([1.25, 1.25, 3.75] + [1.25]*49, abs=.005)
        return
    # Answers follow the peer's own instant, a few samples either side of the cycle.
    assert all(abs(b['at'] - a['at'] - CYCLE) <= FS // 200 for a, b in zip(after, after[1:]))


def test_ve3kpg_repeated_v60_b_waits_for_the_owned_answer_slot(monkeypatch):
    after = after_greeting(monkeypatch, 've3kpg-1121')
    # Class B, rows 4/35b/36, rule 1: VE3KPG-40 12-12 19:39Z,
    # K4MSU-80 12:52Z and WS8EOC-40 14:23Z omit the extra short slots.
    assert not [e for e in after if 33.516 <= e['at']/FS < 34.766]
    answer, = [e for e in after if 36.9 <= e['at']/FS < 37.0]
    assert answer['word'] == 'U27'
    assert answer['at']/FS == pytest.approx(36.936, abs=.003)


def test_k4msu_answers_its_robust_long_once_in_the_long_slot(monkeypatch):
    # Shorts at 29.757 and 34.757 bracket a robust long from 31.007 that the
    # peer keys unbroken to 34.37: its one answer slot is 3.400 after the
    # instant, and nothing keys over it at the short-cycle slots between.
    after = after_greeting(monkeypatch, 'k4msu-1545')
    assert [(round(e['at'] / FS, 3), e['word']) for e in after if 30 <= e['at'] / FS < 36] == [
        # Class B / rows 34/35b, KB5LZK 12-16 05:33Z: short
        # copies keep their word; the held register here is consequently X27.
        (30.677, 'X27'), (34.407, 'X27'), (35.677, 'X27')]
    rest = [e for e in after if e['at'] / FS >= 35.677]
    # Class B, rows 4/35b/36: 12-12 stock gateway repeats retain U27;
    # this arm's real V27 at 39.106 replaces the chirp expectation.
    gaps = [(b['at'] - a['at']) / FS for a, b in zip(rest, rest[1:])]
    assert gaps == pytest.approx([1.25, 3.75] + [1.25] * (len(rest) - 3), abs=.005)


@pytest.mark.parametrize('arm', ['ws8eoc-0216', 've3kpg-1121'])
@pytest.mark.parametrize('keys', ['live', 'words'])
def test_live_keyed_sequence_draws_no_v27_run(arm, keys):
    # The arm's own keys under the gateway's V27s: after the lone V27 they
    # were bodies, so the V27 run bound has nothing to count. Keyed as words
    # instead, as the replays above key them, the same V27s are a run.
    from hfmodem.shrike.p4observation import Observation, Registered, RegisteredObservation
    from hfmodem.shrike.p4turn import Kind, Proposal, State
    from hfmodem.tests.evidence import OPERATOR_DATA, require_input
    from hfmodem.tests.shrike.test_p4turn import machine
    capture, greeting = ARMS[arm]
    recorded = json.loads(require_input(
        OPERATOR_DATA / 'captures' / capture / 'p4-probe.json').read_text())
    m, _ = machine(role='irs')
    m.state = State.IRS_ANSWER
    events = [(e['audio_start'], 'key', e) for e in recorded['emissions']
              if e['audio_start'] > greeting * FS]
    events += [(h['onset_sample'], 'heard', h) for h in recorded['heard']
               if h['kind'] == 'word' and h.get('word') == 'V27' and not h['provisional']
               and h['outcome'] in ('new', 'confirmed') and h['onset_sample'] > greeting * FS]
    for at, what, row in sorted(events, key=lambda e: e[0]):
        if what == 'key':
            kind = Kind.WORD if keys == 'words' else Kind(row.get('kind') or 'short')
            state = (State.IRS_ANSWER if kind in (Kind.WORD, Kind.SHORT)
                     else State.ISS_HANDBACK if row.get('status') == 0x40 else State.ISS_HOLD)
            m._next = Proposal(kind, at, word=row.get('word') or 'X27', status=row.get('status') or 0,
                               value=row.get('value'), state=state)
            m.keyed()
        else:
            obs = Observation(Kind.WORD, FS, 0, at, at, .24, 0., .7, word='V27', score=.99,
                              extent_s=.245)
            m.observe(RegisteredObservation(obs, Registered.NEW, None, None, m.last.stream_sample),
                      now=at + round(.3 * FS))
    runs = [e for e in m.link_events if e['event'] == 'peer-v27-run']
    assert bool(runs) is (keys == 'words')
