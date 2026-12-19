# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-15 15:45Z c0/c1 supplies the two-clean SF8 precedent;
S2 48.710–63.720 supplies another stock receiver's slower X/V/X/V/T choice.
"""

from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.core import wav
from hfmodem.monitor.channel import Channel
from hfmodem.shrike import p4oracle, p4rx, p4sf8rx
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.tests.evidence import require_input
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word, recording
from hfmodem.tests.shrike.test_p4_rx_ladder_1216 import receiver, P4Turn, GatewayTurn
from hfmodem.tests.shrike.test_p4turn import FS


S2 = Path('data/evidence/60f5e5a0286f20280fe34d0c3b2e819c45e90c1df9967747dc61eabbf836934a')
SF8_RUN = [(48.710, 8053, -13.5), (52.460, 8052, -10.),
           (56.210, 8053, 14.), (59.960, 8054, 0.), (63.720, 7764, -10.5)]


def sf8(audio, origin, at, reference, cfo):
    z = p4rx.audio_to_baseband(audio, FS)
    placed = p4rx.recover_robust(z, reference_start=reference, spread_factor=8,
        data_symbols=696, timing_offsets=range(-8, 9), cfo_hz=(cfo,))
    decoded = p4sf8rx.decode_symbols(placed.symbols)
    assert decoded is not None and decoded.frame is not None
    assert len(decoded.frame.data) == 141
    onset = origin+round((placed.reference_start-20*256)*FS/p4rx.SAMPLE_RATE)
    return Observation(Kind.LONG, FS, origin, onset-origin, onset, 3.28, cfo,
        placed.coherence, frame=decoded.frame, placed=True, sf8=True,
        speedlevel='SL4-long', form='robust-long/SL4')


@cache
def stock_run():
    path = require_input(S2 / 'receive-l7278-20261128T0452Z-s00000000000000000000.flac')
    with wav.source(path) as source:
        rate, pcm = wavfile.read(source)
    assert rate == FS and pcm.ndim == 1
    fields, words = [], []
    for seconds, reference, cfo in SF8_RUN:
        at = n(seconds)
        lo, hi = at-n(.15), at+n(4.25)
        channel = Channel(1990., 1500., 1300., FS)
        mixed = np.concatenate([channel.push(pcm[lo:hi].astype(float)/32768.), channel.flush()])[:hi-lo]
        audio = mixed[n(.05):-n(.05)]
        origin = at-n(.1)
        fields.append(sf8(audio, origin, at, reference, cfo))
        word = p4oracle.word_at(audio, FS, origin, (at-origin)/FS+3.425,
                               cfo_hz=0., whole=True, reacquire=True)
        assert word is not None and not word.weak and not word.provisional
        assert abs(word.stream_sample-fields[-1].stream_sample-n(3.425)) < n(.008)
        words.append(word.word)
    assert [o.frame.status.byte for o in fields] == [0x60, 0x61, 0x62, 0x63, 0x60]
    assert len({o.frame.data for o in fields}) == 5
    assert words == ['X27', 'V27', 'X27', 'V27', 'T27']
    return tuple(fields), words


@pytest.mark.parametrize('cls', [P4Turn, GatewayTurn])
def test_s2_distinct_clean_sf8s_get_exact_two_clean_answers(cls):
    # Rows 39/9, VE3KPG 15:45Z c0/c1: X/T is the selected cadence.
    # S2 48.710–63.720's slower X/V/X/V/T remains the recorded sequence;
    # rule 2 changes a prior T27 to X27 when the sender stays in SF8.
    fields, words = stock_run()
    turn = receiver(cls)
    turn._register = 'T27'
    answers = []
    for obs in fields:
        due = obs.stream_sample+n(3.425)
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=due-turn.lead-1)
        answer = turn.decide(due-turn.lead)
        assert answer.stream_sample == due and answer.current_slot_accepted
        answers.append(turn.keyed().word)
    assert words == ['X27', 'V27', 'X27', 'V27', 'T27']
    assert answers == ['X27', 'T27', 'X27', 'T27', 'X27']


@pytest.mark.parametrize('cls', [P4Turn, GatewayTurn])
def test_ve3kpg_1545_second_clean_sf8_gets_t27(cls):
    # Rows 39/9, VE3KPG 15:45Z c0/c1 at 95.591/99.341: X27 takes
    # the first SF8 without asking up; T27 takes the second and asks up.
    probe, audio, submitted = recording('ve3kpg-1545')
    words = [read_word(audio, n(at), 0.).word for at in (99.016, 102.766)]
    assert words == ['X27', 'T27']
    rows = [e for e in probe['emissions'] if e.get('kind') == Kind.LONG
            and n(95) < e['audio_start'] < n(100)]
    assert len(rows) == 2
    fields = []
    for row in rows:
        at = row['output_enqueue_sample']-46
        obs = sf8(submitted[at-n(.1):at+n(3.4)], at-n(.1), at, 8000, 0.)
        assert (obs.frame.status.byte, obs.frame.data) == (
            row['status'], bytes.fromhex(row['payload']))
        fields.append(replace(obs, stream_sample=row['audio_start']))
    turn = receiver(cls)
    turn._register = 'T27'
    answers = []
    for obs in fields:
        due = obs.stream_sample+n(3.425)
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=due-turn.lead-1)
        answer = turn.decide(due-turn.lead)
        assert answer.stream_sample == due and answer.current_slot_accepted
        answers.append(turn.keyed().word)
    assert answers == ['X27', 'T27']
    assert answers == words
