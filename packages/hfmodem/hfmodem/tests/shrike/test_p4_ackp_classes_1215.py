# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
from functools import cache
from types import SimpleNamespace

import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests.shrike.test_p4_late_answer_1215 import recording, n
from hfmodem.tests.shrike.test_p4turn import machine


@cache
def longs():
    probe, audio, submitted = recording('ve3kpg-1532')
    assert len(submitted) == len(audio)
    rows = [h for h in probe['heard'] if h['kind'] == Kind.LONG and h.get('crc_ok')
            and n(80) < h['onset_sample'] < n(85)]
    assert len(rows) == 2
    result = []
    for row in rows:
        at = row['onset_sample']
        rx = P4Receiver(48000, admitted=True, cfo_hz=row['cfo_hz'])
        rx.clock = Clock(Expect.PACKET, at, .925, 3.75, row['cfo_hz'])
        regs = rx.read_window(audio[at-n(.1):at+n(3.65)], at-n(.1),
                              whole=True, long_fallback=True)
        reg = next(r for r in regs if r.observation.kind == Kind.LONG
                   and r.observation.frame is not None)
        obs = reg.observation
        assert abs(obs.stream_sample-at) < n(.003)
        assert (obs.frame.status.byte, obs.frame.data) == (row['status'], bytes.fromhex(row['data']))
        result.append(replace(reg, observation=replace(obs, stream_sample=at, late_decode=False)))
    assert result[0].observation.frame == result[1].observation.frame
    return result


@pytest.mark.parametrize('late', [False, True])
def test_recorded_long_repeat_keeps_word_without_redelivering(late):
    # Class B / rule 3, WS8EOC-80 12-17 14:14:47Z: VE3KPG
    # 15:32Z 80.314/84.066's identical long still needs its taking X27.
    turn, arq = machine(role='irs', answer_offset=.925, long_answer_offset=3.425)
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    for i, reg in enumerate(longs()):
        obs = reg.observation
        due = obs.stream_sample+n(3.425)
        now = due-turn.lead+(1 if late and i else -1)
        turn.observe(reg, now=now)
        answer = turn.decide(max(now, due-turn.lead))
        if answer is None:
            answer = turn.held_answer(due)
        assert answer is not None, (i, turn.state, turn.link_events[-10:])
        assert (answer.stream_sample, answer.word, answer.ack_identity) == (
            due, 'X27', (obs.frame.status.byte, obs.frame.data))
        turn._next = answer
        turn.keyed()
        assert turn.hold_slot(due+n(3.75)).word == answer.word
    assert len(delivered) == 1 and turn.acked_counter == 1 and arq.tx_acked_bytes == 0
