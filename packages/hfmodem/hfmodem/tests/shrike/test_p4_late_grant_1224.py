# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A counter read behind our repeated request releases the old long raster.

K4MSU-80 12-24 01:19Z: requests at 96.288 and 98.134, the counter's Y27 at
97.209 with its body read after the second had keyed. The gateway held V27 at
100.309, 101.559, 102.809 and 104.059.
"""
import json
from unittest.mock import patch

import pytest

from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as slots
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4turn import FS

GRANTS = 100.309, 101.559, 102.809


@pytest.mark.parametrize('unread', [0, 1, 2])
def test_the_first_v27_read_draws_the_next_short_and_no_slot_is_left(unread):
    capture = slots.OPERATOR_DATA / 'captures' / slots.CAPTURES['k4msu-80-1224']
    recorded = json.loads(slots.require_input(capture / 'p4-probe.json').read_text())
    flown = {k: v for k, v in slots.preset().items()
             if k in ('p4_breakin', 'p4_answer_offset', 'p4_long_answer_offset')}
    proposal = b''.join(bytes.fromhex(e['payload']) for e in recorded['emissions']
                        if e.get('kind') == 'long' and e.get('payload'))

    def cut(path):
        audio = tape(path)[:round(107*FS)].copy()
        for at in GRANTS[:unread]:
            audio[round((at-.06)*FS):round((at+.31)*FS)] = 0
        return audio

    with patch.object(slots, 'tape', cut), patch.dict(slots._cache, clear=True):
        probe = slots.replay('k4msu-80-1224', queue=((58.4, proposal), (95., b'mail body '*60)), **flown)
    keys = [(round(e['at']/FS, 2), e['kind'], e.get('status') if e['kind'] == 'body' else e['value'])
            for e in slots.keyed(probe, 96., 103.5)]
    requests = [(round(98.134 + 1.25*n, 2), 'body', 0x40) for n in range(unread + 2)]
    assert keys[:len(requests) + 2] == [
        (96.29, 'body', 0x40), *requests,
        (round(GRANTS[unread] + .325, 2), 'short', 61)]
