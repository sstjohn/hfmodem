# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""WS8EOC 15:49Z advances past the answers to its v13 copies to two data longs."""

from unittest.mock import patch

from hfmodem.tests.shrike import test_p4_offered_turn_1128 as offered
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4turn import FS


CAPTURE = 'onair-20261121T154904071898Z-7a4af208-183f-437b-863f-de1265649081'


def test_ws8eoc_1549_control_then_two_data_advances():
    with patch.dict(offered.CAPTURES, {'ws8eoc-1549': CAPTURE}):
        probe = offered.replay('ws8eoc-1549', 25.95)
    keys = tapes.keyed(probe, 18.)
    # Row 35b: v13/B keeps the V27 that took v13/A. Row 33: c1 changes the
    # word. Row 39: c2 is the second clean SF16 long and draws T27.
    assert [(round(k['at'] / FS, 3), k['word']) for k in keys] == [
        (18.179, 'V27'), (21.909, 'X27'), (25.659, 'T27')]
    assert [k['answers_counter'] for k in keys] == [None, 1, 2]
