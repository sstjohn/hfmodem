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
    # Each copy read draws the word the register is not, the second v13
    # included (mon 4064.474 X27, 4068.219 V27 to one chirp).
    assert [(round(k['at'] / FS, 3), k['word']) for k in keys] == [
        (18.179, 'X27'), (21.909, 'V27'), (25.659, 'X27')]
    assert [k['answers_counter'] for k in keys] == [None, 1, 2]
