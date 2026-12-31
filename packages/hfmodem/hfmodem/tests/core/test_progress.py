# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.core.progress import elapsed


@pytest.mark.parametrize('seconds, said', [
    (12, '12 s'), (60, '1 min'), (3599, '59 min'), (3600, '1 h'), (86400, '1 day'),
    (109257, '1 day 6 h 20 min'), (180000, '2 days 2 h')])
def test_elapsed_time_reads_in_days_hours_and_minutes(seconds, said):
    assert elapsed(seconds) == said
