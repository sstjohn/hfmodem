# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import os
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.name == 'nt', reason='Windows has no nice value')
def test_a_child_at_the_lowest_priority_still_starts():
    code = ('import os; from hfmodem.core.childproc import lower_priority; '
            'os.setpriority(os.PRIO_PROCESS, 0, 20); '
            'before = os.getpriority(os.PRIO_PROCESS, 0); lower_priority(10); '
            'assert os.getpriority(os.PRIO_PROCESS, 0) == before >= 19')
    subprocess.run([sys.executable, '-c', code], check=True, timeout=60)
