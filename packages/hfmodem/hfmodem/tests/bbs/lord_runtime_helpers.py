# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Native LORD tests must yield to the standalone proof under the test guard."""

def skip_native_lord_if_guarded():
    import pytest
    from hfmodem.tests.hermetic import guard
    if guard is not None and guard.armed:
        pytest.skip('REAL LORD PROOF NOT RUN: armed hermetic guard refuses native Node/compiler launches; '
                    'run tools/compatibility/polyglot_bbs_ptc.py --game lord outside pytest '
                    'with --input or HFMODEM_BBS_LORD_INSTALL')
