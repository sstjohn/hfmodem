# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from hfmodem.tests.shrike.test_armdefaults import _armed


def test_quoted_power_40_reaches_the_existing_phase_power_plan():
    # onair-20261215T205753135581Z-9257d70c:80 quotes rejection of --power 40.
    args = _armed('--power', '40')
    assert args.p1_watts == args.p3_watts == 40


def test_explicit_phase_watts_override_the_general_power():
    args = _armed('--power', '40', '--p1-watts', '20', '--p3-watts', '30')
    assert (args.p1_watts, args.p3_watts) == (20, 30)
