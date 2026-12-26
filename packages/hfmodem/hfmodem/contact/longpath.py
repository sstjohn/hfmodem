# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR call advice."""

# The ordinary cycle holds an answer that starts up to 130 ms after our packet.
# KL7AA's started at 135 (2026-12-23), 30 ms of that its 2,755 miles out and back:
# 105 ms at the station leaves 25 for the path.
LONGPATH_MILES = 2300


def suggestion(call, miles, variant, *, option):
    if variant != 'longpath' and LONGPATH_MILES < miles < float('inf'):
        return f'{call} is {miles:,.0f} miles away: {option} allows time for the distance'
