# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Validate application deliveries, including replay gaps at primary boundaries."""


class DeliveryError(Exception):
    pass


def check_prefix(actual, expected):
    if len(actual) > len(expected) or not expected.startswith(bytes(actual)):
        raise DeliveryError('corrupt or duplicate application delivery')


def check_segments(deliveries, expected, starts):
    """The replay's deliveries, in order, against the expected bytes; returns the
    gaps. The peer moves on when the primary endpoint acknowledges an over, so a
    replay that missed it is never sent it again: its next delivery may start
    further on, but only where the primary's own delivery did. A repeat or a
    corruption still fails."""
    cursor, gaps = 0, []
    for chunk in deliveries:
        if expected[cursor:cursor+len(chunk)] != chunk:
            at = next((s for s in sorted(starts) if s > cursor and expected[s:s+len(chunk)] == chunk), None)
            if at is None:
                raise DeliveryError('corrupt or duplicate application delivery')
            gaps.append((cursor, at))
            cursor = at
        cursor += len(chunk)
    return gaps


def delivery_starts(deliveries):
    starts, at = set(), 0
    for chunk in deliveries:
        starts.add(at)
        at += len(chunk)
    return starts
