# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Delivery-gap assertions for replay against primary delivery boundaries."""
import pytest

import run as h


def check_replay_delivery_gaps():
    # Replay: deliveries after an over the primary acknowledged resume at the
    # primary's own delivery boundaries; a repeat or a mismatch still fails.
    expected = b'0123456789'
    starts = h.delivery_starts([b'012', b'345', b'6789'])
    assert h.check_segments([b'012', b'6789'], expected, starts) == [(3, 6)]
    assert h.check_segments([b'012', b'345'], expected, starts) == []
    for replay in ([b'012', b'012'], [b'012', b'45'], [b'012', b'6788']):
        with pytest.raises(h.DeliveryError): h.check_segments(replay, expected, starts)
