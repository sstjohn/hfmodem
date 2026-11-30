# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle
from hfmodem.tests.shrike.test_p3_trial_integrity_1126 import (
    _assert_identical_counters, _assert_retained, _sender,
)


@pytest.mark.parametrize('long_cycle,field_bytes', [(False, 284), (True, 1276)])
@pytest.mark.parametrize('suffix', [b'', b'only these bytes belong to counter 2'])
@pytest.mark.parametrize('acknowledge', [False, True])
def test_top_cs4_fallback_retains_the_full_field_and_only_the_unsent_suffix(
        long_cycle, field_bytes, suffix, acknowledge):
    field = (bytes(range(32, 127)) * 14)[:field_bytes]
    message = field + suffix
    host, seam = _sender(message, sl=6, seq=1, trial_from=5,
                         long_cycle=long_cycle)
    a = host.arq
    original = seam.frames[0]
    assert original == (6, original[1], field)
    assert original[1] & 3 == 1

    for _ in range(a.p3_max_try):
        cycle(host, 4)
    assert a.speed_level == 5
    assert a._inflight.trial_from is None
    assert seam.frames[-1] == original
    assert a.tx_acked_bytes == 0
    assert a._inflight.payload == field and bytes(a._outbuf) == suffix

    # A further ambiguous CS4 cannot settle or re-cut the returned counter.
    cycle(host, 4)
    assert seam.frames[-1] == original
    assert a.tx_acked_bytes == 0
    assert a._inflight.payload == field and bytes(a._outbuf) == suffix
    before_ack = len(seam.frames)
    if acknowledge:
        cycle(host, 2)
        assert a.tx_acked_bytes == len(field)
        assert seam.frames[before_ack:]
        assert all(sl == 5 and status & 3 == 2 and payload == suffix
                   for sl, status, payload in seam.frames[before_ack:])
    a.on_host_abort()

    # Retention must describe the same stream whether the peer read c1 or not.
    _assert_identical_counters(seam.frames)
    _assert_retained(host, message, peer_read=field if acknowledge else b'')
    if not acknowledge:
        retained = a.transfer_unconfirmed
        assert retained['counter'] == 1 and retained['field'] == field
        assert retained['suffix'] == suffix


def test_top_cs4_trial_that_fits_returns_whole_at_the_previous_level():
    field = b'x' * 124
    host, seam = _sender(field, sl=6, seq=1, trial_from=5)
    original = seam.frames[0]
    for _ in range(host.arq.p3_max_try):
        cycle(host, 4)
    assert host.arq.speed_level == 5
    assert seam.frames[-1] == (5, original[1], field)
    assert host.arq.tx_acked_bytes == 0
    cycle(host, 2)
    host.arq.on_host_abort()
    _assert_identical_counters(seam.frames)
    assert host.arq.tx_acked_bytes == len(field)
    _assert_retained(host, field, peer_read=field)
