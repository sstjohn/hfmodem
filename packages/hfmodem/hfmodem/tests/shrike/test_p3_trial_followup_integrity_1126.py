# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike import spec
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle
from hfmodem.tests.shrike.test_p3_trial_integrity_1126 import (
    _assert_identical_counters, _assert_retained, _sender,
)


@pytest.mark.parametrize('qrt,answer', [(False, 4), (True, 2)])
def test_even_trial_followup_cs4_or_qrt_cs2_confirms_the_repeated_trial(qrt, answer):
    message = (bytes(range(32, 127)) * 3)[:152 if qrt else 236]
    host, seam = _sender(message, sl=1, seq=3, long_cycle=True)
    a = host.arq
    head = seam.frames[-1][2]
    cycle(host, 4)
    trial = seam.frames[-1]
    assert (trial[0], trial[1] & 3, len(trial[2])) == (2, 0, 116)
    cycle(host, 4)
    # The CS4 over the trial asked for it again and credited nothing.
    assert seam.frames[-1] == trial
    assert a.tx_acked_bytes == host.sent_total == len(head)
    if qrt:
        a.on_host_disconnect()
    cycle(host, 6)
    # Pending QRT supplies a new packet, not an idle recovery probe. It takes
    # c1 while the CS6 over c0's second copy waits for the following answer.
    assert (a._inflight.seq, a._inflight.sent_sl) == (1, 2)
    assert bool(a._inflight.status & spec.STATUS_QRT) == qrt
    assert a._p3_unsettled.seq == 0 and a._p3_unsettled.payload == trial[2]
    assert a.tx_acked_bytes == host.sent_total == len(head)
    follow = seam.frames[-1][2]
    cycle(host, answer)
    a.on_host_abort()

    # A CS4 that follows the CS6 is c1's acknowledgement, as its CS2 is, and
    # either settles the trial the CS6 answered.
    credited = len(head) + len(trial[2]) + len(follow)
    assert a.tx_acked_bytes == credited
    _assert_retained(host, message, peer_read=message[:credited])
    _assert_identical_counters(seam.frames)
