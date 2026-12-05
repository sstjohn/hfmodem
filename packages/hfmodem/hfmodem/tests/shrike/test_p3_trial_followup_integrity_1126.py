# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike import spec
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle
from hfmodem.tests.shrike.test_p3_trial_integrity_1126 import (
    _assert_identical_counters, _assert_retained, _sender,
)


@pytest.mark.parametrize('qrt,answer', [(False, 4), (True, 2)])
def test_even_trial_followup_cs4_or_qrt_cs2_cannot_confirm_unread_mail(qrt, answer):
    message = (bytes(range(32, 127)) * 3)[:72 if qrt else 236]
    host, seam = _sender(message, sl=1, seq=3, long_cycle=True)
    a = host.arq
    head = seam.frames[-1][2]
    cycle(host, 4)
    trial = seam.frames[-1]
    assert (trial[0], trial[1] & 3, len(trial[2])) == (2, 0, 36)
    cycle(host, 4)
    if qrt:
        a.on_host_disconnect()
    cycle(host, 6)
    # Pending QRT supplies a new packet, not an idle recovery probe. It takes
    # c1 while the ambiguous c0 trial remains retained without byte credit.
    assert (a._inflight.seq, a._inflight.sent_sl) == (1, 2)
    assert bool(a._inflight.status & spec.STATUS_QRT) == qrt
    assert a._p3_unsettled.seq == 0 and a._p3_unsettled.payload == trial[2]
    assert a.tx_acked_bytes == host.sent_total == len(head)
    cycle(host, answer)
    a.on_host_abort()

    # The following counter's reply cannot distinguish an unread trial from
    # a peer repeating its last answer to c3, even after a keyed goodbye.
    _assert_retained(host, message, peer_read=head)
    _assert_identical_counters(seam.frames)
    retained = a.transfer_unconfirmed
    assert retained['counter'] == 0 and retained['field'] == trial[2]
    assert retained['suffix'] == message[len(head) + len(trial[2]):]
