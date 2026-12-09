# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Empty bit-6 packets before the greeting, as two gateways keyed them.

The status bytes are the gateways' own, from their empty changeover packet on.
WS8EOC 80 m 2026-12-09 02:52Z (P1, 200 Bd) raised bit 6 on single packets and
its banner followed untaken; 2026-12-07 18:23Z keyed the same shape. W6IDS
3598.5 kHz raised it on every new counter from 2 on, with repeats where our
reads missed: P1 at 03:00Z and P2 at 02:49Z, two minutes each with no banner
while our client waited for one.
"""
import pytest

from hfmodem.shrike import pactor1, rxfront
from hfmodem.shrike.arq import ISS
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.test_p1_mail_turns_1208 import _attached
from hfmodem.tests.shrike.test_p1_speed_down import irs_at_200
from hfmodem.tests.shrike.test_p2_policy import grant, linked

WS8EOC_0252 = (0x41, 0x02, 0x03, 0x40, 0x01, 0x02, 0x43)
W6IDS_0300 = (0x01, 0x01, 0x42, 0x43)
W6IDS_0249 = (0x01, 0x42, 0x43)


def _p1_irs():
    host, _ = irs_at_200()
    return host


def _p2_irs():
    host, _ = linked()
    host.on_rx_event(grant(pactor1.CS_6A9))
    host.tick()
    host.on_rx_event(rxfront.Event(0, "cs", "", protocol=Protocol.PACTOR2, cs=0))
    host.tick()
    host.on_rx_event(_packet(Protocol.PACTOR2, 0x00, breakin=True))
    host.tick()
    return host


def _packet(protocol, status, payload=b"", *, breakin=False):
    return rxfront.Event(0, "packet", "", protocol=protocol, breakin=breakin,
                         packet=(status & 3, status, payload, True))


def _waiting_for_the_greeting(host, protocol, statuses):
    _attached(host)
    host.app_turns(allow_breakin=False)
    taken = None
    for n, status in enumerate(statuses):
        host.on_rx_event(_packet(protocol, status))
        host.app_turns(allow_breakin=False)
        host.tick()
        if taken is None and host.arq.role is ISS:
            taken = n
    return taken


@pytest.mark.parametrize("irs, protocol, statuses", [
    (_p1_irs, Protocol.PACTOR1, W6IDS_0300),
    (_p2_irs, Protocol.PACTOR2, W6IDS_0249),
])
def test_an_invitation_held_on_new_counters_is_taken_before_the_greeting(
        irs, protocol, statuses):
    host = irs()
    assert _waiting_for_the_greeting(host, protocol, statuses) == len(statuses) - 1
    assert not host.arq._outbuf and host.arq._empty_take_spent


def test_a_single_invitation_waits_for_the_banner():
    host = _p1_irs()
    assert _waiting_for_the_greeting(host, Protocol.PACTOR1, WS8EOC_0252) is None
    host.on_rx_event(_packet(Protocol.PACTOR1, 0x00, b"RMS Trimode 1.4.4.0\r"))
    host.tick()
    assert bytes(host.app.received) == b"RMS Trimode 1.4.4.0\r"
