# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""NC3Z 12-19 16:05Z: 31 grants, ~35 unacquired SL1 entries, and no way out.

`/vmail collect nc3z` linked at 200 Bd; packet 1 (status 0x31) drew a repeat
request and then 0x59A every cycle from 88.97 s. The station keyed "TX P3
entry SL1 (upgrade)" from 16:05:07 to 16:05:51, /stop at 16:05:13 changed
nothing on the air, and /bye at 16:05:25 waited out the 25 s farewell before
its disconnect reached the modem.
"""
from hfmodem.shrike import arq, pactor1, spec
from hfmodem.shrike.ptc import LINK_INFO, LINK_SETUP, PtcHost
from hfmodem.tests.shrike.p3_arq_support import Keyed, cs_event, grant


def linked_at_200_bd():
    keyed = Keyed()
    host = PtcHost(peer=keyed, mycall='W9SSJ')
    host.arq.on_host_connect('W9SSJ', 'NC3Z')
    host.on_rx_event(cs_event(pactor1.CS_ACK_A))        # CS1: the link runs 200 Bd
    host.tick()
    host.p1_grant_only = True
    host.arq.on_host_data(b'10 73<DISC>~#')
    return host, keyed


def granted():
    host, keyed = linked_at_200_bd()
    host.on_rx_event(grant())
    host.tick()
    assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
    return host, keyed


def link_state(host):
    return int(host._link_status().split()[-1])


def test_the_grant_train_keeps_its_entry_and_the_bytes():
    host, keyed = granted()
    queued = bytes(host.arq._outbuf)
    assert link_state(host) == LINK_SETUP
    for _ in range(30):
        host.on_rx_event(grant())
        host.tick()
        assert host.arq.state is arq.State.CONNECTED and not host.arq.terminal_pending
    assert len(keyed.p3) == 31
    assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == queued


def test_link_setup_stands_until_the_peer_answers_the_entry():
    host, _ = granted()
    for _ in range(5):
        host.on_rx_event(grant())
        host.tick()
        assert link_state(host) == LINK_SETUP       # still granting, nothing acknowledged
    host.on_rx_event(cs_event(arq.CS_ACK, spec.Protocol.PACTOR3))
    host.tick()
    assert link_state(host) == LINK_INFO


def test_a_peer_back_in_pactor1_is_followed_there():
    host, keyed = granted()
    queued = bytes(host.arq._outbuf)
    for _ in range(arq.UPGRADE_SILENCE_CYCLES):
        host.on_rx_event(cs_event(pactor1.CS_ACK_A))
        host.tick()
    assert host.protocol is spec.Protocol.PACTOR1 and not host.arq.entry_pending
    assert host.arq.state is arq.State.CONNECTED
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == queued


def test_no_p3_fallback_keeps_entering_and_reports_setup():
    host, keyed = granted()
    host.no_p3_fallback = True
    for _ in range(30):
        host.on_rx_event(grant())
        host.tick()
    assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
    assert len(keyed.p3) == 31 and link_state(host) == LINK_SETUP


def test_a_disconnect_after_repeated_entries_keys_p1_qrt_in_the_next_slot():
    host, keyed = granted()
    for _ in range(arq.UPGRADE_SILENCE_CYCLES - 1):
        host.on_rx_event(grant())
        host.tick()
    entries = len(keyed.p3)
    host.arq.on_host_disconnect()
    host.on_rx_event(grant())
    host.tick()
    assert len(keyed.p3) == entries
    assert host.arq.said_goodbye
    assert keyed.packets[-1][0] is spec.Protocol.PACTOR1
