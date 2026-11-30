# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Repeat requests to a changeover the peer never reads: we key it again for each.

K4SPB 80 m 2026-11-21 05:22:28Z (arm 7194a16d): behind the gateway's empty
SL2 counter 3, status 0x03 (log:412), we broke in on the long cycle (TX[19],
log:417) and the gateway answered CS2 at 0 bit errors twelve times
(log:434-641) while we keyed the same changeover each time, then went silent.
K4MSU 80 m 04:21:44Z (arm acb708ee): behind counter 3, status 0x03, copy 3
(log:856), TX[51]-[57] drew CS2 six times (log:877-967) and CS1 to the
seventh copy (log:985). The gateway answering CS2 already holds the IRS role,
so handing the turn back would leave both sides receiving.
"""
from hfmodem.shrike import arq, spec
from hfmodem.tests.shrike.test_p3_cs6_alternation_0924 import feed, irs

P3 = spec.Protocol.PACTOR3
CHANGEOVER = (b";FW", 0, True)


def broken_in(peer_turn):
    host, a, sent = irs()
    packets = []
    host.peer.send_packet = lambda sl, payload, status, breakin=False: packets.append(
        (payload, status & spec.STATUS_SEQ, breakin))
    for seq, payload in peer_turn:
        feed(a, seq, payload)
    a.on_host_data(b";FW: W9SSJ\r")
    a.on_host_breakin()
    feed(a, 3, b"")
    a.on_cycle()
    assert a.role == arq.ISS and a.unconfirmed_breakin
    assert packets == [CHANGEOVER]
    sent.clear()                         # the ACKs of the peer's turn
    return a, packets, sent


K4SPB_0522 = [(0, b"MS in Memphis"), (1, b"ly minutes"), (2, b"CMS via K4SPB >\r")]
K4MSU_0421 = [(1, b"ng with K4MSU"), (2, b"CMS via K4MSU "), (3, b">\r"), (3, b">\r")]


def requested(a, n):
    """The peer's CS2 to each copy, and the slot it was read in."""
    for _ in range(n):
        if a.role != arq.ISS:
            return
        a.on_rx_cs(arq.CS_REQUEST)
        a.on_cycle()


def test_rekey_keys_k4spb_s_changeover_for_every_one_of_its_twelve_requests():
    a, packets, sent = broken_in(K4SPB_0522)
    requested(a, 12)
    assert packets == [CHANGEOVER] * 13 and not sent
    assert a.role == arq.ISS and a.unconfirmed_breakin


def test_rekey_keys_k4msu_s_seventh_copy_and_takes_its_ack():
    a, packets, sent = broken_in(K4MSU_0421)
    requested(a, 6)
    assert packets == [CHANGEOVER] * 7 and not sent
    a.on_rx_cs(arq.CS_ACK)
    a.on_cycle()
    assert a.role == arq.ISS and not a.unconfirmed_breakin
    assert packets[-1] == (b": W9S", 1, False)
