# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The IRS's answer to a P3 changeover acknowledges it and names the level the
new sender opens at: CS5 for SL5, CS4 for SL3, loaded or idle.

Stock to stock, `PIII_Complete_1.wav` (DL6MAA and a PTC-II maildrop; decoded in
`data/evidence/198db3cb9f5291379ef6b6325ceca6a643b8f7945cfa6ecdc17a23802b6fb9b6`):

  changeover              answer        new sender's next packet
  5.569  '\\rPT' uninvited  CS5  6.524     6.817  SL5 seq 1, loaded
  7.773  idle    invited    CS4  8.670     9.023  SL3 seq 1, idle
  64.921 idle    invited    CS5  65.875    66.170 SL5 seq 1, idle
  69.625 idle    uninvited  CS5  70.521    70.875 SL5 seq 1, idle

Invited means the packet the changeover answers carries status bit 6 (6.817
0x5D, 64.025 0x59); 4.670 (0x1A) and 68.670 (0x1B) do not.

Every answer decodes at zero bit errors, no changeover is sent again, and the
IRS reads each opening packet at its level (CS3, CS2, CS2, CS2). AI4Y opened
at SL3 behind K4MCK's CS4 in the Kiwi `seg-0049` session as well (288.656 s,
289.905 s).
"""
import pytest

from hfmodem.shrike import arq, spec
from hfmodem.tests.shrike.test_p3_cs6_alternation_0924 import feed
from hfmodem.tests.shrike.test_p3_speed_policy import stock

P3 = spec.Protocol.PACTOR3


def changeover_keyed(text, invited=True):
    host, _ = stock(policy=arq.ArqConfig.p3_speed_policy)
    a = host.arq
    a._inflight = None
    a._give_link()
    host.peer.send_cs = lambda cs, **kw: None
    packets = []
    host.peer.send_packet = lambda sl, payload, status, breakin=False: packets.append(
        (sl, status & spec.STATUS_SEQ, bool(payload), breakin))
    for seq in (2, 3, 0):
        feed(a, seq, b"x")
    a.on_host_data(text)
    if not invited:
        a.on_host_breakin()
    a.on_rx_packet(1, b"", spec.status_byte(1) | (spec.STATUS_CHANGEOVER if invited else 0),
                   True, protocol=P3)
    a.on_cycle()
    assert a.role == arq.ISS and packets == [(1, 0, True, True)]
    return a, packets


def answer(a, cs):
    a.on_rx_cs(cs)
    a.on_cycle()                     # an idle field goes out on the tick


@pytest.mark.parametrize("invited", [True, False])
@pytest.mark.parametrize("cs, level", [(arq.CS_NAK, 5), (arq.CS_SPEED_UP, 3)])
@pytest.mark.parametrize("text, loaded", [(b";FW: W9SSJ\r", True), (b";FW", False)])
def test_the_answer_to_our_changeover_opens_the_turn_at_its_level(cs, level, text, loaded,
                                                                  invited):
    a, packets = changeover_keyed(text, invited)
    answer(a, cs)
    assert packets[-1] == (level, 1, loaded, False)
    assert not a.unconfirmed_breakin


def test_the_opening_packet_acknowledged_at_sl5_establishes_it():
    a, packets = changeover_keyed(b";FW: W9SSJ\r")
    answer(a, arq.CS_NAK)
    answer(a, arq.CS_ACK)                             # PIII 67.125: CS2 on seq 1
    assert packets[-1][:2] == (5, 2)


def test_a_cs4_on_the_sl5_opening_acknowledges_it_and_climbs():
    a, packets = changeover_keyed(b";FW" + bytes(600))
    answer(a, arq.CS_NAK)
    answer(a, arq.CS_SPEED_UP)
    assert [p[:3] for p in packets[1:]] == [(5, 1, True), (6, 2, True)]


def test_a_cs5_again_on_the_opening_repeats_it_at_sl5():
    a, packets = changeover_keyed(b";FW: W9SSJ\r")
    answer(a, arq.CS_NAK)
    for _ in range(arq.ArqConfig.p3_established_stall_repeats - 1):
        answer(a, arq.CS_NAK)
    assert packets[1:] == [(5, 1, True, False)] * arq.ArqConfig.p3_established_stall_repeats
    answer(a, arq.CS_NAK)                             # past the stall budget
    assert packets[-1] == (4, 1, True, False)
