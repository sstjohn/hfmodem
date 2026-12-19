# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""NC3Z, 20 m, 2026-12-19: chat `/call NC3Z cf p3` (14:42Z) and `/call NC3Z`
(14:47Z), both at MYLevel 3.

Each link came up in PACTOR-1 at 200 Bd and packet 1 went out as `0x31`. NC3Z
answered it with `0x6A9` at zero bit errors -- after two CS1 repeat requests at
14:42Z, at once at 14:47Z. The station read three copies as a refusal, withdrew
the announcement and resent packet 1 as `0x01`; NC3Z kept answering `0x6A9`
(12 and 31 in all) with the counter frozen until the link was given up.
The same `0x31` drew `0x59A` from NC3Z on 12-11, 12-12 and 12-17, so the answer is
the callee's ceiling: `0x6A9` is the PACTOR-2 callee's accept (stock reference facts (12-12)
§3), and MYLevel 3 takes it into PACTOR-2 SL1 as it takes `0x59A` into PACTOR-3.
"""

from types import SimpleNamespace

import pytest

from hfmodem.shrike import arq, pactor1
from hfmodem.shrike.arq import State
from hfmodem.shrike.ptc import PtcHost
from hfmodem.shrike.spec import Protocol
from hfmodem.shrike.station_runtime import _apply_level
from hfmodem.tests.shrike.test_p2_callee import Announcing, word
from hfmodem.tests.shrike.test_p3_offer import cs_event


def chat_call(repeats):
    """The station as the chat call leaves it: MYLevel 3, linked at 200 Bd on
    CS1, packet 1 keyed and answered by `repeats` CS1 repeat requests."""
    seam = Announcing()
    host = PtcHost(peer=seam, mycall='W9SSJ')
    host._store('MYLEVEL', '3')
    tx = SimpleNamespace(p1_status_bits45=None)
    _apply_level(host, tx)
    assert tx.p1_status_bits45 == 3
    host.arq.on_host_connect('W9SSJ', 'NC3Z')
    host.on_rx_event(cs_event(pactor1.CS_ACK_A))
    host.tick()
    host.arq.on_host_data(b'10 de W9SSJ~#14 <LOC:EN63BC>~#')
    for _ in range(repeats):
        host.on_rx_event(cs_event(pactor1.CS_ACK_A))
        host.tick()
    assert host.protocol is Protocol.PACTOR1 and host.arq.state is State.CONNECTED
    assert set(seam.bits) == {3}
    return host, seam


@pytest.mark.parametrize('repeats', [2, 0], ids=['1442Z', '1447Z'])
def test_nc3z_6a9_to_our_0x31_enters_p2_sl1(repeats):
    host, seam = chat_call(repeats)
    host.on_rx_event(word(pactor1.CS_6A9))
    assert host.protocol is Protocol.PACTOR2
    assert host.pactor2_only and host._p2_ceiling_from_grant
    assert host.arq.speed_level == 1 and host.arq.ladder is arq.P2_LADDER
    assert host.arq.state is State.CONNECTED
    assert seam.packets[-1][0] is Protocol.PACTOR2 and not seam.p3
    # NC3Z repeats its accept until it reads the entry; that is not a refusal.
    for _ in range(11):
        host.on_rx_event(word(pactor1.CS_6A9))
        host.tick()
    assert host.protocol is Protocol.PACTOR2
    assert not any('withdrawn' in line for line in host.log_lines)


def test_nc3z_0x59A_to_the_same_call_still_enters_p3():
    host, seam = chat_call(0)
    host.on_rx_event(word(pactor1.CS_59A))
    assert host.protocol is Protocol.PACTOR3 and not host.pactor2_only


def test_the_p2_cap_ends_with_the_contact():
    host, seam = chat_call(0)
    host.on_rx_event(word(pactor1.CS_6A9))
    host.arq.on_host_abort()
    _apply_level(host, SimpleNamespace(p1_status_bits45=None))
    assert host.p2_grant_6a9 and not host.pactor2_only


@pytest.mark.parametrize('level, grant', [('1', False), ('2', False), ('3', True)])
def test_only_mylevel_3_reads_6a9_as_the_p2_accept(level, grant):
    # MYLevel 2 enters P2 on 0x6A9 through `pactor2_only`; MYLevel 1 offers nothing.
    host = PtcHost()
    host._store('MYLEVEL', level)
    _apply_level(host, SimpleNamespace(p1_status_bits45=None))
    assert host.p2_grant_6a9 is grant
