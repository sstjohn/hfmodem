# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""N5TRS 20 m 2026-12-19 17:15Z: CS6 held over our SL3 short idle.

Our SL3 long seq=1 carried the compressed message's last 69 bytes. N5TRS asked
for it four times, took the fifth with CS6, echoed CS6 over two short copies,
and then answered the idle that released the tail CS6 on every cycle, 29 of
them, with no CS5, until the link ended in QRT. The message reached the CMS.
A receiver that cannot read the frames its CS6 switched us to keeps showing
CS6; the stock sender lowers one level every `arq.P3_CS6_DOWN_REPEATS`.
"""
import re

import pytest

from hfmodem.shrike import arq, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests import evidence
from hfmodem.tests.shrike.test_p3_cs6_recovery_1203 import Wire
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle

ARM = 'onair-20261219T171138696996Z-3909f614-028c-4c99-9e38-9f06f8e53e89'
CAPTURE = evidence.OPERATOR_DATA / 'captures' / ARM
TRANSCRIPT = evidence.OPERATOR_DATA / 'working' / ARM
TAIL_TX = 'TX P3 SL3 DATA long/3.75s seq=1 type=0 status=0x01 attempt=1'
WORDS = {'ACK': 1, 'REPEAT': 1, 'REQ': 2, 'CYCLE-TOG': 6}


@pytest.fixture(scope='module')
def recorded():
    host = evidence.require_input(CAPTURE / 'p3-transfer-unconfirmed-host.bin').read_bytes()
    log = next(evidence.require_input(TRANSCRIPT).glob('pactor-current-*.log')).read_text()
    after = log[log.index(TAIL_TX):log.index('state CONNECTED -> DISCONNECTING')]
    words = [WORDS[w] for w in re.findall(r'\[traffic\] RX P3 CS\d (\S+)', after)]
    return host, words


def test_recorded_words(recorded):
    _, words = recorded
    assert words == [1] * 4 + [6] * 32


def test_held_cs6_walks_the_idle_down_to_level_1(recorded):
    host_bytes, words = recorded
    wire = Wire()
    host = PtcHost(peer=wire, mycall='W9SSJ')
    a = host.arq
    a.role, a.dxcall = arq.ISS, 'N5TRS'
    a._enter_connected()
    host.protocol = spec.Protocol.PACTOR3
    a.cfg.long_cycle = a.cycle_long = True
    a._sl = a._peer_sl = a._established_sl = 3
    a.on_host_data(host_bytes)
    a._next_seq = 1
    a._start_next_packet()
    for cs in words:
        cycle(host, cs)
        assert a.state == arq.State.CONNECTED and not a.terminal_pending
    keyed = [(long, sl, status, len(data)) for long, sl, status, data in wire.frames]
    # As flown: the long field and its four repeats, then two short copies.
    assert keyed[:7] == [(True, 3, 0x01, 69)] * 5 + [(False, 3, 0x01, 59)] * 2
    idle = keyed[7:]
    assert all(not long and status == 0x1a and n == 0 for long, _, status, n in idle)
    down = arq.P3_CS6_DOWN_REPEATS
    assert [sl for _, sl, _, _ in idle] == [3] * down + [2] * down + [1] * (len(idle) - 2 * down)
    assert sum('unread at SL' in line for line in host.log_lines) == 2
    assert a.transfer_unconfirmed['field'] and a.tx_acked_bytes == host.sent_total == 0
