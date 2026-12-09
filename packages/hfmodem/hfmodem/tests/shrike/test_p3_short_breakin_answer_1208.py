# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A short-cycle break-in's answer is sought behind the break-in itself.

WS8EOC 40 m, 2026-12-08 14:45Z, TX[27]-TX[29]: after `FS Y` we keyed the
compressed body's changeover three times on the 1.25 s cycle. The gateway took
the first and answered each with a zero-error CS1, read 155 ms past our audio
end. The grid had acquired d on a long packet, so the read was centred 75 ms
past the end, where an ordinary packet's answer falls; nothing was
heard, we went back to receiving, and both ends sat receiving until the link
died with the message undelivered.
"""
import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import arq, onair, spec
from hfmodem.tests import evidence
from hfmodem.tests.shrike.onair_support import _Session

CAP = (evidence.OPERATOR_DATA / 'captures'
       / 'onair-20261208T144334456935Z-9f3af3fc-f249-461a-93a2-aa7b21828cdb'
       / 'stream.wav')
CYCLE = 60000
FIRST, LAST = 2570000, 2770000
RESERVE = round(onair._SessionRx.P3_ANSWER_ACQUIRE_RESERVE_S * onair.FS)

# slot: (audio start, audio end, logged CS due, logged RX end of the next hold)
BREAKINS = {
    42: (2579502, 2619493, 2623010, 2637568),
    43: (2639500, 2679492, 2683010, 2697472),
    44: (2699502, 2739493, 2743544, 2757504),
}
# The answer clock the earlier long-cycle stint left behind (HOLD RX 40.38 s).
LONG_STINT_ANSWER = 1938240


@pytest.fixture(scope='module')
def recording():
    evidence.require_input(CAP.with_name(
        'stream-l7278-20261208T1444Z-s00000000000000000000.flac'))
    return wav.read(CAP, start=FIRST, stop=LAST).astype(np.float32)


def unconfirmed_breakin(slot, start, end, due, answer_at):
    s = _Session(role=arq.IRS)
    a = s.host.arq
    a.cfg.speed_up = 'hold'
    a.cfg.traffic_sl = 1
    a.on_host_data(b'\x010W')
    a.on_host_breakin()
    a.on_rx_packet(1, b'', 0, True)
    a.on_cycle()
    assert a.unconfirmed_breakin and a.role == arq.ISS
    g = onair._MasterGrid(32690, CYCLE, 8880, packet_n=38880,
                          cs_n=10080, d_max_n=6240)
    g.protocol, g.sending = spec.Protocol.PACTOR3, True
    g.keyed_slot = slot
    g._p3_keyed_reply = (slot, start, end, CYCLE)
    g.rx_due = lambda _slot: due
    s.host.peer.raster = g
    s.rx.p3_receive_offset_hz = -12.6
    s.rx._p3_answer_at = answer_at
    s.rx.new_cycle()
    return s, g


@pytest.mark.parametrize('answer_at', [None, LONG_STINT_ANSWER])
@pytest.mark.parametrize('slot', sorted(BREAKINS))
def test_short_breakin_reads_the_gateways_answer(recording, slot, answer_at):
    start, end, due, flown_end = BREAKINS[slot]
    s, g = unconfirmed_breakin(slot, start, end, due, answer_at)
    hi = s.rx.control_collect_until(flown_end + RESERVE, end, g)
    heard, _ = s.rx.control_signal_in(recording[end - FIRST:hi - FIRST], end, g)
    assert heard == arq.CS_ACK
