# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A longpath link keeps its 1.4 s cycle in PACTOR-3 [PT-III 3], through the
answer to its first changeover."""
import numpy as np
import pytest

from hfmodem.shrike import arq, onair, placement, spec
from hfmodem.tests.shrike.onair_support import _Session

FS = onair.FS


@pytest.mark.parametrize('variant, late_ms', [('normal', 140), ('longpath', 180),
                                              ('longpath', 290)])
def test_the_answer_to_our_first_changeover_is_read_where_it_arrives(variant, late_ms):
    s = _Session(role=arq.IRS)
    a = s.host.arq
    a.connect_variant = variant
    cycle = round(a.cycle_s * FS)
    a.cfg.speed_up, a.cfg.traffic_sl = 'hold', 1
    a.on_host_data(b'N0CALL')
    a.on_host_breakin()
    a.on_rx_packet(1, b'', 0, True)
    a.on_cycle()
    assert a.unconfirmed_breakin and a.role == arq.ISS
    start, end = 600_000, 600_000 + round(.816 * FS)
    g = onair._MasterGrid(32690, cycle, 8880, packet_n=round(spec.P1_PACKET_S * FS),
                          cs_n=5760, d_max_n=6240)
    g.protocol, g.sending, g.keyed_slot = spec.Protocol.PACTOR3, True, 9
    g._p3_keyed_reply = (9, start, end, cycle)
    g.rx_due = lambda _slot: end + round(.075 * FS)
    s.host.peer.raster = g
    s.rx.new_cycle()
    air = np.random.default_rng(3).normal(0, .001, start + cycle - 1800 - end).astype(np.float32)
    word = placement.control_burst(arq.CS_SPEED_UP, tail=True, swapped=None)
    at = round(late_ms * FS / 1000)
    air[at:at + word.size] += .2 * word[:air.size - at]
    assert s.rx.control_signal_in(air, end, g)[0] == arq.CS_SPEED_UP


@pytest.mark.parametrize('variant, short, long', [('normal', 60000, 180000),
                                                  ('longpath', 67200, 201600)])
def test_the_long_answer_is_two_of_the_links_own_slots_after_the_short(variant, short, long):
    s = _Session(role=arq.IRS)
    s.host.arq.connect_variant = variant
    g = onair._MasterGrid(0, short, 8880, packet_n=46080, cs_n=5760, d_max_n=6240)
    assert (onair._p3_cycle_n(s.host), onair._p3_cycle_n(s.host, long=True)) == (short, long)
    assert g._comb_reply_n(True) - g._comb_reply_n(False) == 2 * short
    replies = [onair._P2KeyedReply(1, 0, 0, cycle, False).nominal for cycle in (short, long)]
    assert replies[1] - replies[0] == 2 * short


@pytest.mark.parametrize('ticks', [1, 3])
@pytest.mark.parametrize('variant, slot_s', [('normal', 1.25), ('longpath', 1.4)])
def test_a_packet_read_late_settles_the_skipped_cycle_it_belongs_to(variant, slot_s, ticks):
    a = _Session(role=arq.IRS).host.arq
    a.connect_variant, a._cycle_long = variant, ticks == 3
    a.on_rx_packet(1, b'abc', spec.status_byte(1), True)
    a.begin_receive_opportunity()
    op = a._receive_opportunity
    op.packet_phase, op.cycle_ticks, op.irs_data, op.peer_window = 100.0, ticks, True, True
    a._p3_settle_reception(op, elapsed_ticks=2 * ticks)
    assert a._p3_rx_errors == 2
    a._p3_correct_previous_crc(100.0 - ticks * slot_s, 1)
    assert a._p3_rx_errors == 1
