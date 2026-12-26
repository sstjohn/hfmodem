# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR-3 IRS replies at the word boundary, one short cycle per window."""
from itertools import product
from types import SimpleNamespace

from hfmodem.shrike import arq
from hfmodem.shrike.onair import RadioTx
from hfmodem.shrike.ptc import PtcHost
from hfmodem.shrike.traffic import TrafficLog
from hfmodem.tests.shrike.test_v27_arq_emission_opportunity import linked

CS1, CS2, CS4, CS5, CS6 = (arq.CS_ACK, arq.CS_REQUEST, arq.CS_SPEED_UP,
                          arq.CS_NAK, arq.CS_CYCLE_TOG)


class Link:
    def __init__(self):
        self.a, self.io = linked(repeat_gear=0)
        self.phase = 10.

    def slot(self, sl=None, status=0, *, late=False, kept=None, opening=False):
        a, io = self.a, self.io
        token = a.begin_receive_opportunity()
        op = a._receive_opportunity
        op.packet_phase = self.phase
        if sl is not None:
            payload = bytes([65 + (status & 3)])
            a.on_rx_packet(sl, payload, status, True, protocol=io.protocol,
                           cycle_long=False, breakin=opening,
                           packet_phase=self.phase - 1.25 * late)
        source = ('previous CRC' if late else 'current CRC') if op.crc else None
        a.qualify_peer(token, a._link_generation, source)
        a.settle_peer_presence(elapsed_ticks=1)
        if io.pending is None or (late and not opening):
            io.send_cs(a._p3_error_reply(count=False))
        if kept is not None:
            io.pending = kept
        io._p3_answering_changeover = opening
        self.meaning = TrafficLog.control_meaning('TX', io.pending, a)
        io.emit()
        io._p3_answering_changeover = False
        a.finish_receive_opportunity(token)
        self.phase += 1.25
        return io.emissions[-1]

    def opening(self, climbs, holds, drops, *, late=False):
        self.slot(1, opening=True, kept=CS4, late=late)
        self.slot()
        if climbs == 3:
            self.slot(kept=CS4)
        for _ in range(5):
            self.slot()
        if holds == 6:
            self.slot(kept=CS1)
        for _ in range(drops):
            self.slot()
        words = [CS4] * climbs + [CS1] * holds + [CS5] * drops
        assert self.io.emissions == words


def test_k4shp_1219_170239():
    link = Link()
    link.opening(2, 6, 1)
    assert link.slot(2, 0x01, kept=CS5) == CS5
    assert link.slot(1, 0x21) == CS1
    assert link.meaning == 'ACK seq=1'
    assert link.slot(1, 0x21) == CS1
    assert link.slot(1, 0x22) == CS2


def test_k4msu_1218_170446():
    link = Link()
    link.opening(2, 5, 3)
    assert link.slot(1, 0x01) == CS1
    assert link.slot(1, 0x02) == CS2


def test_kb3pcy_1219_150604():
    link = Link()
    link.opening(3, 6, 1, late=True)
    assert link.slot(2, 0x21, late=True) == CS5
    assert [link.slot(1, st, late=True) for st in (0x21, 0x22, 0x23, 0x20)] == [
        CS2, CS1, CS2, CS1]


def test_even_descents_and_cycle_grants():
    for seq in (2, 0):  # VE3KPG 12-18 16:54, WS8EOC 12-18 17:09 and 12-19 02:17
        link = Link()
        link.slot(3, (seq - 1) % 4)
        link.slot(kept=CS5)
        assert link.slot(2, seq) == CS1
    link = Link()
    link.a.cfg.long_cycle = True
    link.slot(3, 0)
    link.slot(kept=CS5)
    assert link.slot(2, 0x21) == CS6


def test_refused_status_and_level_choose_the_word():
    for status, level, word in ((1, 1, CS1), (0x21, 1, CS2), (1, 2, CS2)):
        link = Link()
        link.slot(2, 0)
        link.slot(2, status, kept=CS5)
        assert link.slot(level, 1) == word
        assert link.slot(level, 2) == 1 - word


def test_current_duplicate_at_refused_level_releases_cs5_at_parity():
    link = Link()
    link.slot(3, 0)
    link.slot(kept=CS5)
    assert link.slot(3, 0) == CS1
    assert link.slot(2, 0, late=True) == CS1
    assert link.slot() == CS1
    assert link.io.delivered == b'A'
    assert link.slot(2, 1) == CS2
    assert link.io.delivered == b'AB'


def test_changeover_cs5_accepts_the_turn():
    for down in (False, True):
        link = Link()
        if down:
            link.slot(kept=CS5)
        link.slot(1, opening=True, kept=CS5)
        assert link.a._p3_irs.down is None
        assert [link.slot(5, 1) for _ in range(5)] == [CS2] * 5


def test_ws8eoc_0923_1918_repeated_changeover_after_cs5():
    from hfmodem.tests.shrike.test_p3_irs_reply_0923 import changeover, linked

    host, seam = linked()
    seam.defer_p3_cs = True
    a = host.arq
    words = []
    # TX[21..32]: CS4 opened at SL3, but every CRC was still the same RMS.
    for tx in range(21, 33):
        token = a.begin_receive_opportunity()
        read = tx not in (22, 25, 27, 31)
        if read:
            changeover(host)
        a.qualify_peer(token, a._link_generation, 'current CRC' if read else None)
        a.settle_peer_presence(elapsed_ticks=1)
        word = seam.words[-1] if read else host._counter_cs_for(a._p3_error_reply(count=False))
        seam._p3_keyed_word = SimpleNamespace(policy=tx == 21)
        words.append(CS4 if tx == 21 else word)
        host.on_cs_emitted(words[-1])
        a.finish_receive_opportunity(token)
    assert words[-2:] == [CS5, CS1]
    assert a._p3_irs.down is None
    assert host._counter_cs_for(a._p3_error_reply()) == CS1


def test_turn_offers_try_the_other_word_after_cs5():
    for status in (0x41, 0x61):
        for late in (False, True):
            link = Link()
            link.io.app = object()
            link.slot(2, 0)
            link.slot(kept=CS5)
            assert [link.slot(1, status, late=late) for _ in range(3)] == [CS1] * 3
            if late:
                assert link.slot(1, status, late=True) == CS5
            assert link.slot(1, status, late=late) == CS2
            assert link.io.delivered == b'AB'


def test_our_breakin_precedes_the_other_word_on_a_turn_offer():
    link = Link()
    link.slot(kept=CS5)
    assert [link.slot(1, 1) for _ in range(3)] == [CS2] * 3
    a, io = link.a, link.io
    token = a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase = link.phase
    a.on_rx_packet(1, b'B', 0x41, True, protocol=io.protocol, packet_phase=link.phase)
    assert a._breakin_armed and io.pending is None and a.p3_copy_ack is None
    a.finish_receive_opportunity(token)


def test_late_repeat_after_missed_ack_releases_cs5_on_the_recut():
    link = Link()
    assert link.slot(3, 1) == CS2
    assert link.slot(kept=CS5) == CS5
    assert link.slot(3, 1, late=True) == CS5
    assert link.slot(2, 1, late=True) == CS1
    assert link.slot() == CS1
    assert link.slot(1, 2, late=True) == CS2
    assert link.io.delivered == b'BC'


def test_cs5_keyed_over_a_late_duplicate_refuses_the_next_high_copy():
    link = Link()
    assert link.slot(2, 0) == CS1
    assert link.slot(2, 0, late=True, kept=CS5) == CS5
    assert link.slot(2, 1, late=True) == CS5
    assert link.a.rx_seq == 0
    assert link.slot(1, 1, late=True) == CS1
    assert link.a.rx_seq == 1
    assert link.slot(1, 2, late=True) == CS2
    assert link.io.delivered == b'ABC'


def test_repeats_without_cs5_keep_the_same_word():
    for late in (False, True):
        link = Link()
        for seq, word in ((1, CS2), (2, CS1)):
            assert [link.slot(1, seq, late=late) for _ in range(12)] == [word] * 12


def test_late_repeats_need_a_keyed_cs5_before_trying_the_other_word():
    link = Link()
    link.slot(kept=CS5)
    assert [link.slot(1, 1, late=True) for _ in range(3)] == [CS2] * 3
    assert link.slot(1, 1, late=True, kept=CS2) == CS2
    assert link.io.controls[-1] == CS5
    assert link.slot(1, 1, late=True) == CS5
    assert link.slot(1, 1, late=True) == CS1
    assert link.slot() == CS1
    assert link.io.delivered == b'B'
    assert sum('CS5 for late repeats of seq=1' in line for line in link.io.logs) == 1


def test_late_copy_after_probe_can_be_the_next_counter():
    link = Link()
    link.slot(kept=CS5)
    assert link.slot(1, 0, late=True) == link.slot() == link.slot() == CS1
    assert link.slot(1, 0, late=True) == CS5
    assert link.slot(1, 1, late=True) == CS2
    assert link.io.delivered == b'AB'
    assert link.a._p3_irs.ack_run == 1


def test_late_repeat_replaces_the_drivers_held_cs5():
    link = Link()
    link.slot(kept=CS5)
    a, io = link.a, link.io
    for _ in range(3):
        link.slot(1, 1, late=True)
    assert link.slot(1, 1, late=True) == CS5
    tx = SimpleNamespace(host=io, _linked_p3_grid=lambda: True,
                         _p3_keyed_word=SimpleNamespace(cs=CS5, acceptance=a.p3_acceptance))
    io._counter_cs_for = lambda cs: PtcHost._counter_cs_for(io, cs)
    token = a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase = link.phase
    assert RadioTx._p3_ordinary_reply(tx)[0] == CS5
    for _ in range(2):
        a.on_rx_packet(1, b'B', 1, True, protocol=io.protocol, packet_phase=link.phase - 1.25)
        assert RadioTx._p3_ordinary_reply(tx) == (CS1, False)
    io.emit()
    a.finish_receive_opportunity(token)
    assert a.p3_ack_phase == 1


def test_only_present_copies_can_change_the_word():
    link = Link()
    link.slot(kept=CS5)
    assert link.slot(1, 1) == CS2
    assert [link.slot(1, 1, late=True) for _ in range(5)] == [CS2, CS2, CS5, CS1, CS1]
    assert [link.slot(1, 1) for _ in range(2)] == [CS2, CS2]
    assert link.slot(1, 1, late=True) == link.slot() == CS2
    assert link.slot(1, 1, late=True) == link.slot() == CS5
    assert link.slot(1, 1, late=True) == link.slot() == CS1
    assert link.io.delivered == b'B'


def test_late_duplicate_after_last_ack_cannot_ack_unread_successor():
    link = Link()
    link.slot(kept=CS5)
    assert [link.slot(1, 1) for _ in range(3)] == [CS2] * 3
    # The ISS took the last CS2. The current seq=2 has never been read.
    assert link.slot(1, 1, late=True) == CS5
    assert [link.slot() for _ in range(3)] == [CS5] * 3
    assert link.io.delivered == b'B'
    assert link.slot(1, 2, late=True) == CS1
    assert link.io.delivered == b'BC'


def test_missing_phase_and_a_late_reader_in_a_current_window():
    link = Link()
    link.slot(kept=CS5)
    a, io = link.a, link.io
    for _ in range(3):
        link.slot(1, 1)
    token = a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase = link.phase
    for phase, word in ((None, CS2), (link.phase, CS1), (link.phase - 1.25, CS2)):
        a.on_rx_packet(1, b'B', 1, True, protocol=io.protocol, packet_phase=phase)
        assert io.pending == word
    io.emit()
    a.finish_receive_opportunity(token)
    assert a.p3_ack_phase == 0


def test_alternate_survives_a_refusal_but_not_a_keyed_ack():
    class Reply:
        _p3_pending_emitted = RadioTx._p3_pending_emitted
        _pending_p3_cs_policy = raster = None
        _pending_p3_cs_maxdown = _pending_p3_cs_p1 = False
        tx_end = 0

        def _turn_before_key(self):
            pass

        def _p3_ordinary_reply(self):
            return CS2, False

        def _send_p3_control(self, cs, **kwargs):
            if self.refused:
                return arq.REFUSED
            self.tx_end += 1
            self._p3_emitted_cs = self._p3_kept if self._p3_kept is not None else cs

    for refused in (True, False):
        link = Link()
        link.slot(kept=CS5)
        a, io = link.a, link.io
        for _ in range(3):
            link.slot(1, 1)
        token = a.begin_receive_opportunity()
        a._receive_opportunity.packet_phase = link.phase
        a.on_rx_packet(1, b'B', 1, True, protocol=io.protocol, packet_phase=link.phase)
        assert io.pending == CS1
        tx = Reply()
        tx.host = SimpleNamespace(protocol=io.protocol, arq=a, on_cs_emitted=a.on_cs_emitted)
        tx.refused = refused
        tx._p3_kept = CS2
        tx._pending_p3_cs, tx._pending_p3_cs_owner = io.pending, a.p3_tx_owner
        tx._pending_p3_cs_packet = None
        RadioTx._emit_pending_cs(tx)
        assert a.p3_ack_phase == 0
        a.finish_receive_opportunity(token)
        # If CS2 keyed, the ISS may now be on unread seq=2, waiting for CS1.
        tx.refused, tx._p3_kept = False, None
        tx._p3_emitted_cs = None
        RadioTx._emit_pending_cs(tx)
        assert tx._p3_emitted_cs == (CS1 if refused else CS2)
        assert PtcHost._counter_cs_for(io, CS2) == tx._p3_emitted_cs


def test_only_keyed_words_change_the_alternation():
    link = Link()
    link.slot(kept=CS5)
    assert [link.slot(1, 1) for _ in range(3)] == [CS2] * 3
    assert link.slot(1, 1, kept=CS2) == CS2
    assert link.io.controls[-1] == CS1 and link.a.p3_ack_phase == 0
    assert link.slot() == CS2
    assert link.slot(1, 1) == CS1
    assert link.meaning == 'ACK seq=1'
    assert link.slot() == link.slot(1, 1, late=True) == CS1
    assert [link.slot(1, 1) for _ in range(4)] == [CS2, CS2, CS2, CS1]
    assert [link.slot(1, 2) for _ in range(5)] == [CS2] * 5
    assert sum('trying CS1 for repeated seq=1' in line for line in link.io.logs) == 2


def test_sender_through_three_losses():
    flags = (False, True)
    for start, level, restart, first_heard, late in product((1, 2), (2, 3), flags, flags, flags):
        patterns = [()]
        while patterns:
            lost = patterns.pop()
            link = Link()
            link.slot(level, start - 1)
            seq, sl, ack = start, level, start & 1
            previous = sl, seq
            expected = bytes(65 + i % 4 for i in range(start - 1, start + 3))
            word = link.slot(kept=CS5)
            heard = first_heard
            for turn in range(24):
                # After the first CS5, odd events are DATA and even events replies.
                if heard:
                    if word == CS5:
                        sl = max(1, sl - 1)
                        if restart:
                            ack = CS1
                    elif word == ack:
                        seq += 1
                        assert link.io.delivered == expected[:seq - start + 1]
                        if seq == start + 3:
                            break
                        ack ^= 1
                copy = previous if late else (sl, seq)
                previous = sl, seq
                if 2 * turn + 1 in lost:
                    word = link.slot()
                else:
                    word = link.slot(copy[0], copy[1] % 4, late=late)
                heard = 2 * turn + 2 not in lost
            else:
                raise AssertionError((start, level, restart, first_heard, late, lost, link.io.emissions))
            assert link.io.delivered == expected
            if len(lost) < 3:
                first = lost[-1] + 1 if lost else 1
                patterns.extend(lost + (i,) for i in range(first, 2 * turn + 1))
