# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR-3 close with a lost answer or an unread counter."""

import pytest

from hfmodem.shrike import arq, spec
from hfmodem.tests.shrike.p3_arq_support import control
from hfmodem.tests.shrike.test_p3_clean_shutdown_1002 import link, packet


class Station:
    """Read a new counter once. After QRT only the closing header matters."""

    def __init__(self, first):
        self.host, self.air = link()
        self.a = self.host.arq
        self.a._next_seq = first
        self.number = (first - 1) % 4
        self.phase = self.number & 1
        self.word = self.phase + 1
        self.qrts = []
        self.count = 0

    def packet(self, number, status, phase, awaited, *, missed=False, speed_up=False):
        self.count += 1
        assert len(self.air.keyed_bursts) == self.count
        _, payload, sent, _ = self.air.keyed_bursts[-1]
        assert (self.a.tx_seq, sent, self.a.p3_tx_request(sent), self.a.p3_tx_ack + 1) == (
            number, status, phase, awaited)
        assert sent & 3 == number
        assert self.a._inflight.p3_request == phase
        assert not self.a.terminal_confirm_started and not self.air.marker_bits
        if missed or phase == self.phase:
            return self.word
        if self.qrts:
            return phase + 1
        if number == (self.number + 1) % 4:
            self.number, self.phase = number, phase
            self.word = 4 if speed_up else phase + 1
            if sent & spec.STATUS_QRT:
                assert not payload
                self.qrts.append(number)
        return self.word

    def answer(self, word):
        control(self.host, word)
        self.host.tick()

    def finish(self, qrt_number, marker=1):
        assert self.qrts == [qrt_number]
        assert self.a.terminal_confirm_pending and not self.a.goodbye_acked
        assert self.air.marker_bits == [marker] and self.a.tx_seq == marker
        assert len(self.air.keyed_bursts) == self.count
        control(self.host, 2 - marker)
        assert self.a.terminal_confirm_pending and not self.a.goodbye_acked
        control(self.host, 1 + marker)
        assert self.a.goodbye_acked and self.a.state == arq.State.DISCONNECTED


@pytest.mark.parametrize("word", [1, 4])
def test_lost_cs2_on_idle_then_ack_of_its_repeat(word):
    s = Station(0)
    s.a.on_host_data(b"FQ\r")
    s.a._start_next_packet(breakin=True)
    assert s.packet(0, 0x00, 0, 1, speed_up=word == 4) == word
    s.answer(word)
    assert s.packet(1, 0x19, 1, 2, missed=True) == word
    s.answer(word)
    idle = s.a._inflight
    assert s.packet(1, 0x19, 1, 2) == 2  # CS2 lost
    s.a.on_host_disconnect()
    s.host.tick()
    assert s.a._inflight is idle
    assert s.packet(1, 0x19, 1, 2) == 2
    s.answer(2)
    assert s.packet(2, 0x9a, 0, 1) == 1
    s.answer(1)
    s.finish(2)
    assert s.a.tx_acked_bytes == 3 and s.a.transfer_unconfirmed is None


@pytest.mark.parametrize("idle", [0x1a, 0x5a])
@pytest.mark.parametrize("word", [1, 2, 4, 5])
def test_idle_answer_places_qrt_in_the_same_slot(idle, word):
    s = Station(1)
    s.a.on_host_data(b"X")
    s.host.tick()
    if idle == 0x5a:
        s.a.on_host_over()
    previous = s.packet(1, 0x01, 1, 2, speed_up=word == 4)
    s.answer(previous)
    assert s.packet(2, idle, 0, 1, missed=word != 1) == (1 if word == 1 else previous)
    held = s.a._inflight
    s.a.on_host_disconnect()
    assert s.a._inflight is held and not s.a.said_goodbye
    control(s.host, word)
    if word == 1:
        assert s.a._inflight is None and not s.a.said_goodbye
        s.host.tick()
    assert s.a.said_goodbye and s.a._goodbye_cycles == 0
    if word != 1:
        s.host.tick()
        assert s.packet(2, 0x9a, 0, 1) == 1
        s.answer(1)
    if word != 2:
        assert s.packet(3, 0x9b, 1, 2) == 2
        s.answer(2)
    s.finish(3 if word == 1 else 2, marker=int(word == 2))
    assert s.a.tx_acked_bytes == 1 and s.a.transfer_unconfirmed is None


def test_repeat_request_after_lost_idle_closes_with_one_qrt():
    s = Station(0)
    s.a.on_host_data(b"FQ\r")
    s.host.tick()
    s.answer(s.packet(0, 0x00, 0, 1))
    assert s.packet(1, 0x19, 1, 2, missed=True) == 1
    s.a.on_host_disconnect()
    s.host.tick()
    s.answer(s.packet(1, 0x19, 1, 2, missed=True))
    s.answer(s.packet(1, 0x99, 1, 2))
    s.finish(1, marker=0)
    s.host.tick()
    assert [row[2] for row in s.air.keyed_bursts] == [0x00, 0x19, 0x19, 0x99]
    assert s.a.tx_acked_bytes == 3 and s.a.transfer_unconfirmed is None


def test_cs4_at_stall_budget_can_still_answer_the_idle():
    host, air = link()
    a = host.arq
    a._next_seq = 1
    host.tick()
    for _ in range(a.cfg.p3_established_stall_repeats):
        control(host, 4)
        host.tick()
    assert a._inflight.cs4_repeats == a.cfg.p3_established_stall_repeats - 1
    a.on_host_disconnect()
    control(host, 4)
    assert air.last[2] == 0x9a
    control(host, 1)
    assert air.last[2] == 0x9b and not a.terminal_confirm_started


@pytest.mark.parametrize("idle", [0x1a, 0x5a])
@pytest.mark.parametrize("read", [False, True])
def test_two_silent_windows_after_close_reuse_the_idle_counter(idle, read):
    s = Station(2)
    if idle == 0x5a:
        s.a.on_host_over()
    s.host.tick()
    assert s.packet(2, idle, 0, 1, missed=True) == 2
    s.host.tick()  # silence before the close does not count
    assert s.packet(2, idle, 0, 1, missed=not read) == (1 if read else 2)
    s.a.on_host_disconnect()
    s.host.tick()
    assert s.packet(2, idle, 0, 1, missed=not read) == (1 if read else 2)
    assert not s.a.said_goodbye and s.a._goodbye_cycles == 0
    s.host.tick()
    assert s.packet(2, 0x9a, 0, 1) == 1
    assert s.a.said_goodbye and s.a._goodbye_cycles == 0
    s.answer(1)
    assert s.packet(3, 0x9b, 1, 2) == 2
    assert s.a._goodbye_cycles == 1
    s.answer(2)
    s.finish(3 if read else 2, marker=0)


@pytest.mark.parametrize("idle", [0x1a, 0x5a])
@pytest.mark.parametrize("head_only", [False, True])
def test_cs3_over_closing_idle_owes_one_ack_before_breaking_in(idle, head_only):
    host, air = link()
    a = host.arq
    # Descend on an odd counter so the old turn expects CS2 on number 2.
    a._next_seq = 1
    a.speed_level = 2
    host.tick()
    control(host, 5)
    host.tick()
    if idle == 0x5a:
        a.on_host_over()
    control(host, 1)
    host.tick()
    assert air.last == (1, b"", idle, False)
    assert (a.tx_seq, a._inflight.p3_request, a.p3_tx_ack) == (2, 1, 1)
    before = len(air.keyed_bursts)
    a.on_host_disconnect()
    if head_only:
        control(host, 3)
        host.tick()
        assert air.controls == [arq.CS_REQUEST] and a.role == arq.IRS
    air.defer_p3_cs = True
    packet(host)
    host.tick()
    assert air.controls[-1] == arq.CS_ACK and a._turn_ack_owed
    assert a.role == arq.IRS and len(air.keyed_bursts) == before
    assert not a.said_goodbye and a._goodbye_cycles == 0
    host.on_cs_emitted(arq.CS_ACK)
    packet(host)
    host.tick()
    assert air.controls.count(arq.CS_ACK) == 1
    assert a.role == arq.ISS and air.last == (1, b"", 0x98, True)
    assert (a.tx_seq, a._inflight.p3_request, a.p3_tx_ack) == (0, 0, 0)
    assert a.said_goodbye and a._goodbye_cycles == 0
    control(host, 1)
    host.tick()
    assert air.marker_bits == [1] and a.tx_seq == 1
    control(host, 2)
    assert a.goodbye_acked and a.state == arq.State.DISCONNECTED


def test_cs5_on_odd_idle_lowers_speed_but_keeps_request_and_awaited_word():
    host, air = link()
    a = host.arq
    a._next_seq = 1
    a.speed_level = 2
    host.tick()
    assert air.last == (2, b"", 0x19, False)
    a.on_host_disconnect()
    control(host, 5)
    assert air.last == (1, b"", 0x99, False)
    assert (a.tx_seq, a._inflight.p3_request, a.p3_tx_ack) == (1, 1, 1)
    control(host, 2)
    assert air.last == (1, b"", 0x9a, False)
    assert (a.tx_seq, a._inflight.p3_request, a.p3_tx_ack) == (2, 0, 0)
    control(host, 1)
    assert a.terminal_confirm_pending


@pytest.mark.parametrize("word", [None, 2])
def test_unanswered_goodbye_is_bounded_from_first_keying(word):
    host, air = link()
    host.tick()
    host.arq.on_host_disconnect()
    for _ in range(13):
        if word is not None:
            control(host, word)
        host.tick()
        if host.arq.state == arq.State.DISCONNECTED:
            break
    assert host.arq.state == arq.State.DISCONNECTED and not host.arq.goodbye_acked
    assert [row[2] for row in air.keyed_bursts] == (
        [0x1a] * (2 if word is None else 1) + [0x9a] * (arq.GOODBYE_CYCLES + 1))
    assert not air.marker_bits


@pytest.mark.parametrize("lost_cs2", [False, True])
def test_entry_then_held_cs1_closes_on_three_then_zero(lost_cs2):
    s = Station(2)
    s.host.no_p3_fallback = True
    s.a.entry_pending = True
    s.a.on_host_over()
    s.host.tick()
    assert s.a._inflight.entry and s.packet(2, 0x1a, 0, 1) == 1
    s.answer(1)
    if lost_cs2:
        for _ in range(s.a.cfg.max_retries + 1):
            assert s.packet(3, 0x5b, 1, 2) == 2
            s.host.tick()
    else:
        for _ in range(arq.UNREAD_RUNG_REPEATS + 1):
            assert s.packet(3, 0x5b, 1, 2, missed=True) == 1
            s.answer(1)
        assert s.packet(3, 0x9b, 1, 2, missed=True) == 1
        s.answer(1)
    assert s.packet(3, 0x9b, 1, 2) == 2
    spent = s.a._goodbye_cycles
    s.answer(2)
    assert s.packet(0, 0x98, 0, 1) == 1
    assert s.a._goodbye_cycles == spent + 1
    s.answer(1)
    s.finish(0 if lost_cs2 else 3)
    assert s.a.tx_acked_bytes == 0
    assert s.a.transfer_unconfirmed["status"] == 0x5b


@pytest.mark.parametrize("keyed", [False, True])
def test_requeued_idle_only_needs_a_second_qrt_if_keyed(keyed):
    host, air = link()
    a = host.arq
    air.refuse = not keyed
    host.tick()
    if keyed:
        a.requeue_inflight()
    a.on_host_disconnect()
    air.refuse = False
    host.tick()
    assert air.last[2] == 0x9a
    control(host, 1)
    if keyed:
        assert not a.terminal_confirm_started and air.last[2] == 0x9b
        control(host, 2)
    assert a.terminal_confirm_pending


def test_text_between_idle_ack_and_tick_takes_the_next_counter_before_qrt():
    host, air = link()
    a = host.arq
    host.tick()
    a.on_host_disconnect()
    control(host, 1)
    assert a.acked == 1 and a._inflight is None and a._goodbye_over is None
    assert a.on_host_data(b"FQ\r", before_qrt=True)
    host.tick()
    control(host, 2)
    assert [row[1:3] for row in air.keyed_bursts] == [
        (b"", 0x1a), (b"FQ\r", 0x03), (b"", 0x98)]
    assert a.tx_acked_bytes == 3


def test_host_close_drains_queued_text_after_the_idle():
    host, air = link()
    a = host.arq
    host.tick()
    idle = a._inflight
    a.on_host_data(b"FQ\r")
    a.on_host_disconnect()
    host.tick()
    assert a._inflight is idle and air.last[1:3] == (b"", 0x1a)
    control(host, 1)
    assert air.last[1:3] == (b"FQ\r", 0x03) and a.tx_acked_bytes == 0
    control(host, 2)
    assert air.last[1:3] == (b"", 0x98) and a.tx_acked_bytes == 3
    control(host, 1)
    assert a.terminal_confirm_pending


@pytest.mark.parametrize("level,refuse,phase,word", [
    (2, False, 0, 0), (2, True, 1, 1), (1, False, 1, 0)])
def test_give_up_preserves_last_keyed_request_and_ack_after_cs5(level, refuse, phase, word):
    host, air = link()
    a = host.arq
    a._next_seq = 3
    a.speed_level = level
    a.on_host_data(b"abc")
    host.tick()
    air.refuse = refuse
    control(host, 5)
    air.refuse = False
    assert (a._inflight.p3_request, a.p3_tx_ack) == (phase, word)
    a._give_up("retry budget")
    host.tick()
    assert (air.last[2], a.p3_tx_request(3), a.p3_tx_ack) == (0x9b, phase, word)
    control(host, word + 1)
    assert (air.last[2], a.p3_tx_request(0), a.p3_tx_ack) == (0x98, phase ^ 1, word ^ 1)
    control(host, (word ^ 1) + 1)
    host.tick()
    assert air.marker_bits == [phase] and a.tx_seq == word
    control(host, word + 1)
    assert a.goodbye_acked and a.tx_acked_bytes == 0
    assert a.transfer_unconfirmed["field"] == b"abc"
