# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The called side of Robust Connect, replayed against two stock callees.

NC3Z answering KJ5XF (14120 kHz, 2026-12-11 15:51:49Z) and AI4Y answering
K4MCK (Kiwi 0925), each as a third station heard it: the Robust Call, the k9
opening and the level-2 callsign packet, with the callee's FSK answer, P2 CS1
and P2 grant between them. We stand in the callee's place: the standby search
finds the call, and every word we would key is placed against the one the
stock callee keyed. K4MCK's callsign leads with one IDLE, and AI4Y, a PACTOR-3
station, granted it with entry 6, as we do. KJ5XF's leads with two, asking
PACTOR-4, and NC3Z granted it with entry 7, as we do; the PACTOR-4 opening
behind it is `test_p4_robust_callee_1222`.
"""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, p2rx, p3acquire, pactor1, ptc, robust, rxfront
from hfmodem.shrike.arq import State
from hfmodem.shrike.ptc import PtcHost
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.evidence import require_input
from hfmodem.tests.shrike.test_grid import _Rig
from hfmodem.tests.shrike.test_identify import Clock

FS = 48000
FIXTURES = Path(__file__).parent / "fixtures"
TAPES = {
    "nc3z": (FIXTURES / "nc3z-1211-robust-callee.wav", "NC3Z", 7),
    "ai4y": (FIXTURES / "k4mck-0925-kiwi-robust-p3.wav", "AI4Y", 6),
}
"""Tape, the station called, and the word it granted the callsign with."""
SPREAD_N = round(.004 * FS)
"""How far a stock callee's P2 words may stand from ours once both are counted
from their own station's FSK answer: the exact-word cluster's half-width."""


NEAR_N = round(.003 * FS)
"""How close our answer's onset must come to the instant it is aimed at."""
AIR_RESIDUAL_N = round(.015 * FS)
"""The Air's FTDX10 keys 15 ms late on the air (KiwiSDR witness, 2026-12-11)."""


def _stock_answer(air, start):
    theirs = p1rx.sweep_robust_answer(air[start + round(.8 * FS):start + round(1.2 * FS)], 0, .3)
    assert theirs is not None and (theirs.entry, theirs.bits) == (0, 20) and theirs.errors <= 1
    return theirs


def _p2_words(audio, at: int, radius: int) -> list[tuple[int, int]]:
    """Every exact twenty-bit word of the whole CS-burst table whose reference
    lies within `radius` of `at`, as (entry, reference); `robust._exact` reads
    only the words our bridge acts on, and NC3Z keyed entry 7."""
    z = p2rx.bin_phasors(audio, FS)
    table = p2rx.cs_table(True)
    frame = round(at / FS * p2rx.ACQ_RATE) + p2rx.CS_FRAME_LAG
    found = []
    for d in range(-round(radius / FS * p2rx.ACQ_RATE), round(radius / FS * p2rx.ACQ_RATE) + 1):
        for swap in (False, True):
            soft = p2rx.cs_softs(z, p2rx.CENTRE_BIN_PAIR, frame + d, swap, p2rx.CS_BITS)
            if soft is None or not np.any(soft):
                continue
            exact = np.flatnonzero(np.count_nonzero(table != (soft < 0), axis=1) == 0)
            found += [(int(e), round((frame + d - p2rx.CS_FRAME_LAG) / p2rx.ACQ_RATE * FS))
                      for e in exact]
    return found


class _Tx:
    """Where `onair.RadioTx` would key each word, on the grid it is aimed at."""

    settle = .04
    refused = False

    def __init__(self):
        self.keyed, self.raster, self.slot = [], None, None

    def attach(self, host):
        self.host = host

    def aim(self, raster, slot):
        self.raster, self.slot = raster, slot
        return raster.boundary(slot)

    def send_robust_answer(self, entry=0):
        self.keyed.append((self.slot, "FSK", entry, self.raster.boundary(self.slot)))

    def send_p1_cs(self, index):
        self.keyed.append((self.slot, "P1", index, self.raster.boundary(self.slot)))

    def send_cs(self, index, **_):
        self.keyed.append((self.slot, "P3", index, self.raster.boundary(self.slot)))

    def send_p2_cs(self, index):
        self.raster._p2_reply_shift(self.slot)
        self.keyed.append((self.slot, "P2", index,
                           self.raster.boundary(self.slot) + onair.P2_PHASE_DELAY_N))

    def send_packet(self, sl, payload, status, breakin=False):
        self.keyed.append((self.slot, "P3 changeover" if breakin else "P3 packet", status, payload))

    def send_p2_packet(self, sl, payload, status):
        self.keyed.append((self.slot, "P2 packet", status, payload))

    def send_p2_breakin(self, payload, status, *, level=1):
        self.keyed.append((self.slot, "P2 changeover", status, payload))


def _host(tx, mycall="NC3Z", *, p4=True, **settings):
    host = PtcHost(tx, mycall=mycall)
    host.robust_callee, host.p4_callee = True, p4
    for name, value in settings.items():
        host._store(name, value)
    host.arq.on_host_listen(True)
    return host


def _bridged(tape, **settings):
    """Our callee in the stock callee's place: the call, our keys, the tape
    compensated to the call's offset, and the grid."""
    path, mycall, _ = TAPES[tape]
    live = onair._ReplayInput(str(path))
    start, call = onair._await_call(live, mycall, 3)
    assert call.variant == "Robust"
    heard = p3acquire.compensate(live.audio, call.offset_hz) if call.offset_hz else live.audio.copy()
    live = onair._Retuned(live, call.offset_hz)
    tx = _Tx()
    host = _host(tx, mycall, **settings)
    raster = onair._called_grid(start, call, tx.settle, offset_n=0)
    tx.aim(raster, 0)
    host.on_rx_event(rxfront.Event(0.0, "connect", call.report(), connect=call))
    assert host.arq.state == State.CONNECTED and host.arq.connect_variant == "robust"
    assert onair._answer_robust_call(live, raster, tx, host, start, 1) == 3
    return start, call, heard, tx, host, raster


@pytest.mark.parametrize("tape", TAPES)
def test_the_recorded_robust_call_is_answered_and_bridged_where_the_stock_callee_keyed(tape):
    start, call, air, tx, host, raster = _bridged(tape)
    _, _, granted = TAPES[tape]
    (s0, form0, entry0, fsk), (s1, form1, entry1, cs1), (s2, form2, entry2, grant) = tx.keyed
    assert [(s0, form0, entry0), (s1, form1, entry1), (s2, form2, entry2)] == [
        (0, "FSK", 0), (1, "P2", 0), (2, "P2", granted)]
    # The answer word keys the stock turnaround past the 0.88 s frame.
    assert fsk == start + p1rx.CALL_B_N + round(onair.ROBUST_ANSWER_S * FS)
    theirs = _stock_answer(air, start)
    assert theirs.sense == int(call.inverted)
    if tape == "nc3z":
        assert abs(start + round(.8 * FS) + round(theirs.at * FS) - fsk) <= NEAR_N
    # Each P2 word keys `robust_reply_n` past the caller's reference, and stands
    # where the stock callee's did against the stock callee's own answer word.
    turnaround = start + round(.8 * FS) + round(theirs.at * FS) - fsk
    for slot, ours, word in ((1, cs1, 0), (2, grant, granted)):
        due = start + slot * raster.slot_n + onair.P2_PHASE_DELAY_N
        heard = robust.hear_caller(air, 0, due, reach=onair.ROBUST_CALLEE_REACH_N)
        assert heard is not None and heard.kind == ("opening", "packet")[slot - 1]
        assert ours == heard.ref + raster.robust_reply_n, slot
        at = [at for entry, at in _p2_words(air, ours + turnaround, round(.010 * FS))
              if entry == word]
        assert at and abs(np.median(at) - ours - turnaround) <= SPREAD_N, (slot, at)
    assert host.arq.dxcall == {"nc3z": "KJ5XF", "ai4y": "K4MCK"}[tape]
    # The link is PACTOR-3 only once the caller's entry reads.
    assert host._link_up and host.protocol is Protocol.PACTOR2 and host.robust_entry_due()


def _caller_packet(host, tx, raster, slot, protocol, sl, status):
    tx.aim(raster, slot)
    host.on_rx_event(rxfront.Event(slot * 1.25, "packet", "", protocol=protocol,
                                   packet=(sl, status, b"", True)))
    host.arq.on_cycle()
    return [form for at, form, *_ in tx.keyed if at == slot]


@pytest.mark.parametrize("counter", range(4))
@pytest.mark.parametrize("coding,field,grant", [
    (0, "7739731e1e", None),
    (0, "1e77397373", 6),
    (0, "1e1e6e6333", 7),
    (0, "1e1e773973", 7),
    (0, "1e1e1e7739", 7),
    (0x18, "2a3ab44512320f8f87c7c3e3e1f1", None),
    (0x18, "0f0f2a3ab44512320f8f87c7c3e3", 6),
    (0x10, "0f8f87071565a88e05671e1e0f8f", 7),
])
def test_only_leading_idles_choose_the_grant(counter, coding, field, grant):
    tx = _Tx()
    host = _host(tx)
    call = p1rx.Connect("Robust", "NC3Z", False)
    raster = onair._called_grid(0, call, tx.settle, offset_n=0)
    tx.aim(raster, 0)
    host.on_rx_event(rxfront.Event(0.0, "connect", "", connect=call))
    host.take_robust_opening()
    tx.aim(raster, 2)
    host.take_robust_callsign(2 if coding else 1, coding | counter, bytes.fromhex(field))
    assert host.protocol is Protocol.PACTOR2 and host._grant_counter == counter
    assert tx.keyed[-1][1:3] == ("P2", grant if grant else counter % 2)
    assert host.robust_entry_due() == (grant is not None)
    assert host.p4_entry_due() == (grant == 7)
    if grant == 6:
        for seq in range(4):
            packet = rxfront.Event(3.75, "packet", "", protocol=Protocol.PACTOR3,
                                   packet=(1, 0x18 | seq, b"", True))
            assert host._granted_entry(packet) == (seq == (counter + 1) % 4)
        assert _caller_packet(host, tx, raster, 3, Protocol.PACTOR3, 1, 0x18 | ((counter + 1) % 4)) == ["P3"]
        assert host.protocol is Protocol.PACTOR3 and not host.robust_entry_due()


@pytest.mark.parametrize("field,count", [
    ("", 0), ("0f", 0), ("0f0e", 0), ("0f8f", 1), ("0f8f87", 1),
    ("0f8f8706", 1), ("0f8f87c7", 2), ("1e1e", 0),
])
def test_coded_prefix_counts_only_complete_idle_words(field, count):
    assert robust.leading_idles(bytes.fromhex(field), 0x18) == count


def test_a_two_idle_callsign_is_granted_pactor3_by_a_station_without_pactor4():
    """KA3ZAI's callsigns at counter 2 took our entry 6 into PACTOR-3 on
    2026-12-11 at 21:23Z and 21:28Z. NC3Z's sat out 73 CS1s (12-21 15:51Z)."""
    start, call, air, tx, host, raster = _bridged("nc3z", p4=False)
    assert [(slot, form, entry) for slot, form, entry, _ in tx.keyed] == [
        (0, "FSK", 0), (1, "P2", 0), (2, "P2", 6)]
    assert host.protocol is Protocol.PACTOR2 and host.robust_entry_due()
    assert not host.p4_entry_due()
    assert _caller_packet(host, tx, raster, 3, Protocol.PACTOR3, 1, 0x1b) == ["P3"]
    assert host.protocol is Protocol.PACTOR3


def test_host_traffic_waits_for_the_granted_entry_and_follows_it_into_pactor3():
    """KA3ZAI 2026-12-11: the away greeting went out as PACTOR-3 changeovers
    behind our entry 6 while the caller was still repeating its callsign in
    PACTOR-2. The link is PACTOR-2 and the grant is every answer until the
    caller's entry reads; then the link is PACTOR-3 and the traffic flows."""
    start, call, air, tx, host, raster = _bridged("ai4y")
    host.arq.on_host_data(b"away\r")
    host.arq.on_host_breakin()
    # The callsign again: the grant again, and no changeover.
    assert _caller_packet(host, tx, raster, 3, Protocol.PACTOR2, 2, 0x19) == ["P2"]
    assert tx.keyed[-1][2] == 6 and host.protocol is Protocol.PACTOR2
    # The entry at the next counter reads, the link follows it, and the
    # traffic takes the turn there, as PIII_Complete_1's callee took it.
    assert _caller_packet(host, tx, raster, 4, Protocol.PACTOR3, 1, 0x1a) == ["P3 changeover"]
    assert host.protocol is Protocol.PACTOR3 and not host.robust_entry_due()
    assert "granted entry read -> link in PACTOR-3" in host.log_lines


def test_a_caller_that_never_enters_pactor3_takes_host_traffic_in_pactor2():
    start, call, air, tx, host, raster = _bridged("ai4y")
    host.arq.on_host_data(b"away\r")
    host.arq.on_host_breakin()
    slot = 3
    while host.robust_entry_due():
        assert _caller_packet(host, tx, raster, slot, Protocol.PACTOR2, 2, 0x19) == ["P2"]
        slot += 1
    assert host._grants_keyed == ptc.GRANT_BUDGET and host.protocol is Protocol.PACTOR2
    assert _caller_packet(host, tx, raster, slot, Protocol.PACTOR2, 2, 0x1a) == ["P2 changeover"]


@pytest.mark.wall_clock
def test_the_callsign_is_read_and_answered_inside_the_holdback():
    """The callsign slot's read stops `holdback` short of our PTT: the decode and
    the render have that long. 916 samples is the station's card (K4MSU 1126)."""
    path, mycall, _ = TAPES["nc3z"]
    live = onair._ReplayInput(str(path))
    start, call = onair._await_call(live, mycall, 3)
    tx = _Tx()
    host = _host(tx, mycall)
    raster = onair._called_grid(start, call, tx.settle, offset_n=0)
    tx.aim(raster, 0)
    host.on_rx_event(rxfront.Event(0.0, "connect", call.report(), connect=call))
    host.take_robust_opening()
    settle_n, holdback = round(tx.settle * FS), 916
    first = start + raster.slot_n + raster.robust_reply_n - settle_n - holdback
    until = onair._robust_callee_read_until(raster, start, 2, settle_n) - holdback
    audio = live.audio[first:until]
    costs = []
    for _ in range(5):
        tx.keyed.clear()
        host = _host(tx, mycall)
        host.on_rx_event(rxfront.Event(0.0, "connect", call.report(), connect=call))
        host.take_robust_opening()
        began = time.perf_counter()
        assert onair._robust_callee_slot(raster, tx, host, start, 2, audio, first)
        costs.append(time.perf_counter() - began)
        assert [form for _, form, *_ in tx.keyed][-1:] == ["P2"]
    budget = holdback / FS - onair.TX_ADMIT_RESERVE_S
    assert sorted(costs)[2] < budget, (costs, budget)


@pytest.mark.parametrize("contype, level, bridge, why", [
    (1, "3", True, "CONType 1"),
    (0, "3", True, "CONType 0"),
    (3, "2", True, "PACTOR-3 not allowed"),
    (3, "3", False, "no robust bridge on this receiver"),
])
def test_a_robust_call_this_station_cannot_bridge_keys_nothing(contype, level, bridge, why):
    tx = _Tx()
    host = _host(tx, MYLEVEL=level)
    host.robust_callee = bridge
    host.arq.cfg.contype = contype
    call = p1rx.Connect("Robust", "NC3Z", True)
    assert host.refuses_call("Robust") == why
    host.on_rx_event(rxfront.Event(0.0, "connect", call.report(), connect=call))
    assert host.arq.state == State.LISTENING and not tx.keyed
    assert f"Robust Call to NC3Z not answered ({why})" in host.log_lines


@pytest.mark.parametrize("contype", [2, 3])
def test_contype_2_and_3_answer_a_robust_call_with_the_answer_word(contype):
    tx = _Tx()
    host = _host(tx)
    host.arq.cfg.contype = contype
    raster = onair._called_grid(0, p1rx.Connect("Robust", "NC3Z", False), tx.settle, offset_n=0)
    tx.aim(raster, 0)
    host.on_rx_event(rxfront.Event(0.0, "connect", "", connect=p1rx.Connect("Robust", "NC3Z", False)))
    assert host.arq.state == State.CONNECTED
    assert [form for _, form, *_ in tx.keyed] == ["FSK"]


def test_a_robust_call_the_arq_ignores_leaves_the_next_normal_call_a_pactor1_answer():
    tx = _Tx()
    host = _host(tx)
    raster = onair._called_grid(0, p1rx.Connect("Normal", "NC3Z", False), tx.settle, offset_n=0)
    tx.aim(raster, 0)
    ready = host.contact_ready
    host.contact_ready = lambda: False          # the previous contact's output still draining
    host.on_rx_event(rxfront.Event(0.0, "connect", "", connect=p1rx.Connect("Robust", "NC3Z", True)))
    assert host.arq.state == State.LISTENING and not tx.keyed
    assert not host.robust_answering and host._caller_digit
    host.contact_ready = ready
    host.on_rx_event(rxfront.Event(0.0, "connect", "", connect=p1rx.Connect("Normal", "NC3Z", False)))
    assert host.arq.state == State.CONNECTED and host.arq.connect_variant == "normal"
    assert [(form, index) for _, form, index, _ in tx.keyed] == [("P1", 0)]
    host.deliver(b"1n0dx\r")
    assert host.arq.dxcall == "N0DX"


@pytest.mark.parametrize("tape", TAPES)
def test_the_live_answer_reaches_the_air_where_nc3z_answered_in_the_stock_sense(tmp_path, tape):
    """The Air's own path: 40 ms settle, 70 ms switching guard, the CSDelay that
    gives (16, 80 ms), and the rig's 15 ms transmit residual. Its first robust
    answers went out at +0.960 s on the capture clock and so reached the air
    100-120 ms past KJ5XF's frame; NC3Z's reached it at +0.944. The word comes
    up in the sense each stock callee answered the same call in."""
    path, mycall, _ = TAPES[tape]
    live = onair._ReplayInput(str(path))
    start, call = onair._await_call(live, mycall, 3)
    theirs = _stock_answer(p3acquire.compensate(live.audio, call.offset_hz), start)
    tx = onair.RadioTx(_Rig(), transmit=True, outdir=tmp_path, drive=.3,
                       settle=.04, tr_switch_s=.07)
    tx.live = Clock()
    tx.sessrx = SimpleNamespace(bridge=lambda a: None, skip=lambda n: None)
    tx._tx(pactor1.control_signal(pactor1.CS_SPEED), "P1 data")
    tx.live.sent.clear()
    assert tx.get_host_control('CSDELAY') == 16
    ours = tx.live.samples + FS
    raster = onair._called_grid(ours, call, tx.settle, offset_n=0,
                                response_delay_s=tx.validate_host_answer(),
                                tx_residual_n=AIR_RESIDUAL_N)
    tx.aim(raster, 0)
    tx.send_robust_answer()
    assert abs(tx.tx_audio_start + AIR_RESIDUAL_N - ours - round(.944 * FS)) <= NEAR_N
    assert raster.robust_reply_n == raster.answer_n - p1rx.CALL_B_N + round(onair.ROBUST_REPLY_S * FS)
    keyed = p1rx.sweep_robust_answer(tx.live.sent[-1], 0, .2)
    assert keyed is not None and (keyed.entry, keyed.errors) == (0, 0)
    assert keyed.sense == theirs.sense == int(call.inverted) == 1


def test_a_normal_call_answers_on_csdelay_at_the_air(tmp_path):
    call = p1rx.Connect("Normal", "NC3Z", True)
    raster = onair._called_grid(0, call, .04, offset_n=0, response_delay_s=.080,
                                tx_residual_n=AIR_RESIDUAL_N)
    assert raster.answer_n == round((.960 + .080) * FS) - AIR_RESIDUAL_N
    assert raster.robust_reply_n is None


def test_a_pactor2_irs_cycle_without_a_packet_reports_no_missing_control_signal():
    """KA3ZAI 12-11: as P2 IRS behind the robust bridge, every cycle whose packet
    did not decode logged NO CONTROL SIGNAL from the PACTOR-1 answer search,
    where no control signal is due."""
    raster = onair._called_grid(0, p1rx.Connect("Robust", "NC3Z", False), .04, offset_n=0)
    raster.protocol = Protocol.PACTOR2
    for _ in range(3):
        line = raster.update([raster.anchor + raster.slot_n // 2], linked=True)
        assert line == "P2 receive position unconfirmed this cycle"


CAPTURE_LOSS_TAPE = FIXTURES / "robust-call-1219-capture-loss.wav"
"""A Robust Call to us, our answer, and the caller's k9 opening in the two
slots after it (14120 kHz, 2026-12-19 16:40:25Z)."""


class _Answered(Exception):
    pass


class _LossTx(_Tx):
    """Refuses `refuse` as a capture loss at pre-key refuses a word, and stops at `until`."""

    refusal_cause = None

    def __init__(self, refuse, until, cause="input-loss"):
        super().__init__()
        self.refuse, self.until, self.cause = refuse, until, cause

    def _refused(self, form):
        if (self.slot, form) == self.until:
            raise _Answered
        self.refused = (self.slot, form) == self.refuse
        self.refusal_cause = self.cause if self.refused else None
        return self.refused

    def send_robust_answer(self, entry=0):
        if not self._refused("FSK"):
            super().send_robust_answer(entry)

    def send_p2_cs(self, index):
        if not self._refused("P2"):
            super().send_p2_cs(index)


def _answer_with_loss(tx):
    live = onair._ReplayInput(str(require_input(CAPTURE_LOSS_TAPE)))
    start, call = onair._await_call(live, "W9SSJ", 3)
    live = onair._Retuned(live, call.offset_hz)
    host = _host(tx, "W9SSJ")
    raster = onair._called_grid(start, call, tx.settle, offset_n=0)
    tx.aim(raster, 0)
    host.on_rx_event(rxfront.Event(0.0, "connect", call.report(), connect=call))
    return onair._answer_robust_call(live, raster, tx, host, start, 1)


@pytest.mark.parametrize("refused, answered", [
    ((0, "FSK"), (1, "FSK")),   # 16:40:27Z: the first call's answer word
    ((2, "P2"), (3, "P2")),     # 16:40:29Z: CS1 to the opening our answer drew
])
def test_a_word_refused_for_a_capture_loss_goes_out_on_the_next_slot(refused, answered):
    with pytest.raises(_Answered):
        _answer_with_loss(_LossTx(refused, answered))


def test_a_word_refused_for_anything_else_still_ends_the_answer():
    assert _answer_with_loss(_LossTx((2, "P2"), (3, "P2"), cause="guard")) is None
