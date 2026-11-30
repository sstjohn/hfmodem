# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A changeover offer the break-in refused, and the turn taken without an answer.

WS8EOC 80 m 2026-11-25 01:45:22Z (arm fa65d1f3). Our CS6s at holds 38-39
(log:973, :988) moved the gateway from the long cycle to the short one, and
its first short packet we read was the offer: SL1, empty, status 0x40, frame
@ 5842341 (log:1002). The two cycle changes had cleared the reply pair, so
the break-in was refused, "no fresh corroborated packet/control phase pair"
(log:1007), and CS1 ACK went out instead (TX[54], log:1008). The gateway
carried on as the ISS with 0x01 (log:1051) and never offered again.
TX[57]-[59] keyed our changeover behind that packet, +86 ms past its end
(log:1056), and nothing stood in any of their answer slots. TX[60] handed the
turn back (log:1104), and at hold 50 (log:1182) the unread changeover was
taken as read: our counter 1 went out 34 times from TX[65] (log:1191) and drew
CS1 or nothing until our QRT.

The grid is replayed from the transcript: each emitted control's leading pulse
and each CRC-valid frame, in log order, as `test_p3_breakin_timing` replays the
11:19 coordinates.
"""
import re

import pytest

from hfmodem.shrike import arq, onair, p3frame, pactor1, placement, rxfront, spec
from hfmodem.shrike.ptc import Protocol
from hfmodem.tests.shrike.test_p3_breakin_d5 import Seam
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import arm_log
from hfmodem.tests.shrike.test_p3_presence_progress_1003 import opportunity

P3 = spec.Protocol.PACTOR3
SHORT, LONG = 60000, 180000
ARM = '20261125T014521Z'

HOLD = re.compile(r'\[grid\] hold (\d+) slot (\d+)')
PULSE = re.compile(r'\[ack\] P3 pulse centers ch5=(\d+) ch12=(\d+); audio start=(\d+)')
FRAME = re.compile(r'\[p3\] frame @ (\d+) \(.*\), (short|long),')
PACKET = re.compile(r'HOLD RX .* SL(\d) DATA \d+B status=0x([0-9a-f]{2}) .*\[CRC-VALID')
LOSS = re.compile(r'CAPTURE LOSS: the input lost (\d+) samples')
HOLE = re.compile(r'at sample (\d+), [^:]*: (air missing|the stream clock stepped)')
PLACED = re.compile(r'TX\[\d+\] P3 BREAK-IN 3B -> SL\d( \+\d+ ms past .* cycle\(s\) on\))')


def replayed(arm, lo, hi, status=None, holes=None, moved=None):
    """The IRS grid at line `hi`, and the slot the last hold aimed. `status`
    maps a packet's line to the status read there instead, `holes` a line to a
    capture hole (samples, at) noted before it, and `moved` a frame's line to
    samples its reading is moved by."""
    lines = arm_log(arm).read_text(errors='replace').splitlines()
    g = slot = frame = None
    for line, text in enumerate(lines[lo - 1:hi], lo):
        if holes and line in holes:
            g.note_capture_loss(holes[line][0], at=holes[line][1])
        if m := HOLD.search(text):
            hold, slot = int(m[1]), int(m[2])
            if g is not None:
                g.cycles = hold
        elif (m := PULSE.search(text)) and slot is not None:
            if g is None:
                g = onair._MasterGrid(int(m[3]) + 666 - slot * SHORT, SHORT, 8880,
                                      packet_n=38880, cs_n=10080, d_max_n=6240)
                g.protocol = P3
                g.acquired = g.corroborated = True
                g.sending = False
                g.cycles = hold
            g.note_p3_control(min(int(m[1]), int(m[2])))
        elif (m := LOSS.search(text)) and int(m[1]) and g is not None:
            # The newest hole is the last the line lists.
            at, kind = HOLE.findall(text)[-1]
            note = g.note_capture_loss if kind == 'air missing' else g.note_capture_step
            note(int(m[1]), at=int(at))
        elif m := FRAME.search(text):
            frame = int(m[1]) + (moved or {}).get(line, 0), m[2] == 'long'
        elif (m := PACKET.search(text)) and frame is not None and g is not None:
            sl, logged = int(m[1]), int(m[2], 16)
            at, long = frame
            path = (placement.LONG_PATHS if long else placement.SPEED_PATHS)[sl]
            width = (rxfront._packet_span(rxfront._frame_span(path))
                     + p3frame.DATA_OFFSET * rxfront.SPS)
            g.note_p3_packet(at - p3frame.DATA_OFFSET * rxfront.SPS, width,
                             LONG if long else SHORT, swapped=None,
                             identity=(False, sl, (status or {}).get(line, logged), b''))
            g.regear(long)
            frame = None
    return g, slot


def placed(g, slot, tmp_path):
    tx = onair.RadioTx(None, transmit=False, settle=.040, outdir=tmp_path)
    tx.aim(g, slot)
    return tx._place_breakin(), tx.unplaceable


def flown(arm, line):
    return PLACED.search(arm_log(arm).read_text(errors='replace').splitlines()[line - 1])[1]


def test_the_offer_at_hold_40_places_the_break_in_from_its_own_onset(tmp_path):
    lines = arm_log(ARM).read_text(errors='replace').splitlines()
    assert 'status=0x40' in lines[1001] and 'NOT PLACED' in lines[1006]
    g, slot = replayed(ARM, 790, 1007)
    assert slot == 97
    assert g.breakin_refusal(g.peer_packet_end(slot)) is None
    where, why = placed(g, slot, tmp_path)
    assert why is None
    # Where TX[57] went behind the 0x01 packet three cycles later.
    assert where == flown(ARM, 1056).replace('6018021', '5838021')


def test_a_packet_without_the_offer_on_the_same_history_is_still_refused(tmp_path):
    g, slot = replayed(ARM, 790, 1007, status={1002: 0x00})
    assert "no fresh corroborated" in g.breakin_refusal(g.peer_packet_end(slot))
    where, why = placed(g, slot, tmp_path)
    assert where == " on the held grid" and "no fresh corroborated" in why


def test_an_offer_behind_a_capture_hole_is_no_fresh_timing(tmp_path):
    # Hold 40 again, with 4 ms of air lost just before the offer's frame: the
    # hole voids every control before it, so the offer has none to pair with.
    g, slot = replayed(ARM, 790, 1007, holes={1001: (200, 5830000)})
    assert "no fresh corroborated" in g.breakin_refusal(g.peer_packet_end(slot))


def test_an_offer_off_the_peer_s_raster_is_no_fresh_timing():
    # The same offer read 30 ms off the comb the peer's long packets left:
    # further than the tracker calls one transmission, so not this raster.
    g, slot = replayed(ARM, 790, 1007, moved={1001: round(.030 * onair.FS)})
    assert "no fresh corroborated" in g.breakin_refusal(g.peer_packet_end(slot))


@pytest.mark.parametrize('arm, lo, tx_line', [
    ('20261125T014521Z', 790, 1056),    # TX[57], behind 0x01 on a fresh pair
    ('20261121T154425Z', 250, 370),     # TX[18], behind the 0x42 offer
    ('20261117T041533Z', 300, 439),     # TX[24], behind the 0x42 offer
    ('20261117T041533Z', 640, 778),     # TX[40], behind the 0x43 offer
])
def test_flown_placements_are_kept(arm, lo, tx_line, tmp_path):
    g, slot = replayed(arm, lo, tx_line)
    where, why = placed(g, slot, tmp_path)
    assert why is None and where == flown(arm, tx_line)


def test_the_offer_alone_places_ws8eoc_1544_tx36_where_the_cs6_transition_did(tmp_path):
    # TX[36], behind the 0x41 offer one cycle after our CS6 (log:716). The arm
    # placed it on the CS6's transition pair, which this replay does not carry,
    # so this pins the offer path, not the flown one: it lands where that did.
    g, slot = replayed('20261121T154425Z', 600, 734)
    where, why = placed(g, slot, tmp_path)
    assert why is None and where == flown('20261121T154425Z', 734)


def test_k4msu_0444_the_offer_behind_our_cs6_places_as_ws8eoc_hold_40_does(tmp_path):
    # K4MSU 80 m 2026-11-21 04:44:29Z hold 23: the same shape as hold 40. TX[30]
    # CS6 (log:560) after the hole at log:547, then the short 0x40 offer
    # (log:574) refused for want of a pair (log:579).
    g, slot = replayed('20261121T044429Z', 400, 579)
    assert g._p3_reply_timing().control_phase == 2612501       # TX[30]'s pulse
    where, why = placed(g, slot, tmp_path)
    assert why is None
    assert where == (" +85 ms past the peer's packet end (its onset read at "
                     "sample 2689300, +815 ms, 0 cycle(s) on)")


def test_ve3kpg_0538_places_on_the_raster_the_hole_moved(tmp_path):
    # VE3KPG 80 m 2026-11-06 05:38:08Z hold 82: the 0x40 read tracked
    # (log:1414), 4 ms lost behind it (log:1418), the same offer at the
    # pre-key (log:1421) and the refusal (log:1426). The pre-key frame lies in
    # front of the hole, so it is turned away; the tracked one, moved back by
    # the hole, projects onto it.
    g, slot = replayed('20261106T053808Z', 1200, 1426)
    end = g.peer_packet_end(slot)
    assert end.at == 10041584 - 4320 - LONG - 200
    assert end.at_slot == end.at + LONG + 158160
    where, why = placed(g, slot, tmp_path)
    assert why is None and where.startswith(" +100 ms past the peer's packet end")


def test_k4msu_0451_an_offer_read_across_a_hole_seats_nothing(tmp_path):
    # K4MSU 80 m 2026-11-07 04:51:16Z hold 63: the 0x40 frame @7641937
    # (log:1205) was decoded a cycle late, and the hole log:1194 names lies
    # inside it, so the offer is turned away and the pair stays hold 61's,
    # moved back by the hole. The arm refused (log:1211) on state this replay
    # does not carry; the offer itself measures nothing here either way.
    g, slot = replayed('20261107T045116Z', 1000, 1211)
    hold_61 = 7461937 - 4320 - 200
    assert g._p3_peer[0] == hold_61
    assert g._p3_reply_timing().packet_phase == hold_61
    # What placement the replay makes is on the offer's own raster.
    offer = 7641937 - 4320 - 200
    assert g.peer_packet_end(slot).at_slot == offer + 2 * LONG + 158160


# -- holds 40-50 at the ARQ ---------------------------------------------------

class Refusing(Seam):
    refuse = False

    def send_packet(self, sl, payload, status, breakin=False):
        if breakin and self.refuse:
            self.events.append(("refused", bytes(payload)))
            return arq.REFUSED
        return super().send_packet(sl, payload, status, breakin)


def keyed_behind_the_counter_1():
    """Hold 40's refused break-in and its ACK, then TX[57] behind 0x01."""
    io = Refusing()
    a = arq.PactorArq(io, arq.ArqConfig())
    logged = []
    io.log = logged.append
    a.role = arq.IRS
    a._enter_connected()
    a.breakin_bytes_override = 3
    a.on_rx_packet(1, b"!\rFS Y\r", 0x03, True, protocol=P3)
    a.on_cycle()
    a.on_host_data(b"\x010W 0 0\r")
    a.on_host_breakin()
    io.refuse = True
    a.on_rx_packet(1, b"", 0x40, True, protocol=P3)
    opportunity(a, source="current CRC")
    assert "unkeyed changeover refused -> ACK received packet" in logged
    io.refuse = False
    opportunity(a)                                     # hold 41
    a.on_rx_packet(1, b"", 0x01, True, protocol=P3)
    opportunity(a, source="current CRC")               # hold 42 read, TX[57] keyed
    assert io.events[-1] == ("packet", b"\x010W", True)
    assert a.role == arq.ISS and a.unconfirmed_breakin
    return a, io, logged


def test_an_unheard_changeover_is_not_taken_as_read():
    a, io, logged = keyed_behind_the_counter_1()
    for _ in range(a.cfg.p3_breakin_tries - 1):        # TX[58], TX[59]
        opportunity(a)
        assert io.events[-1] == ("packet", b"\x010W", True)
    opportunity(a)                                     # TX[60], the hand-back
    assert a.role == arq.IRS and io.events[-1][0] == "cs"
    assert "no answer read to our changeover -> IRS; bytes unacknowledged, ACK first" \
        in logged
    for _ in range(a.cfg.p3_breakin_tries + 2):        # TX[61]-[65]
        opportunity(a)
        assert a.role == arq.IRS and io.events[-1][0] == "cs"
    assert not any("taking it as read" in line for line in logged)
    assert [e for e in io.events if e[0] == "packet" and not e[2]] == []


# -- the end-of-session lines -------------------------------------------------

def _p1(cs=None, spare=None):
    return rxfront.Event(0.0, "cs" if cs is not None else "unassigned",
                         "at anchor (0 bit errors, PACTOR-1, shift normal)",
                         protocol=Protocol.PACTOR1, cs=cs, spare=spare, sense=0)


def _p3(cs):
    return rxfront.Event(0.0, "cs", "(0 bit errors, tracked)",
                         protocol=Protocol.PACTOR3, cs=cs)


# log:1778, the held cycles: 0x59A, CS1/ack, ACK x26, BREAK-IN x2, CYCLE-TOG x5, REQ.
HELD = ([_p1(spare=pactor1.CS_59A), _p1(cs=pactor1.CS_ACK_A)] + [_p3(arq.CS_ACK)] * 26
        + [_p3(arq.CS_BREAKIN)] * 2 + [_p3(arq.CS_CYCLE_TOG)] * 5 + [_p3(arq.CS_REQUEST)])


def test_the_held_line_counts_the_pactor_3_controls():
    said = onair._held_answers(HELD)
    assert re.fullmatch(r'the peer answered 36 held cycles \([^)]+\), 34 of them '
                        r'PACTOR-3 controls after 2 PACTOR-1 setup words', said), said


def test_the_verdict_is_the_pactor_3_one(capsys):
    onair._summary(HELD, [1, 2, 3], 90, [(1, 1.0)], spec.CYCLE_SHORT_S, [1, 2],
                   onair._ConnectEvidence(), ended="under test")
    verdict = next(line for line in capsys.readouterr().out.splitlines()
                   if line.startswith("verdict:"))
    assert verdict == ("verdict: the link ran in PACTOR-3 -- 34 control signals "
                       "decoded and our counter reached #2."), verdict
