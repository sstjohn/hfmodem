# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A PACTOR-3 IRS whose CS6 draws an unchanged repeat waits before asking again.

CS6 has no answer meaning no: a peer that does not take it repeats the packet
on the cycle it was on. K4MSU 80 m 044429Z:2006-2789 set bit 5 on every short
SL1 packet, we answered every new one CS6, and it repeated 10 of 11 unchanged.
Each refusal cost a cycle, and the ACK of the repeat ended the clean run, so
CS4 never came and 11 packets went at 5 B each. The refused CS6 is now
acknowledged and not asked again for `P3_CS6_REFUSED_PACKETS` packets, and
neither the CS6 nor its repeat touches the clean run.

The end of the peer's turn keeps its CS6 for short. WS8EOC 40 m 154425Z:319-370
is the refusal there: our CS6 at :329, the repeat at :344 with the changeover
pending and refused (:348), its ACK at :349, the break-in on the invitation at
:370. The peer took that CS6 in 8 of 16 on 11-21, and in 7 of those 8 the
changeover keyed on the first short packet behind it, 1.25 s on. The CS6 is
chosen only when no break-in is pending yet.

The scenes feed the recorded packets and cycles in order.
"""
import re
import types

import pytest

from hfmodem.shrike import arq, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.p3_arq_support import Seam, linked
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import arm_log

P3 = spec.Protocol.PACTOR3
RX = re.compile(r'\[traffic\] RX P3 SL(\d) DATA (short|long)/\S+ seq=\d type=\d '
                r'status=0x([0-9a-f]{2}) ')
PAYLOAD = re.compile(r'\[traffic\] RX payload \d+B hex=([0-9a-f]*)')
TX = re.compile(r'^  TX\[\d+\] (CS[1-6]|P3 BREAK-IN) ')
WORD = {'CS1': 'ACK', 'CS2': 'ACK', 'CS4': 'CS4', 'CS6': 'CS6', 'P3 BREAK-IN': 'CS3'}
OURS = {arq.CS_ACK: 'ACK', arq.CS_REQUEST: 'ACK', arq.CS_SPEED_UP: 'CS4',
        arq.CS_CYCLE_TOG: 'CS6'}


def recorded(arm, lo, hi):
    """Lines lo..hi as ('rx', line, sl, long, status, payload),
    ('tx', line, word) and ('refused', line)."""
    rows = []
    for line, text in enumerate(arm_log(arm).read_text(errors='replace').splitlines(), 1):
        if line < lo:
            continue
        if line > hi and not (rows and len(rows[-1]) == 5):
            break
        if m := RX.search(text):
            rows.append(['rx', line, int(m[1]), m[2] == 'long', int(m[3], 16)])
        elif (m := PAYLOAD.search(text)) and rows and len(rows[-1]) == 5:
            rows[-1].append(bytes.fromhex(m[1]))
        elif m := TX.search(text):
            rows.append(('tx', line, WORD[m[1]]))
        elif 'CHANGEOVER NOT PLACED' in text:
            rows.append(('refused', line))
    return [tuple(r) for r in rows]


def flown(rows):
    return [(line, word) for kind, line, *rest in rows if kind == 'tx' for word in rest]


def irs(first):
    """Our IRS as the arm held it at `first`, a mail app attached."""
    fsm, io = linked()
    io.protocol, io.app = P3, types.SimpleNamespace()
    _, _, sl, long, status, _ = first
    fsm.speed_level = sl
    fsm._cycle_long = long
    fsm._rx_seen, fsm._expected_seq = True, status & spec.STATUS_SEQ
    return fsm, io


def replay(rows, *, breakin_after=None, speed_up_after=None):
    """Our words for the recorded packets: the packet's line for an answer it
    drew, the transmit line for what a cycle keyed on its own."""
    fsm, io = irs(next(r for r in rows if r[0] == 'rx'))
    if speed_up_after is not None:
        fsm.cfg.p3_speed_up_after = speed_up_after
    words, refuse = [], False

    def answered(line, before):
        for cs in io.controls[before:]:
            fsm.on_cs_emitted(cs)
            words.append((line, OURS[cs]))

    for row in rows:
        if row[0] == 'rx':
            _, line, sl, long, status, payload = row
            n = len(io.controls)
            fsm.on_rx_packet(sl, payload, status, True, protocol=P3, cycle_long=long)
            answered(line, n)
            if line == breakin_after:
                fsm.on_host_breakin()
        elif row[0] == 'refused':
            refuse = True
        else:
            n, keyed = len(io.controls), len(io.packets)
            io.refuse_packet, refuse = refuse, False
            ticks = 3 if fsm.cycle_long else 1
            fsm.on_cycle(elapsed_ticks=ticks, cycle_ticks=ticks)
            answered(row[1], n)
            if not io.refuse_packet:
                words += [(row[1], 'CS3') for *_, breakin in io.packets[keyed:] if breakin]
    return words, fsm, io


def answers(words):
    return [word for _, word in words]


# -- K4MSU 044429Z: the short-cycle loop ------------------------------------

K4MSU = ('20261121T044429Z', 2006, 2796)


def test_k4msu_044429_the_recorded_answers_are_eleven_cs6s_ten_refused():
    rows = recorded(*K4MSU)
    asked = [line for line, word in flown(rows) if word == 'CS6']
    assert asked == [2014, 2058, 2103, 2185, 2305, 2440, 2541, 2643, 2687, 2731, 2775]
    packets = [r for r in rows if r[0] == 'rx']
    assert {(sl, long) for _, _, sl, long, _, _ in packets[:-1]} == {(1, False)}
    assert packets[-1][1:4] == (2789, 1, True)


def test_k4msu_044429_replayed_without_a_wait_answers_as_flown(monkeypatch):
    monkeypatch.setattr(arq, 'P3_CS6_REFUSED_PACKETS', 0)
    rows = recorded(*K4MSU)
    words, _, _ = replay(rows)
    assert answers(words) == answers(flown(rows))


def test_k4msu_044429_a_refused_cs6_is_acknowledged_and_waits_two_packets():
    words, fsm, io = replay(recorded(*K4MSU))
    assert [line for line, word in words if word == 'CS6'] == [2006, 2178, 2534, 2724]
    refusals = [text for text in io.logs if text.startswith('P3 CS6 refused')]
    assert refusals == [
        f'P3 CS6 refused: the peer repeated seq={seq} on its short cycle -> ACK; '
        'no CS6 for 2 packets' for seq in (1, 0, 3, 2)]
    # The repeat behind each CS6 is acknowledged on the cycle the peer kept.
    behind = {2006: 2029, 2178: 2200, 2534: 2556, 2724: 2746}
    assert all((behind[line], 'ACK') in words for line, word in words if word == 'CS6')
    # The packet that came long anyway is acknowledged and switches the cycle.
    assert words[-1] == (2789, 'ACK') and fsm.cycle_long and fsm.cycle_request is None
    assert fsm.rx_progress == 12


# -- WS8EOC 154425Z: an honoured CS6, then the end of the peer's turn -------

@pytest.mark.parametrize('speed_up_after,climb', [
    (3, [(269, 'ACK'), (293, 'CS4')]),  # as flown
    (None, [(269, 'CS4'), (293, 'ACK')]),
])
def test_ws8eoc_154425_an_honoured_cs6_switches_the_cycle_and_the_run_climbs(
        speed_up_after, climb):
    """:222 short seq 1 with bit 5, CS6 at :229, long seq 2 at :245, then the
    run of three long packets draws CS4 at :301 as flown."""
    rows = recorded('20261121T154425Z', 222, 301)
    assert answers(flown(rows)) == ['CS6', 'ACK', 'ACK', 'CS4']
    words, fsm, _ = replay(rows, speed_up_after=speed_up_after)
    assert words == [(222, 'CS6'), (245, 'ACK'), *climb]
    assert fsm.cycle_long and fsm.cycle_request is None


def test_ws8eoc_154425_the_end_of_turn_cs6_and_its_break_in_are_as_flown():
    """The application takes the turn on the hold after :319, as `app_turns` did."""
    rows = recorded('20261121T154425Z', 319, 370)
    assert flown(rows) == [(329, 'CS6'), (349, 'ACK'), (370, 'CS3')]
    words, fsm, io = replay(rows, breakin_after=319)
    assert words == [(319, 'CS6'), (349, 'ACK'), (370, 'CS3')]
    assert 'unkeyed changeover refused -> ACK received packet' in io.logs
    assert not any(text.startswith('P3 CS6') for text in io.logs)
    assert fsm.role == arq.ISS


def test_ws8eoc_154425_with_nothing_queued_the_refusal_holds_the_next_ask():
    """The same words with no reply queued: the invitation at :366 still wants
    short, and the refusal at :344 answers it ACK instead of a second CS6."""
    words, fsm, io = replay(recorded('20261121T154425Z', 319, 366))
    assert words == [(319, 'CS6'), (344, 'ACK'), (366, 'ACK')]
    assert "P3 CS6 held after the peer's refusal; 1 more packet(s) without it" in io.logs
    assert fsm.cycle_long and fsm._cs6_wait == 1


# -- the rule ---------------------------------------------------------------

def packet(fsm, seq, *, long=False, request=True, data=b'lorem'):
    status = spec.status_byte(seq, long_cycle_request=request)
    fsm.on_rx_packet(1, data, status, True, protocol=P3, cycle_long=long)


def short_irs():
    fsm, io = linked(deferred=False)
    io.protocol, io.app = P3, types.SimpleNamespace()
    fsm.cfg.p3_speed_up_after = 3  # Recorded cadence, independent of the new default.
    return fsm, io


def test_the_ask_returns_after_two_packets_and_each_refusal_restarts_the_wait():
    fsm, io = short_irs()
    fsm.cfg.speed_up = 'hold'
    for seq in (1, 1, 2, 3, 0, 0, 1, 2, 3):
        packet(fsm, seq)
    assert io.controls == [arq.CS_CYCLE_TOG, arq.CS_ACK, arq.CS_ACK, arq.CS_ACK,
                           arq.CS_CYCLE_TOG, arq.CS_ACK, arq.CS_ACK, arq.CS_ACK,
                           arq.CS_CYCLE_TOG]


def test_a_peer_refusing_every_cs6_is_asked_for_cs4_on_the_fifth_packet():
    fsm, io = short_irs()
    for seq in (1, 1, 2, 3, 0, 0, 1):
        packet(fsm, seq)
    assert io.controls == [arq.CS_CYCLE_TOG, arq.CS_ACK, arq.CS_ACK, arq.CS_ACK,
                           arq.CS_CYCLE_TOG, arq.CS_ACK, arq.CS_SPEED_UP]


def test_a_refused_cs6_leaves_the_clean_run_where_it_was():
    fsm, io = short_irs()
    fsm._clean_run = 2
    packet(fsm, 1)
    packet(fsm, 1)
    assert fsm._clean_run == 2
    packet(fsm, 2)
    assert io.controls == [arq.CS_CYCLE_TOG, arq.CS_ACK, arq.CS_SPEED_UP]


def test_a_cs6_that_never_keyed_is_not_a_refusal():
    fsm, io = short_irs()
    io.refuse_cs = True
    packet(fsm, 1)
    io.refuse_cs = False
    packet(fsm, 1)
    packet(fsm, 2)
    assert io.controls == [arq.CS_CYCLE_TOG, arq.CS_ACK, arq.CS_CYCLE_TOG]
    assert not any(text.startswith('P3 CS6 refused') for text in io.logs)


def test_an_honoured_cs6_starts_no_wait():
    fsm, io = short_irs()
    packet(fsm, 1)
    packet(fsm, 2, long=True)
    packet(fsm, 3, long=True, request=False)
    assert io.controls == [arq.CS_CYCLE_TOG, arq.CS_ACK, arq.CS_CYCLE_TOG]
    assert fsm.cycle_long and fsm.cycle_request is False


def test_a_new_receive_turn_forgets_the_wait():
    fsm, io = short_irs()
    packet(fsm, 1)
    packet(fsm, 1)
    assert fsm._cs6_wait == 2
    fsm._give_link()
    assert fsm._cs6_wait == 0


@pytest.mark.parametrize('policy,iss', [
    ('current', 'as ISS a repeated CS6 is held without bound'),
    ('stock', f'as ISS a repeated CS6 is held {arq.P3_CS6_HOLD_REPEATS} times')])
def test_the_policy_banner_states_both_roles(policy, iss):
    host = PtcHost(peer=Seam(), mycall='W9SSJ')
    host.arq.cfg.p3_speed_policy = policy
    host._announce_p3_speed_policy()
    banner = next(line for line in host.log_lines if 'P3 speed policy' in line)
    assert iss in banner
    assert banner.endswith('; as IRS a refused CS6 is not asked again for 2 packets')
    assert 'unbounded' not in banner
