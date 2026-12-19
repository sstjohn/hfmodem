# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC-40 12-18 17:09Z: seq=0 long, eleven CRC-valid copies, eleven CS1s.

The ack's key-dataend read +91.8 ms there against +66..+73.7 ms earlier, but
that is the long packet's geometry: the reply keeps its cycle position (frame
start + 3381.8 ms long, + 881.8 ms short) and a 3.30 s packet ends 20 ms
nearer it than 0.82 s does on 1.25 s. Later in the same turn long ACKs keyed
at +89.0..+91.6 ms advanced the peer every time.

The stall was the word. CS6 on seq=2, CS4 twice on seq=3, then the trial's
rejection CS1 on seq=3: the gateway took it (either word after R) and went to
seq=0, which counter parity answered CS1 again, a repeat request to it. Two
CS5s dropped it to SL2 and CS1 on seq=0 then advanced it.
"""
import re

from hfmodem.shrike import arq, spec
from hfmodem.shrike.traffic import TrafficLog
from hfmodem.tests import evidence
from hfmodem.tests.shrike.onair_support import _Session

TAPE = ('onair-20261218T170928152253Z-90a1b5b3-52eb-4322-9d3c-2caf2725ad2c/'
        'pactor-current-ws8eoc-40-force-20261218T170927Z-robust--'
        '90a1b5b3-52eb-4322-9d3c-2caf2725ad2c.log')


def turn():
    """The recorded turn up to seq=3 long, as the IRS answered it."""
    s = _Session(role=arq.IRS)
    a = s.host.arq
    a.cfg.long_cycle, a.cfg.p3_speed_up_after = False, 2
    a._rx_seen, a._expected_seq, a._p3_rx_sl = True, 1, 3
    words = []

    def rx(status, payload, long=True):
        a.on_rx_packet(3, payload, status, True,
                       protocol=spec.Protocol.PACTOR3, cycle_long=long)
        words.append(s.host.peer.sent[-1][1])

    rx(0x21, b'one', long=False)
    a.cfg.long_cycle = True
    rx(0x22, b'two', long=False)
    a.cycle_long, a._clean_run = True, 2
    for _ in range(3):
        rx(0x23, b'three')
    return s, a, words, rx


def test_rejection_cs1_on_seq3_moves_the_alternation_to_cs2_on_seq0():
    s, a, words, rx = turn()
    assert words == [arq.CS_REQUEST, arq.CS_CYCLE_TOG,
                     arq.CS_SPEED_UP, arq.CS_SPEED_UP, arq.CS_ACK]
    for _ in range(2):
        rx(0x20, b'zero')
    assert words[-2:] == [arq.CS_REQUEST, arq.CS_REQUEST]
    assert a.p3_ack_phase == 1 and a.rx_seq == 0


def test_the_moved_alternation_labels_each_word_an_ack():
    s, a, words, rx = turn()
    assert TrafficLog.control_meaning('TX', arq.CS_ACK, a) == 'ACK seq=3'
    rx(0x20, b'zero')
    assert TrafficLog.control_meaning('TX', arq.CS_REQUEST, a) == 'ACK seq=0'
    assert TrafficLog.control_meaning('TX', arq.CS_ACK, a) == 'REPEAT/await seq=1'


def test_a_t_returns_the_alternation_to_counter_parity():
    """17:13Z: behind our two CS5s the gateway repeated seq=0 at SL2 and
    took CS1 on it."""
    s, a, words, rx = turn()
    rx(0x20, b'zero')
    a.on_cs_emitted(arq.CS_NAK)
    assert a.p3_ack_phase == 0
    a.on_rx_packet(2, b'zero', 0x20, True, protocol=spec.Protocol.PACTOR3, cycle_long=True)
    assert s.host.peer.sent[-1][1] == arq.CS_ACK


def test_a_changeover_restarts_on_counter_parity():
    s, a, words, rx = turn()
    assert a.p3_ack_phase == 1
    a._reset_rx_seq()
    assert a.p3_ack_phase == 0


def test_the_tape_heard_long_acks_at_the_late_key_dataend():
    """Each keyed word's key-dataend and the next long packet the gateway sent:
    seq=0 drew CS1 at +91.8 ms copy after copy, and after the CS5s every
    counter advanced on its first ACK at +89.0..+91.6 ms."""
    path = evidence.require_input(evidence.OPERATOR_DATA / 'working' / TAPE)
    tx = re.compile(r'TX\[\d+\] CS(\d)(?: (\S+) seq=(\d))?')
    key = re.compile(r'key-dataend\s+\+([\d.]+) ms .*elapsed \+([\d.]+) ms')
    rx = re.compile(r'RX P3 SL(\d) DATA long/3\.75s seq=(\d) .*copy=(\d+)')
    rows, word = [], None
    for line in path.read_text(errors='replace').splitlines():
        if m := tx.search(line):
            word = (int(m[1]), m[2], None if m[3] is None else int(m[3]))
        elif word and (m := key.search(line)) and float(m[2]) < 1000:
            rows.append([*word, float(m[1]), None])
        elif rows and rows[-1][4] is None and (m := rx.search(line)):
            rows[-1][4] = (int(m[1]), int(m[2]), int(m[3]))
    stalled = [r for r in rows if r[:3] == [1, 'ACK', 0] and r[4] and r[4][:2] == (3, 0)]
    assert [r[4][2] for r in stalled] == list(range(2, 12))
    assert {r[3] for r in stalled} == {91.8}
    heard = [r for r in rows if r[1] == 'ACK' and r[4] and r[4][2] == 1
             and r[4][1] == (r[2] + 1) % 4 and r[3] > 85]
    assert len(heard) >= 10 and all(89.0 <= r[3] <= 91.8 for r in heard)
