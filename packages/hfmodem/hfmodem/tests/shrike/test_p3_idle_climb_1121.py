# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A PACTOR-3 ISS takes no speed-level step onto an idle field.

SCS 15.4.2: the ISS "only switches to a higher speed if there is more data
available than the actual speed could transmit". On 11-21 the peer's CS4 came
with every byte already in flight, and we keyed the empty type-6 field a level
up. WS8EOC 40 m 154106Z: CS4 at :736, SL4 idle at :744, 629/629 acknowledged
at :768; K4MSU 80 m 040944Z: CS4 at :702, SL4 idle at :710. Neither peer read
the second SL4 idle, and two repeats and three CS5s (6 long cycles, 22.5 s)
walked it back to SL1 (154106Z:744-854, 040944Z:710-820). The answer to our
changeover is not such a step: it names the level the turn opens at, idle or
not. WS8EOC 154425Z, after our 3-byte break-in: SL1->SL2 at :1528 and
SL2->SL3 at :1549, both 0 B.

The scenes start from the field the first recorded CS4 answers, with the
bytes the arm still had queued, and feed the recorded words in order.
"""
import re

import pytest

from hfmodem.shrike import arq, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests import evidence
from hfmodem.tests.shrike.p3_arq_support import BODY, Sender, control


class Wire(Sender):
    def send_packet(self, sl, payload, status, breakin=False):
        self.frames.append((sl, status, bytes(payload)))
        return len(payload)

    send_long_packet = send_packet


def arm_log(arm):
    logs = sorted(evidence.optional_path('data/evidence/dd5ace9e018dbd62336cbe039916ad7c817d0e9bc9934f70d67f3ff75544da88').glob(f'onair-*/pactor-*-{arm}--*.log'))
    if not logs:
        evidence.require_input(evidence.optional_path('data/evidence/dd5ace9e018dbd62336cbe039916ad7c817d0e9bc9934f70d67f3ff75544da88') / f'pactor-*-{arm}--*.log')
    return logs[0]


def recorded(arm, lo, hi):
    """The peer's words and our data fields on lines lo..hi, as logged:
    (line, cs) and (line, sl, seq, type, payload bytes)."""
    words, fields = [], []
    for line, text in enumerate(arm_log(arm).read_text(errors='replace').splitlines(), 1):
        if lo <= line <= hi and (m := re.search(r'\[traffic\] RX P3 CS(\d) ', text)):
            words.append((line, int(m[1])))
        elif lo <= line <= hi and (
                m := re.search(r'\[traffic\] TX P3 SL(\d) DATA .* seq=(\d) type=(\d) ', text)):
            fields.append([line, int(m[1]), int(m[2]), int(m[3])])
        elif fields and len(fields[-1]) == 4 and (
                m := re.search(r'\[traffic\] TX payload (\d+)B', text)):
            fields[-1].append(int(m[1]))
    return words, [tuple(f) for f in fields]


def scene(dxcall, *, sl, seq, sent, queued, long_cycle=True, breakin=False,
          seam=None, **cfg):
    seam = seam or Wire()
    host = PtcHost(peer=seam, mycall='W9SSJ')
    a = host.arq
    a.role, a.dxcall = arq.ISS, dxcall
    a._enter_connected()
    host.protocol = spec.Protocol.PACTOR3
    for name, value in cfg.items():
        setattr(a.cfg, name, value)
    a.cfg.long_cycle = a.cycle_long = long_cycle
    a._sl = a._peer_sl = a._established_sl = sl
    if sent + queued:
        a.on_host_data((BODY * 4)[:sent + queued])
    if breakin:
        a._inflight = arq._Packet(0, bytes(a._outbuf[:sent]), sl, breakin=True)
        del a._outbuf[:sent]
        a._next_seq = 1
    else:
        a._next_seq = seq
        a._start_next_packet()
        assert len(a._inflight.payload) == sent and len(a._outbuf) == queued
    return host, seam


def cycle(host, cs):
    control(host, cs)
    ticks = 3 if host.arq.cycle_long else 1
    host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)


def keyed(seam, start=0):
    return [(sl, status & 3, len(payload)) for sl, status, payload in seam.frames[start:]]


LONG_CASES = [
    # arm, peer, lines, the field the first CS4 answers (sl, seq, bytes) and
    # the bytes queued behind it, then the fields as flown and as now keyed.
    ('20261121T154106Z', 'WS8EOC', (715, 768), (2, 3, 116), 132, False,
     [(722, 3, 0, 0, 132), (744, 4, 1, 6, 0), (762, 4, 2, 6, 0)],
     [(3, 0, 132), (3, 1, 0), (3, 2, 0)]),
    ('20261121T040944Z', 'K4MSU', (681, 734), (2, 1, 116), 199, False,
     [(688, 3, 2, 0, 199), (710, 4, 3, 6, 0), (728, 4, 0, 6, 0)],
     [(3, 2, 199), (3, 3, 0), (3, 0, 0)]),
]


@pytest.mark.parametrize('arm,peer,lines,first,queued,parity,flown,now', LONG_CASES)
def test_the_recorded_cs4s_hold_the_even_trial_until_fallback(
        arm, peer, lines, first, queued, parity, flown, now):
    words, fields = recorded(arm, *lines)
    assert [cs for _, cs in words] == [4, 4, 2]
    assert fields == flown
    sl, seq, sent = first
    host, seam = scene(peer, sl=sl, seq=seq, sent=sent, queued=queued,
                       p3_cs4_parity=parity)
    for _, cs in words:
        cycle(host, cs)
    assert keyed(seam, 1) == [(3, now[0][1], 116)] * 2 + [(2, now[0][1], 116)]
    assert seam.frames[1][1:] == seam.frames[2][1:] == seam.frames[3][1:]
    assert host.arq.tx_acked_bytes == sent and host.arq._buffer_raw == queued
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == (BODY * 4)[sent:sent + queued]
    # The CS4 with bytes queued is still the climb as flown, a MAXTry trial.
    climb = fields[0]
    assert f'P3 MAXTry=2: trial SL{climb[1]} from SL{sl}, seq={climb[2]}' in host.log_lines
    assert f'P3 MAXTry=2: seq={now[0][1]} unacknowledged after 2 transmissions at SL3 -> return to SL2' in host.log_lines
    assert sum('staying at SL3' in line for line in host.log_lines) == 0
    assert host.arq.speed_level == 2


def test_ws8eoc_154425_break_in_turn_opens_at_sl3_on_idle_fields():
    """The CS4 answering our changeover sets the opening level, idle or not
    (PIII_Complete_1 9.023 s). Flown at SL2, the idle field drew CS4 again;
    the SL3 field after it drew the gateway's break-in."""
    words, fields = recorded('20261121T154425Z', 1519, 1557)
    assert words == [(1519, 4), (1542, 4)]
    assert fields == [(1528, 2, 1, 6, 0), (1549, 3, 2, 6, 0)]
    host, seam = scene('WS8EOC', sl=1, seq=0, sent=3, queued=0, long_cycle=False,
                       breakin=True, p3_cs4_parity=True)
    cycle(host, 4)
    host.arq.on_host_over()
    cycle(host, 4)
    assert keyed(seam) == [(3, 1, 0), (3, 1, 0)]
    assert seam.frames[0] == seam.frames[1]
    assert host.arq.speed_level == 3
    assert 'CS4 again on counter 1 at SL3 is no acknowledgement -> repeat, ' \
           '0B unacknowledged' in host.log_lines
    # Past the recorded words: the offer waits for the idle field's own word.
    cycle(host, 2)
    assert keyed(seam, 2) == [(3, 2, 0)]
    assert seam.frames[-1][1] & spec.STATUS_CHANGEOVER
    assert host.arq.speed_level == 3


def test_a_data_field_climbs_as_before():
    host, seam = scene('WS8EOC', sl=3, seq=1, sent=276, queued=600, p3_cs4_parity=False)
    cycle(host, 4)
    assert keyed(seam) == [(3, 1, 276), (4, 2, 276)]
    assert seam.frames[-1][2] == (BODY * 4)[276:552]
    assert host.arq.tx_acked_bytes == 276 and host.arq._buffer_raw == 600
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == (BODY * 4)[276:876]
    assert host.arq._inflight.trial_from == 3
    assert 'P3 MAXTry=2: trial SL4 from SL3, seq=2' in host.log_lines


def test_cs4_over_our_offer_is_one_idle_trial_that_returns_after_two_copies():
    """The path that still climbs on an idle field: KB5LZK 30 m 0926-1949
    answered our offer with CS4, then CS1 and ten CS5s against idle SL1
    packets until the link ran out of retries."""
    host, seam = scene('KB5LZK', sl=1, seq=0, sent=3, queued=0, long_cycle=False,
                       breakin=True, p3_cs4_parity=False)
    cycle(host, 1)
    host.arq.on_host_over()
    cycle(host, 2)
    assert keyed(seam)[-1] == (1, 2, 0) and seam.frames[-1][1] & spec.STATUS_CHANGEOVER
    start = len(seam.frames)
    for cs in (4, 1, 1):
        cycle(host, cs)
    assert keyed(seam, start) == [(2, 3, 0), (2, 3, 0), (1, 3, 0)]
    assert any('one idle trial at SL2' in line for line in host.log_lines)
    assert 'P3 MAXTry=2: seq=3 unacknowledged after 2 transmissions at SL2 -> return to SL1' \
        in host.log_lines
    cycle(host, 2)
    cycle(host, 4)
    assert seam.frames[-1][0] == 1


def test_cs5_walk_down_on_idle_fields_is_unchanged():
    """154106Z:772-858: CS2, CS2, CS5 x3 and CS6 against the SL4 idle seq=2."""
    words, _ = recorded('20261121T154106Z', 772, 858)
    assert [cs for _, cs in words] == [2, 2, 5, 5, 5, 6]
    host, seam = scene('WS8EOC', sl=4, seq=2, sent=0, queued=0)
    for _, cs in words:
        cycle(host, cs)
    assert [sl for sl, _, _ in keyed(seam)] == [4, 4, 4, 3, 2, 1, 1]
    assert not host.arq.cycle_long
