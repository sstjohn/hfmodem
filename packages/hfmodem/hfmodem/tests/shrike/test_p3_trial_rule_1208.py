# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""How an SCS IRS answers a PACTOR-3 speed trial, and what its CS4 means.

CS4 stands in for one CS1/CS2 and moves the IRS's receiver up a level. The
trial, the next counter at that level, is acknowledged by its own parity
word. Unread, it draws CS4 again; unread twice, the parity word of the packet
the IRS holds, with its receiver back on the lower level. A CS4 after a CS4
therefore acknowledges nothing, on either counter.

Each scene starts on the field the first recorded CS4 answers and feeds the
gateway's words as logged under data/evidence/14d3fa9a1cb582dc58050fae273ab9adb3374ee63c887e2e0dd3d2cd4b276ca6
"""
import hashlib

import pytest

from hfmodem.shrike import arq, p3acquire, rxfront
from hfmodem.tests import evidence
from hfmodem.tests.shrike.p3_arq_support import BODY, Sender
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle, keyed, recorded, scene
from hfmodem.tests.shrike.test_p3_trial_fallback_1116 import long_frames

LONG = (36, 116, 276, 556, 956, 1276)


class Air(Sender):
    """A long-cycle renderer: it carries what the level's field holds."""

    def send_packet(self, sl, payload, status, breakin=False):
        self.frames.append((sl, status, bytes(payload[:LONG[sl - 1]])))
        return len(self.frames[-1][2])

    send_long_packet = send_packet


TAPES = [
    # WS8EOC 40 m 12-08 21:13Z, from the CS4 over counter 0 at SL1: CS2 to the
    # SL2 trial, CS4 to counter 2, CS4 to the SL3 trial, counter 2's CS1 to
    # the next two packets and to the cycle between them that we did not key,
    # then CS5 four times, two of them on cycles we did not key.
    ('onair-20261208T211347253793Z-50f3bddd-dc49-4b76-b932-19d522fe4a82/'
     'stream-l7278-20261208T2114Z-s00000000000002771524.flac',
     '4eb13b5f26ec468bd2b028b3db343add5d45590c49ac4b9eb7b398464afa63e2', 0.0,
     [(755163, 4), (935253, 2), (1115163, 4), (1295163, 4), (1475163, 1),
      (1655163, 1), (1835163, 1), (2015223, 5), (2195223, 5), (2375223, 5),
      (2555253, 5)]),
    # WS8EOC 40 m 11-16 22:34Z: CS4 to counter 2 at SL2. The SL3 trial missed
    # its slot, and the CS4 the gateway said over that empty cycle was never
    # logged; the log shows the trial drawing counter 2's CS1 at once.
    ('onair-20261116T223432272571Z-a7920ad2-d9d4-48bf-8de0-c08bc009127d/'
     'stream-l7278-20261116T2236Z-s00000000000000000000.flac',
     '93a434e91fdd4054ea482f06cf989022d9a366dcebe38a12f64bf93c6b228c52', -1.1,
     [(5206870, 4), (5386870, 4), (5566870, 1), (5746840, 1)]),
]


@pytest.mark.parametrize('tape,sha256,offset_hz,words', TAPES)
def test_the_tape_holds_cs4_then_cs4_then_the_held_packets_word(
        tape, sha256, offset_hz, words):
    path = evidence.require_input(evidence.OPERATOR_DATA / 'captures' / tape)
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == sha256
    audio = rxfront.load_wav(str(path))
    for at, cs in words:
        cut = p3acquire.compensate(audio[at - 4320:at + 12960].astype(float), offset_hz)
        word = rxfront.SyncedRx().control_signal_at(cut, 4320, details=False)
        assert word is not None and word.cs + 1 == cs, at


def replay(arm, peer, lines, first, queued):
    words, fields = recorded(arm, *lines)
    sl, seq, sent = first
    assert fields[0][1:] == (sl, seq, 0, sent)
    host, seam = scene(peer, sl=sl, seq=seq, sent=sent, queued=queued, seam=Air())
    return host, seam, [cs for _, cs in words], [(f[1], f[2], f[4]) for f in fields]


def test_ws8eoc_1208_odd_trial_goes_out_again_and_returns_with_its_tail():
    """21:13Z: counter 2 at SL2 drew CS4, the SL3 trial on counter 3 (the
    body's last 174 bytes) CS4 again, and the next word was counter 2's CS1.
    Credited as flown, the tail never went out again and no FF came."""
    host, seam, words, flown = replay(
        '20261208T211347Z', 'WS8EOC', (1380, 1484), (2, 2, 116), 174)
    a = host.arq
    assert words == [4, 4, 1] and flown == [(2, 2, 116), (3, 3, 174), (3, 0, 0)]
    cycle(host, 4)
    trial = seam.frames[-1]
    assert keyed(seam) == [(2, 2, 116), (3, 3, 174)] and a._inflight.trial_from == 2
    cycle(host, 4)
    assert seam.frames[-1] == trial and a.tx_seq == 3 and a.tx_acked_bytes == 116
    assert any('is no acknowledgement' in line for line in host.log_lines)
    cycle(host, 1)
    assert keyed(seam)[-1] == (2, 3, 116) and a.speed_level == 2
    assert a._inflight.trial_from is None and a.tx_acked_bytes == 116
    assert a._inflight.payload + bytes(a._outbuf) == (BODY * 4)[116:290]
    cycle(host, 2)
    assert a.tx_acked_bytes == 232 and keyed(seam)[-1] == (2, 0, 58)
    cycle(host, 1)
    assert a.tx_acked_bytes == 290


def test_n5trs_1207_trial_read_on_its_second_copy():
    """21:05Z: the SL3 trial on counter 0 drew CS4, its second copy CS1."""
    host, seam, words, flown = replay(
        '20261207T210516Z', 'N5TRS', (2474, 2576), (2, 3, 116), 36)
    a = host.arq
    assert words == [4, 4, 1] and flown == [(2, 3, 116), (3, 0, 36), (3, 0, 36)]
    for cs in words:
        cycle(host, cs)
    assert keyed(seam)[:3] == flown
    assert a.tx_acked_bytes == 152 and a.speed_level == 3


def test_ws8eoc_1205_trial_unread_twice_returns_and_is_read_below():
    """05:30Z: CS4, CS4, then counter 1's CS2 over the SL3 trial on counter 2;
    the same field at SL2 drew CS1."""
    host, seam, words, flown = replay(
        '20261205T053014Z', 'WS8EOC', (946, 1023), (2, 1, 116), 141)
    a = host.arq
    assert words == [4, 4, 2, 1]
    assert flown == [(2, 1, 116), (3, 2, 116), (3, 2, 116), (2, 2, 116)]
    for cs in words[:3]:
        cycle(host, cs)
    # The trial fills SL3; its return holds what SL2 carries of it.
    assert keyed(seam) == [(2, 1, 116), (3, 2, 141), (3, 2, 141), (2, 2, 116)]
    assert seam.frames[-1][2] == seam.frames[-2][2][:116]
    assert a.tx_acked_bytes == 116
    cycle(host, 1)
    assert a.tx_acked_bytes == 232 and keyed(seam)[-1] == (2, 3, 25)


def test_k4msu_1205_cs4_after_the_return_acknowledges_and_asks_again():
    """05:26Z: the returned counter 0 drew CS4 after counter 3's CS2. That CS4
    follows another word, so it acknowledges. As flown it was held, and the
    two copies that followed met a receiver already listening at SL2."""
    host, seam, words, flown = replay(
        '20261205T052622Z-robust', 'K4MSU', (1195, 1268), (1, 3, 36), 108)
    a = host.arq
    assert words == [4, 4, 2, 4]
    assert flown == [(1, 3, 36), (2, 0, 36), (2, 0, 36), (1, 0, 36)]
    for cs in words[:3]:
        cycle(host, cs)
    # The trial fills SL2; its return holds what SL1 carries of it.
    assert keyed(seam) == [(1, 3, 36), (2, 0, 108), (2, 0, 108), (1, 0, 36)]
    assert seam.frames[-1][2] == seam.frames[-2][2][:36] and a.tx_acked_bytes == 36
    cycle(host, 4)
    assert a.tx_acked_bytes == 72 and a.tx_seq == 1
    assert keyed(seam)[-1] == (2, 1, 72) and a._inflight.trial_from == 1


def test_ws8eoc_1205_second_cs4_keeps_the_odd_trial_and_the_level():
    """05:23Z: CS4 over counter 0 at SL1 and again over the SL2 trial on
    counter 1. As flown we climbed to SL3 on it, and the gateway asked for
    counter 0's successor with CS1 from SL1 until the link was given up."""
    host, seam, words, flown = replay(
        '20261205T052306Z-robust', 'WS8EOC', (689, 763), (1, 0, 36), 408)
    a = host.arq
    assert words == [4, 4, 1, 1]
    assert flown[:3] == [(1, 0, 36), (2, 1, 116), (3, 2, 116)]
    cycle(host, 4)
    cycle(host, 4)
    assert keyed(seam) == [(1, 0, 36), (2, 1, 116), (2, 1, 116)]
    assert a.tx_seq == 1 and a.tx_acked_bytes == 36
    cycle(host, 1)
    assert keyed(seam)[-1] == (1, 1, 36) and a.speed_level == 1
    cycle(host, 2)
    assert a.tx_acked_bytes == 72


def test_cs4_after_cs4_repeats_a_packet_that_did_not_climb():
    """The IRS moves up on its own CS4 whether or not we follow."""
    host, seam = scene('WS8EOC', sl=2, seq=2, sent=116, queued=0, seam=Air())
    a = host.arq
    cycle(host, 4)
    idle = seam.frames[-1]
    assert keyed(seam)[-1] == (2, 3, 0) and a._inflight.trial_from is None
    cycle(host, 4)
    assert seam.frames[-1] == idle and a.tx_seq == 3
    cycle(host, 1)
    assert seam.frames[-1] == idle and a.tx_seq == 3
    cycle(host, 2)
    assert a.tx_seq == 0


class Gateway:
    """An SCS IRS as recorded: one receive level, CS4 once per acknowledgement,
    CS4 again for the first unread cycle after it and the held packet's word,
    one level down, for the second. It takes any counter but the one it holds."""

    def __init__(self, level, holds, reads):
        self.level, self.holds, self.reads = level, holds, reads
        self.asked = 0
        self.got = bytearray()

    def answer(self, frame):
        sl, status, payload = frame
        if sl == self.level and sl <= self.reads:
            if status & 3 != self.holds:
                self.holds = status & 3
                self.got += payload
            self.level += 1
            self.asked = 1
            return 4
        if self.asked == 1:
            self.asked = 2
            return 4
        if self.asked == 2:
            self.asked = 0
            self.level -= 1
        return 2 if self.holds & 1 else 1


@pytest.mark.parametrize('seq', [2, 3])
def test_a_gateway_that_refuses_every_trial_is_fed_steadily_below_it(seq):
    host, seam = scene('WS8EOC', sl=2, seq=seq, sent=116, queued=1044, seam=Air())
    a = host.arq
    gateway = Gateway(level=2, holds=(seq - 1) % 4, reads=2)
    credited = []
    for _ in range(30):
        cycle(host, gateway.answer(seam.frames[-1]))
        credited.append(a.tx_acked_bytes)
        assert a.state == arq.State.CONNECTED and a.role == arq.ISS
        assert bytes(gateway.got) == (BODY * 4)[:len(gateway.got)]
    assert bytes(gateway.got) == (BODY * 4)[:1160]
    assert credited[::3] == [116 * n for n in range(1, 11)]
    assert {sl for sl, _, _ in seam.frames} == {2, 3}
    assert not any(line.startswith('P3 established stall') for line in host.log_lines)


def test_n5trs_1207_turn_behind_the_changeovers_cs4_opens_at_sl3():
    """21:05Z: our changeover `;FW` drew CS4. Counter 1 keyed at SL2 six times
    drew CS4 five times and then CS1; only its SL1 re-cut was read. Stock ISSs
    open at SL3 behind that CS4 (PIII_Complete_1, K4MCK/AI4Y seg-0049)."""
    words, fields = recorded('20261207T210516Z', 948, 1324)
    assert words[0][0] == 1006 and [cs for _, cs in words] == [4] * 6 + [1, 5, 6]
    assert [f[1:] for f in fields] == [(2, 1, 0, 23)] * 6 + [(1, 1, 0, 5)] * 2
    host, seam = scene('N5TRS', sl=1, seq=0, sent=3, queued=200, long_cycle=False,
                       breakin=True, seam=Air())
    a = host.arq
    cycle(host, words[0][1])
    opening = seam.frames[-1]
    assert keyed(seam) == [(3, 1, 59)] and a._inflight.trial_from == 2
    assert opening[2] == (BODY * 4)[3:62] and a.tx_acked_bytes == 3
    for _, cs in words[1:3]:
        cycle(host, cs)
        assert seam.frames[-1] == opening and a.tx_seq == 1 and a.tx_acked_bytes == 3
    assert a.speed_level == 3 and a._inflight.trial_from == 2
    assert not any('return to SL' in line for line in host.log_lines)


def test_n5trs_1207_opening_holds_sl3_through_five_cs4s_and_returns_on_cs1():
    """The whole recorded run behind that changeover: CS4 five times, the
    changeover's CS1, CS5, CS6. The gateway's receiver stood at SL3 through
    the CS4s and at SL2 from its CS1; flown, counter 1 was at SL2 and then
    SL1, a level under it each time."""
    words, fields = recorded('20261207T210516Z', 948, 1324)
    words = [cs for _, cs in words]
    assert words == [4] * 6 + [1, 5, 6]
    seam = Sender()
    long_frames(seam)
    host, seam = scene('N5TRS', sl=1, seq=0, sent=3, queued=200, long_cycle=False,
                       breakin=True, seam=seam)
    a = host.arq
    body = BODY * 4

    def uncredited():
        return (a.tx_seq == 1 and a.tx_acked_bytes == a.payload_ledger.confirmed == 3
                and host.sent_total == 3
                and a._inflight.payload + bytes(a._outbuf) == body[3:203])

    for cs in words[:6]:
        cycle(host, cs)
        assert uncredited() and (a.speed_level, a._inflight.trial_from) == (3, 2)
    assert seam.frames == [(3, 1, body[3:62])] * 6
    assert host.log_lines.count('CS4 again on counter 1 at SL3 is no acknowledgement '
                                '-> repeat, 59B unacknowledged') == 5
    assert not any('return to SL' in line for line in host.log_lines)

    cycle(host, words[6])
    assert ('P3 MAXTry=2: seq=1 unacknowledged after 6 transmissions at SL3 '
            '-> return to SL2') in host.log_lines
    # The CS4s showed the trial unread, so the return cuts it to SL2's field.
    assert seam.frames[6:] == [(2, 1, body[3:26])] and uncredited()
    assert (a.speed_level, a._inflight.trial_from) == (2, None)

    cycle(host, words[7])
    assert seam.frames[7:] == [(1, 1, body[3:8])] and uncredited()
    assert a.speed_level == 1 and not a.cycle_long

    # A CS6 over a packet the gateway asked for again may be its own change of
    # cycle: counter 2 goes out long and counter 1 waits for the next word.
    held = a._inflight
    cycle(host, words[8])
    assert a.cycle_long and a._p3_unsettled is held
    assert seam.frames[8:] == [(1, 2, body[8:44])]
    assert a.tx_seq == 2 and a.tx_acked_bytes == host.sent_total == 3


@pytest.mark.parametrize('words', [[4, 2], [4, 4, 2]], ids=['PIII_Complete_1', 'seg-0049'])
def test_stock_opening_at_sl3_behind_cs4_is_credited_by_its_parity_word(words):
    """The stock ISS's words, fed to ours. PIII_Complete_1: changeover counter
    0 drew CS4, the SL3 short counter 1 CS2, counter 2 CS1. K4MCK/AI4Y
    seg-0049: changeover `RMS` drew CS4, SL3 counter 1 CS4, and the same field
    again CS2."""
    host, seam = scene('AI4Y', sl=1, seq=0, sent=3, queued=200, long_cycle=False,
                       breakin=True, seam=Air())
    a = host.arq
    for cs in words:
        cycle(host, cs)
    opening = seam.frames[0]
    assert seam.frames[:-1] == [opening] * (len(words) - 1)
    assert keyed(seam) == [(3, 1, 59)] * (len(words) - 1) + [(3, 2, 59)]
    assert a.tx_acked_bytes == 62 and a.speed_level == 3
    assert a._inflight.trial_from is None
    assert seam.frames[-1][2] == (BODY * 4)[62:121]
    cycle(host, 1)
    assert a.tx_acked_bytes == 121 and keyed(seam)[-1] == (3, 3, 59)


def test_a_peer_that_says_cs4_forever_is_walked_down_like_one_that_says_cs1():
    """Answered repeats never close a link: the peer is there. A CS4 run
    longer than any recorded spends the budgets a repeated CS1/CS2 spends, so
    the trial returns and each level below gives way in turn."""
    def walk(word):
        host, seam = scene('WS8EOC', sl=2, seq=2, sent=116, queued=300, seam=Air())
        cycle(host, 4)
        for _ in range(60):
            cycle(host, word)
        return host.arq, seam

    a, seam = walk(4)
    assert keyed(seam)[1:7] == [(3, 3, 276)] * 6 and keyed(seam)[7] == (2, 3, 116)
    b, _ = walk(1)
    for link in (a, b):
        assert link.state == arq.State.CONNECTED and link.role == arq.ISS
        # Class B P3-DESC-1217: the trial returns to SL2; an established
        # level waits for CS5 rather than an unsolicited six-repeat walk.
        assert link.speed_level == 2 and link.tx_seq == 3 and link.tx_acked_bytes == 116
        assert link._inflight.payload + bytes(link._outbuf) == (BODY * 4)[116:416]
