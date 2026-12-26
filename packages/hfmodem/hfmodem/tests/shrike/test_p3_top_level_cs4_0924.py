# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC-80 0924-0344: the body's last field, answered CS4 at SL6.

`data/evidence/9be54398ceea4c36fed1bbc9d0ec25944ada33b8d9506614c51e55a365da046b/pactor-current-ws8eoc-80-pounce-20260924T034419Z.log`,
TX[48]-[53]: the break-in carrying `\\x01 0 W`, then 23, 59, 122, 212 and 124
bytes at SL2 to SL6, every one answered CS4. The sixth CS4 answers a packet
already at the top level, where there is no next level to demand; the ISS took
it as an acknowledgement, keyed idle packets behind it, and the 124 bytes
carrying the EOT and its checksum never went out again. The gateway asked for
that counter (CS1 on the odd counter, then CS5 eight times), broke in, and the
CMS never received the message.

The loss began four packets earlier. An SCS IRS says CS4 once per
acknowledgement, so the CS4 over the SL2 trial asked for that field again, and
so did every CS4 behind it: the gateway held the break-in alone.

--p3-cs4-parity goes further and holds a first CS4 on an even counter.
`PIII_Complete_1`'s IRS answers every even counter CS1 and puts CS4 only on
odd ones.
"""
from itertools import groupby

from hfmodem.shrike import arq
from hfmodem.shrike.compress import transparent
from hfmodem.tests.shrike.test_p3_speed_policy import stock
from hfmodem.tests.shrike.test_p3_ve3kpg_proposal_0924 import Peer
from hfmodem.winlink import compose
from hfmodem.winlink.session import B2FSession, _Outbound

SUBJECT = "W9SSJ PACTOR test via WS8EOC 2026-09-24 0344z"


def wire() -> bytes:
    """A 477-byte block's worth of body, framed and escaped as the host path
    queues it."""
    msg = compose("W9SSJ", "SMTP:op@example.net", SUBJECT,
                  bytes(range(256)) * 2, mid="829XTENK3736")
    out = bytearray()
    session = B2FSession.__new__(B2FSession)
    session._queued_total = 0
    session._send_body(_Outbound(msg), 0, out)
    return transparent(bytes(out))


def the_climb():
    body = wire()
    host, seam = stock(body[3:], inflight=arq._Packet(0, body[:3], 1, breakin=True),
                       policy="current")
    host.arq.cfg.p3_cs4_parity = False          # as flown
    seam.frames.append((1, 0, body[:3]))
    peer = Peer(seam)
    peer.answer(host, 4)                        # the break-in's CS4
    for _ in range(4):                          # the next four CS4s: nothing read
        peer.answer(host, 4, takes=False)
    return body, host, seam, peer


def test_the_arm_repeats_the_opening_sl3_trial_through_every_cs4():
    body, host, seam, peer = the_climb()
    assert [f[0] for f in seam.frames] == [1, 3, 3, 3, 3, 3]
    assert [f[1] & 3 for f in seam.frames] == [0, 1, 1, 1, 1, 1]
    assert len(set(seam.frames[1:])) == 1
    assert len(seam.frames[1][2]) == 59
    assert host.arq.tx_acked_bytes == 3 and host.arq._buffer_raw == len(body) - 3
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == body[3:]
    assert ('CS4 again on counter 1 at SL3 is no acknowledgement -> repeat, '
            '59B unacknowledged') in host.log_lines
    assert not any('return to SL' in line for line in host.log_lines)
    assert host.arq.speed_level == 3 and host.arq._inflight.trial_from == 2
    assert peer.got == body[:3]


def test_the_trial_repeats_through_the_cs4s_and_returns_on_the_held_packets_word():
    body, host, seam, peer = the_climb()
    returned = seam.frames[-1]
    assert [(f[0], f[1] & 3) for f in seam.frames[-5:]] == [(3, 1)] * 5
    assert len(returned[2]) == 59 and host.arq.tx_acked_bytes == 3
    for cs in [4, 1] + [5] * 7:                 # the sixth CS4 and what followed, as flown
        peer.answer(host, cs, takes=False)
        if cs == 1:                             # the break-in's word returns it to SL2
            returned = (2, returned[1], returned[2][:23])
        elif cs == 5:                           # the first CS5 steps down to SL1
            returned = (1, returned[1], returned[2][:5])
        assert seam.frames[-1] == returned and host.arq.tx_acked_bytes == 3
    assert ('P3 MAXTry=2: seq=1 unacknowledged after 6 transmissions at SL3 '
            '-> return to SL2') in host.log_lines
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == body[3:]
    peer.answer(host, 4)                        # had the gateway read it there
    again = seam.frames[-1]
    assert (again[0], again[1] & 3) == (2, 2)
    assert host.arq.tx_acked_bytes == 8 and host.arq._buffer_raw == len(body) - 8
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == body[8:]
    assert any("is no acknowledgement" in line for line in host.log_lines)


def test_the_body_arrives_whole_once_the_tail_is_read():
    body, host, seam, peer = the_climb()
    peer.answer(host, 4, takes=False)
    for _ in range(120):                        # five bytes a cycle at SL1
        if not host.arq._outbuf and not seam.frames[-1][2]:
            break
        seq = seam.frames[-1][1] & 3
        peer.answer(host, 1 if seq % 2 == 0 else 2)
    assert peer.got == body


# --p3-cs4-parity: a first CS4 on an even counter held as a repeat.

def after_the_break_in(parity=True):
    body = wire()
    host, seam = stock(body[3:], inflight=arq._Packet(0, body[:3], 1, breakin=True),
                       policy="current")
    host.arq.cfg.p3_cs4_parity = parity
    seam.frames.append((1, 0, body[:3]))
    peer = Peer(seam)
    peer.answer(host, 4)                        # the break-in's CS4: exempt
    peer.answer(host, 2)                        # the SL3 trial on counter 1: its own word
    return body, host, seam, peer


def on_the_even_trial(parity=True):
    body, host, seam, peer = after_the_break_in(parity)
    peer.answer(host, 1)
    peer.answer(host, 4)                        # counter 3 at SL3: the odd slot
    return body, host, seam, peer


def test_parity_an_odd_counters_cs4_acknowledges_and_climbs():
    body, host, seam, peer = on_the_even_trial()
    assert [(f[0], f[1] & 3) for f in seam.frames] == [(1, 0), (3, 1), (3, 2), (3, 3), (4, 0)]
    assert len(peer.got) == 3 + 59 * 3


def test_parity_an_even_counters_cs4_repeats_its_field():
    body, host, seam, peer = after_the_break_in()
    sl3 = seam.frames[-1]
    peer.answer(host, 4, takes=False)           # counter 2 at SL3
    assert seam.frames[-1][1] & 3 == 2 and seam.frames[-1][2] == sl3[2]
    assert host.arq._inflight.delivery_uncertain


def test_without_parity_the_even_trials_cs4_still_repeats():
    body, host, seam, peer = on_the_even_trial(parity=False)
    trial = seam.frames[-1]
    peer.answer(host, 4, takes=False)
    assert seam.frames[-1] == trial and (trial[0], trial[1] & 3, len(trial[2])) == (4, 0, 122)
    assert host.arq._inflight.trial_from == 3 and host.arq._inflight.cs4_repeats == 1
    # The repeated CS4 proves the trial unread.
    assert not host.arq._inflight.delivery_uncertain
    assert host.arq.tx_acked_bytes == 180 and host.arq._buffer_raw == len(body) - 180
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == body[180:]


def test_parity_the_body_arrives_whole_when_the_gateway_answers_as_the_reference():
    body, host, seam, peer = after_the_break_in()
    peer.answer(host, 4, takes=False)           # counter 2 at SL3 missed
    for _ in range(40):
        if not host.arq._outbuf and not seam.frames[-1][2]:
            break
        seq = seam.frames[-1][1] & 3
        peer.answer(host, 1 if seq % 2 == 0 else 2)
    assert peer.got == body


def test_parity_is_off_by_default_and_the_flag_turns_it_on():
    from hfmodem.shrike import onair

    assert arq.ArqConfig().p3_cs4_parity is False
    parser = onair.build_parser()
    assert parser.parse_args([]).p3_cs4_parity is False
    assert parser.parse_args(['--p3-cs4-parity']).p3_cs4_parity is True


# The cap counts first CS4s, the ones that follow another word. A CS4 after a
# CS4 asks again and is never credited, with the flag or without it.

def test_parity_takes_the_third_first_cs4_on_a_counter_as_its_acknowledgement():
    body, host, seam, peer = after_the_break_in()
    for _ in range(2):
        peer.answer(host, 4, takes=False)       # counter 2 at SL3: held
        peer.answer(host, 2, takes=False)       # counter 1's word asks for it again
    peer.answer(host, 4)
    counters = [f[1] & 3 for f in seam.frames]
    assert counters == [0, 1, 2, 2, 2, 2, 2, 3], counters
    # A held CS4 is no failed read: the field goes out again as keyed.
    assert len({f[:1] + f[2:] for f in seam.frames[2:7]}) == 1, seam.frames[2:7]
    assert any("parity repeats -> taken as its acknowledgement" in line
               for line in host.log_lines)
    assert body.startswith(peer.got) and len(peer.got) == 3 + 59 + 59


def test_parity_never_takes_a_cs4_after_a_cs4_as_its_acknowledgement():
    body, host, seam, peer = after_the_break_in()
    for _ in range(6):
        peer.answer(host, 4)
    counters = [f[1] & 3 for f in seam.frames]
    assert counters == [0, 1] + [2] * 7, counters
    assert len({f[:1] + f[2:] for f in seam.frames[2:]}) == 1, seam.frames[2:]
    assert host.arq.tx_acked_bytes == 3 + 59
    assert not any("taken as its acknowledgement" in line for line in host.log_lines)


def test_parity_a_trial_answered_cs4_then_the_held_word_returns_and_keeps_its_bytes():
    # A peer that cannot read the SL4 trial answers three copies of it CS4,
    # then says counter 3's word.
    body, host, seam, peer = on_the_even_trial()
    for _ in range(3):
        peer.answer(host, 4, takes=False)
    peer.answer(host, 2, takes=False)
    assert [(f[0], f[1] & 3) for f in seam.frames[-5:]] == [(4, 0)] * 4 + [(3, 0)]
    for _ in range(60):
        if not host.arq._outbuf and not seam.frames[-1][2]:
            break
        seq = seam.frames[-1][1] & 3
        peer.answer(host, 1 if seq % 2 == 0 else 2)
    assert peer.got == body
    assert host.arq.tx_acked_bytes == len(body)


def test_parity_a_trial_read_and_answered_cs4_then_the_held_word_delivers_once():
    # The peer read the SL4 trial, answers three copies CS4 and then says
    # counter 3's word: the return to SL3 keys the same field, so nothing
    # behind it goes out twice.
    body, host, seam, peer = on_the_even_trial()
    for _ in range(3):
        peer.answer(host, 4)
    peer.answer(host, 2)
    trial, returned = seam.frames[-2:]
    for _ in range(60):
        if not host.arq._outbuf and not seam.frames[-1][2]:
            break
        seq = seam.frames[-1][1] & 3
        peer.answer(host, 1 if seq % 2 == 0 else 2)
    assert peer.got == body
    assert (trial[0], returned[0]) == (4, 3) and returned[2] == trial[2]


def test_repeated_cs4s_count_afresh_on_a_new_level():
    body, host, seam, peer = on_the_even_trial()
    peer.answer(host, 4, takes=False)
    peer.answer(host, 4, takes=False)
    peer.answer(host, 4, takes=False)
    assert seam.frames[-1][0] == 4 and host.arq._inflight.cs4_repeats == 3
    peer.answer(host, 2, takes=False)           # counter 3's word: SL4 -> SL3
    assert seam.frames[-1][0] == 3
    assert host.arq._inflight.cs4_repeats == 0
    peer.answer(host, 4, takes=False)           # asked again on the new level
    assert seam.frames[-1][1] & 3 == 0 and host.arq._inflight.cs4_repeats == 1


def test_parity_cap_counts_each_counter_afresh():
    body, host, seam, peer = after_the_break_in()
    last = copies = None
    for _ in range(40):
        if not host.arq._outbuf and not seam.frames[-1][2]:
            break
        seq = seam.frames[-1][1] & 3
        copies = copies + 1 if seq == last else 0
        last = seq
        # Every even counter draws CS4, counter 1's word, CS4, that word, CS4.
        peer.answer(host, 2 if seq % 2 or copies % 2 else 4)
    assert peer.got == body
    data = [f[1] & 3 for f in seam.frames[2:] if f[2]]
    runs = [len(list(g)) for seq, g in groupby(data) if seq % 2 == 0]
    assert set(runs) == {5}, data


def test_parity_two_cs4s_then_cs1_acknowledges_the_field_as_keyed():
    # K4MSU 80 m 2026-11-21 05:30:34Z, s0: CS4, CS4, then CS1 to the second repeat.
    body, host, seam, peer = after_the_break_in()
    peer.answer(host, 4)
    peer.answer(host, 4)
    peer.answer(host, 1)
    assert [f[1] & 3 for f in seam.frames] == [0, 1, 2, 2, 2, 3]
    assert len({f[:1] + f[2:] for f in seam.frames[2:5]}) == 1
    assert body.startswith(peer.got) and len(peer.got) == 3 + 59 + 59
