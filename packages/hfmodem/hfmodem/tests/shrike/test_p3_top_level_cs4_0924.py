# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC-80 0924-0344: the body's last field, answered CS4 at SL6.

`working/onair-0923-2244/pactor-current-ws8eoc-80-pounce-20260924T034419Z.log`,
TX[48]-[53]: the break-in carrying `\\x01 0 W`, then 23, 59, 122, 212 and 124
bytes at SL2 to SL6, every one answered CS4. The sixth CS4 answers a packet
already at the top level, where there is no next level to demand; the ISS took
it as an acknowledgement, keyed idle packets behind it, and the 124 bytes
carrying the EOT and its checksum never went out again. The gateway asked for
that counter (CS1 on the odd counter, then CS5 eight times), broke in, and the
CMS never received the message.

With --p3-cs4-parity the loss is caught where it began. `PIII_Complete_1`'s IRS
answers every even counter CS1 and puts CS4 only on odd ones. Read that way,
the CS4 on counter 2 at SL3 asked for that field again.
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
    B2FSession._send_body(B2FSession.__new__(B2FSession), _Outbound(msg), 0, out)
    return transparent(bytes(out))


def the_climb():
    body = wire()
    host, seam = stock(body[3:], inflight=arq._Packet(0, body[:3], 1, breakin=True),
                       policy="current")
    host.arq.cfg.p3_cs4_parity = False          # as flown
    seam.frames.append((1, 0, body[:3]))
    peer = Peer(seam)
    peer.answer(host, 4)                        # the break-in's CS4
    for _ in range(4):                          # SL2 .. SL5, each CS4
        peer.answer(host, 4)
    return body, host, seam, peer


def test_the_arm_holds_the_even_sl3_trial_and_returns_to_sl2_on_cs4():
    body, host, seam, peer = the_climb()
    assert [f[0] for f in seam.frames] == [1, 2, 3, 3, 3, 2]
    assert [f[1] & 3 for f in seam.frames] == [0, 1, 2, 2, 2, 2]
    assert all(f[1:] == seam.frames[2][1:] for f in seam.frames[3:])
    assert len(seam.frames[2][2]) == 23
    assert host.arq.tx_acked_bytes == 26 and host.arq._buffer_raw == len(body) - 26
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == body[26:]
    assert 'CS4 on trial counter 2 after 2 parity repeats -> MAXTry' in host.log_lines
    assert body.startswith(peer.got)


def test_a_cs4_after_trial_fallback_advances_the_returned_packet():
    body, host, seam, peer = the_climb()
    returned = seam.frames[-1]
    assert [(f[0], f[1] & 3) for f in seam.frames[-4:]] == [(3, 2)] * 3 + [(2, 2)]
    assert all(f[1:] == returned[1:] for f in seam.frames[-4:])
    assert len(returned[2]) == 23 and host.arq.tx_acked_bytes == 26
    peer.answer(host, 4, takes=False)
    again = seam.frames[-1]
    assert (again[0], again[1] & 3, len(again[2])) == (3, 3, 59)
    assert host.arq.tx_acked_bytes == 49 and host.arq._buffer_raw == len(body) - 49
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == body[49:]
    assert any("is no acknowledgement" in line for line in host.log_lines)


def test_the_body_arrives_whole_once_the_tail_is_read():
    body, host, seam, peer = the_climb()
    peer.answer(host, 4, takes=False)
    for _ in range(12):
        if not host.arq._outbuf and not seam.frames[-1][2]:
            break
        seq = seam.frames[-1][1] & 3
        peer.answer(host, 1 if seq % 2 == 0 else 2)
    assert peer.got == body


# --p3-cs4-parity: the same climb, with a CS4 on an even counter held as a repeat.

def after_the_break_in(parity=True):
    body = wire()
    host, seam = stock(body[3:], inflight=arq._Packet(0, body[:3], 1, breakin=True),
                       policy="current")
    host.arq.cfg.p3_cs4_parity = parity
    seam.frames.append((1, 0, body[:3]))
    peer = Peer(seam)
    peer.answer(host, 4)                        # the break-in's CS4: exempt
    peer.answer(host, 4)                        # counter 1 at SL2: the odd slot
    return body, host, seam, peer


def test_parity_an_odd_counters_cs4_acknowledges_and_climbs():
    body, host, seam, peer = after_the_break_in()
    assert [(f[0], f[1] & 3) for f in seam.frames] == [(1, 0), (2, 1), (3, 2)]
    assert len(peer.got) == 3 + 23


def test_parity_an_even_counters_cs4_repeats_its_field():
    body, host, seam, peer = after_the_break_in()
    sl3 = seam.frames[-1]
    peer.answer(host, 4, takes=False)           # counter 2 at SL3, as flown
    assert seam.frames[-1][1] & 3 == 2 and seam.frames[-1][2] == sl3[2]


def test_without_parity_the_even_trials_cs4_still_repeats():
    body, host, seam, peer = after_the_break_in(parity=False)
    trial = seam.frames[-1]
    peer.answer(host, 4, takes=False)
    assert seam.frames[-1] == trial and (trial[0], trial[1] & 3, len(trial[2])) == (3, 2, 23)
    assert host.arq._inflight.trial_from == 2 and host.arq._inflight.cs4_repeats == 1
    assert host.arq.tx_acked_bytes == 26 and host.arq._buffer_raw == len(body) - 26
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == body[26:]


def test_parity_the_body_arrives_whole_when_the_gateway_answers_as_the_reference():
    body, host, seam, peer = after_the_break_in()
    peer.answer(host, 4, takes=False)           # the SL3 trial missed, as flown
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


# The cap. Had WS8EOC answered every copy of counter 2 with CS4, as it answered
# counters 0-3 that night, the repeat would hold the counter until the hold ran
# out: a repeat request spends no retry.

def test_parity_takes_the_third_cs4_on_a_counter_as_its_acknowledgement():
    body, host, seam, peer = after_the_break_in()
    peer.answer(host, 4, takes=False)           # counter 2 at SL3: the trial missed
    peer.answer(host, 4, takes=False)
    peer.answer(host, 4, takes=False)           # back at SL2 on the same counter
    peer.answer(host, 4)                        # read, and two held repeats follow
    peer.answer(host, 4)
    peer.answer(host, 4)
    counters = [f[1] & 3 for f in seam.frames]
    assert counters == [0, 1, 2, 2, 2, 2, 2, 2, 3], counters
    # A held CS4 is no failed read: MAXTry does not re-cut a field the peer may hold.
    assert len({f[:1] + f[2:] for f in seam.frames[2:5]}) == 1, seam.frames[2:5]
    assert len({f[:1] + f[2:] for f in seam.frames[5:8]}) == 1, seam.frames[5:8]
    assert any("parity repeats -> taken as its acknowledgement" in line
               for line in host.log_lines)
    assert body.startswith(peer.got)


def test_parity_a_trial_answered_cs4_three_times_returns_and_keeps_its_bytes():
    # A peer that cannot read the SL3 trial answers every copy of it CS4.
    body, host, seam, peer = after_the_break_in()
    for _ in range(3):
        peer.answer(host, 4, takes=False)
    assert [(f[0], f[1] & 3) for f in seam.frames[-4:]] == [(3, 2)] * 3 + [(2, 2)]
    for _ in range(60):
        if not host.arq._outbuf and not seam.frames[-1][2]:
            break
        seq = seam.frames[-1][1] & 3
        peer.answer(host, 1 if seq % 2 == 0 else 2)
    assert peer.got == body
    assert host.arq.tx_acked_bytes == len(body)


def test_parity_a_trial_read_and_answered_cs4_three_times_delivers_once():
    # The peer read the SL3 trial and answers every copy CS4: the return to
    # SL2 keys the same field, so nothing behind it goes out twice.
    body, host, seam, peer = after_the_break_in()
    for _ in range(3):
        peer.answer(host, 4)
    trial, returned = seam.frames[-2:]
    for _ in range(60):
        if not host.arq._outbuf and not seam.frames[-1][2]:
            break
        seq = seam.frames[-1][1] & 3
        peer.answer(host, 1 if seq % 2 == 0 else 2)
    assert peer.got == body
    assert (trial[0], returned[0]) == (3, 2) and returned[2] == trial[2]


def test_parity_cap_counts_afresh_on_a_new_level():
    body, host, seam, peer = after_the_break_in()
    peer.answer(host, 4, takes=False)
    peer.answer(host, 4, takes=False)
    peer.answer(host, 4, takes=False)           # MAXTry: SL3 -> SL2
    assert seam.frames[-1][0] == 2
    assert host.arq._inflight.cs4_repeats == 0
    peer.answer(host, 4, takes=False)           # held again on the new level
    assert seam.frames[-1][1] & 3 == 2 and host.arq._inflight.cs4_repeats == 1


def test_parity_cap_counts_each_counter_afresh():
    body, host, seam, peer = after_the_break_in()
    for _ in range(40):                         # every copy of an even counter: CS4
        if not host.arq._outbuf and not seam.frames[-1][2]:
            break
        seq = seam.frames[-1][1] & 3
        peer.answer(host, 4 if seq % 2 == 0 else 2)
    assert peer.got == body
    data = [f[1] & 3 for f in seam.frames[2:] if f[2]]
    runs = [len(list(g)) for seq, g in groupby(data) if seq % 2 == 0]
    # Counter 2 is the SL3 trial: three copies there, the MAXTry return, and
    # the cap counted afresh at SL2.
    assert runs[0] == 6 and set(runs[1:]) == {3}, data


def test_parity_two_cs4s_then_cs1_acknowledges_the_field_as_keyed():
    # K4MSU 80 m 2026-11-21 05:30:34Z, s0: CS4, CS4, then CS1 to the second repeat.
    body, host, seam, peer = after_the_break_in()
    peer.answer(host, 4)
    peer.answer(host, 4)
    peer.answer(host, 1)
    assert [f[1] & 3 for f in seam.frames] == [0, 1, 2, 2, 2, 3]
    assert len({f[:1] + f[2:] for f in seam.frames[2:5]}) == 1
    assert body.startswith(peer.got) and len(peer.got) == 3 + 23 + 23
