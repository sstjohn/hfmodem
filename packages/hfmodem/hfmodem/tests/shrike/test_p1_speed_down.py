# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The PACTOR-1 IRS at 200 Bd asking the sender for 100 Bd.

Level-1 §4.3 gives the receiving station one codeword for a path that will not
carry the rate: CS4, which a sender at 200 Bd reads as REJECT -- discard the
unacknowledged packet and send its information again at 100 Bd. This station
read that clause on receive (`ptc.PtcHost._logical_cs` -> `_fall_back_to_100`)
and had no transmit path that could key it: `arq._gear_cs` returns CS_ACK on the
PACTOR-1 seam before any gear decision is reached, and `send_cs(CS_NAK)` -- the
one event meaning a decode failed -- rendered as the held acknowledgement, the
repeat request, "send that again at the same rate", until the silence budget
signed the link off.

The asymmetry was the finding. The SENDING half of this link comes down at 200 Bd
two ways -- on the peer's CS4, and on its own evidence after `P1_HISPEED_RETRIES`
unanswered requests -- and K0NTS 40 m 2026-09-17 14:04 flew the first of those:
the gateway answered the call CS4, the link came up at 100 and every packet after
it keyed at 100. The RECEIVING half holds the same evidence about the peer's
transmissions, and `ptc._p1_cs_for` is where it now goes: a packet that failed
its CRC at 200 Bd, and a run of `P1_HISPEED_RETRIES` cycles that decoded nothing
at all on a link that has read this peer.

KB5LZK 40 m, 2026-09-17 13:54: 200 Bd, thirteen peer data packets, two decoded,
eleven CS1 keyed and a QRT on the eighth silent cycle. That arm is what the two
asking tests below are, and it would have qualified for both.
"""
import numpy as np
import pytest

from hfmodem.shrike.p1arq import SpeedExchange
from hfmodem.shrike import compress, p1rx, pactor1, ptc, rxfront, spec
from hfmodem.shrike.arq import (BREAKIN_GOODBYE_CYCLES, GOODBYE_CYCLES, GOODBYE_PLACE_TICKS,
                                IRS, ISS, UPGRADE_SILENCE_CYCLES, State)


class Peer:
    """Records the codewords and packets the link layer hands the renderer."""

    def __init__(self):
        self.cs, self.frames, self.headers = [], [], []

    def send_p1_cs(self, index):
        self.cs.append(index)

    def send_p1_packet(self, payload, baud, count, **kwargs):
        self.frames.append((count, baud, payload))
        self.headers.append(kwargs["header"])

    def send_p1_breakin(self, payload, baud, count, **kwargs):
        self.frames.append((count, baud, "BK", payload))

    def __getattr__(self, name):
        return lambda *a, **kw: None


def _cs(index):
    return rxfront.Event(0, "cs", "", protocol="PACTOR-1", cs=index)


def irs_at_200():
    """The arm's own geometry: we called, CS1 brought the link up at 200 Bd,
    the peer took it with a changeover packet and we are the IRS."""
    peer = Peer()
    host = ptc.PtcHost(peer=peer, mycall="W9SSJ")
    host.stay_in_pactor1 = True
    host.arq.on_host_connect("W9SSJ", "KB5LZK")
    host.arq.on_cycle()
    host.on_rx_event(_cs(pactor1.CS_ACK_A))
    host.arq.on_cycle()
    assert host.p1_baud == 200
    host.on_rx_event(_cs(pactor1.CS_CHANGEOVER))
    host.on_rx_event(rxfront.Event(0, "packet", "", protocol="PACTOR-1",
                                   packet=(0, 0, b"", True)))
    host.arq.on_cycle()
    assert host.arq.role is IRS
    peer.cs.clear()
    return host, peer


def test_irs_that_reads_nothing_at_200_asks_for_100():
    """A run of cycles nothing decoded in, on a link that HAS read this peer:
    `ptc._p1_cs_for` keys CS4 on the fifth, the count `_request_at_speed` spends
    in the other direction. The codeword goes out in the cycle that would have
    carried the held acknowledgement, so it costs no extra air."""
    host, peer = irs_at_200()
    for _ in range(host.arq.cfg.max_retries):
        host.arq.on_cycle()
    assert pactor1.CS_SPEED in peer.cs


def test_packets_that_will_not_decode_at_200_draw_a_speed_down():
    """The specification's plain case: "kann immer nach einem fehlerhaften Paket
    ein CS4 senden". A packet that reached the ARQ and failed its CRC is the one
    event PACTOR-1 has a NAK for, and at 200 Bd `ptc._p1_cs_for` now renders that
    NAK as the codeword the clause names instead of the held acknowledgement."""
    host, peer = irs_at_200()
    for _ in range(2):
        host.arq.on_rx_packet(0, b"", 0x01, False, protocol="PACTOR-1")
        host.arq.on_cycle()
    assert pactor1.CS_SPEED in peer.cs


def test_a_link_that_has_never_read_its_peer_commands_nothing():
    """The condition on the run above. A speed-down is addressed to a station,
    and "nothing decoded" cannot tell a fading one from a departed one -- so the
    codeword is keyed on evidence that there is a peer to read it and not on the
    silence alone. `arq.peer_reads` is that evidence: frames of the peer's read
    on THIS link, and a run of dead cycles that resets on any decode keeps the
    reading it stands on within the run's own length."""
    host, peer = irs_at_200()
    host.arq.peer_reads = 0
    for _ in range(host.arq.cfg.max_retries):
        host.arq.on_cycle()
    assert pactor1.CS_SPEED not in peer.cs


def test_an_unreadable_200_bd_channel_holds_the_acknowledgement_then_asks():
    """The run in full, and the first four of it are unchanged: the codeword is
    a function of the counter last accepted (`ptc._counter_cs_for`), so a cycle
    that accepts nothing leaves it where it stands. Eleven of those went out on
    2026-09-17 against a peer transmitting every cycle, and the fifth is now the
    speed-down instead -- every cycle after it, because a channel this bad loses
    transmissions and a CS4 the peer never reads commands nothing.

    THIS STATION'S OWN RATE DOES NOT MOVE. CS4 asks the peer to re-chunk what it
    is sending; what we transmit is codewords, and their 200 Bd is the peer's to
    change when it answers."""
    host, peer = irs_at_200()
    for _ in range(host.arq.cfg.max_retries):
        host.arq.on_cycle()
    asks = host.arq.cfg.max_retries - ptc.P1_HISPEED_RETRIES
    assert peer.cs == ([pactor1.CS_ACK_A] * ptc.P1_HISPEED_RETRIES
                       + [pactor1.CS_SPEED] * asks)
    assert host.p1_baud == 200


@pytest.mark.parametrize("reject", [False, True], ids=["plain", "after-reject"])
def test_the_silence_budget_ends_a_link_whose_control_words_arrive_clean(reject):
    """`_charge_irs_silence` counts cycles nothing decoded in. A codeword read
    at zero bit errors resets it; a 960 ms data packet that will not decode on
    the same path does not reach the ARQ at all, so the budget cannot tell a
    peer that has gone from one it can no longer read."""
    host, peer = irs_at_200()
    if not reject:
        host.arq.peer_reads = 0
    # Class B / stock reference facts (12-12) §7 and standing rule, N5TW
    # 21:20Z: the former cfg.max_retries close was an untaped local limit.
    for _ in range(69):
        host.arq.on_cycle()
    assert host.arq.state is State.CONNECTED
    host.arq.on_cycle()
    assert host.arq._qrt_pending
    if reject:
        frame_count = len(peer.frames)
        for _ in range(GOODBYE_PLACE_TICKS):
            host.arq.on_cycle()
        assert host.arq.state is State.DISCONNECTED and host.arq.goodbye_unplaceable
        assert peer.cs[-1] == pactor1.CS_SPEED and len(peer.frames) == frame_count
    else:
        host.arq.on_cycle()
        assert host.arq.state is State.DISCONNECTING and not host.arq.said_goodbye
        assert peer.frames[-1][2] == "BK"
        for _ in range(GOODBYE_CYCLES + BREAKIN_GOODBYE_CYCLES + 1):
            host.arq.on_cycle()
        assert host.arq.state is State.DISCONNECTED and not host.arq.goodbye_unplaceable
        assert all(frame[2] == "BK" for frame in peer.frames[1:])


@pytest.mark.parametrize("baud, field", [(100, 8), (200, 20)])
def test_the_reader_names_the_rate_it_found(baud, field):
    """Asking for the drop is the only half that is missing: `decode_p1_packets`
    already CRC-gates both rates in one pass, so a peer that geared down on its
    own decodes and is reported at 100 Bd. It cannot come back as doubled 200 Bd
    bytes -- the 200 Bd lane reads 24 bytes and its CRC would be doubled too."""
    payload = bytes(range(0x41, 0x41 + field))
    pad = np.zeros(int(0.15 * pactor1.FS))
    signal = pactor1.packet_signal(payload, baud, packet_count=1)
    packets = p1rx.decode_p1_packets(np.concatenate([pad, signal, pad]))
    assert [(p.baud, p.payload) for p in packets] == [(baud, payload)]


def iss_at_200():
    peer = Peer()
    host = ptc.PtcHost(peer=peer, mycall="W9SSJ")
    host.stay_in_pactor1 = True
    host.arq.on_host_connect("W9SSJ", "KB5LZK")
    host.arq.on_cycle()
    host.arq.on_host_data(bytes(range(65, 125)))
    host.on_rx_event(_cs(pactor1.CS_ACK_A))
    host.arq.on_cycle()
    assert host.p1_baud == 200
    return host, peer


def test_a_peers_cs4_at_200_does_drop_this_station_to_100():
    """The other half exists. An ISS at 200 Bd reading CS4 re-chunks the
    unacknowledged packet at 100, which is what we would be asking a peer for."""
    host, peer = iss_at_200()
    host.on_rx_event(_cs(pactor1.CS_SPEED))
    host.arq.on_cycle()
    assert host.p1_baud == 100
    assert peer.frames[-1][1] == 100


def test_an_iss_gears_itself_down_after_four_unanswered_requests():
    """And the asymmetry, in one place. The sending half of this link drops to
    100 Bd on its own evidence, with no codeword from anybody -- a run of
    repeat requests at 200 Bd IS the 200 failing. The receiving half has the
    same evidence about the peer's transmissions and no way to act on it."""
    host, peer = iss_at_200()
    for _ in range(ptc.P1_HISPEED_RETRIES):
        host.on_rx_event(_cs(pactor1.CS_ACK_A))
        host.arq.on_cycle()
    assert host.p1_baud == 100
    assert peer.frames[-1][1] == 100


def _packet(host, counter, data=b'', *, baud=200, ok=True, breakin=False,
            data_type=0, bits45=0):
    host.on_rx_event(rxfront.Event(
        0, "packet", "", protocol="PACTOR-1", baud=baud, breakin=breakin,
        packet=(0, pactor1.status_byte(counter, data_type, bits45=bits45), data, ok)))


@pytest.mark.parametrize("counter", range(4))
@pytest.mark.parametrize("already_delivered", [False, True])
def test_reject_restarts_receiver_ack_phase(counter, already_delivered):
    host, peer = irs_at_200()
    delivered = bytearray()
    host.deliver = delivered.extend
    before = b"prior"
    original = b"ABCDEFGHIJKLMNOPQRST"
    _packet(host, (counter - 1) % 4, before)
    host.arq.on_cycle()
    if already_delivered:
        _packet(host, counter, original)
        host.arq.on_cycle()
    peer.cs.clear()

    _packet(host, counter, ok=False)
    host.arq.on_cycle()
    host.arq.on_cycle()
    _packet(host, counter, baud=100, ok=False)
    host.arq.on_cycle()
    _packet(host, counter, original)
    host.arq.on_cycle()
    assert peer.cs == [pactor1.CS_SPEED] * 4
    assert host.p1_baud == 200
    assert delivered == before + (original if already_delivered else b"")
    peer.cs.clear()

    for seq, data in ((counter, original[:8]), (counter, original[:8]),
                      ((counter + 1) % 4, original[8:16]),
                      ((counter + 2) % 4, original[16:] + b"next")):
        _packet(host, seq, data, baud=100)
        host.arq.on_cycle()
        assert host.arq.rx_seq == seq
    assert host.p1_baud == 100
    # The first short copy counts toward CS4 only for a new counter.
    last = pactor1.CS_ACK_A if already_delivered else pactor1.CS_SPEED
    assert peer.cs == [pactor1.CS_ACK_A, pactor1.CS_ACK_A,
                       pactor1.CS_ACK_B, last]
    assert host.arq.p1_receive.accepted.ack == pactor1.CS_ACK_A
    assert delivered == before + original + b"next"


@pytest.mark.parametrize("counter", range(4))
def test_reject_sender_repeats_until_cs1(counter):
    host, peer = iss_at_200()
    host.arq.on_host_data(bytes(range(65, 125)) * 2)
    word = pactor1.CS_ACK_A
    while host.arq.tx_seq != counter:
        word ^= 1
        host.on_rx_event(_cs(word))
        host.arq.on_cycle()
    _, _, original = peer.frames[-1]
    stream = original + bytes(host.arq._outbuf)

    host.on_rx_event(_cs(pactor1.CS_SPEED))
    host.arq.on_cycle()
    first = (counter, 100, stream[:8])
    assert peer.frames[-1] == first
    assert peer.headers[-1] == pactor1.SYNC_HEADER
    for word in (pactor1.CS_SPEED, pactor1.CS_ACK_B, pactor1.CS_SPEED):
        host.on_rx_event(_cs(word))
        host.arq.on_cycle()
        assert peer.frames[-1] == first
        assert peer.headers[-1] == pactor1.SYNC_HEADER

    host.on_rx_event(_cs(pactor1.CS_ACK_A))
    host.arq.on_cycle()
    second = ((counter + 1) % 4, 100, stream[8:16])
    assert peer.frames[-1] == second
    assert peer.headers[-1] == pactor1.DATA_HEADER
    host.on_rx_event(_cs(pactor1.CS_ACK_A))
    host.arq.on_cycle()
    assert peer.frames[-1] == second
    host.on_rx_event(_cs(pactor1.CS_ACK_B))
    host.arq.on_cycle()
    assert peer.frames[-1][:2] == ((counter + 2) % 4, 100)


@pytest.mark.parametrize("decode_head", [False, True])
def test_reject_sender_can_yield_on_cs3(decode_head):
    host, peer = iss_at_200()
    host.on_rx_event(_cs(pactor1.CS_SPEED))
    host.arq.on_cycle()
    recut = host.arq._inflight.payload
    acked = host.arq.tx_acked_bytes
    queued = bytes(host.arq._outbuf)
    if decode_head:
        host.on_rx_event(_cs(pactor1.CS_CHANGEOVER))
    _packet(host, 0, b"peer", baud=100, breakin=True)
    assert host.arq.role == IRS
    assert host.arq._inflight is None
    assert host.arq.tx_acked_bytes == acked + len(recut)
    assert bytes(host.arq._outbuf) == queued
    assert host._p1_tx.speed is SpeedExchange.READY
    assert peer.cs[-1] == pactor1.CS_ACK_A
    host.arq.on_cycle()

    host.arq.on_host_breakin()
    _packet(host, 1, b"again", baud=100)
    host.arq.on_cycle()
    assert host.arq.role == ISS
    assert peer.frames[-1][:3] == (0, 100, "BK")
    host.on_rx_event(_cs(pactor1.CS_ACK_A))
    host.arq.on_cycle()
    assert host._p1_tx.speed is SpeedExchange.READY


def test_receiver_can_take_the_turn_on_the_recut():
    host, peer = irs_at_200()
    delivered = bytearray()
    host.deliver = delivered.extend
    _packet(host, 1, ok=False)
    host.arq.on_cycle()
    assert peer.cs == [pactor1.CS_SPEED]
    host.arq.on_host_breakin()

    _packet(host, 1, b"recut", baud=100)
    host.arq.on_cycle()
    assert peer.cs == [pactor1.CS_SPEED]
    assert peer.frames[-1][:3] == (0, 100, "BK")
    assert host.arq.role == ISS
    assert delivered == b"recut"

    _packet(host, 0, b"again", baud=100, breakin=True)
    host.arq.on_cycle()
    assert host.arq.role == IRS
    assert peer.cs[-1] == pactor1.CS_ACK_A


def test_rejected_breakin_returns_as_ordinary_data_at_100():
    host, peer = irs_at_200()
    payload = b"changeover data"
    host.arq.on_host_data(payload)
    host.arq.on_host_breakin()
    _packet(host, 1, b"last 200 Bd field")
    host.arq.on_cycle()
    assert peer.frames[-1] == (0, 200, "BK", payload)

    host.on_rx_event(_cs(pactor1.CS_SPEED))
    host.arq.on_cycle()
    assert peer.frames[-1] == (0, 100, payload[:8])
    assert peer.headers[-1] == pactor1.SYNC_HEADER
    host.on_rx_event(_cs(pactor1.CS_ACK_A))
    host.arq.on_cycle()
    assert peer.frames[-1] == (1, 100, payload[8:])


@pytest.mark.parametrize("counter", [1, 2])
@pytest.mark.parametrize("word", [pactor1.CS_ACK_A, pactor1.CS_ACK_B])
@pytest.mark.parametrize("grant_on_successor", [False, True], ids=["recut", "successor"])
def test_grant_settles_recut_ack_phase_through_entry_fallback(counter, word, grant_on_successor):
    host, peer = iss_at_200()
    host.arq.on_host_data(b"important payload " * 8)
    if counter == 2:
        host.on_rx_event(_cs(pactor1.CS_ACK_B))
        host.arq.on_cycle()
    assert host.arq.tx_seq == counter
    host.on_rx_event(_cs(pactor1.CS_SPEED))
    host.arq.on_cycle()
    assert peer.frames[-1][:2] == (counter, 100)
    if grant_on_successor:
        host.on_rx_event(_cs(pactor1.CS_ACK_A))
        host.arq.on_cycle()
        counter = (counter + 1) % 4
        assert peer.frames[-1][:2] == (counter, 100)
    granted = host.arq._inflight
    acked = host.arq.tx_acked_bytes
    settled_word = pactor1.CS_ACK_B if grant_on_successor else pactor1.CS_ACK_A

    host.stay_in_pactor1 = False
    host.on_rx_event(rxfront.Event(0, "unassigned", "", protocol=spec.Protocol.PACTOR1,
                                   spare=pactor1.CS_59A))
    host.arq.on_cycle()
    assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
    assert host.arq.tx_acked_bytes == acked + len(granted.payload)
    # A run of PACTOR-1 words with no grant returns the link.
    for _ in range(UPGRADE_SILENCE_CYCLES):
        host.on_rx_event(_cs(pactor1.CS_ACK_A))
        host.arq.on_cycle()
        if host.protocol is spec.Protocol.PACTOR1:
            break
    assert host.protocol is spec.Protocol.PACTOR1
    assert host.arq.tx_seq == (counter + 1) % 4
    frame = peer.frames[-1]
    assert frame[2]
    acked = host.arq.tx_acked_bytes

    host.on_rx_event(_cs(word))
    host.arq.on_cycle()
    if word == settled_word:
        assert peer.frames[-1] == frame
        assert host.arq.tx_acked_bytes == acked
    else:
        assert host.arq.tx_seq == (counter + 2) % 4
        assert host.arq.tx_acked_bytes == acked + len(frame[2])


@pytest.mark.parametrize("recut_mode", [1, 0], ids=["huffman", "ascii"])
def test_recut_counts_decoded_characters_across_coding_modes(recut_mode):
    host, peer = irs_at_200()
    delivered = bytearray()
    host.deliver = delivered.extend
    original = b"welcome from the station\x1c\x1e with the call W1AW. next"
    stream = compress.transparent(original)

    def send(seq, chars, baud, mode):
        field = compress.encode_field(chars, pactor1.DATA_FIELD[baud], mode=mode,
                                      protocol=spec.Protocol.PACTOR1)
        assert field.data_type == (spec.DataType.HUFFMAN if mode else spec.DataType.ASCII_8BIT)
        _packet(host, seq, field.data, baud=baud, data_type=field.data_type)
        host.arq.on_cycle()
        return field.consumed

    accepted = send(1, stream, 200, 1)
    assert accepted > 20
    before = bytes(delivered)
    assert before == b"welcome from the station\x1c"
    assert stream[accepted - 1:accepted] == b"\x1c"
    peer.cs.clear()
    _packet(host, 1, ok=False)
    host.arq.on_cycle()
    offset = send(1, stream, 100, recut_mode)
    assert offset == send(1, stream, 100, recut_mode)
    assert peer.cs == [pactor1.CS_SPEED, pactor1.CS_ACK_A, pactor1.CS_ACK_A]
    assert delivered == before
    seq = 2
    while offset < len(stream):
        consumed = send(seq, stream[offset:], 100, 0)
        assert consumed == send(seq, stream[offset:], 100, 0)
        word = pactor1.CS_ACK_B if seq % 2 == 0 else pactor1.CS_ACK_A
        assert host.arq.p1_receive.accepted.ack == word
        if seq == 0:  # Third new counter after the duplicate re-cut.
            word = pactor1.CS_SPEED
        assert peer.cs[-2:] == [word, word]
        offset += consumed
        if offset <= accepted:
            assert delivered == before
        seq = (seq + 1) % 4
    assert delivered == original


@pytest.mark.parametrize("close", [False, True])
def test_old_rate_retries_after_reject_hold_data_and_keep_link_heard(close):
    host, peer = irs_at_200()
    delivered = bytearray()
    host.deliver = delivered.extend
    _packet(host, 1, ok=False)
    host.arq.on_cycle()
    if close:
        host.arq.on_host_disconnect()

    count = 1 if close else host.arq.cfg.max_retries + 2
    reads = host.arq.peer_reads
    sent_frames = len(peer.frames)
    for _ in range(count):
        _packet(host, 1, b"last data from peer", bits45=3)
        host.arq.on_cycle()
        assert host.arq.state is State.CONNECTED
        assert host.arq.role == IRS and host.arq.rx_seq == 0
        assert not host.arq.said_goodbye and not host.arq._silent_cycles
    assert peer.cs == [pactor1.CS_SPEED] * (count + 1)
    assert host.arq.peer_reads == reads + count
    assert len(peer.frames) == sent_frames
    assert not delivered
    if close:
        for _ in range(GOODBYE_PLACE_TICKS):
            if host.arq.state is not State.CONNECTED:
                break
            _packet(host, 1, b"last data from peer")
            host.arq.on_cycle()
        assert host.arq.goodbye_unplaceable
        assert not host.arq.said_goodbye and not delivered
        assert len(peer.frames) == sent_frames


@pytest.mark.parametrize("bad_crc", [False, True], ids=["silence", "bad-crc"])
def test_pending_close_cannot_take_turn_until_rejected_block_is_accepted(bad_crc):
    host, peer = irs_at_200()
    delivered = bytearray()
    host.deliver = delivered.extend
    _packet(host, 1, ok=False)
    host.arq.on_cycle()
    host.arq.on_host_disconnect()
    frame_count = len(peer.frames)
    _packet(host, 1, b"last data from peer")
    host.arq.on_cycle()

    for _ in range(4):
        peer.cs.clear()
        if bad_crc:
            _packet(host, 1, baud=100, ok=False)
        host.arq.on_cycle()
        assert peer.cs == [pactor1.CS_SPEED]
        assert len(peer.frames) == frame_count and not delivered
        assert host.arq.role == IRS and not host.arq.said_goodbye

    _packet(host, 1, b"last dat", baud=100)
    host.arq.on_cycle()
    assert delivered == b"last dat"
    assert host.arq.role == ISS and host.arq._qrt_pending and not host.arq.said_goodbye
    assert peer.frames[-1][1:3] == (100, "BK")


def test_wrong_counter_cannot_release_held_reject():
    host, peer = irs_at_200()
    host.settings["PDUPLEX"] = "1"
    delivered = bytearray()
    host.deliver = delivered.extend
    prefix = b"12345678"
    original = b"important peer data"
    _packet(host, 1, prefix)
    host.arq.on_cycle()
    _packet(host, 2, ok=False)
    host.arq.on_cycle()
    assert peer.cs[-1] == pactor1.CS_SPEED
    _packet(host, 2, original)
    host.arq.on_cycle()
    assert peer.cs[-1] == pactor1.CS_SPEED and delivered == prefix

    for counter, payload, baud in ((1, prefix, 100), (3, b"next", 200), (3, b"next", 100)):
        _packet(host, counter, payload, baud=baud)
        host.arq.on_cycle()
        assert peer.cs[-1] == pactor1.CS_SPEED
        assert host.p1_reject_pending and host.p1_baud == 200
        assert delivered == prefix

    for counter, field, owed in ((2, original[:8], pactor1.CS_ACK_A),
                                 (3, original[8:16], pactor1.CS_ACK_B),
                                 (0, original[16:] + b"next", pactor1.CS_SPEED)):
        _packet(host, counter, field, baud=100)
        host.arq.on_cycle()
        assert peer.cs[-1] == owed and not host.p1_reject_pending
    assert delivered == prefix + original + b"next"


@pytest.mark.parametrize("data_type", [spec.DataType.ASCII_8BIT, spec.DataType.HUFFMAN])
def test_empty_recut_preserves_decoded_overlap_through_duplicates(data_type):
    host, peer = irs_at_200()
    delivered = bytearray()
    host.deliver = delivered.extend

    def send(seq, field, baud, mode=spec.DataType.ASCII_8BIT):
        signal = pactor1.packet_signal(field, baud, packet_count=seq, data_type=mode)
        packet, = p1rx.decode_p1_packets(signal)
        chars = compress.decompress(packet.payload, mode, spec.Protocol.PACTOR1)
        host.on_rx_event(rxfront._p1_packet_event(packet, None, t=0))
        host.arq.on_cycle()
        return chars

    original = b"ABCDEFGHIJKL"
    idle = bytes([spec.IDLE]) * 8
    assert send(1, idle + original, 200) == original
    assert delivered == original
    peer.cs.clear()
    _packet(host, 1, ok=False)
    host.arq.on_cycle()
    empty = compress._encode_candidate(b"", len(idle), data_type, False,
                                       spec.Protocol.PACTOR1).data
    for _ in range(2):
        assert send(1, empty, 100, data_type) == b""
        assert delivered == original
    send(2, original[:8], 100)
    assert delivered == original
    send(3, original[8:] + b"next", 100)
    assert delivered == original + b"next"
    assert peer.cs == [pactor1.CS_SPEED, pactor1.CS_ACK_A, pactor1.CS_ACK_A,
                       pactor1.CS_ACK_B, pactor1.CS_ACK_A]


def test_recut_duplicate_cannot_replace_cs1_with_a_grant():
    peer = Peer()
    host = ptc.PtcHost(peer=peer, mycall="W9SSJ")
    host.arq.on_host_listen(True)
    host.arq.on_rx_connect("KB5LZK", "W9SSJ")
    host.p1_baud = 200
    host._p1_field(200)
    peer.cs.clear()
    _packet(host, 1, ok=False)
    host.arq.on_cycle()
    for seq, bits45 in ((1, 0), (1, 3), (2, 3)):
        _packet(host, seq, b"login", baud=100, bits45=bits45)
        host.arq.on_cycle()
    assert peer.cs == [pactor1.CS_SPEED, pactor1.CS_ACK_A, pactor1.CS_ACK_A,
                       pactor1.CS_59A]
