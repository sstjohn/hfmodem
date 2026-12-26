# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""NC3Z, 20 m, 2026-12-19 15:28Z: the first PACTOR-2 link to carry data, and the
turn it never took back.

The chat called NC3Z at MYLevel 3, took its `0x6A9` into PACTOR-2 SL1 and keyed
`5 <Q>`; NC3Z broke in on that packet (`25 `), sent `de NC3Z <S:VEBC>` at SL1
and `\\r\\n<AWQ>~#` at SL2, then idle SL2 packets on counters 1, 2, 3, 0 for
fifty seconds. The `~#` behind `5 <Q>`, then `7 <BLR>~#` and `10 73<DISC>~#`,
sat in our transmit buffer the whole time: the station answered every idle
packet and never broke in, because the PTC's automatic changeover (`PDUPLEX 1`,
which the chat sets with `PDTIMER 5`) stood aside for PACTOR-2.

Stock PDUPLEX knows no level: "with it on, a station breaks in whenever it has
text and hands over when its text runs out", PDTimer "counted from the other
station's break-in" (stock reference facts (12-12) §7; PTC-IIIusb manual §6.68, §6.69).
PACTOR-2's break-in is the CS3-headed changeover packet (§4.6), keyed here
field for field as W6IDS, KC0TPS and VE3KPG key theirs
(`test_p2_changeover_body_1208`).

P and Q -- our CS1 and CS2 -- are both acknowledgements in PACTOR-2, alternating
packet to packet; the same letter twice is the repeat request (§4.6). So the
CS1/CS2 alternation on NC3Z's idle counters was right, and the console's
"repeat request" for every CS2 was not.
"""
from types import SimpleNamespace

from hfmodem.contact.pchat import Transmissions
from hfmodem.shrike import pactor1, pactor2, rxfront
from hfmodem.shrike.arq import CS_BREAKIN, IRS, ISS, State
from hfmodem.shrike.ptc import PtcHost
from hfmodem.shrike.spec import Protocol
from hfmodem.shrike.station_runtime import _apply_level
from hfmodem.tests.shrike.test_p2_callee import Announcing, word
from hfmodem.tests.shrike.test_p3_offer import cs_event


class Seam(Announcing):
    def __init__(self):
        super().__init__()
        self.breakins: list[bytes] = []
        self.levels: list[int] = []

    def send_p2_breakin(self, payload, status, *, level=1):
        self.breakins.append(bytes(payload))
        self.levels.append(level)
        return pactor2.changeover_path(level).crc_bytes - 3


def p2(sl, status, payload, *, breakin=False):
    return rxfront.Event(0.2, 'packet', 'P2', protocol=Protocol.PACTOR2,
                         packet=(sl, status, payload, True), breakin=breakin)


# NC3Z's turn, the fields exactly as the session's arm.log decoded them: the
# break-in on `5 <Q>`, `de NC3` `Z <S:` `VEBC>` at SL1 and `\r\n<AWQ>~#` at SL2,
# keyed three times.
AWQ = p2(2, 0x10, bytes.fromhex('0c8bba285179fdf9c79e14fbe1f1'))
NC3Z_TURN = [p2(1, 0x00, b'25 ', breakin=True), p2(1, 0x05, bytes.fromhex('dc3d7844fb')),
             p2(1, 0x02, b'Z <S:'), p2(1, 0x03, b'VEBC>'), AWQ, AWQ, AWQ]
NC3Z_IDLE = [p2(2, 0x10 | seq, b'') for seq in (1, 2, 3, 0) * 10]


def chat_link():
    """The chat's PTC at MYLevel 3, PDUPLEX 1, PDTimer 5, linked to NC3Z in
    PACTOR-2 with `5 <Q>~#` keyed as far as `5 <Q>`."""
    seam = Seam()
    host = PtcHost(peer=seam, mycall='W9SSJ')
    for name, value in (('MYLEVEL', '3'), ('PDUPLEX', '1'), ('PDTIMER', '5')):
        host._store(name, value)
    _apply_level(host, SimpleNamespace(p1_status_bits45=None))
    host.arq.on_host_connect('W9SSJ', 'NC3Z')
    host.on_rx_event(cs_event(pactor1.CS_ACK_A))
    host.tick()
    host.arq.on_host_data(b'5 <Q>~#')
    host.on_rx_event(word(pactor1.CS_6A9))
    assert host.protocol is Protocol.PACTOR2
    host.tick()
    host.on_rx_event(cs_event(0, Protocol.PACTOR2))
    host.tick()
    assert seam.packets[-1] == (Protocol.PACTOR2, b'5 <Q>')
    return host, seam


def run(host, seam, events):
    """NC3Z's packets one a cycle until we break in; how many it took."""
    for n, ev in enumerate(events):
        host.on_rx_event(ev)
        host.tick()
        if seam.breakins:
            return n
    return None


def test_nc3z_turn_is_broken_into_pdtimer_after_its_break_in():
    host, seam = chat_link()
    assert host.arq._outbuf == bytearray(b'~#')
    n = run(host, seam, NC3Z_TURN + NC3Z_IDLE)
    assert n == 4, host.log_lines[-20:]
    assert "rx data 9B: '\\r\\n<AWQ>~#'" in host.log_lines
    assert host.arq.role is ISS and host.arq.state is State.CONNECTED
    assert seam.breakins == [b'~#'] and seam.levels == [2]


def test_an_empty_p2_irs_just_acknowledges():
    host, seam = chat_link()
    host.arq.clear_unsent()
    assert run(host, seam, NC3Z_TURN + NC3Z_IDLE[:8]) is None
    assert host.arq.role is IRS
    assert [cs for _, cs in seam.cs[-8:]] == [1, 0] * 4


def test_p2_cs1_and_cs2_both_read_as_acknowledgements():
    tx = Transmissions([], peer=lambda: 'NC3Z')
    assert tx.explain('P2 CS1 ACK phase-delay=18.75ms') == 'acknowledge (P2 CS1)'
    assert tx.explain('P2 CS2 REQ phase-delay=18.75ms') == 'acknowledge (P2 CS2)'
    assert tx.explain('P2 CS4 SPEED-UP phase-delay=18.75ms') == 'speed-up request (P2 CS4)'


# 16:03Z, the same calling dial: NC3Z broke in with `19 `, sent `<VW>\r`
# `\n<AWQ` `>\r\n<V` at SL1, took our CS4 to SL2 and sent `W>~#` there. We broke
# in on that packet with an SL1 body thirteen times; NC3Z answered Q four times,
# then T to every one after, and the link went down.
NC3Z_1603 = [p2(1, 0x00, b'19 ', breakin=True), p2(1, 0x01, b'<VW>\r'),
             p2(1, 0x02, b'\n<AWQ'), p2(1, 0x03, b'>\r\n<V'),
             p2(2, 0x10, bytes.fromhex('a83cffd893623f3c1e1e0f8f87c7'))]


def test_nc3z_1603_break_in_goes_at_sl2_and_steps_down_on_t():
    host, seam = chat_link()
    assert run(host, seam, NC3Z_1603) == 4
    assert seam.cs[-1] == (Protocol.PACTOR2, 3), "the CS4 that took NC3Z to SL2"
    assert "rx data 4B: 'W>~#'" in host.log_lines
    assert seam.levels == [2] and host.arq.unconfirmed_breakin
    for answer in (1, 1, 1, 1, 4, 4):      # Q x4, then T
        host.on_rx_event(cs_event(answer, Protocol.PACTOR2))
        host.tick()
    assert seam.levels == [2, 2, 2, 2, 2, 1, 1]
    assert seam.breakins == [b'~#'] * 7


def test_a_p2_iss_reads_the_peers_break_in_at_its_own_level():
    host, seam = chat_link()
    assert host.arq.role is ISS
    host.arq.speed_level = 2
    assert host.p2_changeover_level == 2
    host.on_rx_event(cs_event(CS_BREAKIN, Protocol.PACTOR2))
    assert host.arq.role is IRS and host.p2_changeover_level == 2
