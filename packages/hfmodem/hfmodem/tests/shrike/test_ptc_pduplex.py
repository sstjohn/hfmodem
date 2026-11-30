# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""PDUPLEX 1: the automatic changeover LinBPQ's node code relies on.

LinBPQ's SCSPactor.c ends its terminal init with `STATUS 2`, `PTCHN 31`,
`PDTIMER 5` and `PDUPLEX 1` ("The Node code relies on automatic IRS/ISS
changeover") and never sends %O, %I or %Q. Stock behaviour, PTC-IIIusb 4.1
manual §5.12, §6.68, §6.69: at PDUPLEX 1 an ISS whose transmit buffer is
empty hands the link over, and an IRS with data queued breaks in once it has
been the IRS for PDTimer seconds (2-30, default 12). The changeover does not
depend on the PACTOR level, so a link that falls back from PACTOR-3 to
PACTOR-1 keeps changing over. At PDUPLEX 0 (Pat, Trimode) nothing changes.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from hfhost import ptc
from hfmodem.core import hostmode
from hfmodem.shrike import onair, spec
from hfmodem.shrike.arq import IRS, ISS
from hfmodem.shrike.ptc import PtcHost, SimPeer
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.test_ptc import PACTOR_CH, Master
from hfmodem.tests.shrike.test_ptc_compatibility import Client

#: SCSPactor.c's terminal init, in order. LinBPQ never checks the replies.
LINBPQ_INIT = [
    "QUIT", "TONES 4", "MAXERR 30", "MODE 0", "MAXSUM 20", "CWID 0 2", "PTCC 0",
    "VER", "MYLEVEL 3",
    "ADDLF 0", "ARX 0", "BELL 0", "BC 0", "BKCHR 2", "CHOBELL 0", "CMSG 0",
    "LFIGNORE 0", "LISTEN 0", "MAIL 0", "REMOTE 0", "PAC CBELL 0", "PAC CMSG 0",
    "PAC PRBOX 0",
    "STATUS 2", "PTCHN 31", "PDTIMER 5", "PDUPLEX 1",
    "MYCALL N0CALL", "PAC MYCALL N0CALL",
]


class Link:
    """A hostmode client on a linked PtcHost, with every packet we key logged."""

    def __init__(self, *, level: Protocol = Protocol.PACTOR3, init=("PTCH 31", "STATUS 2")):
        self.peer = SimPeer()
        self.host = PtcHost(self.peer, mycall="N0CALL")
        self.m = Master(self.host)
        self.host.open()
        for line in init:
            self.m.terminal(line)
        self.m.terminal("JHOST4")
        self.keyed: list[tuple[Protocol, int, bytes, bool, int]] = []
        send = self.peer.send_packet

        def keyed(sl, payload, status, breakin=False):
            self.keyed.append((self.host.protocol, status, bytes(payload),
                               self.host.arq._over_pending, self.host._txbuf))
            return send(sl, payload, status, breakin)
        self.peer.send_packet = keyed
        assert self.m.cmd(PACTOR_CH, "C N0DX").code == hostmode.OK
        for _ in range(3):
            self.host.tick()
        if level is Protocol.PACTOR3:
            self.write(b"request " * 8)
            self.until(lambda: self.host.protocol is Protocol.PACTOR3
                       and self.host._txbuf == 0)
        self.m.drain()
        assert self.host.protocol is level
        if self.host.settings["PDUPLEX"] == "0":
            assert self.host.arq.role == ISS and self.host._txbuf == 0

    def write(self, blob: bytes) -> None:
        assert self.m.write(PACTOR_CH, blob).code == hostmode.OK

    def until(self, done, ticks: int = 40) -> int:
        for n in range(1, ticks + 1):
            self.host.tick()
            if done():
                return n
        raise AssertionError("\n".join(self.host.log_lines[-30:]))

    def duplex(self, timer: str = "5") -> None:
        self.host.settings["PDUPLEX"] = "1"
        self.host.settings["PDTIMER"] = timer

    def to_irs(self) -> None:
        """Hand the link over with %O, as a PDUPLEX 0 client would."""
        assert self.m.cmd(PACTOR_CH, "%O").code == hostmode.OK
        self.until(lambda: self.host.arq.role == IRS and self.peer.role == ISS)
        self.keyed.clear()

    def peer_asks(self) -> None:
        """The peer's packets ask for the turn on every one it keys.

        `SimPeer.over` would ask too, but an idle far end chains its next
        packet off each acknowledgement with no cycle grid between them, so a
        request this end does not take never lets the exchange settle."""
        far = self.peer._far.io
        send = far.send_packet
        far.send_packet = lambda sl, payload, status, breakin=False: send(
            sl, payload, status | spec.STATUS_CHANGEOVER, breakin)

    def peer_offers_once(self) -> None:
        """The P3 over offer: bit 6 on one packet of the turn, then idle."""
        far = self.peer._far.io
        send, offers = far.send_packet, [spec.STATUS_CHANGEOVER]
        far.send_packet = lambda sl, payload, status, breakin=False: send(
            sl, payload, status | (offers.pop() if offers else 0), breakin)


def offered(link: Link) -> list[bool]:
    return [bool(status & spec.STATUS_CHANGEOVER) for _, status, _, _, _ in link.keyed]


# --------------------------------------------------------------------------- #
# 1-3: the commands LinBPQ sends.

def test_pduplex_1_is_accepted_and_read_back():
    host = PtcHost()
    assert b"ERROR" not in host.feed(b"PDUPLEX 1\r")
    assert b"PDUPLEX: 1" in host.feed(b"PDUPLEX\r")
    client = Client(host)
    assert client.cmd("#PDUPLEX 0").code == ptc.OK
    assert host.settings["PDUPLEX"] == "0"
    assert client.cmd("#PDUPLEX 1").code == ptc.OK
    assert host.settings["PDUPLEX"] == "1"


def test_pdtimer_is_2_to_30_seconds_and_defaults_to_12():
    host = PtcHost()
    assert b"PDTIMER: 12" in host.feed(b"PDTIMER\r")
    assert b"ERROR" not in host.feed(b"PDTIMER 5\r")
    assert b"PDTIMER: 5" in host.feed(b"PDTIMER\r")
    for bad in (b"1", b"31"):
        assert b"*** ERROR:" in host.feed(b"PDTIMER " + bad + b"\r")
    assert host.settings["PDTIMER"] == "5"


def test_pdtimer_is_a_link_setting_not_a_transmitter_control(tmp_path):
    """On air the peer is RadioTx, whose host controls are the transmitter's;
    LinBPQ's `PDTIMER 5` must not reach it. The manual sets no idle-channel
    condition on PDTimer [6.68], so a connected link takes it too."""
    host = PtcHost(onair.RadioTx(None, transmit=False, outdir=tmp_path))
    assert b"ERROR" not in host.feed(b"PDTIMER 5\r")
    assert host.settings["PDTIMER"] == "5"
    link = Link()
    assert link.m.cmd(PACTOR_CH, "#PDTIMER 7").code == hostmode.OK
    assert link.host.settings["PDTIMER"] == "7"


def test_linbpq_init_leaves_duplex_on():
    host = PtcHost()
    for line in LINBPQ_INIT:
        host.feed(line.encode() + b"\r")
    assert host.settings["PDUPLEX"] == "1"
    assert host.settings["PDTIMER"] == "5"
    assert host.settings["MYLEVEL"] == "3"
    assert host.autostatus


# --------------------------------------------------------------------------- #
# 4-7: the automatic changeover, at PACTOR-3.

def test_an_iss_with_everything_confirmed_hands_over_by_itself():
    link = Link()
    link.duplex()
    link.keyed.clear()
    link.host.tick()
    _, status, _, over_pending, _ = link.keyed[0]
    assert over_pending
    assert status & spec.STATUS_CHANGEOVER


def test_an_irs_with_data_breaks_in_after_pdtimer():
    link = Link()
    link.duplex()
    link.to_irs()
    link.write(b"answer\r")
    for _ in range(3):
        link.host.tick()
        assert not link.host.arq._breakin_pending
    link.host.tick()
    assert link.host.arq._breakin_pending
    assert link.host.arq._breakin_armed, "the peer's packet licenses the break-in"
    link.until(lambda: bytes(link.peer.received).endswith(b"answer\r"))


def test_an_empty_irs_does_not_take_the_peers_offer():
    link = Link()
    link.duplex(timer="30")
    link.to_irs()
    link.peer_asks()
    for _ in range(8):
        link.host.tick()
        assert not link.host.arq._breakin_pending
    assert link.host.arq.role == IRS
    link.write(b"answer\r")
    link.until(lambda: link.host.arq.role == ISS, ticks=3)


def test_a_declined_one_shot_offer_leaves_the_answer_to_pdtimer():
    """The manual says nothing of the peer's bit 6 at PDUPLEX 1. Declined
    empty, a P3 offer is not repeated, so an answer written just after it
    waits for PDTimer counted from the turn to IRS (HOST_PDUPLEX)."""
    link = Link()
    link.duplex()
    link.to_irs()
    link.peer_offers_once()
    link.host.tick()
    assert not link.host.arq._breakin_pending
    link.write(b"answer\r")
    assert link.until(lambda: link.host.arq.role == ISS) == 4


def test_the_automatic_over_reaches_the_client_as_autostatus():
    link = Link()
    assert link.m.status(3)[0] & 0x08
    link.duplex()
    link.until(lambda: link.host.arq.role == IRS)
    assert 254 in link.m.poll_channels()
    assert not link.m.status(3)[0] & 0x08


# --------------------------------------------------------------------------- #
# PACTOR-1, and a PACTOR-3 link that falls back to it.

def test_a_pactor1_link_changes_over_both_ways():
    link = Link(level=Protocol.PACTOR1)
    link.duplex()
    link.until(lambda: link.host.arq.role == IRS)
    assert link.host.protocol is Protocol.PACTOR1
    link.write(b"answer\r")
    link.until(lambda: link.host.arq.role == ISS, ticks=8)
    link.until(lambda: bytes(link.peer.received).endswith(b"answer\r"))
    assert link.host.protocol is Protocol.PACTOR1


def test_a_link_that_falls_back_to_pactor1_keeps_changing_over():
    link = Link()
    link.host._fall_back_to_pactor1("test fallback")
    assert link.host.protocol is Protocol.PACTOR1
    link.duplex()
    link.until(lambda: link.host.arq.role == IRS)
    link.write(b"answer\r")
    link.until(lambda: link.host.arq.role == ISS, ticks=8)
    assert link.host.protocol is Protocol.PACTOR1


def test_duplex_from_connect_with_an_empty_caller_turns_in_pactor1():
    """No payload, so no upgrade: the caller's first confirmed packet leaves
    nothing to send, and it hands over in PACTOR-1, as stock's rule 1 says."""
    link = Link(level=Protocol.PACTOR1, init=("PTCH 31", "STATUS 2", "PDUPLEX 1"))
    assert any(offered(link)) or link.host.arq.role == IRS
    link.until(lambda: link.host.arq.role == IRS, ticks=4)
    assert link.host.protocol is Protocol.PACTOR1 and link.host._link_up


# --------------------------------------------------------------------------- #
# The client's view: LinBPQ's init, then a session it never turns by hand.

def test_a_linbpq_client_session_turns_without_changeover_commands():
    link = Link(init=LINBPQ_INIT)
    assert link.host.settings["PDUPLEX"] == "1"
    link.until(lambda: link.host.arq.role == IRS)
    assert 254 in link.m.poll_channels()
    link.peer.send(b"[RMS-1.0-B2FHM$]\rCMS >\r")
    link.until(lambda: not link.peer.sending)
    _, data = link.m.drain()
    assert data.endswith(b"CMS >\r")
    link.write(b"FF\r")
    link.until(lambda: bytes(link.peer.received).endswith(b"FF\r"))
    sent = [entry for entry in link.keyed if b"FF" in entry[2]]
    assert sent and sent[0][0] is Protocol.PACTOR3
    link.until(lambda: link.host.arq.role == IRS)


# --------------------------------------------------------------------------- #
# Controls: what PDUPLEX 1 must leave alone.

def test_pduplex_0_iss_does_not_hand_over():
    link = Link()
    link.keyed.clear()
    for _ in range(8):
        link.host.tick()
    assert link.host.arq.role == ISS and not any(offered(link))
    assert not link.host.arq._over_pending


def test_pduplex_0_irs_with_data_waits_for_the_client():
    link = Link()
    link.host.settings["PDTIMER"] = "5"
    link.to_irs()
    link.write(b"answer\r")
    for _ in range(12):
        link.host.tick()
        assert not link.host.arq._breakin_pending
    assert link.host.arq.role == IRS


def test_pduplex_0_still_takes_an_empty_offer():
    link = Link()
    link.to_irs()
    link.peer.over()
    link.until(lambda: link.host.arq.role == ISS, ticks=8)


def test_unconfirmed_bytes_hold_the_over():
    link = Link()
    link.duplex()
    link.write(b"x" * 200)
    link.keyed.clear()
    link.until(lambda: link.host._txbuf == 0)
    owed = [over for _, _, _, over, txbuf in link.keyed if txbuf]
    assert owed and not any(owed)


@pytest.mark.parametrize("guard", ["entry_pending", "_uninvited_entry", "_link_up"])
def test_no_turn_while_the_link_is_finding_its_level(guard):
    link = Link()
    link.duplex()
    if guard == "entry_pending":
        link.host.arq.entry_pending = True
    else:
        setattr(link.host, guard, guard != "_link_up")
    link.host.tick()
    assert not link.host.arq._over_pending


def test_pactor2_keeps_the_clients_turns():
    """PACTOR-2 is not designed for: no automatic turn, and the stock take."""
    link = Link(level=Protocol.PACTOR1)
    link.duplex()
    link.host.protocol = Protocol.PACTOR2
    assert not link.host.pduplex
    link.host._duplex_turns(1)
    assert not link.host.arq._over_pending
    link.to_irs()
    link.peer.over()
    link.until(lambda: link.host.arq.role == ISS, ticks=8)


@pytest.mark.parametrize("pduplex", ["0", "1"])
def test_an_attached_app_turns_the_same_at_either_setting(pduplex):
    """`app_turns` drives an application's link; PDUPLEX leaves it and the
    ARQ's take exactly as they were. An app still waiting for a greeting
    withholds its break-in, and PDTimer must not take the turn for it."""
    def run(setting):
        link = Link()
        link.to_irs()
        link.host.settings["PDUPLEX"] = setting
        link.host.app = SimpleNamespace(done=False, progress=None)
        link.write(b"answer\r")
        roles = []
        for n in range(16):
            if n == 10:
                link.peer_asks()
            link.host.app_turns(allow_breakin=False)
            link.host.tick()
            roles.append((link.host.arq.role, link.host.arq._breakin_pending,
                          link.host.arq._over_pending))
        return roles, [entry[:3] for entry in link.keyed]
    roles, keyed = run(pduplex)
    assert (roles, keyed) == run("0")
    assert roles[9][0] == IRS and ISS in [role for role, _, _ in roles[10:]]
