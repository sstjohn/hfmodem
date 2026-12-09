# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The P1 turns that held W6IDS's FS Y back on 2026-12-08, with a mail client attached."""
from types import SimpleNamespace

import pytest

from hfmodem.shrike import pactor1, rxfront, spec
from hfmodem.shrike.arq import ISS
from hfmodem.shrike.p3progress import MailProgress
from hfmodem.tests.shrike.test_p1_speed_down import _cs, irs_at_200


def _attached(host):
    received = bytearray()
    host.app = SimpleNamespace(done=False, progress=None, link_up=lambda: None,
                               on_link_data=received.extend, received=received)
    return host


def _packet(host, status, payload=b"", *, breakin=False):
    host.on_rx_event(rxfront.Event(0, "packet", "", protocol="PACTOR-1", breakin=breakin,
                                   packet=(status & 3, status, payload, True)))


def _take_and_hand_back(host, peer):
    """Empty bit-6 packets until we break in, then the peer's ACK and its own
    break-in back, as W6IDS keyed them."""
    for status in (0x41, 0x42, 0x43):
        _packet(host, status)
        host.app_turns()
        host.tick()
        if host.arq.role is ISS:
            break
    assert host.arq.role is ISS
    host.on_rx_event(_cs(pactor1.CS_ACK_A))
    host.app_turns()
    host.tick()
    host.on_rx_event(_cs(pactor1.CS_CHANGEOVER))


def _breakins(peer):
    return sum(1 for frame in peer.frames if frame[2] == "BK")


def test_an_empty_invitation_is_taken_under_a_mail_client():
    """W6IDS broke in with nothing and held bit 6 up on empty packets, its FS
    queued behind the request; the client waiting for that FS must take the turn."""
    host, peer = irs_at_200()
    _attached(host)
    for status in (0x41, 0x42):
        _packet(host, status)
        host.app_turns()
        host.tick()
        if host.arq.role is ISS:
            break
    assert host.arq.role is ISS
    assert peer.frames[-1][2] == "BK" and peer.frames[-1][0] == 0


@pytest.mark.parametrize("turns_first", [True, False])
def test_the_first_idle_after_a_drained_block_asks_for_the_changeover(turns_first):
    """Bit 6 is decided when the tick builds the packet and repeats keep it, so the
    turn has to be owed before the tick: at W6IDS the turns ran after it, and the
    idle that followed `F> 74` was refused three times without the request."""
    host, peer = irs_at_200()
    _attached(host)
    host.arq.on_host_data(b"FC EM OYXWBA9O17JB 634 467 0\rF> 74\r")
    host.app_turns()
    _packet(host, 0x01)
    host.tick()
    assert host.arq.role is ISS
    for word in (pactor1.CS_ACK_A, pactor1.CS_ACK_B, pactor1.CS_ACK_A):
        host.on_rx_event(_cs(word))
        if turns_first:
            host.app_turns()
        host.tick()
        if not turns_first:
            host.app_turns()
        if not host.arq._inflight.payload:
            break
    idle = host.arq._inflight
    assert not idle.payload
    assert bool(idle.status & spec.STATUS_CHANGEOVER) is turns_first


def test_a_p1_link_that_ends_says_p1():
    failed = []
    session = SimpleNamespace(done=False, failure=None, _fail=failed.append)
    client = SimpleNamespace(session=session, _watch=lambda: None)
    transport = SimpleNamespace(_link_generation=1, io=SimpleNamespace(
        protocol=spec.Protocol.PACTOR1))
    MailProgress(client, transport).link_down()
    assert failed and failed[-1].startswith("P1 link ended")


def test_a_silent_cms_stops_the_link_turning_round():
    """Once per stall: a gateway with nothing behind its invitation hands the
    turn straight back, and a second empty take would ping-pong until the hold
    ran out."""
    host, peer = irs_at_200()
    _attached(host)
    _take_and_hand_back(host, peer)
    _packet(host, 0x40, breakin=True)
    host.app_turns()
    host.tick()
    assert host.arq.role is not ISS
    for n in range(1, 13):
        _packet(host, 0x40 | n % 4)
        host.app_turns()
        host.tick()
    assert host.arq.role is not ISS and _breakins(peer) == 1


def test_the_fs_queued_behind_the_invitation_comes_through():
    host, peer = irs_at_200()
    _attached(host)
    _take_and_hand_back(host, peer)
    _packet(host, 0x00, b"FS Y\r", breakin=True)
    host.app_turns()
    host.tick()
    assert bytes(host.app.received).endswith(b"FS Y\r")
    assert not host.arq._empty_take_spent

