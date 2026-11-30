# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""`D` sends what the client queued, then closes; `DD` closes at once.

"An existing link (including Unproto) is closed down correctly. If any text is
still in the transmit buffer, this is first transmitted, then the PTC starts the
QRT sequence" [PTC-IIIusb 4.1 §6.37]. "DD ... Any text that remains in the
transmit buffer is discarded" [§6.34].

Two shapes from a LinBPQ + Pat post-office run over our PTC host lost the last
three bytes of a session, one in each direction:

* ptc-go writes its queued command before its queued data in the same pass of
  its send loop, so Pat's closing "FQ\\r" reached the modem one frame after the
  `D` and was refused. The manual does not say what a PTC does with text that
  arrives between `D` and the QRT; it is still text in the transmit buffer
  before the QRT sequence starts, so it is sent.
* the last data rode the QRT packet, so the receiving modem delivered it and
  went down in the same cycle, and ptc-go stops reading the moment `L` shows
  the link down. Sending the text "first" and the QRT "then" leaves the far
  host a cycle in which the link is up and the text is readable.
"""
from __future__ import annotations

import pytest

from hfmodem.core import hostmode
from hfmodem.shrike import spec
from hfmodem.shrike.arq import IRS, ISS, State
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.test_ptc import PACTOR_CH
from hfmodem.tests.shrike.test_ptc_pduplex import Link

TAIL = b"FQ\r"
DOWN = (State.LISTENING, State.DISCONNECTED)


def session(level: Protocol, pduplex: str, role: str) -> tuple[Link, list]:
    """A link in `role` with every packet we key logged against what the peer
    had read by then."""
    link = Link(level=level)
    if role == IRS:
        link.to_irs()
    link.host.settings["PDUPLEX"] = pduplex
    link.host.settings["PDTIMER"] = "30"
    keyed = []
    send = link.peer.send_packet

    def logged(sl, payload, status, breakin=False):
        keyed.append((status, bytes(payload), bytes(link.peer.received)))
        return send(sl, payload, status, breakin)
    link.peer.send_packet = logged
    return link, keyed


def closes(link: Link) -> None:
    link.until(lambda: link.host.arq.state in DOWN and link.peer._far.state in DOWN,
               ticks=60)


def assert_tail_before_qrt(link: Link, keyed: list) -> None:
    assert bytes(link.peer.received).endswith(TAIL), link.host.log_lines[-30:]
    qrts = [(payload, heard) for status, payload, heard in keyed if status & spec.STATUS_QRT]
    assert qrts, "no QRT was keyed"
    payload, heard = qrts[0]
    # The peer has read and acknowledged the text before the QRT is built,
    # so the QRT carries none of it.
    assert heard.endswith(TAIL)
    assert TAIL not in payload


LINKS = [pytest.param(level, pduplex, role, id=f"{level.name}-pduplex{pduplex}-{role}")
         for level in (Protocol.PACTOR3, Protocol.PACTOR1)
         for pduplex in ("0", "1")
         for role in (ISS, IRS)]


@pytest.mark.parametrize("level, pduplex, role", LINKS)
def test_d_sends_the_queued_text_then_a_separate_qrt(level, pduplex, role):
    link, keyed = session(level, pduplex, role)
    link.write(TAIL)
    assert link.m.cmd(PACTOR_CH, "D").code == hostmode.OK
    closes(link)
    assert_tail_before_qrt(link, keyed)


@pytest.mark.parametrize("level, pduplex, role", LINKS)
def test_text_written_after_d_in_the_same_host_write_is_sent(level, pduplex, role):
    """ptc-go's order, one serial write: `D`, then the data frame."""
    link, keyed = session(level, pduplex, role)
    m = link.m
    m.counter ^= 1
    d = hostmode.command(PACTOR_CH, "D", counter=m.counter)
    m.counter ^= 1
    data = hostmode.data(PACTOR_CH, TAIL, counter=m.counter)
    answers = m.send(d + data)
    assert [a.code for a in answers] == [hostmode.OK, hostmode.OK], answers
    closes(link)
    assert_tail_before_qrt(link, keyed)


@pytest.mark.parametrize("role", [ISS, IRS])
def test_dd_discards_the_queued_text_and_closes_now(role):
    link, keyed = session(Protocol.PACTOR3, "0", role)
    link.write(TAIL)
    assert link.m.cmd(PACTOR_CH, "DD").code == hostmode.OK
    assert link.host.arq.state in DOWN
    for _ in range(8):
        link.host.tick()
    assert TAIL not in bytes(link.peer.received)
    assert not any(status & spec.STATUS_QRT for status, _, _ in keyed)


def test_text_after_the_qrt_is_built_is_refused():
    link, keyed = session(Protocol.PACTOR3, "0", ISS)
    assert link.m.cmd(PACTOR_CH, "D").code == hostmode.OK
    link.until(lambda: any(status & spec.STATUS_QRT for status, _, _ in keyed))
    assert link.m.write(PACTOR_CH, TAIL).code == hostmode.FAIL


@pytest.mark.parametrize("level", [Protocol.PACTOR3, Protocol.PACTOR1])
def test_the_far_ends_last_text_reaches_our_client_before_its_qrt(level):
    """The peer closes with text queued. Our client must hold that text before
    the peer's QRT is even built: on air that is a cycle in which `L` still
    shows the link up, and ptc-go reads nothing once it shows it down."""
    link = Link(level=level)
    link.to_irs()
    link.m.drain()
    rx = link.host.channel(PACTOR_CH).rx
    far = link.peer._far.io
    send, qrts = far.send_packet, []

    def logged(sl, payload, status, breakin=False):
        if status & spec.STATUS_QRT:
            qrts.append((bytes(payload), bytes(rx), link.host.arq.state))
        return send(sl, payload, status, breakin)
    far.send_packet = logged
    link.peer.send(TAIL)
    link.peer._far.on_host_disconnect()
    link.until(lambda: link.host.arq.state in DOWN, ticks=60)
    payload, held, state = qrts[0]
    assert TAIL not in payload
    assert held.endswith(TAIL) and state == State.CONNECTED


def test_a_d_after_the_link_is_down_does_not_arm_the_next_links_hard_break():
    """The far end's QRT took the link down before Pat's `D` reached us. That D
    closed nothing, so it is not the first of two: on the next link a single D
    still sends the text and then a QRT, and the client reads DISCONNECTED,
    not a LINK FAILURE over a field it had delivered. LinBPQ + Pat run-183220
    session 3 dropped FQ's link this way at its first D."""
    link, keyed = session(Protocol.PACTOR3, "0", ISS)
    link.peer._far.on_host_disconnect()
    link.until(lambda: link.host.arq.state in DOWN, ticks=60)
    assert link.m.cmd(PACTOR_CH, "D").code == hostmode.OK
    link.m.drain()
    assert link.m.cmd(PACTOR_CH, "C N0DX").code == hostmode.OK
    link.until(lambda: link.host.arq.state == State.CONNECTED)
    link.peer.received.clear()
    keyed.clear()
    link.write(TAIL)
    assert link.m.cmd(PACTOR_CH, "D").code == hostmode.OK
    closes(link)
    assert_tail_before_qrt(link, keyed)
    assert link.host.arq.transfer_unconfirmed is None
    events, _ = link.m.drain()
    assert events[-1] == "(31) DISCONNECTED fm N0DX", events


@pytest.mark.parametrize("level", [Protocol.PACTOR3, Protocol.PACTOR1])
def test_both_ends_disconnect_once_the_far_end_reads_our_last_text(level):
    """LinBPQ answers Pat's FQ with a D of its own while ours is still pending.
    One goodbye closes both ends -- here the far end breaks in and sends its
    QRT as ISS, as a stock IRS does, and we acknowledge it -- and neither end
    reports a failure or a goodbye left unanswered."""
    link, keyed = session(level, "0", ISS)
    far = link.peer._far
    far_log = []
    far.io.log = far_log.append
    delivered = link.peer._far_delivered

    def far_host(blob):
        delivered(blob)
        if bytes(link.peer.received).endswith(TAIL) and not far._qrt_pending:
            far.on_host_disconnect()
    link.peer._far_delivered = far_host
    link.write(TAIL)
    assert link.m.cmd(PACTOR_CH, "D").code == hostmode.OK
    closes(link)
    assert bytes(link.peer.received).endswith(TAIL)
    assert far._qrt_pending or far.said_goodbye
    assert link.host.arq.transfer_unconfirmed is None
    assert not any("unanswered" in line or "unconfirmed" in line
                   for line in link.host.log_lines + far_log), far_log[-20:]
    events, _ = link.m.drain()
    assert events == ["(31) DISCONNECTED fm N0DX"], events



def write_tail_and_d(link: Link, d_first: bool) -> None:
    """Text and `D` in one serial write, in either of ptc-go's orders."""
    m, frames = link.m, []
    for is_d in ((True, False) if d_first else (False, True)):
        m.counter ^= 1
        frames.append(hostmode.command(PACTOR_CH, "D", counter=m.counter) if is_d
                      else hostmode.data(PACTOR_CH, TAIL, counter=m.counter))
    assert [a.code for a in m.send(b"".join(frames))] == [hostmode.OK, hostmode.OK]


def hold_answer_to_our_empty_packet(link: Link):
    """Withhold the far end's answer to the next empty packet we key, so the
    client can write while it is on the air."""
    far, arq = link.peer._far, link.host.arq
    answer, held = far.io.send_cs, []

    def held_once(cs):
        if not held and arq._inflight is not None and not arq._inflight.payload:
            held.append(cs)
            return None
        return answer(cs)
    far.io.send_cs = held_once

    def release():
        answer(held[0])         # at the end of the same cycle
        link.peer.pump()
    return held, release


@pytest.mark.parametrize("d_first", [False, True], ids=["data-then-D", "D-then-data"])
def test_text_and_d_behind_our_unanswered_changeover_reach_the_far_host(d_first):
    """The far end hands us the turn and we take it with an empty changeover
    packet, counter 0. Before its answer comes back our client writes its last
    text and `D` in one write. The changeover already holds counter 0 at the far
    end, so the text must go out behind it under counter 1 and be delivered --
    never under a reissued counter 0 that the far end reads as a repeat of the
    changeover, acknowledges and drops. LinBPQ + Pat run-002201: Pat counted
    `FQ` acknowledged and LinBPQ never read it."""
    link, keyed = session(Protocol.PACTOR3, "0", IRS)
    held, release = hold_answer_to_our_empty_packet(link)
    link.peer.send(b"FF\r")
    link.peer._far.on_host_over()
    link.until(lambda: held)
    assert link.host.arq.role == ISS and link.host.arq._inflight.breakin
    write_tail_and_d(link, d_first)
    release()
    closes(link)
    assert_tail_before_qrt(link, keyed)


@pytest.mark.parametrize("level", [Protocol.PACTOR3, Protocol.PACTOR1])
@pytest.mark.parametrize("d_first", [False, True], ids=["data-then-D", "D-then-data"])
def test_text_and_d_behind_our_unanswered_idle_packet_reach_the_far_host(level, d_first):
    """The same counter rule for an idle packet: once keyed, the far end may
    have taken its counter, so the text goes out behind it."""
    link, keyed = session(level, "0", ISS)
    held, release = hold_answer_to_our_empty_packet(link)
    link.until(lambda: held)
    write_tail_and_d(link, d_first)
    release()
    closes(link)
    assert_tail_before_qrt(link, keyed)


def test_a_peer_break_in_ends_the_keyed_idle_the_goodbye_would_reuse():
    """Our `D` with nothing queued lets the QRT reuse the keyed idle's counter;
    the peer breaks in before that QRT is built. We are the IRS now and the
    idle belongs to the turn that ended, so text written after the `D` must not
    bring it back in flight."""
    link, keyed = session(Protocol.PACTOR3, "0", ISS)
    far, arq = link.peer._far, link.host.arq
    send, changeovers = far.io.send_packet, []

    def hold_changeover(sl, payload, status, breakin=False):
        if breakin and not changeovers:
            changeovers.append(("packet", (sl, payload, status, True, breakin,
                                           None, far.cycle_long)))
            return None
        return send(sl, payload, status, breakin)
    far.io.send_packet = hold_changeover
    far.on_host_breakin()
    link.until(lambda: changeovers)
    assert arq.role == ISS and arq._inflight is not None and not arq._inflight.payload
    assert link.m.cmd(PACTOR_CH, "D").code == hostmode.OK
    link.peer._to_near.extend(changeovers)
    link.peer.pump()
    assert arq.role == IRS
    link.write(TAIL)
    assert arq._inflight is None
    closes(link)
    assert_tail_before_qrt(link, keyed)


@pytest.mark.parametrize("taken", [False, True], ids=["idle", "changeover"])
def test_text_after_d_with_the_answer_between_them_reaches_the_far_host(taken):
    """`D` and the text arrive as separate writes and the answer to our keyed
    empty packet lands between them. That answer finds nothing in flight and
    moves nothing; the text then puts the packet back, it goes out once more
    and is acknowledged again, and the text follows under the next counter."""
    link, keyed = session(Protocol.PACTOR3, "0", IRS if taken else ISS)
    held, release = hold_answer_to_our_empty_packet(link)
    if taken:
        link.peer.send(b"FF\r")
        link.peer._far.on_host_over()
    link.until(lambda: held)
    assert link.host.arq._inflight.breakin == taken
    assert link.m.cmd(PACTOR_CH, "D").code == hostmode.OK
    release()
    link.write(TAIL)
    closes(link)
    assert_tail_before_qrt(link, keyed)
