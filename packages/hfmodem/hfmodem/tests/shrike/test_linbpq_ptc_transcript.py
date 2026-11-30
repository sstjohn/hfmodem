# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""LinBPQ's mail server and two Pat users over two PTC hosts, from the capture.

The fixture is both PTC host streams of an off-air run of
``tools/compatibility/linbpq_post_office.py --transport ptc`` in Linux
(2026-11-20): WI9YZA posts to KD0DLK through BPQMail at W9SSJ, KD0DLK collects
it and replies, WI9YZA collects the reply. Side ``a`` is the Pat station, side
``b`` LinBPQ's SCS port. LinBPQ sets PDUPLEX 1 and never sends %O, %I or %Q, so
every turn of the link is the host's own changeover.

Each side's setup, up to its first link, replays byte for byte against a fresh
host. Past that the bytes depend on the air, so the capture itself is read with
the independent hfhost decoder: what each application wrote crossed to the other
unchanged, and every session opened and closed. Each session's close is then
replayed on a linked host: the closing application's last text and its ``D``,
in the order its client writes them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hfhost import ptc
from hfmodem.core import hostmode
from hfmodem.shrike import spec
from hfmodem.shrike.arq import State
from hfmodem.shrike.ptc import PtcHost, SimPeer
from hfmodem.tests.shrike.test_ptc_pduplex import Link

FIXTURE = Path(__file__).with_name("fixtures") / "linbpq-post-office-ptc-1120.jsonl"
pytestmark = pytest.mark.skipif(not FIXTURE.is_file(), reason="host transcript fixtures are not in this tree")
CHANNEL = 31
DOWN = (State.LISTENING, State.DISCONNECTED)


def _records(side):
    for line in FIXTURE.read_text().splitlines():
        t, who, direction, blob = json.loads(line)
        if who == side:
            yield t, direction, bytes.fromhex(blob)


def _frames(side):
    """(t, direction, frame) in capture order, host->modem and modem->host."""
    up, down = hostmode.Decoder("modem"), ptc.Deframer()
    for t, direction, blob in _records(side):
        for frame in (up.feed(blob) if direction == "up" else down.feed(blob)):
            yield t, direction, frame


def _first_call(side):
    """When the air first reaches this side: the caller's C, or the command
    whose reply is the first to report the status or link channel waiting."""
    asked = 0.0
    for t, d, f in _frames(side):
        if d == "up":
            asked = t
            if f.is_command and f.channel == CHANNEL and f.text.startswith("C "):
                return t
        elif f.channel == 255 and f.code == ptc.MSG and {254 + 1, CHANNEL + 1} & set(f.data):
            return asked


def _closes():
    """(side, last text) of the first application to send D in each session;
    the other answers the closing FQ with a D of its own."""
    opens = [t for t, d, f in _frames("b") if d == "down" and f.code == ptc.LINK
             and "CONNECTED to" in f.text]
    ds = []
    for side in "ab":
        tail = b""
        for t, d, f in _frames(side):
            if d != "up" or f.channel != CHANNEL:
                continue
            if not f.is_command:
                tail = f.data
            elif f.text == "D":
                ds.append((t, side, tail))
    ends = opens[1:] + [float("inf")]
    return [min((t, side, tail) for t, side, tail in ds if start < t < end)[1:]
            for start, end in zip(opens, ends)]


def _pduplex(side):
    terminal = b"".join(blob for _, d, blob in _records(side) if d == "up").split(b"\xaa\xaa")[0]
    return "1" if b"PDUPLEX 1\r" in terminal else "0"


@pytest.mark.parametrize("side,mycall", [("b", "W9SSJ"), ("a", "WI9YZA")])
def test_setup_replays_until_the_first_link(side, mycall):
    host = PtcHost(SimPeer(), mycall=mycall)
    host.set_listen(True)
    cutoff = _first_call(side)
    records = [(d, blob) for t, d, blob in _records(side) if t < cutoff]
    got = bytearray(host.open())
    for direction, blob in records[1:]:
        if direction == "up":
            got += host.feed(blob)
    assert got == b"".join(blob for d, blob in records if d == "down")


@pytest.mark.parametrize("sender,receiver", [("a", "b"), ("b", "a")])
def test_application_bytes_cross_unchanged(sender, receiver):
    written = b"".join(f.data for _, d, f in _frames(sender)
                       if d == "up" and not f.is_command and f.channel == CHANNEL)
    read = b"".join(r.data for _, d, r in _frames(receiver)
                    if d == "down" and r.code == ptc.DATA and r.channel == CHANNEL)
    assert written and written == read


def test_mail_flow_and_sessions():
    links = {side: [r.text for _, d, r in _frames(side) if d == "down" and r.code == ptc.LINK]
             for side in "ab"}
    callers = [text.split()[-1] for text in links["b"] if "CONNECTED to" in text]
    assert callers == ["WI9YZA", "KD0DLK", "KD0DLK", "WI9YZA"]
    assert sum("DISCONNECTED fm" in text for text in links["b"]) == 4
    # ptc-go stops polling once L shows the link down, so Pat's host is left
    # holding its own disconnect notice unread.
    assert [text for text in links["a"] if "CONNECTED to" in text] == ["(31) CONNECTED to W9SSJ"] * 4
    assert [side for side, _ in _closes()] == ["a", "b", "a", "b"]
    linbpq = [f.text for _, d, f in _frames("b") if d == "up" and f.is_command]
    assert not {text[:2] for text in linbpq} & {"%O", "%I", "%Q"}
    assert _pduplex("b") == "1"
    pat = b"".join(f.data for _, d, f in _frames("a") if d == "up" and not f.is_command)
    assert pat.count(b"FS Y") + pat.count(b"FS +") >= 2


def _close(link, writes):
    """Send the client's closing frames in one host write, then run the link
    down, logging each packet we key against what the peer had read by then."""
    keyed, send = [], link.peer.send_packet

    def logged(sl, payload, status, breakin=False):
        keyed.append((status, bytes(payload), bytes(link.peer.received)))
        return send(sl, payload, status, breakin)
    link.peer.send_packet = logged
    m, frames = link.m, b""
    for kind, body in writes:
        m.counter ^= 1
        frames += (hostmode.command(CHANNEL, body, counter=m.counter) if kind == "cmd"
                   else hostmode.data(CHANNEL, body, counter=m.counter))
    answers = m.send(frames)
    link.until(lambda: link.host.arq.state in DOWN and link.peer._far.state in DOWN, ticks=60)
    return answers, keyed


CLOSES = [pytest.param(n, swapped, id=f"close{n + 1}-{'D-first' if swapped else 'as-captured'}")
          for n in range(4) for swapped in ((False, True) if n % 2 == 0 else (False,))]


@pytest.mark.parametrize("n,swapped", CLOSES)
def test_each_close_sends_the_last_text_then_its_own_qrt(n, swapped):
    """Pat's ptc-go writes a queued command ahead of queued data in one pass
    of its send loop, so its closing FQ comes either before the D, as captured
    here, or one frame after it in the same write; both are replayed. LinBPQ
    writes its FQ and waits before its D."""
    side, tail = _closes()[n]
    assert tail == b"FQ\r"
    link = Link()
    link.host.settings["PDUPLEX"] = _pduplex(side)
    writes = [("data", tail), ("cmd", "D")]
    answers, keyed = _close(link, writes[::-1] if swapped else writes)
    assert [a.code for a in answers] == [hostmode.OK, hostmode.OK], answers
    assert bytes(link.peer.received).endswith(tail), link.host.log_lines[-30:]
    qrts = [(payload, heard) for status, payload, heard in keyed if status & spec.STATUS_QRT]
    assert qrts, "no QRT was keyed"
    payload, heard = qrts[0]
    assert heard.endswith(tail) and tail not in payload
