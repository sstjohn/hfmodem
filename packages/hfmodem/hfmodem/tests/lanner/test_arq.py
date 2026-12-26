# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""SITOR-A's link rules, a cycle at a time with no audio."""
import random

import pytest

from hfmodem.lanner import arq
from hfmodem.lanner.arq import Link
from hfmodem.lanner.identity import Identity

FOUR, SEVEN = "32610", "198542593"


class Pair:
    """Two links whose words are lost at random, or all of them for a while."""

    def __init__(self, *, loss=0.0, outage=(0, 0), seed=0, **options):
        self.events = [], []
        self.a = Link(["12345", "364775427"], answerback="AAAA", tell=self.events[0].append, **options)
        self.b = Link([FOUR, SEVEN], answerback="BBBB X", tell=self.events[1].append, **options)
        self.random, self.loss, self.outage = random.Random(seed), loss, range(*outage)
        self.cycle, self.calls, self.last = 0, [], None
        self.sent = [], []

    def _path(self, words):
        return tuple(None if self.cycle in self.outage or self.random.random() < self.loss else w for w in words)

    @staticmethod
    def _seen(sent, count, caller):
        """``sent`` as a receiver looking for ``count`` words in its place sees it."""
        if sent is None:
            return (None,) * count
        if count == 1:
            return (sent[-1] if caller else sent[0],)
        if len(sent) == 3:
            return tuple(sent)
        return (None, None, sent[0]) if caller else (sent[0], None, None)

    def step(self):
        a, b = self.a, self.b
        self.cycle += 1
        out = a.transmit()
        self.sent[0].append(out)
        b.receive(self._path(self._seen(out, b.expects, True)))
        if b.state in (b.STANDBY, b.LOST) and a.called:
            blocks = arq.call_blocks(a.called)
            self.calls = (self.calls + [None if None in self._path(out or (None,)) else out])[-len(blocks):]
            if self.calls == blocks:
                self.calls = []
                b.answer(a.called)
        back = b.transmit()
        self.sent[1].append(back)
        got = self._path(self._seen(back, a.expects, False))
        if a.state == a.CALLING:
            self.last, got = got[0], got if got[0] == self.last else (None,)
        a.receive(got)

    def until(self, done, limit=800):
        for _ in range(limit):
            if done():
                return
            self.step()
        raise AssertionError(f"{self.a.state} {self.b.state} {self.events}")

    def text(self, k):
        return "".join(e.text for e in self.events[k] if e.kind == "TEXT")

    def kinds(self, k):
        return [e.kind for e in self.events[k] if e.kind not in ("TEXT", "IDLE")]


def contact(call, **kw):
    """Text both ways, an answerback, a break-in and an end from the called side. Whoever
    sends for the called station knows its caller, and sends on when a contact resumes."""
    p = Pair(**kw)

    def told(event):
        p.events[1].append(event)
        if event.kind == "RESUMED" and event.text:
            p.b.send(event.text)
    p.b.tell = told
    p.a.call(Identity.parse(call))
    p.a.send("Hello 123 from A\nline 2/3 (OK) ")
    p.a.over()
    p.until(lambda: p.b.state == p.b.SENDING)
    p.b.send("REPLY 73 ")
    p.b.over()
    p.until(lambda: p.a.state == p.a.SENDING and "73" in p.text(0))
    p.a.send("AGAIN 5")
    p.a.who()
    p.until(lambda: "BBBB X+?" in p.text(0) and p.a.state == p.a.SENDING)
    p.b.take()
    p.b.send("BREAK 9")
    p.b.close()
    p.until(lambda: p.a.state == p.b.state == Link.STANDBY)
    return p


@pytest.mark.parametrize("call", [FOUR, SEVEN])
@pytest.mark.parametrize("loss", [0.0, 0.05, 0.1])
def test_a_contact_loses_and_repeats_nothing(call, loss):
    for seed in range(12 if loss else 1):
        p = contact(call, loss=loss, seed=seed)
        assert p.text(1) == "HELLO 123 FROM A\nLINE 2/3 (OK) +?AGAIN 5"
        assert p.text(0) == "REPLY 73 +?BBBB X+?BREAK 9"
        assert p.events[0][-1].text == "ended by the other station"
        assert p.events[1][-1].text == "ended"


@pytest.mark.parametrize("call", [FOUR, SEVEN])
@pytest.mark.parametrize("length", [10, 33, 45])
def test_an_outage_is_rephased_without_losing_text(call, length):
    for start in range(14, 33, 2):
        p = contact(call, outage=(start, start + length))
        assert p.text(1) == "HELLO 123 FROM A\nLINE 2/3 (OK) +?AGAIN 5"
        assert p.text(0) == "REPLY 73 +?BBBB X+?BREAK 9"
        if length > 40:
            assert "RESUMED" in p.kinds(0) and "RESUMED" in p.kinds(1)


TEXTS = "QTH 5 TEST 73 DE K1ABC K", "A 5 TEST", "AB\nCD 5\n6 D", "123 D 45 D", "DDDDDD", "555555 D5D5D5"


@pytest.mark.parametrize("text", TEXTS)
@pytest.mark.parametrize("word", ["WAIT", "5", "5 D", "D 5", "\n5"])
def test_a_break_in_anywhere_leaves_the_rest_of_the_text_as_it_was(text, word):
    for first in range(16):
        for second in (0, 3, 4, 7):
            p = Pair()
            p.a.call(Identity.parse(FOUR))
            p.a.send(text)
            p.until(lambda: p.b.linked)
            for cycle in range(80):
                if cycle in {first, first + second}:
                    p.b.send(word)
                    p.b.take()
                    p.b.over()
                elif cycle == 50 and p.b.waiting:       # it came just as the other end took over
                    p.b.take()
                p.step()
            assert p.text(1) == text
            assert p.text(0).replace("+?", "") == word * (1 + bool(second))


def test_a_break_into_the_answerback_leaves_the_rest_of_it_as_it_was():
    for cycle in range(6, 30):
        p = Pair()
        p.b.answerback = "\n32610 SHIP 5D5"
        p.a.call(Identity.parse(FOUR))
        p.a.who()
        for k in range(90):
            if k == cycle:
                p.a.send("D 5 D")
                p.a.take()
                p.a.over()
            p.step()
        assert p.text(0).replace("+?", "") == p.b.answerback
        assert p.text(1).replace("+?", "") == "D 5 D"


def test_an_outage_too_long_ends_both():
    p = Pair(outage=(20, 1000))
    p.a.call(Identity.parse(FOUR))
    p.a.send("A" * 200)
    p.until(lambda: p.cycle > 20 and p.a.state == p.b.state == Link.STANDBY)
    assert p.events[0][-1] == p.events[1][-1] == arq.Event("ENDED", "lost, and not restored")
    assert p.cycle <= 20 + 3 * arq.LOST_CYCLES


@pytest.mark.parametrize("sending", [True, False])
def test_text_for_a_caller_who_was_lost_is_not_sent_to_whoever_calls_next(sending):
    for part in range(1, 19, 2):
        p = Pair()
        p.a.call(Identity.parse(FOUR))
        p.a.send("HI ")
        p.until(lambda: p.text(1) == "HI ")
        p.b.send("FOR YOU ALONE 12345")
        if sending:
            p.b.take()
            p.until(lambda: len(p.text(0)) >= part)
        heard = p.text(0)
        while p.b.state != p.b.LOST:
            p.b.transmit()
            p.b.receive((None,) * p.b.expects)
        p.a.drop()
        p.a.call(Identity.parse(FOUR))
        p.a._rephasing = sending            # a set that goes along with CS3
        p.until(lambda: "RESUMED" in p.kinds(1))
        for _ in range(60):
            p.step()
        assert p.text(0) == heard
        left = next(e.text for e in p.events[1] if e.kind == "RESUMED")
        assert "FOR YOU ALONE 12345".endswith(left) and len(heard + left) >= 19
        assert p.b.waiting == 0


def test_a_call_to_another_of_our_numbers_ends_the_contact_that_was_lost():
    p = Pair()
    p.a.call(Identity.parse(FOUR))
    p.until(lambda: p.b.linked)
    while p.b.state != p.b.LOST:
        p.b.receive((None,) * p.b.expects)
    p.b.answer(Identity.parse("3000"))
    assert p.kinds(1)[-4:] == ["REPHASING", "ENDED", "LINKED", "RECEIVING"]


def test_the_called_station_learns_who_calls_only_from_seven_signals():
    p = Pair()
    p.a.call(Identity.parse(SEVEN))
    p.until(lambda: p.b.state == p.b.RECEIVING)
    assert p.b.peer == Identity.parse("364775427") and p.a.peer == Identity.parse(SEVEN)
    q = Pair()
    q.a.call(Identity.parse(FOUR))
    q.until(lambda: q.b.state == q.b.RECEIVING)
    assert q.b.peer is None


def test_the_wrong_check_sum_parts_the_stations():
    p = Pair()
    p.a.call(Identity.parse(SEVEN))
    p.until(lambda: p.a.state == p.a.IDENTIFYING)
    p.a.called = Identity.parse("366000001")
    p.until(lambda: p.a.state == Link.STANDBY)
    assert p.events[0][-1].text == "answered by another station"


def _called(link, signal):
    link.receive((signal,))
    return link


def test_a_station_that_waits_for_another_caller_is_left_alone():
    """M.625 3.5.7 and 3.5.8: CS3 to a new call means standby at once, CS5 an end of communication."""
    events = []
    a = Link(["12345", "364775427"], tell=events.append)
    a.call(Identity.parse(FOUR))
    assert _called(a, arq.CS3).state == a.STANDBY and events == [arq.Event("ENDED", arq.TAKEN)]
    a.call(Identity.parse(SEVEN))
    assert _called(a, arq.CS5).outgoing == arq.END
    for _ in range(arq.END_SENDS):
        assert a.transmit() == arq.END
        a.receive((arq.CS1,))
    assert a.state == a.STANDBY and events[1:] == [arq.Event("ENDED", arq.TAKEN)]


@pytest.mark.parametrize("signal, state", [(arq.CS3, Link.YIELDING), (arq.CS5, Link.IDENTIFYING)])
def test_the_same_signals_restore_a_contact_of_our_own(signal, state):
    a = Link(["12345", "364775427"])
    a.call(Identity.parse(FOUR if signal == arq.CS3 else SEVEN))
    a._enter(a.SENDING)
    while a.state != a.CALLING:
        a.receive((None,))
    assert _called(a, signal).state == state


def test_nobody_answers():
    a = Link(["12345"])
    a.call(Identity.parse(FOUR))
    for _ in range(arq.CALL_CYCLES):
        assert a.state == a.CALLING
        a.transmit()
        a.receive((None,))
    assert a.state == a.STANDBY


def test_a_missed_block_is_sent_again_and_a_missed_answer_asked_for():
    p = Pair()
    p.a.call(Identity.parse(FOUR))
    p.until(lambda: p.a.state == p.a.SENDING)
    p.a.send("ABCDEF")
    p.step()
    blocks = [b for b in p.sent[0] if b and arq.BETA not in b]
    p.a.receive((None,))
    assert p.a.outgoing == arq.QUERY
    p.until(lambda: p.text(1) == "ABCDEF")
    assert len(blocks) < p.cycle


@pytest.mark.parametrize("side", [0, 1], ids=["calling", "called"])
def test_close_while_over_is_in_flight(side):
    p = Pair()
    p.a.call(Identity.parse(FOUR))
    sender, peer = (p.a, p.b) if side == 0 else (p.b, p.a)
    if sender is p.b:
        p.a.over()
    p.until(lambda: sender.state == Link.SENDING)

    def told(event):
        p.events[1 - side].append(event)
        if event.kind == "TEXT" and event.text == "+?":
            assert sender.outgoing == arq.OVER
            sender.close()

    peer.tell = told
    peer.send("OK")
    sender.over()
    p.until(lambda: p.a.state == p.b.state == Link.STANDBY, limit=30)
    assert p.text(side).endswith("OK")
    assert p.events[side][-1].text == "ended"
    assert p.events[1 - side][-1].text == "ended by the other station"
    for k in (0, 1):
        assert p.kinds(k)[-1] == "ENDED"
        assert "REPHASING" not in p.kinds(k)


def test_a_quiet_link_is_closed():
    p = Pair(quiet_s=20)
    p.a.call(Identity.parse(FOUR))
    p.until(lambda: p.a.linked and p.b.linked)
    p.until(lambda: p.a.state == p.b.state == Link.STANDBY, limit=60)
    assert p.kinds(0)[-1] == p.kinds(1)[-1] == "ENDED"


def test_delivered_means_the_other_end_has_it():
    p = Pair()
    p.a.call(Identity.parse(FOUR))
    p.a.send("SEVEN LETTERS")
    p.until(lambda: "DELIVERED" in p.kinds(0))
    assert p.text(1) == "SEVEN LETTERS"
    assert p.a.waiting == 0


def test_a_station_that_only_takes_cs1_after_a_turn():
    p = Pair()
    p.a.call(Identity.parse(FOUR))
    p.a.send("ABC")
    p.a.over()
    p.until(lambda: p.a.state == p.a.RECEIVING)
    asked = []
    for _ in range(8):
        asked.append(p.a.transmit())
        p.a.receive(arq.QUERY)
    assert {(arq.CS1,), (arq.CS2,)} == set(asked)


def test_blocks_are_numbered_on_across_a_turn():
    """M.625 3.7.11.6: what follows a turn is asked for by the other number than the last signal had."""
    for blocks in (1, 2):
        p = Pair()
        p.a.call(Identity.parse(FOUR))
        p.until(lambda: p.a.state == p.a.SENDING)
        p.until(lambda: p.a._number == blocks)
        p.b._take = True
        p.until(lambda: p.a.state == p.a.YIELDING)
        assert [b for b in p.sent[1] if b != (arq.CS3,)][-1] == (arq.CS[blocks],)
        p.until(lambda: p.a.state == p.a.RECEIVING)
        assert p.a.outgoing == (arq.CS[3 - blocks],)


def test_what_telex_cannot_say():
    p = Pair()
    with pytest.raises(ValueError, match="not in a contact"):
        p.a.send("A")
    p.a.call(Identity.parse(FOUR))
    with pytest.raises(ValueError, match="no telex character"):
        p.a.send("a@b")
    with pytest.raises(ValueError, match="nine-digit"):
        Link(["12345"]).call(Identity.parse(SEVEN))
