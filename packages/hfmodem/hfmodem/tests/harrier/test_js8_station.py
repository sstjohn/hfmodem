# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Conversations between stations that hear each other's frames, without the audio."""
import pytest

from hfmodem.harrier.js8 import NORMAL, SLOW
from hfmodem.harrier.js8_message import Assembler, Message, unpack
from hfmodem.harrier.js8_station import ANSWERS, SLOW_NOTICE, Inbox, Js8Station, Link, Over, flowed


class Channel:
    """Slots of one speed. Every station hears every frame that is not in `lost`."""

    def __init__(self, *calls, speed=NORMAL):
        self.speed, self.slot, self.lost, self.log = speed, 0, set(), []
        self.stations, self.events, self.parts, self.sending = {}, {}, {}, {}
        for n, call in enumerate(calls):
            events = self.events[call] = []
            self.stations[call] = Js8Station(
                call, "EN52", observe=lambda kind, *v, events=events: events.append((kind, *v)))
            self.stations[call].speed = speed
            self.parts[call] = Assembler(speed.signal.slot_s)
            self.sending[call] = None

    def run(self, slots):
        for _ in range(slots):
            step = self.speed.signal.slot_s
            now, self.slot = self.slot * step, self.slot + 1
            out = []
            for call, station in self.stations.items():
                station.tidy(now, self.sending[call] and self.sending[call][0])
                if self.sending[call] is None and (over := station.next(now, self.parts[call].busy)):
                    self.sending[call] = over, station.frames(over)
                    self.log.append(f"{call}: {over.text}")
                if self.sending[call]:
                    over, frames = self.sending[call]
                    out.append((call, *frames.pop(0)))
                    if not frames:
                        self.sending[call] = None
                        station.sent(over, now + step)
            for call, station in self.stations.items():
                if any(sender == call for sender, *_ in out):
                    continue
                heard = [] if self.slot - 1 in self.lost else out
                for sender, payload, flags in heard:
                    hz = 1000.0 + 100 * list(self.stations).index(sender)
                    for m in self.parts[call].hear(now, hz, -11.6, payload, flags, unpack(payload, flags)):
                        station.hear(m, self.speed, now)
                for m in self.parts[call].expire(now):
                    station.hear(m, self.speed, now)

    def of(self, call, kind):
        return [v[0] if len(v) == 1 else v for k, *v in self.events[call] if k == kind]


@pytest.fixture
def pair():
    ch = Channel("K1ABC", "W9XYZ")
    ch.a, ch.b = ch.stations["K1ABC"], ch.stations["W9XYZ"]
    ch.b.answers = lambda: True
    return ch


@pytest.mark.parametrize("asked, answered", [
    ("SNR?", "K1ABC SNR -12"), ("GRID?", "K1ABC GRID EN52"), ("INFO?", "K1ABC INFO 40W DIPOLE"),
    ("STATUS?", "K1ABC STATUS HERE"), ("HEARING?", "K1ABC HEARING"), ("QUERY MSGS", "K1ABC NO"),
    ("QUERY CALL K1ABC?", "K1ABC YES -12 (0S)"), ("QUERY CALL N0NE?", "K1ABC NO")])
def test_queries_are_answered_once_the_operator_says_so(pair, asked, answered):
    pair.b.info, pair.b.status, pair.b.answers = "40W dipole", "here", lambda: False
    pair.a.send(f"W9XYZ {asked}")
    pair.run(10)
    assert not [line for line in pair.log if line.startswith("W9XYZ")]
    assert any(asked.rstrip("?") in line for line in pair.of("W9XYZ", "say"))
    pair.b.answers = lambda: True
    pair.a.send(f"W9XYZ {asked}")
    pair.run(10)
    assert pair.log[-1] == f"W9XYZ: {answered}"


def test_a_message_is_left_with_one_station_for_another(tmp_path):
    ch = Channel("K1ABC", "W9XYZ", "N0AAA")
    ch.stations["W9XYZ"].answers = lambda: True
    ch.stations["W9XYZ"].inbox = Inbox(tmp_path / "inbox.json")
    for call, line in (("K1ABC", "W9XYZ MSG TO:N0AAA MEET ON 40"), ("N0AAA", "W9XYZ QUERY MSGS"),
                       ("N0AAA", "W9XYZ QUERY MSG 1"), ("N0AAA", "W9XYZ QUERY MSGS")):
        ch.stations[call].send(line)
        ch.run(20)
    assert [line for line in ch.log if line.startswith("W9XYZ")] == [
        "W9XYZ: K1ABC ACK", "W9XYZ: N0AAA YES MSG ID 1", "W9XYZ: N0AAA MSG MEET ON 40 FROM K1ABC",
        "W9XYZ: N0AAA NO"]
    assert Inbox(tmp_path / "inbox.json").messages[0]["delivered"]


def test_a_relay_is_passed_on_and_acknowledged_by_the_same_way():
    ch = Channel("K1ABC", "W9XYZ", "N0AAA")
    for call in ("W9XYZ", "N0AAA"):
        ch.stations[call].answers = lambda: True
    ch.stations["K1ABC"].send("W9XYZ>N0AAA>HELLO")
    ch.run(40)
    assert ch.log == ["K1ABC: W9XYZ>N0AAA>HELLO", "W9XYZ: N0AAA>HELLO *DE* K1ABC",
                      "N0AAA: W9XYZ>K1ABC ACK", "W9XYZ: K1ABC>ACK *DE* N0AAA"]


def test_heartbeats_wait_for_the_operator(pair):
    pair.run(50)
    assert pair.log == []
    pair.a.heartbeat_s = pair.b.heartbeat_s = 1e6
    pair.b._beat_at = 1e9
    pair.run(6)
    assert pair.log == ["K1ABC: HB EN52", "W9XYZ: K1ABC HEARTBEAT SNR -12"]


def test_a_person_typing_to_us_has_a_link(pair):
    pair.b.listening = True
    pair.a.send("W9XYZ BBS")
    pair.run(4)
    assert pair.of("W9XYZ", "connected") == ["K1ABC"] and pair.of("W9XYZ", "text") == ["BBS"]
    pair.b.write("Main menu\r\n1 Mail\r\n2 Games\r\nN0CALL>\r\n")
    pair.run(30)
    assert pair.log[-1] == f"W9XYZ: K1ABC MAIN MENU. 1 MAIL. 2 GAMES. N0CALL {SLOW_NOTICE}"
    assert pair.of("W9XYZ", "buffer")[-1] == 0
    pair.a.send("W9XYZ YES")
    pair.run(4)
    assert pair.of("W9XYZ", "text")[-1] == "YES"
    pair.b.write("ok")
    pair.run(6)
    assert pair.log[-1] == "W9XYZ: K1ABC OK"
    pair.a.send("W9XYZ SK")
    pair.run(4)
    assert pair.of("W9XYZ", "disconnected") == ["K1ABC said SK"] and pair.b.link is None


def test_nobody_gets_a_link_while_we_are_not_listening(pair):
    pair.a.send("W9XYZ HELLO")
    pair.run(6)
    assert pair.b.link is None and pair.of("W9XYZ", "say") == ["K1ABC: HELLO"]


STORY = ("You are standing in an open field west of a white house, with a boarded front door.\n"
         "There is a small mailbox here. ") * 4


@pytest.mark.parametrize("lost", [set(), {9}, {12, 30, 31}, set(range(20, 24))])
def test_long_text_arrives_whole_and_once_whatever_is_lost(pair, lost):
    pair.b.listening = True
    pair.a.connect("W9XYZ")
    pair.run(4)
    assert pair.of("K1ABC", "connected") == ["W9XYZ"]
    pair.a.write("LOOK\r")
    pair.run(3)
    pair.lost = lost
    pair.b.write(STORY)
    pair.run(200)
    got = " ".join(t.removesuffix(" ...") for t in pair.of("K1ABC", "text"))
    assert got == f"{SLOW_NOTICE} {flowed(STORY).upper()}"
    assert pair.of("W9XYZ", "text") == ["LOOK"]


def test_a_call_nobody_answers_is_given_up(pair):
    pair.a.connect("N0NE")
    pair.run(40)
    assert pair.log == ["K1ABC: N0NE SNR?"] * 3
    assert pair.of("K1ABC", "disconnected") == ["N0NE did not answer"]


def test_ending_a_link_says_so_on_the_air(pair):
    pair.b.listening = True
    pair.a.connect("W9XYZ")
    pair.run(4)
    pair.a.write("HELLO")
    pair.run(4)
    pair.b.end()
    pair.run(4)
    assert pair.log[-1] == "W9XYZ: K1ABC SK" and pair.a.link is None and pair.b.idle


def test_a_first_word_that_is_a_command_is_not_sent_as_one(pair):
    pair.b.listening = True
    pair.a.send("W9XYZ HELLO")
    pair.run(6)
    pair.b.write("SNR? is a question")
    pair.run(20)
    assert pair.log[1].startswith("W9XYZ: K1ABC - SNR? IS A QUESTION")


def test_wrapped_lines_run_on_and_short_ones_stop():
    assert flowed("West of House\nYou are standing in an open field west of a white house, with a "
                  "boarded\nfront door.\n\n>") == (
        "West of House. You are standing in an open field west of a white house, with a boarded "
        "front door.")


def test_a_line_waits_for_the_last_piece_of_a_long_answer():
    station = Js8Station("W9XYZ")
    station.link = Link("K1ABC", NORMAL, ours=True, up=True, hz=1500)
    station.hear(Message(1500, 0, 0, 0, "K1ABC", "W9XYZ", "", text="THE FIRST PIECE ..."), NORMAL, 100)
    station.write("OPEN MAILBOX\r")
    assert station.next(101) is None
    station.hear(Message(1500, 0, 0, 0, "K1ABC", "W9XYZ", "", text="AND THE LAST"), NORMAL, 120)
    assert station.next(121).text == "K1ABC OPEN MAILBOX"


def test_an_automatic_answer_brings_no_other(pair):
    for station in (pair.a, pair.b):
        station.answers, station.listening, station.heartbeat_s = lambda: True, True, 1e9
        station.info, station.status, station._beat_at = "40W", "HERE", 1e9
    kinds = ("SNR -10", "HEARTBEAT SNR -10", "HEARTBEAT SNR -10 MSG ID 1", "GRID EN52", "INFO 40W", "STATUS HERE",
             "HEARING N0AAA", "YES", "YES MSG ID 1", "NO", "NO BUSY NOW, PLEASE TRY LATER", "ACK",
             "MSG HI FROM N0AAA", "MSG HI FROM N0AAA NEXT MSG ID 2")
    for kind in kinds:
        pair.a.send("W9XYZ " + kind)
        pair.a.send(f"W9XYZ>{kind} *DE* N0AAA")
    pair.run(150)
    assert [line for line in pair.log if line.startswith("W9XYZ")] == []
    assert len(pair.log) == 2 * len(kinds)
    assert pair.b.link is None


@pytest.mark.parametrize("last", ["W9XYZ AGN?", "W9XYZ SNR?", "W9XYZ MSG HELLO", "HB FN42"])
def test_what_would_be_answered_is_not_sent_again_unasked(pair, last):
    pair.lost = set(range(4))
    pair.a.send(last)
    pair.run(4)
    pair.a.answers = lambda: True
    pair.b.send("K1ABC AGN?")
    pair.run(30)
    assert pair.log == [f"K1ABC: {last}", "W9XYZ: K1ABC AGN?"]


def test_one_station_gets_only_so_many_automatic_answers_at_a_time(pair):
    ask = Message(1500, 0, 0, -10, "K1ABC", "W9XYZ", "SNR?")
    for n in range(ANSWERS + 4):
        pair.b.hear(ask, NORMAL, 100.0 + n)
    assert len(pair.b._queue) == ANSWERS
    assert sum("no more for a while" in line for line in pair.of("W9XYZ", "say")) == 1
    pair.b.hear(ask, NORMAL, 1000.0)
    assert len(pair.b._queue) == ANSWERS + 1


def test_what_waits_too_long_is_dropped_and_the_operator_told(pair):
    pair.b.hear(Message(1500, 0, 0, -10, "K1ABC", "W9XYZ", "SNR?"), NORMAL, 0.0)
    pair.b.send("K1ABC HELLO")
    pair.b.tidy(0.0)
    pair.b.tidy(200.0)
    assert [o.text for o in pair.b._queue] == ["K1ABC HELLO"]
    going = pair.b.next(290.0)
    pair.b.tidy(310.0, going)
    assert pair.b._queue
    pair.b.tidy(310.0)
    assert not pair.b._queue
    assert pair.of("W9XYZ", "say")[1:] == ["not sent, and dropped: K1ABC SNR -10", "not sent, and dropped: K1ABC HELLO"]


def test_an_answer_goes_where_it_was_asked_and_the_rest_where_nobody_is(pair):
    b = pair.b
    b.hear(Message(1480, 0, 0, -10, "K1ABC", "W9XYZ", "SNR?"), NORMAL, 0.0)
    assert b.next(1.0).hz == 1480
    b.sent(b._queue[0], 15.0)
    b.send("CQ CQ CQ EN52")
    hz = b.next(16.0).hz
    assert 1000 <= hz <= 2450 and (hz + 50 <= 1480 or hz >= 1530)
    b._queue.clear()
    b.hear(Message(1480, 0, 0, -10, "K1ABC", "@ALLCALL", "QUERY CALL", text="K1ABC?"), NORMAL, 20.0)
    assert abs(b.next(21.0).hz - 1480) >= 50


def test_a_heartbeat_is_answered_by_a_station_that_sends_them(pair):
    pair.b.answers, pair.b.heartbeat_s, pair.b._beat_at = lambda: False, 1800, 1e9
    pair.a.send("HB FN42")
    pair.a.send("W9XYZ SNR?")
    pair.run(8)
    assert sorted(pair.log[1:]) == ["K1ABC: W9XYZ SNR?", "W9XYZ: K1ABC HEARTBEAT SNR -12"]


def test_a_query_to_everybody_is_answered_once_in_55_minutes(pair):
    pair.b.seen.clear()
    ask = Message(1500, 0, 0, -10, "K1ABC", "@ALLCALL", "QUERY CALL", text="K1ABC?")
    counts = []
    for minute in (0, 54, 56):
        pair.b.hear(ask, NORMAL, 60.0 * minute)
        counts.append(len(pair.b._queue))
    assert counts == [1, 1, 2]


def test_a_relay_heard_twice_is_passed_on_once(pair):
    relay = Message(1500, 0, 0, -10, "K1ABC", "W9XYZ", ">", text="N0AAA HI")
    counts = []
    for now in (0.0, 30.0, 100.0):
        pair.b.hear(relay, NORMAL, now)
        counts.append(len(pair.b._queue))
    assert counts == [1, 1, 2] and pair.b._queue[0].text == "N0AAA>HI *DE* K1ABC"


def test_text_waits_while_the_other_station_is_sending(pair):
    link = pair.b.link = Link("K1ABC", NORMAL, ours=False, up=True, hz=1500)
    pair.b.write("HELLO")
    under_way = Message(1500, 0, 0, -10, "K1ABC", "W9XYZ")
    assert pair.b.next(0.0, [under_way]) is None
    assert pair.b.next(0.0, [Message(1503, 0, 0, -10)]) is None
    assert pair.b.next(15.0, [Message(2000, 0, 0, -10, "N0AAA")]).link is link


def test_every_message_says_who_sent_it(pair):
    for text in ("HB EN52", "CQ CQ CQ EN52", "K1ABC HELLO", "K1ABC SNR -10", "NET AT NOON", "PJ4/K1ABC HELLO"):
        for call in ("W9XYZ", "OE/W9XYZ"):
            pair.b.call = call
            parts = Assembler(15)
            for n, f in enumerate(pair.b.frames(Over(text, NORMAL))):
                done = parts.hear(15.0 * n, 1000, -9, *f, unpack(*f))
            assert done[0].call == call


def test_text_from_a_station_we_called_and_left_opens_no_link(pair):
    pair.b.listening = pair.a.listening = True
    pair.a.connect("W9XYZ")
    pair.run(6)
    assert pair.a.link.up
    pair.a.end(say=False)
    pair.b.send("K1ABC THE REST OF THE MENU")
    pair.run(10)
    assert pair.a.link is None and "W9XYZ: THE REST OF THE MENU" in pair.of("K1ABC", "say")


def test_a_caller_at_a_speed_we_cannot_key_is_answered_at_the_next(pair):
    pair.b.longest_s = lambda: 23.9
    pair.b.hear(Message(1500, 0, 0, -10, "K1ABC", "W9XYZ", "SNR?"), SLOW, 0.0)
    pair.b.hear(Message(1500, 0, 0, -10, "K1ABC", "W9XYZ", "GRID?"), SLOW, 60.0)
    assert pair.b.next(61.0).speed is NORMAL
    told = [line for line in pair.of("W9XYZ", "say") if "answering K1ABC at normal, not their slow" in line]
    assert len(told) == 1 and "[rig] max_key_s" in told[0]
