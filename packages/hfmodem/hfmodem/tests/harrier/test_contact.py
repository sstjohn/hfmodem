# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""An FT8 contact, first as an exchange of messages and then on simulated air."""
import queue

import numpy as np
import pytest

from hfmodem.harrier import station_runtime as W
from hfmodem.harrier.calls import Calls
from hfmodem.harrier.contact import Contact, addressed
from hfmodem.harrier.message import pack, unpack
from hfmodem.harrier.slot import FT8, Heard, render
from hfmodem.harrier.slot import pack as packed
from hfmodem.harrier.terminal import Terminal, clear_hz
from hfmodem.station.qsolog import QsoLog, read_adif
from hfmodem.tests.harrier.channel import add, noise
from hfmodem.tests.harrier.test_station_runtime import EPOCH, RATE, Bench

ALL = Calls()
for _call in ("K1ABC", "W9XYZ", "PJ4/K1ABC", "G4AAA"):
    ALL.learn(_call)


def heard(text, slot=0, snr=-11.4, hz=900.0):
    m = unpack(pack(text), ALL)
    return Heard("ft8", EPOCH + 15 * slot, m.text, 0, m.call, m.to, m.grid, snr, hz, 0.1)


@pytest.mark.parametrize("us,them", [("K1ABC", "W9XYZ"), ("PJ4/K1ABC", "W9XYZ"), ("K1ABC", "PJ4/K1ABC")])
def test_two_stations_finish_a_contact(us, them):
    caller = Contact.with_(heard(f"CQ {them}"), us, "FN42", 15)
    answer = heard(caller.text, 1, snr=3)
    other = Contact.with_(answer, them, "EN37", 15)
    sides, texts = [caller, other], [caller.text]
    caller.went()
    for n in range(6):
        speaker, listener = (other, caller) if n % 2 == 0 else (caller, other)
        if not speaker.text:
            break
        texts.append(speaker.text)
        assert listener.hear(heard(speaker.text, n + 2))
        speaker.went()
    assert all(c.made and not c.text for c in sides)
    assert [t.split()[-1] for t in texts][-4:] == ["+03", "R-11", "RR73", "73"]
    assert (caller.sent, caller.received) == ("-11", "+03") == (other.received, other.sent)


def test_short_calls_do_not_make_an_exchange_of_free_text():
    assert addressed("K1A/M", "W1B", "-05") == "W1B <K1A/M> -05"


def test_a_repeated_report_is_answered_again():
    c = Contact.with_(heard("K1ABC W9XYZ EN37"), "K1ABC", "FN42", 15)
    c.went()
    c.hear(heard("K1ABC W9XYZ R-05"))
    c.went()
    assert c.made and not c.text
    c.hear(heard("K1ABC W9XYZ R-05"))
    assert c.text == "W9XYZ K1ABC RR73"


def test_a_message_for_somebody_else_is_not_an_answer():
    c = Contact.with_(heard("CQ W9XYZ EN37"), "K1ABC", "FN42", 15)
    assert not c.hear(heard("G4AAA W9XYZ -05")) and c.busy(heard("G4AAA W9XYZ -05"))
    assert not c.busy(heard("G4AAA W9XYZ RR73")) and not c.busy(heard("CQ W9XYZ EN37"))
    assert c.text == "W9XYZ K1ABC FN42"


def test_the_widest_space_is_where_we_send():
    assert 1400 <= clear_hz([500, 700, 900, 2000, 2200, 2450]) <= 1500


class Partner:
    """A station that answers by our transmissions, heard on the bench's own band."""

    def __init__(self, seconds):
        self.band = 0.05 * noise(np.random.default_rng(9), seconds, RATE)

    def says(self, text, slot, hz=900):
        add(self.band, 0.05 * render(FT8, packed(FT8, text), hz, RATE).audio, 4 + 15 * slot + 0.6, 0, RATE)


@pytest.fixture
def session(tmp_path):
    made = []

    def make(partner, us="K1ABC"):
        b = Bench(band=partner.band, call=us)
        air, lines, said = b.on(FT8), queue.Queue(), b.said
        b.stop_transmit = lambda: b.arbiter.stop(None)
        t = Terminal(air, QsoLog(tmp_path / "log.adi", us, grid="FN42"), lines, grid="FN42", spell=W.spell,
                     cq=W.cq(us, "FN42"), hz=1500, say=said.append)
        made.append(b)

        def until(slot):
            while b.clock() < EPOCH + 15 * slot:
                t.step()
                air.wait(0.1)
        return b, t, said, until
    yield make
    for b in made:
        b.arbiter.close()


def test_a_contact_the_operator_picks_runs_to_its_log_and_nothing_follows(session, tmp_path):
    p = Partner(140)
    for slot, text in ((0, "CQ W9XYZ EN37"), (2, "K1ABC W9XYZ -07"), (4, "K1ABC W9XYZ RR73"),
                       (6, "CQ W9XYZ EN37")):
        p.says(text, slot)
    b, t, said, until = session(p)
    until(1)
    assert b.arbiter.sent == 0 and any("CQ W9XYZ EN37" in line and line.endswith("[1]") for line in said)
    t.lines.put("1")
    until(8.5)
    assert [h.message.rsplit(" ", 1)[0] for h in b.sent(FT8)] == ["W9XYZ K1ABC"] * 3
    words = [h.message.split()[-1] for h in b.sent(FT8)]
    assert words[0] == "FN42" and words[1].startswith("R") and words[2] == "73"
    assert [h.slot - EPOCH for h in b.sent(FT8)] == [15, 45, 75]
    assert sum(line.startswith("08:") for line in said) == 4
    [q] = read_adif((tmp_path / "log.adi").read_text())
    assert (q["CALL"], q["GRIDSQUARE"], q["RST_RCVD"], q["MODE"]) == ("W9XYZ", "EN37", "-07", "FT8")
    assert q["TIME_ON"] == "080015"
    assert q["FREQ"] == "14.075500" and q["RST_SENT"] == words[1][1:]


def test_a_cq_stops_for_an_answer_and_leaves_it_to_the_operator(session):
    p = Partner(80)
    p.says("K1ABC W9XYZ EN37", 1)
    b, t, said, until = session(p)
    t.lines.put("cq 3")
    until(4.5)
    assert [h.message for h in b.sent(FT8)] == ["CQ K1ABC FN42"]
    assert "W9XYZ answers; type 1 to work them" in said


def test_a_station_that_never_answers_is_left_and_stop_keeps_us_off(session):
    p = Partner(4 + 15 * 13)
    p.says("CQ W9XYZ EN37", 0)
    b, t, said, until = session(p)
    until(1)
    t.lines.put("w9xyz")
    until(12.5)
    assert len(b.audio.transmitted) == 5 and any("no answer from W9XYZ" in line for line in said)
    t.lines.put("cq")
    t.air.halt()
    until(13)
    assert len(b.audio.transmitted) == 5 and not t.cqs


def test_what_cannot_be_done_is_said(session):
    b, t, said, until = session(Partner(6))
    for line in ("7", "nonsense", "send this will never fit a message", "log", "offset 9", "cq x"):
        said.clear()
        t.lines.put(line)
        t.step()
        assert len(said) == 1, line


def test_a_call_sent_as_a_hash_is_known_for_ours(session, tmp_path):
    p = Partner(110)
    for slot, text in ((0, "CQ W9XYZ EN37"), (2, "<PJ4/K1ABC> W9XYZ -07"), (4, "<PJ4/K1ABC> W9XYZ RR73")):
        p.says(text, slot)
    b, t, said, until = session(p, us="PJ4/K1ABC")
    until(1)
    t.lines.put("1")
    until(6.5)
    assert len(b.audio.transmitted) == 3
    [q] = read_adif((tmp_path / "log.adi").read_text())
    assert q["CALL"] == "W9XYZ" and q["RST_RCVD"] == "-07"


def test_two_calls_with_no_message_for_a_report_are_refused_at_once(session):
    p = Partner(50)
    p.says("CQ YW18FIFA", 0)
    b, t, said, until = session(p, us="PJ4/K1ABC")
    until(1)
    t.lines.put("1")
    until(3)
    assert any("no message to give YW18FIFA a report" in line for line in said)
    assert t.contact is None and not b.audio.transmitted


def test_a_station_that_repeats_its_report_draws_five_answers(session):
    p = Partner(4 + 15 * 15)
    p.says("CQ W9XYZ EN37", 0)
    for slot in range(2, 15, 2):
        p.says("K1ABC W9XYZ -07", slot)
    b, t, said, until = session(p)
    until(1)
    t.lines.put("1")
    until(15)
    assert [h.message.split()[-1][0] for h in b.sent(FT8)] == ["F"] + ["R"] * 5
    assert sum("no answer from W9XYZ" in line for line in said) == 1


def test_waiting_for_a_busy_station_ends(session):
    p = Partner(4 + 15 * 22)
    p.says("CQ W9XYZ EN37", 0)
    p.says("G4AAA W9XYZ -05", 2)
    p.says("G4AAA W9XYZ RR73", 20)
    b, t, said, until = session(p)
    until(1)
    t.lines.put("1")
    until(22)
    assert len(b.audio.transmitted) == 1
    assert "W9XYZ is still working somebody else; stopped" in said
