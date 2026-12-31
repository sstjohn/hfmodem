# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""An FT8 contact, first as an exchange of messages and then on simulated air."""
import queue
import time
from dataclasses import replace

import numpy as np
import pytest

from hfhost.waits import sleep_until
from hfmodem.harrier import station_runtime as W
from hfmodem.harrier.calls import Calls
from hfmodem.harrier.contact import Contact, addressed
from hfmodem.harrier.message import pack, unpack
from hfmodem.harrier.slot import FT8, MODES, WSPR, Heard, render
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


class Delayed(W._Receiver):
    def __init__(self, search, seconds, mode=FT8):
        super().__init__(mode, "K1ABC", search)
        self.seconds = seconds

    def __call__(self, visit, dial, samples, now, partner, correction, emit):
        def hold(item):
            emit(item)
            if isinstance(item[1], str) and "begin=" in item[1]:
                time.sleep(self.seconds)

        super().__call__(visit, dial, samples, now, partner, correction, hold)


def advance(t, at):
    air = t.air
    left = EPOCH + at - air.clock()
    assert left >= 0
    air.wait(left)
    t.step()


def wait_for(t, check):
    def ready():
        t.step()
        return check()
    assert sleep_until(ready, time.monotonic() + 10)


@pytest.mark.parametrize("delay", [2.4, 120])
def test_cq_starts_whole_with_the_decoder_busy_or_stuck(session, delay):
    b, t, said, _ = session(Partner(34))
    t.air.decoder = W.Decoder(said.append, Delayed("band", delay), Delayed("late", delay))
    with t.air.decoder as decoder:
        advance(t, 4)
        t.lines.put("cq")
        advance(t, 13.14)
        wait_for(t, lambda: any("pass=band begin=" in line for line in b.details))
        advance(t, 14.24)
        wait_for(t, lambda: any("pass=late begin=" in line for line in b.details))
        advance(t, 15.36)
        [(at, audio)] = b.audio.transmitted
        assert at == round(19.5 * RATE) and len(audio) == round(FT8.duration_s * RATE)
        assert not any(" end=" in line for line in b.details)
        assert any("due=1800000015.500000 key=1800000015.460000 sound=1800000015.500000" in line
                   for line in b.details)
    assert not decoder.process.is_alive()
    assert all(not thread.is_alive() for _, thread in decoder._jobs)


def test_a_dead_decoder_is_said_and_does_not_stop_sending(session):
    b, t, said, _ = session(Partner(34))
    with t.air.decoder as decoder:
        decoder.process.kill()
        decoder.process.join(5)
        advance(t, 4)
        t.lines.put("cq")
        advance(t, 14)
        advance(t, 15.36)
    assert sum("decoder stopped" in line for line in said) == 1
    assert [(at, len(x)) for at, x in b.audio.transmitted] == [(936000, 606720)]


@pytest.mark.parametrize("mode,dial,hz,text,listen", [
    (WSPR, 14095600, 1500, "K1ABC FN42 37", 121),
    (MODES["ohfd30"], 14085000, 2570, "K1ABC", 14),
])
def test_a_stalled_receiver_cannot_delay_a_beacon(mode, dial, hz, text, listen):
    b = Bench(band=np.zeros(listen * RATE, np.float32), dial=dial)
    try:
        air = b.on(mode, watts=5)
        air.decoder = W.Decoder(b.said.append, Delayed(mode.name, 120, mode))
        with air.decoder:
            air.wait(listen)
            air.listen()
            assert sleep_until(lambda: not air.received() and bool(b.details), time.monotonic() + 10)
            assert "begin=" in b.details[-1]
            slot = air.next_slot()
            due = air.begins(slot) + mode.start_s
            assert air.send(text, slot, hz, manual=False)
            [(at, audio)] = b.audio.transmitted
            assert at == round((due - EPOCH + 4) * RATE)
            assert len(audio) == round(mode.duration_s * RATE)
    finally:
        b.arbiter.close()


def test_partner_is_answered_in_turn_while_the_band_is_still_decoding(session):
    p = Partner(96)
    p.says("K1ABC W9XYZ -07", 2)
    p.says("K1ABC W9XYZ RR73", 4)
    b, t, said, _ = session(p)
    t.air.decoder = W.Decoder(said.append, W._Receiver(FT8, "K1ABC", "partner"),
                              Delayed("band", 3), Delayed("late", 3))
    with t.air.decoder:
        advance(t, 4)
        t.take([heard("CQ W9XYZ EN37")])
        t.lines.put("1")
        advance(t, 13.14)
        wait_for(t, lambda: any("pass=band begin=" in line for line in b.details))
        advance(t, 14.24)
        advance(t, 15.36)
        for slot, word in ((2, "R"), (4, "73")):
            at = slot * 15
            advance(t, at + 13.13)
            advance(t, at + 13.26)
            wait_for(t, lambda: t.contact.text.split()[-1].startswith(word))
            assert (t.contact.text, t.hz) in t.air._prepared
            advance(t, at + 14.24)
            advance(t, at + 15.36)
        assert not any("pass=band end" in line for line in b.details)
    assert t.logged
    assert [(at, len(x)) for at, x in b.audio.transmitted] == [
        (round((4.5 + slot * 15) * RATE), 606720) for slot in (1, 3, 5)]
    assert [h.message.split()[-1] for h in b.sent(FT8)] == ["FN42", "R" + t.contact.sent, "73"]


def test_late_partner_changes_only_the_next_turn(session):
    b, t, said, _ = session(Partner(66))
    advance(t, 4)
    t.take([heard("CQ W9XYZ EN37")])
    t.command("1")
    advance(t, 15.36)
    advance(t, 45.36)
    t.take([heard("K1ABC W9XYZ -07", 2)])
    assert any("decoded after keying" in line for line in said)
    assert t.contact.text.endswith(" R-11")
    assert [h.message.split()[-1] for h in b.sent(FT8)] == ["FN42", "FN42"]


@pytest.mark.parametrize("command", ["cq", "send CQ K1ABC FN42", "1"])
def test_only_a_new_command_can_join_a_slot_late(session, command):
    b, t, said, _ = session(Partner(36))
    t.take([heard("CQ W9XYZ EN37")])
    t.lines.put(command)
    advance(t, 16)
    assert len(b.audio.transmitted[0][1]) == round((FT8.duration_s - .9) * RATE)
    assert "started 900 ms late" in said


def test_a_computer_delay_never_cuts_a_scheduled_cq(session):
    b, t, said, _ = session(Partner(36))
    t.lines.put((EPOCH + 5, "cq"))
    advance(t, 16)
    (_, audio), = b.audio.transmitted
    assert len(audio) == round(FT8.duration_s * RATE)
    assert "the computer was busy: started 640 ms late" in said


def test_a_pause_past_the_entire_slot_opening_is_reported(session):
    b, t, said, _ = session(Partner(36))
    t.lines.put("cq")
    advance(t, 4)
    advance(t, 18)
    assert not b.audio.transmitted
    assert any("computer too late by 2540 ms" in line for line in said)


def test_partner_search_tracks_their_last_time_and_frequency(session, monkeypatch):
    from hfmodem.harrier import ft8
    searches = []

    def read(audio, rate, *, start, calls, **band):
        searches.append(((len(audio) - start) / rate, band))
        return []

    monkeypatch.setattr(ft8, "decode", read)
    b, t, said, _ = session(Partner(35))
    t.air.partner = replace(heard("CQ W9XYZ EN37"), dt_s=-.24)
    advance(t, 12.88)
    assert not searches
    advance(t, 12.90)
    advance(t, 13.14)
    advance(t, 14.24)
    assert [end for end, _ in searches] == pytest.approx([12.90, 13.14, 14.24], abs=.001)
    assert [band for _, band in searches] == [dict(low_hz=895, high_hz=906), {}, {}]
