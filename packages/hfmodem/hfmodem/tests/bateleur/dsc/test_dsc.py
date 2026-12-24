# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Maritime DSC: calls against symbol streams received off the air, the modem
through noise, fading and an inverted sideband, and what may key a radio."""
from __future__ import annotations

import threading
import time
import tomllib
from dataclasses import replace
from functools import reduce
from operator import xor

import numpy as np
import pytest
from scipy.signal import resample_poly

from hfmodem.bateleur import sim
from hfmodem.bateleur.dsc import code as C, fsk
from hfmodem.bateleur.dsc.host import DscHost, describe
from hfmodem.bateleur.dsc.modem import ASKED_KEPT, DscModem
from hfmodem.core import config
from hfmodem.core.occupied import keyed_hz

SHIP, COAST, GROUP = "366999999", "003669999", "036699999"
TEST_CALL = C.Call(C.INDIVIDUAL, SHIP, COAST, category=C.SAFETY, first=C.TEST, end=C.ACK_RQ)
ALERT = C.Call(C.DISTRESS, SHIP, category=C.DISTRESS, nature=107, position=(43.05, -87.85),
               time="0712")

# Received on 2187.5 and 8414.5 kHz and VHF channel 70, with what other decoders made of them.
OFF_AIR = {
    "120 120 53 80 10 25 50 108 0 23 71 0 0 118 126 126 126 126 126 126 126 122 114 122 122":
        "TEST SAFETY FROM 002371000 TO 538010255 IN REPLY",
    "120 120 0 22 41 2 20 108 24 13 48 0 0 118 126 126 126 126 126 126 126 117 101 117 117":
        "TEST SAFETY FROM 241348000 TO 002241022 REPLY ASKED",
    "120 120 34 18 55 0 0 100 0 23 71 0 0 109 126 4 10 10 4 39 30 122 27 122 122":
        "CALL ROUTINE FROM 002371000 TO 341855000 MODE J3E FREQUENCY 4101/4393 IN REPLY",
    "116 116 108 0 22 41 2 20 109 126 2 12 30 1 69 80 127 89 127 127":
        "CALL SAFETY FROM 002241022 TO ALL MODE J3E FREQUENCY 2123/1698",
    "102 102 4 40 3 5 8 108 0 22 75 40 0 109 126 2 18 20 2 18 20 127 49 127 127":
        "CALL SAFETY FROM 002275400 TO AREA 44 3 5 8 MODE J3E FREQUENCY 2182/2182",
    "120 120 0 25 70 0 0 108 23 20 19 71 50 109 126 55 5 85 30 1 34 117 18 117 117":
        "CALL SAFETY FROM 232019715 TO 002570000 MODE J3E POSITION 58.8833 1.5667 REPLY ASKED",
    "120 120 51 89 99 19 50 100 0 27 11 0 0 126 126 126 126 126 126 126 126 117 81 117 117":
        "CALL ROUTINE FROM 002711000 TO 518999195 REPLY ASKED",
    "112 112 25 58 5 99 70 107 4 52 60 13 7 12 52 109 127 52 127 127":
        "DISTRESS DISTRESS FROM 255805997 TO ALL NATURE UNDESIGNATED "
        "POSITION 45.4333 13.1167 TIME 1252 MODE J3E",
    "116 116 112 0 22 75 20 0 110 97 24 22 15 20 110 99 99 99 99 99 88 88 100 127 65 127 127":
        "DISTRESS ACKNOWLEDGMENT DISTRESS FROM 002275200 TO ALL DISTRESSED 972422152 "
        "NATURE OVERBOARD POSITION UNKNOWN MODE F3E/G3E",
    "116 116 112 0 22 75 30 0 112 126 126 126 126 126 107 14 81 10 4 36 1 31 100 127 82 127 127":
        "DISTRESS RELAY DISTRESS FROM 002275300 TO ALL DISTRESSED UNKNOWN NATURE UNDESIGNATED "
        "POSITION 48.1833 -4.6000 TIME 0131 MODE F3E/G3E",
}


def _chars(text):
    return [int(c) for c in text.split()]


def _air(call, *, snr=None, preset="awgn", freq_hz=0.0, seed=0, **kw):
    x = np.r_[np.zeros(3000), fsk.call_audio(call, **kw), np.zeros(3000)]
    if snr is None:
        return x
    y = sim.channel(resample_poly(x, 6, 5), snr_db=snr, preset=preset, freq_hz=freq_hz, seed=seed)
    return resample_poly(y, 5, 6)


# -- calls ---------------------------------------------------------------------------

@pytest.mark.parametrize("stream, said", OFF_AIR.items())
def test_a_call_received_off_the_air_reads_and_is_written_the_same(stream, said):
    call = C.decode(_chars(stream))
    assert call.check_ok and describe(call) == said
    assert C.encode(call) == _chars(stream)


def test_the_check_covers_every_character():
    for stream in OFF_AIR:
        dx = _chars(stream)
        for i in range(2, len(dx) - 4):
            bad = dx.copy()
            bad[i] ^= 1
            assert (got := C.decode(bad)) is None or not got.check_ok
            assert (got := C.decode(dx[:i] + [None] + dx[i + 1:])) is None or not got.check_ok


@pytest.mark.parametrize("call", [
    replace(ALERT, position=None, time=""),
    C.Call(C.ALL_SHIPS, COAST, category=C.DISTRESS, first=C.DISTRESS_ACK, distressed=SHIP,
           nature=101, position=(-33.9, 151.25), time="2359"),
    C.Call(C.AREA, COAST, (-10, -170, 20, 30), category=C.DISTRESS, first=C.DISTRESS_RELAY,
           nature=110),
    C.Call(C.INDIVIDUAL, SHIP, COAST, category=C.SAFETY, first=C.POSITION, position=(1.5, -0.25),
           time="1830", end=C.ACK_BQ),
    C.Call(C.INDIVIDUAL, SHIP, COAST, category=C.SAFETY, first=C.POSITION, end=C.ACK_BQ),
    C.Call(C.INDIVIDUAL, SHIP, COAST, category=C.CONNECTION, first=C.J3E, second=123,
           frequencies=(8291000, None), end=C.ACK_RQ),
    C.Call(C.INDIVIDUAL, SHIP, COAST, first=C.FEC, frequencies=(8291050, 8815000), end=C.ACK_BQ),
    C.Call(C.INDIVIDUAL, SHIP, COAST, first=C.ARQ, frequencies=(8291050, None), end=C.ACK_BQ),
    C.Call(C.INDIVIDUAL, COAST, SHIP, first=C.UNABLE, second=102, end=C.ACK_BQ),
    C.Call(C.GROUP, COAST, GROUP, first=C.J3E, frequencies=(12353000, None)),
])
def test_every_kind_reads_as_it_was_written(call):
    assert C.decode(C.encode(call)) == call


def _read(message, fmt=120, first=109, end=117, category=100):
    dx = [fmt, fmt, *C.mmsi_chars(SHIP), category, *C.mmsi_chars(COAST), first, 126, *message, end]
    return C.decode(dx + [reduce(xor, dx[1:]), end, end])


def test_frequencies_only_ever_received():
    assert _read([40, 82, 91, 25, 126, 126, 126]).frequencies == (8291250, None)
    assert _read([30, 8, 21, 90, 0, 16]).frequencies == ("channel 821", "VHF 16")


def test_an_answer_gives_a_position_then_its_time():
    call = C.Call(C.INDIVIDUAL, SHIP, COAST, category=C.SAFETY, first=C.POSITION, end=C.ACK_BQ,
                  position=(43.05, -87.85), time="1252")
    assert C.encode(call)[14:-4] == [126, 14, 30, 30, 87, 51, 126, 12, 52]
    assert C.encode(replace(call, position=None, time=""))[14:-4] == [126] * 9
    assert describe(replace(call, position=None, time="")).endswith("POSITION NOT GIVEN IN REPLY")
    short = _read([14, 30, 30, 87, 51, 126], first=121, end=122, category=108)
    assert short.check_ok and short.position == pytest.approx((43.05, -87.85)) and not short.time


@pytest.mark.parametrize("before, frequencies, position", [
    ([8, 29, 10], (8291000, None), None), ([8, 29, 10, 8, 81, 50], (8291000, 8815000), None),
    ([40, 82, 91, 25, 126, 126, 126, 126], (8291250, None), None), ([126] * 6, (None, None), None),
    ([55, 5, 85, 30, 1, 34], (None, None), (58 + 53 / 60, 1 + 34 / 60)),
])
def test_a_telephone_number_after_any_message(before, frequencies, position):
    for sent, number in (([105, 0, 1, 23, 45], "0012345"), ([106, 0, 12, 34, 56], "00123456")):
        call = _read(before + sent, 123)
        assert call.check_ok and call.number == number and call.frequencies == frequencies
        assert call.position == (position and pytest.approx(position))


def test_the_length_of_a_finished_call_is_not_a_frequency():
    call = _read([0, 12, 30, 106, 12, 34], 123, first=C.END_OF_CALL, end=122)
    assert call.check_ok and call.number == "1234" and call.frequencies == (None, None)


def test_a_distress_or_all_ships_call_needs_its_format_twice():
    for call, enough in ((ALERT, False), (TEST_CALL, True),
                         (C.Call(C.ALL_SHIPS, COAST, category=C.SAFETY), False)):
        dx = C.encode(call)
        for i in (0, 1):
            for lost in (None, 37):
                assert (C.decode(dx[:i] + [lost] + dx[i + 1:]) == call) == enough


def test_a_station_that_acknowledges_itself_is_cancelling():
    cancel = replace(ALERT, format=C.ALL_SHIPS, first=C.DISTRESS_ACK, distressed=SHIP)
    assert describe(cancel).startswith(f"DISTRESS CANCEL DISTRESS FROM {SHIP} TO ALL")
    assert replace(cancel, frm=COAST).kind == "distress acknowledgment"


@pytest.mark.parametrize("fields", [
    dict(to="12345678"), dict(to="٣" * 9), dict(frequencies=(8291050, None)),
    dict(frequencies=(31e6, None)), dict(position=(91, 0)), dict(format=C.AUTOMATIC),
    dict(format=C.AREA, to=(44.5, 3, 5, 8)), dict(end=0),
])
def test_what_cannot_be_sent_is_refused(fields):
    with pytest.raises(ValueError):
        C.encode(replace(TEST_CALL, **fields))


@pytest.mark.parametrize("area, digits", [
    ((-11, 12, 3, 5), "2110120305"), ((-10, 10, 10, 10), "2100101010"),
    ((10, -20, 20, 30), "1100202030"),
])
def test_an_area_is_its_corner_and_two_sides(area, digits):
    chars = C.encode(C.Call(C.AREA, COAST, area, category=C.SAFETY))[2:7]
    assert "".join(f"{c:02d}" for c in chars) == digits


def test_an_area_runs_south_and_east_of_its_corner():
    assert C.covers((44, 3, 5, 8), (42, 5)) and not C.covers((44, 3, 5, 8), (45, 5))
    assert C.covers((10, 175, 20, 10), (0, -178)) and not C.covers((10, 175, 20, 10), (0, 170))


# -- the modem -----------------------------------------------------------------------

def test_the_air_layout():
    dx = C.encode(TEST_CALL)
    air = C.air_chars(dx)
    assert air[:16] == [125, 111, 125, 110, 125, 109, 125, 108, 125, 107, 125, 106,
                        120, 105, 120, 104]
    assert air[12::2] == dx and air[17::2] == dx[:-2]


def test_the_higher_tone_is_a_zero():
    x = fsk.modulate([], dots=2)
    for bit, hz in ((0, 1785), (1, 1615)):
        spectrum = np.abs(np.fft.rfft(x[bit * fsk.SPB:(bit + 1) * fsk.SPB], fsk.FS))
        assert abs(np.argmax(spectrum) - hz) <= 10


def test_the_dot_pattern_is_short_to_a_coast_station_and_in_an_answer():
    to_ship = replace(TEST_CALL, frm=COAST, to=SHIP)
    ack = replace(ALERT, format=C.ALL_SHIPS, first=C.DISTRESS_ACK, distressed=SHIP)
    relay = replace(ack, first=C.DISTRESS_RELAY)
    connect = replace(TEST_CALL, category=C.CONNECTION, first=C.J3E)
    short = [TEST_CALL, replace(to_ship, end=C.ACK_BQ),
             replace(relay, format=C.INDIVIDUAL, to=COAST, end=C.ACK_RQ),
             replace(relay, format=C.INDIVIDUAL, to=SHIP, end=C.ACK_BQ)]
    long = [ALERT, to_ship, ack, replace(relay, format=C.AREA, to=(44, 3, 5, 8)),
            replace(relay, end=C.ACK_BQ), connect, replace(connect, end=C.ACK_BQ),
            C.Call(C.GROUP, COAST, GROUP)]
    assert {fsk.dots_for(c) for c in short} == {20} and {fsk.dots_for(c) for c in long} == {200}


def test_a_finer_position_after_an_alert_disturbs_nothing():
    dx, finer = C.encode(ALERT), [100, 51, 32, 91, 34, 127, 113, 127, 127]
    rx = [*C.PHASE_RX, *dx[:-2], 126, 126, *finer[:-2]]
    air = [c for pair in zip([125] * 6 + dx + finer, rx) for c in pair]
    x = np.r_[fsk.modulate(air, dots=200), fsk.call_audio(TEST_CALL), np.zeros(3000)]
    assert [h.call for h in fsk.receive(x)] == [ALERT, TEST_CALL]


@pytest.mark.parametrize("size", [777, 8000, 200000])
def test_calls_back_to_back_in_any_chunks(size):
    x = np.r_[_air(TEST_CALL), fsk.call_audio(ALERT), fsk.call_audio(ALERT)]
    r, got = fsk.Receiver(), []
    for i in range(0, x.size, size):
        got += r.push(x[i:i + size])
    assert [h.call for h in got + r.flush()] == [TEST_CALL, ALERT, ALERT]


@pytest.mark.parametrize("cut", [0.3, 0.9])
def test_a_receiver_that_arrives_during_the_phasing(cut):
    x = fsk.call_audio(TEST_CALL)
    assert [h.call for h in fsk.receive(x[int((0.2 + cut) * fsk.FS):])] == [TEST_CALL]


def test_an_inverted_sideband_is_read_and_said():
    heard, = fsk.receive(_air(TEST_CALL, invert=True))
    assert heard.inverted and heard.call == TEST_CALL


def test_a_centre_the_dial_puts_elsewhere():
    x = fsk.modulate(C.air_chars(C.encode(TEST_CALL)), centre_hz=530.0)
    heard, = fsk.receive(x, 500.0)
    assert heard.call == TEST_CALL and heard.freq_hz in (20, 40)


def test_a_check_equal_to_the_end_character():
    call = replace(TEST_CALL, to="009100000")
    sent = next(c for n in range(1000)
                if C.encode(c := replace(call, to=f"0091{n:05d}"))[-3] == C.ACK_RQ)
    assert [h.call for h in fsk.receive(_air(sent))] == [sent]


@pytest.mark.parametrize("preset, snr, least", [("awgn", -5.0, 9), ("poor", 10.0, 9)])
def test_through_a_channel(preset, snr, least):
    heard = [h.call for s in range(10)
             for h in fsk.receive(_air(TEST_CALL, snr=snr, preset=preset, freq_hz=35.0, seed=s))]
    assert heard.count(TEST_CALL) >= least
    assert not [c for c in heard if c.check_ok and c != TEST_CALL]


def test_noise_alone_makes_no_call():
    assert not fsk.receive(np.random.default_rng(1).normal(0, 0.3, fsk.FS * 120))


def test_an_alert_cut_short_is_still_told():
    x = fsk.call_audio(ALERT)
    x[-int(0.75 * fsk.FS):] = 0
    noise = np.random.default_rng(2).normal(0, 0.05, x.size + 5 * fsk.FS)
    noise[:x.size] += x
    heard, = fsk.receive(noise)
    assert heard.call.format == C.DISTRESS and heard.call.frm == SHIP


# -- on a station --------------------------------------------------------------------

class _Air:
    """What each modem put on the air, and nobody's radio."""

    def __init__(self):
        self.sent = []

    def __call__(self, audio, rate):
        self.sent.append(audio)
        return 0

    def calls(self):
        out = [h.call for x in self.sent for h in fsk.receive(np.r_[x, np.zeros(4000)])]
        self.sent.clear()
        return out


def _station(identities=SHIP, **kw):
    air = _Air()
    modem = DscModem(identities, send=air, card_rate=8000, **kw)
    host = DscHost(modem, port=0)
    host._on_modem = lambda fn: fn()
    return modem, host, air


def _hear(modem, *calls):
    for call in calls:
        x = np.r_[np.zeros(4000), fsk.call_audio(call), np.zeros(8000)]
        for i in range(0, x.size, 4000):
            modem._audio(10_000 + i, x[i:i + 4000])


def test_the_host_sends_each_ordinary_call():
    modem, host, air = _station()
    for line, said in {
        f"test {COAST}": f"TEST SAFETY FROM {SHIP} TO {COAST} REPLY ASKED",
        f"posreq {COAST}": f"POSITION SAFETY FROM {SHIP} TO {COAST} REPLY ASKED",
        f"call {COAST} routine 8291 8815": f"CALL ROUTINE FROM {SHIP} TO {COAST} MODE J3E "
                                           "FREQUENCY 8291/8815 REPLY ASKED",
        f"group {GROUP} 6224": f"CALL ROUTINE FROM {SHIP} TO {GROUP} MODE J3E "
                                       "FREQUENCY 6224/-",
        "area 47 -88 6 3 safety 4125": f"CALL SAFETY FROM {SHIP} TO AREA 47 -88 6 3 MODE J3E "
                                       "FREQUENCY 4125/-",
    }.items():
        assert host.command(line).startswith("OK"), line
        assert [describe(c) for c in air.calls()] == [said]
        assert host.log[-1] == f"SENT {said}"
    for bad in ("", "TEST", "TEST 1234", f"CALL {COAST} DISTRESS 8291", "ALLSHIPS SAFETY 4125",
                f"CALL {COAST} ROUTINE 8291.05", "POSITION 95 0", f"ACK {COAST}",
                "CALL 366123456 ROUTINE", f"CALL {GROUP} ROUTINE 6224", "GROUP 366123456 6224",
                "AREA 47 -88 6 3 ROUTINE 4125"):
        assert host.command(bad).startswith("ERR"), bad
    for fmt, to, category in ((C.ALL_SHIPS, "", C.SAFETY), (C.GROUP, GROUP, C.SAFETY),
                              (C.AREA, (47, -88, 6, 3), C.ROUTINE)):
        with pytest.raises(ValueError):
            modem.call(fmt, to, category=category, first=C.J3E, frequencies=(4125000, None))
    assert not air.sent


def test_calls_for_the_station_are_told_from_others():
    modem, host, _ = _station([SHIP, GROUP])
    host.command("POSITION 43.05 -87.85 0712")
    _hear(modem, replace(TEST_CALL, frm=COAST, to=SHIP), replace(TEST_CALL, frm=COAST, to=COAST),
          C.Call(C.GROUP, COAST, GROUP), C.Call(C.GROUP, COAST, "036688888"),
          C.Call(C.AREA, COAST, (47, -88, 6, 3)), C.Call(C.AREA, COAST, (47, -80, 6, 3)), ALERT)
    assert [line.endswith("MINE") for line in host.log] == [True, False, True, False, True, False,
                                                            True]


def test_a_call_that_asks_is_answered_by_hand():
    modem, host, air = _station()
    asked = C.Call(C.INDIVIDUAL, COAST, SHIP, first=C.J3E, frequencies=(8291000, 8815000),
                   end=C.ACK_RQ)
    _hear(modem, asked)
    assert not air.sent
    assert host.command(f"ACK {COAST}") == "OK ACK"
    assert air.calls() == [replace(asked, frm=SHIP, to=COAST, end=C.ACK_BQ)]
    assert host.command(f"ACK {COAST}").startswith("ERR")
    _hear(modem, asked)
    assert host.command(f"UNABLE {COAST} BUSY") == "OK UNABLE"
    assert (air.calls()[0].first, C.SECOND[102]) == (C.UNABLE, "busy")
    where = replace(asked, category=C.SAFETY, first=C.POSITION, frequencies=(None, None))
    _hear(modem, where)
    assert host.command(f"ACK {COAST}") == "ERR no position set"
    host.command("POSITION 43.05 -87.85 0712")
    assert host.command(f"ACK {COAST}") == "OK ACK"
    got, = air.calls()
    assert (got.position, got.time) == (pytest.approx((43.05, -87.85)), "0712")
    _hear(modem, where)
    assert host.command(f"UNABLE {COAST} BUSY") == "OK UNABLE"
    got, = air.calls()
    assert (got.first, got.second, got.position, got.time) == (C.POSITION, C.NONE, None, "")


@pytest.mark.parametrize("asked, khz, sent", [
    (dict(first=C.DUPLEX, frequencies=(8291000, None)), "",
     dict(first=C.SIMPLEX, frequencies=(8291000, None))),
    (dict(category=C.CONNECTION, first=C.J3E, second=124, frequencies=(8291000, None)), "",
     dict(category=C.CONNECTION, first=C.J3E, frequencies=(8291000, None))),
    (dict(first=C.FEC, frequencies=(8291050, 8815000)), "",
     dict(first=C.FEC, frequencies=(8291050, 8815000))),
    (dict(first=C.J3E, position=(1.5, 2.0)), "8294 8297",
     dict(first=C.J3E, frequencies=(8294000, 8297000))),
    (dict(first=103), "", dict(first=103)),
])
def test_what_an_answer_carries(asked, khz, sent):
    modem, host, air = _station()
    asked = C.Call(C.INDIVIDUAL, COAST, SHIP, end=C.ACK_RQ, **asked)
    modem._called(asked)
    if khz:
        assert "names no frequency" in host.command(f"ACK {COAST}")
    assert host.command(f"ACK {COAST} {khz}") == "OK ACK"
    assert air.calls() == [C.Call(C.INDIVIDUAL, SHIP, COAST, end=C.ACK_BQ, **sent)]


def test_a_channel_number_is_not_sent_back():
    modem, host, air = _station()
    asked = C.Call(C.INDIVIDUAL, COAST, SHIP, first=C.J3E, frequencies=("channel 821", None),
                   end=C.ACK_RQ)
    modem._called(asked)
    assert host.command(f"ACK {COAST}").startswith("ERR a frequency")
    assert host.command(f"UNABLE {COAST} CHANNEL-UNUSABLE") == "OK UNABLE"
    assert air.calls()[0].frequencies == (None, None)


def test_a_call_with_an_unassigned_code_waits_for_no_answer():
    modem, _, _ = _station()
    for fields in (dict(first=117), dict(first=C.J3E, second=114)):
        modem._called(C.Call(C.INDIVIDUAL, COAST, SHIP, end=C.ACK_RQ, **fields))
    assert not modem.asked


def test_only_the_latest_callers_wait_for_an_answer():
    modem, _, _ = _station()
    callers = [f"0036{n:05d}" for n in range(ASKED_KEPT + 1)]
    for frm in (*callers[:-1], callers[0], callers[-1]):
        modem._called(replace(TEST_CALL, frm=frm, to=SHIP))
    assert list(modem.asked) == [*callers[2:-1], callers[0], callers[-1]]


def test_a_test_call_naming_a_channel_is_answered():
    modem, _, air = _station(acknowledge=True)
    modem._called(replace(TEST_CALL, frm=COAST, to=SHIP, frequencies=("channel 821", None)))
    assert air.calls() == [replace(TEST_CALL, end=C.ACK_BQ)]


def test_an_old_position_is_forgotten(monkeypatch):
    modem, host, _ = _station()
    host.command("POSITION 43.05 -87.85 0712")
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + 23.4 * 3600)
    assert modem.position
    monkeypatch.setattr(time, "monotonic", lambda: now + 23.6 * 3600)
    assert modem._fix() == (None, "") and "POSITION UNKNOWN" in host.command("STATUS")


# -- what may key a radio ------------------------------------------------------------

def _everything(to=SHIP):
    for fmt in (C.DISTRESS, C.INDIVIDUAL, C.ALL_SHIPS, C.GROUP):
        for category in C.CATEGORIES:
            for first in (C.DISTRESS_ACK, C.DISTRESS_RELAY, C.TEST, C.POSITION, C.J3E):
                for end in C.ENDS:
                    yield C.Call(fmt, COAST, {C.INDIVIDUAL: to, C.GROUP: GROUP}.get(fmt, ""),
                                 category=category, first=first, nature=107, distressed=SHIP,
                                 end=end)


def test_only_a_test_call_to_this_station_is_answered_by_itself():
    modem, _, air = _station([SHIP, GROUP], acknowledge=True, emergency=True)
    answered = [c for c in _everything() if not modem._called(c) and air.calls()]
    assert {(c.format, c.first, c.end) for c in answered} == {(C.INDIVIDUAL, C.TEST, C.ACK_RQ)}
    assert {c.category for c in answered} == {C.ROUTINE, C.SAFETY}
    _hear(modem, replace(TEST_CALL, frm=COAST, to=SHIP))
    assert [c.distress for c in air.calls()] == [False]
    _hear(modem, ALERT, replace(TEST_CALL, frm=COAST, to=COAST))
    assert not air.sent


@pytest.mark.parametrize("emergency", [False, True])
def test_no_ordinary_way_sends_a_distress_call(emergency):
    modem, _, air = _station(emergency=emergency)
    for call in _everything():
        if call.distress:
            fields = dict(category=call.category, first=call.first, nature=call.nature,
                          distressed=call.distressed, end=call.end)
            with pytest.raises(ValueError, match="distress"):
                modem.call(call.format, call.to, **fields)
            with pytest.raises(ValueError, match="distress"):
                modem.answer(call)
    assert not air.sent


def test_without_the_setting_nothing_arms_an_alert_or_sends_an_urgency_call():
    modem, host, air = _station()
    assert host.command(f"ARM {SHIP}") == "ERR distress alerts are disabled in station config"
    assert host.command("DISTRESS 0000 SINKING").startswith("ERR")
    assert "disabled" in host.command("AREA 47 -88 6 3 URGENCY 4125")
    modem._armed = ("0000", time.monotonic() + 9)
    assert host.command("DISTRESS 0000 SINKING").startswith("ERR")
    assert not air.sent


def _arm(host):
    word = host.command(f"ARM {SHIP}").split()
    assert word[:2] == ["OK", "ARM"]
    return word[2]


def test_an_alert_needs_a_fresh_code_and_spends_it():
    modem, host, air = _station(emergency=True)
    posted = []
    modem.post = posted.append
    assert host.command("ARM").startswith("ERR") and host.command(f"ARM {COAST}").startswith("ERR")
    code = _arm(host)
    wrong = f"{(int(code) + 1) % 10000:04d}"
    assert host.command(f"DISTRESS {wrong} SINKING").startswith("ERR")
    assert host.command(f"DISTRESS {code} SINKING").startswith("ERR"), "a wrong code disarms"
    code = _arm(host)
    modem._armed = (code, time.monotonic() - 1)
    assert host.command(f"DISTRESS {code} SINKING").startswith("ERR")
    code = _arm(host)
    assert host.command("CANCEL") == "OK CANCEL"
    assert host.command(f"DISTRESS {code} SINKING").startswith("ERR")
    assert not posted and not air.sent
    code = _arm(host)
    assert host.command(f"DISTRESS {code} SINKING") == "OK DISTRESS"
    assert host.command(f"DISTRESS {code} SINKING").startswith("ERR")
    assert len(posted) == 1


def _live(**kw):
    modem, host, air = _station(emergency=True, **kw)
    modem._running = True
    modem.post = lambda fn: fn()
    return modem, host, air


@pytest.mark.parametrize("max_key_s, keyed", [(36.0, [5]), (24.0, [3, 2]), (5.0, [1] * 5)])
def test_an_alert_is_five_calls_with_no_break_the_station_can_avoid(max_key_s, keyed):
    _, host, air = _live(max_key_s=max_key_s)
    host.command("POSITION 43.05 -87.85 0712")
    host.command(f"DISTRESS {_arm(host)} UNDESIGNATED")
    assert [x.size / fsk.FS for x in air.sent] == pytest.approx([7.2 * n for n in keyed])
    assert air.calls() == [ALERT] * 5


def test_only_an_alert_that_was_sent_is_cancelled_on_the_air():
    modem, host, air = _live()
    assert host.command("CANCEL ALERT") == "ERR no alert was sent from here"
    modem._send_audio = lambda *a: "transmit is off"
    host.command(f"DISTRESS {_arm(host)} UNDESIGNATED")
    modem._send_audio = air
    assert host.command("CANCEL ALERT").startswith("ERR") and not air.sent
    host.command("POSITION 43.05 -87.85 0712")
    host.command(f"DISTRESS {_arm(host)} UNDESIGNATED")
    air.sent.clear()
    host.command("POSITION 10 10 0900")
    for _ in range(2):
        assert host.command("CANCEL ALERT") == "OK CANCEL ALERT"
        assert air.calls() == [replace(ALERT, format=C.ALL_SHIPS, first=C.DISTRESS_ACK,
                                       distressed=SHIP)]


def test_an_alert_stops_when_cancelled_or_refused():
    modem, host, air = _live(max_key_s=7.5)
    host.command("POSITION 43.05 -87.85 0712")
    host.command(f"DISTRESS {_arm(host)} UNDESIGNATED")
    assert air.calls() == [ALERT] * 5

    def cancel_after_one(audio, rate):
        host.command("CANCEL")
        return air(audio, rate)
    modem._send_audio = cancel_after_one
    host.command(f"DISTRESS {_arm(host)} UNDESIGNATED")
    assert len(air.calls()) == 1
    modem._send_audio = lambda *a: "transmit is off"
    host.command(f"DISTRESS {_arm(host)} UNDESIGNATED")
    assert host.log[-1] == "SEND FAILED transmission refused: transmit is off"
    assert not air.sent


@pytest.mark.parametrize("cancel, sends, keyed, reply", [
    ("CANCEL", [1], ["fire", "flooding", "flooding"], "OK CANCEL ALERT"),
    ("CANCEL ALERT", [1], ["fire", "cancel fire", "flooding", "flooding"], "OK CANCEL ALERT"),
    (None, ["busy", 1], ["flooding", "flooding"], "OK CANCEL ALERT"),
    (None, ["busy", "busy"], [], "ERR no alert was sent from here"),
])
def test_an_alert_given_while_another_is_keyed_is_its_own(cancel, sends, keyed, reply):
    begun, release, results = threading.Event(), threading.Event(), iter(sends)

    def send(audio, rate):
        begun.set()
        assert release.wait(5)
        return next(results, 1)
    modem, host, _ = _station(emergency=True, max_key_s=29.0)
    modem._send_audio = send
    sent = []

    def event(ev):
        if ev.kind == "SENT":
            cancels = "cancel " * (ev.call.format == C.ALL_SHIPS)
            sent.append(cancels + C.NATURES[ev.call.nature])
    modem.observer.event = event

    def idle():
        done = threading.Event()
        modem.post(done.set)
        assert done.wait(5)
    modem.start()
    try:
        assert host.command(f"DISTRESS {_arm(host)} FIRE") == "OK DISTRESS"
        assert begun.wait(5)
        if cancel:
            assert host.command(cancel) == f"OK {cancel}"
        assert host.command(f"DISTRESS {_arm(host)} FLOODING") == "OK DISTRESS"
        release.set()
        idle()
        assert sent == keyed
        assert host.command("CANCEL ALERT") == reply
        idle()
        assert sent == keyed + ["cancel flooding"] * reply.startswith("OK")
    finally:
        release.set()
        assert modem.stop()


def test_the_station_builds_it_and_checks_its_config():
    from hfmodem.station.link import DscLink
    from hfmodem.tests.core.test_link import _repo
    base = tomllib.loads((_repo() / "examples" / "station.toml").read_text())
    example = base["protocols"]["dsc"]
    assert not (example["enabled"] or example["emergency"] or example["acknowledge"]
                or example["addresses"])
    def parse(**kw):
        return config.parse(dict(base, protocols={"dsc": dict(example, enabled=True, **kw)}))
    cfg = parse(addresses=[SHIP, GROUP])
    for bad in ([], ["1234"], [SHIP, SHIP], [SHIP, COAST]):
        with pytest.raises(config.ConfigError, match="addresses"):
            parse(addresses=bad)

    class _St:
        rig = audio = arbiter = None
    st = _St()
    st.cfg = cfg
    modem = DscLink(st).modem
    assert (modem.mmsi, modem.groups, modem.emergency) == (SHIP, [GROUP], False)
    lo, hi = keyed_hz("dsc")
    assert lo < 1615 and hi > 1785
