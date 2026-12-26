# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.harrier import js8, js8_words, ldpc
from hfmodem.harrier.js8_message import (DENSE, FIRST, LAST, Assembler, Frame, Impossible, check, pack,
                                         split, unpack)
from hfmodem.tests.harrier import channel

RATE = 12000


@pytest.fixture(autouse=True)
def letters_only(monkeypatch):
    """The words a station has before it fetches the list."""
    words = js8_words.Words(js8_words.LETTERS)
    monkeypatch.setattr(js8_words, "words", lambda: words)


def slot(rng, speed, *signals, spread_hz=0.0):
    signal = speed.signal
    out = channel.noise(rng, signal.slot_s, RATE)
    for frame, hz, dt, snr in signals:
        x = js8.waveform(speed, *frame, hz, RATE)
        if spread_hz:
            x = channel.faded(rng, x, RATE, spread_hz, 0.001)
        channel.add(out, x, signal.start_s + dt, snr, RATE)
    return out


def said(text, call="K1ABC", grid="FN42", **kw):
    """What a listener puts together from every frame of a line."""
    parts, out = Assembler(15), []
    for n, (payload, flags) in enumerate(pack(text, call, grid, **kw)):
        out += parts.hear(15.0 * n, 1000, -10, payload, flags, unpack(payload, flags))
    [message] = out
    assert message.whole
    return str(message)


@pytest.mark.parametrize("speed", js8.SPEEDS.values(), ids=js8.SPEEDS)
def test_a_frame_is_three_sync_arrays_parity_then_message(speed):
    tones = js8.symbols(speed, 0x123456789ABCDEF012, FIRST)
    for start, array in zip((0, 36, 72), speed.signal.costas):
        np.testing.assert_array_equal(tones[start:start + 7], array)
    bits = (np.concatenate([tones[43:72], tones[7:36]])[:, None] >> [2, 1, 0] & 1).reshape(1, 174)
    assert ldpc.JS8.valid(bits.astype(np.uint8)).all()
    assert int("".join(map(str, bits[0, :75])), 2) == 0x123456789ABCDEF012 << 3 | FIRST


@pytest.mark.parametrize("payload,flags,frame", [
    (0x7EF653F3EE102E9D12, 3, Frame("N5RML", "K0EIA", "HEARTBEAT SNR", -13)),
    (0x7BA0B1DFEE102E9D1C, 3, Frame("WP4OH", "K0EIA", "HEARTBEAT SNR", -3)),
    (0x0A2FBA7A00CF62D3F3, 3, Frame("KN4ZXG", "@HB", "HEARTBEAT", grid="FM16")),
])
def test_frames_from_the_air_read_as_their_senders_meant(payload, flags, frame):
    assert unpack(payload, flags) == frame


@pytest.mark.parametrize("speed", js8.SPEEDS.values(), ids=js8.SPEEDS)
def test_a_decode_says_what_was_sent_where_when_and_how_strong(speed):
    rng = np.random.default_rng(1)
    [frame] = pack("W9XYZ SNR -12", "K1ABC")
    [d] = js8.decode(speed, slot(rng, speed, (frame, 1203.2, 0.12, -6)), RATE)
    assert d.frame == Frame("K1ABC", "W9XYZ", "SNR", -12) and (d.payload, d.flags) == frame
    assert d.hz == pytest.approx(1203.2, abs=0.08 * speed.signal.spacing_hz)
    assert d.dt_s == pytest.approx(0.12, abs=0.1 * speed.signal.symbol_s)
    assert d.snr_db == pytest.approx(-6, abs=1.5)


@pytest.mark.parametrize("name,snr", [("slow", -22), ("normal", -19), ("fast", -16.5), ("turbo", -13.5),
                                      ("ultra", -11.5)])
def test_each_speed_hears_about_as_far_down_as_its_symbols_are_long(name, snr):
    rng, speed = np.random.default_rng(2), js8.SPEEDS[name]
    [frame] = pack("W9XYZ SNR -12", "K1ABC")
    heard = [len(js8.decode(speed, slot(rng, speed, (frame, rng.uniform(300, 2600), 0, snr)), RATE))
             for _ in range(12)]
    assert sum(heard) >= 11


def test_two_stations_that_say_the_same_thing_are_both_heard():
    rng, [frame] = np.random.default_rng(3), pack("HELLO", "K1ABC", dense=False)[-1:]
    audio = slot(rng, js8.NORMAL, (frame, 800, 0, -5), (frame, 1900, 0.2, -5))
    assert len(js8.decode(js8.NORMAL, audio, RATE)) == 2


def test_noise_and_silence_say_nothing():
    rng = np.random.default_rng(4)
    for speed in (js8.NORMAL, js8.FAST):
        for _ in range(20):
            assert js8.decode(speed, slot(rng, speed), RATE) == []
    assert js8.decode(js8.NORMAL, np.zeros(0), RATE) == []


@pytest.mark.parametrize("text,heard", [
    ("HB EM73", "K1ABC: @HB HEARTBEAT EM73"),
    ("CQ CQ CQ FN42", "K1ABC: @ALLCALL CQ CQ CQ FN42"),
    ("CQ DX", "K1ABC: @ALLCALL CQ DX"),
    ("w9xyz snr?", "K1ABC: W9XYZ SNR?"),
    ("W9XYZ?", "K1ABC: W9XYZ SNR?"),
    ("W9XYZ SNR +05", "K1ABC: W9XYZ SNR +05"),
    ("W9XYZ HEARTBEAT SNR -09 MSG ID 4", "K1ABC: W9XYZ HEARTBEAT SNR -09 MSG ID 4"),
    ("W9XYZ/P 73", "K1ABC: W9XYZ/P 73"),
    ("W9XYZ GO NORTH", "K1ABC: W9XYZ GO NORTH"),
    ("W9XYZ NORTHWARD", "K1ABC: W9XYZ NORTHWARD"),
    ("@ALLCALL NET AT 1900", "K1ABC: @ALLCALL NET AT 1900"),
    ("@ARESGA QSL?", "K1ABC: @ARESGA QSL? FN42"),
    ("PJ4/K9AN ACK", "K1ABC: PJ4/K9AN ACK FN42"),
    ("W9XYZ>N0ABC>HELLO, JULIAN!", "K1ABC: W9XYZ> N0ABC>HELLO, JULIAN!"),
    ("W9XYZ MSG TO:N0ABC MEET AT 0300Z", "K1ABC: W9XYZ MSG TO: N0ABC MEET AT 0300Z"),
    ("W9XYZ QUERY MSGS?", "K1ABC: W9XYZ QUERY MSGS"),
    ("HELLO WORLD", "K1ABC: HELLO WORLD"),
])
@pytest.mark.parametrize("dense", [False, True])
def test_a_line_comes_back_as_it_was_meant(text, heard, dense):
    assert said(text, dense=dense) == heard


def test_a_long_callsign_speaks_in_two_frames():
    assert said("W9XYZ SNR -12", call="VE3/K1ABC") == "VE3/K1ABC: W9XYZ SNR -12 FN42"
    with pytest.raises(ValueError):
        pack("HB", "ABCDEFG/K1ABCD")


def test_letters_js8_lacks_are_sent_as_the_nearest_it_has():
    assert said("W9XYZ “Ça va” – Žižek") == 'K1ABC: W9XYZ "ÇA VA" - ZIZEK'


def test_short_answers_take_one_frame():
    for text in ("W9XYZ SNR -12", "W9XYZ RR", "HB FN42", "CQ CQ CQ FN42"):
        assert len(pack(text, "K1ABC", "FN42")) == 1


def test_the_check_is_of_the_text_alone():
    # CRC-16/KERMIT of "123456789" is 0x2189, in base 41.
    assert check("123456789") == "54G"


def test_a_lost_frame_leaves_a_hole_and_the_message_is_not_whole():
    frames = pack("W9XYZ MSG THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG", "K1ABC")
    parts, out = Assembler(15), []
    for n, (payload, flags) in enumerate(frames):
        if n != 3:
            out += parts.hear(15.0 * n, 1000 + n, -10, payload, flags, unpack(payload, flags))
    [message] = out
    assert not message.whole and js8_words.UNREAD in message.text
    assert message.call == "K1ABC" and message.command == "MSG"


def test_a_transmission_that_stops_is_given_up_and_one_heard_twice_counts_once():
    parts, frames = Assembler(15), pack("W9XYZ HELLO THERE", "K1ABC")
    payload, flags = frames[0]
    for at in (0.0, 0.2):
        assert parts.hear(at, 1000, -10, payload, flags, unpack(payload, flags)) == []
    assert [m.frames for m in parts.busy] == [1] and parts.expire(30) == []
    [message] = parts.expire(90)
    assert not message.whole and parts.busy == []


def test_a_line_is_directed_only_to_a_callsign_or_group():
    assert split("W9XYZ MSG TO:N0ABC HI") == ("W9XYZ", "MSG TO:", None, "N0ABC HI")
    assert split("HELLO THERE") is None and split("73 AND GN") is None


def test_the_word_code_counts_in_nines_after_sevens():
    words = js8_words.Words({0: "E", 6: "S", 7: "H", 70: "JS8"})
    assert [code for code, _ in words.encode("ESH JS8")] == ["00000", "01100", "011100001",
                                                             "0111011100000"]
    assert words.decode("0111100000000" + "00000") == js8_words.UNREAD + "E"
    with pytest.raises(ValueError, match="cannot say"):
        words.encode("É")


def test_bits_nobody_sends_are_refused():
    rng, refused = np.random.default_rng(5), 0
    for _ in range(200):
        payload = int(rng.integers(0, 1 << 36)) << 36 | int(rng.integers(0, 1 << 36))
        try:
            unpack(payload & ~(1 << 71), LAST)
        except Impossible:
            refused += 1
    assert refused > 60
    with pytest.raises(Impossible, match="empty"):
        unpack((1 << 71) - 1, DENSE)


@pytest.mark.parametrize("call", ["QA1AB", "3D0AB"])
def test_a_callsign_the_short_form_would_change_goes_in_full(call):
    frames = [unpack(*f) for f in pack("W9XYZ SNR?", call)]
    assert [f.call for f in frames] == [call, ""] and frames[1].to == "W9XYZ"


def test_the_number_between_callsigns_and_groups_is_no_callsign():
    directed = 3 << 69 | 262_177_560 << 41 | 262_177_560 << 13
    with pytest.raises(Impossible):
        unpack(directed, FIRST | LAST)


def test_a_command_to_aprs_has_a_check_and_a_message_to_it_has_none():
    for command, checked in (("CMD :SMSGTE   :@123 HI", True), ("MSG HI", False), ("MSG TO:N0AAA HI", False)):
        plain = command.split(" ", 1)[1].removeprefix("TO:")
        sent = "".join(unpack(*f).text or "" for f in pack(f"@APRSIS {command}", "K1ABC"))
        assert sent == (f"{plain} {check(plain)}" if checked else plain)
        assert " ".join(plain.split()) in said(f"@APRSIS {command}")


@pytest.mark.parametrize("off_hz, late_s", [(3, 0), (0, 0.4)])
def test_another_stations_frame_on_the_same_offset_leaves_a_mark(off_hz, late_s):
    ours = pack("W9XYZ THE NET MEETS AT NOON TODAY PLEASE BRING COFFEE AND CAKE", "K1ABC")
    theirs = pack("N0AAA PARTY CANCELLED BECAUSE OF THE SNOW STORM IN THE NORTH", "K2DEF")
    parts, out = Assembler(15), []
    for n, f in enumerate(ours):
        if n == 2:
            out += parts.hear(15 * n + late_s, 1500 + off_hz, -9, *theirs[2], unpack(*theirs[2]))
        else:
            out += parts.hear(15 * n, 1500, -9, *f, unpack(*f))
    message, = (m for m in out if m.call == "K1ABC")
    assert not message.whole and unpack(*theirs[2]).text not in message.text


def test_a_header_in_the_middle_of_a_message_is_another_stations():
    ours, theirs = pack("W9XYZ THE NET MEETS AT NOON TODAY", "K1ABC"), pack("N0AAA SNR -10", "K2DEF")
    parts = Assembler(15)
    parts.hear(0, 1500, -9, *ours[0], unpack(*ours[0]))
    payload, _ = theirs[0]
    parts.hear(15, 1500, -9, payload, 0, unpack(payload, 0))
    assert sorted((m.call, m.to) for m in parts.busy) == [("K1ABC", "W9XYZ"), ("K2DEF", "N0AAA")]
