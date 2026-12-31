# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json
import wave

import numpy as np
import pytest

from hfmodem.cli import main
from hfmodem.harrier import js8_words
from hfmodem.harrier.slot import FT8, MODES, WSPR, Anytime, Listener, clock_remark, decode, pack, render


def encode(path, mode, *more):
    code = main(["harrier", "encode", "--mode", mode, "--out", str(path), *more])
    return code, json.loads(path.with_suffix(".json").read_text()) if code == 0 else None


def read(path, mode, *more):
    out = path.with_name("decodes.json")
    assert main(["harrier", "decode", "--mode", mode, str(path), "--out", str(out), *more]) == 0
    return json.loads(out.read_text())


@pytest.mark.parametrize("mode, text, bits, seconds, usual", [
    ("ft8", "CQ K1ABC FN42", 20, 15, 0.5), ("wspr", "K1ABC FN42 37", 13, 120, 1.0)])
def test_a_file_carries_its_message_there_and_back(tmp_path, mode, text, bits, seconds, usual):
    path = tmp_path / "slot.wav"
    code, side = encode(path, mode, "--message", text, "--freq", "1512.5", "--start-offset", "0.25")
    assert code == 0
    with wave.open(str(path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (12000, 1, 2)
        assert w.getnframes() == seconds * 12000
    assert side["start_sample"] == round((usual + 0.25) * 12000)
    assert len(side["bits"]) == bits and int(side["bits"], 16) == pack(MODES[mode], text)
    assert len(side["tones"]) == {"ft8": 79, "wspr": 162}[mode]
    got = read(path, mode)
    assert got["snr_bandwidth_hz"] == 2500 and got["bit_count"] == MODES[mode].bits
    [row] = got["decodes"]
    assert (row["message"], row["bits"], row["hashed"]) == (text, side["bits"], [])
    assert row["frequency_hz"] == pytest.approx(1512.5, abs=0.3)
    assert row["time_offset_s"] == pytest.approx(0.25, abs=0.05)
    assert ("drift_hz" in row) == (mode == "wspr")


def test_the_same_input_writes_the_same_bytes(tmp_path):
    for name in "ab":
        assert encode(tmp_path / f"{name}.wav", "ft8", "--message", "CQ K1ABC FN42")[0] == 0
    assert (tmp_path / "a.wav").read_bytes() == (tmp_path / "b.wav").read_bytes()


def test_bits_alone_are_sent_as_they_are(tmp_path, capsys):
    bits = f"{pack(FT8, 'CQ K1ABC FN42'):020X}"
    path = tmp_path / "slot.wav"
    assert encode(path, "ft8", "--bits", bits)[1]["bits"] == bits
    assert read(path, "ft8")["decodes"][0]["message"] == "CQ K1ABC FN42"
    assert encode(path, "ft8", "--bits", bits, "--message", "CQ W1AW FN31")[0] == 2
    assert "packs to" in capsys.readouterr().err


def test_a_hashed_callsign_is_marked(tmp_path):
    path = tmp_path / "slot.wav"
    assert encode(path, "wspr", "--message", "<PJ4/K1ABC> FK52UD 37")[0] == 0
    [row] = read(path, "wspr")["decodes"]
    assert row["message"] == "<...> FK52UD 37" and row["hashed"] == [None]


def test_the_slot_may_begin_later_in_the_file(tmp_path):
    path = tmp_path / "slot.wav"
    encode(path, "ft8", "--message", "CQ K1ABC FN42", "--start-offset", "1")
    [row] = read(path, "ft8", "--slot-start", "1")["decodes"]
    assert row["time_offset_s"] == pytest.approx(0, abs=0.05)


@pytest.mark.parametrize("more", [
    [], ["--message", "CQ K1ABC FN42", "--start-offset", "3"], ["--message", "CQ K1ABC FN42", "--start-offset", "-1"],
    ["--bits", "xyz"], ["--bits", "F" * 20], ["--message", "K1ABC FN42 37", "--freq", "50"],
    ["--message", "K1ABC FN42 37", "--rate", "11025"]])
def test_what_cannot_be_sent_is_refused(tmp_path, more, capsys):
    assert encode(tmp_path / "slot.wav", "ft8", *more)[0] == 2
    assert capsys.readouterr().err and not (tmp_path / "slot.wav").exists()


def test_a_heard_record_places_itself_on_the_band():
    sent = render(WSPR, pack(WSPR, "K1ABC FN42 37"), 1497, 12000)
    audio = np.zeros(120 * 12000)
    audio[12000:12000 + len(sent.audio)] = sent.audio
    audio += np.random.default_rng(1).normal(0, 1, len(audio))
    [h] = decode(WSPR, audio, 12000, slot=1200.0, dial_hz=14095600)
    assert (h.call, h.grid, h.power_dbm, h.slot, h.band_m) == ("K1ABC", "FN42", 37, 1200.0, 20)
    assert h.frequency_hz == pytest.approx(14097097, abs=0.3)


def stream(mode, slots, rate=12000, seed=3):
    """Whole slots from Unix time 0, each with the messages given for it."""
    rng = np.random.default_rng(seed)
    out = rng.normal(0, 0.1, round(len(slots) * mode.slot_s * rate))
    for n, texts in enumerate(slots):
        for k, text in enumerate(texts):
            sent = render(mode, pack(mode, text), 1450 + 60 * k, rate).audio
            at = round((n * mode.slot_s + mode.start_s) * rate)
            out[at:at + len(sent)] += 0.1 * sent
    return out


def listen(mode, audio, origin, size):
    listener, heard = Listener(mode, 12000), []
    for at in range(0, len(audio), size):
        block = audio[at:at + size]
        heard += listener.push(block, origin + (at + len(block)) / 12000)
    return heard + listener.flush()


@pytest.mark.parametrize("size", [1200, 17777, 10 ** 7])
def test_a_listener_decodes_each_slot_once_and_knows_its_time(size):
    audio = stream(FT8, [["CQ K1ABC FN42"], [], ["CQ W1AW FN31", "K1ABC G4ABC IO91"]])
    heard = listen(FT8, audio, 1500.0, size)
    assert [(h.slot, h.message) for h in heard] == [
        (1500.0, "CQ K1ABC FN42"), (1530.0, "CQ W1AW FN31"), (1530.0, "K1ABC G4ABC IO91")]


def test_a_listener_that_begins_mid_slot_waits_for_a_whole_one():
    audio = stream(FT8, [["CQ K1ABC FN42"], ["CQ W1AW FN31"]])
    heard = listen(FT8, audio[9 * 12000:], 1509.0, 1200)
    assert [(h.slot, h.message) for h in heard] == [(1515.0, "CQ W1AW FN31")]
    assert heard[0].dt_s == pytest.approx(0, abs=0.05)


def test_lost_audio_costs_its_own_slot_only():
    audio = stream(FT8, [["CQ K1ABC FN42"], ["CQ W1AW FN31"], ["CQ G4ABC IO91"]])
    listener, heard = Listener(FT8, 12000), []
    for at in range(0, len(audio), 1200):
        if not 18 * 12000 <= at < 27 * 12000:
            heard += listener.push(audio[at:at + 1200], (at + 1200) / 12000)
    assert [(h.slot, h.message) for h in heard] == [(0.0, "CQ K1ABC FN42"), (30.0, "CQ G4ABC IO91")]


@pytest.mark.parametrize("ahead", [3600, 40])
def test_a_clock_set_back_costs_a_slot_or_two(ahead):
    calls = [f"CQ K1AB{c} FN42" for c in "ABCDEFGH"]
    audio = stream(FT8, [[c] for c in calls])
    listener, heard = Listener(FT8, 12000), []
    for at in range(0, len(audio), 1200):
        now = (at + 1200) / 12000
        heard += listener.push(audio[at:at + 1200], 3000 + now + (ahead if now < 50 else 0))
    assert [h.message for h in heard][-3:] == calls[-3:]


@pytest.mark.parametrize("mode,slots,off", [(FT8, 6, 7.0), (FT8, 6, -5.0), (WSPR, 4, 9.0), (WSPR, 4, -7.0)])
def test_a_clock_too_far_off_to_hear_by_is_said(mode, slots, off):
    audio = stream(mode, [["K1ABC FN42 37" if mode is WSPR else "CQ K1ABC FN42"]] * slots)
    listener = Listener(mode, 12000)
    for at in range(0, len(audio), 12000):
        assert not listener.push(audio[at:at + 12000], 1200 + at / 12000 + 1 + off)
        if listener.clock_off_s is not None:
            break
    assert listener.clock_off_s == pytest.approx(off, abs=0.1)


def test_many_stations_late_together_put_the_clock_in_doubt():
    texts = [f"CQ K1AB{c} FN42" for c in "ABCDEF"]
    audio = stream(FT8, [texts, texts])
    listener = Listener(FT8, 12000)
    heard = []
    for at in range(0, len(audio), 12000):
        heard += listener.push(audio[at:at + 12000], 1200 + at / 12000 + 1 + 1.5)
    assert listener.clock_off_s == pytest.approx(1.5, abs=0.1)
    assert heard and not any(h.timed for h in heard)
    assert "1.5 s late" in clock_remark(1.5) and "fast" in clock_remark(1.5)


def test_a_listener_reads_wspr_and_remembers_hashed_callsigns():
    audio = stream(WSPR, [["PJ4/K1ABC 37"], ["<PJ4/K1ABC> FK52UD 37"]])
    assert [h.message for h in listen(WSPR, audio, 0.0, 12000)] == [
        "PJ4/K1ABC 37", "<PJ4/K1ABC> FK52UD 37"]


def test_a_js8_line_goes_out_in_slots_and_comes_back_whole(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HFMODEM_DATA_DIR", str(tmp_path))
    js8_words.words.cache_clear()
    path = tmp_path / "js8.wav"
    assert main(["harrier", "encode", "--mode", "js8", "--speed", "fast", "--call", "K1ABC",
                     "--message", "W9XYZ MSG HELLO WORLD", "--out", str(path)]) == 0
    assert main(["harrier", "decode", "--mode", "js8", "--speed", "fast", str(path)]) == 0
    out, err = capsys.readouterr()
    got = json.loads(out)
    [message] = got["messages"]
    assert message["message"] == "K1ABC: W9XYZ MSG HELLO WORLD" and message["whole"]
    assert [f["slot_s"] for f in got["frames"]] == [10.0 * n for n in range(len(got["frames"]))]
    assert "console data init" in err
    js8_words.words.cache_clear()


@pytest.mark.parametrize("speed", [None, "30", "120"])
def test_an_ohfd_file_carries_its_message_there_and_back(tmp_path, speed):
    path, text = tmp_path / "beacon.wav", "K1ABC-7 FN42AB 23dBm #3 tag=HELLO"
    chosen = ["--speed", speed] if speed else []
    code, side = encode(path, "ohfd", "--message", text, "--start-offset", "2.5", *chosen)
    assert code == 0 and side["mode"] == f"ohfd{speed or 60}" and len(side["tones"]) == 172
    assert int(side["bits"], 16) == pack(MODES[side["mode"]], text) and side["frequency_hz"] == 2600
    [row] = read(path, "ohfd")["decodes"]
    assert (row["message"], row["bits"], row["speed"]) == (text, side["bits"], int(speed or 60))
    assert row["began_s"] == pytest.approx(2.5, abs=0.05) and row["frequency_hz"] == pytest.approx(2600, abs=0.4)


@pytest.mark.parametrize("mode,more", [("ohfd", ["--speed", "fast"]), ("js8", ["--speed", "60", "--call", "K1ABC"]),
                                       ("ohfd", ["--start-offset", "-1"])])
def test_each_mode_has_its_own_speeds_and_ohfd_no_slot_to_begin_before(tmp_path, capsys, mode, more):
    assert encode(tmp_path / "x.wav", mode, "--message", "K1ABC", *more)[0] == 2
    assert more[0] in capsys.readouterr().err


def test_an_ohfd_listener_knows_when_each_began_and_reads_every_speed():
    audio = np.random.default_rng(4).normal(0, 0.1, 190 * 12000)
    for name, text, at in (("ohfd30", "K1ABC", 3), ("ohfd120", "W1AW", 41.3), ("ohfd60", "G4ABC", 90)):
        x = render(MODES[name], pack(MODES[name], text), 2560 + at / 2, 12000).audio
        audio[round(at * 12000):round(at * 12000) + len(x)] += 0.1 * x
    listener, heard = Anytime(12000, dial_hz=14085000), []
    for at in range(0, len(audio), 1200):
        heard += listener.push(audio[at:at + 1200], 5000 + (at + 1200) / 12000)
    heard += listener.flush()
    assert [(h.mode, h.message) for h in heard] == [("ohfd30", "K1ABC"), ("ohfd60", "G4ABC"), ("ohfd120", "W1AW")]
    assert [h.slot - 5000 for h in heard] == pytest.approx([3, 90, 41.3], abs=0.05)
    assert heard[0].frequency_hz == pytest.approx(14087561.5, abs=0.5) and heard[0].band_m == 20


@pytest.mark.parametrize("payload", [5 << 38, *(7 << 38 | sub << 35 for sub in (0, 1, 3, 4, 5, 6))])
def test_receive_only_ohfd_messages_cannot_be_encoded_as_bits(tmp_path, payload, capsys):
    path = tmp_path / "receive.wav"
    bits = pack(MODES["ohfd30"], "K1ABC") | payload
    assert encode(path, "ohfd", "--bits", f"{bits:030X}")[0] == 2
    assert "receive only" in capsys.readouterr().err and not path.exists()
