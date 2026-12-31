# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json
from pathlib import Path
import time

import numpy as np
import pytest

from hfmodem.harrier import ohfd
from hfmodem.harrier.message import Impossible
from hfmodem.harrier.ohfd_message import frequency_hz, kind, pack, payload, series, unpack
from hfmodem.tests.harrier import channel
from hfmodem.tests.timing import within

RATE = 12000
TEXT = "K1ABC-7 FN42AB 23dBm #3 tag=HELLO"
EXAMPLES = json.loads((Path(__file__).parent / "fixtures/ohfd_sent.json").read_text(encoding="utf-8"))


def sent(text, seconds, hz, rate=RATE):
    return ohfd.SPEEDS[seconds].waveform(ohfd.symbols(pack(text), seconds), hz, rate)


def band(rng, seconds, *signals, rate=RATE, spread_hz=0.0):
    out = channel.noise(rng, seconds, rate)
    for text, speed, hz, at, snr in signals:
        x = sent(text, speed, hz, rate)
        if spread_hz:
            x = channel.faded(rng, x, rate, spread_hz, 0.001)
        channel.add(out, x, at, snr, rate)
    return out


def texts(audio, rate=RATE, **kw):
    return [d.message.text for d in ohfd.decode(audio, rate, **kw)]


@pytest.mark.parametrize("theirs", EXAMPLES["transmissions"], ids=lambda t: t["message"].split("=")[0])
def test_we_send_what_another_program_sends(theirs):
    info = pack(theirs["message"])
    assert unpack(info).text == theirs["message"]
    assert "".join(map(str, ohfd.symbols(info, theirs["speed"]))) == theirs["symbols"]


@pytest.mark.parametrize("vector", EXAMPLES["vectors"], ids=lambda v: v["line"].split()[0])
def test_ohf_002(vector):
    info = int(vector["info"], 16)
    assert ohfd.crc(info) == int(vector["crc"], 16)
    assert "".join(map(str, ohfd.symbols(info, vector["speed"]))) == vector["symbols"]
    message = unpack(info, display=True)
    assert message.text == vector["line"]
    assert message.call == vector["line"].split()[0].split("-")[0]
    if kind(info) in ((5, None), (7, 0), (7, 1)):
        with pytest.raises(ValueError):
            pack(message.text)
    else:
        assert pack(unpack(info).text) == info


@pytest.mark.parametrize("text", [
    "K1ABC", "K1ABC/P-15 FN42AB -30dBm caps=QRP,SPOTTER tag=A = B", "K1ABC #1 text=", "VP2E/W1AB/P FK88LF 37dBm aux=2047",
    "K1ABC-11 FN42AB 10dBm #7 balloon gps=46 sub=47 alt=12360 temp=-52 volts=3.42 speed=84",
    "K1ABC weather volts=12.8 temp=-12.5 hpa=1013 humidity=68 wind=14 alarm=5", "K1ABC telemetry a=12 d=255 bits=42",
    "K1ABC FN42GV position lat=77 lon=31 course=264 speed=18 volts=12.5 temp=12 status=2", "K1ABC raw bits=555AA1234"])
def test_a_message_reads_back_as_it_was_written(text):
    assert unpack(pack(text)).text == text


@pytest.mark.parametrize("text, body", [
    ("balloon", (1 << 38) - 1),
    ("balloon gps=0 sub=0 alt=0 temp=-70 volts=1.8 speed=0", 0),
    ("balloon gps=58 sub=99 alt=42640 temp=54 volts=5.52 speed=168",
     29 << 33 | 99 << 26 | 1022 << 16 | 62 << 10 | 62 << 4 | 14),
    ("weather", ((1 << 33) - 1) << 5),
    ("weather volts=0 temp=-45 hpa=930 humidity=0 wind=0 alarm=0", 0),
    ("weather volts=25.2 temp=82 hpa=1056 humidity=100 wind=60 alarm=31",
     126 << 31 | 254 << 23 | 126 << 16 | 50 << 10 | 30 << 5 | 31),
    ("telemetry", 0), ("telemetry a=255 b=255 c=255 d=255 bits=63", (1 << 38) - 1),
    ("category=0 text=", 0), ("category=3 text=~~~~~~", (1 << 38) - 1),
    ("position", 0xFFFFF0), ("position lat=0 lon=0 course=0 speed=0 volts=0 temp=-40 status=0", 0),
    ("position lat=127 lon=127 course=348 speed=60 volts=15 temp=80 status=8",
     127 << 31 | 127 << 24 | 29 << 19 | 30 << 14 | 30 << 9 | 30 << 4 | 8),
    ("raw bits=0", 7 << 35), ("raw bits=7FFFFFFFF", (1 << 38) - 1)])
def test_field_limits(text, body):
    info = pack("K1ABC " + text)
    assert info & ((1 << 38) - 1) == body
    assert pack(unpack(info).text) == info


@pytest.mark.parametrize("alt, code, metres", [(15980, 799, 15980), (15999, 800, 16000), (16000, 800, 16000),
                                              (16059, 800, 16000), (16061, 801, 16120), (42640, 1022, 42640)])
def test_altitude_changes_step_at_sixteen_km(alt, code, metres):
    info = pack(f"K1ABC balloon gps=stale alt={alt}")
    assert info >> 16 & 1023 == code
    assert unpack(info, display=True).text == f"K1ABC balloon stale GPS {metres} m"
    assert pack(unpack(info).text) == info


@pytest.mark.parametrize("category, label", list(enumerate(("text", "spot comment", "net message", "custom text"))))
def test_text_categories(category, label):
    assert unpack(pack(f"K1ABC category={category} text=HELLO"), display=True).text == f"K1ABC {label} HELLO"


def test_what_is_written_loosely_is_taken():
    assert unpack(pack("k1abc fn42 24 tag=hello")).text == "K1ABC FN42MM 23dBm tag=HELLO"


@pytest.mark.parametrize("text", [
    "", "K", "K1ABC-16", "K1ABC ZZ99", "K1ABC #8", "K1ABC tag=TOOLONG", "K1ABC text=£", "K1ABC balloon alt=42641",
    "K1ABC balloon gps=60", "K1ABC balloon sub=100", "K1ABC balloon fix=1", "K1ABC balloon status=1",
    "K1ABC weather alarm=32", "K1ABC position course=360", "K1ABC position status=9", "K1ABC raw bits=800000000",
    "K1ABC spot", "K1ABC page", "K1ABC emergency", "K1ABC raw sub_id=0", "VP2E/W1AB/P aux=2048",
    "K1ABC weather humidity=102", "K1ABC caps=FT8", "K1ABC wind=4", "VP2E/W1AB/P tag=HI", "K1ABC HELLO"])
def test_what_does_not_fit_is_refused(text):
    with pytest.raises(ValueError):
        pack(text)


@pytest.mark.parametrize("bits", [
    pack("K1ABC") ^ (31 ^ 29) << 44, pack("K1ABC") ^ 1 << 49, 5 * 38 ** 5 << 78, (38 ** 8) << 78])
def test_values_no_sender_uses_are_refused(bits):
    with pytest.raises(Impossible):
        unpack(bits)


def test_a_callsign_sent_in_two_parts_is_put_together():
    bits = pack("W1AW") | 7 << 38 | 2 << 35 | (pack("W1AW/P") >> 78) % 38 ** 4 // 38 << 19
    assert unpack(bits).call == "W1AW/P"


@pytest.mark.parametrize("call", ["VP2E/W1AB", "VP2E/W1ABC", "VP2E/W1AB/P"])
def test_extended_callsigns_take_one_to_three_extra_characters(call):
    text = f"{call}-15 AA00AA -30dBm caps=QRP,POTA,SOTA,IGATE,BBS,WINLINK,WIDE,SPOTTER aux=2047"
    info = pack(text)
    assert kind(info) == (7, 2) and info & ((1 << 19) - 1) == (1 << 19) - 1
    assert unpack(info).text == text and unpack(info).call == call
    assert pack(unpack(pack(call)).text) == pack(call)


def test_bad_readings_leave_the_rest_of_the_message_intact():
    for text, shift, codes, key in [
        ("balloon sub=0", 26, range(100, 127), "sub"), ("weather humidity=0", 10, range(51, 63), "humidity"),
        ("position course=0", 19, [30], "course"), ("position", 0, range(9, 16), "status")]:
        for code in codes:
            info = pack(f"K1ABC {text} temp=0") | code << shift
            assert payload(info)[1][key] == "?"
            line = unpack(info, display=True).text
            assert "?" in line and "0 °C" in line
    assert unpack(pack("K1ABC balloon"), display=True).text == "K1ABC balloon no GPS fix"
    assert unpack(pack("K1ABC position"), display=True).text == "K1ABC position lat=0 lon=0"


def test_each_check_in_status_is_named():
    for n, status in enumerate(("", "OK", "camped", "moving", "delayed", "low battery", "weather hold", "needs help", "SOS")):
        bits = pack(f"K1ABC position status={n}")
        assert unpack(bits, display=True).text == f"K1ABC position lat=0 lon=0 {status}".rstrip()
        assert pack(unpack(bits).text) == bits


def test_channel_boundaries_and_gaps():
    for index, hz in [(0, 1800000), (2000, 2000000), (2001, 3500000), (7002, 5250000), (8603, 7000000),
                      (11604, 10100000), (12105, 14000000), (15606, 18068000), (16607, 21000000),
                      (21108, 24890000), (22109, 28000000), (24110, 28300000), (26111, 29500000),
                      (26152, 50000000), (27653, 50250000), (28654, 52500000), (28675, 144000000),
                      (32176, 145200000), (32208, 145600000), (32209, 146400000), (32250, 147420000),
                      (32284, 433400000), (32300, 433600000), (32301, 446000000), (32321, 446100000)]:
        assert frequency_hz(index) == hz
    assert all(frequency_hz(i) is None for i in range(32322, 32768))


def spot(freq=0, mode=0, activity=0x7FFFF):
    return unpack(pack("K1ABC") | 5 << 38 | freq << 23 | mode << 19 | activity).text


@pytest.mark.parametrize("ref, label", [
    (0, "POTA US-0000"), (65535, "POTA US-65535"), (0x10000, "POTA CA-0000"), (0x13FFF, "POTA CA-16383"),
    (0x14000, "POTA GB-0000"), (0x3FFFF, "POTA NZ-16383"), (0x40000, "POTA #0"), (0x4FFFF, "POTA #65535"),
    (0x50000, "SOTA #0"), (0x7BFFF, "SOTA #180223"), (0x7C000, "WWFF #0"), (0x7EFFF, "WWFF #12287"),
    (0x7F000, "CQ"), (0x7F001, "OHF500 slot 1"), (0x7F004, "OHF500 slot 4"), (0x7F005, "OHF2800"),
    (0x7F006, "see text"), (0x7F007, "activity ?"), (0x7FFFE, "activity ?")])
def test_spot_activity(ref, label):
    assert spot(activity=ref) == f"K1ABC spot 1800.0 kHz CW {label}"


def test_spot_modes_and_missing_frequencies():
    for n, mode in enumerate(("CW", "SSB", "FM", "AM", "OHF500", "OHF2800", "FT8", "FT4", "JS8", "JTTY", "RTTY",
                              "PSK", "OLIVIA/MFSK", "mode ?", "mode in text", "QRT")):
        assert spot(32321, n) == f"K1ABC spot 446100.0 kHz {mode}"
    for freq in (32322, 32766, 32767):
        assert spot(freq, 15) == "K1ABC spot ? kHz QRT"


def test_page_reasons_and_targets():
    header = pack("K1ABC") | 7 << 38
    for n, reason in enumerate(("QSO request", "mail waiting", "OHF500 now", "sked now", "spot accepted",
                                "spot rejected", "check-in received", "emergency ACK")):
        page = unpack(header | (38 ** 6 - 1) << 3 | n)
        assert page.to == "//////" and page.text == f"K1ABC page to ////// {reason}"
    assert unpack(header | 11 * 38 ** 5 << 3).to == "A"
    for target in (0, 1, 38 ** 6, 0xFFFFFFFF):
        page = unpack(header | target << 3)
        assert not page.to and page.text == "K1ABC page to ? QSO request"


def test_emergency_fields_and_unknown_subtypes():
    header = pack("K1ABC") | 7 << 38
    report = header | 1 << 35
    assert unpack(report).text == "K1ABC emergency green headcount code 0 0 V net 1800.0 kHz FM"
    high = report | 3 << 31 | 15 << 27 | 15 << 23 | 30 << 18 | 32321 << 3 | 7
    assert unpack(high).text == ("K1ABC emergency red power out, water needed, medical help, comms only "
                                 "headcount code 15 15 V net 446100.0 kHz other")
    for mode, label in enumerate(("FM", "SSB", "CW", "OHF500", "OHF2800", "JS8", "WINLINK", "other")):
        bits = report | 15 << 31 | 31 << 18 | 32322 << 3 | mode
        assert unpack(bits).text == f"K1ABC emergency level ? headcount code 0 net ? kHz {label}"
    for sub in range(3, 7):
        assert unpack(header | sub << 35 | 123).text == f"K1ABC unknown type 7.{sub}"
    for suffix in (0, 1, 38 ** 3, 65535):
        bad = unpack(header | 2 << 35 | suffix << 19)
        assert bad.text == "K1ABC?" and not bad.call


def test_a_series_counts_itself_unless_it_was_given_a_count():
    assert series("K1ABC tag=HI")[:3] == ["K1ABC tag=HI", "K1ABC #1 tag=HI", "K1ABC #2 tag=HI"]
    assert len(series("K1ABC tag=#3")) == 8 and series("K1ABC #3") == ["K1ABC #3"]


@pytest.mark.parametrize("seconds,wide", [(30, 50), (60, 25), (120, 12.5)])
def test_the_waveform_has_its_length_and_its_width(seconds, wide):
    x = sent(TEXT, seconds, 2600)
    assert len(x) / RATE == pytest.approx({30: 27.52, 60: 55.04, 120: 110.08}[seconds])
    power, hz = np.abs(np.fft.rfft(x)) ** 2, np.fft.rfftfreq(len(x), 1 / RATE)
    middle = 2600 + 3.5 / 8 * wide
    assert power[np.abs(hz - middle) < wide / 2].sum() / power.sum() > 0.95


@pytest.mark.parametrize("seconds,rate,snr", [(30, 48000, -18), (60, 12000, -20), (120, 12000, -22)])
def test_a_decode_says_what_was_sent_where_when_and_how_strong(seconds, rate, snr):
    [d] = ohfd.decode(band(np.random.default_rng(1), seconds + 12, (TEXT, seconds, 2571.3, 6.43, snr), rate=rate), rate)
    assert (d.message.text, d.seconds) == (TEXT, seconds)
    assert d.hz == pytest.approx(2571.3, abs=0.4) and d.begun / rate == pytest.approx(6.43, abs=0.05)
    assert d.snr_db == pytest.approx(snr, abs=1)


@pytest.mark.parametrize("seconds,reads,fails", [(30, -21, -25), (60, -24, -28), (120, -27, -31)])
def test_how_weak_a_signal_may_be(seconds, reads, fails):
    rng = np.random.default_rng(seconds)

    def share(snr, trials):
        return np.mean([TEXT in texts(band(rng, seconds + 6, (TEXT, seconds, rng.uniform(2520, 2625),
                                                              rng.uniform(0.5, 4), snr))) for _ in range(trials)])
    assert share(reads, 8) >= 0.75
    assert share(fails, 3) == 0


def test_a_fading_path_costs_a_few_decibels():
    rng = np.random.default_rng(3)
    heard = [TEXT in texts(band(rng, 34, (TEXT, 30, 2550, 2, -17), spread_hz=0.5)) for _ in range(10)]
    assert np.mean(heard) >= 0.8


@pytest.mark.parametrize("seconds,drift", [(30, 1.8), (60, -3.5), (120, 7.0)])
def test_a_drifting_transmitter_decodes(seconds, drift):
    speed = ohfd.SPEEDS[seconds]
    phase = speed.phase(ohfd.symbols(pack(TEXT), seconds), RATE)
    t = np.arange(len(phase)) / len(phase) - 0.5
    phase = phase + 2580 * np.arange(len(phase)) / RATE + drift * t ** 2 / 2 * speed.duration_s
    audio = channel.noise(np.random.default_rng(4), seconds + 6, RATE)
    [d] = ohfd.decode(channel.add(audio, np.cos(2 * np.pi * phase), 2, -18, RATE), RATE)
    assert d.message.text == TEXT and d.drift_hz == pytest.approx(drift, abs=0.8)


def test_signals_on_top_of_each_other_come_apart():
    said = [("K1ABC", 60, 2600, 20, 0), ("W1AW", 60, 2601, 27, -12), ("G4ABC", 30, 2590, 50, -3),
            ("VK3XYZ", 120, 2610, 5, -14)]
    assert sorted(texts(band(np.random.default_rng(5), 125, *said))) == sorted(s[0] for s in said)


@pytest.mark.parametrize("size", [1234, 48000, 10 ** 7])
def test_a_stream_is_read_alike_whatever_its_blocks(size):
    audio = band(np.random.default_rng(6), 200, ("K1ABC", 30, 2540, 3, -15), ("W1AW", 60, 2600, 70.5, -15),
                 ("K1ABC", 30, 2540, 160, -15))
    receiver, heard = ohfd.Receiver(RATE), []
    for at in range(0, len(audio), size):
        heard += receiver.push(audio[at:at + size])
    heard += receiver.flush()
    assert [d.message.text for d in heard] == ["K1ABC", "W1AW", "K1ABC"]
    assert [d.begun / RATE for d in heard] == pytest.approx([3, 70.5, 160], abs=0.05)


def test_noise_carriers_silence_and_other_modes_say_nothing():
    from hfmodem.harrier.slot import FT8, WSPR, render
    from hfmodem.harrier.slot import pack as packed
    rng = np.random.default_rng(7)
    t = np.arange(200 * RATE) / RATE
    assert texts(channel.noise(rng, 600, RATE)) == []
    assert texts(channel.noise(rng, 200, RATE) + np.cos(2 * np.pi * 2600 * t)) == []
    assert texts(np.zeros(140 * RATE)) == [] and texts(np.zeros(0)) == []
    for mode, text in ((FT8, "CQ K1ABC FN42"), (WSPR, "K1ABC FN42 37")):
        audio = channel.noise(rng, 130, RATE)
        for at in range(0, 100, 15 if mode is FT8 else 120):
            channel.add(audio, render(mode, packed(mode, text), 2580, RATE).audio, at + 1, 10, RATE)
        assert texts(audio) == []


@pytest.mark.parametrize("seconds", ohfd.SPEEDS)
def test_a_signal_with_no_noise_about_it_is_read_once(seconds):
    out = np.zeros((seconds + 8) * RATE)
    x = sent(TEXT, seconds, 2580) / 2
    out[5 * RATE:5 * RATE + len(x)] = np.round(x * 32768) / 32768
    assert texts(out) == [TEXT]


def test_the_band_may_be_elsewhere():
    audio = band(np.random.default_rng(8), 32, (TEXT, 30, 1500, 1, -10))
    assert texts(audio) == [] and texts(audio, centre_hz=1500) == [TEXT]
    with pytest.raises(ValueError):
        ohfd.Receiver(RATE, centre_hz=50)


@pytest.mark.wall_clock
def test_listening_takes_a_small_part_of_the_time():
    audio = channel.noise(np.random.default_rng(9), 240, RATE)
    ohfd.decode(audio[:20 * RATE], RATE)
    begun = time.perf_counter()
    ohfd.decode(audio, RATE)
    within(time.perf_counter() - begun, "240 s of noise", at_most=24)
