# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json
from pathlib import Path
import time

import numpy as np
import pytest

from hfmodem.harrier import ohfd
from hfmodem.harrier.message import Impossible
from hfmodem.harrier.ohfd_message import pack, series, unpack
from hfmodem.tests.harrier import channel
from hfmodem.tests.timing import within

RATE = 12000
TEXT = "K1ABC-7 FN42AB 23dBm #3 tag=HELLO"
SENT = json.loads((Path(__file__).parent / "fixtures/ohfd_sent.json").read_text())["transmissions"]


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


@pytest.mark.parametrize("theirs", SENT, ids=lambda t: t["message"].split("=")[0])
def test_we_send_what_another_program_sends(theirs):
    info = pack(theirs["message"])
    assert unpack(info).text == theirs["message"]
    assert "".join(map(str, ohfd.symbols(info, theirs["speed"]))) == theirs["symbols"]


@pytest.mark.parametrize("text", [
    "K1ABC", "K1ABC/P-15 FN42AB -30dBm caps=QRP,SPOTTER tag=A = B", "K1ABC #1 text=", "VP2E/W1AB/P FK88LF 37dBm aux=4660",
    "K1ABC-11 FN42AB 10dBm #7 balloon sub=47 alt=12360 temp=-52 volts=3.42 speed=85 fix=1 status=1",
    "K1ABC weather volts=12.8 temp=-12 hpa=1013 humidity=68 wind=14 alarm=5", "K1ABC telemetry a=12 d=255 bits=42",
    "K1ABC FN42GV position lat=77 lon=31 course=253.125 speed=18 volts=4.14 temp=14", "K1ABC raw bits=2A55AA1234"])
def test_a_message_reads_back_as_it_was_written(text):
    assert unpack(pack(text)).text == text


def test_what_is_written_loosely_is_taken():
    assert unpack(pack("k1abc fn42 24 tag=hello")).text == "K1ABC FN42MM 23dBm tag=HELLO"


@pytest.mark.parametrize("text", [
    "", "K", "K1ABC-16", "K1ABC ZZ99", "K1ABC #8", "K1ABC tag=TOOLONG", "K1ABC text=£", "K1ABC balloon alt=30690",
    "K1ABC weather humidity=102", "K1ABC caps=FT8", "K1ABC wind=4", "VP2E/W1AB/P tag=HI", "K1ABC HELLO"])
def test_what_does_not_fit_is_refused(text):
    with pytest.raises(ValueError):
        pack(text)


@pytest.mark.parametrize("bits", [
    pack("K1ABC") ^ (31 ^ 29) << 44, pack("K1ABC") ^ 1 << 49, 5 * 38 ** 5 << 78, (38 ** 8) << 78,
    pack("K1ABC balloon sub=99") + (1 << 31), pack("K1ABC weather humidity=100") + (1 << 11)])
def test_values_no_sender_uses_are_refused(bits):
    with pytest.raises(Impossible):
        unpack(bits)


def test_a_callsign_sent_in_two_parts_is_put_together():
    bits = pack("W1AW compound aux=5") | (pack("W1AW/P") >> 78) % 38 ** 4 // 38 << 22
    assert unpack(bits).call == "W1AW/P"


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
