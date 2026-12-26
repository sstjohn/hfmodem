# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import time

import numpy as np
import pytest

from hfmodem.harrier import wspr
from hfmodem.harrier.calls import ALNUM, Calls
from hfmodem.harrier.message import Impossible
from hfmodem.harrier.wspr_message import pack, unpack
from hfmodem.tests.harrier import channel
from hfmodem.tests.timing import within

RATE = 12000
TEXT = "K1ABC FN42 37"

#: Appendix B of the WSPR 2.0 User's Guide, for "K1ABC FN42 37".
GUIDE_HEX = "F70C238B0D1940"
GUIDE_DATA = """
110010000010010111000111011110100011001111001111000111100110110111011010100100101011011001
111011101010100011010001110110101110111000000110011111101111111110010111"""
GUIDE_TONES = """
330020001020131222100323133220200032012322002232110233210221321222033030301210212032132003
323032203020201023021112330231212221332000010320132222202332323320031222"""


def digits(text):
    return [int(c) for c in "".join(text.split())]


def sent(text, hz, rate=RATE):
    return wspr.waveform(wspr.symbols(pack(text)), hz, rate)


def slot(rng, *signals, rate=RATE, spread_hz=0.0):
    out = channel.noise(rng, wspr.SLOT_S, rate)
    for text, hz, dt, snr in signals:
        x = sent(text, hz, rate)
        if spread_hz:
            x = channel.faded(rng, x, rate, spread_hz, 0.001)
        channel.add(out, x, wspr.START_S + dt, snr, rate)
    return out


def texts(audio, rate=RATE, **kw):
    return [d.message.text for d in wspr.decode(audio, rate, **kw)]


def test_the_guide_s_worked_example():
    bits = pack(TEXT)
    assert bits << 6 == int(GUIDE_HEX, 16)
    tones = wspr.symbols(bits)
    np.testing.assert_array_equal(tones, digits(GUIDE_TONES))
    np.testing.assert_array_equal(tones >> 1, digits(GUIDE_DATA))
    np.testing.assert_array_equal(tones & 1, wspr.SYNC)


@pytest.mark.parametrize("text, packed", [
    ("G8VDQ IO91 37", "F6715067FAB940"), ("N1A AA00 0", "F79C78DFBB9000"),
    ("3Y0J JD15 20", "1AA979D7C07500"), ("K1ABC/P 37", "F70C238D4F39C0"),
    ("W7LIT/7 30", "F96BA13D4CF800"), ("K1ABC/12 37", "F70C238D50D9C0"),
    ("PJ4/K1ABC 37", "F70C23810E99C0"), ("W/K1ABC 37", "F70C2388BB19C0"),
    ("HB9/W7LIT 20", "F96BA13B913540"), ("<K1ABC> FN42AB 37", "9C36B6632F2680"),
    ("<PJ4/K1ABC> FK52UD 37", "88247C69A2E680"), ("<VK3XYZ> QF22AA 33", "65C6FDA957C780")])
def test_all_three_layouts_pack_as_the_reference_program_does(text, packed):
    assert pack(text) == int(packed, 16) >> 6
    known = Calls("K1ABC", "PJ4/K1ABC", "VK3XYZ")
    heard = unpack(pack(text), known)
    words = text.split()
    assert heard.text == text and heard.call == words[0].strip("<>")
    assert heard.grid == (words[1] if len(words) == 3 else "")
    assert heard.power_dbm == int(words[-1])


@pytest.mark.parametrize("text", ["", "K1ABC", "K1ABC FN42 36", "K1ABC FN42 63", "K1ABC ZZ99 30",
                                  "K1ABC/QR 37", "ABCD/K1ABC 37", "YW18FIFA FK60 30",
                                  "<K1ABC> FN42 37"])
def test_what_does_not_fit_is_refused(text):
    with pytest.raises(ValueError):
        pack(text)


def test_values_no_sender_uses_are_refused():
    call = pack(TEXT) >> 22 << 22
    for bits in (call | 65 + 5, call | 32400 << 7 | 64 + 37, (1 << 50) - 1, call | 18000 << 7 | 66,
                 call | 63 - 5):
        with pytest.raises(Impossible):
            unpack(bits, Calls())


def test_the_waveform_is_six_hertz_wide_and_of_constant_amplitude():
    x = sent(TEXT, 1500)
    assert len(x) == 162 * 8192 and np.mean(x ** 2) == pytest.approx(0.5, abs=0.001)
    power = np.abs(np.fft.rfft(x)) ** 2
    hz = np.fft.rfftfreq(len(x), 1 / RATE)
    inside = np.abs(hz - 1500) < 4
    assert power[inside].sum() / power.sum() > 0.97


@pytest.mark.parametrize("rate", [12000, 48000])
def test_a_decode_says_what_was_sent_where_when_and_how_strong(rate):
    [d] = wspr.decode(slot(np.random.default_rng(1), (TEXT, 1462.3, 0.6, -20), rate=rate), rate)
    assert d.message.text == TEXT and d.message.power_dbm == 37
    assert d.hz == pytest.approx(1462.3, abs=0.1)
    assert d.dt_s == pytest.approx(0.6, abs=0.05)
    assert d.snr_db == pytest.approx(-20, abs=1)
    assert d.drift_hz == pytest.approx(0, abs=0.3)


def test_a_message_that_only_just_fits_is_not_sure():
    rng = np.random.default_rng(31)
    strong = [d.sure for _ in range(3) for d in wspr.decode(slot(rng, (TEXT, 1500, 0, -20)), RATE)]
    weak = [d for _ in range(8) for d in wspr.decode(slot(rng, (TEXT, 1500, 0, -29.5)), RATE)]
    assert strong == [True] * 3
    assert weak and not all(d.sure for d in weak)


@pytest.mark.parametrize("text,plain", [("3DA0RU KG53 37", "3D0RU"), ("3XA1A IJ39 37", "QA1A")])
def test_two_prefixes_go_out_under_ones_no_station_has(text, plain):
    n = pack(text)
    assert unpack(n, Calls()).text == text
    six = plain if plain[2].isdigit() else " " + plain
    out = 0
    for c, letters in zip(six.ljust(6), (" " + ALNUM, ALNUM, ALNUM[:10])):
        out = out * len(letters) + ((ALNUM + " ").index(c) if letters[0] == " " else letters.index(c))
    for c in six.ljust(6)[3:]:
        out = out * 27 + "ABCDEFGHIJKLMNOPQRSTUVWXYZ ".index(c)
    assert n >> 22 == out


def test_the_threshold_is_near_30_db_below_noise():
    rng = np.random.default_rng(2)

    def share(snr, trials):
        return np.mean([TEXT in texts(slot(rng, (TEXT, rng.uniform(1420, 1580),
                                                 rng.uniform(-2, 2), snr))) for _ in range(trials)])
    assert share(-26, 12) == 1
    assert share(-28, 15) >= 0.8
    assert share(-34, 10) <= 0.1


def test_slow_fading_costs_a_few_decibels():
    rng = np.random.default_rng(3)
    heard = [TEXT in texts(slot(rng, (TEXT, 1500, 0, -22), spread_hz=0.2)) for _ in range(15)]
    assert np.mean(heard) >= 0.8


@pytest.mark.parametrize("drift", [-3.5, 1.2, 4.0])
def test_a_drifting_transmitter_decodes(drift):
    n = np.arange(162 * 8192)
    t = n / len(n) - 0.5
    phase = wspr._phase(wspr.symbols(pack(TEXT)), RATE) + (1500 - wspr.CENTRE_HZ) * n / RATE \
        + drift * t ** 2 / 2 * wspr.DURATION_S
    audio = channel.add(channel.noise(np.random.default_rng(4), 120, RATE),
                        np.cos(2 * np.pi * phase), 1, -22, RATE)
    [d] = wspr.decode(audio, RATE)
    assert d.message.text == TEXT
    assert d.drift_hz == pytest.approx(drift, abs=0.4) and d.hz == pytest.approx(1500, abs=0.2)


def test_several_signals_in_one_slot_come_apart():
    said = [("K1ABC FN42 37", 1420, 0.1, -10), ("G8VDQ IO91 37", 1450, 1, -24),
            ("W1AW FN31 40", 1453, -1, -12), ("PJ4/K1ABC 37", 1500, 0.4, -20),
            ("VK3XYZ QF22 33", 1540, 0, -26), ("DL1ABC JO62 23", 1590, 0, 0)]
    assert texts(slot(np.random.default_rng(5), *said)) == [s[0] for s in said]


def test_strong_fading_signals_are_not_also_read_two_tones_away():
    rng = np.random.default_rng(9)
    for _ in range(5):
        said = {f"K{n}ABC FN42 37": 1420 + 20 * n for n in range(8)}
        heard = texts(slot(rng, *((t, hz, rng.uniform(-1, 1), -5) for t, hz in said.items()),
                           spread_hz=0.1))
        assert set(heard) <= set(said) and len(heard) >= 7


def test_a_hashed_callsign_is_named_from_an_earlier_slot():
    rng, calls = np.random.default_rng(6), Calls()
    second = slot(rng, ("<PJ4/K1ABC> FK52UD 37", 1500, 0, -15))
    assert texts(second, calls=calls) == ["<...> FK52UD 37"]
    assert texts(slot(rng, ("PJ4/K1ABC 37", 1500, 0, -15)), calls=calls) == ["PJ4/K1ABC 37"]
    assert texts(second, calls=calls) == ["<PJ4/K1ABC> FK52UD 37"]


def test_noise_carriers_and_silence_say_nothing():
    rng = np.random.default_rng(7)
    for _ in range(15):
        assert texts(channel.noise(rng, 120, RATE)) == []
    carrier = np.cos(2 * np.pi * 1500 * np.arange(120 * RATE) / RATE)
    assert texts(channel.noise(rng, 120, RATE) + carrier) == []
    assert texts(np.zeros(120 * RATE)) == [] and texts(np.zeros(0)) == []


def test_a_signal_with_no_noise_about_it_is_read_once():
    out = np.zeros(120 * RATE)
    x = sent(TEXT, 1512.5) / 2
    out[RATE:RATE + len(x)] = np.round(x * 32768) / 32768
    assert texts(out) == [TEXT]


@pytest.mark.wall_clock
def test_a_slot_decodes_in_a_small_part_of_the_slot():
    rng = np.random.default_rng(8)
    audio = slot(rng, *((f"K{n}ABC FN42 37", 1410 + 18 * n, 0, -18) for n in range(10)))
    wspr.decode(audio, RATE)
    begun = time.perf_counter()
    assert len(wspr.decode(audio, RATE)) == 10
    within(time.perf_counter() - begun, "10 signals", at_most=5)
