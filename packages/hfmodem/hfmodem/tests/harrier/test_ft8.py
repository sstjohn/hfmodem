# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import time

import numpy as np
import pytest

from hfmodem.harrier import eighttone
from hfmodem.harrier import ft8, ldpc
from hfmodem.harrier.calls import Calls
from hfmodem.harrier.message import pack
from hfmodem.tests.harrier import channel
from hfmodem.tests.timing import within

RATE = 12000
TEXT = "CQ K1ABC FN42"


def sent(text, hz, rate=RATE):
    return ft8.waveform(ft8.symbols(pack(text)), hz, rate)


def slot(rng, *signals, rate=RATE, spread_hz=0.0):
    out = channel.noise(rng, ft8.SLOT_S, rate)
    for text, hz, dt, snr in signals:
        x = sent(text, hz, rate)
        if spread_hz:
            x = channel.faded(rng, x, rate, spread_hz, 0.001)
        channel.add(out, x, ft8.START_S + dt, snr, rate)
    return out


def texts(audio, rate=RATE, **kw):
    return [d.message.text for d in ft8.decode(audio, rate, **kw)]


def rate_of(rng, snr, trials, **kw):
    return np.mean([TEXT in texts(slot(rng, (TEXT, rng.uniform(300, 2700), rng.uniform(-1, 1.5), snr),
                                       **kw)) for _ in range(trials)])


def test_symbols_carry_three_costas_arrays_and_gray_coded_bits():
    tones = ft8.symbols(pack(TEXT))
    assert len(tones) == 79
    for start in (0, 36, 72):
        np.testing.assert_array_equal(tones[start:start + 7], [3, 1, 4, 0, 6, 5, 2])
    data = np.concatenate([tones[7:36], tones[43:72]])
    # Table 3 of the article, tone to bits.
    bits = [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)]
    word = np.array([bits[t] for t in data], dtype=np.uint8).reshape(1, 174)
    assert ldpc.FT8.valid(word).all()
    np.testing.assert_array_equal(word[0, :77], pack(TEXT))


def test_the_waveform_is_narrow_and_of_constant_amplitude():
    x = sent(TEXT, 1000)
    assert len(x) == 79 * 1920 and np.abs(x).max() <= 1
    ramp = round(ft8.SYMBOL_S / 8 * RATE)
    assert np.mean(x[ramp:-ramp] ** 2) == pytest.approx(0.5, abs=0.002)
    power = np.abs(np.fft.rfft(x)) ** 2
    hz = np.fft.rfftfreq(len(x), 1 / RATE)
    outside = (hz < 1000 - 12.5) | (hz > 1000 + 7 * 6.25 + 12.5)
    assert power[outside].sum() / power.sum() < 1e-3


@pytest.mark.parametrize("rate", [8000, 12000, 48000])
def test_a_decode_says_what_was_sent_where_when_and_how_strong(rate):
    rng = np.random.default_rng(1)
    [d] = ft8.decode(slot(rng, (TEXT, 1503.2, 0.32, -10), rate=rate), rate)
    assert d.message.text == TEXT
    assert d.hz == pytest.approx(1503.2, abs=0.5)
    assert d.dt_s == pytest.approx(0.32, abs=0.02)
    assert d.snr_db == pytest.approx(-10, abs=1)


@pytest.mark.parametrize("snr", [-20, -15, -5, 5, 15])
def test_the_signal_to_noise_ratio_is_in_2500_hz(snr):
    rng = np.random.default_rng(2)
    got = [d.snr_db for _ in range(8)
           for d in ft8.decode(slot(rng, (TEXT, rng.uniform(400, 2600), 0, snr)), RATE)]
    assert len(got) >= 6
    assert np.mean(got) == pytest.approx(snr, abs=1)


def test_ordinary_signals_decode_and_the_threshold_is_near_21_db_below_noise():
    rng = np.random.default_rng(3)
    assert rate_of(rng, -18, 20) == 1
    assert rate_of(rng, -20, 40) >= 0.7
    assert rate_of(rng, -23, 20) <= 0.1


def test_slow_fading_costs_a_few_decibels():
    assert rate_of(np.random.default_rng(4), -14, 30, spread_hz=0.5) >= 0.8


@pytest.mark.parametrize("dt", [-1.9, -1.0, 2.0, 2.9])
def test_a_clock_that_is_off_still_decodes(dt):
    [d] = ft8.decode(slot(np.random.default_rng(5), (TEXT, 900, dt, -8)), RATE)
    assert d.message.text == TEXT and d.dt_s == pytest.approx(dt, abs=0.02)


@pytest.mark.parametrize("hz_per_minute", [-3, 3])
def test_a_drifting_transmitter_decodes(hz_per_minute):
    x = sent(TEXT, 0)
    t = np.arange(len(x)) / RATE
    phase = ft8.SIGNAL.phase(ft8.symbols(pack(TEXT)), RATE) + 1000 * t + hz_per_minute / 60 * t ** 2 / 2
    audio = channel.add(channel.noise(np.random.default_rng(6), 15, RATE),
                        np.cos(2 * np.pi * phase), 0.5, -14, RATE)
    assert TEXT in texts(audio)


def test_signals_on_top_of_each_other_come_apart():
    rng = np.random.default_rng(7)
    audio = slot(rng, ("CQ K1ABC FN42", 1000, 0.1, 5), ("K1ABC W9XYZ EN37", 1012, -0.1, -8),
                 ("VK3XYZ JA1ABC R-05", 1030, 0.4, -10), ("CQ DX G4ABC IO91", 2000, 0, -17))
    assert texts(audio) == ["CQ K1ABC FN42", "K1ABC W9XYZ EN37", "VK3XYZ JA1ABC R-05",
                            "CQ DX G4ABC IO91"]
    assert len(texts(audio, passes=1)) < 4


def test_a_hashed_callsign_is_named_from_an_earlier_slot():
    rng, calls = np.random.default_rng(8), Calls()
    assert texts(slot(rng, ("CQ PJ4/K1ABC", 700, 0, -5)), calls=calls) == ["CQ PJ4/K1ABC"]
    assert texts(slot(rng, ("<PJ4/K1ABC> W9XYZ -03", 700, 0, -5)), calls=calls) \
        == ["<PJ4/K1ABC> W9XYZ -03"]


def test_noise_carriers_and_silence_say_nothing():
    rng = np.random.default_rng(9)
    for _ in range(40):
        assert texts(channel.noise(rng, 15, RATE)) == []
    carrier = np.cos(2 * np.pi * 1200 * np.arange(15 * RATE) / RATE)
    assert texts(channel.noise(rng, 15, RATE) + carrier) == []
    assert texts(np.zeros(15 * RATE)) == [] and texts(np.zeros(0)) == []


def test_the_last_resort_reads_weak_signals_and_leaves_noise_alone(monkeypatch):
    def count(seed, snr, n=12):
        rng = np.random.default_rng(seed)
        return sum(TEXT in texts(slot(rng, (TEXT, 1500, 0, snr))) for _ in range(n))
    helped = count(8, -21)
    noise = channel.noise(np.random.default_rng(25), 15, RATE)
    # Anything goes here, so only the distance stands between noise and a message.
    assert not ft8.SIGNAL.decode(noise, RATE, lambda word: "anything")
    monkeypatch.setattr(eighttone, "DEEP_DISTANCE", -1)
    assert helped > count(8, -21)
    monkeypatch.setattr(eighttone, "DEEP_DISTANCE", 1)
    assert ft8.SIGNAL.decode(noise, RATE, lambda word: "anything")


def test_the_window_takes_its_slot_from_a_longer_recording():
    rng = np.random.default_rng(10)
    audio = np.concatenate([slot(rng, ("CQ K1ABC FN42", 800, 0, -5)),
                            slot(rng, ("CQ W9XYZ EN37", 900, -1, -5))])
    assert texts(audio) == ["CQ K1ABC FN42"]
    assert texts(audio, start=15 * RATE) == ["CQ W9XYZ EN37"]


@pytest.mark.wall_clock
def test_a_busy_slot_decodes_in_a_small_part_of_the_slot():
    rng = np.random.default_rng(11)
    audio = slot(rng, *((f"K{n % 10}AB{chr(65 + n)} W9XYZ EN37", 300 + 100 * n, 0, rng.uniform(-15, 10))
                        for n in range(24)))
    ft8.decode(audio, RATE)
    begun = time.perf_counter()
    heard = ft8.decode(audio, RATE)
    assert len(heard) == 24
    within(time.perf_counter() - begun, "24 signals", at_most=2)
