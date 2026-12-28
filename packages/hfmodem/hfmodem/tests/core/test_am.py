# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Synchronous listening off a USB passband."""
import numpy as np
import pytest

from hfmodem.core.am import RATE, SIZE, CleanVoice, Receiver


def tone(t, hz):
    return np.cos(2 * np.pi * hz * t)


def level(x, hz):
    t = np.arange(len(x)) / RATE
    return 2 * abs(np.mean(x * np.exp(-2j * np.pi * hz * t)))


@pytest.mark.parametrize('carrier', [300, 851, 1500, 2183, 2700])
def test_the_available_sides_add_up_to_the_same_modulation(carrier):
    t = np.arange(2 * RATE) / RATE
    air = tone(t, carrier)
    for hz in (60, 100, 400, 1000, 1150, 1250, 1500):
        for side in (carrier - hz, carrier + hz):
            if 300 <= side <= 3000:
                air += .1 * tone(t, side)
    receiver = Receiver()
    y = receiver.push(.08 * air)[-RATE:]
    assert receiver.carrier == pytest.approx(carrier, abs=.25)
    for hz in (60, 100):
        assert level(y, hz) < .001
    for hz in (400, 1000, 1150, 1250, 1500):
        if carrier - hz >= 300 or carrier + hz <= 3000:
            assert level(y, hz) == pytest.approx(.07, rel=.04)


def test_drift_delay_and_block_boundaries():
    t = np.arange(5 * RATE) / RATE
    audio = .4 * tone(t, 743) + .15 * tone(t, 358)
    phase = 2 * np.pi * (1497 * t + .7 * t**2)
    air = (.12 + .07 * np.sin(4 * t)) * (1 + audio) * np.cos(phase)
    whole = Receiver().push(air)
    receiver = Receiver()
    parts = []
    for block in np.split(air, np.arange(0, len(t), 137)):
        parts.append(receiver.push(block))
        assert len(parts[-1]) == len(block)
    np.testing.assert_allclose(np.concatenate(parts), whole, atol=1e-6)
    assert SIZE / RATE < .4
    np.testing.assert_allclose(whole[SIZE + RATE:], .35 * audio[RATE:-SIZE], atol=.002)


def test_a_fade_holds_the_reference_without_turning_up_the_noise_then_releases_it():
    t = np.arange(RATE) / RATE
    air = .12 * (1 + .5 * tone(t, 600)) * tone(t, 1502)
    rx = Receiver()
    noise = np.random.default_rng(7).normal(0, .003, len(t))
    assert not rx.push(noise).any() and rx.carrier is None
    rx.push(air)
    quiet = rx.push((air * .0001 + noise)[:RATE // 2])
    assert rx.carrier == pytest.approx(1502, abs=.3)
    assert np.std(quiet[2 * SIZE:]) < .01
    assert level(rx.push(air)[-RATE // 2:], 600) == pytest.approx(.175, rel=.02)
    rx.push(np.zeros(2 * RATE))
    assert rx.carrier is None
    rx.push(tone(t, 750))
    assert rx.carrier == pytest.approx(750, abs=.1)


def test_a_short_tick_opens_the_gain_between_quiet_stretches():
    t = np.arange(RATE) / RATE
    tick = .65 * tone(t, 1000) * ((t >= .5) & (t < .505))
    air = .12 * (1 + tick) * tone(t, 1500)
    y = Receiver().push(air + np.random.default_rng(2).normal(0, .003, len(t)))[SIZE:]
    assert np.max(abs(y[RATE // 2:RATE // 2 + 40])) > .19
    assert np.std(y[2000:3200]) < .006


def test_a_receiver_skirt_is_measured_off_the_noise():
    t = np.arange(15 * RATE) / RATE
    x = .1 * (tone(t, 1500) + .2 * tone(t, 3000))
    x += np.random.default_rng(1).normal(0, .003, len(t))
    hz = np.fft.rfftfreq(len(x), 1 / RATE)
    x = np.fft.irfft(np.fft.rfft(x) / 6 ** np.clip((hz - 2300) / 700, 0, 1))
    y = Receiver().push(x)
    assert level(y[-RATE:], 1500) == pytest.approx(.14, rel=.25)


def test_clean_voice_rejects_band_edges_and_a_persistent_whistle_but_keeps_short_notes():
    t = np.arange(2 * RATE) / RATE
    whistle = tone(t, 1147)
    syllable = tone(t, 1350) * (((t * 3) % 1) < .5)
    air = .05 * (tone(t, 100) + whistle + syllable + tone(t, 3400))
    rx = CleanVoice()
    blocks = np.split(air, np.arange(51, len(t), 333))
    parts = [rx.push(x) for x in blocks]
    assert list(map(len, parts)) == list(map(len, blocks))
    y = np.concatenate(parts)
    np.testing.assert_allclose(y, CleanVoice().push(air), atol=1e-6)
    assert not y[:SIZE].any()
    assert level(y[SIZE:SIZE+1600], 1147) > .04
    tail = y[-RATE:]
    assert level(tail, 1350) > .04
    for hz in (100, 1147, 3400):
        assert level(tail, hz) < .005


def test_clean_voice_reduces_noise_and_holds_the_gain_during_a_fade():
    t = np.arange(RATE) / RATE
    noise = np.random.default_rng(3).normal(0, .002, len(t))
    rx = CleanVoice()
    quiet = rx.push(noise)[-RATE//2:]
    # At maximum gain, quieter than band limiting alone.
    assert .008 < quiet.std() < .018
    voice = .2 * tone(t, 600 + 30*t)
    loud = rx.push(voice)
    assert .06 < loud.std() < .25
    assert rx.push(noise)[2*SIZE:].std() < .005
    assert rx.push(voice / 10)[2*SIZE:].std() < .05
    assert rx.push(np.tile(voice / 10, 10))[-RATE:].std() > .08
    assert np.max(abs(rx.push(voice * 5))) <= 1


def test_a_noisy_carrier_stays_notched():
    t = np.arange(4 * RATE) / RATE
    x = .04 * tone(t, 913) + np.random.default_rng(1).normal(0, .05, len(t))
    y = CleanVoice().push(x)[RATE:]
    assert level(y, 913) / y.std() < .08
