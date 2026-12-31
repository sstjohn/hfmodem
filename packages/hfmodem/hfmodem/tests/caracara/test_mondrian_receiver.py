# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Generated overs, with an independent MMSE reference at the true timing and tuning."""
import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.caracara.mondrian import text
from hfmodem.caracara.mondrian.live import Listener
from hfmodem.caracara.mondrian.receiver import Receiver
from hfmodem.caracara.mondrian.sender import Sender
from hfmodem.caracara.mondrian.waveform import FRAME, RATE
from hfmodem.caracara.receiver import Heard

from .mondrian_channels import over


def listen(samples, block=317):
    rx = Listener()
    found = []
    for at in range(0, len(samples), block):
        found.extend(rx.feed(samples[at:at + block]))
    return found + rx.finish()


@pytest.mark.parametrize('db,delay,spread,tune', [
    (-3, 0, 0, -225), (-6, 0, 0, 225), (0, 2, 1, -142), (3, 2, 2, 70), (0, 4, 2, -99.8)])
def test_against_known_channel(db, delay, spread, tune):
    x, ideal = over(11, db, delay, spread, tune=tune, count=64)
    [heard] = listen(x)
    assert heard.locked < .8 and heard.ended
    assert (heard.call, heard.grid) == ('W9SSJ', 'EN63')
    assert abs(np.median([f.offset for f in heard.frames]) - tune) < 1
    assert abs(np.median([f.snr_db for f in heard.frames]) - db) < 2
    errors = []
    for frame in heard.frames:
        i = round((frame.sample - 760) / FRAME)
        assert abs(frame.sample - 760 - i * FRAME) < 40
        assert np.isfinite(frame.log_snr).all()
        errors.append(abs(frame.values - ideal[i]) ** 2)
    assert len(errors) >= 60 and np.sqrt(np.mean(errors)) < .26


def test_call_during_the_over_and_back_to_back_signals():
    sender = Sender(lambda x: x)
    v = np.random.default_rng(44).normal(size=(220, 44, 2)) @ [1, 1j]
    x = sender.send(v, 'K1A')
    rows = []
    rx = Listener(rows.append)
    assert not rx.feed(x[:5 * RATE])
    assert rx.sounding and rx.has_start and rx.pilots_match
    assert rx.call == 'K1A' and rx.grid is None
    assert rx.snr_db > 20 and 4.8 < rx.duration <= 5
    assert len(rx.section(.6).frames) == 5
    y = sender.send(v, 'W9SSJ', 'EN63')
    a, b = rx.feed(np.r_[x[5 * RATE:], y]) + rx.finish()
    assert a.ended and b.ended and a.end < b.start
    assert len(a.frames) == len(b.frames) == 55 and len(rows) == 110
    assert (a.call, b.call, b.grid) == ('K1A', 'W9SSJ', 'EN63')
    [again] = listen(x, 73)
    np.testing.assert_allclose([f.values for f in again.frames], [f.values for f in a.frames], atol=1e-6)


def test_late_entry_from_analytic_samples():
    x, _ = over(51, 5, tune=83.2, count=70)
    rx = Listener()
    y = hilbert(x)[725 + 10 * FRAME + 411:]
    assert not rx.feed(y[:2 * RATE]) and rx.sounding and not rx.has_start
    [heard] = rx.feed(y[2 * RATE:]) + rx.finish()
    assert heard.ended and heard.call == 'W9SSJ' and heard.locked < .5


def test_soft_repeats_add_up():
    x, _ = over(3, -6, 2, 1, tune=-62.3, count=125)
    [heard] = listen(x)
    soft = np.array([f.soft for f in heard.frames[:80]])
    assert text.decode(soft[:40]) is None and text.decode(soft[40:]) is None
    assert text.decode(soft[:40] + soft[40:]) == ('W9SSJ', 'EN63')
    assert heard.call == 'W9SSJ'


@pytest.mark.parametrize('low', [300, 2450])
def test_noise_on_one_side_does_not_pull_the_tuning(low):
    x, _ = over(5, 20, tune=-73.6, lead=16000, count=60)
    noise = np.fft.rfft(np.random.default_rng(6).normal(size=len(x)))
    hz = np.fft.rfftfreq(len(x), 1 / RATE)
    noise = np.fft.irfft(np.where((hz > low) & (hz < low + 400), noise, 0))
    [heard] = listen(x + noise * np.std(x[16000:40000]) / np.std(noise))
    assert heard.ended and heard.call == 'W9SSJ'
    assert abs(np.median([f.offset for f in heard.frames]) + 73.6) < .5


def test_steady_tone_and_loss_of_signal():
    x, _ = over(5, 8, tune=63.2, count=64)
    tone = 3.2 * np.sin(2 * np.pi * 1472.37 * np.arange(len(x)) / RATE)
    noise = np.random.default_rng(6).normal(size=len(x)) * .2
    assert not listen(tone + noise) and not listen(np.zeros(6 * RATE))
    [heard] = listen(x + tone)
    assert heard.ended and heard.call == 'W9SSJ'
    rx = Listener()
    [cut] = rx.feed(np.r_[x[:3 * RATE], noise])
    assert not rx.sounding and not cut.ended and 4 < cut.end < 6
    assert not cut.frames[-1].present and not cut.frames[-1].values.any()


def test_clock_and_tuning_drift():
    x, _ = over(63, 8, drift=.5, tune=-78, count=104)
    scale = 1.00015
    [heard] = listen(np.interp(np.arange(0, len(x), 1 / scale), np.arange(len(x)), x))
    assert heard.ended and heard.call == 'W9SSJ'
    assert abs(heard.frames[-1].sample - (760 + 103 * FRAME) * scale) < 5
    assert abs(heard.frames[-1].offset + 72) < 1


def test_speech_network_contract():
    speech = np.zeros(480 * 49)

    def encoder(samples):
        assert samples is speech
        return np.random.default_rng(4).normal(size=(49, 44, 2)) @ [1, 1j]

    def decoder(values, log_snr):
        assert values.shape == log_snr.shape == (52, 44)
        assert np.iscomplexobj(values) and np.isrealobj(log_snr)
        return np.zeros((156, 20)), np.zeros((156, 128))

    signal = Sender(encoder).send(speech)
    [heard] = Receiver(decoder).hear(signal)
    assert isinstance(heard, Heard) and heard.text is None and heard.ended
    assert heard.features.shape == (156, 20) and heard.spectrum.shape == (156, 128)


def test_a_tuning_step_and_a_fade_keep_the_frame_clock():
    x, _ = over(3, 4, count=100)
    y = hilbert(x) * np.exp(2j * np.pi * 70 * np.maximum(0, np.arange(len(x)) - 4 * RATE) / RATE)
    y[7 * RATE:8 * RATE] = 0
    [heard] = listen(y.real)
    assert heard.ended and heard.call == 'W9SSJ' and len(heard.frames) == 100
    assert abs(heard.frames[45].offset - 70) < 1
    assert abs(heard.frames[-1].offset - 70) < 1


def test_different_arrivals_can_align_on_the_wrong_frequency():
    x, _ = over(204, 6, 4, 2, tune=-115.3, count=125, lead=15942)
    [heard] = listen(x)
    assert heard.ended and heard.call == 'W9SSJ'
    assert abs(np.median([f.offset for f in heard.frames[:20]]) + 115.3) < 1
