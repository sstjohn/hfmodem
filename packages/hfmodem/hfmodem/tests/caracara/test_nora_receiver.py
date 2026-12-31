# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Streaming signal recovery, with no speech model or reference tables."""
import numpy as np
import pytest

from hfmodem.caracara.nora import text
from hfmodem.caracara.nora.live import Listener
from hfmodem.caracara.nora.receiver import Receiver
from hfmodem.caracara.nora.sender import Sender
from hfmodem.caracara.nora.waveform import FRAME, RATE
from hfmodem.caracara.receiver import Heard

from .nora_channels import over
from .test_nora_waveform import tables


def listen(t, samples, block=317):
    rx = Listener(t)
    found = []
    for at in range(0, len(samples), block):
        found.extend(rx.feed(samples[at:at + block]))
    return found + rx.finish()


@pytest.mark.parametrize('db,delay,spread,tune', [
    (-8, 0, 0, 150), (-4, 0, 0, -150), (0, 2, 1, -67.8), (-3, 4, 2, 93.1)])
def test_the_pilot_estimate_is_close_to_the_known_channel(db, delay, spread, tune):
    t = tables(41)
    samples, ideal = over(t, 51, db, delay, spread, tune=tune)
    [heard] = listen(t, samples)
    assert heard.locked < .8
    assert heard.ended and (heard.call, heard.grid) == ('W9SSJ', 'EN63')
    assert abs(np.median([f.offset for f in heard.frames]) - tune) < 1
    assert abs(np.median([f.snr_db for f in heard.frames]) - db) < 2
    errors = []
    for i, frame in enumerate(heard.frames[:40], 1):
        assert abs(frame.sample - 775 - i * FRAME) < 40
        assert np.isfinite(frame.log_snr).all()
        if i != 15:
            errors.append(abs(frame.values - ideal[i]) ** 2)
    assert len(errors) == 39 and np.sqrt(np.mean(errors)) < .36


def test_individually_unreadable_calls_add_up():
    t = tables()
    x, _ = over(t, 100, -8, tune=100.49, lead=1441)
    [heard] = listen(t, x)
    words = [row.soft for row in heard.frames if row.soft is not None]
    assert len(words) >= 3 and all(text.decode(soft) is None for soft in words)
    assert (heard.call, heard.grid) == ('W9SSJ', 'EN63')


@pytest.mark.parametrize('seed,db,delay,spread,tune,skip', [
    (100, 0, 2, 2, 100.49, 321), (1000, 0, 0, 0, 6.42, 580), (1006, 3, 2, 1, -48.92, 577)])
def test_a_late_listener_disambiguates_the_pilot_comb(seed, db, delay, spread, tune, skip):
    t = tables()
    x, _ = over(t, seed, db, delay, spread, tune=tune)
    [heard] = listen(t, x[725 + 5 * FRAME + skip:])
    assert heard.locked < 2.3 and heard.ended and heard.call == 'W9SSJ'
    assert abs(np.median([f.offset for f in heard.frames]) - tune) < 1


@pytest.mark.parametrize('low', [700, 1900])
def test_louder_noise_on_either_side_does_not_pull_the_tuning(low):
    t = tables()
    x, _ = over(t, 5, 20, lead=16000)
    noise = np.fft.rfft(np.random.default_rng(6).normal(size=len(x)))
    hz = np.fft.rfftfreq(len(x), 1 / RATE)
    noise = np.fft.irfft(np.where((hz > low) & (hz < low + 400), noise, 0))
    [heard] = listen(t, x + noise * np.std(x[16000:40000]) / np.std(noise))
    assert heard.ended and heard.call == 'W9SSJ'
    assert abs(np.median([f.offset for f in heard.frames])) < 1


def test_timing_and_tuning_follow_drift():
    t = tables()
    x, _ = over(t, 31, 5, tune=73, drift=.45, count=120)
    scale = 1.00015
    samples = np.interp(np.arange(0, len(x), 1 / scale), np.arange(len(x)), x)
    [heard] = listen(t, samples)
    assert heard.ended and heard.call == 'W9SSJ'
    assert abs(heard.frames[-1].sample - (775 + 124 * FRAME) * scale) < 8
    assert abs(heard.frames[-1].offset - 79.5) < 1.5


def test_carrier_and_noise():
    t = tables()
    x, _ = over(t, 4, 8)
    line = 3.2 * np.sin(2 * np.pi * 1472.37 * np.arange(len(x)) / RATE)
    [heard] = listen(t, x + line)
    assert heard.ended and heard.call == 'W9SSJ'
    assert not listen(t, line + .2 * np.random.default_rng(7).normal(size=len(x)))
    assert not listen(t, np.zeros(40 * FRAME))


def test_streaming_gaps_and_end():
    t = tables()
    x, _ = over(t, 7, 10)
    rows = []
    rx = Listener(t, rows.append)
    assert not rx.feed(x[:20 * FRAME])
    assert rx.sounding and len(rows) >= 16
    assert rx.snr_db == pytest.approx(10, abs=1.5)
    assert rows[14].kind == 'id' and not rows[14].values.any()
    assert np.all(rows[14].log_snr == -2.)
    [heard] = rx.feed(x[20 * FRAME:])
    assert heard.ended and not rx.sounding
    assert [f.kind for f in rows[-4:]] == ['end'] * 4
    assert not rows[-4].values.any()
    for frame in rows[-3:]:
        np.testing.assert_allclose(frame.values, np.tile(rows[-5].values[-1], (4, 1)))
    [a, b] = listen(t, np.tile(x, 2), block=FRAME * 10)
    np.testing.assert_allclose([f.values for f in a.frames], [f.values for f in rows], atol=1e-6)
    assert a.end < b.start and b.ended


def test_the_next_start_can_follow_immediately():
    t = tables()
    sender = Sender(t, lambda speech: speech)
    v = np.random.default_rng(25).normal(size=(60, 19, 2)) @ np.array([1, 1j])
    first, second = sender.send(v, 'K1A'), sender.send(v, 'W9SSJ')
    a, b = listen(t, np.r_[np.zeros(630), first, second])
    assert a.ended and b.ended and (a.call, b.call) == ('K1A', 'W9SSJ')
    assert b.start == pytest.approx((630 + len(first) + 50) / RATE, abs=.001)


def test_lost_end_and_missing_frames():
    t = tables()
    x, _ = over(t, 7, 0)
    rx = Listener(t)
    [heard] = rx.feed(np.r_[x[:21 * FRAME], np.zeros(4 * RATE)])
    assert not rx.sounding and not heard.ended
    assert heard.frames[-1].kind == 'missing'
    assert not heard.frames[-1].values.any() and np.all(heard.frames[-1].log_snr == -2)


def test_speech_network_contract():
    t = tables()
    speech = np.zeros(480 * 49)

    def encoder(samples):
        assert samples is speech
        return np.random.default_rng(4).normal(size=(49, 19, 2)) @ np.array([1, 1j])

    def decoder(values, log_snr):
        assert values.shape == log_snr.shape == (68, 19)
        assert np.iscomplexobj(values) and np.isrealobj(log_snr)
        return np.zeros((204, 20)), np.zeros((204, 128))

    signal = Sender(t, encoder).send(speech, 'K1A')
    [heard] = Receiver(t, decoder).hear(signal)
    assert isinstance(heard, Heard) and heard.text == 'K1A' and heard.ended
    assert heard.features.shape == (204, 20) and heard.spectrum.shape == (204, 128)
