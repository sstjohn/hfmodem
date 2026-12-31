# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Generated signals only, with arbitrary block boundaries."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.caracara import waveform as rade
from hfmodem.caracara.mondrian import waveform as mondrian
from hfmodem.caracara.nora import Tables, waveform as nora
from hfmodem.caracara.pace import text, waveform as w
from hfmodem.caracara.pace.live import Listener
from hfmodem.caracara.pace.receiver import Receiver
from hfmodem.caracara.pace.sender import Sender
from hfmodem.caracara.receiver import Heard

from .pace_channels import over


def listen(x, block=317):
    rx = Listener()
    found = []
    for at in range(0, len(x), block):
        found.extend(rx.feed(x[at:at + block]))
    return found + rx.finish()


def voice(count):
    return np.exp(2j * np.pi * np.random.default_rng(79).random((count * 4, 14)))


@pytest.mark.parametrize('db,delay,spread,tune,limit', [
    (-8, 0, 0, -104.7, .24), (-5, 0, 0, 130.6, .2), (0, .5, .1, -108.1, .27),
    (0, 1, .5, 93., .42), (0, 2, 1, 77.3, .57), (3, 6, 1, -63.4, .51)])
def test_against_known_channel(db, delay, spread, tune, limit):
    x, ideal = over(5, db, delay, spread, tune=tune, count=55, ppm=50)
    [heard] = listen(x)
    assert heard.locked < .5 and heard.ended and heard.call == 'W9SSJ'
    frames = heard.frames[2:-2]
    assert len(frames) == 55
    assert abs(np.median([f.offset for f in frames]) - tune) < .8
    assert abs(np.median([f.snr_db for f in frames]) - db) < 2
    assert all(f.values.shape == f.log_snr.shape == (4, 14) for f in frames)
    assert np.isfinite([f.log_snr for f in frames]).all()
    assert np.sqrt(np.mean(abs(np.array([f.values for f in frames]) - ideal) ** 2)) < limit


@pytest.mark.parametrize('delay,spread', [(1, .5), (2, 1)])
def test_strong_fading_pilots(delay, spread):
    x, ideal = over(88, 10, delay, spread, tune=-81.25, count=85, ppm=50)
    [heard] = listen(x)
    assert heard.ended and heard.call == 'W9SSJ'
    frames = heard.frames[2:-2]
    assert len(frames) == len(ideal)
    assert np.sqrt(np.mean(abs(np.array([f.values for f in frames]) - ideal) ** 2)) < .25
    assert .8 < np.mean([f.log_snr for f in frames]) < 1.5


def test_concentrated_voice_phases_survive_line_removal():
    # A run of similar phases puts a strong narrow line in the speech itself.
    values = np.exp(1j * np.random.default_rng(23).uniform(-1.75, 1.75, (200, 14)))
    [heard] = listen(w.modulate(w.cells(values, 'W9SSJ')))
    assert heard.ended and heard.call == 'W9SSJ'
    got = np.concatenate([f.values for f in heard.frames[2:-2]])
    assert got.shape == values.shape
    assert np.sqrt(np.mean(abs(got - values) ** 2)) < .18


def test_live_call_pause_grid_and_two_overs():
    v = voice(200)
    a = w.modulate(w.cells(v, 'W9SSJ', 'EN63', pauses=np.ones(200)))
    b = w.modulate(w.cells(v[:40], 'VK2AAA/P'))
    rows = []
    rx = Listener(rows.append)
    assert not rx.feed(a[:40000])
    assert rx.sounding and rx.has_start and rx.pilots_match and rx.call == 'W9SSJ'
    assert rx.duration == pytest.approx(4.92, abs=.1) and rx.snr_db > 20
    assert len(rx.section(.6).frames) == 5
    first, second = rx.feed(np.r_[a[40000:], b]) + rx.finish()
    assert first.ended and second.ended and first.end < second.start
    assert len(rows) == len(first.frames) + len(second.frames)
    assert first.grid == 'EN63' and second.call == 'VK2AAA/P'
    assert [i for i, f in enumerate(first.frames) if f.kind == 'id'] == [0, 1, 2, 86, 170, 200, 201]
    assert not rows[0].values.any()
    np.testing.assert_allclose(rows[86].values, rows[85].values)
    _, again = listen(np.r_[a, b], 73)
    np.testing.assert_allclose([f.values for f in again.frames], [f.values for f in second.frames], atol=1e-5)


@pytest.mark.parametrize('delay,spread', [(0, 0), (2, 3)])
def test_late_entry(delay, spread):
    x, _ = over(11, 0, delay, spread, tune=100.4, count=80, ppm=50)
    rx = Listener()
    stream = hilbert(x)[12347:]
    assert not rx.feed(stream[:32000])
    assert rx.sounding and not rx.has_start
    [part] = rx.feed(stream[32000:]) + rx.finish()
    assert part.ended and part.call == 'W9SSJ'
    assert abs(np.median([f.offset for f in part.frames]) - 100.4) < 1.


def test_a_stronger_station_takes_the_lock_from_a_hidden_one():
    first, _ = over(4, 12, count=160)
    second, ideal = over(5, 12, count=200)
    x = np.zeros(8 * w.RATE + len(second), complex)
    x[:len(first)] += first
    x[8 * w.RATE + 517:] += 8 * second[:-517]
    found = listen(x)
    last = found[-1]
    assert last.call == 'W9SSJ' and last.ended
    assert last.end - last.start > .8 * len(ideal) * .12


def test_bursts_and_break():
    v = voice(40)
    [part] = listen(w.modulate(w.cells(v, 'W9SSJ/P', burst=True, closing=False)))
    assert part.call == 'W9SSJ/P' and len(part.frames) == 40
    a, b = text.numbers('W1AW/P')
    [part] = listen(w.modulate(np.r_[w.cells(v), text.burst(a), text.burst(b)]))
    assert part.call == 'W1AW/P' and len(part.frames) == 40
    pause = np.arange(40) >= 10
    before, after = listen(w.modulate(w.cells(v, 'K1A', pauses=pause, pause_burst=True)))
    assert before.call == after.call == 'K1A'
    assert before.ended and after.ended
    assert after.start - before.end == pytest.approx(1.2, abs=.002)


def test_soft_combination_and_insufficient_evidence():
    rng = np.random.default_rng(70)
    row = text.encode(6319593)
    noise = rng.normal(size=(56, 2)) @ [1, 1j]
    noise[text.MARK] = 0
    station = text.Station()
    for sign in (1, -1):
        x = row + 2 * sign * noise
        assert text.decode(x) is None
        station.identify(SimpleNamespace(values=x.reshape(14, 4).T), True)
    assert station.call == 'W1AW'
    row[text.MARK] = 0
    station = text.Station()
    assert not station.identify(SimpleNamespace(values=row.reshape(14, 4).T), False)
    assert not station.call


@pytest.mark.parametrize('low', [600, 1900])
def test_tone_uneven_noise_and_drift(low):
    x, _ = over(63, 8, drift=.5, tune=-78, count=104, ppm=150)
    noise = np.fft.rfft(np.random.default_rng(6).normal(size=len(x)))
    hz = np.fft.rfftfreq(len(x), 1 / w.RATE)
    noise = np.fft.irfft(np.where((hz > low) & (hz < low + 400), noise, 0), n=len(x))
    tone = 3.2 * np.sin(2 * np.pi * 1472.37 * np.arange(len(x)) / w.RATE)
    [part] = listen(x + tone + noise * np.std(x) / np.std(noise))
    assert part.ended and part.call == 'W9SSJ'
    assert abs(part.frames[-1].sample - (725 + 109 * w.FRAME) * 1.00015) < 8
    assert abs(part.frames[-1].offset + 72) < 1.


def test_truncated_recording_and_loss():
    x, _ = over(5, 8, count=45)
    rx = Listener()
    [part] = rx.feed(np.r_[x[:24000], np.zeros(4 * w.RATE)])
    assert not part.ended and not rx.sounding and 4 < part.end < 6
    assert not part.frames[-1].present and not part.frames[-1].values.any()
    [short] = listen(x[:24000])
    assert not short.ended and 2.8 < short.end < 3.1
    assert not listen(np.random.default_rng(6).normal(size=12 * w.RATE))


def test_other_voice_modes_do_not_open_the_listener():
    draw = np.random.default_rng(502)

    def rows(width):
        return draw.normal(size=(200, width, 2)) @ [1, 1j]

    for x in (rade.modulate(rows(28)).real, nora.modulate(nora.cells(Tables(), rows(19), 'W1AW')),
              mondrian.modulate(mondrian.cells(rows(44), 'W1AW'))):
        rx = Listener()
        for i in range(0, len(x), w.FRAME):
            assert not rx.feed(x[i:i + w.FRAME])
            assert not rx.sounding
        assert not rx.finish()


def test_speech_network_contract():
    speech = np.zeros(480 * 49)

    def encoder(samples):
        assert samples is speech
        return voice(13)[:49]

    def decoder(values, log_snr):
        assert values.shape == log_snr.shape == (52, 14)
        assert np.iscomplexobj(values) and np.isrealobj(log_snr)
        return np.zeros((156, 20)), np.zeros((156, 128))

    x = Sender(encoder).send(speech)
    [heard] = Receiver(decoder).hear(x)
    assert isinstance(heard, Heard) and heard.text is None and heard.ended
    assert heard.features.shape == (156, 20) and heard.spectrum.shape == (156, 128)
