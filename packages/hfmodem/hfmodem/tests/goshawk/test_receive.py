# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Simulated 3 kHz SNR relative to average transmitted signal power."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import hilbert, resample

from hfmodem.goshawk.framing import FRONT_SAMPLES
from hfmodem.goshawk.modes import MODES, CONTROL
from hfmodem.goshawk.receive import Start, acquire, demodulate, receive
from hfmodem.goshawk.station_runtime import Receiver, modulate
from hfmodem.goshawk.wave import Block, Burst


def channel(signal, db, seed, hz=100, ppm=85, fade=True):
    rng = np.random.default_rng(seed)
    wave = hilbert(resample(signal, round(len(signal)*(1+ppm*1e-6))))
    t = np.arange(len(wave))/8000
    if fade:
        wave *= .87+.32*np.exp(2j*np.pi*.57*t)
        wave[9:] += .23*wave[:-9]*np.exp(-2j*np.pi*.41*t[9:])
    audio = (wave*np.exp(2j*np.pi*hz*t)).real
    noise = np.std(audio)*10**(-db/20)*np.sqrt(4000/3000)
    audio = np.pad(audio, (int(rng.integers(200, 1400)), 320))
    return audio+noise*rng.normal(size=len(audio))


def trial(mode, double=False):
    data = Block(bytes(i % 256 for i in range(mode.size)), 6543)
    return Burst(mode, (Block(bytes(i % 256 for i in range((mode if mode.frames else CONTROL).size)), 1234), data),
                 double=double and not mode.frames)


def matches(tx, samples):
    rx = receive(samples)
    return rx and rx.header == tx.header and all(
        rx.read(i)[:2] == (b.payload, b.mask) for i,b in enumerate(tx.blocks))


def streamed(samples):
    receiver = Receiver()
    return [rx for i in range(0, len(samples), 80) for rx in receiver.feed(samples[i:i+80])]


@pytest.mark.parametrize('rec', [40, 30, 9, 11, 49, 29])
@pytest.mark.parametrize('hz', [-100, -23.5, 100])
def test_connected_preamble(rec, hz):
    tx = replace(trial(MODES[rec]), front=False)
    samples = channel(modulate(tx), 28, rec, hz=hz, ppm=0, fade=False)
    assert not streamed(samples)
    receiver = Receiver()
    rx, = [r for i in range(0, len(samples), 137)
           for r in receiver.feed(samples[i:i+137], connected=True)]
    assert rx.header == tx.header and rx.header.samples == tx.samples
    assert rx.offset == pytest.approx(hz, abs=.2)
    assert rx.snr == pytest.approx(28, abs=2)
    assert [rx.read(i)[:2] for i in range(2)] == [(b.payload, b.mask) for b in tx.blocks]


@pytest.mark.parametrize('rec, db', [(30, -6), (9, -6), (11, -2)])
@pytest.mark.parametrize('hz', [-100, 100])
def test_faded_preamble_matches_front(rec, db, hz):
    tx = trial(MODES[rec])
    wave = modulate(tx)
    samples = channel(wave, db, rec, hz, ppm=0)
    at = len(samples)-320-len(wave)
    # At the decoding threshold one of the two words can be lost even
    # with the opening tones. Both placements must recover the same words.
    expected = {(9, -100): [False, True], (11, -100): [True, False]}
    for full in (True, False):
        signal = samples if full else np.r_[samples[:at], samples[at+FRONT_SAMPLES:]]
        receiver = Receiver()
        rx, = [r for i in range(0, len(signal), 160)
               for r in receiver.feed(signal[i:i+160], connected=True)]
        assert rx.header == replace(tx.header, front=full)
        decoded = [rx.read(i)[:2] == (b.payload, b.mask) for i, b in enumerate(tx.blocks)]
        assert decoded == expected.get((rec, hz), [True, True])


def test_shortest_answer_and_following_front():
    tx = Burst(MODES[49], (Block(b'test', 1234),), front=False)
    receiver = Receiver()
    first, = receiver.feed(tx.render(), connected=True)
    assert first.header == tx.header
    assert first.read(0)[:2] == (b'test', 1234)
    full = replace(tx, front=True)
    second, = receiver.feed(full.render(), connected=True)
    assert second.header == full.header
    assert second.read(0)[:2] == (b'test', 1234)


def test_end_of_contact_releases_preamble_lock():
    wave = replace(trial(MODES[9]), front=False).render()
    receiver = Receiver()
    assert not list(receiver.feed(wave[:5000], connected=True))
    assert receiver.start and not receiver.start.header.front
    assert not list(receiver.feed(wave[5000:]))
    assert receiver.start is None


def test_connected_noise_and_carrier():
    rng = np.random.default_rng(300)
    receiver = Receiver()
    for level in (0, 1, 10):
        t = np.arange(8*8000)
        samples = rng.normal(size=len(t))+level*np.cos(2*np.pi*1525*t/8000)
        for chunk in np.split(samples, 400):
            assert not list(receiver.feed(chunk, connected=True))
            assert receiver.start is None or receiver.start.header is None


@pytest.mark.parametrize('rec', [3, 5, 1, 7, 40, 31, 9, 49, 11])
def test_stream_start_times(rec):
    mode = MODES[rec]
    block = Block(bytes((mode if mode.frames else CONTROL).size), 1234)
    tx = Burst(mode, (block,))
    wave = modulate(tx)
    rng = np.random.default_rng(rec)
    noise = rng.normal(0, wave.std()*.1*np.sqrt(4/3), len(wave)+3200)
    missed = []
    for phase in np.arange(60)*Receiver.step//60:
        at = 1600+phase
        samples = noise.copy()
        samples[at:at+len(wave)] += wave
        heard = streamed(samples)
        if len(heard) != 1 or heard[0].header != tx.header or heard[0].read(0)[:2] != (block.payload, block.mask):
            missed.append(int(phase))
    assert not missed


@pytest.mark.parametrize('rec', [3, 2, 5, 1])
def test_rejected_front_before_tone_sync(rec):
    tx = Burst(MODES[rec], (Block(bytes(20), 1234),))
    wave = modulate(tx)
    rng = np.random.default_rng(45)
    at = 1600+int(rng.integers(800))
    samples = rng.normal(0, wave.std()*.1*np.sqrt(4/3), len(wave)+3200)
    samples[at:at+len(wave)] += wave
    front = acquire(samples[1200:7200])
    assert front.band == 2400
    assert 0 < at-(1200+front.at) < Receiver.step
    receiver = Receiver()
    heard = [rx for i in range(0, len(samples), 800) for rx in receiver.feed(samples[i:i+800])]
    assert [rx.header for rx in heard] == [tx.header]
    assert heard[0].read(0)[:2] == (bytes(20), 1234)


def test_stream_keyed_carrier():
    t = np.arange(8*8000)
    signal = np.cos(2*np.pi*1500*t/8000)*(t % 6400 < 4000)
    receiver = Receiver()
    for chunk in np.split(signal, 800):
        assert not list(receiver.feed(chunk))
        assert receiver.start is None


def test_stream_missing_preamble():
    wave = Burst(MODES[9], (Block(b''),)*8).render()
    wave[2720:4064] = 0
    receiver = Receiver()
    assert not list(receiver.feed(wave[:6400]))
    assert receiver.start is None


def test_stream_stronger_start_during_truncated_burst():
    first = Burst(MODES[9], (Block(b''),)*8)
    prefix = first.render()[:6000] + np.random.default_rng(8).normal(0, 2, 6000)
    receiver = Receiver()
    assert not list(receiver.feed(prefix))
    assert receiver.start.header == first.header
    tx = Burst(MODES[49], (Block(b'next'),))
    heard = list(receiver.feed(np.r_[np.zeros(1600), tx.render(), np.zeros(320)]))
    assert [rx.header for rx in heard] == [tx.header]
    assert heard[0].read(0)[0] == b'next'


@pytest.mark.parametrize('rec', [40, 31, 9, 11])
@pytest.mark.parametrize('db', [-10, -5, 0, 5, 10, 20])
def test_ofdm_level(rec, db):
    tx = trial(MODES[rec])
    wave = tx.render()
    rng = np.random.default_rng(rec)
    rms = np.sqrt(tx.header.band/100)
    estimates = []
    for _ in range(5):
        noise = rng.normal(0, rms*np.sqrt(4/3)*10**(-db/20), len(wave))
        start = Start(0, tx.header.band, 0, 1, tx.header)
        estimates.append(demodulate(wave+noise, start).snr)
    assert np.median(estimates) == pytest.approx(db, abs=1.5)


@pytest.mark.parametrize('rec', [40, 31, 9, 11, 22])
@pytest.mark.parametrize('db', [-5, 0, 5, 10, 20, 30])
def test_limited_level(rec, db):
    tx = trial(MODES[rec])
    wave = modulate(tx)
    rng = np.random.default_rng(rec)
    readings = []
    for _ in range(9):
        noise = rng.normal(0, wave.std()*np.sqrt(4/3)*10**(-db/20), len(wave))
        start = Start(0, tx.header.band, 0, 1, tx.header)
        readings.append(demodulate(wave+noise, start).snr)
    assert np.median(readings) == pytest.approx(db, abs=1.5)


@pytest.mark.parametrize('rec', [40, 31, 9, 11])
@pytest.mark.parametrize('db', [10, 20])
def test_received_level_with_offset(rec, db):
    tx = trial(MODES[rec])
    rx = receive(channel(modulate(tx), db, rec, hz=-97, ppm=80, fade=False))
    assert rx.header == tx.header
    assert rx.snr == pytest.approx(db, abs=1.5)


def test_high_rate_two_path_fading():
    mode = MODES[20]
    tx = Burst(mode, tuple(Block(bytes([i])*mode.size, 1234+i) for i in range(5)))
    wave = hilbert(modulate(tx))
    t = np.arange(len(wave))/8000
    echo = np.pad(wave[:-16], (16, 0))*np.exp(-2j*np.pi*.4*t)
    signal = ((wave*np.exp(2j*np.pi*.6*t)+echo)*np.exp(2j*np.pi*101*t)).real/np.sqrt(2)
    noise = np.random.default_rng(0).normal(0, signal.std()*np.sqrt(4/30), len(signal))
    rx = receive(signal+noise)
    assert rx.header == tx.header
    assert rx.snr == pytest.approx(10, abs=1.5)
    for i, block in enumerate(tx.blocks):
        assert rx.read(i)[:2] == (block.payload, block.mask)


def test_carriers_with_gains_of_their_own_are_read():
    mode = MODES[22]
    tx = Burst(mode, tuple(Block(bytes([i])*mode.size, 1234+i) for i in range(3)))
    rng = np.random.default_rng(3)
    wave = np.pad(modulate(tx), (800, 800))
    # A response that changes from carrier to carrier, as no five paths describe.
    spectrum = np.fft.rfft(wave)
    hz = np.fft.rfftfreq(len(wave), 1/8000)
    at = np.arange(0, 4050, 50)
    ripple = 1+.45*(rng.normal(size=len(at))+1j*rng.normal(size=len(at)))/np.sqrt(2)
    wave = np.fft.irfft(spectrum*(np.interp(hz, at, ripple.real)+1j*np.interp(hz, at, ripple.imag)), len(wave))
    wave += rng.normal(0, wave.std()*10**(-22/20)*np.sqrt(4/3), len(wave))
    rx = receive(wave)
    assert rx.header == tx.header and rx.body > 9
    assert [rx.read(i)[:2] for i in range(3)] == [(b.payload, b.mask) for b in tx.blocks]


def test_weak_versions_combine_across_positions():
    mode = MODES[10]
    payload = bytes(range(mode.size))
    pad = Block(bytes(mode.size), 2345)
    first = Burst(mode, (pad, pad, Block(payload, 1234)))
    retry = Burst(mode, (pad, Block(payload, 1234, 1)))
    x = receive(channel(modulate(first), -8, 0, fade=False))
    y = receive(channel(modulate(retry), -8, 5, hz=-100, ppm=-85, fade=False))
    data, check, prior = x.read(2)
    assert (data, check) != (payload, 1234)
    assert y.read(1, 1)[:2] != (payload, 1234)
    assert y.read(1, 1, prior)[:2] == (payload, 1234)


@pytest.mark.parametrize('rec', sorted(MODES))
def test_fading(rec):
    tx = trial(MODES[rec], True)
    x = channel(tx.render(), 24, rec, (-1)**rec*101, (-1)**(rec//2)*95)
    rx = receive(x)
    assert rx is not None and rx.header == tx.header
    assert abs(rx.offset-(-1)**rec*101) < 3
    for i, block in enumerate(tx.blocks):
        assert rx.read(i)[:2] == (block.payload, block.mask)


@pytest.mark.parametrize('rec, count', [(1, 5), (2, 3), (4, 4), (7, 8)])
def test_long_tone_head_needs_distributed_evidence(rec, count):
    tx = Burst(MODES[rec], (Block(b''),)*(count+1), double=True)
    assert tx.header.samples > 27*8000
    head = 4608 if rec == 7 else 12800
    sync = 2560 if rec == 7 else 5120
    wave = tx.render()[:max(6400, head+320)].copy()
    receiver = Receiver()
    assert not list(receiver.feed(wave))
    assert receiver.start.header == tx.header

    # A few strong hits can outweigh the rest of a disturbed burst.
    cut = sync+(head-sync)//4
    wave[cut:] = np.random.default_rng(rec).normal(0, .3, len(wave)-cut)
    receiver = Receiver()
    assert not list(receiver.feed(wave))
    assert receiver.start is None


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_weak_preamble_with_silent_body():
    tx = trial(MODES[9])
    start = Start(0, tx.header.band, 0, 1, tx.header)
    wave = modulate(tx).astype(float)
    wave[:start.head_end] += np.random.default_rng(17).normal(0, 2., start.head_end)
    wave[start.head_end:] = 0
    assert np.isfinite(demodulate(wave, start).snr)
