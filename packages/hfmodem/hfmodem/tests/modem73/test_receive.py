# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest
from scipy import fft, signal

from hfmodem.modem73 import MODES, Receiver, encode


@pytest.mark.parametrize("key,hz,offset", [
    ("O144", 27.75, 9590), ("O54", -50, 987), ("O32", 50, 1379),
    ("R12", 32.5, 9599), ("R11", -50, 9600), ("R8", 50, 4777),
    ("M0", 50, 509), ("M1", -50, 71), ("M2", -39, 733), ("M3", 50, 73),
])
def test_stream(key, hz, offset):
    data = np.random.default_rng(72).bytes(MODES[key].size)
    x = encode(key, data, "k9a-1/b")
    shifted = signal.hilbert(x)*np.exp(2j*np.pi*hz*np.arange(len(x))/48000)
    samples = np.pad(shifted.real, (offset, 0))
    rx = Receiver()
    frames = []
    for start in range(0, len(samples), 2081):
        frames.extend(rx.feed(samples[start:start+2081]))
    frame, = frames
    assert frame.format == key
    assert frame.call == ("K9A-1/B" if key.startswith("O") else None)
    assert frame.payload == data
    assert frame.time == pytest.approx(len(samples)/48000, abs=.05)
    assert rx.busy


@pytest.mark.parametrize("key,first", [("R7", "R6"), ("R2", "R1")])
def test_first_copy(key, first):
    data = b"payload".ljust(MODES[key].size, b"\0")
    rx = Receiver()
    x = encode(key, data)
    cut = MODES[first].samples-1800
    frame, = rx.feed(x[:cut])
    assert frame.format == first
    assert frame.payload == data
    assert rx.busy_until >= len(x)/48000
    assert not rx.feed(x[cut:])
    assert rx.busy
    assert not rx.feed(np.zeros(72000))
    assert not rx.busy


@pytest.mark.parametrize("key,db", [("M0", -6), ("R12", 3), ("R8", -3), ("O16", 6)])
def test_noise_reference(key, db):
    rng = np.random.default_rng(500)
    data = rng.bytes(MODES[key].size)
    x = encode(key, data, "K1ABC")
    noise = np.sqrt(8*np.mean(x*x)*10**(-db/10))
    y = np.pad(x, (24000, 48000))
    frame, = Receiver().feed(y+rng.normal(0, noise, len(y)))
    assert frame.payload == data
    assert frame.snr == pytest.approx(db, abs=2)


def test_fading_ofdm_does_not_deliver_spurious_mfsk():
    rng = np.random.default_rng([730025, ord("O"), 163, 14])
    data = rng.bytes(MODES["O163"].size)
    x = encode("O163", data, "N0CALL")
    n = len(x)
    rng.normal(size=n+72000)
    analytic = signal.hilbert(x, fft.next_fast_len(n+192))[:n]
    t = np.arange(0, n+1200, 1200)
    y = np.zeros(n)
    for delay in (0, 96):
        frequencies = rng.normal(0, .5, 64)
        weights = (rng.normal(size=64)+1j*rng.normal(size=64))/16
        taps = np.exp((2j*np.pi/48000)*np.outer(t, frequencies)) @ weights
        gain = np.interp(np.arange(n-delay), t, taps)
        y[delay:] += (gain*analytic[:n-delay]).real
    noise = rng.normal(size=n+72000)*np.sqrt(8*np.mean(x*x))
    frames = Receiver().feed(np.pad(y, (24000, 48000)) + noise*10**(-24/20))
    for frame in frames:
        assert frame.format == "O163"
        assert frame.payload == data


def test_ofdm_postamble_and_zero_word():
    from hfmodem.modem73.polar import whiten

    data = whiten(bytes(32))
    x = encode("O144", data, "W9ABC", postamble=True)
    frame, = Receiver().feed(x)
    assert frame.payload == data
    assert frame.call == "W9ABC"


def test_short_frame_end_clears_longer_reservation():
    x = encode("R6", b"end")
    rx = Receiver()
    frame, = rx.feed(x)
    assert frame.format == "R6"
    assert rx.busy_until == pytest.approx(rx.time + 1, abs=.05)
    assert not rx.feed(np.zeros(60000))
    assert not rx.busy
