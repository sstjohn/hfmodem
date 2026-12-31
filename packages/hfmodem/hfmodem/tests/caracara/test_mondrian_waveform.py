# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.caracara.mondrian import text, waveform as w
from hfmodem.caracara.mondrian.sender import Sender


def test_interleaved_station_block():
    info = [int(b) for b in '000001100000011011011110100101010000101101100000011001']
    window = np.array([(info[-6:] + info)[i:i + 7] for i in range(54)])
    taps = np.array([[1, 0, 1, 1, 0, 1, 1], [1, 1, 1, 1, 0, 0, 1]])
    sync = [1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1]
    bits = text.encode('W1AW', 'FN31')
    order = np.arange(120) * 49 % 120
    np.testing.assert_array_equal(bits.ravel()[order], np.r_[sync, (window @ taps.T % 2).ravel()])
    for shift in range(40):
        assert text.decode(1. - 2 * np.roll(bits, shift, axis=0)) == ('W1AW', 'FN31')
    info[-1] ^= 1
    window = np.array([(info[-6:] + info)[i:i + 7] for i in range(54)])
    bits.ravel()[order[12:]] = (window @ taps.T % 2).ravel()
    assert text.decode(1. - 2 * bits) is None
    assert text.decode(1. - 2 * text.encode()) is None


def test_chirps_and_data():
    v = np.exp(1j * np.arange(164 * 44)).reshape(-1, 44)
    x = w.cells(2 * v, 'K1A')
    bits = text.encode('K1A')
    k = np.arange(47)
    for i, pilot in enumerate(x[::5]):
        np.testing.assert_allclose(pilot, np.exp(-1j * (-1) ** i * np.pi * k * (k + 1) / 47))
    for row in x[-2:]:
        np.testing.assert_allclose(row, np.exp(-2j * np.pi * k * (k + 1) / 47))
    for i in range(41):
        for j in range(4):
            row = x[5 * i + j + 1]
            slow = [5 + 3 * j + 15 * a for a in range(3)]
            np.testing.assert_allclose(np.delete(row, slow), v[4 * i + j])
            np.testing.assert_array_equal(row[slow], 1. - 2 * np.roll(bits[i % 40], -j))


def test_over_envelope_and_filter_tail():
    values = np.random.default_rng(7).normal(size=(397, 44, 2)) @ [1, 1j]
    sender = Sender(lambda x: x)
    samples = sender.send(values, 'K1A')
    assert len(samples) == 100 * 960 + 3 * 192 + 4 + 70 and np.isrealobj(samples)
    power = abs(hilbert(samples)) ** 2
    assert power.mean() == pytest.approx(1., abs=.05)
    assert np.quantile(power, .999) < 2.3 * power.mean()
    assert np.quantile(abs(hilbert(sender.send(values, peak_db=6.))) ** 2, .999) > 3.
    with pytest.raises(ValueError):
        sender.send(values[:, :-1])
