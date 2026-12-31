# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.caracara.pace import text, waveform as w
from hfmodem.caracara.pace.sender import Sender


def test_station_words():
    n, = text.numbers('W1AW')
    assert n == 6319593
    assert text.word(n) == 0x606de986d
    assert text.checked(text.word(n) ^ 1) is None
    assert text.checked(text.word(266380232)) is None
    assert text.unpack(266347832 + 8473) == 'EM73'
    a, b = text.numbers('W9SSJ/P')
    assert text.unpack(a) + text.unpack(b) == 'W9SSJ/P '
    with pytest.raises(ValueError):
        text.numbers('W9SSJ/XYZ')
    np.testing.assert_array_equal(text.shifts(n), [9, 9, 5, 3, 2, 14, 6, 4, 1, 2, 5, 8, 14, 15, 10])
    burst = text.burst(n)
    np.testing.assert_allclose(burst[:32], np.exp(-1j * np.pi * ((np.arange(32) - 18) % 32) ** 2 / 32))
    damaged = burst.copy().reshape(15, 32)
    damaged[[1, 7]] = 1.2 * np.roll(damaged[[1, 7]], 4, axis=1)
    assert text.read_burst(damaged) == n
    burst[:160] = 0
    assert text.read_burst(burst) == n


def test_newest_bit_at_top():
    bits = [int(c) for c in f'{0x606de986d:040b}']
    windows = np.array([(bits[-6:] + bits)[i:i + 7][::-1] for i in range(40)])
    taps = [[1, 0, 1, 1, 0, 1, 1], [1, 1, 1, 1, 0, 0, 1]]
    expected = (windows @ np.transpose(taps) % 2).ravel()
    x = text.encode(6319593)
    symbols = x[text.DATA]
    signs = np.column_stack((symbols.real, symbols.imag)).ravel()
    np.testing.assert_array_equal(signs[27 * np.arange(80) % 80] < 0, expected)
    assert text.decode(x) == 6319593


def test_pause_and_interleave():
    v = np.exp(1j * np.arange(180 * 56)).reshape(-1, 14)
    x = w.cells(3 * v, 'W1AW', 'EM73', pauses=[False] * 6 + [True] * 174)
    frames = x[120:-120].reshape(-1, 60)
    assert len(frames) == 182
    for i, frame in enumerate(frames):
        p = [0, 20, 20, 5, 18, 7][i % 6]
        np.testing.assert_allclose(frame[p:p + 4], w.PILOT)
    np.testing.assert_allclose(frames[2, w.FREE[2]], v[:4].T.ravel(), atol=1e-12)
    for i in (0, 1, 8, 92, 180, 181):
        assert text.decode(frames[i, w.FREE[i % 6]]) == 6319593
    assert text.decode(frames[176, w.FREE[2]]) == 266347832 + 8473


def test_envelope():
    v = np.random.default_rng(314).normal(size=(97, 14, 2)) @ [1, 1j]
    x = Sender(lambda x: x).send(v, 'W1AW')
    assert len(x) == 33 * 960 and np.isrealobj(x)
    power = abs(hilbert(x)) ** 2
    assert power.mean() == pytest.approx(1., abs=.01)
    assert np.quantile(power, .999) < 1.6
    with pytest.raises(ValueError):
        Sender(lambda x: x).send(v[:, :-1])
