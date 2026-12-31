# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The two sets of markers and permutations are independent."""
from dataclasses import asdict, replace

import numpy as np
import pytest

from hfmodem.caracara.nora import Tables, text, waveform
from hfmodem.caracara.nora.tables import OTHER, PILOTS, VOICE


def tables(seed=19):
    rng = np.random.default_rng(seed)
    phases = lambda *shape: rng.choice([1, 1j, -1, -1j], shape)
    pilots, start = phases(2, 9), phases(87)
    start[PILOTS] = pilots[0]
    cells = rng.permutation(OTHER)
    return Tables(pilots, start, cells[:24], phases(2, 24), cells[24:],
                  np.stack([rng.permutation(108) for _ in range(2)]))


def test_builtin_tables():
    t = Tables()
    assert [v.shape for v in asdict(t).values()] == [(2, 9), (87,), (24,), (2, 24), (54,), (2, 108)]
    np.testing.assert_array_equal(t.START[PILOTS], t.PILOT[0])
    np.testing.assert_array_equal(np.sort(np.r_[t.ID_MARK, t.ID_DATA]), OTHER)
    for row in t.ID_PERM:
        np.testing.assert_array_equal(np.sort(row), np.arange(108))
    np.testing.assert_allclose(abs(t.ID_MARKS), 1., atol=1e-7)


def test_external_tables_are_checked(tmp_path):
    with pytest.raises(FileNotFoundError, match='unavailable'):
        Tables.load()
    t = tables()
    path = tmp_path / 'tables.npz'
    np.savez(path, **asdict(t))
    np.testing.assert_array_equal(Tables.load(path).START, t.START)
    for field, bad in dict(PILOT=t.PILOT * 2, START=-t.START, ID_MARK=t.ID_DATA[:24],
                           ID_MARKS=t.ID_MARKS[:, :-1], ID_DATA=t.ID_DATA * 1.,
                           ID_PERM=t.ID_PERM * 0).items():
        with pytest.raises(ValueError):
            replace(t, **{field: bad})


def test_call_bits_and_crc():
    for call, grid in [('W9SSJ', 'EN63'), ('A12ABC', 'RR99'), ('3D2A', None), ('K1A', 'AA00')]:
        soft = 1. - 2 * text.encode(call, grid)
        soft[::19] *= -.5
        assert text.decode(soft) == (call, grid)
    assert text.decode(np.ones(108)) is None
    for call, grid in [('W9SSJ/P', None), ('WAABC', None), ('W9SSJ', 'SS00')]:
        with pytest.raises(ValueError):
            text.encode(call, grid)


def test_mapping_pauses_and_sign_off():
    t = tables()
    v = np.exp(.1j * np.arange(90 * 76)).reshape(-1, 19)
    x = waveform.cells(t, v, 'W9SSJ', pauses=np.ones(90, bool))
    np.testing.assert_array_equal(x[0], t.START)
    np.testing.assert_allclose(x[1, VOICE], v[:4])
    assert not x[1, OTHER[-2:]].any()
    for i in range(1, len(x)):
        sign = waveform.ID_SIGN if i in (3, 87) or i > 90 else 1
        np.testing.assert_array_equal(x[i, PILOTS], t.PILOT[i % 2] * sign)
    for i in (3, 87, 91, 92, 93, 94):
        np.testing.assert_array_equal(x[i, t.ID_MARK], t.ID_MARKS[int(i > 90)])
        bits = x[i, t.ID_DATA].view(float) < 0
        np.testing.assert_array_equal(bits, text.encode('W9SSJ')[t.ID_PERM[i % 2]])


def test_peak_reduction_and_filter():
    t = tables()
    v = np.random.default_rng(8).normal(size=(96, 19, 2)) @ np.array([1, 1j])
    x = waveform.cells(t, v, 'K1A')
    reduced = waveform.reduce_peaks(x)
    np.testing.assert_array_equal(reduced[:, PILOTS], x[:, PILOTS])
    wave = waveform.modulate(x)
    assert np.isrealobj(wave) and len(wave) == len(x) * 960 + 104
    power = abs(np.fft.rfft(wave)) ** 2
    hz = np.fft.rfftfreq(len(wave), 1 / 8000)
    assert power[(hz < 1026) | (hz > 1974)].sum() < power.sum() * .001
    from scipy.signal import hilbert
    envelope = abs(hilbert(wave)) ** 2
    assert np.quantile(envelope, .999) < 2.6 * envelope.mean()


def test_the_code_counts_its_polynomials_from_the_oldest_bit():
    bits = [int(b) for b in '000001100000011011011110100101010000101101100000011001']  # W1AW FN31
    window = np.array([(bits[-6:] + bits)[i:i + 7] for i in range(54)])
    taps = np.array([[1, 0, 1, 1, 0, 1, 1], [1, 1, 1, 1, 0, 0, 1]])
    assert np.array_equal(text.encode('W1AW', 'FN31'), (window @ taps.T % 2).ravel())
