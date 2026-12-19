# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Native timestamp statistics preserve the recorder's loss decisions."""

from collections import deque
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hfmodem.core import recording

native = pytest.importorskip('hfmodem.core._dsp').adc_residual_spread


@pytest.mark.parametrize('size', range(65))
def test_native_spread_matches_linear_quantile_for_bounded_residuals(size):
    rng = np.random.default_rng(size)
    for values in (np.zeros(size), np.arange(size), rng.normal(size=size),
                   rng.choice([-1.e9, -3., 0., 4., 1.e9], size=size)):
        np.testing.assert_allclose(native(deque(values)), recording._python_adc_spread(values),
                                   rtol=1.e-14, atol=1.e-12)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_nonfinite_residual_statistics_keep_numpy_semantics(bad):
    for values in ([bad] * 64, list(range(63)) + [bad]):
        with np.errstate(invalid='ignore'):
            expected = recording._python_adc_spread(values)
        np.testing.assert_allclose(native(values), expected, rtol=1.e-14, atol=1.e-12)


def test_native_and_python_stamp_paths_keep_exact_positions_and_gaps(tmp_path, monkeypatch):
    rng = np.random.default_rng(1216)
    stamps = 100. + (np.arange(2500) * 128 + rng.uniform(-8., 8., 2500)) / 48009.6
    stamps[900:] += 80 / 48009.6
    stamps[1700:] += 256 / 48009.6
    outcomes = []
    for name, spread in [('python', recording._python_adc_spread), ('native', native)]:
        monkeypatch.setattr(recording, '_adc_spread', spread)
        session = recording.RecordingSession('off', tmp_path/name, attached_children=False)
        lane = session.stream('rx', rate=48000, clock='adc')
        positions = []
        try:
            for index, adc in enumerate(stamps):
                lane.push_adc(np.zeros(128, np.float32), NS(inputBufferAdcTime=adc, currentTime=adc),
                              overflow=index in (902, 1702), captured_at=900. + adc)
                positions.append(lane.position)
            outcomes.append((positions, lane.gaps, lane.timing()))
        finally:
            session.close()
    assert outcomes[0][:2] == outcomes[1][:2]
    assert outcomes[0][1]
    assert outcomes[0][2].keys() == outcomes[1][2].keys()
    for key, expected in outcomes[0][2].items():
        if isinstance(expected, (float, int)):
            assert outcomes[1][2][key] == pytest.approx(expected, rel=1.e-14, abs=1.e-12)
        else:
            assert outcomes[1][2][key] == expected
