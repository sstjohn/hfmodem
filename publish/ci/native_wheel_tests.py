# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Small, device-free tests run against a wheel installed in a fresh venv."""
from pathlib import Path
import sys

import numpy as np


def _installed(path):
    assert Path(path).resolve().is_relative_to(Path(sys.prefix).resolve()), path


def test_dsp():
    from hfmodem.core import _dsp, p1_native

    _installed(_dsp.__file__)
    assert p1_native._dsp is _dsp and p1_native.ABS_VARIANT is not None
    audio = np.random.default_rng(813).normal(size=96)
    tables = [np.exp(2j * np.pi * np.arange(16) * f / 16) for f in (3, 5)]
    output = np.empty((2, 81), dtype=np.float64)
    assert _dsp.sliding_magnitudes(audio, 16, tables, output, p1_native.ABS_VARIANT)
    assert output.shape == (2, 81)
    np.testing.assert_allclose(output, p1_native.magnitudes_numpy(audio, 16, tables),
                               rtol=1e-12, atol=1e-12)


def test_p4long():
    from hfmodem.shrike import p4longnative

    _installed(p4longnative.__file__)
    _installed(p4longnative._library_path())
    assert p4longnative.backend is not None
    # Compares native decoding and stop decisions with the Python reference,
    # keeping bits exact and comparing floating-point priors with tolerance.
    p4longnative.backend.self_test()


def test_tablefit():
    from hfmodem.kestrel.banks import fit

    _installed(fit.__file__)
    _installed(fit._library_path())
    assert fit.backend is not None
    # Known answers plus scan, check-search and resultant layout checks.
    fit.backend.self_test()
