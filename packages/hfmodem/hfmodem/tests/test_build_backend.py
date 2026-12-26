# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""An isolated HFMODEM_NATIVE=1 build asks for setuptools-rust; other builds ask for nothing new."""
import runpy
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[2] / 'native/build_backend.py'


@pytest.mark.parametrize('native, pure, expected', [
    (None, None, ['setuptools-rust>=1.9']),
    ('0', None, ['base']),
    ('1', '1', ['base']),
    ('1', None, ['setuptools-rust>=1.9']),
])
def test_build_requirements(monkeypatch, native, pure, expected):
    build_meta = pytest.importorskip('setuptools.build_meta')
    for name, value in (('HFMODEM_NATIVE', native), ('HFMODEM_PURE', pure)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    # The setuptools hooks run setup.py, which a native build cannot import before
    # setuptools-rust is installed.
    monkeypatch.setattr(build_meta, 'get_requires_for_build_wheel', lambda settings=None: ['base'])
    monkeypatch.setattr(build_meta, 'get_requires_for_build_editable', lambda settings=None: ['base'])
    monkeypatch.setattr(build_meta, 'get_requires_for_build_sdist', lambda settings=None: ['base'])
    backend = runpy.run_path(str(BACKEND))
    # Wheels and editable installs also run the package's table generators.
    assert backend['get_requires_for_build_wheel']() == [*expected, 'numpy>=1.24']
    assert backend['get_requires_for_build_editable']() == [*expected, 'numpy>=1.24']
    assert backend['get_requires_for_build_sdist']() == expected
    assert backend['build_wheel'] is build_meta.build_wheel
