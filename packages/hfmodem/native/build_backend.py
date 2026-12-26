# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""setuptools with required native builds, or an explicit pure development build."""
import os

from setuptools import build_meta
from setuptools.build_meta import *  # noqa: F403

# setuptools collects requirements by running setup.py, which a native build cannot
# import before setuptools-rust is installed; setup.py declares no setup_requires.
NATIVE = (['setuptools-rust>=1.9'] if os.environ.get('HFMODEM_NATIVE') != '0'
          and os.environ.get('HFMODEM_PURE') != '1' else [])
# Building a wheel generates and validates its Aether and C2 tables with the package's own code.
TABLES = ['numpy>=1.24']


def get_requires_for_build_wheel(config_settings=None):
    return (NATIVE or build_meta.get_requires_for_build_wheel(config_settings)) + TABLES


def get_requires_for_build_editable(config_settings=None):
    return (NATIVE or build_meta.get_requires_for_build_editable(config_settings)) + TABLES


def get_requires_for_build_sdist(config_settings=None):
    return NATIVE or build_meta.get_requires_for_build_sdist(config_settings)
