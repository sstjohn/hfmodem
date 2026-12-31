# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The trained nets, which come in a package of their own."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

_INSTALL = "pip install 'hfmodem[caracara]'"


def place(named: str = '') -> Path | None:
    """The nets file: the one named, or the installed package's if there is one."""
    if named:
        return Path(named).expanduser()
    return _installed()


def _installed():
    try:
        import hfcaracara
    except ImportError:
        return None
    return hfcaracara.path()


def nora_path() -> Path:
    return _beside('nora.npz', 'NORA V2', 'Run pip install --upgrade hfcaracara')


def mondrian_path() -> Path:
    return _beside('mondrian.npz', 'Mondrian', 'Supply mondrian.npz from hfcaracara.train')


def pace_path() -> Path:
    return _beside('pace.npz', 'PACE V1', 'Run pip install --upgrade hfcaracara')


def _beside(name, mode, hint):
    installed = _installed()
    if installed is None or not (path := installed.with_name(name)).is_file():
        raise FileNotFoundError(f'{mode} needs its trained nets. {hint}')
    return path


def found(path) -> Path:
    if path is None:
        raise FileNotFoundError(f'FreeDV voice needs its trained nets, which are not installed: run {_INSTALL}')
    if not Path(path).is_file():
        raise FileNotFoundError(f'FreeDV voice needs its trained nets, and there are none at {path}: '
                                f'correct that path, or leave it out and run {_INSTALL}')
    return Path(path)


def load(source) -> Mapping[str, np.ndarray]:
    """`source` is a mapping of arrays, or an .npz file of them."""
    if isinstance(source, Mapping):
        return source
    with np.load(found(source), allow_pickle=False) as stored:
        return dict(stored)
