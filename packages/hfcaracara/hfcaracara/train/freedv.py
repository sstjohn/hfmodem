# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""FreeDV's RADE V2, the station that ours are trained to talk with: where its nets are, and fetching them.

They are its authors' files, under its authors' licence. None of them is part of this package.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from hfmodem.core import paths

REVISION = 'd0ab895807f083dbd913729866e302126518037d'
SOURCE = 'https://github.com/drowe67/radae'
LICENCE = 'BSD 2-Clause, Copyright (c) 2024, drowe67 (David Rowe)'
VOICE, ALIGN, TERMS = '250725/checkpoints/checkpoint_epoch_200.pth', '250725a_ml_sync', 'LICENSE'
FILES = {
    VOICE: 'f8d5f183564e3c2f274288045b11f3627f21f42088d0d58fd3b721aaeb12abf1',
    ALIGN: '1574b7464127d430a66ef15a06236596f5d37a6d5f204196cd5e70f043235f35',
    TERMS: '3a609cc3242fcbbe3cad70eb29ab34dac2cd2570a1e09251fe75fc95bb913ed6',
}
_ORIGIN = f'https://raw.githubusercontent.com/drowe67/radae/{REVISION}'
_MOST = 32 << 20


def home() -> Path:
    return paths.installed_data() / 'caracara-train' / f'radae-{REVISION[:7]}'


def _right(path: Path, name: str) -> bool:
    return path.is_file() and sha256(path.read_bytes()).hexdigest() == FILES[name]


def found(named: Path | None = None) -> Path:
    """The folder with RADE V2's nets: the one named, or the fetched one."""
    folder = named or home()
    missing = [name for name in (VOICE, ALIGN) if not (folder / name).is_file()]
    if missing and named:
        raise ValueError(f"{folder} is not a copy of FreeDV's radae: it has no {missing[0]}")
    if missing:
        raise ValueError("FreeDV's RADE V2 is needed: run `python -m hfcaracara.train fetch`, "
                         'or name your copy with --freedv')
    for name in (VOICE, ALIGN):
        if not _right(folder / name, name):
            raise ValueError(f'{folder / name} is not the RADE V2 of radae revision {REVISION[:7]}, '
                             'which this program needs')
    return folder


def fetch(folder: Path | None = None, origin: str = _ORIGIN) -> Path:
    """Get the pinned files from their authors' repository, their licence with them."""
    folder = folder or home()
    for name, digest in FILES.items():
        target = folder / name
        if _right(target, name):
            continue
        with urlopen(f'{origin}/{name}', timeout=30) as response:
            data = response.read(_MOST)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f'{origin}/{name} is not the file expected; nothing of it was kept')
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + '.part')
        part.write_bytes(data)
        part.replace(target)
    return folder
