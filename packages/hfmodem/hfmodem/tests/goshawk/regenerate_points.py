# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Measure the test reference from the original 16-bit, full-length FLACs."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from hfmodem.goshawk.measure import recover


def full(folder, name, length):
    raw = subprocess.check_output(['flac', '-sdc', '--force-raw-format', '--endian=little',
                                   '--sign=signed', folder / (name + '.flac')])
    pcm = np.frombuffer(raw, '<i2')
    if len(pcm) != (17344 if name == 'pilot-1200' else 3360+length+1152):
        raise ValueError(f'{name}: expected the full recording')
    return pcm[3360:3360+length] / 32768.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    path = Path(__file__).with_name('full-recordings.json')
    if path.exists() and not args.overwrite:
        parser.error('pass --overwrite to replace the reference')
    tables = recover(args.folder, reader=full, decimals=7)
    path.write_text(json.dumps(tables) + '\n', encoding='ascii')
