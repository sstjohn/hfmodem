# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Cut nc3z-1211-robust-p4.wav from the 14120 kHz capture its sidecar names.

    python build_nc3z_robust_p4.py CAPTURE.s16 [--overwrite]
"""
import argparse
import hashlib
import json
from pathlib import Path
import wave

import numpy as np
from scipy.signal import resample_poly

SIDECAR = Path(__file__).with_name('nc3z-1211-robust-p4.json')


def cut(source, meta):
    rate, (up, down) = meta['source_rate'], meta['resample']
    first = round(meta['true_start_s'] * rate)
    count = round((meta['true_end_s'] - meta['true_start_s']) * rate)
    pcm = np.fromfile(source, '<i2', count=count, offset=2 * first)
    return np.clip(np.round(resample_poly(pcm.astype(np.float64), up, down)), -32768, 32767).astype('<i2')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('capture', type=Path)
    parser.add_argument('--overwrite', action='store_true', help='replace an existing fixture')
    args = parser.parse_args()
    meta = json.loads(SIDECAR.read_text())
    target = SIDECAR.with_suffix('.wav')
    if target.exists() and not args.overwrite:
        parser.error(f'{target.name} exists; pass --overwrite to replace it')
    with wave.open(str(target), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(meta['output_rate'])
        out.writeframes(cut(args.capture, meta).tobytes())
    meta['sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    SIDECAR.write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
