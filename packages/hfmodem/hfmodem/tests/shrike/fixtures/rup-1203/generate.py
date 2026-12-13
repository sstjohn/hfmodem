# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Re-cut only closed, verified December 3 IQ recordings; never live capture.

Run at nice 19 with all six numerical thread caps at 1. Requires --overwrite
for regeneration, including the manifest. No waveform hashes are references.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import wave

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample

from hfmodem.shrike import rup

HERE = Path(__file__).resolve().parent
CUTS = [
    ('n1zzz', 'k9dxi', 1, 453, 469),
    ('nc3z', 'k9dxi', 2, 94, 110),
    ('kj5xf', 'k9dxi', 4, 14, 30),
    ('wb2yzx', 'k9dxi', 14, 9, 25),
    ('kh7jf', 'k9dxi', 7, 302, 318),
]
EXPECTED = [
    ('N1ZZZ', '0I', 'FN21BG', 3, '8ae7fbf20d7920a303095fe8'),
    ('NC3Z', '1K', 'FM15QD', 3, '8c7c7376bec407addb099620'),
    ('KJ5XF', '0A', 'EM00WA', 1, '7c47e6f7cbfc62f7b1095618'),
    ('WB2YZX', '0A', 'FN20VN', 4, 'c03d8eb8692348d35409aa3a'),
    ('KH7JF', '0K', 'BL01XH', 1, '7bf9d4bc136f6d535909609b'),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evidence', type=Path, required=True, help='directory containing inventory.json and copies/')
    ap.add_argument('--overwrite', action='store_true', required=True)
    args = ap.parse_args()
    if os.getpriority(os.PRIO_PROCESS, 0) < 19:
        ap.error('run at nice 19 or lower priority')
    if any(os.environ.get(k) != '1' for k in (
        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS')):
        ap.error('all six numerical thread caps must be 1')
    from hfmodem.evidence_locations import resolve
    args.evidence = resolve(args.evidence)
    inventory = json.loads((args.evidence / 'inventory.json').read_text())
    rows = []
    for (name, receiver, segment, start, end), expected in zip(CUTS, EXPECTED):
        key = f'{receiver}-seg-{segment:05}'
        inv = next(r for r in inventory if r['key'] == key)
        meta = inv['metadata']
        assert meta['utc_closed'] and not meta['sequence_gaps']
        path = args.evidence / 'copies' / receiver / f'seg-{segment:05}.wav'
        assert 'survey-1204-' not in str(path)
        digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
        assert digest == meta['wav_sha256']
        rate = meta['sample_rate_exact']
        first, count = round(start * rate), round((end - start) * rate)
        with wave.open(str(path)) as stream:
            assert stream.getnchannels() == 2 and stream.getsampwidth() == 2
            stream.setpos(first)
            raw = np.frombuffer(stream.readframes(count), '<i2').reshape(-1, 2)
        iq = (raw[:, 0].astype(float) + 1j * raw[:, 1]) / 32768
        bins = np.fft.fftfreq(len(iq), 1 / rate)
        spectrum = np.fft.fft(iq)
        spectrum[(bins < 70) | (bins > 3500)] = 0
        audio = resample(2 * np.fft.ifft(spectrum).real, round(len(iq) / rate * 12000))
        pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype('<i2')
        filename = f'{name}-{receiver}.wav'
        wavfile.write(HERE / filename, 12000, pcm)
        observations = rup.observe(pcm.astype(float) / 32768, source=receiver)
        print(filename, [(o.raw.hex(), o.fields, o.frequency_offset) for o in observations], flush=True)
        assert len(observations) == 1
        obs = observations[0]
        assert (obs.call, obs.tag.raw, obs.locator, obs.x, obs.raw.hex()) == expected
        row = dict(file=filename, source_path=str(path), source_sha256=digest,
                   source_first_sample=first, source_end_sample=first + count,
                   source_rate=rate, source_utc_first_samples=meta['utc_first_samples'],
                   source_complete=meta['complete'], source_error=meta['error'],
                   source_sequence_gaps=meta['sequence_gaps'],
                   output_rate=12000, output_samples=len(pcm),
                   conversion='s16le IQ /32768; USB FFT bins 70..3500 Hz; 2*real IFFT; '
                              'Fourier resample 12000 Hz; rint *32768, clip s16le',
                   expected=dict(call=expected[0], tag=expected[1], locator=expected[2],
                                 x=expected[3], raw=expected[4]),
                   first_sample=obs.first_sample, end_sample=obs.end_sample,
                   frequency_offset=obs.frequency_offset, snr_db=obs.snr_db)
        rows.append(row)
    manifest = dict(evidence='Closed 2026-12-03 survey; exact frame and field references from '
                            'rup-1204/fec-followup.json and rup-payload-1204/rup_verify.py',
                    fixtures=rows)
    (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
