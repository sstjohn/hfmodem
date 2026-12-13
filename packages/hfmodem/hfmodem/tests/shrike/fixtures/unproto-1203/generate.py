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

from hfmodem.shrike import unproto

HERE = Path(__file__).resolve().parent
CUTS = [
    ('n1zzz', 'k9dxi', 1, 466, 478),
    ('wb2yzx-cq', 'k9dxi', 8, 207, 219),
    ('kj5xf-cq', 'k9dxi', 15, 478, 490),
    ('kj5xf-cq', 'lodi', 15, 478, 490),
    ('vy2xu', 'k9dxi', 12, 60, 73),
    ('vy2xu', 'lodi', 12, 60, 73),
    ('broadcast', 'k9dxi', 16, 0, 16),
    ('broadcast', 'lodi', 16, 0, 16),
    ('nc3z-suffix', 'k9dxi', 11, 263, 276),
    ('precursor', 'k9dxi', 1, 453, 466),
    ('quiet', 'k9dxi', 1, 430, 434),
    ('announcement', 'k9dxi', 4, 371, 383),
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
    for name, receiver, segment, start, end in CUTS:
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
        c = unproto.Collector(source=receiver, fs=12000)
        events = c.push(pcm.astype(float) / 32768, 0) + c.flush()
        observations = [e.observation for e in events if e.kind == 'observation']
        row = dict(file=filename, source_path=str(path), source_sha256=digest,
                   source_first_sample=first, source_end_sample=first + count,
                   source_rate=rate, source_utc_first_samples=meta['utc_first_samples'],
                   source_complete=meta['complete'], source_error=meta['error'],
                   source_sequence_gaps=meta['sequence_gaps'],
                   output_rate=12000, output_samples=len(pcm),
                   conversion='s16le IQ /32768; USB FFT bins 70..3500 Hz; 2*real IFFT; '
                              'Fourier resample 12000 Hz; rint *32768, clip s16le',
                   wire=[dict(sample=o.first_sample, baud=o.baud, inverted=o.inverted,
                              wire_hex=o.wire.hex(), payload_hex=o.payload.hex(), status=o.status)
                         for o in observations],
                   text_hex=b''.join(e.data for e in events if e.kind == 'text').hex(),
                   boundaries=[dict(sample=e.sample, reason=e.reason) for e in events if e.kind == 'gap'])
        rows.append(row)
        print(filename, len(pcm), len(observations), bytes.fromhex(row['text_hex']), row['boundaries'], flush=True)
    manifest = dict(evidence='Closed 2026-12-03 survey; inventory.json, p1/*.json, fused-p1.json, decoded message inventory',
                    quiet_selection='K9DXI seg-00001 430..434 s precedes activity C002 at 453.75 s '
                                    '(activity.csv); precursor 453..466 s ends before P1 at 468.326 s.',
                    fixtures=rows)
    (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
