# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Render portable waveform refs from archived emission metadata, without replay.

Old SHA labels only join an immutable historical trace to its decimal reference;
tests never hash a signal or compare numeric output to those labels.
"""
from hfmodem.tests.evidence import optional_path as evidence_path
import argparse
import json
from pathlib import Path
import sys

from hfmodem.tests.float_reference import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('generate references on macOS')
    root = Path(__file__).parent
    targets = (root / 'fixtures/receive_forms_waveforms.json',
               root / 'fixtures/turn-and-probe-r2/default-driver-trace.json')
    if any(p.exists() for p in targets) and not args.overwrite:
        parser.error('references exist; pass --overwrite explicitly')
    from hfmodem.shrike import p4robusttx, p4shorttx, p4breakintx
    archive = evidence_path('data/evidence/b3d662e2f99a99e30f7e9290a3a7b91d5b38c3b2502761b5639f964d010d415c')
    references = {}
    # These three fieldless emission IDs are labeled by value in the capture
    # metadata: first opening 7, second opening 38, QRT 37 (all header A).
    short_values = {
        'd3fe3617f846925ea338d29c9019a7fda9f674a068245edfd571ca6550b2858b': 7,
        '69b6cdcd48e7e3c5a45346e9a9520a3dbf9a956e1653761164fe6ec821d66ef4': 38,
        '3495f446c1c3acb788ad90141f0f517af81cd5c7f4ab0f64fe60420d587b16bb': 37,
    }

    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in ('emissions', 'neutral_emissions'):
                    for kind, word, at, status, payload, legacy in child:
                        if legacy in references:
                            continue
                        if kind == 'short':
                            wave = p4robusttx.robust_short(short_values[legacy])
                        elif kind == 'word':
                            wave = p4robusttx.robust_word(word)
                        elif kind == 'body':
                            wave = p4breakintx.changeover_packet(bytes.fromhex(payload), status)
                        elif kind == 'normal':
                            wave = p4shorttx.short_packet(bytes.fromhex(payload), status)
                        else:
                            raise ValueError(f'unhandled waveform {kind}/{at}')
                        references[legacy] = fingerprint(wave)
                else:
                    walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    for name in ('receive_forms_baseline.json', 'receive_forms_nak_0210.json',
                 'receive_forms_repeat_0117.json'):
        walk(json.loads((archive / name).read_text()))
    targets[0].write_text(json.dumps(references, indent=2, sort_keys=True) + '\n')
    trace = json.loads(targets[1].read_text())
    for row in trace['emissions']:
        if 'waveform_sha256' in row:
            assert row.get('word'), 'default trace contains only control-word waveforms'
            row['waveform_sha256'] = fingerprint(p4robusttx.robust_word(row['word'], word_render='stock'))
    targets[1].write_text(json.dumps(trace, indent=2) + '\n')
    print('\n'.join(map(str, targets)))


if __name__ == '__main__':
    main()
