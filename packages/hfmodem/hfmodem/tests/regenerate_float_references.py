# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Generate numerical goldens on macOS without invoking any test runner.

Run with this tree's packages/hfmodem on PYTHONPATH, select --suite and pass
--overwrite explicitly to replace an existing file. --native-extension accepts
an already built extension when this worktree has no local build.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('bank', 'burst', 'k9', 'port'), required=True)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--native-extension', type=Path)
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('references must be generated on macOS')
    root = Path(__file__).parent
    destination = root / {'bank': 'kestrel/default_bank_references.json',
                          'burst': 'besra/fixtures/burst_vectors.json',
                          'k9': 'shrike/k9_opening_references.json',
                          'port': 'core/rx_native_port_digests.json'}[args.suite]
    if destination.exists() and not args.overwrite:
        parser.error(f'{destination} exists; pass --overwrite explicitly')
    if args.suite == 'bank':
        from hfmodem.tests.kestrel.test_default_bank_parity import CASES, digests
        result = {name: digests(case) for name, case in CASES.items()}
    elif args.suite == 'burst':
        from hfmodem.tests.besra.test_burst_frames import regenerated
        result = regenerated()
    elif args.suite == 'k9':
        from hfmodem.shrike import pactor2
        from hfmodem.tests.float_reference import fingerprint
        result = {str(swapped): fingerprint(pactor2.k9_opening(swapped=swapped))
                  for swapped in (False, True)}
    else:
        if args.native_extension:
            import hfmodem.core
            spec = importlib.util.spec_from_file_location('hfmodem.core._dsp', args.native_extension)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[spec.name] = module
            hfmodem.core._dsp = module
        from hfmodem.core import _dsp
        from hfmodem.tests.core.test_rx_native_port import CASES, kernels, audio
        result = {}
        for name in CASES:
            print(f'recording {name}', flush=True)
            result[name] = kernels(_dsp, audio(name))
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(destination)


if __name__ == '__main__':
    main()
