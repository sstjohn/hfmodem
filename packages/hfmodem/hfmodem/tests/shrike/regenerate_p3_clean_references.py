# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Regenerate the P3 clean receive reference on macOS, without a test runner.

Invoke as a module with this worktree's packages on PYTHONPATH. The reference
includes exact discrete rows and a 32-projection carrier fingerprint; replacing
an existing reference requires --overwrite. CPU/wall limits keep this a small
reference recording, not an unbounded replay job.
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if sys.platform != 'darwin':
        parser.error('references must be generated on macOS')
    destination = Path(__file__).with_name('p3_clean_references.json')
    if destination.exists() and not args.overwrite:
        parser.error(f'{destination} exists; pass --overwrite explicitly')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[key] = '1'
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    signal.alarm(10)
    from hfmodem.tests.shrike import test_p3_irs_sl3_ack_1003 as suite
    with contextlib.redirect_stdout(io.StringIO()):
        result = {arm: suite.clean_reference(suite.clean_replay(arm))
                  for arm in ('1003-0000', '1002-2349')}
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(destination)


if __name__ == '__main__':
    main()
