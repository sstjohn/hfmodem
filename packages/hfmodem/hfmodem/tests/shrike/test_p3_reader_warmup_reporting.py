# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Fresh-process reader probes preserve missing-input skips and real failures."""
import json
import subprocess

import pytest

from hfmodem.tests.shrike import test_p3_reader_warmup_1123 as warmup


@pytest.mark.parametrize('input_name', [
    'fixtures/p3-irs-sl3-ack-1003.json',
    'captures/onair-1003-0000/stream.wav',
])
def test_missing_input_is_reported_as_the_same_skip(tmp_path, monkeypatch, input_name):
    missing = tmp_path / input_name
    reason = f'unavailable recording input: {missing}'
    run = subprocess.run

    def with_missing_input(command, **kwargs):
        preamble = f'''
from pathlib import Path
from hfmodem.tests import evidence
from hfmodem.tests.shrike import test_p3_reader_warmup_1123 as probe
require_input = evidence.require_input
def absent(path, *, allow_module_level=False):
    return require_input(Path({str(missing)!r}), allow_module_level=allow_module_level)
evidence.require_input = absent
'''
        if input_name.endswith('.wav'):
            preamble += '''
def first_reads():
    evidence.require_input(evidence.CAPTURES / 'onair-1003-0000/stream.wav')
probe._first_reads = first_reads
'''
        return run([*command[:2], preamble + command[2]], **kwargs)

    monkeypatch.setattr(subprocess, 'run', with_missing_input)
    with pytest.raises(pytest.skip.Exception) as skipped:
        warmup.test_after_the_warm_up_each_first_read_fits_its_reserve()
    assert str(skipped.value) == reason


def test_a_failed_probe_with_a_json_report_still_fails(monkeypatch):
    reads = [['row', kind, 0, 1, False] for kind in (
        'SL1', 'SL2', 'SL2 0 Hz retry', 'SL2 tracked retry', 'SL3 long', 'SL4 long')]
    output = 'JSON ' + json.dumps(dict(warm=0, reads=reads))
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs:
                        subprocess.CompletedProcess(args, 1, output, 'probe crashed'))
    with pytest.raises(AssertionError, match='probe crashed'):
        warmup.test_after_the_warm_up_each_first_read_fits_its_reserve()
