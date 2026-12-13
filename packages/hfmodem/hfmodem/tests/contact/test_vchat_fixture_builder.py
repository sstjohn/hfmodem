# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Reference regeneration never overwrites recorded inputs implicitly."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


def test_reference_regeneration_requires_explicit_overwrite(tmp_path):
    builder = tmp_path / 'build_vchat_p1.py'
    shutil.copyfile(Path(__file__).parent / 'fixtures' / builder.name, builder)
    output = tmp_path / 'varac-p1.json'
    output.write_text('existing reference\n')
    source = tmp_path / 'messages.json'
    row = dict(text_hex='4142', declared_length=2, sources=[dict(
        decoded_fragment_hex='32204142', session='test', file='test', slot=1, start_s=0, stop_s=1)])
    source.write_text(json.dumps([row] * 165))
    refused = subprocess.run([sys.executable, str(builder), str(source)], capture_output=True, text=True)
    assert refused.returncode == 2 and '--overwrite' in refused.stderr
    assert output.read_text() == 'existing reference\n'
    allowed = subprocess.run([sys.executable, str(builder), '--overwrite', str(source)],
                             capture_output=True, text=True)
    assert allowed.returncode == 0, allowed.stderr
    records = json.loads(output.read_text())
    assert len(records) == 23
    assert all(r['declared_length'] == 2 and r['fragments_hex'] == ['32204142'] for r in records)
