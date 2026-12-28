# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Cold processes must reproduce the same sample events and PCM."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from hfmodem.tests.native import dsp


RUN = '''
import json
from pathlib import Path
import sys
import numpy as np
from hfmodem.core import _dsp
from hfmodem.tests.shrike.test_staged_p3 import p3_session_trace
assert Path(_dsp.__file__).resolve().is_relative_to(Path.cwd())
folder = Path(sys.argv[1])
pair = p3_session_trace(block=int(sys.argv[2]), reverse=sys.argv[3] == '1')
record = dict(events=[[e for e in pair.trace if e[0] == i] for i in range(2)],
    edges=[[(t.token.sequence, t.key_sample, t.start_sample, t.end_sample, t.unkey_sample)
            for t in rows] for rows in pair.transmissions],
    delivered=[bytes(data).hex() for data in pair.received])
(folder / 'events.json').write_text(json.dumps(record, sort_keys=True))
np.savez(folder / 'pcm.npz', **{f'{side}_{n}': t.pcm
    for side, rows in enumerate(pair.transmissions) for n, t in enumerate(rows)})
'''


def test_fresh_processes_repeat_events_pcm_and_delivery(tmp_path):
    dsp()
    package = Path(__file__).resolve().parents[3]
    root = package.parent.parent
    roots = sorted(p for p in (root / 'packages').iterdir()
                   if (p / 'pyproject.toml').is_file())
    for name, block, reverse, seed in (('first', 480, 0, '7'), ('repeat', 137, 1, '19')):
        folder = tmp_path / name
        folder.mkdir()
        env = dict(os.environ, PYTHONHASHSEED=seed,
                   PYTHONPATH=os.pathsep.join(map(str, roots)) + os.pathsep
                   + os.environ.get('PYTHONPATH', ''))
        with (folder / 'diagnostics.log').open('w') as log:
            result = subprocess.run([sys.executable, '-c', RUN, str(folder), str(block), str(reverse)],
                cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        assert result.returncode == 0, (folder / 'diagnostics.log').read_text()
    assert json.loads((tmp_path / 'first/events.json').read_text()) == json.loads(
        (tmp_path / 'repeat/events.json').read_text())
    with np.load(tmp_path / 'first/pcm.npz') as first, np.load(tmp_path / 'repeat/pcm.npz') as repeat:
        assert first.files == repeat.files
        for name in first.files:
            np.testing.assert_array_equal(first[name], repeat[name])
