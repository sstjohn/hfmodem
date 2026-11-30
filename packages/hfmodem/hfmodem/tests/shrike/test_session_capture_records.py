# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Sessions run back to back in one process leave no capture records behind.

The registry of capture roots and owned recordings is module state, and a
console runs many sessions in one interpreter. Before the session's own
teardown released them, every `main()` left its root, its recordings and its
deferred-write tally behind: about 335 tracked objects a session, for good."""
from __future__ import annotations

import contextlib
import gc
import io
import sys

import numpy as np

from hfmodem.shrike import onair, p4probe, rxfront

SESSIONS = 10


def test_back_to_back_sessions_do_not_accumulate_capture_records(tmp_path, monkeypatch):
    monkeypatch.setattr(onair, '_WRITER', None)
    monkeypatch.setattr(onair, '_CAPTURE_ROOTS', {})
    monkeypatch.setattr(onair, '_CAPTURE_RECORDINGS', {})
    monkeypatch.setattr(p4probe, 'code_revision', lambda *_: None)
    wav = tmp_path / 'quiet.wav'
    onair.session.write_wav(str(wav), np.zeros(rxfront.FS * 8, np.float32))
    tracked = []
    for n in range(SESSIONS):
        monkeypatch.setattr(sys, 'argv', [
            'shrike.onair', '--replay', str(wav), '--max-cycles', '3',
            '--mycall', 'W9SSJ', '--dxcall', 'N9VC', '--dial', '7100910',
            '--outdir', str(tmp_path / f'out{n}')])
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            assert onair.main() == 0
        assert 'captures written' in log.getvalue() and 'all on disk' in log.getvalue()
        assert any((tmp_path / f'out{n}').glob('*.wav')), 'the session recorded nothing to own'
        assert onair._CAPTURE_ROOTS == {} and onair._CAPTURE_RECORDINGS == {}
        assert onair._WRITER._owned == {}
        gc.collect()
        tracked.append(len(gc.get_objects()))
    # Warm-up allocations settle in the first sessions; a per-session leak
    # shows as a slope across the rest.
    assert tracked[-1] - tracked[2] < 150, tracked
