# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WS8EOC and VE3KPG 12-09: what a late callback costs capture, said as measured.

Both flights stamped steps of 164-268 samples between callbacks 2.7-3.4 ms
apart. Cross-correlating the gateways' repeated packets across them put every
discontinuity in the stream at one 128-sample block per flagged callback:
268 stamped with two flags moved the raster 256, 164 stamped with no flag moved
it 1, and two flags with nothing stamped moved it 127 and 123.
"""
from types import SimpleNamespace

import numpy as np

from hfmodem.shrike import onair
from hfmodem.tests.shrike.test_clockfit import BLOCK, FS, _Status, _Times, _live_late


# Callbacks before the event: the host's cycle is shown to be one block.
LEAD = onair.HOST_CYCLE_RUN


def callback(live, now, adc, wall, *, overflow=False, underflow=False):
    now['now'] = wall
    status = _Status()
    status.input_overflow, status.input_underflow = overflow, underflow
    live._stream.callback(np.zeros((BLOCK, 1), np.float32), BLOCK, _Times(wall, adc), status)


def flight(monkeypatch):
    """WS8EOC's second loss: 268 stamped at one callback, two flags after it."""
    monkeypatch.setattr(onair, 'host_api_name', lambda stream: 'Core Audio')
    live, now = _live_late(monkeypatch)
    start = live.samples + LEAD * BLOCK
    for k in range(1 - LEAD, 12 + onair.FLAG_TRAIL):
        late = 268 if k >= 4 else 0
        adc = (start + (k - 1) * BLOCK + late) / FS
        # The flight's callbacks kept their 2.7-3.4 ms cadence across the step.
        callback(live, now, adc, (start + (k - 1) * BLOCK) / FS + .011,
                 overflow=k in (6, 7), underflow=k == 9)
    return live


def test_each_flagged_overflow_block_is_one_block_of_air_in_the_journal(monkeypatch):
    live = flight(monkeypatch)
    start = live.lost_at[0][0] - 3 * BLOCK
    assert live.lost == 268
    assert live.air_at == [(start + 5 * BLOCK, BLOCK), (start + 6 * BLOCK, BLOCK)]
    assert live.air_lost == 2 * BLOCK
    assert live.xruns >= 3


def test_the_grid_moves_by_the_flagged_blocks_and_not_by_the_stamps(monkeypatch, capsys):
    live = flight(monkeypatch)
    moved = []
    raster = SimpleNamespace(note_capture_loss=lambda n, **where: moved.append((n, where['at'])),
                             note_capture_step=lambda *a, **kw: moved.append('step'),
                             note_output_slip=lambda n: moved.append(('output', n)))
    evidence = onair._CycleEvidence(live, SimpleNamespace(host=None), raster, None)
    assert evidence.input_loss('pre-key')
    # The capture lost the flagged blocks; the output went as far as its stamps.
    assert moved == [('output', 268)] + [(n, at) for at, n in live.air_at]
    out = capsys.readouterr().out
    assert 'the input lost 256 samples' in out
    assert 'GRID MOVED BACK 256 samples' in out
    assert 'clock-step' not in out and 'grid holds' not in out


def test_a_step_with_no_flagged_block_and_no_whole_block_holds_the_grid(monkeypatch, capsys):
    monkeypatch.setattr(onair, 'host_api_name', lambda stream: 'Core Audio')
    live, now = _live_late(monkeypatch)
    start = live.samples
    for k in range(1, 8 + onair.FLAG_TRAIL):
        adc = (start + (k - 1) * BLOCK + (164 if k >= 4 else 0)) / FS
        callback(live, now, adc, (start + (k - 1) * BLOCK) / FS + .011)
    evidence = onair._CycleEvidence(live, SimpleNamespace(host=None), None, None)
    assert not evidence.input_loss('pre-key')
    assert live.lost == 164 and live.air_lost == 0
    out = capsys.readouterr().out
    assert '164 samples @' in out and 'the grid holds' in out
    assert 'CAPTURE LOSS' not in out
