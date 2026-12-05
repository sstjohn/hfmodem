# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Fixed-work projected search must retain native ordering and confirmation."""
import numpy as np
import pytest
from hfmodem.shrike import p3rx, rx, placement
from hfmodem.tests.shrike.test_p3_soft_combine_1121 import fill


def test_fixed_search_stops_at_exact_phase_budget_and_resumes(monkeypatch):
    memory = p3rx.ProjectedMemory()
    path = fill(memory)
    reads = []
    def miss(cells, path):
        reads.append(np.asarray(cells).copy())
        return b'', False
    monkeypatch.setattr(rx, 'decode_frame_softs', miss)
    monkeypatch.setattr(placement, 'deinterleave', lambda cells, path: cells)
    assert memory.search_work(path, phases=3) is None
    assert memory.cut and len(reads) == memory.trials == 3
    pending = memory._pending[0]
    assert memory.search_work(path, phases=1) is None
    assert len(reads) == 4 and memory._pending[0] is not pending
    reference = p3rx.ProjectedMemory()
    fill(reference)
    reference.search(path, float('inf'), clock=lambda: 0)
    for actual, wanted in zip(reads[:4], reads[4:8]):
        np.testing.assert_array_equal(actual, wanted)


@pytest.mark.parametrize('phases', [-1, 1.5, True])
def test_fixed_search_rejects_invalid_budget(phases):
    memory = p3rx.ProjectedMemory()
    path = fill(memory)
    with pytest.raises(ValueError):
        memory.search_work(path, phases=phases)


def test_empty_fixed_budget_does_not_spend_a_trial(monkeypatch):
    memory = p3rx.ProjectedMemory()
    path = fill(memory)
    def forbidden(*args):
        raise AssertionError('unadmitted trellis work')
    monkeypatch.setattr(rx, 'decode_frame_softs', forbidden)
    assert memory.search_work(path, phases=0) is None
    assert memory.cut and memory.trials == 0


def test_fixed_search_confirms_across_two_allowances(monkeypatch):
    memory = p3rx.ProjectedMemory()
    path = fill(memory)
    field = bytes(path.crc_bytes - 3) + b'\x22\0\0'
    monkeypatch.setattr(placement, 'deinterleave', lambda cells, path: cells)
    monkeypatch.setattr(rx, 'decode_frame_softs', lambda cells, path: (field, True))
    assert memory.search_work(path, phases=1) is None
    assert memory.cut and memory._pending[0].phase == 1
    packet = memory.search_work(path, phases=1)
    assert packet is not None and packet.combined and packet.status == 0x22


def test_staged_acquisition_has_a_fixed_allowance():
    from hfmodem.shrike.staged_runtime import StagedPactorRuntime
    reader = StagedPactorRuntime(mycall='W9SSJ', level=3).rx
    reader.new_cycle()
    assert all(reader._p3_acquisition_fits(float('inf'))
               for _ in range(reader.acquisition_calls))
    assert not reader._p3_acquisition_fits(0)
    assert reader.work_used == reader.acquisition_calls
    reader.new_cycle()
    assert reader.work_used == 0 and reader._p3_acquisition_fits(0)
