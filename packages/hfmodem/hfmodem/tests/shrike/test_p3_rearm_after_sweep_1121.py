# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A frame the hold's sweep reads after arming re-arms the word it owes.

K4MSU 11-21 042144Z, holds 100-101 (log:1903-1913): hold 100 had not read
seq=2 copy 1 by its slot, so slot 199 was armed CS2 (log:1903). The free sweep
of hold 100's window then decoded seq=2 CRC-valid (log:1905-1907), 3.4 s before
slot 199's notice, and nothing re-armed: the commit came 1.5 ms past the notice,
the stale CS2 keyed as TX[108] at audio 12029180, and the owed CS1 waited for
slot 202.
"""
import ast
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core.rig import RigError
from hfmodem.shrike import arq, onair, rxfront
from hfmodem.tests.shrike.onair_support import _Rig
from hfmodem.tests.shrike.p3_reply_support import (
    mail_link,
    receive_packet,
    top_of_cycle,
)

#: The commit's 1.5 ms past slot 199's notice.
LATE = 72
CS1, CS2 = arq.CS_ACK, arq.CS_REQUEST


def past_the_notice(live, at):
    # Delivered samples come a block at a time, and the notice is read on them.
    blk = live._blk
    live.now = live.pos = -(-(at - live.key_notice + LATE) // blk) * blk
    assert LATE <= live.clamp_late(at) < LATE + blk


def deliver_combined(s, seq):
    ev = rxfront.Event(0.0, 'packet', '', protocol='PACTOR-3',
                       packet=(1, seq, b'x' * arq.P3_LADDER.payload(1, False), True),
                       start=0, cycle_long=False, combined=True)
    s.rx._deliver_frame(ev)


class _Prepared:
    def __init__(self):
        self.submitted = self.cancelled = False

    def __call__(self, on):
        if on and not self.cancelled:
            self.submitted = True
        return self.submitted


class _Cat(_Rig):
    """`standalone_cat.CatRig`'s keying contract: `cancel_prepared` cancels
    every prepared key not yet submitted."""
    asynchronous = True

    def __init__(self):
        super().__init__()
        self.prepared = []

    def prepare(self, **kwargs):
        key = _Prepared()
        self.prepared.append(key)
        return key

    def ptt(self, on):
        raise RigError("CAT PTT requires a prepared emission token")

    def cancel_prepared(self):
        for key in self.prepared:
            key.cancelled = key.cancelled or not key.submitted


def slot_199(tmp_path, rig=None):
    """Armed CS2 ACK seq=1, as log:1903 has it."""
    s, tx, live, grid, origin, index = mail_link(tmp_path)
    slot = top_of_cycle(tx, live, grid, index + 1)
    receive_packet(s, s.host.arq._expected_seq)
    live.now = live.pos = grid.boundary(slot) - 5000
    tx.emit_pending_cs()
    assert not tx.refused and tx._p3_emitted_cs == CS2
    if rig is not None:
        tx.rig = rig
    slot = top_of_cycle(tx, live, grid, index + 2)
    assert tx._p3_armed.cs == CS2
    return s, tx, live, grid, slot


def seq_two(s, combined):
    """The sweep's CRC-valid seq=2 (log:1905-1907), owed CS1."""
    a = s.host.arq
    seq = a._expected_seq
    if combined:
        deliver_combined(s, seq)
    else:
        receive_packet(s, seq)
    assert a.rx_seq == seq and s.host.peer._pending_p3_cs == CS1


@pytest.mark.parametrize('combined', [False, True], ids=['swept', 'soft-combined'])
def test_a_delivery_after_arming_rearms_the_owed_word(tmp_path, combined):
    s, tx, live, grid, slot = slot_199(tmp_path)
    seq_two(s, combined)
    tx.arm_p3_reply()           # the hold loop, after its sweep and combine
    armed = tx._p3_armed
    assert armed.slot == slot and armed.cs == CS1
    assert live.armed_at == grid.boundary(slot)


@pytest.mark.parametrize('combined', [False, True], ids=['swept', 'soft-combined'])
def test_a_commit_past_the_notice_keys_the_rearmed_word(tmp_path, combined):
    s, tx, live, grid, slot = slot_199(tmp_path)
    seq_two(s, combined)
    tx.arm_p3_reply()
    past_the_notice(live, grid.boundary(slot))
    tx.emit_pending_cs()
    assert not tx.refused and tx.slots_used[-1] == slot
    assert live.emissions[-1][0] == tx.tx_audio_start == grid.boundary(slot)
    assert tx._p3_emitted_cs == CS1


def test_past_the_notice_the_armed_word_stays(tmp_path):
    s, tx, live, grid, slot = slot_199(tmp_path)
    seq_two(s, False)
    past_the_notice(live, grid.boundary(slot))
    tx.arm_p3_reply()
    assert tx._p3_armed.cs == CS2
    assert live.armed_at == grid.boundary(slot)


def test_a_refused_rearm_leaves_the_armed_word_and_its_cat_key(tmp_path, monkeypatch):
    rig = _Cat()
    s, tx, live, grid, slot = slot_199(tmp_path, rig)
    key = live._armed[3]
    assert rig.prepared and key.__wrapped__ is rig.prepared[-1]
    seq_two(s, False)
    monkeypatch.setattr(grid, 'key_refusal',
                        lambda *a, **kw: SimpleNamespace(kind='observed'))
    tx.arm_p3_reply()
    assert tx._p3_armed.cs == CS2 and live.armed_at == grid.boundary(slot)
    assert live._armed[3] is key and key(True)


def test_a_rearm_inside_the_prekey_margin_keeps_the_armed_word(tmp_path):
    s, tx, live, grid, slot = slot_199(tmp_path)
    at = grid.boundary(slot)
    tx.prekey_cost_n = 1440
    live.now = live.pos = at - live.key_notice - 720
    assert not live.clamp_late(at) and live.clamp_late(at - tx.prekey_cost_n)
    seq_two(s, False)
    tx.arm_p3_reply()
    assert tx._p3_armed.cs == CS2 and live.armed_at == at


def hold_sweep(s, tx, live, grid, **names):
    """Run the hold loop's own sweep branch, the one that answers a frame the
    last window left unread."""
    tree = ast.parse(inspect.getsource(onair._drive_session))
    branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == 'whole.size'
                  and any(isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                          and child.func.id == '_scan_previous_window'
                          for child in ast.walk(node)))
    scope = dict(vars(onair), tx=tx, host=s.host, sessrx=s.rx, raster=grid,
                 whole=np.zeros(1, np.float32), prev_start=live.pos, flowing=False,
                 quiet=False, slot=tx.slot, boundary=tx.boundary,
                 key_at=tx.key_instant(grid, tx.slot), **names)
    exec(compile(ast.Module(body=[branch], type_ignores=[]), onair.__file__, 'exec'),
         scope)


@pytest.mark.parametrize('combined', [False, True], ids=['swept', 'soft-combined'])
def test_the_hold_rearms_after_its_sweep_finds_a_frame(tmp_path, monkeypatch, combined):
    s, tx, live, grid, slot = slot_199(tmp_path)

    def sweep(*args, **kwargs):
        if not combined:
            seq_two(s, False)
        return not combined

    def combine(*args, **kwargs):
        seq_two(s, True)
        return object()

    monkeypatch.setattr(s.rx, 'combine_previous', combine)
    hold_sweep(s, tx, live, grid, _scan_previous_window=sweep)
    assert tx._p3_armed.slot == slot and tx._p3_armed.cs == CS1
    assert live.armed_at == grid.boundary(slot)
