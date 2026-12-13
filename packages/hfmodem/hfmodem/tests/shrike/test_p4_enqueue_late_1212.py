# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A led P4 word the DAC's enqueue notice passed by a little is keyed late.

K4MSU-80 12-12, flown on 90f142e0b: an X27 in IRS_ANSWER missed the DAC
enqueue deadline by 0.9 ms and was refused, though a late decision of up to
12 ms is keyed (SCS answers start 0.919-0.937 s after the packet). The
refused key's record carried no audio and the console read it as if it had,
which ended the session."""

from types import SimpleNamespace

import numpy as np

from hfmodem.shrike import onair
from hfmodem.tests.shrike.test_p4_answer_calibration_1003 import plan, scoped
from hfmodem.tests.shrike.test_tx_latency_correction import _Stream

FS = 48000
DUE = 100000


def word_after(tmp_path, misses):
    timing = plan(tmp_path, 30., evidence='12-12 K4MSU enqueue miss')
    stream = _Stream(tx_latency_n=336)
    radio = onair.RadioTx(SimpleNamespace(ptt=lambda _: True, key_failure=lambda: None),
                          transmit=True, outdir=tmp_path, settle=.04)
    radio.live = stream
    grid = onair._MasterGrid(DUE, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800)
    original, left = stream.transmit, list(misses)

    def enqueue(*args, **kwargs):
        if left:
            raise onair._MissedTxSlot(left.pop(0))
        return original(*args, **kwargs)

    stream.transmit = enqueue
    keyed = []

    def attempt():
        for slot in (0, 1):
            radio.refused = False
            radio.aim(grid, slot)
            radio._tx(np.ones(11760, np.float32), 'P4 LINK word X27')
            keyed.append(None if radio.refused else stream._tx_at)

    scoped(stream, timing, attempt)
    return grid, keyed


def test_a_word_09_ms_late_at_enqueue_is_keyed(tmp_path):
    grid, keyed = word_after(tmp_path, [round(.0009 * FS)])
    assert keyed[0] is not None and keyed[1] is not None
    on_time = keyed[1] - (grid.boundary(1) - grid.boundary(0))
    assert keyed[0] - on_time == round(.0009 * FS) + onair.P4_ENQUEUE_GUARD_N


def test_a_word_that_cannot_be_keyed_is_refused_and_the_next_slot_keys(tmp_path):
    grid, keyed = word_after(tmp_path, [round(.015 * FS)])
    assert keyed[0] is None and keyed[1] is not None
