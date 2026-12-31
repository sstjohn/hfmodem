# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Our BW500 chat link with KQ4QWH, 2026-12-30 06:55Z on 40 m.

It took the record-1 final over of a 28-byte record whose acknowledgement did
not reach us, and answered each query of that over with its 32-symbol turn
idle keyed to our call.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.core.wav import source
from hfmodem.tests.evidence import require_input
from hfmodem.kestrel.tx import varahf2300_tx as TX
from hfmodem.kestrel.vara import vara_arq as VA, vara_frames as VF, vara_mfsk as MK
from hfmodem.tests.kestrel.test_bw500_query_recovery import _IO, clock as clock  # noqa: F401

HERE = Path(__file__).with_name('fixtures') / 'query-idle-1230'


@pytest.fixture(scope='module')
def idle():
    path = require_input(HERE / 'kq4qwh-idle.flac')
    prov = json.loads(require_input(HERE / 'provenance.json').read_text())['kq4qwh-idle']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prov['sha256']
    rate, x = wavfile.read(source(path))
    assert rate == MK.FS and x.dtype == np.int16
    return x.astype(float) / 2048


def queried(clock, record):
    io = _IO()
    hs = VA.VaraStationHandshake(['W9SSJ'], io, bw='500', chat=True, compression='OFF')
    hs.role, hs.caller, hs.called = 'initiator', 'W9SSJ', 'KQ4QWH'
    hs.state, hs.step, hs.turn = VA.VaraState.CONNECTED, VA._I_CONNECTED, VA._TURN_OURS
    hs._link_high_speed, hs._rec500 = True, record
    hs._start_compression('OFF')
    hs._lead = TX.VB6Rnd(VF.lead_state('W9SSJ', False, '500'))
    hs.send(b'7104250</')
    assert hs._tx_pending[2] == record
    hs._delivery_keyed = 1
    clock.now += 1.3
    assert hs.query_intermediate_answer()
    return hs, io


def stream(hs, clock, x):
    for at in range(0, len(x), 4800):
        clock.now += len(x[at:at + 4800]) / MK.FS
        hs.on_rx_stream(x[at:at + 4800])


def test_the_idle_behind_a_query_acknowledges_a_record_1_final_over(clock, idle):
    hs, io = queried(clock, 1)
    count = len(io.sent)
    stream(hs, clock, idle)
    assert hs._tx_pending is None and hs.payload_ledger.pending == 0, io.msgs
    assert hs.turn == VA._TURN_PEER and hs.intermediate_query_due_in() is None
    assert len(io.sent) == count + 1
    assert np.array_equal(io.sent[-1], MK.synth_burst(
        'KQ4QWH', VF.for_bw(VF.SESSION_KEEPALIVE_B, '500')))
