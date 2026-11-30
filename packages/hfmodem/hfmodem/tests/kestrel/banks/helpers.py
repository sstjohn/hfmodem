# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import fit, recover
from hfmodem.kestrel.vara import vara_arq as arq

#: Cells per heard phase row: BW500 tone records 3, 4, 5 and OFDM carriers 27..37.
PHASE_ROWS = {('psk', 0): 394, ('psk', 1): 394, ('psk', 2): 375, **{('ofdm', b): 154 for b in range(27, 38)}}


def phase_values(state, positions):
    """Int(Rnd*129) at draws 1 + position from ``state``."""
    return np.array([(fit.jump(state, int(p) + 1) * 129) >> 24 for p in positions])


def index_tables(state, first, span, ncols, *, law='plain', stride=2, references=()):
    """An index record's allocation, reference classes and lit bins drawn from gap ``state``."""
    raw = recover.stream(state, ncols, span if law == 'plain' else span // 2 + 1)
    q = raw if law == 'plain' else 2 * raw + ((np.arange(ncols) + 1) % 2)
    alloc = first + q % span
    classes = recover.stream(recover.jump(state, ncols), 24, 8)
    lit = alloc.copy()
    refs = np.asarray(references, dtype=int)
    if len(refs):
        lit[refs] = first + (q[refs] + stride * classes[:len(refs)]) % span
    return {'allocation': alloc, 'classes': classes, 'base_bins': lit}


class IO(arq.VaraIO):
    def __init__(self, peer_inbox=None):
        self.sent = []
        self.keys = []
        self.logs = []
        self.allowed = True
        self.peer_inbox = peer_inbox
        self.conn = None

    def key(self, on):
        self.keys.append(on)

    def tx(self, samples):
        self.sent.append(samples)
        if self.peer_inbox is not None:
            self.peer_inbox.append(np.asarray(samples, float))

    def tx_went_out(self):
        return self.allowed

    def pending(self):
        pass

    def connected(self, caller, called, bw):
        self.conn = (caller, called, bw)

    def log(self, message):
        self.logs.append(message)


def loopback(caller_bank, responder_bank, bw='2300'):
    """Connect two stations in one process, each end under its own bank."""
    a_in, b_in = [], []
    with banks.using(caller_bank):
        caller = arq.VaraStationHandshake(['W9SSJ'], IO(b_in), bw=bw)
        assert caller.originate('W1AW')
    with banks.using(responder_bank):
        responder = arq.VaraStationHandshake(['W1AW'], IO(a_in), bw=bw)
        responder.listen(True)

    def receive(station, bank, audio):
        # The burst detector needs the falling envelope after the renderer's tail.
        with banks.using(bank):
            station.on_rx_audio(np.r_[audio, np.zeros(12000)] if bw == '500' else audio)

    for _ in range(6):
        while b_in:
            receive(responder, responder_bank, b_in.pop(0))
        while a_in:
            receive(caller, caller_bank, a_in.pop(0))
        if caller.state == responder.state == arq.VaraState.CONNECTED:
            break
    return caller, responder


def equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            equal(a, b)
    else:
        np.testing.assert_array_equal(actual, expected)


def copy(revision='copy', **changes):
    """A bank holding the built-in tables, with ``changes``."""
    values = dict(revision=revision, records=banks.BUILTIN.records, cq=banks.BUILTIN.cq_readings,
                  ofdm_phase=banks.BUILTIN.ofdm_phase, psk_phase=banks.BUILTIN.psk_phase,
                  ofdm_res=banks.BUILTIN.ofdm_res, psk_res=banks.BUILTIN.psk_res,
                  grid480=banks.BUILTIN.grid480_keyed)
    values.update(changes)
    return banks.Bank(**values)
