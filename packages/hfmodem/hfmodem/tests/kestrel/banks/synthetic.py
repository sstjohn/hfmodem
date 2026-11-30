# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A bank with nothing in common with the built-in tables: uniform random
permutations, placement-valid ``other`` values and phase grids drawn from a
NumPy generator seeded by a label, so every test that names a label gets the
same bank. It carries the connect vector a bank needs to fly."""
from hashlib import sha256

import numpy as np

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import Bank
from hfmodem.kestrel.banks.bank import BANDWIDTHS, CQ_SLOT, PHASES, generate_other, layouts

LABEL = 'kestrel-synthetic-1'


def bank(label=LABEL, **changes):
    rng = np.random.default_rng(int.from_bytes(sha256(label.encode()).digest()[:8], 'little'))
    draw = lambda n: int(rng.integers(n))

    def record(bw, slot):
        l = layouts()[bw][slot]
        return rng.permutation(l.n), rng.permutation(l.k), generate_other(bw, slot, draw)
    records = {bw: [None if (bw, r) == (500, CQ_SLOT) else record(bw, r) for r in range(len(layouts()[bw]))]
               for bw in BANDWIDTHS}
    values = dict(revision=label, records=records, cq=[record(500, CQ_SLOT)],
                  ofdm_phase=rng.integers(0, 128, PHASES['ofdm'][:2]),
                  psk_phase=rng.integers(0, 128, PHASES['psk'][:2]),
                  whitener=draw(2**24), control_offset=draw(2**31))
    values.update(changes)
    bank = Bank(**values)
    return bank if 'vectors' in changes else bank.replace(vectors=[connect_vector(bank)])


def connect_vector(bank, call='N0CALL', bw=500):
    from hfmodem.kestrel.vara import vara_frames as vf
    with banks.using(bank):
        tones = vf.handshake_tones(call, vf.connect_request(str(bw)))
    return dict(kind='connect', bw=bw, call=call, form='request', tones=tones)
