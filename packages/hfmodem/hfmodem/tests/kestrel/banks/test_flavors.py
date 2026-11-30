# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Each flavor gives the tables its inputs name, and each ``vb6-rnd`` field
changes exactly the parts it names."""
import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import flavors
from hfmodem.kestrel.banks.bank import BANDWIDTHS, PHASES, generate_other, layouts, phase_array
from hfmodem.kestrel.rx import tablegen as tg
from . import synthetic
from .helpers import equal

STATES = {'500': 1234567, '2300': 7654321, '2750': 222}
GENERATOR = dict(heads=STATES, construction='reject', mapping='int129-b32',
                 phase=dict(ofdm=31337, psk=4711, order='row-major'))


def drawn(**changes):
    return flavors.expand('vb6-rnd', dict(GENERATOR, **changes))


class Scalar:
    """The ``Rnd`` stream one ``tg.step``/``tg.draw`` at a time."""

    def __init__(self, state):
        self.state = state

    def draw(self, m):
        self.state = tg.step(self.state)
        return tg.draw(self.state, m)

    def permutation(self, n):
        seen, out = set(), []
        while len(out) < n:
            v = self.draw(n)
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out


def test_vb6_rnd_draws_what_the_scalar_loop_draws():
    tables = drawn()
    for bw in (500, 2300):
        stream = Scalar(STATES[str(bw)])
        for r in range(4):
            chan, turbo, other = tables.records[bw][r]
            l = layouts()[bw][r]
            assert chan.tolist() == stream.permutation(l.n) and turbo.tolist() == stream.permutation(l.k)
            equal(other, generate_other(bw, r, stream.draw))
    for name, (rows, cols, _) in PHASES.items():
        stream = Scalar(GENERATOR['phase'][name])
        raw = np.array([stream.draw(129) for _ in range(rows * cols)], np.uint8)
        equal(getattr(tables, name), phase_array(raw.tobytes(), name, name))


def records_differ(a, b):
    return {(bw, r) for bw in BANDWIDTHS for r, (x, y) in enumerate(zip(a.records[bw], b.records[bw]))
            if (x is None) != (y is None) or (x is not None and any(not np.array_equal(u, v) for u, v in zip(x, y)))}


def phases_differ(a, b):
    return {name for name in PHASES if not np.array_equal(getattr(a, name), getattr(b, name))
            or not np.array_equal(getattr(a, f'{name}_res'), getattr(b, f'{name}_res'))}


def test_record_order_draws_turbo_first():
    base, turned = drawn(), drawn(record_order='turbo,chan,other')
    stream = Scalar(STATES['500'])
    l = layouts()[500][0]
    turbo, chan = stream.permutation(l.k), stream.permutation(l.n)
    assert turned.records[500][0][0].tolist() == chan and turned.records[500][0][1].tolist() == turbo
    assert records_differ(base, turned) == {(bw, r) for bw in BANDWIDTHS for r in range(17)} - {(500, 14)}
    assert not phases_differ(base, turned)


def test_a_segment_restarts_the_stream_at_its_record():
    base, cut = drawn(), drawn(segments=[dict(part='2300/r05', state=99)])
    assert records_differ(base, cut) == {(2300, r) for r in range(5, 17)}
    assert cut.records[2300][5][0].tolist() == Scalar(99).permutation(layouts()[2300][5].n)
    assert not phases_differ(base, cut)
    cq = drawn(segments=[dict(part='cq', state=99)])
    assert records_differ(base, cq) == {(500, r) for r in (15, 16)}
    assert not np.array_equal(cq.cq[0][0], base.cq[0][0])


def test_post_row_add_and_known_touch_only_the_phase_rows_they_name():
    base = drawn()
    post = drawn(post=['xor:5', 'reverse'])
    assert not records_differ(base, post) and phases_differ(base, post) == {'ofdm', 'psk'}
    equal(post.psk, ((base.psk % 128) ^ 5)[:, ::-1])
    add = drawn(row_add=dict(psk=[0, 0, 7] + [0] * 10))
    assert phases_differ(base, add) == {'psk'}
    equal(add.psk[2], (base.psk[2].astype(int) + 7) % 128)
    equal(np.delete(add.psk, 2, 0), np.delete(base.psk, 2, 0) % 128)
    known = drawn(known=dict(ofdm=['0-99'] + ['0-468'] * 127))
    assert phases_differ(base, known) == {'ofdm'}
    assert np.all(known.ofdm[0, 100:] == 255) and np.all(known.ofdm_res[0, 100:] == 0)
    equal(known.ofdm[1:], base.ofdm[1:])


def test_an_empty_bandwidth_draws_nothing():
    bank = banks.Bank.from_generator('narrow', 'vb6-rnd', GENERATOR,
                                     coverage={'500': '0-3', '2300': '', '2750': '', 'cq': 0})
    assert bank.ceiling(500) == 4 and bank.ceiling(2300) == 0
    assert all(row is None for bw in (2300, 2750) for row in flavors.expand('vb6-rnd', GENERATOR, draw={500}).records[bw])


@pytest.mark.parametrize('whitener', ['state', 'file'])
def test_tables_round_trip(tmp_path, whitener):
    bank = synthetic.bank()
    if whitener == 'file':
        bits = np.random.default_rng(5).integers(0, 2, tg._INFO_BITS)
        bank = bank.replace(whitener=bits)
    # No record reads OFDM rows 0 to 2.
    res = np.full(PHASES['ofdm'][:2], 128, np.uint8)
    res[:3] = 0
    bank = bank.replace(ofdm_phase=np.where(res == 0, 255, bank.ofdm_phase), ofdm_res=res)
    path = banks.write(bank, tmp_path / 'bank')
    assert (path / 'whitener.bin').is_file() == (whitener == 'file')
    loaded = banks.load(path)
    assert loaded == bank and loaded.flavor == 'tables'
    equal(loaded.whitener, bank.whitener)
    equal(loaded.ofdm_res, res)
    with banks.using(loaded):
        equal(tg.whitener(100), bank.whitener[:100])
