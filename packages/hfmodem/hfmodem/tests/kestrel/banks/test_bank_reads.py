# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Every table accessor returns the bank's own arrays under a bank, and the
built-in generator states are out of reach."""
import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks.bank import BANDWIDTHS, layouts
from hfmodem.kestrel.coding import turbo
from hfmodem.kestrel.rx import (bw500_features, cq, cq_stream, tablegen as tg, varahf500,
                                varahf2300, varaofdm, varatone)
from hfmodem.kestrel.tx import beacon as txbeacon, cq as txcq
from .helpers import copy, equal

IMPLEMENTED = [(bw, r) for bw in BANDWIDTHS for r in range(len(tg._SPECS[f'bw{bw}']))]


@pytest.mark.parametrize('bw,r', IMPLEMENTED)
def test_permutations(alternate, bw, r):
    with banks.using(alternate):
        for stage in (1, 2):
            value = tg.interleaver(f'bw{bw}', stage, r)
            assert value is alternate.record(bw, r)[stage - 1]
            assert tg._columns(tg._SPECS[f'bw{bw}'])[r][stage - 1] is value
            for rec in (*varatone.ROWS.values(), *varaofdm.ROWS.values()):
                if (rec.bw, rec.rec) == (bw, r):
                    perms = varatone._perms(rec) if rec in varatone.ROWS.values() else rec.perms
                    assert perms[stage - 1] is value
            if bw != 500 and r < 4:
                level = r + (100 if bw == 2750 else 0)
                assert (varahf2300.chan_perm, varahf2300.turbo_perm)[stage - 1](level) is value
            if bw == 500 and r < 3:
                assert np.shares_memory(varahf500._l3_tables(r + 1)[stage + 4], value)
    if (bw, r) == (500, 3):
        with banks.using(alternate):
            assert turbo._il() is turbo.interleaver(368) is alternate.record(500, 3)[1]
            assert varahf500._load()[1] is alternate.record(500, 3)[0]


@pytest.mark.parametrize('bw,r', IMPLEMENTED)
def test_placement(alternate, bw, r):
    t = alternate.tables(bw, r)
    kind = layouts()[bw][r].kind
    with banks.using(alternate):
        if kind == 'psk':
            assert tg.tone_pilots(f'bw{bw}', r) is t['tone_pilots']
        elif kind != 'fsk':
            assert tg.gap_cells(f'bw{bw}', r) is t['gap_cells']
            assert varaofdm.ROWS[bw, r + 1].gap_cells is t['gap_cells']
        elif bw == 500:
            assert tg.bw500_alloc(r) is t['allocation']
            assert tg.bw500_map2(r) is t['reference_classes']
            assert tg.bw500_ref_cols(r) is t['references']
        else:
            row = varahf2300._load()[1][r + (100 if bw == 2750 else 0)]
            assert row[0] is t['allocation' if r == 3 else 'base_bins']
            assert row[1] is t['map1']
            if bw == 2300 and r < 3:
                assert getattr(tg, f'base_bins_col{r}')() is t['base_bins']
    if (bw, r) in ((2300, 3), (2750, 3)):
        with banks.using(alternate):
            assert tg.alloc_col3(*(() if bw == 2300 else (20, 6))) is t['allocation']
            if bw == 2300:
                assert tg.map2_col3() is t['map2']


def test_generator_states_refused(alternate):
    with banks.using(alternate):
        for state in (lambda: tg._gap('bw500', 1), lambda: tg._next_seed('bw500', 1), tg._base_stream_gap):
            with pytest.raises(ValueError, match='built-in generator state'):
                state()
    assert tg._gap('bw500', 1) == tg._gap_state('bw500', 1)


def test_generators_unreachable(alternate, monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail('a built-in table generator was reached under a bank')
    # The whitener is the generator stream itself, from the bank's seed; nothing else draws.
    for name in ('permutation', 'draw', '_scramble', '_gap_state', '_base_gap_state'):
        monkeypatch.setattr(tg, name, forbidden)
    with banks.using(alternate):
        for bw, r in IMPLEMENTED:
            for stage in (1, 2):
                tg.interleaver(f'bw{bw}', stage, r)
        varahf2300._load(), varahf500._load(), turbo.interleaver(368)
        for lv in varahf2300.RECORDS:
            varahf2300.chan_perm(lv), varahf2300.turbo_perm(lv), varahf2300._bit_labels(lv)
        for rec in varatone.ROWS.values():
            varatone._perms(rec), varatone.data_symbols(rec)
        for rec in varaofdm.ROWS.values():
            rec.perms, rec.layout, rec.scramble
        varatone.grid(13), tg.grid480()
        cq.tables(), txcq.column_bins(cq.build_frame('W9SSJ', 500))
        equal(tg.scramble(), alternate.ofdm_phase[:62, :409])
        for b in range(13):
            equal(tg.grid_row(b), alternate.psk_phase[b])
        equal(tg._grid480_k()[:, 1], alternate.psk_phase[:2].ravel())


def test_whitener_and_scramble_are_independent():
    builtin = tg.whitener(100)
    with banks.using(copy(ofdm_phase=(banks.BUILTIN.ofdm_phase.astype(int) + 1) % 128)):
        equal(tg.whitener(100), builtin)
        assert not np.array_equal(tg.scramble(), banks.BUILTIN.ofdm_phase[:62, :409])
    with banks.using(copy(whitener=12345)):
        equal(tg.scramble(), banks.BUILTIN.ofdm_phase[:62, :409])
        assert not np.array_equal(tg.whitener(100), builtin)
        equal(tg.whitener(100, seed=29318), builtin)


def test_caches_are_per_bank(alternate):
    row = next(iter(varaofdm.ROWS.values()))
    tone = next(iter(varatone.ROWS.values()))

    def arrays():
        return (varahf2300._PN.copy(), varahf500._PN.copy(), varatone._pn().copy(), varaofdm._pn().copy(),
                cq.tables()[2].copy(), row.scramble.copy(), varatone.grid(3).copy(),
                varatone.data_symbols(tone).copy(), bw500_features.REF.copy())
    seen = {}
    for bank in (banks.BUILTIN, alternate, banks.BUILTIN, alternate):
        with banks.using(bank):
            values = arrays()
        if bank in seen:
            equal(values, seen[bank])
        seen[bank] = values
    assert all(not np.array_equal(a, b) for a, b in zip(seen[banks.BUILTIN], seen[alternate]))


def test_bw500_phase_templates(alternate):
    psk = banks.BUILTIN.psk_phase.copy()
    psk[:, 1:393:2] = (psk[:, 1:393:2].astype(int) + 11) % 128
    bank = copy(psk_phase=psk)
    with banks.using(bank):
        ref = bw500_features.REF
        lattice = bw500_features.Lattice()
        equal(lattice.q, bw500_features.Q[:, :9 + lattice.pairs])
        assert not np.any(ref[:, :9])
    assert not np.array_equal(ref, bw500_features.REF)


def test_cq_and_headers_under_a_bank(alternate):
    bank = copy(cq=[alternate.cq], control_offset=41327)
    with banks.using(bank):
        place, perm, pn = cq.tables()
        assert place is bank.cq[0] and perm is bank.cq[1]
        allocation, reference_bins, _ = cq.layout()
        assert allocation is bank.cq_tables['allocation']
        for synth in (lambda: txcq.synth_cq('W9SSJ', 500), lambda: txbeacon.synth_beacon('W9SSJ')):
            with pytest.raises(ValueError, match='not known under this bank'):
                synth()
        detector = cq_stream.CQDetector()
    assert detector.bank is bank and detector._headers == {}
    audio = np.r_[np.zeros(4000), txbeacon.synth_beacon('W9SSJ HEARD'), np.zeros(240000)]
    assert not detector.feed(audio)
    assert [r.text for r in cq_stream.CQDetector().feed(audio)] == ['W9SSJ HEARD']


def test_partial_index_bank():
    records = {bw: [row if bw == 500 and r < 3 else None for r, row in enumerate(rows)]
               for bw, rows in banks.BUILTIN.records.items()}
    with banks.using(copy(records=records, cq=[])):
        equal(tg.bw500_alloc(1), banks.BUILTIN.tables(500, 1)['allocation'])
        with pytest.raises(ValueError, match='cq: record is absent'):
            cq.tables()
        with pytest.raises(ValueError, match='500/r03: record is absent'):
            turbo._il()
        with pytest.raises(ValueError, match='2300/r00: record is absent'):
            varahf2300.chan_perm(0)
