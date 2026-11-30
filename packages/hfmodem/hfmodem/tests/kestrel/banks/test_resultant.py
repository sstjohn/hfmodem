# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Resultant phase fit: the kernel's resultant mode against its NumPy twin in
exact integer sums, the stage-1 gate, and stage 2 against the alias class of
a planted built-in row."""
from collections import defaultdict
import math

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import fit, observe, recover
from hfmodem.tests import native
from .helpers import PHASE_ROWS, phase_values

TRUTH = fit.Hypothesis(mapping='int129-b64')
SIGMAS = (.2, .3, .4, .5, .6)


@pytest.fixture
def backend():
    return native.tablefit()


def builtin_state(band):
    return fit.jump(banks.bank.WHITENER_SEED, 411 * band)


def increments_of(h, state, count, *, sigma=0., ramp=5, seed=0, sign=1):
    values = fit.generator_values(h, state, count + 1).astype(float)
    delta = sign * np.diff(values) + ramp + np.random.default_rng(seed).normal(0, sigma, count)
    q = np.rint(delta % 32 * fit.QUANT).astype(np.int64) % (32 * fit.QUANT)
    return fit.Increments(np.arange(count), q, 32)


def reference(seg, h, states, xors):
    """Per state, XOR and sign, the table sums and the gate, written out longhand."""
    cos, sin = fit.soft_tables(seg.modulus)
    out = {x: [] for x in xors}
    for state in states:
        draws = fit.generator_values(fit.Hypothesis(h.family, h.mapping, h.stride, h.direction), state,
                                     int(seg.cols.max()) + 2)
        for x in xors:
            for sign in (1, -1):
                c = s = 0
                for col, q in zip(seg.cols, seg.q):
                    pi = (int(draws[col + 1]) ^ x) - (int(draws[col]) ^ x)
                    at = (int(q) - fit.QUANT * sign * pi) % len(cos)
                    c, s = c + int(cos[at]), s + int(sin[at])
                if fit.RHO[1] ** 2 * (c * c + s * s) >= (fit.RHO[0] * seg.n * fit.SCALE) ** 2:
                    out[x].append(dict(state=state, sign=sign, cos=c, sin=s))
    return out


def test_tables_are_rounded_half_even_and_the_gate_needs_47_increments_for_tier_one():
    cos, sin = fit.soft_tables(32)
    assert len(cos) == 256 and cos[0] == 4096 and cos[64] == 0 and sin[64] == 4096
    assert np.array_equal(cos, np.rint(4096 * np.cos(2 * np.pi * np.arange(256) / 256)))
    assert fit.min_increments(1, 32) == 47 and fit.RHO == (17, 20)
    trials = fit.soft_trials(1, 32)
    assert trials == 2 ** 24 * 7 * 11 * 2 * 16 * 2 * 5
    assert trials * math.exp(-.7225 * 47) <= 1e-3 < trials * math.exp(-.7225 * 46)
    assert fit.min_increments(2, 32) > fit.min_increments(1, 32)


def test_xor_classes_cover_every_xor_modulo_m_once_with_both_signs():
    classes = fit.soft_batches(fit.hypotheses(1), 32)
    assert set(map(len, classes.values())) == {16}
    v = np.arange(129)
    for x in range(128):
        c = fit._xor_class(x, 32)
        same = ((v ^ x) - (v ^ c)) % 32
        flipped = ((v ^ x) + (v ^ c)) % 32
        assert len(set(same)) == 1 or len(set(flipped)) == 1


@pytest.mark.parametrize('mapping, stride, direction', [
    ('int129-b32', 1, 1), ('int129-b64', 3, -1), ('cint', 2, 1), ('reverse7', 13, -1), ('int128', 409, 1)])
def test_native_resultant_equals_numpy_in_exact_sums(backend, mapping, stride, direction):
    h = fit.Hypothesis(mapping=mapping, stride=stride, direction=direction)
    seg = increments_of(fit.Hypothesis(mapping=mapping, stride=stride, direction=direction, xor=5), 30_000, 60,
                        sigma=1.5, seed=stride)
    window, xors = (28_000, 34_000), [0, 3, 5, 15]
    expected = fit._numpy_resultant(seg, h, xors, window)
    assert any(v['state'] == 30_000 and v['sign'] == 1 for v in expected[5])
    for threads in (1, 3):
        assert fit._native_resultant(backend, seg, h, xors, window, threads) == expected


def test_near_the_gate_the_kernel_prunes_nothing_the_oracle_keeps(backend):
    # At 2.9 units of increment noise the truth's R/n sits near 0.85.
    for seed in range(6):
        seg = increments_of(TRUTH, 777, 60, sigma=2.9, seed=seed)
        expected = fit._numpy_resultant(seg, TRUTH, [0], (700, 900))
        assert fit._native_resultant(backend, seg, TRUTH, [0], (700, 900), 4) == expected
        assert reference(seg, TRUTH, range(770, 790), [0]) == {
            0: [v for v in expected[0] if 770 <= v['state'] < 790]}


@pytest.mark.parametrize('family, mapping', [('msvc', 'int129-b32'), ('park-miller-16807', 'mod'),
                                             ('mt19937', 'res53'), ('xoshiro256ss', 'multiply-high')])
def test_native_resultant_of_other_generators_equals_the_longhand_sums(backend, family, mapping):
    h = fit.Hypothesis(family, mapping)
    seg = increments_of(h, 1702, 80, sigma=1.5, seed=3, sign=-1)
    found = fit._native_resultant(backend, seg, h, [0, 7], (1690, 1715), 2)
    assert found == reference(seg, h, range(1690, 1715), [0, 7])
    assert [(v['state'], v['sign']) for v in found[0]] == [(1702, -1)]


def test_resultant_is_invariant_to_the_integer_ramp(backend):
    found = [fit.resultant_scan(increments_of(TRUTH, 4242, 100, sigma=.5, ramp=k), TRUTH, [0],
                                state_range=(4000, 4500)) for k in (0, 8, 13)]
    assert [[v['state'] for v in f[0]] for f in found] == [[4242]] * 3
    r = [math.hypot(f[0][0]['cos'], f[0][0]['sin']) for f in found]
    assert r[0] == r[1] and r[2] == pytest.approx(r[0], rel=1e-3)


def test_numpy_resultant_runs_without_the_kernel(monkeypatch):
    seg = increments_of(TRUTH, 4242, 100, sigma=.5)
    monkeypatch.setattr(fit, 'backend', None)
    assert [v['state'] for v in fit.resultant_scan(seg, TRUTH, [0], state_range=(4200, 4300))[0]] == [4242]
    with pytest.raises(fit.NativeUnavailable):
        fit.resultant_scan(seg, fit.Hypothesis('msvc'), [0], state_range=(0, 10))


def test_a_row_with_too_few_increments_stays_open():
    seg = increments_of(TRUTH, 4242, 46)
    trial = fit.stage_one(seg, catalogues={1: [TRUTH]}, state_range=(4200, 4300))
    assert trial['short'] == [dict(tier=1, increments=46, needed=47)] and not trial['scans']
    assert not trial['survivors']


def planted(band, sigma, seed, *, offsets=(0,), drop=(), order=4, xor=0, bump=(), table=None, shift=0, source=None):
    """A built-in PSK row as the observer reports it: PSK data, a carrier
    drift, Gaussian cell noise of sigma/sqrt(2) units (sigma on increments,
    per cell when an array) and the confidence the observer's noise model
    gives that noise. ``xor`` and ``bump`` (cells one draw higher) make tables
    the battery does not hold; ``table`` and ``shift`` report built-in row
    ``table``, ``shift`` columns along, as row ``band``."""
    rng = np.random.default_rng(seed)
    n = PHASE_ROWS['psk', band]
    grid = (phase_values(builtin_state(band if table is None else table), np.arange(shift, shift + n)) ^ xor) % 128
    grid[list(bump)] += 1
    data = 128 // order * rng.integers(0, order, n)
    cell = np.asarray(sigma) / math.sqrt(2)
    phase = data - grid + rng.normal(0, cell, n) + rng.uniform(-8, 8) * np.arange(n)
    conf = np.broadcast_to(1 - math.sqrt(2 * math.log(2)) * cell * 2 * math.pi / 128, n).copy()
    conf[list(drop)] = 0
    rows = observe.lattice_rows([dict(kind='tone', bw=500, record=None, band=band, j0=0, offsets=list(offsets),
                                      phase=(phase % 128).tolist(), conf=conf.tolist(), order=order,
                                      source=source or dict(path='planted', start=seed, stop=seed + 1))])['rows']
    return rows[0]


def truth_entry(band):
    return 0, dict(TRUTH.report(), state=builtin_state(band), sign=1, origin_offset=0, tier=1, r=1.)


def family(kind):
    return kind if kind.startswith('alias') or kind.startswith('origin') else 'survivor'


def test_every_alias_of_a_planted_row_loses_by_the_margin(capsys):
    """The calibration behind MARGIN: per noise level and alias family, the
    cells that differ from the truth (D) and the truth's lead (dL)."""
    table = defaultdict(lambda: defaultdict(list))
    for sigma in SIGMAS:
        for band in (0, 1, 2):
            for seed in range(4):
                row = planted(band, sigma, seed)
                seg = fit.increments(row)
                ranked = fit.rank([seg], [truth_entry(band)], 411)
                assert ranked['state'] == builtin_state(band) and ranked['same_table'] == 0
                assert len(ranked['competitors']) == 65
                for c in ranked['competitors']:
                    table[sigma][family(c['kind'])].append((c['D'], c['delta']))
    with capsys.disabled():
        print(f'\nMARGIN {fit.MARGIN}; per sigma_delta and family: D min/median/max, dL min/median/max')
        for sigma, families in table.items():
            for name, values in sorted(families.items()):
                d, delta = np.array(values).T
                print(f'  {sigma:.1f} {name:15s} n={len(d):3d} D {d.min():3.0f}/{np.median(d):5.1f}/{d.max():3.0f}'
                      f'  dL {delta.min():8.1f}/{np.median(delta):8.1f}/{delta.max():8.1f}')
    worst = min(delta for families in table.values() for values in families.values() for _, delta in values)
    assert worst >= fit.MARGIN


@pytest.mark.parametrize('kind', ['alias 2^22', 'alias 2^20', 'alias 2^18'])
def test_a_planted_row_without_the_cells_that_tell_an_alias_apart_stays_open(kind):
    band, sigma = 0, .3
    seg = fit.increments(planted(band, sigma, 1))
    ranked = fit.rank([seg], [truth_entry(band)], 411)
    rival = next(c for c in ranked['competitors'] if c['kind'] == kind)
    h = fit._hypothesis(ranked)
    _, mine = fit._scores(seg, fit._draws(h, [ranked['state']], seg.cell_cols), 1, 1.)
    _, theirs = fit._scores(seg, fit._draws(h, [rival['state']], seg.cell_cols), 1, 1.)
    differ = seg.cell_cols[fit._differ(mine[0], theirs[0], 32)]
    assert len(differ) == rival['D'] > 0 and rival['delta'] >= fit.MARGIN
    held = fit.rank([fit.increments(planted(band, sigma, 1, drop=differ))], [truth_entry(band)], 411)
    rival = next(c for c in held['competitors'] if c['state'] == rival['state'])
    assert rival['delta'] < fit.MARGIN and not held['resolved']


def test_kappa_reads_the_observer_noise_model_and_its_own_error():
    cell = .3 / math.sqrt(2)
    conf = 1 - math.sqrt(2 * math.log(2)) * cell * 2 * math.pi / 128
    expected = math.hypot(cell, fit.OBSERVER_ERROR)
    assert fit.deviation([conf])[0] == pytest.approx(expected)
    assert fit.kappa([conf] * 10, 32) == pytest.approx(1 / (2 * math.pi * expected / 32) ** 2)
    assert fit.deviation([1.])[0] == pytest.approx(fit.deviation([1 - fit.NOISE_RESOLUTION])[0])


def window(band):
    return builtin_state(band) - 50, builtin_state(band) + 50


def test_recovery_offers_a_confirmable_rows_origin_alternatives():
    rows = [planted(0, .4, 5, offsets=(-2, -1, 0, 1, 2))]
    result = fit.recover_cells(dict(rows=rows), floor=0, top_tier=1, catalogues={1: [TRUTH]}, state_range=window(0))
    row, = result['rows']
    assert not result['predictions'] and not row['materialized']
    assert row['leader']['state'] == builtin_state(0) and row['leader']['resolved']
    assert row['materialization_reason'] == 'margin leader awaits frame confirmation'
    assert [(p['xor'], p['origin_offset']) for p in row['candidate_predictions']] == [
        (x, o) for x in (0, 32) for o in (-2, -1, 0, 1, 2)]
    for p in row['candidate_predictions']:
        shifted = phase_values(fit.jump(builtin_state(0), -p['origin_offset']), np.arange(411)) ^ p['xor']
        assert p['residue'] == ((shifted - shifted[0]) % 128).tolist()


def test_recovery_keeps_an_unconfirmable_rows_leader_only_as_a_candidate():
    rows = [planted(2, .4, 6, offsets=(-2, -1, 0, 1, 2))]
    result = fit.recover_cells(dict(rows=rows), floor=0, top_tier=1, catalogues={1: [TRUTH]}, state_range=window(2))
    row, = result['rows']
    assert not result['predictions'] and not row['candidate_predictions'] and not row['materialized']
    assert row['leader']['state'] == builtin_state(2) and row['leader']['resolved']
    assert row['materialization_reason'] == 'no frame confirms this row; leader kept as a candidate'
    elsewhere = fit.recover_cells(dict(rows=rows), floor=0, top_tier=1, catalogues={1: [TRUTH]},
                                  state_range=window(0))['rows'][0]
    assert elsewhere['verdict'] == 'NOT DERIVABLE' and elsewhere['leader'] is None


def test_open_rows_leaders_are_the_candidates_beside_the_bank():
    rows = [planted(2, .4, 6, offsets=(-2, -1, 0, 1, 2))]
    fitted = fit.recover_cells(dict(rows=rows), floor=0, top_tier=1, catalogues={1: [TRUTH]}, state_range=window(2))
    candidate, = recover.phase_candidates(dict(fit=fitted))
    assert {k: candidate[k] for k in ('table', 'row', 'mapping', 'state', 'sign', 'origin_offset', 'resolved')} == dict(
        table='psk', row=2, mapping='int129-b64', state=builtin_state(2), sign=1, origin_offset=0, resolved=True)
    assert candidate['margin'] >= fit.MARGIN and candidate['r'] > .9
    fitted['rows'][0]['materialized'] = True
    assert not recover.phase_candidates(dict(fit=fitted))


def test_stage_one_takes_the_most_confident_increments():
    row = planted(0, .3, 2)
    conf = np.asarray(row['conf'])
    conf[::3] = .6
    seg = fit.increments(dict(row, conf=conf.tolist()))
    assert seg.n == fit.STAGE_ONE and seg.available == len(row['increments']) > 300
    trust = dict(zip(row['cols'], conf))
    chosen = [min(trust[c], trust[c + 1]) for c in seg.cols]
    rest = [min(trust[v['col']], trust[v['col'] + 1]) for v in row['increments'] if v['col'] not in set(seg.cols)]
    assert min(chosen) >= max(rest) and list(seg.cols) == sorted(seg.cols)


def test_a_near_variant_outside_the_battery_leads_by_the_margin_and_stays_open():
    bump = (40, 117, 205, 288, 351)
    row = planted(0, .2, 3, offsets=(-2, -1, 0, 1, 2), bump=bump)
    ranked = fit.rank([fit.increments(planted(0, .2, 3, bump=bump))], [truth_entry(0)], 411)
    assert ranked['margin'] >= fit.MARGIN and 0 < ranked['outliers'] <= len(bump) and not ranked['resolved']
    result = fit.recover_cells(dict(rows=[row]), floor=0, top_tier=1, catalogues={1: [TRUTH]}, state_range=window(0))
    held, = result['rows']
    assert held['leader']['state'] == builtin_state(0) and held['leader']['margin'] >= fit.MARGIN
    assert held['materialization_reason'] == 'leader leaves cells beyond their noise'
    assert not held['candidate_predictions'] and not result['predictions']


def test_at_m_16_the_alias_class_steps_by_2_to_the_17():
    seg = fit.increments(planted(0, .2, 4, order=8))
    assert seg.modulus == 16
    ranked = fit.rank([seg], [truth_entry(0)], 411)
    kinds = [c['kind'] for c in ranked['competitors']]
    assert sum(k.startswith('alias') for k in kinds) + ranked['same_table'] == 127
    assert kinds.count('alias 2^17') == 64 and ranked['state'] == builtin_state(0)
    assert min(c['delta'] for c in ranked['competitors']) > 0


def test_a_truth_with_bit_5_set_offers_its_table_for_confirmation():
    rows = [planted(1, .3, 7, offsets=(-2, -1, 0, 1, 2), xor=32)]
    result = fit.recover_cells(dict(rows=rows), floor=0, top_tier=1, catalogues={1: [TRUTH]}, state_range=window(1))
    row, = result['rows']
    assert row['leader']['xor'] == 0 and row['leader']['resolved']
    truth = phase_values(builtin_state(1), np.arange(411)) ^ 32
    offered = {(p['xor'], p['origin_offset']): p['residue'] for p in row['candidate_predictions']}
    assert len(offered) == 10 and offered[32, 0] == ((truth - truth[0]) % 128).tolist()
    assert offered[0, 0] != offered[32, 0]


def fragment(band, conf, *, j0=100, seed=11):
    """A short reading of ``band`` at symbols j0.. under five origin offsets; a
    cell of confidence 0 is no cell, so no two of ``conf``'s live cells need be
    adjacent."""
    phase = -phase_values(builtin_state(band), np.arange(j0, j0 + len(conf))) % 128
    rows = observe.lattice_rows([dict(kind='tone', bw=500, record=None, band=band, j0=j0, offsets=[-2, -1, 0, 1, 2],
                                      phase=phase.tolist(), conf=list(conf), order=4,
                                      source=dict(path='fragment', start=seed, stop=seed + 1))])['rows']
    row, = rows
    assert all(fit.increments(r) is None for r in row['origin_alternatives'])
    return row


def timeless(value):
    if isinstance(value, dict):
        return {k: timeless(v) for k, v in value.items() if k != 'seconds'}
    if isinstance(value, (list, tuple)):
        return [timeless(v) for v in value]
    return value


FIT = dict(floor=0, top_tier=1, catalogues={1: [TRUTH]}, state_range=window(0))


def exact_reading(state, n, *, nuisance='ramp', edges=False, confidence=None):
    values = fit.generator_values(TRUTH, state, n)
    row = dict(family='psk', row=0, cols=list(range(n)), residue=(values % 32).tolist(),
               modulus=[32] * n, nuisance=nuisance)
    if confidence is not None:
        row['conf'] = [confidence] * n
    if edges:
        row['increments'] = [dict(col=j, value=float((values[j + 1] - values[j]) % 32), modulus=32)
                             for j in range(n - 1)]
    return row


def test_a_noisy_ramp_reading_still_vetoes_a_grossly_wrong_exact_candidate():
    calibrated = exact_reading(1701, 150, nuisance='offset')
    ramp = exact_reading(1801, 150, edges=True, confidence=.99)
    wrong = dict(state=1701, sign=1)
    assert fit._validate(fit.Segment(ramp), TRUTH, wrong, .15) is False
    assert wrong['increment_validation']['errors'] == 140
    row, = fit.recover_cells(dict(rows=[calibrated, ramp]), **dict(FIT, state_range=(1600, 1900)))['rows']
    assert row['verdict'] == 'OPEN'
    assert not row['materialized'] and not row['survivors'] and not row['candidate_predictions']
    # Comparable increments always vote: the 22-miss budget applies even
    # when the reading's reported noise would predict more misses.
    for misses, expected in ((22, True), (23, False), (27, False), (51, False), (52, False), (60, False)):
        noisy = dict(ramp, increments=[dict(edge, value=(edge['value'] + (2 if j < misses else 0)) % 32)
                                      for j, edge in enumerate(ramp['increments'])])
        hit = dict(state=1801, sign=1)
        assert fit._validate(fit.Segment(noisy), TRUTH, hit, .15) is expected
        assert hit['increment_validation']['errors'] == misses


def test_a_low_noise_reading_over_budget_vetoes_a_wrong_table_at_twelve_columns():
    truth = fit.generator_values(TRUTH, 1701, 411).copy()
    truth[np.arange(160, 196, 3)] += 2
    calibrated = dict(family='psk', row=0, nuisance='offset', cols=list(range(150)),
                      residue=(truth[:150] % 32).tolist(), modulus=[32] * 150)
    ramp = dict(family='psk', row=0, nuisance='ramp', cols=list(range(150, 300)),
                residue=(truth[150:300] % 32).tolist(), modulus=[32] * 150, conf=[.999] * 150,
                increments=[dict(col=j, value=float((truth[j + 1] - truth[j]) % 32), modulus=32)
                            for j in range(150, 299)])
    wrong = dict(state=1701, sign=1)
    vote = fit._validate(fit.Segment(ramp), TRUTH, wrong, .15)
    assert wrong['increment_validation']['errors'] == 24
    assert wrong['increment_validation']['increments'] == 149
    result = fit.recover_cells(dict(rows=[calibrated, ramp]), **dict(FIT, state_range=(1600, 1800)))
    row, = result['rows']
    # The calibrated prefix fits state 1701, but its full table is wrong at
    # twelve cells. The accurate ramp reading exceeds the 22-miss budget.
    assert row['verdict'] == 'OPEN' and not row['materialized']
    assert vote is False
    assert not row['survivors'] and not row['candidate_predictions'] and not result['predictions']


@pytest.mark.parametrize('measured', (False, True))
def test_eleven_accurately_contradicted_cells_stay_open_beside_an_exact_generator_fit(measured):
    actual = fit.generator_values(TRUTH, 1701, 411).astype(int)
    contradicted = np.arange(160, 193, 3)
    actual[contradicted] += 2
    prefix = exact_reading(1701, 150, nuisance='offset')
    ramp = dict(family='psk', row=0, nuisance='ramp', cols=list(range(150, 300)),
                residue=(actual[150:300] % 32).tolist(), modulus=[32] * 150, conf=[.999] * 150,
                increments=[dict(col=j, value=float((actual[j + 1] - actual[j]) % 32), modulus=32)
                            for j in range(150, 299)])
    if measured:
        ramp['measured'] = ramp['residue']
    result = fit.recover_cells(dict(rows=[prefix, ramp]), **dict(FIT, state_range=(1700, 1703)))
    row, = result['rows']
    assert row['verdict'] == 'DERIVABLE' and row['materialized']
    assert {hit['state'] for hit in row['survivors']} == {1701}
    prediction, = result['predictions']
    kept = np.setdiff1d(np.arange(411), contradicted)
    # The 22 increment misses fit the identification budget, but cannot make
    # the eleven accurately contradicted cells exact predictions.
    assert prediction['cols'] == kept.tolist()
    assert len(kept) == 400
    assert prediction['residue'] == ((actual[kept] - actual[0]) % 128).tolist()
    assert prediction['modulus'] == [128] * 400
    materialized = observe.materialize(dict(rows=[]), result['predictions'])
    assert np.all(materialized['mod2_res'][0, contradicted] == 0)
    assert np.all(materialized['mod2'][0, contradicted] == 255)
    assert np.all(materialized['mod2_res'][0, kept] == 128)
    assert np.array_equal(materialized['mod2'][0, kept], (actual[kept] - actual[0]) % 128)
    assert row['candidate_predictions'] == result['predictions']


@pytest.mark.parametrize('measured', (False, True))
def test_eleven_low_confidence_contradictions_stay_open_beside_an_exact_generator_fit(measured):
    actual = fit.generator_values(TRUTH, 1701, 411).astype(int)
    contradicted = np.arange(160, 193, 3)
    actual[contradicted] += 8
    prefix = exact_reading(1701, 150, nuisance='offset')
    ramp = dict(family='psk', row=0, nuisance='ramp', cols=list(range(150, 300)),
                residue=(actual[150:300] % 32).tolist(), modulus=[32] * 150, conf=[.95] * 150,
                increments=[dict(col=j, value=float((actual[j + 1] - actual[j]) % 32), modulus=32)
                            for j in range(150, 299)])
    if measured:
        ramp['measured'] = ramp['residue']
    result = fit.recover_cells(dict(rows=[prefix, ramp]), **dict(FIT, state_range=(1700, 1703)))
    row, = result['rows']
    assert row['verdict'] == 'DERIVABLE' and row['materialized']
    assert {hit['state'] for hit in row['survivors']} == {1701}
    prediction, = result['predictions']
    kept = np.setdiff1d(np.arange(411), contradicted)
    # These residuals exceed even the wider confidence-scaled tolerance.
    assert prediction['cols'] == kept.tolist()
    assert prediction['residue'] == ((actual[kept] - actual[0]) % 128).tolist()
    assert prediction['modulus'] == [128] * 400
    materialized = observe.materialize(dict(rows=[]), result['predictions'])
    assert np.all(materialized['mod2_res'][0, contradicted] == 0)
    assert np.all(materialized['mod2'][0, contradicted] == 255)
    assert np.all(materialized['mod2_res'][0, kept] == 128)
    assert np.array_equal(materialized['mod2'][0, kept], (actual[kept] - actual[0]) % 128)
    assert row['candidate_predictions'] == result['predictions']


def test_distinct_correlated_generator_aliases_both_recover_exactly():
    states = (1701, 1701 + 2 ** 18)
    readings = [dict(exact_reading(state, 150, nuisance='offset'), row=band)
                for band, state in enumerate(states)]
    result = fit.recover_cells(dict(rows=readings), **dict(FIT, state_range=(1700, 263846)))
    reports = {row['row']: row for row in result['rows']}
    predictions = {prediction['row']: prediction for prediction in result['predictions']}
    assert set(reports) == set(predictions) == {0, 1}
    for band, state in enumerate(states):
        row = reports[band]
        assert row['verdict'] == 'DERIVABLE' and row['materialized']
        assert {hit['state'] for hit in row['survivors']} == {state}
        truth = fit.generator_values(TRUTH, state, 411).astype(int)
        assert predictions[band]['cols'] == list(range(411))
        assert predictions[band]['residue'] == ((truth - truth[0]) % 128).tolist()
        assert predictions[band]['modulus'] == [128] * 411
    # Even at a nonzero shift, correlated aliases cannot outweigh stronger
    # agreement between each row's own readings at zero shift.
    shifted = dict(exact_reading(fit.jump(states[1], 1), 150, nuisance='offset'), row=1)
    assert not fit._misplaced({('psk', 0): [readings[0], dict(readings[0])],
                              ('psk', 1): [shifted, dict(shifted)]})


def test_an_exact_ramp_match_survives_scanning_despite_its_reported_noise():
    ramp = exact_reading(1801, 150, edges=True, confidence=.99)
    trial = fit.scan_tier(fit.Segment(ramp), 1, state_range=(1800, 1802),
                          catalogue=[TRUTH], interleaved=False)
    assert trial['verdict'] == 'DERIVABLE'
    assert {h['state'] for h in trial['survivors']} == {1801}
    assert all(h['increment_validation']['errors'] == 0 for h in trial['survivors'])
    implicit = exact_reading(1801, 150, confidence=.99)
    implicit.pop('nuisance')
    implicit['anchor_col'] = 0
    row, = fit.recover_cells(dict(rows=[implicit]), **dict(FIT, state_range=(1800, 1802)))['rows']
    assert row['verdict'] == 'DERIVABLE' and row['materialized']
    assert {h['state'] for h in row['survivors']} == {1801}


def test_a_dense_ramp_without_serialized_increments_keeps_the_exact_path():
    dense = exact_reading(1701, 300)
    shorter = exact_reading(1701, 150, edges=True)
    options = dict(FIT, state_range=(1600, 1800))
    alone = fit.recover_cells(dict(rows=[dense]), **options)
    assert alone['rows'][0]['materialized']
    for readings in ([dense, shorter], [shorter, dense]):
        result = fit.recover_cells(dict(rows=readings), **options)
        row, = result['rows']
        assert 'method' not in row and row['materialized']
        assert {h['state'] for h in row['survivors']} == {1701}
        assert result['predictions'] == alone['predictions']


@pytest.mark.parametrize('serialized', (False, True))
def test_a_sparse_ramp_contradiction_prevents_wrong_materialization(serialized):
    truth = fit.generator_values(TRUTH, 1701, 411).astype(int)
    actual = truth.copy()
    cols = np.arange(160, 300, 2)
    actual[cols[::3]] += 2
    calibrated = exact_reading(1701, 150, nuisance='offset')
    sparse = dict(family='psk', row=0, nuisance='ramp', cols=cols.tolist(),
                  residue=(actual[cols] % 32).tolist(), modulus=[32] * len(cols))
    if serialized:
        sparse['increments'] = []
    result = fit.recover_cells(dict(rows=[calibrated, sparse]), **dict(FIT, state_range=(1700, 1703)))
    row, = result['rows']
    assert row['verdict'] == 'OPEN' and not row['materialized']
    assert not row['survivors'] and not row['candidate_predictions'] and not result['predictions']


@pytest.mark.parametrize('serialized', (False, True))
def test_observer_sparse_component_residues_cannot_confirm_a_wrong_table(serialized):
    actual = fit.generator_values(TRUTH, 1701, 411).astype(int)
    actual[164] += 2
    cols = np.array([162, 164, 166])
    sparse, = observe.lattice_rows([dict(kind='tone', band=0, cols=cols.tolist(),
                                       phase=(-actual[cols] % 128).tolist(), conf=[1.] * 3,
                                       order=4)])['rows']
    # Each disconnected run resets its residue origin; measured retains the
    # contradictory phases. Second differences of these zeros are not evidence.
    assert sparse['residue'] == [0, 0, 0] and sparse['increments'] == []
    if not serialized:
        sparse.pop('increments')
    calibrated = exact_reading(1701, 150, nuisance='offset')
    result = fit.recover_cells(dict(rows=[calibrated, sparse]), **dict(FIT, state_range=(1700, 1703)))
    row, = result['rows']
    assert row['verdict'] == 'OPEN' and not row['materialized']
    assert not row['survivors'] and not row['candidate_predictions'] and not result['predictions']


def test_uneven_sparse_ramp_cannot_confirm_a_wrong_table():
    truth = fit.generator_values(TRUTH, 1701, 411).astype(int)
    cols = np.array([160, 162, 165])
    actual = truth[cols].copy()
    actual[2] += 2
    assert np.array([3, -5, 2]) @ (actual - truth[cols]) % 32 == 4
    sparse = dict(family='psk', row=0, nuisance='ramp', cols=cols.tolist(),
                  residue=(actual % 32).tolist(), modulus=[32] * len(cols))
    calibrated = exact_reading(1701, 150, nuisance='offset')
    result = fit.recover_cells(dict(rows=[calibrated, sparse]), **dict(FIT, state_range=(1700, 1703)))
    row, = result['rows']
    assert row['verdict'] == 'OPEN' and not row['materialized']
    assert not row['survivors'] and not row['candidate_predictions'] and not result['predictions']


@pytest.mark.parametrize('legacy', (False, True))
def test_a_shorter_reading_does_not_displace_the_largest_exact_seed(legacy):
    dense = exact_reading(1701, 300, confidence=1.)
    shorter = exact_reading(1701, 150, nuisance='offset', confidence=.9)
    if legacy:
        shorter.pop('nuisance')
        shorter['anchor_col'] = 0
    assert fit.Segment(shorter).ramp is legacy
    result = fit.recover_cells(dict(rows=[dense, shorter]),
                               **dict(FIT, floor=fit.PHASE_FLOOR, state_range=(1700, 1703)))
    row, = result['rows']
    assert row['verdict'] == 'DERIVABLE' and row['materialized']
    assert {h['state'] for h in row['survivors']} == {1701}
    truth = fit.generator_values(TRUTH, 1701, 411).astype(int)
    assert result['predictions'][0]['residue'] == ((truth - truth[0]) % 128).tolist()


@pytest.mark.parametrize('reverse', (False, True))
@pytest.mark.parametrize('count', (2, 10))
def test_the_largest_exact_seed_wins_with_an_insufficient_calibrated_partner(reverse, count):
    calibrated = exact_reading(1701, count, nuisance='offset', confidence=.9)
    ramp = exact_reading(1701, 300, confidence=1.)
    rows = [calibrated, ramp]
    result = fit.recover_cells(dict(rows=rows[::-1] if reverse else rows),
                               **dict(FIT, state_range=(1700, 1703)))
    row, = result['rows']
    assert row['verdict'] == 'DERIVABLE' and row['materialized']
    assert {h['state'] for h in row['survivors']} == {1701}
    truth = fit.generator_values(TRUTH, 1701, 411).astype(int)
    assert result['predictions'][0]['residue'] == ((truth - truth[0]) % 128).tolist()
    # The short reading still validates even though it could not seed a scan.
    for j in range(math.floor(count * .15) + 1):
        calibrated['residue'][j] = (calibrated['residue'][j] + 2) % 32
    contradicted = fit.recover_cells(dict(rows=rows[::-1] if reverse else rows),
                                     **dict(FIT, state_range=(1700, 1703)))
    assert contradicted['rows'][0]['verdict'] == 'OPEN'
    assert not contradicted['rows'][0]['survivors'] and not contradicted['predictions']


@pytest.mark.parametrize('serialized', (False, True))
def test_an_agreeing_stride_two_ramp_leaves_the_exact_row_open(serialized):
    truth = fit.generator_values(TRUTH, 1701, 411).astype(int)
    cols = np.arange(160, 300, 2)
    sparse = dict(family='psk', row=0, nuisance='ramp', cols=cols.tolist(),
                  residue=((truth[cols] + 7 + 5 * cols) % 32).tolist(), modulus=[32] * len(cols))
    if serialized:
        sparse['increments'] = []
    hit = dict(state=1701, sign=1)
    assert fit._validate(fit.Segment(sparse), TRUTH, hit, .15) is False
    calibrated = exact_reading(1701, 150, nuisance='offset')
    result = fit.recover_cells(dict(rows=[calibrated, sparse]), **dict(FIT, state_range=(1700, 1703)))
    row, = result['rows']
    assert row['verdict'] == 'OPEN' and not row['materialized']
    assert not row['survivors'] and not row['candidate_predictions'] and not result['predictions']


@pytest.mark.parametrize('serialized', (False, True))
@pytest.mark.parametrize('cols', ([160, 162, 165], [160, 162, 166, 172]))
def test_a_sparse_ramp_without_adjacent_increments_leaves_the_exact_row_open(serialized, cols):
    truth = fit.generator_values(TRUTH, 1701, 411).astype(int)
    measured = truth[cols].copy()
    measured[2] += 2
    sparse = dict(family='psk', row=0, nuisance='ramp', cols=cols,
                  residue=(measured % 32).tolist(), modulus=[32] * len(cols))
    if serialized:
        sparse['increments'] = []
    hit = dict(state=1701, sign=1)
    assert fit._validate(fit.Segment(sparse), TRUTH, hit, .15) is False
    calibrated = exact_reading(1701, 150, nuisance='offset')
    result = fit.recover_cells(dict(rows=[calibrated, sparse]), **dict(FIT, state_range=(1700, 1703)))
    row, = result['rows']
    assert row['verdict'] == 'OPEN' and not row['materialized']
    assert not row['survivors'] and not row['candidate_predictions'] and not result['predictions']


@pytest.mark.parametrize('confirming', (False, True))
def test_an_exact_candidate_needs_one_confirming_registration_per_reading(confirming):
    calibrated = exact_reading(1701, 150, nuisance='offset')
    sparse = dict(family='psk', row=0, nuisance='ramp', cols=[160, 162],
                  residue=[0, 0], modulus=[32, 32])
    registrations = [sparse, exact_reading(1801, 80)]
    if confirming:
        registrations.append(exact_reading(1701, 80))
    reading = dict(sparse, origin_alternatives=registrations)
    result = fit.recover_cells(dict(rows=[calibrated, reading]), **dict(FIT, state_range=(1700, 1703)))
    row, = result['rows']
    assert row['materialized'] is confirming
    if confirming:
        assert {h['state'] for h in row['survivors']} == {1701}
        truth = fit.generator_values(TRUTH, 1701, 411).astype(int)
        assert result['predictions'][0]['residue'] == ((truth - truth[0]) % 128).tolist()
    else:
        assert row['verdict'] == 'OPEN'
        assert not row['survivors'] and not row['candidate_predictions'] and not result['predictions']


def test_readings_without_comparable_overlap_keep_the_largest_seed():
    a = planted(0, .3, 10, drop=range(200, 394))
    alone, = fit.recover_cells(dict(rows=[a]), **FIT)['rows']
    assert alone['verdict'] == 'DERIVABLE' and alone['leader']['state'] == builtin_state(0)
    for start in (205, 198):
        # Disjoint columns, then a small overlap still below MIN_EFFECTIVE at
        # every tested shift. Neither is evidence of disagreement.
        b = planted(0, .3, 11, drop=range(start))
        assert fit.increments(a).available > fit.increments(b).available
        assert fit._corroborated([[a], [b]]) is None
        for readings in ([a, b], [b, a]):
            row, = fit.recover_cells(dict(rows=readings), **FIT)['rows']
            assert row['verdict'] == 'DERIVABLE'
            assert row['materialization_reason'] == 'margin leader awaits frame confirmation'
            assert timeless(row['leader']) == timeless(alone['leader'])
            assert row['candidate_predictions'] == alone['candidate_predictions']
        # The fallback seed must still participate in the cross-row check.
        misplaced = dict(a, row=1)
        result = fit.recover_cells(dict(rows=[a, b, misplaced]), **FIT)
        assert all(r['verdict'] == 'OPEN' and r['materialization_reason'].startswith('readings match row ')
                   for r in result['rows'])


def test_fragment_readings_without_increments_leave_a_row_on_the_soft_path():
    row = planted(0, .4, 5, offsets=(-2, -1, 0, 1, 2))
    fragments = [fragment(0, [1]), fragment(0, [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], j0=200)]
    alone = fit.recover_cells(dict(rows=[row]), **FIT)
    joined = fit.recover_cells(dict(rows=[row, *fragments]), **FIT)
    assert joined['rows'][0]['method'] == 'resultant'
    assert joined['rows'][0]['leader']['state'] == builtin_state(0)
    assert timeless(joined) == timeless(alone)


def test_an_incrementless_row_takes_the_exact_battery_and_logs_each_scan(caplog):
    vals = fit.generator_values(TRUTH, 1701, 150)
    calibrated = dict(family='psk', row=0, cols=list(range(150)), residue=(vals % 32).tolist(), modulus=[32] * 150,
                      nuisance='offset')
    shorter = dict(calibrated, cols=calibrated['cols'][:80], residue=calibrated['residue'][:80], modulus=[32] * 80)
    assert fit.increments(calibrated) is None and fit.increments(shorter) is None
    with caplog.at_level('INFO', logger=fit.log.name):
        result = fit.recover_cells(dict(rows=[shorter, calibrated]), **dict(FIT, state_range=(1600, 1800)))
    row, = result['rows']
    assert 'method' not in row and row['tiers'][0]['scans']
    assert {v['state'] for v in row['survivors']} == {1701}
    assert any(m.startswith('exact battery: tier 1 scan 1/1 vb6 int129-b64') for m in caplog.messages)


def test_a_ramp_fragment_leaves_an_exact_row_open():
    vals = fit.generator_values(TRUTH, 1701, 150)
    calibrated = dict(family='psk', row=0, cols=list(range(150)), residue=(vals % 32).tolist(), modulus=[32] * 150,
                      nuisance='offset')
    options = dict(FIT, state_range=(1600, 1800))
    alone = fit.recover_cells(dict(rows=[calibrated]), **options)['rows'][0]
    result = fit.recover_cells(dict(rows=[calibrated, fragment(0, [1]), fragment(0, [1, 0, 1], j0=200)]),
                               **options)
    joined, = result['rows']
    assert 'method' not in joined and {v['state'] for v in alone['survivors']} == {1701}
    assert joined['verdict'] == 'OPEN' and not joined['materialized']
    assert not joined['survivors'] and not joined['candidate_predictions'] and not result['predictions']


def test_a_row_whose_every_reading_has_increments_fits_its_largest_reading():
    row = planted(0, .4, 5, offsets=(-2, -1, 0, 1, 2))
    shorter = planted(0, .6, 8, offsets=(-2, -1, 0, 1, 2), drop=range(150, PHASE_ROWS['psk', 0]))
    alone = timeless(fit.recover_cells(dict(rows=[row]), **FIT))
    for rows in ([row, shorter], [shorter, row]):
        both = timeless(fit.recover_cells(dict(rows=rows), **FIT))
        fitted = both['rows'][0]
        assert fitted['method'] == 'resultant' and fitted.pop('corroborated') == 2 and fitted.pop('readings') == 2
        assert both == alone


def test_a_short_corroborating_bridge_seeds_from_its_searchable_long_member():
    n = PHASE_ROWS['psk', 0]
    spans = ((0, 200), (180, 225), (200, 225), (200, 225), (200, 225))
    rows = [planted(0, .3, seed, drop=[*range(start), *range(stop, n)])
            for seed, (start, stop) in zip(range(21, 26), spans)]
    assert [fit.increments(row).available for row in rows] == [199, 44, 24, 24, 24]
    assert fit._corroborated([[r] for r in rows]) == [0, 1]
    row, = fit.recover_cells(dict(rows=rows), **FIT)['rows']
    assert row['verdict'] == 'DERIVABLE'
    assert row['available'] == 199 and row['corroborated'] == 2
    assert row['leader']['state'] == builtin_state(0) == 29318
    assert row['leader']['resolved']
    assert row['candidate_predictions']
    assert row['materialization_reason'] == 'margin leader awaits frame confirmation'


def test_the_floor_reads_the_seed_not_its_partners():
    # Observer confidence is 1 - 0.0409 sigma: 0.965 at sigma 0.856, 0.94 at 1.468.
    seed = planted(0, .856, 5, offsets=(-2, -1, 0, 1, 2))
    partners = [planted(0, 1.468, s, offsets=(-2, -1, 0, 1, 2), drop=range(380, PHASE_ROWS['psk', 0])) for s in (6, 7)]
    row, = fit.recover_cells(dict(rows=[*partners, seed]), **dict(FIT, floor=fit.PHASE_FLOOR))['rows']
    assert row['method'] == 'resultant' and row['corroborated'] == 3
    assert row['median_confidence'] == pytest.approx(fit.row_confidence(seed['origin_alternatives']))
    assert row['median_confidence'] == pytest.approx(.965, abs=.001) and row['leader']['state'] == builtin_state(0)


@pytest.mark.parametrize('sigma', (.1, .5))
def test_a_larger_noisy_exact_seed_beside_calibrated_cells_cannot_emit_a_wrong_table(sigma):
    vals = fit.generator_values(TRUTH, builtin_state(0), 150)
    calibrated = dict(family='psk', row=0, cols=list(range(150)), residue=(vals % 32).tolist(), modulus=[32] * 150,
                      nuisance='offset')
    alone = fit.recover_cells(dict(rows=[calibrated]), **FIT)
    assert alone['rows'][0]['materialized']
    result = fit.recover_cells(dict(rows=[calibrated, planted(0, sigma, 5, offsets=(-2, -1, 0, 1, 2))]), **FIT)
    row, = result['rows']
    assert 'method' not in row
    assert {v['state'] for v in row['survivors']} <= {builtin_state(0)}
    if row['materialized']:
        assert result['predictions'] == alone['predictions']
        assert row['candidate_predictions'] == alone['predictions']
    else:
        # A largest-seed scan with no hits retains the battery's NOT DERIVABLE
        # verdict; a survivor rejected during confirmation leaves the row OPEN.
        assert row['verdict'] in ('OPEN', 'NOT DERIVABLE')
        assert not result['predictions'] and not row['candidate_predictions']


def stray(band, seed):
    """A confident reading of ``band`` that holds no table: uniform phases."""
    n = PHASE_ROWS['psk', band]
    phase = np.random.default_rng(seed).uniform(0, 128, n)
    rows = observe.lattice_rows([dict(kind='tone', bw=500, record=None, band=band, j0=0, offsets=[-2, -1, 0, 1, 2],
                                      phase=phase.tolist(), conf=[.999] * n, order=4,
                                      source=dict(path='stray', start=seed, stop=seed + 1))])['rows']
    return rows[0]


def test_a_row_seeds_from_its_agreeing_readings_not_a_larger_stray_one():
    real = [planted(0, .3, seed, offsets=(-2, -1, 0, 1, 2), drop=range(320, PHASE_ROWS['psk', 0])) for seed in (21, 22, 23)]
    junk = stray(0, 31)
    assert fit.increments(junk).available > max(fit.increments(r).available for r in real)
    row, = fit.recover_cells(dict(rows=[junk, *real]), **FIT)['rows']
    assert row['method'] == 'resultant' and row['corroborated'] == 3 and row['readings'] == 4
    assert row['leader']['state'] == builtin_state(0) and row['leader']['resolved']


def test_a_row_of_only_uncorroborated_readings_stays_open():
    row, = fit.recover_cells(dict(rows=[stray(0, seed) for seed in (31, 32, 33)]), **FIT)['rows']
    assert row['verdict'] == 'OPEN' and row['materialization_reason'] == 'no corroborated reading'
    assert not row['survivors'] and not row['candidate_predictions'] and row['readings'] == 3


@pytest.mark.parametrize('band', (1, 2))
def test_a_misplaced_reading_outside_the_group_leaves_both_rows_derivable(band):
    rows = [planted(band, .3, seed, offsets=(-2, -1, 0, 1, 2))
            for band, seeds in ((1, (101, 102, 103)), (2, (104, 105, 106))) for seed in seeds]
    options = dict(FIT, state_range=window(band))
    alone = fit.recover_cells(dict(rows=rows), **options)
    misplaced = planted(2, .3, 107, offsets=(-2, -1, 0, 1, 2), table=1, shift=1)
    assert fit._corroborated([r['origin_alternatives'] for r in [*rows[3:], misplaced]]) == [0, 1, 2]
    joined = fit.recover_cells(dict(rows=[*rows, misplaced]), **options)
    for expected, actual in zip(alone['rows'], joined['rows']):
        assert actual['corroborated'] == 3
        assert actual['verdict'] == expected['verdict']
        if actual['row'] == band:
            assert actual['verdict'] == 'DERIVABLE'
            assert actual['leader']['state'] == builtin_state(band) and actual['leader']['resolved']
        assert timeless(actual['leader']) == timeless(expected['leader'])
        assert actual['candidate_predictions'] == expected['candidate_predictions']


def test_a_misplaced_reading_inside_the_group_still_opens_both_rows():
    rows = [planted(1, .3, s, offsets=(-2, -1, 0, 1, 2)) for s in (111, 112)]
    rows += [planted(2, .3, s, offsets=(-2, -1, 0, 1, 2), table=1, shift=1) for s in (113, 114, 115)]
    rows += [planted(2, .3, 116, offsets=(-2, -1, 0, 1, 2))]
    assert fit._corroborated([r['origin_alternatives'] for r in rows[2:]]) == [0, 1, 2]
    result = fit.recover_cells(dict(rows=rows), **dict(FIT, state_range=window(1)))
    assert [(r['verdict'], r['materialization_reason']) for r in result['rows']] == [
        ('OPEN', 'readings match row 2 shifted -1'), ('OPEN', 'readings match row 1 shifted 1')]
    assert not any(r['candidate_predictions'] or r.get('leader') for r in result['rows'])


def test_a_group_seeds_from_the_majority_zero_registration_not_its_largest_member():
    shifted = planted(1, .3, 121, offsets=(-2, -1, 0, 1, 2), shift=3)
    partners = [planted(1, .3, s, offsets=(-2, -1, 0, 1, 2), drop=range(end, PHASE_ROWS['psk', 1]))
                for s, end in ((122, 350), (123, 340), (124, 330))]
    assert fit.increments(shifted).available > max(fit.increments(r).available for r in partners)
    groups = [r['origin_alternatives'] for r in [shifted, *partners]]
    chosen = fit._corroborated(groups)
    assert chosen[0] == 1 and set(chosen) == {0, 1, 2, 3}
    options = dict(FIT, state_range=window(1))
    expected, = fit.recover_cells(dict(rows=[partners[0]]), **options)['rows']
    actual, = fit.recover_cells(dict(rows=[shifted, *partners]), **options)['rows']
    assert actual['leader']['state'] == builtin_state(1) and actual['leader']['resolved']
    assert actual['corroborated'] == 4
    assert timeless(actual['leader']) == timeless(expected['leader'])
    assert actual['candidate_predictions'] == expected['candidate_predictions']


def test_a_row_whose_readings_are_another_rows_table_shifted_stays_open():
    rows = [planted(1, .3, seed, offsets=(-2, -1, 0, 1, 2)) for seed in (41, 42)]
    rows += [planted(2, .3, seed, offsets=(-2, -1, 0, 1, 2), table=1, shift=13) for seed in (43, 44)]
    result = fit.recover_cells(dict(rows=rows), **dict(FIT, state_range=window(1)))
    reasons = {r['row']: (r['verdict'], r['materialization_reason']) for r in result['rows']}
    # Either row could hold the misplaced readings, so neither may yield an entry.
    assert reasons == {1: ('OPEN', 'readings match row 2 shifted -13'), 2: ('OPEN', 'readings match row 1 shifted 13')}
    assert not any(r['candidate_predictions'] or r.get('leader') for r in result['rows'])


def test_a_single_burst_of_another_rows_table_shifted_stays_open():
    rows = [planted(1, .3, 41, offsets=(-2, -1, 0, 1, 2)),
            planted(2, .3, 43, offsets=(-2, -1, 0, 1, 2), table=1, shift=13)]
    result = fit.recover_cells(dict(rows=rows), **dict(FIT, state_range=window(1)))
    reasons = {r['row']: (r['verdict'], r['materialization_reason']) for r in result['rows']}
    assert reasons == {1: ('OPEN', 'readings match row 2 shifted -13'), 2: ('OPEN', 'readings match row 1 shifted 13')}
    assert not any(r['candidate_predictions'] or r.get('leader') or 'corroborated' in r for r in result['rows'])


def test_a_pair_of_noisy_readings_corroborates_on_their_confident_stretches():
    n = PHASE_ROWS['psk', 0]
    cores = (np.arange(n) < 230, np.arange(n) >= 160)
    pair = [planted(0, np.where(core, .3, 8.), s, offsets=(-2, -1, 0, 1, 2)) for core, s in zip(cores, (81, 82))]
    for reading in pair:
        alone, = fit.recover_cells(dict(rows=[reading]), **FIT)['rows']
        assert alone['leader']['state'] == builtin_state(0)
    row, = fit.recover_cells(dict(rows=pair), **FIT)['rows']
    assert row['corroborated'] == 2 and row['leader']['state'] == builtin_state(0)


def test_a_misplaced_majority_beside_an_exact_row_opens_both():
    vals = fit.generator_values(TRUTH, builtin_state(1), 150)
    calibrated = dict(family='psk', row=1, cols=list(range(150)), residue=(vals % 32).tolist(), modulus=[32] * 150,
                      nuisance='offset')
    misplaced = [planted(2, .3, s, offsets=(-2, -1, 0, 1, 2), table=1, shift=13) for s in (43, 44)]
    result = fit.recover_cells(dict(rows=[calibrated, *misplaced, planted(2, .3, 45, offsets=(-2, -1, 0, 1, 2))]),
                               **dict(FIT, state_range=window(1)))
    reasons = {r['row']: (r['verdict'], r['materialization_reason']) for r in result['rows']}
    assert reasons == {1: ('OPEN', 'readings match row 2 shifted -13'), 2: ('OPEN', 'readings match row 1 shifted 13')}
    assert not result['predictions'] and not any(r.get('leader') for r in result['rows'])


def test_overlapping_windows_of_one_recording_are_one_burst():
    rows = [planted(0, .3, s, offsets=(-2, -1, 0, 1, 2), source=dict(path='rec', start=start, stop=start + 1000))
            for s, start in ((5, 0), (6, 500))]
    row, = fit.recover_cells(dict(rows=[*rows, stray(0, 31)]), **FIT)['rows']
    assert row['verdict'] == 'OPEN' and row['materialization_reason'] == 'no corroborated reading'
    apart = [planted(0, .3, s, offsets=(-2, -1, 0, 1, 2), source=dict(path='rec', start=start, stop=start + 1000))
             for s, start in ((5, 0), (6, 1000))]
    row, = fit.recover_cells(dict(rows=[*apart, stray(0, 31)]), **FIT)['rows']
    assert row['corroborated'] == 2


def constant(band, seed):
    """A confident pilot or carrier reading of ``band``: its phase advances by one step a symbol."""
    n = PHASE_ROWS['psk', band]
    phase = 3. * np.arange(n) + np.random.default_rng(seed).normal(0, .2, n)
    rows = observe.lattice_rows([dict(kind='tone', bw=500, record=None, band=band, j0=0, offsets=[-2, -1, 0, 1, 2],
                                      phase=(phase % 128).tolist(), conf=[.999] * n, order=4,
                                      source=dict(path='constant', start=seed, stop=seed + 1))])['rows']
    return rows[0]


def test_constant_readings_neither_corroborate_nor_seed():
    real = [planted(0, .3, s, offsets=(-2, -1, 0, 1, 2)) for s in (61, 62)]
    row, = fit.recover_cells(dict(rows=[constant(0, 51), constant(0, 52), *real]), **FIT)['rows']
    assert row['corroborated'] == 2 and row['readings'] == 4 and row['leader']['state'] == builtin_state(0)
    alone, = fit.recover_cells(dict(rows=[constant(0, 51), constant(0, 52), real[0]]), **FIT)['rows']
    assert alone['materialization_reason'] == 'no corroborated reading'


def test_psk_rows_heard_together_are_not_misplaced():
    rows = [planted(band, .3, 71 + band, offsets=(-2, -1, 0, 1, 2)) for band in range(3)]
    rows += [planted(band, .3, 74 + band, offsets=(-2, -1, 0, 1, 2)) for band in range(3)]
    result = fit.recover_cells(dict(rows=rows), **FIT)
    assert len(result['rows']) == 3 and all(r.get('corroborated') == 2 for r in result['rows'])
    assert result['rows'][0]['leader']['state'] == builtin_state(0)


def test_ofdm_rows_heard_together_are_not_misplaced():
    rng = np.random.default_rng(91)
    table = banks.BUILTIN.ofdm_phase[27:38, :154].astype(int)
    phase = 32 * rng.integers(0, 4, table.shape) - table + rng.normal(0, .2, table.shape)
    rows = observe.lattice_rows([dict(kind='ofdm', first_bin=27, j0=0, offsets=[0], phase=(phase % 128).tolist(),
                                      conf=np.full(table.shape, .99).tolist(), order=4, qam=False,
                                      source=dict(path='ofdm', start=0, stop=1))])['rows']
    assert sorted(r['row'] for r in rows) == list(range(27, 38))
    result = fit.recover_cells(dict(rows=rows), **FIT)
    assert len(result['rows']) == 11
    assert not any(r['materialization_reason'].startswith('readings match') for r in result['rows'])
