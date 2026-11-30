# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from contextvars import ContextVar
import json
import math
import platform

import numpy as np
import pytest

from hfmodem.core import p1_native, rx_native as rx
from hfmodem.shrike import onair, p1rx, pactor1, rxfront
from hfmodem.tests import evidence
from hfmodem.tests.shrike.rx_native_audit import auditor
from hfmodem.tests.native import receive_dsp


@pytest.fixture(autouse=True)
def receive_build():
    receive_dsp()


FS = 48000
CALIBRATION_SEEDS = tuple(range(120000, 120128))
VALIDATION_SEEDS = tuple(range(130000, 130032))
CALIBRATION_DATE = '2026-11-12'
_REPORTS = ContextVar('p1_grid_reports', default=None)
# Unit-amplitude rectangular tones at 100 baud: |m-s| <= 480;
# eye scores range from -4*480 to 12*480, hence a gap scale of 16*480.
# Excess is a unit ratio; errors span 12 bits; eligibility is in samples;
# first-accepted priorities span 4096 trials plus the no-selection sentinel.
BOUNDARY_SCALES = dict(bit=480., eye=7680., excess=1., nearest=12.,
                       acceptance=12., eligibility=1., ordering=4097.)
BOUNDARY_EPS = {name: 1e-6 * scale for name, scale in BOUNDARY_SCALES.items()}
BOUNDARY_FUNCTIONS = dict(
    bit='mark - space > 0 at the selected absolute start and channel bit',
    eye='score[reference winner] - max(score[other]); first argmax',
    excess='excess - threshold >= 0; evaluated after zero errors',
    nearest='errors[challenger] - errors[reference winner]; first argmin, sense then word',
    acceptance='0.5 - nearest errors > 0; zero-error gate before excess',
    eligibility='hi - lo - 12*sps + 0.5 > 0; integer sample support',
    ordering='priority[reference selection] - max(priority[other]); first accepted, then sentinel')
# Provisional calibration: 128 cases, 120000:120128 and waveform seeds 121000:121128.
# 2026-11-12, Darwin arm64, p1-f32-scalar-h64-v1; perf/p1_grid_measure.py --calibrate.
BIT_BOUND = 0.0005113184170295244
EYE_BOUND = 0.007831867357999435
EXCESS_BOUND = 1.0000008526512829e-06
NEAREST_BOUND = 1.2e-05
ACCEPTANCE_BOUND = 1.2e-05
ELIGIBILITY_BOUND = 1e-06
ORDERING_BOUND = 0.004097
CALIBRATION_MAX = {
    'bit': 1.5659208514762213e-05,
    'eye': 7.593367899971781e-05,
    'excess': 4.263256414560601e-13,
    'nearest': 0.0,
    'acceptance': 0.0,
    'eligibility': 0.0,
    'ordering': 0.0,
}
CALIBRATION_DECISIONS = {
    'bit': 10980,
    'eye': 915,
    'excess': 191,
    'nearest': 915,
    'acceptance': 915,
    'eligibility': 1024,
    'ordering': 128,
}


def frozen_bounds():
    return dict(bit=BIT_BOUND, eye=EYE_BOUND, excess=EXCESS_BOUND,
                nearest=NEAREST_BOUND, acceptance=ACCEPTANCE_BOUND,
                eligibility=ELIGIBILITY_BOUND, ordering=ORDERING_BOUND)


def grid(audio, positions=None, **kwargs):
    return rx.cs_grid(audio, positions, backend=rx.NATIVE_P1,
                       allow_unadmitted=True, **kwargs)


def anchored_positions(length, since_tx=0):
    lo = max(0., .020 - since_tx / FS)
    hi = min(.130 - since_tx / FS, (length - .12 * FS) / FS)
    at, positions = lo, []
    while at <= hi:
        positions.append(at)
        at += .002
    return positions


def reference(audio, positions, *, duration=.12, baud=100, mark=1400., space=1600.,
              threshold=1.4, msb_first=False, stop_first=True):
    rows, selected = [], None
    sps = FS // baud
    for order, at in enumerate(positions):
        lo = max(0, int((at - p1rx.CS_SEARCH_S) * FS))
        hi = min(len(audio), int((at + duration + p1rx.CS_SEARCH_S) * FS))
        row = dict(order=order, position=at, bounds=(lo, hi), eye_winner=None,
                   eye_margin=None, bits=None, bit_margins=None, cs=None, excess=None, reason='short',
                   starts=np.arange(0, dtype=np.int64), scores=np.zeros(0))
        if hi - lo >= 12 * sps:
            x = np.concatenate([audio[lo:hi].astype(float), np.zeros(2 * sps)])
            tones = p1rx._Tones(x, sps, mark, space, native=False)
            starts = np.arange(tones.n - 13 * sps, dtype=np.int64)
            idx = starts[:, None] + np.arange(12) * sps
            end = starts[:, None] + (12 + np.arange(2)) * sps
            scores = (np.abs(tones.mark[idx] - tones.space[idx]).sum(axis=1)
                      - tones.env[end].sum(axis=1))
            winner = p1_native.eye_argmax_numpy(tones.mark, tones.space, tones.env,
                                                starts, sps, 12, 2)
            assert winner == p1_native.eye_argmax(tones.mark, tones.space, tones.env,
                                                 starts, sps, 12, 2)
            bits = tuple((tones.mark[winner + np.arange(12) * sps]
                          > tones.space[winner + np.arange(12) * sps]).astype(int))
            cs = p1rx.nearest_cs(list(bits if msb_first else bits[::-1]))
            level = onair._candidate_excess(audio, at) if cs[1] == 0 else None
            reason = ('errors' if cs[1] else
                      'accepted' if level >= threshold else 'low-excess')
            row.update(starts=starts + lo, scores=scores, eye_winner=winner + lo,
                       eye_margin=(float(scores[winner] - np.delete(scores, winner).max())
                                   if len(scores) > 1 else np.inf),
                       bits=bits, cs=tuple(cs), excess=level, reason=reason)
            row['_tones'] = tones
            row['bit_margins'] = tones.mark[winner + np.arange(12) * sps] - tones.space[
                winner + np.arange(12) * sps]
            if reason == 'accepted' and selected is None:
                selected = order
        rows.append(row)
        if selected is not None and stop_first:
            break
    return dict(trials=rows, selected=selected, threshold=threshold,
                msb_first=msb_first, baud=baud, audio=audio, frequencies=(mark, space))


def random_cases(seeds=VALIDATION_SEEDS):
    for seed in seeds:
        rng = np.random.default_rng(seed)
        baud = int(rng.choice([100, 200]))
        length = int(rng.integers(9000, 18000))
        x = rng.normal(0, rng.uniform(.001, .08), length).astype(np.float32)
        if seed % 3:
            x += rng.uniform(.1, 4.) * waveform(
                int(rng.integers(6)), int(rng.integers(2)), baud,
                seed=seed + 1000, at=int(rng.integers(0, 1800)), length=length)
        positions = sorted(rng.uniform(0, .20, 7))
        positions.append(positions[-1])
        yield f'seed{seed}', x, positions, dict(
            baud=baud, duration=float(rng.uniform(.06, .15)),
            threshold=float(rng.uniform(.5, 5.)), msb_first=bool(seed % 2),
            stop_first=False)


def word_errors(bits, msb_first):
    window = bits if msb_first else bits[::-1]
    read = sum(int(bit) << (11 - j) for j, bit in enumerate(window))
    return np.array([(read ^ (0xfff if sense else 0) ^ word).bit_count()
                     for sense in (0, 1) for word in pactor1.CS_WORDS])


def first_tone_difference(actual, expected, row, samples):
    audio, sps = expected['audio'], FS // expected['baud']
    mark, space = expected['frequencies']
    if '_tones' not in actual:
        bank = rx.tone_bank(len(audio), mark=mark, space=space,
                            backend=rx.NATIVE_P1, allow_unadmitted=True,
                            arithmetic_id=actual['arithmetic_id'])
        bank.push(audio)
        actual['_tones'] = bank.series(sps)
    tones, ref = actual['_tones'], row['_tones']
    lo, hi = row['bounds']
    for sample in sorted(set(samples)):
        if sample >= hi:
            continue
        if sample + sps <= hi:
            pair = (tones.mark[sample], tones.space[sample])
        else:
            key = ('_tail', hi)
            if key not in actual:
                bank = rx.tone_bank(sps - 1, start=hi - sps + 1,
                                    mark=mark, space=space, backend=rx.NATIVE_P1,
                                    allow_unadmitted=True, arithmetic_id=actual['arithmetic_id'])
                bank.push(audio[hi - sps + 1:hi])
                actual[key] = bank.series(sps, length=2 * sps - 2, pad=True)
            tail = actual[key]
            j = sample - (hi - sps + 1)
            pair = (tail.mark[j], tail.space[j])
        for name, av, bv in zip(('mark', 'space'), pair,
                                (ref.mark[sample - lo], ref.space[sample - lo])):
            if av != bv:
                return dict(stage='front_end', value=name, sample=int(sample),
                            native=float(av), reference=float(bv))
    return None


def first_profile_difference(actual, expected, position):
    if '_profile' not in actual:
        bank = rx.hann_bank(len(expected['audio']), backend=rx.NATIVE_P1, allow_unadmitted=True,
                            arithmetic_id=actual['arithmetic_id'])
        bank.push(expected['audio'])
        actual['_profile'] = bank.profile().values
        actual['_reference_profile'] = rxfront._cs_profile(expected['audio'])
    native, ref = actual['_profile'], actual['_reference_profile']
    selected = (ref[2] >= position) & (ref[2] <= position + .12)
    for j in np.flatnonzero(selected):
        if native[0][j] != ref[0][j]:
            return dict(stage='front_end', value='profile.p1', frame=int(j),
                        centre=float(ref[2][j]), native=float(native[0][j]),
                        reference=float(ref[0][j]))
    return None


def audit_records(actual, expected, bounds=None):
    bounds = frozen_bounds() if bounds is None else bounds
    report = dict(boundaries={name: dict(decisions=0, flips=0, consequences=0,
                  max_abs_g_ref=0., max_deviation=0., max_consequence_deviation=0.)
                  for name in bounds}, flips=[], consequences=[], violations=[],
                  candidates=[], missing_candidates=[], selected_trial_differences=[],
                  candidate_differences=0, ordering_differences=0,
                  accepted_word_differences=0, selected_trial_difference_count=0,
                  candidate_differences_outside_bound=0, ordering_differences_outside_bound=0)

    check, consequence = auditor(report, bounds)

    rows_a, rows_b = actual['trials'], expected['trials']
    acceptance_nodes = {}
    if len(rows_a) != len(rows_b):
        report['violations'].append(dict(kind='missing_candidates', native=len(rows_a),
                                        reference=len(rows_b), ancestor_chains=[]))
    for a, b in zip(rows_a, rows_b):
        order = b['order']
        geometry_identical = (a['order'], a['position'], a['bounds']) == (
            order, b['position'], b['bounds'])
        if not geometry_identical:
            report['ordering_differences'] += 1
            report['ordering_differences_outside_bound'] += 1
            report['violations'].append(dict(kind='candidate_order', order=order, ancestor_chains=[]))
        if not np.array_equal(a['starts'], b['starts']):
            report['violations'].append(dict(kind='starts', order=order, ancestor_chains=[]))
            continue
        ga = a['bounds'][1] - a['bounds'][0] - 12 * (FS // expected['baud']) + .5
        gb = b['bounds'][1] - b['bounds'][0] - 12 * (FS // expected['baud']) + .5
        eligibility = check('eligibility', ga, gb, a['eye_winner'] is not None,
              b['eye_winner'] is not None, order, inputs_identical=geometry_identical)
        if b['eye_winner'] is None or a['eye_winner'] is None:
            if (a['eye_winner'] is None) != (b['eye_winner'] is None):
                acceptance_nodes[order] = consequence('candidate', order, a['cs'], b['cs'], [eligibility])
            for row in (a, b):
                if row['eye_winner'] is None and (row['scores'].size or
                        any(row[k] is not None for k in
                            ('bits', 'bit_margins', 'cs', 'excess', 'eye_margin')) or
                        row['reason'] != 'short'):
                    report['violations'].append(dict(kind='short_payload', order=order))
            continue
        if any(row['bits'] is None or row['bit_margins'] is None or
               len(row['bits']) != 12 or len(row['bit_margins']) != 12 for row in (a, b)):
            report['violations'].append(dict(kind='bit_geometry', order=order))
            continue
        ai, bi = a['eye_winner'] - a['bounds'][0], b['eye_winner'] - b['bounds'][0]
        if a['scores'].dtype != np.float64:
            report['violations'].append(dict(kind='score_dtype', order=order))
        if np.argmax(a['scores']) != ai or np.argmax(b['scores']) != bi:
            report['violations'].append(dict(kind='first_argmax', order=order))
        sps = FS // expected['baud']
        eye_source, eye_node = None, None
        if ai != bi:
            samples = [b['bounds'][0] + i + j * sps
                       for i in (ai, bi) for j in range(14)]
            eye_source = first_tone_difference(actual, expected, b, samples)
        if len(b['scores']) > 1:
            ga = a['scores'][bi] - np.delete(a['scores'], bi).max()
            gb = b['scores'][bi] - np.delete(b['scores'], bi).max()
            pair_deviation = np.max(np.abs((a['scores'][bi] - a['scores'])
                                          - (b['scores'][bi] - b['scores'])))
            eye_node = check('eye', ga, gb, a['eye_winner'], b['eye_winner'], order,
                inputs_identical=np.array_equal(a['scores'], b['scores']),
                source=eye_source, source_inputs_identical=geometry_identical,
                gap_deviation=pair_deviation, native_start=a['eye_winner'],
                reference_start=b['eye_winner'])
        bit_nodes, first_bit = [], None
        for j, (av, bv) in enumerate(zip(a['bits'], b['bits'])):
            if av != bv and first_bit is None:
                first_bit = j
            same_start = a['eye_winner'] == b['eye_winner']
            source = None
            if same_start:
                source = first_tone_difference(actual, expected, b,
                                               [b['eye_winner'] + j * sps])
            node = check('bit', a['bit_margins'][j], b['bit_margins'][j], av, bv, order,
                inputs_identical=same_start and source is None and
                    a['bit_margins'][j] == b['bit_margins'][j],
                parents=() if same_start else (eye_node,), source=source,
                source_inputs_identical=geometry_identical and same_start,
                bit=j, native_start=a['eye_winner'], reference_start=b['eye_winner'])
            if av != bv:
                bit_nodes.append(node)
        for row in (a, b):
            reason = ('errors' if row['cs'][1] else
                      'accepted' if row['excess'] is not None and
                      row['excess'] >= expected['threshold'] else 'low-excess')
            if row['reason'] != reason:
                report['violations'].append(dict(kind='acceptance_reason', order=order))
            if tuple(int(v > 0) for v in row['bit_margins']) != row['bits']:
                report['violations'].append(dict(kind='bit_sign', order=order))
        ea, eb = word_errors(a['bits'], expected['msb_first']), word_errors(
            b['bits'], expected['msb_first'])
        wa, wb = int(np.argmin(ea)), int(np.argmin(eb))
        for row, errors, winner in ((a, ea, wa), (b, eb, wb)):
            if row['cs'] != (winner % 6, int(errors[winner]), winner // 6):
                report['violations'].append(dict(kind='nearest_first_argmin', order=order))
        challenger = wa if wa != wb else int(np.argmin(np.where(
            np.arange(12) == wb, 99, eb)))
        ga, gb = float(ea[challenger] - ea[wb]), float(eb[challenger] - eb[wb])
        pair_deviation = float(np.max(np.abs((ea - ea[wb]) - (eb - eb[wb]))))
        same_bits = a['bits'] == b['bits']
        nearest_node = check('nearest', ga, gb, wa, wb, order,
            inputs_identical=same_bits, parents=bit_nodes, gap_deviation=pair_deviation,
            native_cs=a['cs'], reference_cs=b['cs'], first_bit=first_bit,
            native_start=a['eye_winner'], reference_start=b['eye_winner'])
        error_node = check('acceptance', .5 - a['cs'][1], .5 - b['cs'][1],
            a['cs'][1] == 0, b['cs'][1] == 0, order,
            inputs_identical=same_bits, parents=bit_nodes)
        excess_node = None
        if a['excess'] is not None and b['excess'] is not None:
            ga, gb = a['excess'] - expected['threshold'], b['excess'] - expected['threshold']
            source = first_profile_difference(actual, expected, b['position']) if ga != gb else None
            excess_node = check('excess', ga, gb, ga >= 0, gb >= 0, order,
                inputs_identical=ga == gb, source=source,
                source_inputs_identical=geometry_identical)
        elif (a['excess'] is None) != (b['excess'] is None):
            excess_node = consequence('excess', order, a['excess'], b['excess'], [error_node])
        candidate_nodes = bit_nodes + [nearest_node, error_node, excess_node]
        if (a['bits'], a['cs'], a['reason']) != (b['bits'], b['cs'], b['reason']):
            report['candidate_differences'] += 1
            candidate = consequence('candidate', order, (a['bits'], a['cs'], a['reason']),
                (b['bits'], b['cs'], b['reason']), candidate_nodes,
                native_cs=a['cs'], reference_cs=b['cs'], native_reason=a['reason'],
                reference_reason=b['reason'], native_start=a['eye_winner'],
                reference_start=b['eye_winner'], first_bit=first_bit)
            candidate['outside_bound'] = not candidate['permitted']
            report['candidate_differences_outside_bound'] += int(not candidate['permitted'])
            report['candidates'].append(candidate)
        accepted_a = a['cs'] if a['reason'] == 'accepted' else None
        accepted_b = b['cs'] if b['reason'] == 'accepted' else None
        if accepted_a != accepted_b:
            report['accepted_word_differences'] += 1
            acceptance_nodes[order] = consequence('accepted_word', order,
                accepted_a, accepted_b, candidate_nodes)
    for side, rows in (('native', rows_a), ('reference', rows_b)):
        for row in rows[min(len(rows_a), len(rows_b)):]:
            missing = consequence('missing_candidate', row['order'],
                row['cs'] if side == 'native' else None,
                row['cs'] if side == 'reference' else None, acceptance_nodes.values(),
                present_in=side, reason=row['reason'])
            report['missing_candidates'].append(missing)
        selected = next((r['order'] for r in rows if r['reason'] == 'accepted'), None)
        if selected != (actual if side == 'native' else expected)['selected']:
            report['violations'].append(dict(kind='first_accepted', side=side, ancestor_chains=[]))
    priority = [np.array([len(rows) - i if r['reason'] == 'accepted' else -1
                          for i, r in enumerate(rows)] + [0]) for rows in (rows_a, rows_b)]
    winner = expected['selected'] if expected['selected'] is not None else len(rows_b)
    if len(rows_a) == len(rows_b):
        ga, gb = [float(p[winner] - np.delete(p, winner).max(initial=-1)) for p in priority]
        check('ordering', ga, gb, actual['selected'], expected['selected'], -1,
              inputs_identical=np.array_equal(*priority), parents=acceptance_nodes.values())
    if actual['selected'] != expected['selected']:
        selection = consequence('selected_trial', -1, actual['selected'], expected['selected'],
                                acceptance_nodes.values())
        report['selected_trial_differences'].append(selection)
        report['selected_trial_difference_count'] += 1
        report['ordering_differences'] += 1
        report['ordering_differences_outside_bound'] += int(not selection['permitted'])
        report['violations'].append(dict(kind='ordering_difference', **selection))
    for root in report['flips']:
        root['consequences'] = [node['id'] for node in report['consequences']
            if any(ancestor['id'] == root['id'] for ancestor in node['first_differing_ancestors'])]
    for name, stat in report['boundaries'].items():
        stat['ceiling'] = max(1, math.floor(.001 * stat['decisions']))
        stat['ceiling_pass'] = stat['flips'] <= stat['ceiling']
        if not stat['ceiling_pass']:
            report['violations'].append(dict(kind='ceiling', boundary=name, **stat,
                ancestor_chains=[r['ancestor_chains'] for r in report['flips'] if r['boundary'] == name]))
    return report



def aggregate_boundaries(reports):
    totals = {name: dict(decisions=0, flips=0) for name in BOUNDARY_EPS}
    for report in reports:
        for name, stat in report['boundaries'].items():
            totals[name]['decisions'] += stat['decisions']
            totals[name]['flips'] += stat['flips']
    for stat in totals.values():
        stat['ceiling'] = max(1, math.floor(.001 * stat['decisions']))
        stat['ceiling_pass'] = stat['flips'] <= stat['ceiling']
    return totals


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def assert_records(actual, expected):
    report = audit_records(actual, expected)
    if _REPORTS.get() is not None:
        _REPORTS.get().append(report)
    assert not report['violations'], json.dumps(report, indent=2, default=json_scalar)
    assert actual['stages'] == [f'RX_STAGE:p1.{s}:v1'
                                for s in ('front_end', 'sync_timing', 'demod_softs', 'decision')]
    return report


def waveform(word=0, sense=0, baud=100, *, seed=10101, at=1827, length=13001,
             frequencies=(1400., 1600.), noise=.0003):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, noise, length)
    if baud == 100 and frequencies == (1400., 1600.):
        burst = pactor1.control_signal(word, invert=bool(sense))
    else:
        bits = ((pactor1.CS_WORDS[word] >> np.arange(12)) & 1) ^ sense
        f = np.repeat(np.where(bits, *frequencies), FS // baud)
        burst = .11 * np.cos(2 * np.pi * np.cumsum(f) / FS)
    count = min(len(burst), length - at)
    x[at:at + count] += burst[:count]
    return x.astype(np.float32)


def deterministic_cases():
    for baud in (100, 200):
        for sense in (0, 1):
            for word in range(6):
                for noise in (0., .0003):
                    yield (f'word{word}-sense{sense}-{baud}-noise{noise}',
                           waveform(word, sense, baud, noise=noise), baud)
    yield 'silence', np.zeros(12000, np.float32), 100
    yield 'empty', np.zeros(0, np.float32), 100
    yield 'short', np.zeros(5759, np.float32), 100


@pytest.fixture(autouse=True)
def native(record_property):
    pytest.importorskip('hfmodem.core._dsp')
    reports = []
    token = _REPORTS.set(reports)
    try:
        yield
    finally:
        record_property('grid_differential', json.dumps(reports, default=json_scalar))
        _REPORTS.reset(token)


@pytest.mark.parametrize('baud', [100, 200])
@pytest.mark.parametrize('sense', [0, 1])
@pytest.mark.parametrize('word', range(6))
@pytest.mark.parametrize('noise', [0., .0003])
def test_grid_every_word_and_sense(word, sense, baud, noise):
    x = waveform(word, sense, baud, noise=noise)
    positions = [0., .020, .038, .070, .12, .20]
    actual = grid(x, positions, baud=baud, stop_first=False)
    expected = reference(x, positions, baud=baud, stop_first=False)
    assert_records(actual, expected)
    assert any(t['cs'] == (word, 0, sense) for t in actual['trials'])
    if baud == 100:
        assert [t['cs'] for t in expected['trials']] == [
            None if (cs := p1rx.decode_control_signal(x, at, .12)) is None else tuple(cs)
            for at in positions]
        assert list(p1rx._control_signal_trials(x, positions, .12)) == [
            p1rx.decode_control_signal(x, at, .12) for at in positions]


@pytest.mark.parametrize('length', [0, 1, 2879, 2880, 5759, 5760, 5761, 6719, 6720])
@pytest.mark.parametrize('baud', [100, 200])
def test_grid_short_audio_boundary_starts_and_ties(length, baud):
    x = np.zeros(length, np.float32)
    x[::2] = -0.
    positions = [0., .02, .045, .045 + 1 / FS, .12, .3]
    actual = grid(x, positions, baud=baud, stop_first=False)
    assert_records(actual, reference(x, positions, baud=baud, stop_first=False))
    for row in actual['trials']:
        if row['cs'] is not None:
            assert row['eye_winner'] == row['starts'][0]
            assert row['cs'] == (0, 6, 0)
            assert np.all(row['scores'] == 0)
            if len(row['scores']) > 1:
                assert row['eye_margin'] == 0


@pytest.mark.parametrize('since_tx', [-480, 0, 1, 960, 5279, 6240, 7000])
def test_grid_anchored_positions_and_first_acceptable(since_tx):
    x = waveform()
    positions = anchored_positions(len(x), since_tx)
    actual = grid(x, since_tx=since_tx)
    assert actual['positions'] == positions
    assert_records(actual, reference(x, positions))
    got = onair._anchored_answer(x, since_tx)
    selected = actual['selected']
    if got is None:
        assert selected is None
    else:
        row = actual['trials'][selected]
        assert (row['cs'], row['position']) == (tuple(got[0]), got[1])
        assert abs(row['excess'] - got[2]) < 1e-9 * max(1., got[2])


def test_grid_continues_after_zero_error_low_excess():
    x = waveform(at=4000, length=18000)
    positions = [.040, .060, .080]
    all_rows = reference(x, positions, stop_first=False)['trials']
    assert all(row['cs'][1] == 0 for row in all_rows)
    levels = [r['excess'] for r in all_rows]
    assert levels[0] < levels[1]
    threshold = (levels[0] + levels[1]) / 2
    actual = grid(x, positions, threshold=threshold)
    assert_records(actual, reference(x, positions, threshold=threshold))
    assert actual['selected'] == 1
    assert [r['reason'] for r in actual['trials']] == ['low-excess', 'accepted']
    assert actual['counts']['profile_evaluations'] == 1


def test_grid_shares_identical_scores_and_separates_boundary_padding():
    x = np.random.default_rng(10102).normal(0, .1, 14003).astype(np.float32)
    positions = [.05, .05, .052, .054, .2, .202, .2]
    actual = grid(x, positions, stop_first=False)
    assert_records(actual, reference(x, positions, stop_first=False))
    c = actual['counts']
    assert c['eye_requests'] > c['eye_evaluations'] == c['unique_eye_keys']
    assert c['tone_requests'] > c['tone_evaluations'] == c['unique_tone_keys']
    assert c['series_evaluations'] == c['unique_series_keys'] == 5
    a, b = actual['trials'][:2]
    np.testing.assert_array_equal(a['scores'], b['scores'])
    # Same absolute starts, different padded right edges: these are different scores.
    a, b = actual['trials'][0], actual['trials'][2]
    common = np.intersect1d(a['starts'], b['starts'])
    av = a['scores'][common - a['starts'][0]]
    bv = b['scores'][common - b['starts'][0]]
    boundary = common + 14 * 480 > a['bounds'][1]
    np.testing.assert_array_equal(av[~boundary], bv[~boundary])
    assert np.any(av[boundary] != bv[boundary])


@pytest.mark.parametrize('frequencies', [(1400.125, 1600.375), (1600., 1400.)])
@pytest.mark.parametrize('msb_first', [False, True])
def test_grid_frequency_keys_and_bit_order(frequencies, msb_first):
    x = waveform(frequencies=frequencies)
    kwargs = dict(mark=frequencies[0], space=frequencies[1], msb_first=msb_first,
                  stop_first=False)
    assert_records(grid(x, [.02, .04], **kwargs), reference(x, [.02, .04], **kwargs))


@pytest.mark.parametrize('name, at, duration', [('pos_pactor1_local', 8.69, .115),
    ('pos_pactor1_local', 11.19, .12), ('oracle_pactor3_dl6maa', 3.140, .140),
    ('oracle_pactor3_dl6maa', 4.395, .135)])
def test_grid_recorded_cs_excerpts(name, at, duration):
    path = evidence.require_input(evidence.CORPUS / 'regress/fixtures' / f'{name}.wav')
    audio = rxfront.load_wav(str(path))
    lo, hi = int((at - .08) * FS), int((at + duration + .08) * FS)
    x = np.ascontiguousarray(audio[lo:hi], dtype=np.float32)
    positions = [at - lo / FS + d for d in (-.01, 0., .01)]
    kwargs = dict(duration=duration, stop_first=False)
    assert_records(grid(x, positions, **kwargs), reference(x, positions, **kwargs))


def test_grid_selector_and_invalid_input():
    x = np.zeros(6000, np.float32)
    before = x.tobytes()
    with pytest.raises(RuntimeError):
        rx.cs_grid(x, [.02], backend=rx.PYTHON_REFERENCE)
    for kwargs in (dict(positions=[np.nan]), dict(positions=[-.1]), dict(positions=[17.]),
                   dict(positions=[.02], baud=300), dict(positions=[.02], duration=-1.),
                   dict(positions=[.02], threshold=np.inf), dict(),
                   dict(positions=[.02], since_tx=0), dict(since_tx=0, baud=200),
                   dict(positions=[0.] * 4097)):
        with pytest.raises(ValueError):
            grid(x, **kwargs)
    with pytest.raises(ValueError, match='score limit'):
        grid(np.zeros(48000, np.float32), [0.] * 1000)
    assert x.tobytes() == before


def test_grid_production_scores_on_shared_f32_tones():
    x = np.random.default_rng(10103).normal(0, .1, 16001).astype(np.float32)
    bank = rx.tone_bank(len(x), backend=rx.NATIVE_P1, allow_unadmitted=True)
    bank.push(x)
    tones = bank.series(480)
    mark, space = tones.mark.astype(float), tones.space.astype(float)
    env = mark + space
    actual = grid(x, [.020, .040, .060], stop_first=False)
    assert_records(actual, reference(x, [.020, .040, .060], stop_first=False))
    eye_keys = set()
    for row in actual['trials']:
        starts, hi = row['starts'], row['bounds'][1]
        complete = starts + 14 * 480 <= hi
        idx = starts[complete, None] + np.arange(12) * 480
        end = starts[complete, None] + (12 + np.arange(2)) * 480
        expected = np.abs(mark[idx] - space[idx]).sum(axis=1) - env[end].sum(axis=1)
        np.testing.assert_array_equal(row['scores'][complete], expected)
        eye_keys.update((int(start), None if whole else hi)
                        for start, whole in zip(starts, complete))
    assert actual['counts']['unique_eye_keys'] == len(eye_keys)
    assert actual['counts']['eye_evaluations'] == len(eye_keys)


@pytest.mark.parametrize('baud', [100, 200])
def test_grid_single_complete_start(baud):
    n = 12 * (FS // baud)
    x = waveform(baud=baud, at=0, length=n)
    kwargs = dict(duration=12 / baud, baud=baud, stop_first=False)
    actual = grid(x, [0.], **kwargs)
    assert_records(actual, reference(x, [0.], **kwargs))
    assert actual['trials'][0]['starts'].tolist() == [0]
    assert actual['trials'][0]['eye_margin'] == np.inf


@pytest.mark.parametrize('residue', range(8))
def test_grid_original_sample_boundary_residues(residue):
    x = waveform(at=1824 + residue, length=7584 + residue)
    positions = [.045 + residue / FS, .05 + residue / FS]
    actual = grid(x, positions, stop_first=False)
    assert_records(actual, reference(x, positions, stop_first=False))
    assert actual['trials'][0]['starts'][-1] == len(x) - 5760


@pytest.mark.parametrize('threshold', [0., np.nextafter(0., 1.)])
def test_grid_excess_inclusive_threshold_and_empty_profile(threshold):
    x = waveform(baud=200, at=0, length=2880)
    kwargs = dict(duration=.06, baud=200, threshold=threshold)
    actual = grid(x, [0.], **kwargs)
    assert_records(actual, reference(x, [0.], **kwargs))
    assert actual['trials'][0]['excess'] == 0
    assert actual['trials'][0]['excess_margin'] == -threshold
    assert actual['selected'] == (0 if threshold == 0 else None)


@pytest.mark.skipif(platform.machine().lower() not in ('arm64', 'aarch64', 'armv7l'),
                    reason='NEON target required')
@pytest.mark.parametrize('baud', [100, 200])
def test_grid_neon_parity(baud):
    x = waveform(5, 1, baud)
    positions = [0., .02, .038, .05, .13, .2]
    scalar = grid(x, positions, baud=baud, stop_first=False)
    neon = grid(x, positions, baud=baud, stop_first=False,
                arithmetic_id='p1-f32-neon-h64-v1')
    expected = reference(x, positions, baud=baud, stop_first=False)
    assert_records(scalar, expected)
    assert_records(neon, expected)
    assert neon['counts'] == scalar['counts']
    for a, b in zip(scalar['trials'], neon['trials']):
        assert (a['cs'], a['eye_winner']) == (b['cs'], b['eye_winner'])
        assert a['scores'].tobytes() == b['scores'].tobytes()


@pytest.mark.parametrize('seed', VALIDATION_SEEDS)
def test_grid_randomized_validation(seed):
    _, x, positions, kwargs = next(random_cases((seed,)))
    assert_records(grid(x, positions, **kwargs), reference(x, positions, **kwargs))



def test_grid_randomized_validation_aggregate(record_property):
    reports = (audit_records(grid(x, positions, **kwargs),
                             reference(x, positions, **kwargs))
               for _, x, positions, kwargs in random_cases(VALIDATION_SEEDS))
    totals = aggregate_boundaries(reports)
    detail = json.dumps(totals, indent=2, default=json_scalar)
    record_property('grid_randomized_validation_aggregate', detail)
    assert all(stat['ceiling_pass'] for stat in totals.values()), detail


@pytest.mark.parametrize('decisions, flips, ceiling, passes', [
    (12, 1, 1, False), (1000, 1, 2, True), (1000, 2, 2, False),
    (1499, 1, 2, True), (1500, 1, 3, True)])
def test_grid_aggregate_ceiling(decisions, flips, ceiling, passes):
    report = dict(boundaries={name: dict(decisions=decisions, flips=flips)
                              for name in BOUNDARY_EPS})
    totals = aggregate_boundaries([report, report])
    for stat in totals.values():
        assert stat == dict(decisions=2 * decisions, flips=2 * flips,
                            ceiling=ceiling, ceiling_pass=passes)


def test_grid_frozen_calibration_and_seed_separation():
    calibration = set(CALIBRATION_SEEDS) | {s + 1000 for s in CALIBRATION_SEEDS}
    validation = set(VALIDATION_SEEDS) | {s + 1000 for s in VALIDATION_SEEDS}
    assert not calibration & (validation | {10101, 10102, 10103, 10111})
    assert len(CALIBRATION_SEEDS) == 128
    for name, bound in frozen_bounds().items():
        assert BOUNDARY_EPS[name] == 1e-6 * BOUNDARY_SCALES[name]
        assert bound == 2 * CALIBRATION_MAX[name] + BOUNDARY_EPS[name]
        assert CALIBRATION_DECISIONS[name] > 0


@pytest.mark.parametrize('poison', ['margin', 'deviation', 'ceiling', 'missing'])
def test_grid_audit_rejects_poisoned_records(poison, monkeypatch):
    x, positions = np.zeros(6720, np.float32), [0.]
    actual, expected = grid(x, positions), reference(x, positions)
    monkeypatch.setattr(f'{__name__}.first_tone_difference',
                        lambda *args: dict(stage='front_end', value='injected'))
    if poison == 'missing':
        actual['trials'].clear()
    else:
        a, b = actual['trials'][0], expected['trials'][0]
        a['bit_margins'] = list(a['bit_margins'])
        if poison == 'deviation':
            a['bit_margins'][0] = -2 * BIT_BOUND
        else:
            count = 2 if poison == 'ceiling' else 1
            a['bits'] = (1,) * count + (0,) * (12 - count)
            a['bit_margins'][:count] = [BIT_BOUND / 4] * count
            a['cs'] = tuple(p1rx.nearest_cs(list(a['bits'][::-1])))
            if poison == 'margin':
                b['bit_margins'][0] = -2 * BIT_BOUND
    report = audit_records(actual, expected)
    assert report['violations']
    if poison == 'missing':
        assert report['missing_candidates']
    elif poison == 'ceiling':
        assert not report['boundaries']['bit']['ceiling_pass']
        assert report['boundaries']['bit']['flips'] == 2
    elif poison == 'margin':
        assert any(v['kind'] == 'flip' and v['boundary'] == 'bit'
                   for v in report['violations'])
    else:
        assert any(v['kind'] == 'bound' and v['boundary'] == 'bit'
                   for v in report['violations'])


@pytest.mark.parametrize('baud, word, sense, boundary', [(100, 5, 0, 'bit'), (200, 1, 0, 'eye')])
def test_grid_audit_attributes_descendants_once(baud, word, sense, boundary):
    x = waveform(word, sense, baud, noise=0.)
    positions = [0., .020, .038, .070, .12, .20]
    report = assert_records(grid(x, positions, baud=baud, stop_first=False),
                            reference(x, positions, baud=baud, stop_first=False))
    detail = json.dumps(report, indent=2, default=json_scalar)
    assert len(report['flips']) == 1, detail
    root, = report['flips']
    assert root['boundary'] == boundary and root['permitted'], detail
    assert abs(root['g_reference']) <= root['bound'], detail
    assert report['boundaries'][boundary]['flips'] == 1, detail
    assert report['boundaries']['nearest']['flips'] == 0, detail
    assert report['boundaries']['acceptance']['flips'] == 0, detail
    nearest = [n for n in report['consequences'] if n['boundary'] == 'nearest']
    assert len(nearest) == 1 and nearest[0]['g_reference'] == 2., detail
    assert nearest[0]['deviation'] > NEAREST_BOUND, detail
    for node in report['consequences']:
        assert node['permitted'] and not node['inputs_identical'], detail
        assert node['first_differing_ancestors'] == [
            node['ancestor_chains'][0][1]], detail
        assert node['ancestor_chains'][0][1]['id'] == root['id'], detail
    assert all(stat['ceiling_pass'] for stat in report['boundaries'].values()), detail
    assert report['candidate_differences_outside_bound'] == 0, detail


@pytest.mark.parametrize('poison', ['source', 'margin', 'eye', 'candidate', 'selection'])
def test_grid_audit_rejects_unpermitted_ancestry(poison, monkeypatch):
    x = waveform(5, 0, 100, noise=0.)
    positions = [0., .020, .038, .070, .12, .20]
    actual = grid(x, positions, stop_first=False)
    expected = reference(x, positions, stop_first=False)
    if poison == 'source':
        monkeypatch.setattr(f'{__name__}.first_tone_difference', lambda *args: None)
    elif poison == 'margin':
        row = expected['trials'][4]
        row['bit_margins'][8] = 2 * BIT_BOUND
    elif poison == 'eye':
        row = actual['trials'][3]
        row['eye_winner'] += 1
    elif poison == 'candidate':
        row = actual['trials'][0]
        row['cs'] = ((row['cs'][0] + 1) % 6, *row['cs'][1:])
    else:
        actual['selected'] = None
    report = audit_records(actual, expected)
    detail = json.dumps(report, indent=2, default=json_scalar)
    assert report['violations'], detail
    if poison in ('source', 'margin'):
        assert any(v['kind'] == 'unattributed_consequence' for v in report['violations']), detail
        assert report['candidate_differences_outside_bound'] > 0, detail
    elif poison == 'selection':
        assert report['ordering_differences'] == 1, detail
        assert report['selected_trial_differences'][0]['permitted'] is False, detail
    elif poison == 'candidate':
        assert report['candidate_differences_outside_bound'] > 0, detail


def test_grid_audit_rejects_reason_with_unrelated_permitted_flip():
    x = waveform(5, 0, 100, noise=0.)
    positions = [0., .020, .038, .070, .12, .20]
    actual = grid(x, positions, stop_first=False)
    expected = reference(x, positions, stop_first=False)
    baseline = audit_records(actual, expected)
    assert not baseline['violations']
    root, = baseline['flips']
    assert root['permitted'] and root['order'] == 4
    row = actual['trials'][0]
    assert row['reason'] == 'accepted'
    row['reason'] = 'low-excess'
    actual['selected'] = next(r['order'] for r in actual['trials'] if r['reason'] == 'accepted')
    report = audit_records(actual, expected)
    assert any(v['kind'] == 'acceptance_reason' and v['order'] == 0
               for v in report['violations'])
    candidate, = [n for n in report['candidates'] if n['order'] == 0]
    assert not candidate['permitted'] and not candidate['first_differing_ancestors']
    selection, = report['selected_trial_differences']
    assert not selection['permitted'] and not selection['first_differing_ancestors']


def test_grid_audit_traces_selection_but_keeps_ordering_exact():
    x, positions = waveform(), [.02]
    actual = grid(x, positions, stop_first=False)
    expected = reference(x, positions, stop_first=False)
    a, b = actual['trials'][0], expected['trials'][0]
    assert a['cs'][1] == b['cs'][1] == 0
    assert a['excess'] != b['excess']
    threshold = min(a['excess'], b['excess'])
    threshold = np.nextafter(threshold, max(a['excess'], b['excess']))
    expected['threshold'] = threshold
    for result in (actual, expected):
        row = result['trials'][0]
        row['reason'] = 'accepted' if row['excess'] >= threshold else 'low-excess'
        result['selected'] = 0 if row['reason'] == 'accepted' else None
    report = audit_records(actual, expected)
    detail = json.dumps(report, indent=2, default=json_scalar)
    assert [r['boundary'] for r in report['flips']] == ['excess'], detail
    assert report['candidate_differences'] == report['accepted_word_differences'] == 1, detail
    assert report['candidate_differences_outside_bound'] == 0, detail
    assert report['ordering_differences'] == report['selected_trial_difference_count'] == 1, detail
    assert report['selected_trial_differences'][0]['permitted'], detail
    assert [v['kind'] for v in report['violations']] == ['ordering_difference'], detail
