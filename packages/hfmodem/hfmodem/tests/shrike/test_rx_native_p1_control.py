# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import json
import math
import platform
import sys

import numpy as np
import pytest

from hfmodem.core import rx_native as rx
from hfmodem.core.wav import stored
from hfmodem.shrike import onair, p1rx, pactor1
from hfmodem.tests import evidence
from hfmodem.tests.shrike.rx_native_audit import auditor
from hfmodem.tests.shrike.test_rx_native_p1_grid import waveform, word_errors, json_scalar
from hfmodem.tests.shrike.test_p1rx_heads import FIXTURE
from hfmodem.tests.native import receive_dsp


@pytest.fixture(autouse=True)
def receive_build():
    receive_dsp()


FS = 48000
CALIBRATION_SEEDS = tuple(range(210000, 210128))
VALIDATION_SEEDS = tuple(range(230000, 230032))
CALIBRATION_DATE = '2026-11-12'
SORT = 'numpy-aquicksort-f64-small15-v1'
# Frozen from NumPy 2.5.2 Darwin arm64's generic aquicksort. Both receive
# implementations own this order; host NumPy SIMD dispatch is not the contract.
SORT_DEPENDENCY = ('2.5.2', 'quicksort', 15)
# Unit-amplitude, 480-sample tones: centered difference <= 960; ranking
# gaps span twice the 16*480 score range; envelope comparisons span 4*480.
BOUNDARY_SCALES = dict(bit=960., rank=15360., origin=15360., split=12., eye=1.,
                       alias=1920., nearest=12., acceptance=12., eligibility=1., ordering=4097.)
BOUNDARY_EPS = {k: 1e-6 * v for k, v in BOUNDARY_SCALES.items()}
BOUNDARY_FUNCTIONS = dict(bit='d - median(d) > 0 (anchored); mark-space > 0 (head)',
    rank='score[reference earlier] - score[reference later]; frozen scalar aquicksort',
    origin='score[reference argmax] - max(other scores); first argmax',
    split='(sorted(d)[6]-sorted(d)[5])/max(mean(abs(d)),1e-12) - .70 >= 0',
    eye='median(abs(m-s)/max(m+s,1e-12)) - floor >= 0; floor .35 or .50',
    alias='ordinary: ahead.sum-tail.sum > 0; head: max(behind.mean,median(word))-ahead.mean > 0',
    nearest='errors[challenger]-errors[reference winner]; sense then word, first argmin',
    acceptance='.5-nearest.errors > 0', eligibility='available-required+.5 > 0',
    ordering='first surviving ranked trial, ordinary before late-only recovery; CS3 head corroboration')
# 128 cases, 210000:210128; waveform seeds 211000:211128.
# 2026-11-12, macOS 26.5.2 arm64, p1-f32-scalar-h64-v1, NumPy 2.5.2.
# perf/p1_control_measure.py --calibrate; floors fixed before calibration.
CALIBRATION_MAX = {
    'bit': 8.158729102092366e-06,
    'rank': 3.8035253254520285e-05,
    'origin': 3.6903357653272906e-05,
    'split': 8.074061049745396e-07,
    'eye': 8.603515389005167e-08,
    'alias': 3.886390942398066e-06,
    'nearest': 0.0,
    'acceptance': 0.0,
    'eligibility': 0.0,
    'ordering': 0.0,
}
CALIBRATION_DECISIONS = {
    'bit': 33780,
    'rank': 41598,
    'origin': 93,
    'split': 2759,
    'eye': 403,
    'alias': 115,
    'nearest': 365,
    'acceptance': 365,
    'eligibility': 604,
    'ordering': 302,
}


def frozen_bounds():
    return {k: 2 * CALIBRATION_MAX[k] + v for k, v in BOUNDARY_EPS.items()}


def control(x, t0, mode='session', **kwargs):
    return rx.cs_control(x, t0, mode=mode, backend=rx.NATIVE_P1,
                         allow_unadmitted=True, **kwargs)


def reference(x, t0, mode='session'):
    passes, active = [], []
    def profile(frame, event, value):
        name, loc = frame.f_code.co_name, frame.f_locals
        if event == 'call' and frame.f_code in (p1rx._cs_anchored.__code__, p1rx.cs_head.__code__):
            row = dict(kind='head' if name == 'cs_head' else
                       'recovery' if loc['bare_only'] else 'ordinary', starts=[], scores=np.zeros(0),
                       ranked=[], origin=None, attempts=[], selected=None)
            passes.append(row)
            active.append(row)
        elif event == 'return' and active:
            row = active[-1]
            if name == 'read' and frame.f_back.f_code is p1rx._cs_anchored.__code__:
                parent_loc = frame.f_back.f_locals
                start = int(loc['start'])
                parent = int(parent_loc['starts'][parent_loc['k']])
                role = 'candidate' if start == parent else 'shadow' if loc['bare_only'] else 'alias'
                add_attempt(row, loc['T'], start, parent, role, loc, value)
            elif frame.f_code is p1rx._head_read.__code__:
                add_attempt(row, loc['T'], int(loc['start']), int(loc['start']), 'candidate', loc, value)
            elif frame.f_code is p1rx._head_score.__code__:
                if row['origin'] is None:
                    row['starts'] = loc['starts'].tolist()
                    row['scores'] = value.copy()
                    row['origin'] = row['starts'][int(np.argmax(value))]
                else:
                    row['ranked'] = loc['starts'][p1rx._cs_rank(value)].tolist()
            elif frame.f_code in (p1rx._cs_anchored.__code__, p1rx.cs_head.__code__):
                lo = int(loc['lo'])
                hi = (min(x.size, int((loc['t0'] + .015) * FS) + 7680) if row['kind'] == 'head'
                      else int(loc['hi']))
                row.update(bounds=(lo, hi), padding=0 if row['kind'] == 'head' else 960)
                if row['kind'] == 'head':
                    row['eligibility'] = [loc['pre'] - 960 + .5]
                    if 'captured' in loc:
                        row['eligibility'].append(loc['captured'] - loc['base'] - 5760 + .5)
                else:
                    row['eligibility'] = [hi - lo - loc['base'] - 5760 + .5]
                    if 'top' in loc:
                        row['eligibility'].append(loc['top'] + .5)
                if 'T' in loc:
                    row['_tones'] = loc['T']
                    row['padding'] = loc['T'].n + 479 - (hi - lo)
                if row['kind'] != 'head' and 'score' in loc:
                    row.update(starts=loc['starts'].tolist(), scores=loc['score'].copy(),
                               ranked=p1rx._cs_rank(loc['score']).tolist())
                candidates = [j for j, a in enumerate(row['attempts']) if a['role'] == 'candidate'
                              and a['reason'] == 'accepted']
                if value is not None:
                    row['selected'] = candidates[-1]
                for j in candidates:
                    if j != row['selected']:
                        row['attempts'][j]['reason'] = 'shadowed'
                row['ranked_starts'] = (row['ranked'] if row['kind'] == 'head' else
                                        [row['starts'][j] for j in row['ranked']])
                active.pop()
    old = sys.getprofile()
    try:
        sys.setprofile(profile)
        if mode == 'session':
            event = onair._SessionRx._p1_cs(x, round(t0 * FS))
            got = None if event is None else (event.spare if event.kind == 'unassigned'
                                              else event.cs, 0, int(event.sense))
        elif mode == 'anchored':
            got = p1rx.cs_anchored(x, t0)
        elif mode == 'head':
            got = p1rx.cs_head(x, t0)
        else:
            recovery = mode == 'recovery'
            got = p1rx._cs_anchored(x, t0, FS, .025 if recovery else .015,
                                   .5 if recovery else .35, bare_only=recovery)
    finally:
        sys.setprofile(old)
    return dict(passes=passes, cs=None if got is None else tuple(got),
                source=None if got is None else passes[-1]['kind'], audio=x, t0=t0, mode=mode)


def add_attempt(row, tones, start, parent, role, loc, value):
    idx = start + np.arange(12) * 480
    d = tones.mark[idx] - tones.space[idx]
    head = row['kind'] == 'head'
    split = None if head else float(loc['split'])
    eye = None
    alias = None
    if head:
        eye = float(p1rx._eye(tones, np.array([start]), 480, 12)[0])
        if eye >= .5:
            alias = float(loc['loudest'] - loc['ahead'].mean())
        bits = ((d > 0).astype(int) if 'bits' in loc else np.zeros(12, int))
        reason = 'eye' if eye < .5 else 'lead' if alias <= 0 else 'errors'
    else:
        bits = loc['bits']
        reason = 'split'
        if 'got' in loc:
            reason = 'errors' if loc['got'].errors else 'recovery-head'
        if 'floor' in loc:
            eye = float(p1rx._eye(tones, np.array([start]), 480, 12)[0])
            reason = 'eye'
        got = loc.get('got')
        if role == 'candidate' and got is not None and value is not None and got.index == 2 and start >= 960 and not loc['bare_only']:
            alias = float(tones.env[start - 960:start:480].sum()
                          - tones.env[start + 5760:start + 6720:480].sum())
    row['attempts'].append(dict(start=start, parent=parent, role=role,
        differences=d, bit_margins=d if head else d - np.median(d), bits=tuple(map(int, bits)),
        split=split, eye=eye, alias=alias, cs=None if 'got' not in loc else tuple(loc['got']),
        unassigned='got' in loc and loc['got'].unassigned,
        reason='accepted' if value is not None else reason))


def random_cases(seeds=VALIDATION_SEEDS):
    for seed in seeds:
        rng = np.random.default_rng(seed)
        word, sense = int(rng.integers(6)), int(rng.integers(2))
        x = waveform(word, sense, seed=seed + 1000, at=4800, length=16000,
                     noise=float(rng.uniform(.002, .18)))
        if seed % 4 == 0:
            x = rng.normal(0, .05, len(x)).astype(np.float32)
        elif seed % 4 == 1:
            tail = pactor1.breakin_signal(b'RMS Tri', 100, invert=bool(sense), lead_s=0., tail_s=0.)
            n = min(len(tail), len(x) - 4800)
            x[4800:4800 + n] += tail[:n]
        yield f'seed{seed}', x, round((.1 + rng.uniform(-.035, .035)) * FS) / FS, 'session'


def conflicting_words():
    bits = ((pactor1.CS_WORDS[0] >> np.arange(12)) & 1).tolist() + [1, 0, 1, 0]
    f = np.repeat(np.where(bits, 1400., 1600.), 480)
    x = np.random.default_rng(20400).normal(0, .0003, 18000)
    x[4800:4800+len(f)] += .11 * np.cos(2*np.pi*np.cumsum(f)/FS)
    return x.astype(np.float32)


def deterministic_cases():
    for word in range(6):
        for sense in (0, 1):
            x = waveform(word, sense, at=4800, length=16000)
            for offset in (0., -.02, .02, -.04):
                yield f'word{word}-sense{sense}-offset{offset}', x, .1 + offset, 'session'
    for baud in (100, 200):
        x = np.concatenate([np.zeros(4800, np.float32), pactor1.breakin_signal(
            b'RMS Tri', baud, lead_s=0., tail_s=0.)])[:16000]
        yield f'head{baud}', x, .1, 'session'
    yield 'earlier-conflict', conflicting_words(), .12, 'recovery'
    for n in (0, 5759, 12000):
        yield f'silence{n}', np.zeros(n, np.float32), .1, 'session'


def recorded_cases():
    from hfmodem.shrike import rxfront
    rows = [(cap, call, 0.) for cap, _, call in FIXTURE]
    rows += [('onair-0929-2204', 18.605, 0.), ('onair-0929-2204', 22.355, -.0196),
             ('onair-0929-1934', 28.615, 0.), ('onair-0929-1934', 31.116, 0.),
             ('onair-0929-1318', 5.087, .0175)]
    rows += [('onair-0923-1851', at, late) for at in (17.588, 30.087)
             for late in (.015, .0175, .020, .0225)]
    cache = {}
    for cap, at, offset in rows:
        path = stored(evidence.CAPTURES / cap / 'stream.wav')
        if not path.exists():
            continue
        if cap not in cache:
            cache[cap] = rxfront.load_wav(str(path))
        lo = round((at - .12) * FS)
        x = np.ascontiguousarray(cache[cap][lo:round((at + .24) * FS)], dtype=np.float32)
        yield f'{cap}@{at}{offset:+}', x, (round((at + offset) * FS) - lo) / FS, 'session'
    path = stored(evidence.CAPTURES / 'onair-0828-1838/hold_11.wav')
    if path.exists():
        x = np.ascontiguousarray(rxfront.load_wav(str(path)), dtype=np.float32)
        for at in np.arange(.03, .1201, .002):
            yield f'alias-hold11@{at}', x, round(at * FS) / FS, 'session'


def native_reason(p, v):
    head = p['kind'] == 'head'
    if head:
        if v['eye'] is None:
            return None
        if v['eye'] < .5:
            return 'eye'
        if v['alias'] is None:
            return None
        if v['alias'] <= 0:
            return 'lead'
    else:
        if v['split'] is None:
            return None
        if v['split'] < .7:
            return 'split'
    if v['cs'] is None:
        return None
    if v['cs'][1]:
        return 'errors'
    if not head:
        if p['kind'] == 'recovery' and v['cs'][0] == 2:
            return 'recovery-head'
        if v['eye'] is None:
            return None
        if v['eye'] < (.5 if p['kind'] == 'recovery' or v['unassigned'] else .35):
            return 'eye'
        if v['role'] == 'candidate':
            casts = [c for c in p['attempts'] if c['parent'] == v['start']
                     and c['role'] != 'candidate' and c['reason'] == 'accepted']
            if p['kind'] == 'recovery':
                if any(c['cs'] != v['cs'] for c in casts):
                    return 'shadowed'
            elif v['cs'][0] == 2 and v['start'] >= 960:
                if v['alias'] is None:
                    return None
                if v['alias'] > 0 and any(c['role'] == 'alias' and
                        c['cs'] == (3, 0, v['cs'][2]) for c in casts):
                    return 'shadowed'
    return 'accepted'


def audit_records(actual, expected, bounds=None):
    bounds = frozen_bounds() if bounds is None else bounds
    report = dict(boundaries={k: dict(decisions=0, flips=0, consequences=0,
        max_abs_g_ref=0., max_deviation=0., max_consequence_deviation=0.,
        min_g_ref=None, max_g_ref=None) for k in bounds}, flips=[], consequences=[],
        violations=[], margins=[], selection_differences=0,
        selection_differences_outside_bound=0, ranked_start_differences=0,
        selected_start_differences=0, missing_candidates=[])
    check, consequence = auditor(report, bounds)
    def compare(name, gn, gr, av, bv, order, parents=(), source=None, **kw):
        stat = report['boundaries'][name]
        stat['min_g_ref'] = gr if stat['min_g_ref'] is None else min(stat['min_g_ref'], gr)
        stat['max_g_ref'] = gr if stat['max_g_ref'] is None else max(stat['max_g_ref'], gr)
        report['margins'].append(dict(boundary=name, order=order, native=float(gn), reference=float(gr)))
        return check(name, gn, gr, av, bv, order, parents=[p for p in parents if p],
            inputs_identical=gn == gr and not source, source=source,
            source_inputs_identical=source is not None, **kw)
    def first_difference(a, b, samples):
        if '_native_tones' not in a:
            lo, hi = b['bounds']
            x = expected['audio'][lo:hi]
            bank = rx.tone_bank(len(x), backend=rx.NATIVE_P1, allow_unadmitted=True,
                                arithmetic_id=actual['arithmetic_id'])
            bank.push(x)
            a['_native_tones'] = bank.series(480, length=len(x) + b['padding'], pad=True)
        av, bv = a['_native_tones'], b['_tones']
        for j in sorted(set(samples)):
            for key in ('mark', 'space'):
                n, r = float(getattr(av, key)[j]), float(getattr(bv, key)[j])
                if n != r:
                    return dict(stage='front_end', value=key, sample=j + b['bounds'][0],
                                native=n, reference=r)
        return None
    def selected(p):
        j = p['selected']
        return None if j is None or j >= len(p['attempts']) else p['attempts'][j]
    for result in (actual, expected):
        for p in result['passes']:
            accepted = [j for j, v in enumerate(p['attempts'])
                        if v['role'] == 'candidate' and v['reason'] == 'accepted']
            if p['selected'] != (accepted[0] if accepted else None):
                report['violations'].append(dict(kind='first_accepted', pass_kind=p['kind']))
            ranked = p['ranked'] if p['kind'] == 'head' else [p['starts'][j] for j in p['ranked']]
            if p['ranked_starts'] != ranked:
                report['violations'].append(dict(kind='ranked_starts'))
            consumed = [v['start'] for v in p['attempts'] if v['role'] == 'candidate']
            if consumed != ranked[:len(consumed)]:
                report['violations'].append(dict(kind='rank_consumption', pass_kind=p['kind']))
            if p['kind'] != 'head' and p['ranked'] != p1rx._cs_rank(p['scores']).tolist():
                report['violations'].append(dict(kind='scalar_tie_order', pass_kind=p['kind']))
            if p['origin'] is not None and p['origin'] != p['starts'][int(np.argmax(p['scores']))]:
                report['violations'].append(dict(kind='first_argmax'))
            for v in p['attempts']:
                if result is actual and v['reason'] != native_reason(p, v):
                    report['violations'].append(dict(kind='native_reason', pass_kind=p['kind'],
                        start=v['start'], role=v['role'], reason=v['reason']))
                if v['unassigned'] != (v['cs'] is not None and v['cs'][0] >= 4):
                    report['violations'].append(dict(kind='unassigned_identity'))
                if p['kind'] != 'head' or v['cs'] is not None:
                    if v['bits'] != tuple(int(g > 0) for g in v['bit_margins']):
                        report['violations'].append(dict(kind='strict_bit'))
        last = result['passes'][-1]
        chosen = None if selected(last) is None else selected(last)['cs']
        if expected['mode'] == 'session' and last['kind'] == 'head' and chosen is not None and chosen[0] != 2:
            chosen = None
        if result['cs'] != chosen or result['source'] != (None if chosen is None else last['kind']):
            report['violations'].append(dict(kind='session_selection'))
    ancestors = []
    pa = {p['kind']: p for p in actual['passes']}
    pb = {p['kind']: p for p in expected['passes']}
    for kind in dict.fromkeys([p['kind'] for p in expected['passes']] + list(pa)):
        a, b = pa.get(kind), pb.get(kind)
        if a is None or b is None:
            node = consequence('missing_pass', kind, a is not None, b is not None, ancestors)
            report['missing_candidates'].append(node)
            continue
        geometry = (a['bounds'], a['padding'], a['starts']) == (b['bounds'], b['padding'], b['starts'])
        if not geometry:
            report['violations'].append(dict(kind='geometry', pass_kind=kind))
            continue
        if len(a['eligibility']) != len(b['eligibility']):
            report['violations'].append(dict(kind='eligibility_count', pass_kind=kind))
        for j, (gn, gr) in enumerate(zip(a['eligibility'], b['eligibility'])):
            compare('eligibility', gn, gr, gn > 0, gr > 0, (kind, j))
        report['ranked_start_differences'] += int(a['ranked'] != b['ranked'])
        sa, sb = selected(a), selected(b)
        report['selected_start_differences'] += int(
            (None if sa is None else sa['start']) != (None if sb is None else sb['start']))
        ranking, rank_parents = [], {}
        if a['starts']:
            scores_a, scores_b = a['scores'], b['scores']
            starts = np.asarray(b['starts'])
            samples = [int(k + j * 480) for k in starts for j in range(12)]
            if kind == 'head':
                samples += [int(k + j * 480) for k in starts for j in (-2, -1)]
                bi = int(np.argmax(scores_b))
                if len(starts) == 1:
                    # A terminal window can hold exactly one alignment:
                    # its origin is forced, with no floating ranking choice.
                    if a['origin'] != starts[0] or b['origin'] != starts[0]:
                        report['violations'].append(dict(kind='forced_origin'))
                    gn = gr = 0.
                else:
                    gn = float(scores_a[bi] - np.delete(scores_a, bi).max())
                    gr = float(scores_b[bi] - np.delete(scores_b, bi).max())
                source = first_difference(a, b, samples) if gn != gr else None
                node = compare('origin', gn, gr, a['origin'], b['origin'], kind, source=source,
                    gap_deviation=float(np.max(np.abs((scores_a[bi] - scores_a)
                                                       - (scores_b[bi] - scores_b)))))
                if node:
                    ranking.append(node)
                    for start in set(a['ranked']) | set(b['ranked']):
                        rank_parents.setdefault(start, []).append(node)
                if a['origin'] == b['origin']:
                    trials = sorted(a['ranked'])
                    if trials != sorted(b['ranked']):
                        report['violations'].append(dict(kind='head_trial_set'))
                        continue
                    first_difference(a, b, samples)
                    ta, tb = a['_native_tones'], b['_tones']
                    def head_scores(t):
                        return np.array([np.abs(t.mark[k + np.arange(12)*480].astype(float)
                                      - t.space[k + np.arange(12)*480].astype(float)).sum()
                            - (float(t.mark[k-960]) + float(t.space[k-960])
                               + float(t.mark[k-480]) + float(t.space[k-480])) for k in trials])
                    scores_a, scores_b = head_scores(ta), head_scores(tb)
                    if np.asarray(trials)[p1rx._cs_rank(scores_a)].tolist() != a['ranked']:
                        report['violations'].append(dict(kind='head_scalar_tie_order'))
                    order_a = [trials.index(k) for k in a['ranked']]
                    order_b = [trials.index(k) for k in b['ranked']]
                else:
                    order_a, order_b = [], []
            else:
                samples += [int(k + j * 480) for k in starts for j in (12, 13)]
                order_a, order_b = a['ranked'], b['ranked']
            source = first_difference(a, b, samples)
            for i, left in enumerate(order_b):
                for right in order_b[i + 1:]:
                    gn, gr = float(scores_a[left] - scores_a[right]), float(scores_b[left] - scores_b[right])
                    node = compare('rank', gn, gr, order_a.index(left) < order_a.index(right), True,
                                   (kind, int(left), int(right)), source=source if gn != gr else None)
                    if node:
                        ranking.append(node)
                        for start in (trials[left], trials[right]) if kind == 'head' else (starts[left], starts[right]):
                            rank_parents.setdefault(int(start), []).append(node)
        attempt_nodes = {}
        amap = {(v['parent'], v['start'], v['role']): v for v in a['attempts']}
        bmap = {(v['parent'], v['start'], v['role']): v for v in b['attempts']}
        for key in dict.fromkeys(list(bmap) + list(amap)):
            av, bv = amap.get(key), bmap.get(key)
            order = (kind, *key)
            consumption = rank_parents.get(key[0], [])
            if av is None or bv is None:
                node = consequence('missing_attempt', order, av is not None, bv is not None,
                                   consumption)
                report['missing_candidates'].append(node)
                continue
            start = bv['start']
            source = first_difference(a, b, [start + j * 480 for j in range(12)])
            nodes = []
            head = kind == 'head'
            if not head or (av['cs'] is not None and bv['cs'] is not None):
                for j in range(12):
                    gn, gr = av['bit_margins'][j], bv['bit_margins'][j]
                    node = compare('bit', gn, gr, av['bits'][j], bv['bits'][j], (*order, j),
                                   source=source if gn != gr else None)
                    if node: nodes.append(node)
            for name in ('split', 'eye', 'alias'):
                an, bn = av[name], bv[name]
                if an is not None and bn is not None:
                    floor = (.7 if name == 'split' else
                             .5 if head or kind == 'recovery' or bv['unassigned'] else .35) if name != 'alias' else 0.
                    native_floor = (.5 if head or kind == 'recovery' or av['unassigned'] else .35) if name == 'eye' else floor
                    gn, gr = an - native_floor, bn - floor
                    parents = nodes if name == 'eye' and av['unassigned'] != bv['unassigned'] else []
                    alias_samples = [start + j * 480 for j in (-2, -1, 12, 13)
                                     if 0 <= start + j * 480 < b['_tones'].n]
                    src = first_difference(a, b, alias_samples + [start + j*480 for j in range(12)]) if name == 'alias' else source
                    node = compare(name, gn, gr, gn > 0 if name == 'alias' else gn >= 0,
                        gr > 0 if name == 'alias' else gr >= 0, order, parents=parents,
                        source=src if gn != gr else None)
                    if node: nodes.append(node)
                elif (an is None) != (bn is None):
                    nodes.append(consequence(name, order, an, bn, nodes + consumption))
            if av['cs'] is not None and bv['cs'] is not None:
                ea, eb = word_errors(av['bits'], False), word_errors(bv['bits'], False)
                wa, wb = int(np.argmin(ea)), int(np.argmin(eb))
                challenger = wa if wa != wb else int(np.argmin(np.where(np.arange(12) == wb, 99, eb)))
                node = compare('nearest', float(ea[challenger]-ea[wb]), float(eb[challenger]-eb[wb]),
                    wa, wb, order, parents=nodes if av['bits'] != bv['bits'] else [])
                if node: nodes.append(node)
                node = compare('acceptance', .5-av['cs'][1], .5-bv['cs'][1],
                    av['cs'][1] == 0, bv['cs'][1] == 0, order,
                    parents=nodes if av['bits'] != bv['bits'] else [])
                if node: nodes.append(node)
                for v, errors, winner in ((av, ea, wa), (bv, eb, wb)):
                    if v['cs'] != (winner % 6, int(errors[winner]), winner // 6):
                        report['violations'].append(dict(kind='nearest', order=order))
            if (av['reason'], av['cs'], av['unassigned']) != (bv['reason'], bv['cs'], bv['unassigned']):
                nodes.append(consequence('candidate', order,
                    (av['reason'], av['cs'], av['unassigned']),
                    (bv['reason'], bv['cs'], bv['unassigned']), nodes + consumption))
            attempt_nodes[key] = [n for n in nodes if n]
        def priorities(p):
            ranked = (p['ranked'] if kind == 'head' else [p['starts'][j] for j in p['ranked']])
            accepted = {v['start'] for v in p['attempts']
                        if v['role'] == 'candidate' and v['reason'] == 'accepted'}
            return {k: len(ranked)-i if k in accepted else -1 for i, k in enumerate(ranked)} | {None: 0}
        qa, qb = priorities(a), priorities(b)
        winner = None if selected(b) is None else selected(b)['start']
        ga = qa.get(winner, -1) - max((v for k, v in qa.items() if k != winner), default=-1)
        gb = qb[winner] - max((v for k, v in qb.items() if k != winner), default=-1)
        node = compare('ordering', float(ga), float(gb),
            None if selected(a) is None else selected(a)['start'], winner,
            kind, parents=ranking if qa != qb else [])
        output_nodes = [node] if node else []
        if a['selected'] != b['selected']:
            output_nodes.append(consequence('selected_attempt', kind, a['selected'], b['selected'], ranking))
        if (None if sa is None else sa['cs']) != (None if sb is None else sb['cs']):
            parents = output_nodes + [n for v in (sa, sb) if v is not None
                for n in attempt_nodes.get((v['parent'], v['start'], v['role']), [])]
            output_nodes.append(consequence('pass_selection', kind,
                None if sa is None else sa['cs'], None if sb is None else sb['cs'], parents))
        ancestors.extend(output_nodes)
    if (actual['cs'], actual['source']) != (expected['cs'], expected['source']):
        report['selection_differences'] = 1
        node = consequence('selection', -1, (actual['cs'], actual['source']),
                           (expected['cs'], expected['source']), ancestors)
        report['selection_differences_outside_bound'] = int(not node['permitted'])
    for root in report['flips']:
        root['consequences'] = [n['id'] for n in report['consequences']
            if any(p['id'] == root['id'] for p in n['first_differing_ancestors'])]
    for name, stat in report['boundaries'].items():
        stat['ceiling'] = max(1, math.floor(.001 * stat['decisions']))
        stat['ceiling_pass'] = stat['flips'] <= stat['ceiling']
        if not stat['ceiling_pass']:
            report['violations'].append(dict(kind='ceiling', boundary=name, **stat))
    return report


def assert_records(x, t0, mode='session'):
    actual, expected = control(x, t0, mode), reference(x, t0, mode)
    report = audit_records(actual, expected)
    assert not report['violations'], json.dumps(report, default=json_scalar)
    assert actual['stages'] == [f'RX_STAGE:p1.{s}:v1' for s in ('sync_timing', 'demod_softs', 'decision')]
    assert actual['sort'] == SORT
    return actual, report


@pytest.mark.parametrize('case', list(deterministic_cases()), ids=lambda c: c[0])
def test_deterministic(case):
    _, x, at, mode = case
    assert_records(x, at, mode)


@pytest.mark.parametrize('case', list(random_cases()), ids=lambda c: c[0])
def test_randomized_validation(case):
    _, x, at, mode = case
    assert_records(x, at, mode)


def test_recorded_excerpts(record_property):
    cases = list(recorded_cases())
    if not cases:
        pytest.skip('head and hygiene recordings unavailable')
    reports = []
    for name, x, at, mode in cases:
        _, report = assert_records(x, at, mode)
        reports.append(dict(case=name, **report))
    record_property('control_recorded_flips', json.dumps(reports, default=json_scalar))


def test_selector_and_invalid_geometry():
    x = np.zeros(12000, np.float32)
    with pytest.raises(RuntimeError):
        rx.cs_control(x, .1, backend=rx.PYTHON_REFERENCE)
    for at, mode in [(np.nan, 'session'), (-.1, 'head'), (17., 'session'), (.1, 'unknown')]:
        with pytest.raises(ValueError):
            control(x, at, mode)
    with pytest.raises(ValueError, match='finite'):
        control(np.full(12000, np.finfo(np.float32).max, np.float32), .1)
    assert not np.any(x)


# Exact portable decision references, recorded under NumPy 2.5.2's generic
# scalar aquicksort (SORT_DEPENDENCY). Never substitute host SIMD tie orders.
FROZEN_TIE_ORDERS = {
    15: list(range(15)),
    16: list(range(16)),
    25: [0,22,21,20,19,18,17,16,15,14,13,23,12,10,9,8,7,6,5,4,3,2,1,11,24],
    41: [0,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,21,39,20,18,
         1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,19,40],
}
FROZEN_MIXED = ([3.,1,3,2,1,3,2,1,3,1,2,3,1,2,3,1,2,1,3,2,3,1,2,1],
                [0,20,18,14,8,11,2,5,6,19,16,13,3,22,10,15,9,17,4,7,1,21,12,23])


def test_frozen_sort_and_calibration():
    for n, order in FROZEN_TIE_ORDERS.items():
        assert p1rx._cs_rank(np.zeros(n)).tolist() == order
    scores, order = FROZEN_MIXED
    assert p1rx._cs_rank(np.array(scores)).tolist() == order
    assert set(CALIBRATION_SEEDS).isdisjoint(VALIDATION_SEEDS)
    assert {s+1000 for s in CALIBRATION_SEEDS}.isdisjoint({s+1000 for s in VALIDATION_SEEDS})
    for k in BOUNDARY_EPS:
        assert frozen_bounds()[k] == 2 * CALIBRATION_MAX[k] + 1e-6 * BOUNDARY_SCALES[k]
        assert CALIBRATION_DECISIONS[k] > 0


@pytest.mark.parametrize('size', [0, 1, 5, 15, 16, 17, 25, 41, 65])
def test_scalar_rank_is_independent_of_numpy_dispatch(monkeypatch, size):
    def dispatched_sort(*args, **kwargs):
        pytest.fail('control ranking must not use host NumPy argsort')
    monkeypatch.setattr(np, 'argsort', dispatched_sort)
    scores = np.random.default_rng(8100 + size).permutation(size).astype(float)
    before = scores.copy()
    order = p1rx._cs_rank(scores)
    assert order.dtype == np.intp
    assert order.tolist() == sorted(range(size), key=lambda k: -scores[k])
    np.testing.assert_array_equal(scores, before)
    if size in FROZEN_TIE_ORDERS:
        assert p1rx._cs_rank(np.zeros(size)).tolist() == FROZEN_TIE_ORDERS[size]
    scores, expected = FROZEN_MIXED
    assert p1rx._cs_rank(np.array(scores)).tolist() == expected


@pytest.mark.parametrize('poison', ['bound', 'missing', 'selection'])
def test_audit_rejects_poison(poison):
    x = waveform(at=4800, length=16000)
    actual, expected = control(x, .1), reference(x, .1)
    if poison == 'bound':
        actual['passes'][0]['scores'] = actual['passes'][0]['scores'].copy()
        actual['passes'][0]['scores'][0] += 2 * frozen_bounds()['rank']
    elif poison == 'missing':
        actual['passes'][0]['attempts'].clear()
    else:
        actual['cs'] = None
    assert audit_records(actual, expected)['violations']


def test_ordinary_recovery_late_only_and_conflict():
    x = waveform(at=4800, length=16000)
    ordinary, _ = assert_records(x, .1)
    assert ordinary['source'] == 'ordinary'
    assert [p['kind'] for p in ordinary['passes']] == ['ordinary']
    recovery, _ = assert_records(x, .08)
    assert recovery['source'] == 'recovery' and recovery['cs'] == (0, 0, 0)
    p = recovery['passes'][1]
    assert p['starts'] == list(range(2940, 3361, 60))
    early, _ = assert_records(x, .12, 'recovery')
    assert early['cs'] is None
    conflict, _ = assert_records(conflicting_words(), .12, 'recovery')
    assert conflict['cs'] is None
    assert any(v['reason'] == 'shadowed' for v in conflict['passes'][0]['attempts'])
    assert any(v['role'] == 'shadow' and v['cs'] == (0, 0, 0)
               for v in conflict['passes'][0]['attempts'])


def test_cs3_corroboration_and_alias_rejection():
    head, _ = assert_records(waveform(2, at=4800, length=16000), .1)
    assert head['cs'] == (2, 0, 0) and head['source'] == 'head'
    assert [p['kind'] for p in head['passes']] == ['ordinary', 'head']
    alias, _ = assert_records(waveform(3, at=4800, length=16000), .12)
    assert alias['cs'] is None
    assert any(v['reason'] == 'shadowed' and v['alias'] > 0
               for v in alias['passes'][0]['attempts'] if v['role'] == 'candidate')
    spare, _ = assert_records(waveform(5, at=4800, length=16000), .1)
    assert spare['cs'] == (5, 0, 0)
    assert spare['passes'][0]['attempts'][0]['unassigned']


@pytest.mark.parametrize('late', [0, 1, 60, 120, 240])
@pytest.mark.parametrize('cut', [0, 480])
def test_complete_cs3_at_capture_end_with_late_anchor(late, cut):
    audio = waveform(2, at=4800, length=10560 - cut)
    got, _ = assert_records(audio, (4800 + late) / FS)
    assert got['cs'] == ((2, 0, 0) if not cut else None)


def test_ties_and_first_argmax():
    x = np.zeros(16000, np.float32)
    a, _ = assert_records(x, .1)
    assert a['passes'][0]['ranked'] == FROZEN_TIE_ORDERS[25]
    h = a['passes'][-1]
    assert h['origin'] == h['starts'][0]
    assert h['ranked'] == sorted(h['ranked'])


def test_permitted_flip_has_first_ancestor_and_no_recounted_descendants():
    _, x, at, mode = next(c for c in deterministic_cases() if c[0] == 'head100')
    _, report = assert_records(x, at, mode)
    root, = report['flips']
    assert root['boundary'] == 'bit' and root['permitted']
    assert root['first_differing_ancestor']['stage'] == 'front_end'
    assert root['consequences']
    assert report['boundaries']['nearest']['flips'] == 0
    assert all(s['ceiling_pass'] for s in report['boundaries'].values())


def test_audit_rejects_reason_with_unrelated_permitted_flip():
    _, x, at, mode = next(c for c in deterministic_cases() if c[0] == 'head100')
    actual, expected = control(x, at, mode), reference(x, at, mode)
    baseline = audit_records(actual, expected)
    assert not baseline['violations']
    root, = baseline['flips']
    assert root['permitted'] and root['order'][1:4] == (2160, 2160, 'candidate')
    ordinary = actual['passes'][0]
    attempt = ordinary['attempts'][ordinary['selected']]
    assert attempt['start'] == 1680 and attempt['eye'] == 1.
    attempt['reason'] = 'eye'
    ordinary['selected'] = None
    report = audit_records(actual, expected)
    assert any(v['kind'] == 'native_reason' and v['start'] == 1680
               for v in report['violations'])
    candidate, = [n for n in report['consequences'] if n['boundary'] == 'candidate']
    assert not candidate['permitted'] and not candidate['first_differing_ancestors']
    ordering, = [n for n in report['consequences'] if n['boundary'] == 'ordering']
    assert not ordering['permitted'] and not ordering['first_differing_ancestors']


@pytest.mark.parametrize('kind, changes, reason', [
    ('ordinary', dict(split=np.nextafter(.7, 0.)), 'split'),
    ('ordinary', dict(split=.7, eye=.35), 'accepted'),
    ('ordinary', dict(eye=np.nextafter(.35, 0.)), 'eye'),
    ('ordinary', dict(unassigned=True, eye=np.nextafter(.5, 0.)), 'eye'),
    ('recovery', dict(eye=.5), 'accepted'),
    ('recovery', dict(eye=np.nextafter(.5, 0.)), 'eye'),
    ('recovery', dict(cs=(2, 0, 0)), 'recovery-head'),
    ('head', dict(eye=np.nextafter(.5, 0.)), 'eye'),
    ('head', dict(eye=.5, alias=0.), 'lead'),
    ('head', dict(eye=.5, alias=np.nextafter(0., 1.)), 'accepted'),
    ('head', dict(cs=(0, 1, 0), alias=1.), 'errors'),
])
def test_native_reason_edges(kind, changes, reason):
    v = dict(start=960, role='candidate', split=1., eye=1., alias=0.,
             cs=(0, 0, 0), unassigned=False)
    v.update(changes)
    assert native_reason(dict(kind=kind, attempts=[]), v) == reason


def test_randomized_aggregate_ceiling(record_property):
    totals = {k: dict(decisions=0, flips=0) for k in BOUNDARY_EPS}
    for _, x, at, mode in random_cases():
        _, report = assert_records(x, at, mode)
        for k, stat in report['boundaries'].items():
            for field in ('decisions', 'flips'):
                totals[k][field] += stat[field]
    for stat in totals.values():
        stat['ceiling'] = max(1, math.floor(.001 * stat['decisions']))
        assert stat['flips'] <= stat['ceiling']
    record_property('control_randomized_aggregate', json.dumps(totals))


@pytest.mark.skipif(platform.machine().lower() not in ('arm64', 'aarch64', 'armv7l'),
                    reason='NEON target required')
@pytest.mark.parametrize('mode', ['session', 'head', 'recovery'])
def test_neon_parity(mode):
    x = conflicting_words()
    scalar = control(x, .12, mode)
    neon = control(x, .12, mode, arithmetic_id='p1-f32-neon-h64-v1')
    assert (scalar['cs'], scalar['source']) == (neon['cs'], neon['source'])
    for a, b in zip(scalar['passes'], neon['passes']):
        assert a['scores'].tobytes() == b['scores'].tobytes()
        assert a['ranked'] == b['ranked']
        assert a['attempts'] == b['attempts']


@pytest.mark.parametrize('mode,lengths', [('ordinary', (9839, 9840)), ('head', (9839, 9840))])
def test_integer_support_inequality_edges(mode, lengths):
    for n, margin in zip(lengths, (-.5, .5)):
        a, _ = assert_records(np.zeros(n, np.float32), .1, mode)
        assert a['passes'][0]['eligibility'][-1 if mode == 'head' else 0] == margin
        assert bool(a['passes'][0]['starts']) == (margin > 0)


@pytest.mark.parametrize('poison', ['outside', 'ceiling'])
def test_flip_margin_and_fixture_ceiling(poison):
    _, x, at, mode = next(c for c in deterministic_cases() if c[0] == 'head100')
    a, b = control(x, at, mode), reference(x, at, mode)
    if poison == 'outside':
        b['passes'][0]['attempts'][0]['bit_margins'][6] = 2 * frozen_bounds()['bit']
    else:
        av, bv = a['passes'][0]['attempts'][0], b['passes'][0]['attempts'][0]
        j = next(j for j, g in enumerate(bv['bit_margins'])
                 if abs(g) < frozen_bounds()['bit'] and j != 6 and av['bits'][j] == bv['bits'][j])
        bits, margins = list(av['bits']), list(av['bit_margins'])
        bits[j] ^= 1
        margins[j] = (1 if bits[j] else -1) * frozen_bounds()['bit'] / 4
        av.update(bits=tuple(bits), bit_margins=margins)
    report = audit_records(a, b)
    assert report['violations']
    assert any(v['kind'] == ('flip' if poison == 'outside' else 'ceiling')
               for v in report['violations'])
