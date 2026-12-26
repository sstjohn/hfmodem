#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""How well the planner would have ranked past stations, knowing only what was known then.

    tools/plan_replay.py [--data DIR ...] [--half early|late]

The log is cut into sessions, runs of calls with no gap over 45 minutes. At the
start of each, every channel tried in it is ranked from earlier calls alone, and
the ranking is held against which of them answered their first call. A session
counts when some answered and some did not. The orders compared:

    planner     consolelib/odds.py, ranked once at the start
    replanned   the same, ranked again after every call
    flown       the order the calls were in fact made
    roster      the order of today's roster file, which a campaign follows by default
    distance    nearest first
    own rate    how often each has answered in this mode on this band, and nothing else
    peers       the order `console MODE peers` lists: answered before, tried before,
                never tried, and nearest first within each

`pairs` is how often a channel that answered was ranked above one that did not:
0.50 is chance and 1.00 is never wrong. `alike` is the same over pairs in one
mode on one band. `calls` is how many it takes to reach the first answer. The
ranges hold 95 % of resamplings of whole days, because calls made on one day
share its conditions.

The log can only say what happened at stations somebody chose to call. It cannot
say what an untried station would have done, so these figures measure ordering
within a list, not the choice of the list.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import replace
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / part) for part in
                ('tools', 'tools/logbook_view', 'packages/hfmodem', 'packages/hfhost')]

from consolelib import logbook, odds, operator, outcomes, planner  # noqa: E402

GAP = timedelta(minutes=45)
RESAMPLES = 2000


def past_calls(roots, cache=None):
    """Every call under these data roots, once each, and the channel order of their rosters."""
    found, listed = {}, {}
    before = os.environ.get('HFMODEM_DATA_DIR')
    try:
        for index, root in enumerate(roots):
            os.environ['HFMODEM_DATA_DIR'] = str(root)
            found |= {o.key: o for o in outcomes.read(
                cache=cache / f'outcomes-{index}.json' if cache else None)}
            for mode in logbook.adapted()[0]:
                if mode.roster.is_file():
                    for peer in json.loads(mode.roster.read_text(encoding='utf-8'))['peers']:
                        listed.setdefault((mode.name, peer['call'].upper(), peer['band_m']),
                                          len(listed))
    finally:
        if before is None:
            os.environ.pop('HFMODEM_DATA_DIR', None)
        else:
            os.environ['HFMODEM_DATA_DIR'] = before
    return sorted(found.values(), key=lambda o: o.started), listed


def sessions(calls):
    run = []
    for call in calls:
        if run and call.started - (run[-1].ended or run[-1].started) > GAP:
            yield run
            run = []
        run.append(call)
    if run:
        yield run


def channels(session):
    """The first call at each channel of a session, in the order they were made."""
    first = OrderedDict()
    for call in session:
        first.setdefault((call.mode, call.call, call.band_m), call)
    return list(first.values())


def concordance(order, among=lambda a, b: True):
    """How often an answer outranks a silence, over the pairs `among` accepts."""
    good = [1.0 * (i < j) for i, a in enumerate(order) if a.answered
            for j, b in enumerate(order) if not b.answered and among(a, b)]
    return float(np.mean(good)) if good else math.nan


def replanned(evidence, tried, when):
    """Rank, call the best, learn what it said, and rank what is left."""
    book = odds.Evidence([o for o in evidence.outcomes if (o.ended or o.started) < when],
                         evidence.places, evidence.home)
    left, order, now = list(tried), [], when
    while left:
        weights = book.weights(now)
        best = max(left, key=lambda c: book.odds(c.mode, c.call, c.band_m, now, weights=weights).chance)
        left.remove(best)
        order.append(best)
        took = (best.ended or best.started) - best.started
        book.learn([replace(best, started=now, ended=now + took)])
        now += took + timedelta(seconds=1)
    return order


def orders(evidence, listed, tried, when):
    weights = evidence.weights(when)
    seen = {id(c): evidence.odds(c.mode, c.call, c.band_m, when, weights=weights) for c in tried}

    def by(key):
        return sorted(tried, key=key)

    def far(c):
        length = evidence.path_km(c.call)
        return math.inf if math.isnan(length) else length

    return dict(planner=by(lambda c: -seen[id(c)].chance),
                replanned=replanned(evidence, tried, when),
                flown=tried,
                roster=by(lambda c: listed.get((c.mode, c.call, c.band_m), math.inf)),
                distance=by(far),
                **{'own rate': by(lambda c: (-(seen[id(c)].answered + 0.6) / (seen[id(c)].tried + 2), far(c)))},
                peers=by(lambda c: (0 if seen[id(c)].answered else 1 if seen[id(c)].tried else 2,
                                    far(c))))


def measure(evidence, listed, runs):
    rows = []
    for run in runs:
        tried = channels(run)
        if len({c.answered for c in tried}) < 2:
            continue
        row = dict(day=run[0].started.date(), size=len(tried), answers=sum(c.answered for c in tried))
        for name, order in orders(evidence, listed, tried, run[0].started).items():
            row[name] = (concordance(order),
                         concordance(order, lambda a, b: (a.mode, a.band_m) == (b.mode, b.band_m)),
                         1 + next(i for i, c in enumerate(order) if c.answered))
        rows.append(row)
    return rows


def interval(rows, value):
    """The mean of `value` over sessions, and the range 95 % of resampled days give it."""
    days = {}
    for row in rows:
        if not math.isnan(got := value(row)):
            days.setdefault(row['day'], []).append(got)
    sums = np.array([[sum(v), len(v)] for v in days.values()])
    drawn = np.random.default_rng(1).integers(0, len(sums), (RESAMPLES, len(sums)))
    means = sums[drawn].sum(axis=1)
    low, high = np.percentile(means[:, 0] / means[:, 1], (2.5, 97.5))
    return sums[:, 0].sum() / sums[:, 1].sum(), low, high


def spell(rows):
    names = [name for name in rows[0] if name not in ('day', 'size', 'answers')]
    yield (f'{len(rows)} sessions on {len({r["day"] for r in rows})} days, '
           f'{rows[0]["day"]} to {rows[-1]["day"]}: {sum(r["size"] for r in rows)} channels tried, '
           f'{sum(r["answers"] for r in rows)} answered their first call')
    yield f'{"order":10}  {"pairs":>18}  {"alike":>18}  {"calls":>18}   planner less this, pairs'
    for name in names:
        cells = ['{:.2f} ({:.2f}-{:.2f})'.format(*interval(rows, lambda r, i=i: r[name][i]))
                 for i in range(3)]
        gain = ('' if name == 'planner' else '{:+.2f} ({:+.2f} to {:+.2f})'.format(
            *interval(rows, lambda r: r['planner'][0] - r[name][0])))
        yield f'{name:10}  ' + '  '.join(f'{cell:>18}' for cell in cells) + f'   {gain}'


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, action='append', metavar='DIR',
                        help='a data root to read (repeatable; default: the console\'s own)')
    parser.add_argument('--cache', type=Path, metavar='DIR',
                        help='keep the transcript readings here instead of in the data roots')
    parser.add_argument('--grid', help='our locator (default: [station] grid)')
    parser.add_argument('--mode', action='append', help='only these modes (repeatable)')
    parser.add_argument('--half', choices=('early', 'late'), help='only this half of the sessions')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    calls, listed = past_calls(args.data or [operator.data_root()], args.cache)
    calls = [c for c in calls if not args.mode or c.mode in args.mode]
    evidence = planner.evidence(calls, grid=args.grid)
    runs = list(sessions(evidence.outcomes))
    middle = len(runs) // 2
    runs = {'early': runs[:middle], 'late': runs[middle:], None: runs}[args.half]
    rows = measure(evidence, listed, runs)
    if not rows:
        print('No session in this log holds both an answer and a silence.')
        return 1
    print('\n'.join(spell(rows)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
