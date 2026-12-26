# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""``console vara tables``: observe received bursts, scan recordings, recover a
bank, inspect a description and expand one to tables, all offline."""
import argparse
from collections.abc import Mapping
import json
import logging
from pathlib import Path
import sys

import numpy as np

from . import BUILTIN, load, write
from . import fit, observe as observer, plaintext, recover as recovery, scan as scanner
from .bank import BANDWIDTHS, PHASES


def parser():
    p = argparse.ArgumentParser(prog='console vara tables')
    verbs = p.add_subparsers(dest='verb', required=True, metavar='VERB', help='what to do; `VERB --help` lists its options')

    v = verbs.add_parser('observe', help='table-free measurements of receive-only recordings')
    v.add_argument('recordings', nargs='+', metavar='REC', help='receive-only recordings or session directories')
    v.add_argument('--out', required=True, type=Path, metavar='OBS.jsonl', help='observations')
    v.add_argument('--bank', type=Path, metavar='DIR', help='bank giving BW500 reference columns (default: built-in)')

    v = verbs.add_parser('scan', help='frames with structure the built-in tables do not decode')
    v.add_argument('recordings', nargs='+', metavar='REC', help='recordings or directories of them')
    v.add_argument('--calls', default='', metavar='C,...', help='candidate callsigns')
    v.add_argument('--out', type=Path, metavar='J', help='scan rows as JSONL')

    v = verbs.add_parser('recover', help='write a bank directory and DIR.evidence.json')
    v.add_argument('observations', nargs='+', type=Path, metavar='OBS', help='observe and scan outputs')
    v.add_argument('--out', required=True, type=Path, metavar='DIR', help='new bank directory')
    v.add_argument('--host-logs', nargs='+', type=Path, default=[], metavar='L',
                   help="this station's VARA host logs, for heard beacon texts and CQ calls")
    v.add_argument('--heard-before', metavar='ISO', help='use host log lines before this UTC time')
    v.add_argument('--threads', type=int, default=1, metavar='N', help='generator battery threads')
    v.add_argument('--battery', type=int, choices=(1, 2, 3), default=1, metavar='TIER',
                   help='highest generator tier (2 and 3 need the native kernel)')
    v.add_argument('--phase-floor', type=float, default=fit.PHASE_FLOOR, metavar='F',
                   help='median confidence below which a PSK phase row is not searched (0 searches all)')
    v.add_argument('--full-scan', action='store_true',
                   help='settle chain heads over all 2**24 states (slow) rather than assume one a Randomize '
                        'head reaches when that is the only class found among them')

    v = verbs.add_parser('inspect', help='digest, coverage, cq readings, parts that differ from the built-in tables '
                         'and phase candidates beside the bank')
    v.add_argument('bank', type=Path, metavar='BANK', help='bank directory')
    v.add_argument('--against', nargs='+', type=Path, default=[], metavar='OBS',
                   help='CRC-clean counts for these heard frames under the bank')

    v = verbs.add_parser('expand', help='write a description as explicit tables')
    v.add_argument('description', type=Path, metavar='DESC', help='description directory')
    v.add_argument('--out', required=True, type=Path, metavar='DIR', help='new tables description')
    return p


def main(argv=None, *, gateways=()):
    p = parser()
    args = p.parse_args(argv)
    if args.verb == 'recover':
        if args.host_logs and not args.heard_before:
            p.error('--host-logs needs --heard-before')
        if args.threads < 1:
            p.error('--threads must be at least 1')
    try:
        report = VERBS[args.verb](args, gateways)
    except (ValueError, OSError, fit.NativeUnavailable) as error:
        print(f'console vara tables {args.verb}: {error}', file=sys.stderr)
        return 1
    print(report if isinstance(report, str) else json.dumps(report, indent=2, default=recovery.json_value))
    return 0


def _observe(args, gateways):
    references = observer.references_from(load(args.bank) if args.bank else BUILTIN)
    rows = observer.observe(args.recordings, args.out, kinds='index,header,tone,ofdm', references=references)
    return observer.summarize(rows)


def _scan(args, gateways):
    rows = scanner.scan(args.recordings, args.calls.split(','), gateways=gateways)
    if args.out:
        args.out.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return scanner.summary(rows)


def _scan_rows(path):
    first = next((line for line in Path(path).read_text().splitlines() if line.strip()), None)
    return first is not None and 'source' not in json.loads(first)


def _recover(args, gateways):
    if args.battery > 1 and fit.backend is None:
        raise fit.NativeUnavailable(f'--battery {args.battery}')
    scans = [path for path in args.observations if _scan_rows(path)]
    observed = [path for path in args.observations if path not in scans]
    if not observed:
        raise ValueError('recover needs at least one observe output')
    # Recovery runs for minutes to hours; each phase says when it starts.
    for logger in (recovery.log, fit.log):
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter('%(asctime)s %(message)s', '%H:%M:%S'))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
    options = dict(threads=args.threads, top_tier=args.battery)
    heard = (plaintext.heard_content(args.host_logs, before=args.heard_before)
             if args.host_logs else None)
    return recovery.fast(observed, scans, out=args.out, phase_fit_options=dict(options, floor=args.phase_floor),
                         record_fit=options, heard=heard, full_scan=args.full_scan)


def _differences(bank):
    parts = []
    for bw in BANDWIDTHS:
        for slot, record in enumerate(bank.records[bw]):
            if record is None:
                continue
            tables = [name for name, a, b in zip(('chan', 'turbo', 'other'), record, BUILTIN.record(bw, slot))
                      if not np.array_equal(a, b)]
            if tables:
                parts.append(f'{bw}/r{slot:02d}: {", ".join(tables)}')
    for name in PHASES:
        known = getattr(bank, f'{name}_known') & getattr(BUILTIN, f'{name}_known')
        offset = (getattr(bank, f'{name}_phase').astype(int) - getattr(BUILTIN, f'{name}_phase')) % 128
        # A row constant is invisible on air, so a row differs only in its increments.
        rows = sum(len(set(row[mask])) > 1 for row, mask in zip(offset, known))
        if rows:
            parts.append(f'{name}-phase: {rows} rows')
    for kind, tones in bank.headers.items():
        if not np.array_equal(tones, BUILTIN.header(kind)):
            parts.append(f'{kind} header')
    if not np.array_equal(bank.grid480_keyed, BUILTIN.grid480_keyed):
        parts.append('grid480 keyed cells')
    if not np.array_equal(bank.whitener, BUILTIN.whitener):
        parts.append('whitener')
    if (bank.control_offset, bank.control_carry, bank.call_key) != (
            BUILTIN.control_offset, BUILTIN.control_carry, BUILTIN.call_key):
        parts.append('control')
    return parts


def _inspect(args, gateways):
    bank = load(args.bank)
    readings = [dict(builtin=all(np.array_equal(a, b) for a, b in zip(reading, BUILTIN.cq)))
                for reading in bank.cq_readings]
    report = dict(revision=bank.revision, flavor=bank.flavor, digest=bank.digest, coverage=dict(bank.coverage),
                  headers=sorted(bank.headers), vectors=len(bank.vectors), unproven=list(bank.unproven),
                  differs=_differences(bank), cq_readings=readings)
    control = bank.provenance.get('control')
    if isinstance(control, Mapping):
        report['control'] = dict(seed_offset=bank.control_offset, **control)
    if len(bank.cq_readings) == 2:
        report['cq_separation'] = plaintext.cq_separation(*bank.cq_readings, bank.whitener[:64])
    evidence = Path(str(args.bank) + '.evidence.json')
    assumes = json.loads(evidence.read_text()).get('chain', {}).get('assumes') if evidence.is_file() else None
    if assumes:
        report['assumed'] = (f"chain head at {', '.join(assumes['heads'])} Hz assumed from the Randomize "
                             f"classes alone; this bank can be flown, but a head outside them could fit "
                             f"as well (recover --full-scan settles it)")
    candidates = Path(str(args.bank) + '.candidates.json')
    if candidates.is_file():
        report['candidates'] = json.loads(candidates.read_text())
    if args.against:
        frames = recovery.observation_frames(args.against)
        trial = recovery.confirmation_trial(bank, frames)
        report['against'] = {k: v for k, v in trial.items() if k != 'rows'}
    return report


def _expand(args, gateways):
    bank = load(args.description)
    write(bank, args.out, tables=True)
    return dict(out=str(args.out), flavor=bank.flavor, digest=bank.digest, coverage=dict(bank.coverage))


VERBS = dict(observe=_observe, scan=_scan, recover=_recover, inspect=_inspect, expand=_expand)
