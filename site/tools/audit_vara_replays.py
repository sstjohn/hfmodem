# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Compare VARA evidence without counting renamed unknowns as decoded frames."""
import argparse
from collections import Counter
import json
from pathlib import Path

SHAPES = {'unknown', 'one-hot burst', 'DBPSK burst', 'long burst', 'wideband', 'high-SL over'}


def read(path):
    if path.is_file():
        return json.loads(path.read_text())
    files=list(path.glob('*-vara/events.json'))
    files += [path/name/'events.json' for name in ('vara-send','vara-receive') if (path/name/'events.json').is_file()]
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(files)}


def provenance(event):
    if event.get('identity_provenance'):
        return event['identity_provenance']
    if (event.get('identity_verified') is False or event['kind'] in SHAPES
            or event.get('status','').startswith('CRC failed')):
        return 'not identified'
    if event.get('origin')=='original session timing' and event['kind'].startswith('tx '):
        return 'live log'
    return 'replay'


def counts(events):
    origins=Counter(provenance(e) for e in events)
    return dict(events=len(events), identified_live=origins['live log'],
                identified_replay=origins['replay'], not_identified=origins['not identified'], unknown=sum(e['kind'] == 'unknown' for e in events),
                unverified=sum(e.get('identity_verified') is False or e['kind'] in SHAPES
                               or e.get('status', '').startswith('CRC failed') for e in events),
                crc_pass=sum(e.get('status') == 'CRC pass' for e in events),
                matched_controls=sum(e.get('status') == 'control pattern matched · no CRC' for e in events),
                kinds=dict(sorted(Counter(e['kind'] for e in events).items())))


def bodies(events):
    """Compare checked body bytes, accounting for the base adapter's removed CRC."""
    result = set()
    for event in events:
        replay=event.get('replay_evidence',event)
        if replay.get('status') != 'CRC pass':
            continue
        for block in event.get('payloads', []):
            raw = bytes.fromhex(block['hex'])
            result.add((raw if replay['kind'].startswith('Base ') else raw[:-2]).hex())
    return result


def compare(before, after):
    if before.keys() != after.keys():
        raise ValueError('Contact sets differ; an incomplete replay cannot be compared.')
    contacts = {key: dict(before=counts(before[key]), after=counts(after[key]),
                          missing_previous_crc_bodies=sorted(bodies(before[key]) - bodies(after[key])))
                for key in sorted(before)}
    return dict(schema=1, contacts=contacts,
                before=counts([e for events in before.values() for e in events]),
                after=counts([e for events in after.values() for e in events]),
                limits=['Unknown counts measure the literal label. Unverified counts include shape-only and failed hypotheses.',
                        'A matched control pattern has no CRC and does not establish a sender.',
                        'CRC counts are event counts; a base event may contain multiple checked bodies.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before',type=Path,required=True,help='Replay directory or frozen contact-to-events JSON')
    parser.add_argument('--after',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args()
    report=compare(read(args.before),read(args.after))
    if args.after.is_dir():
        report['live_logs']={p.parent.name:json.loads(p.read_text()).get('live_evidence')
            for p in sorted(args.after.glob('*/manifest.json')) if p.parent.name in report['contacts']}
    with args.output.open('w' if args.overwrite else 'x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    main()
