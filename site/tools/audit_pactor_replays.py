# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Compare PACTOR peer observations, identities and original-log coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path


def read(path):
    if path.is_file():return json.loads(path.read_text())
    return {p.parent.name:json.loads(p.read_text()) for p in sorted(path.glob('*pactor*/events.json'))}


def counts(events):
    peer=[e for e in events if e.get('direction')=='rx']
    identified=lambda e:e.get('identity_verified',e.get('status','').startswith(('CRC pass','decoded control')))
    live=[e for e in peer if e.get('identity_provenance')=='live log']
    return dict(events=len(events),tx=sum(e.get('direction')=='tx' for e in events),
                peer_events=len(peer),identified_peer_frames=sum(identified(e) for e in peer),
                live_peer_frames=len(live),recording_aligned_live=sum(e.get('recording_aligned',True) for e in live),
                replay_peer_frames=sum(identified(e) and e.get('identity_provenance')!='live log' for e in peer),
                not_identified=sum(not identified(e) and e.get('evidence_type')!='ptt' and not e.get('status','').startswith('logged PTT') for e in events),
                crc_verdicts=dict(sorted(Counter(e.get('crc_verdict','not recorded') for e in peer).items())))


def compare(before,after):
    if before.keys()!=after.keys():raise ValueError('Contact sets differ; cannot compare incomplete outputs.')
    contacts={key:dict(before=counts(before[key]),after=counts(after[key])) for key in sorted(before)}
    for row in contacts.values():
        row['few_peer_before']=row['before']['peer_events']<max(3,row['before']['tx']/10)
    return dict(schema=1,contacts=contacts,
                before=counts([e for rows in before.values() for e in rows]),
                after=counts([e for rows in after.values() for e in rows]),
                limits=['Peer observations and identified peer frames are separate counts.',
                        'Control words have no payload CRC. Retransmissions are separate received frames.',
                        'Live records without a retained recording use the original receiver clock only.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('before','after','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args();report=compare(read(args.before),read(args.after))
    if args.after.is_dir():
        report['live_logs']={key:json.loads((args.after/key/'manifest.json').read_text()).get('live_evidence') for key in report['contacts']}
    with args.output.open('w' if args.overwrite else 'x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')


if __name__=='__main__':main()
