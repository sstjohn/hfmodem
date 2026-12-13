# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Cut the reference-twin fixtures from the session timelines.

    prepare.py RESEARCH_DIR [--overwrite]

RESEARCH_DIR holds data/n9vc/timeline-k0003.csv and
data/monitor/session-s{1128,1002}.jsonl. Each fixture is the session's P4
emissions in onset order:

    t            onset, seconds into the recording
    side         station label from the timeline
    kind         word | short | body | normal | long | unknown
    word         word name (words, and the Y27 head of a body)
    value/header robust-short value and header letter
    status/counter/payload_hex   the CRC-valid field, exact
    form         robust | sf8 | normal, for longs
    read         the content above was read from the recording
    candidate    read on a carrier alias or under the decoder's threshold
    t_assumed    onset placed from the neighbouring answer, not measured
"""
import argparse
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
WORD = re.compile(r'^([XYVUTZW]27)\b')
VALUE = re.compile(r'\b([AB]) v(\d+)|\bv(\d+)\b.*header ([AB])')
K0003_KINDS = {'W': 'word', 'RS': 'short', 'YB': 'body', 'NS': 'normal',
               'RL': 'long', 'NL': 'long', 'U': 'unknown'}
MONITOR_KINDS = {'word': 'word', 'word (scan)': 'word', 'robust short': 'short',
                 'normal short': 'normal', 'Y27+body': 'body', 'Y27 head + ?': 'body',
                 'SF-16 long': 'long', 'SF8 long (SF-16 head)': 'long', 'normal long': 'long'}
MONITOR_FORMS = {'SF-16 long': 'robust', 'SF8 long (SF-16 head)': 'sf8', 'normal long': 'normal'}


def emission(t, side, kind, *, word=None, value=None, header=None, status=None,
             counter=None, payload_hex=None, form=None, candidate=False, t_assumed=False):
    row = dict(t=t, side=side, kind=kind)
    if kind == 'body':
        row['word'] = 'Y27'
    elif word:
        row['word'] = word
    if value is not None:
        row |= dict(value=value, header=header)
    if status is not None:
        row |= dict(status=status, counter=counter, payload_hex=payload_hex)
    if form:
        row['form'] = form
    row['read'] = (status is not None if kind in ('body', 'normal', 'long', 'unknown')
                   else value is not None if kind == 'short' else word is not None)
    if candidate:
        row['candidate'] = True
    if t_assumed:
        row['t_assumed'] = True
    return row


def k0003(research):
    with open(research / 'data/n9vc/timeline-k0003.csv', newline='') as f:
        for r in csv.DictReader(f):
            if r['cls'] not in K0003_KINDS:
                continue
            label, kind, fields = r['label'], K0003_KINDS[r['cls']], {}
            if kind == 'word' and (m := WORD.match(label)):
                fields['word'] = m[1]
            if kind == 'short' and (m := VALUE.search(label)):
                fields |= dict(value=int(m[2] or m[3]), header=m[1] or m[4])
            if r['crc'] == 'valid':
                fields |= dict(status=int(r['status'], 16), counter=int(r['counter']),
                               payload_hex=r['field_hex'])
            if kind == 'long':
                fields['form'] = 'normal' if r['cls'] == 'NL' else 'robust'
            remarks = ' '.join((label, r['reader'], r['note']))
            yield emission(float(r['t']), r['side'], kind, **fields,
                           candidate=any(s in remarks for s in ('alias', 'candidate', 'correlation-only')),
                           t_assumed='onset assumed' in remarks or 'onset approximate' in remarks)


def monitor(research, session):
    for line in open(research / f'data/monitor/session-{session}.jsonl'):
        r = json.loads(line)
        kind, fields = MONITOR_KINDS[r['cls']], {}
        if kind == 'word' and r.get('word'):
            fields['word'] = r['word']
        if kind == 'short':
            fields |= dict(value=r['p4_value'], header=r['p4_hdr'])
        if r.get('crc_ok'):
            fields |= dict(status=int(r['status'], 16), counter=r['counter'],
                           payload_hex=r['data_hex'])
        yield emission(r['t'], r['side'], kind, **fields, form=MONITOR_FORMS.get(r['cls']))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('research', type=Path)
    p.add_argument('--overwrite', action='store_true', help='replace existing fixtures')
    args = p.parse_args()
    fixtures = {'k0003.json': k0003(args.research),
                's2-1128.json': monitor(args.research, 's1128'),
                's1-1002.json': monitor(args.research, 's1002')}
    if not args.overwrite and (existing := [n for n in fixtures if (HERE / n).exists()]):
        p.error(f'{", ".join(existing)} exist; pass --overwrite to regenerate')
    for name, rows in fixtures.items():
        body = ',\n'.join(json.dumps(row, separators=(',', ':')) for row in rows)
        (HERE / name).write_text(f'[\n{body}\n]\n')


if __name__ == '__main__':
    main()
