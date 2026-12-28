# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Attribute rig-receive frames from the capture's own submitted-transmit lane.

The lane holds the audio the local modem handed to the sound card, on the
receive lane's sample clock. A decoded frame that lies inside that audio was
sent by this station; one that lies wholly outside it, with a verified decode,
was heard from the other station. Anything between stays observed, as does a
frame of another contact.
"""
import hashlib
import re
from pathlib import Path

import numpy as np

from ardop_view import TX_LINE, keying_name
from burst_view import burst_direction
from vara_view import FS, load_audio

INSIDE, OUTSIDE = .6, .04
STRADDLE_LIMIT = .1
VERIFIED = re.compile(r'CRC pass|decoded control|session heading read')


def capture_directory(text, source_root):
    for value in re.findall(r'(?:captures: |recording everything: )(\S+)', text):
        path = Path(value)
        if 'operator-data' in path.parts and not path.is_relative_to(source_root):
            path = source_root.joinpath(*path.parts[path.parts.index('operator-data'):])
        named = re.search(r'^station capture: (capture-\w+)$', text, re.M)
        for candidate in (path, *([path / named[1]] if named else [])):
            if (candidate / 'recording.json').is_file():
                return candidate
    return None


def transmit_spans(directory, rec, *, exact=False):
    """Submitted intervals on the stream clock, keeping indexed boundaries when requested."""
    ref = rec['lanes']['submitted-tx']
    if ref.get('source_anchor') and ref['source_anchor'].get('sample') != ref['source_anchor'].get('position'):
        return None
    # A lane on the sound card's own clock also holds the silence between transmissions.
    if exact and ref.get('clock') != 'dac' and all('spans' in row for row in ref['expected']):
        return [(a / row['rate'], b / row['rate']) for row in ref['expected']
                for a, b in (span['absolute'] for span in row['spans'])]
    spans = []
    for segment in ref['expected']:
        origin = segment['actual'][0] / segment['rate']
        if (segment['actual'][1] - segment['actual'][0]) / segment['rate'] < 10:
            spans.append([origin, segment['actual'][1] / segment['rate']])
            continue
        x, _ = load_audio(directory / segment['source'])
        window = FS // 50
        level = np.sqrt(np.convolve(x * x, np.ones(window) / window, 'same'))
        active = np.r_[False, level > .01 * max(float(level.max()), 1e-9), False]
        edges = np.flatnonzero(np.diff(active.astype(int)))
        for a, b in zip(edges[::2], edges[1::2]):
            spans.append([origin + a / FS, origin + b / FS])
    merged = []
    for a, b in sorted(spans):
        if merged and a - merged[-1][1] < .06:
            merged[-1][1] = max(b, merged[-1][1])
        elif b - a >= .05:
            merged.append([a, b])
    return merged


def clock_zero(rec, recording):
    rx = rec['lanes']['rx']
    for segment in rx.get('expected', []):
        if recording and Path(segment['source']).stem == Path(recording).stem:
            return segment['actual'][0] / rx['rate']
    return rx['origin'] / rx['rate']


def submitted_audio(recording, rec, length, start=None):
    """Yield (first sample, audio) on the selected receive clock."""
    directory = recording.parent.parent
    rx = rec['lanes'].get('rx', {})
    if not any((directory / row['source']).with_suffix('.wav') == recording.with_suffix('.wav')
               for row in [rx, *rx.get('expected', [])] if row.get('source')):
        return
    zero = clock_zero(rec, recording) if start is None else start / rx['rate']
    spans = transmit_spans(directory, rec, exact=True)
    if not spans:
        return
    for segment in rec['lanes']['submitted-tx']['expected']:
        first, end = (round((p / segment['rate'] - zero) * FS) for p in segment['actual'])
        if end <= 0 or first >= length:
            continue
        samples, _ = load_audio(directory / segment['source'])
        for a, b in spans:
            lo = max(0, first, round((a - zero) * FS))
            hi = min(length, end, first + len(samples), round((b - zero) * FS))
            if lo < hi:
                yield lo, samples[lo - first:hi - first]


def overlap(event, spans):
    covered = sum(max(0, min(event['t1'], b) - max(event['t0'], a)) for a, b in spans)
    return covered / max(event['t1'] - event['t0'], 1e-9)


def keyed_names(text, spans):
    """Frame names from the transcript's TX lines, matched to spans by time."""
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        m = re.match(r'\S+ (\d\d):(\d\d):(\d\d),(\d+) INFO (TX .*)', line)
        if m and (sent := TX_LINE.match(m[5])):
            rows.append((int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 1000,
                         keying_name(sent[1]), number))
    best = {}
    for clock, _, _ in rows[:6]:
        for a, _ in spans[:6]:
            shift = clock - a
            matched = {}
            for index, (start, _) in enumerate(spans):
                near = [r for r in rows if abs(r[0] - start - shift) < .15 and r not in matched.values()]
                if near:
                    matched[index] = min(near, key=lambda r: abs(r[0] - start - shift))
            if len(matched) > len(best):
                best = matched
    return best


def attribute(events, manifest, rec_path, rec, directory, recording, text=''):
    role = manifest.get('local_role')
    peer = {'caller': 'called', 'called': 'caller'}.get(role)
    if peer is None or 'submitted-tx' not in rec['lanes'] or 'rx' not in rec['lanes']:
        return None
    spans = transmit_spans(directory, rec)
    if not spans:
        return None
    zero = clock_zero(rec, recording)
    spans = [[a - zero, b - zero] for a, b in spans]
    sha = hashlib.sha256(Path(rec_path).read_bytes()).hexdigest()
    sessions = [m[1] for e in events if (m := re.search(r'Session 0x(\w+)', e.get('detail', ''))) and m[1] != 'FF']
    # The answer to our call names the link; another contact on the frequency can hold more frames.
    answered = re.findall(r' RX ConAck\d+ sess=0x(\w+)', text)
    modal = answered[-1].upper() if answered else max(set(sessions), key=sessions.count) if sessions else None
    candidates = [e for e in events if e.get('direction') == 'observed']
    straddling = sum(OUTSIDE < overlap(e, spans) < INSIDE for e in candidates if not burst_direction(e, manifest))
    if candidates and straddling > STRADDLE_LIMIT * len(candidates):
        return dict(aligned=False, why='Decoded frames straddle the logged transmit audio; the two clocks do not agree.')
    tx = [e for e in events if e.get('direction') == 'tx']
    local = []
    if manifest.get('protocol') == 'ARDOP' and all(e.get('acquisition', {}).get('lane') == 'submitted-tx' for e in tx):
        names = keyed_names(text, spans)
        for index, (a, b) in enumerate(spans):
            row = names.get(index)
            if a >= manifest['duration_s'] or any(a <= (e['t0'] + e['t1']) / 2 < b for e in tx):
                continue
            local.append(dict(
                id=f'tx-lane-{index}', t0=max(0, a), t1=min(manifest['duration_s'], b),
                kind=row[1] if row else 'ARDOP transmission', protocol='ARDOP', evidence_type='ptt',
                direction='tx', role=role, tx_confirmed=True, status='submitted transmit audio', symbols=None,
                origin='capture submitted-transmit lane',
                detail='Audio the local modem handed to the sound card; on-air keying follows by the PTT lead.',
                attribution='local transmitter; submitted audio on the receive clock',
                timing_precision='capture sample clock; PTT lead and tail not included',
                **(dict(sender_evidence=dict(log_lines=[row[2]], log_sha256=hashlib.sha256(text.encode()).hexdigest())) if row else {})))
    sent = heard = 0
    ordered = sorted(local + [e for e in tx if e.get('id')], key=lambda e: e['t0'])
    for e in candidates:
        share = overlap(e, spans)
        evidence = dict(basis='submitted-transmit lane', recording_json_sha256=sha)
        previous = [t['id'] for t in ordered if t['t1'] <= e['t0'] + .05][-1:]
        named = burst_direction(e, manifest)
        if named:
            e.update(direction=named, role=role if named == 'tx' else peer, sender_evidence=evidence,
                     attribution='Burst sender identified by the transmit lane at frame start.')
            if named == 'tx':
                e['tx_confirmed'] = True
                sent += 1
            else:
                heard += 1
        elif share >= INSIDE:
            e.update(direction='tx', role=role, tx_confirmed=True, sender_evidence=evidence,
                     attribution='decoded inside this station\'s submitted transmit audio')
            sent += 1
        elif share <= OUTSIDE and e.get('kind') != 'Not identified':
            session = re.search(r'Session 0x(\w+)', e.get('detail', ''))
            if session and session[1] != 'FF' and modal and session[1] != modal:
                if answered:
                    e['attribution'] = 'from another contact on the frequency'
                continue
            header = e.get('status', '').startswith('header-only control') and session and session[1] == modal
            if not (VERIFIED.search(e.get('status', '')) or header):
                continue
            e.update(direction='rx', role=peer, sender_evidence=dict(evidence, turn_events=previous),
                     attribution='decoded while this station\'s transmit audio was silent; verified decode')
            heard += 1
    events.extend(local)
    events.sort(key=lambda e: e['t0'])
    return dict(aligned=True, transmit_spans=len(spans), added_transmit=len(local), attributed_tx=sent,
                attributed_rx=heard, unresolved=sum(e['direction'] == 'observed' for e in events))
