# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recover original transmit schedules without decoding or changing frame evidence.

Locations come only from the private evidence map and original provenance links.
Public proofs retain hashes, source line numbers and sample-clock offsets.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from hfmodem.evidence_locations import resolve
from logbook_catalogue import link_protocol

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/logbook_view'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(entry, reference, root):
    path = resolve(reference, root)
    expected = next((p['sha256'] for p in entry.get('evidence_pins', []) if p['path'] == reference), None)
    if expected and digest(path) != expected:
        raise ValueError('Original evidence pin changed: ' + entry['id'])
    return path


def witness_clock(events, text, bandwidth, caller):
    """Use independent replay identities, regardless of their current sender.

    Log-only observations already inherit the proposed clock and cannot anchor it.
    """
    from vara_live import identified, records
    from vara_senders import clock_range, contradicts_caller
    replay = sorted((e for e in events if identified(e)
                     and e.get('source_id', 'rx') == 'rx'
                     and e.get('identity_provenance') != 'live log'
                     and not contradicts_caller(e, caller)), key=lambda e: (e['t0'], e['t1'], e['id']))
    live, _, _ = records(text, bandwidth)
    live.sort(key=lambda r: (r['t0'], r['t1'], r['line']))
    return clock_range(replay, live)


def capture_clock(entry, log, source):
    """Bind a segment or the importer's indexed WAV to its original capture."""
    from pactor_live import staged_identity
    identity_path = log.parent / 'capture-identity.json'
    if not identity_path.is_file():
        return None
    identity = json.loads(identity_path.read_text())
    if identity.get('capture_id') != entry['session_id']:
        return None
    directory = Path(identity['roots']['capture']['path'])
    metadata = directory / 'stream.json'
    stream = json.loads(metadata.read_text())
    if stream.get('capture_id') != entry['session_id']:
        return None
    for segment in stream.get('segment_artifacts', {}).values():
        if (segment.get('container_sha256', segment.get('sha256')) == entry['source_recording']['sha256']
                and segment.get('capture_id') == entry['session_id']):
            return -segment['start_stream_sample'] / stream['samplerate'], dict(
                basis='Original capture UUID and exact segment hash.',
                capture_id=identity['capture_id'], metadata_sha256=digest(metadata))
    # indexed_audio names a staged WAV with the hash of rate, origin and all
    # original segment extents/hashes. Gaps retain their exact sample positions.
    index = directory / 'recording.json'
    rx = json.loads(index.read_text())['lanes']['rx']
    key = staged_identity(directory, rx)
    if source.suffix == '.wav' and source.stem == key:
        return -rx['origin'] / rx['rate'], dict(
            basis='Original capture UUID and indexed receive staging identity.',
            capture_id=identity['capture_id'], metadata_sha256=digest(index), staged_identity=key)
    return None


def submitted_spans(path, first, last, join):
    """Our transmitted spans, as samples from `first`. The station submits exact zeros between them."""
    import numpy as np
    pcm = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(path), '-af',
                          f'atrim=start_sample={first}:end_sample={last}', '-f', 's16le', '-'],
                         check=True, capture_output=True).stdout
    sounding = np.flatnonzero(np.frombuffer(pcm, '<i2'))
    if not len(sounding):
        return []
    breaks = np.flatnonzero(np.diff(sounding) > join)
    starts, ends = np.r_[sounding[0], sounding[breaks+1]], np.r_[sounding[breaks], sounding[-1]] + 1
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def station_schedule(entry, rec, root):
    """Transmissions of one contact from the station capture's submitted-transmit lane."""
    indexes = [r for r in entry['evidence'] if Path(r).name == 'recording.json']
    receives = [r for r in entry['evidence'] if Path(r).name == 'receive.json']
    if len(indexes) != 1 or len(receives) != 1:
        return None
    index, receive = (pinned(entry, r[0], root) for r in (indexes, receives))
    lane, rate = json.loads(index.read_text())['lanes']['submitted-tx'], rec['sample_rate']
    origin = json.loads(receive.read_text())['station_origin_sample']
    first, last = origin + rec['first_sample'], origin + rec['last_sample']
    rows = [r for r in lane['expected'] if r['actual'][0] < last and r['actual'][1] > first]
    anchor = lane['source_anchor']
    if lane['rate'] != rate or len(rows) != 1 or rows[0]['state'] != 'finalized' or anchor['sample'] != anchor['position']:
        return None
    start = rows[0]['actual'][0]
    spans = submitted_spans(index.parent/rows[0]['source'], first - start, last - start, rate // 10)
    keys = [dict(id=f'submitted-{n}', kind='VARA transmission', direction='tx', evidence_type='ptt',
                 t0=a / rate, t1=b / rate) for n, (a, b) in enumerate(spans)]
    return keys, dict(basis='Submitted-transmit samples on the station capture clock.', metadata_sha256=digest(index))


def recover(entry, manifest, events, text, log_sha256, root):
    """Return a verified schedule, or leave the missing clock explicitly absent."""
    from hfmodem.core.tx_events import read_line
    from tx_timing import intervals
    protocol = link_protocol(entry['mode'])
    if manifest.get('local_keyed_intervals') or not text:
        return
    if log_sha256 != entry.get('transcript_sha256'):
        raise ValueError('Original transcript changed: ' + entry['id'])
    keys, uncertainty, proof = [], 0., None
    if manifest['recording']['kind'] == 'sdr witness' and protocol == 'VARA':
        from vara_senders import attribute
        from vara_timing import RECORDING, intervals as vara_intervals
        summary = attribute(events, text, manifest['bw_hz'], manifest['local_role'], manifest['caller'])
        manifest['live_sender_fallback'] = dict(summary, log_sha256=log_sha256)
        bounds = summary.get('clock_offset_range_s')
        if not bounds:
            bounds, reason = witness_clock(events, text, manifest['bw_hz'], manifest['caller'])
            if bounds:
                summary = dict(alignment=reason, clock_offset_range_s=list(bounds))
        names = RECORDING.findall(text)
        if bounds and len(names) == 1:
            keys = vara_intervals(text, names[0], 'rig rx', float('inf'))[0]
            shift, upper = bounds
            uncertainty = upper - shift
            proof = dict(basis=summary['alignment'], clock_offset_range_s=bounds)
    else:
        try:
            source = resolve(entry['source_recording']['path'], root)
        except FileNotFoundError:
            return
        if not source.is_file():
            return
        if digest(source) != entry['source_recording']['sha256']:
            raise ValueError('Original recording changed: ' + entry['id'])
        log = resolve(entry['evidence'][0], root)
        if protocol == 'PACTOR':
            clock = capture_clock(entry, log, source)
            if clock is None:
                return
            shift, proof = clock
        elif protocol == 'VARA' and entry.get('activity') == 'VARA chat':
            refs = [r for r in entry['evidence'] if Path(r).name == 'provenance.json']
            if len(refs) != 1:
                return
            path = pinned(entry, refs[0], root)
            native = json.loads(path.read_text())
            rec, contact = native['recording'], native['source']
            session, number = entry['session_id'].removeprefix('varac-').rsplit('-', 1)
            if (session not in Path(contact['session']).parts[-2:] or contact['contact_number'] != int(number)
                    or native['call'] != entry['peer']
                    or abs((rec['last_sample'] - rec['first_sample']) / rec['sample_rate'] - manifest['duration_s']) > 1e-6):
                raise ValueError('Original contact clock changed: ' + entry['id'])
            station = station_schedule(entry, rec, root) if 'id' not in rec else None
            if station:
                keys, proof = station
            shift = 0 if station else -rec['first_sample'] / rec['sample_rate']
            proof = proof or dict(basis='Pinned native contact recording and first/last sample positions.',
                         metadata_sha256=digest(path), contact_id=rec.get('id'))
            names = {r.get('recording') for line in text.splitlines()
                     if (r := read_line(line)) and r.get('event') == 'completed' and r.get('protocol') == protocol}
            if not station and names != {rec['source']}:
                return
        elif protocol in ('ARDOP', 'Data2G', 'Mercury', 'Aether HF'):
            # The capture index explicitly lists each submitted waveform span.
            # No thresholding of PCM or wall-clock TX-time guessing is used.
            from capture_senders import transmit_spans
            choices = list(source.parents[0:2])
            for directory in choices:
                index = directory / 'recording.json'
                if not index.is_file():
                    continue
                lanes = json.loads(index.read_text()).get('lanes', {})
                rx = lanes.get('rx', {})
                rows = [r for r in rx.get('expected', []) if directory / r['source'] == source]
                if len(rows) != 1 or 'submitted-tx' not in lanes:
                    continue
                zero = rows[0]['actual'][0] / rx['rate']
                lane = lanes['submitted-tx']
                spans = ([(f'submitted-{i}-{j}', a / lane['rate'], b / lane['rate'])
                          for i, row in enumerate(lane['expected'])
                          for j, (a, b) in enumerate(s['absolute'] for s in row['spans'])]
                         if protocol == 'ARDOP' else
                         [(f'submitted-{i}', a, b) for i, (a, b) in enumerate(transmit_spans(directory, dict(lanes=lanes)))])
                keys = [dict(id=name, kind=f'{protocol} transmission', direction='tx', evidence_type='ptt', t0=a, t1=b)
                        for name, a, b in spans]
                shift = -zero
                proof = dict(basis='Original capture index submitted-transmit waveform spans.',
                             metadata_sha256=digest(index))
                break
        if proof and not keys:
            names = {r.get('recording') for line in text.splitlines()
                     if (r := read_line(line)) and r.get('event') == 'completed'
                     and r.get('protocol', '').startswith(protocol) and r.get('recording')}
            if len(names) != 1:
                return
            name = next(iter(names))
            keys = intervals(text, name, 'rig rx', manifest['duration_s'] - shift, protocol)
    if not proof or not keys:
        return
    selected = []
    completed_lines = {}
    for number, line in enumerate(text.splitlines(), 1):
        record = read_line(line)
        if record and record.get('event') == 'completed':
            completed_lines[f"ptt-{record.get('session_id') or 'legacy'}-{record['tx_id']}"] = number
    for key in keys:
        key = dict(key, t0=key['t0'] + shift, t1=key['t1'] + shift)
        if key['t1'] + uncertainty <= 0 or key['t0'] >= manifest['duration_s']:
            continue
        key['clock_uncertainty_s'] = uncertainty
        # Describe only the schedule; never serialize local source names.
        key = {k: key[k] for k in ('id', 'kind', 't0', 't1', 'direction', 'evidence_type', 'clock_uncertainty_s')}
        if key['id'] in completed_lines:
            key['log_lines'] = [completed_lines[key['id']]]
        elif key['id'].startswith('tx-'):
            key['log_lines'] = [n for n, line in enumerate(text.splitlines(), 1)
                                if line.startswith('timing event=key_return ')
                                and f"key_seq={key['id'][3:]} " in line and 'ok=1' in line]
        selected.append(key)
    if selected:
        manifest['local_keyed_intervals'] = selected
        manifest['keyed_schedule_evidence'] = dict(proof, log_sha256=log_sha256,
            recording_sha256=entry['source_recording']['sha256'])
        if protocol == 'PACTOR':
            manifest['live_evidence'].update(sha256=log_sha256, clock_offset_s=shift, alignment=proof['basis'])
