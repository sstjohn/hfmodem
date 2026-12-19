# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recover original transmit schedules without decoding or changing frame evidence.

Locations come only from the private evidence map and original provenance links.
Public proofs retain hashes, source line numbers and sample-clock offsets.
"""
import hashlib
import json
from pathlib import Path
import sys

from hfmodem.evidence_locations import resolve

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
    pins = [(*r['actual'], digest(directory / r['source'])) for r in rx['expected']]
    key = hashlib.sha256(json.dumps([rx['rate'], rx['origin'], pins]).encode()).hexdigest()
    if source.suffix == '.wav' and source.stem == key:
        return -rx['origin'] / rx['rate'], dict(
            basis='Original capture UUID and indexed receive staging identity.',
            capture_id=identity['capture_id'], metadata_sha256=digest(index), staged_identity=key)
    return None


def recover(entry, manifest, events, text, log_sha256, root):
    """Return a verified schedule, or leave the missing clock explicitly absent."""
    from hfmodem.core.tx_events import read_line
    from tx_timing import intervals
    protocol = 'PACTOR' if entry['mode'].startswith('PACTOR') else entry['mode']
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
            if (Path(contact['session']).name != session or contact['contact_number'] != int(number)
                    or native['call'] != entry['peer']
                    or abs((rec['last_sample'] - rec['first_sample']) / rec['sample_rate'] - manifest['duration_s']) > 1e-6):
                raise ValueError('Original contact clock changed: ' + entry['id'])
            shift = -rec['first_sample'] / rec['sample_rate']
            proof = dict(basis='Pinned native contact recording and first/last sample positions.',
                         metadata_sha256=digest(path), contact_id=rec['id'])
            names = {r.get('recording') for line in text.splitlines()
                     if (r := read_line(line)) and r.get('event') == 'completed' and r.get('protocol') == protocol}
            if names != {rec['source']}:
                return
        elif protocol == 'ARDOP':
            # The capture index explicitly lists each submitted waveform span.
            # No thresholding of PCM or wall-clock TX-time guessing is used.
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
                keys = [dict(id=f'submitted-{i}-{j}', kind='ARDOP transmission',
                             direction='tx', evidence_type='ptt', t0=a / lane['rate'], t1=b / lane['rate'])
                        for lane in [lanes['submitted-tx']] for i, row in enumerate(lane['expected'])
                        for j, (a, b) in enumerate(s['absolute'] for s in row['spans'])]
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
