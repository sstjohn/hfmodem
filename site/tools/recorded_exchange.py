# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The example artifact builder and template, also used for every ledger entry.

Decode original PCM, never the listening derivative. Only selected listening
URLs and derived measurements are published; source paths stay in staging.
"""
import argparse
import base64
import gzip
import hashlib
import html
import json
import os
from pathlib import Path
from hfmodem.evidence_locations import resolve as resolve_evidence
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

import logbook_catalogue as catalogue
import logbook_config as config
import logbook_evidence
import raster_codec

ROOT = catalogue.ROOT
TEMPLATE = Path(__file__).with_name('exchange-template.html')


def cache_root():
    return Path(os.environ.get('LOGBOOK_REPLAY_DIR', ROOT / '_site-media/replays'))


def dump(path, value):
    path.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False)+'\n')


def compact(path):
    """Lossless transport only: retain every original JSON byte after inflation."""
    data=path/'data'
    if not data.is_dir():
        return
    files=list(data.glob('*.json'))
    names={file.name:file.name+'.gz' for file in files}
    for file in files:
        (data/names[file.name]).write_bytes(gzip.compress(file.read_bytes(),mtime=0))
    def references(value):
        if isinstance(value,dict):
            return {k:references(v) for k,v in value.items()}
        if isinstance(value,list):
            return [references(v) for v in value]
        return names.get(value,value) if isinstance(value,str) else value
    for name in ('events.json','manifest.json'):
        dump(path/name,references(json.loads((path/name).read_text())))
    for file in files:
        file.unlink()


def staged(entry):
    path, explicit = cache_root() / entry['id'], os.environ.get('LOGBOOK_REPLAY_DIR')
    # A curated example's committed replay keeps its full waterfall; the snapshot is compact.
    if entry.get('replay') and not (explicit and entry.get('mode')=='VARA' and (path/'manifest.json').is_file()):
        return ROOT / 'site/examples' / entry['replay']
    # An explicit replay directory is a private regeneration/inspection override.
    # Ordinary builds use the committed snapshot, even in a development checkout.
    if not explicit:
        published = logbook_evidence.staged(entry)
        if published is not None:
            return published
    return path if (path/'manifest.json').is_file() else None


TRACE_CELL_S = 1
# Rail geometry separates the evidence classes without relying on colour.
TRACE_BARS = {'t': (0, 6), 'v': (9, 6), 'c': (9, 3), 'f': (12, 3), 's': (14, 1)}


def trace(entry, manifest):
    """The exchange timeline at one character per cell: local transmit rail, then receive rail."""
    source = staged(entry)
    cells = max(1, -int(-manifest['duration_s'] // TRACE_CELL_S))
    rails = {name: ['.'] * cells for name in ('tx', 'rx')}
    if source:
        for event in json.loads((source/'events.json').read_text()):
            status = event.get('status', '')
            if event.get('direction') == 'tx':
                rail, mark = rails['tx'], 't'
            else:
                rail = rails['rx']
                mark = ('v' if 'CRC pass' in status or 'read with the repeat' in status else 'f' if 'failed' in status
                        else 'c' if 'control' in status else 's')
            first = min(cells - 1, int(event['t0'] // TRACE_CELL_S))
            last = min(cells - 1, int((event.get('t1') or event['t0']) // TRACE_CELL_S))
            for cell in range(first, last + 1):
                if '.sfcvt'.index(mark) > '.sfcvt'.index(rail[cell]):
                    rail[cell] = mark
    return ''.join(rails['tx']) + '|' + ''.join(rails['rx'])


def frames(entry):
    """Observations retained for a contact, and how many passed their CRC."""
    source = staged(entry)
    events = json.loads((source/'events.json').read_text()) if source else []
    return len(events), sum('CRC pass' in event.get('status', '') for event in events)


SPECTRUM_HZ = 3000
SPECTRUM_ROWS = 24
# Night to signal: the recording waterfall's ramp, as a PNG palette.
SPECTRUM_RAMP = ((0, (10, 16, 26)), (90, (18, 46, 92)), (170, (40, 130, 150)), (225, (89, 217, 192)), (255, (240, 240, 231)))


def waterfall_raster(source, waterfall):
    import numpy

    def tile(name):
        path = next(p for p in (source/'data'/name, source/'data'/name.removesuffix('.gz'), source/name) if p.is_file())
        raw = path.read_bytes()
        value = json.loads(gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw)
        raster = raster_codec.unpack(value['raster_u8']) if 'raster_u8' in value else base64.b64decode(value['raster_base64'])
        return numpy.frombuffer(raster, numpy.uint8).reshape(-1, waterfall['bins'])

    return numpy.concatenate([tile(item['file']) for item in waterfall['tiles']])


def spectrum(entry, manifest, *, source=None):
    """The retained waterfall below 3 kHz, one column per trace cell, each strip scaled to its own range."""
    import numpy
    waterfall, source = manifest.get('waterfall'), source or staged(entry)
    if not source:
        return None
    strip = source / 'spectrum-strip.json'
    if strip.is_file():
        value = json.loads(strip.read_text())
        raster = raster_codec.unpack(value['raster_u8']) if 'raster_u8' in value else base64.b64decode(value['raster_base64'])
        return numpy.frombuffer(raster, numpy.uint8).reshape(SPECTRUM_ROWS, -1)
    if not waterfall:
        return None
    power = waterfall_raster(source, waterfall)
    return strip_pixels(strip_power(power, manifest['duration_s'], waterfall['hop_s'], waterfall['hz_per_bin']))


def strip_power(power, duration, hop, hz_per_bin):
    import numpy
    step = max(1, round(TRACE_CELL_S / hop))
    cells = max(1, -int(-duration // TRACE_CELL_S))
    bins = int(SPECTRUM_HZ / hz_per_bin) // SPECTRUM_ROWS * SPECTRUM_ROWS
    padded = numpy.zeros((cells * step, bins), numpy.uint8)
    padded[:min(len(power), cells * step)] = power[:cells * step, :bins]
    return padded.reshape(cells, step, SPECTRUM_ROWS, -1).max(axis=1).mean(axis=2).T[::-1]


def display_range(image):
    import numpy
    values = image[image > 0]
    return tuple(map(float, numpy.percentile(values, (35, 99.9)))) if len(values) else (0., 1.)


def strip_pixels(image, reference=None):
    import numpy
    low, high = display_range(image if reference is None else reference)
    return (numpy.clip((image - low) / max(1, high - low), 0, 1) ** 1.3 * 31).astype(numpy.uint8) * 8  # 32 levels keep the files small


def spectrum_palette():
    palette = bytearray()
    for index in range(256):
        (a, low), (b, high) = next(pair for pair in zip(SPECTRUM_RAMP, SPECTRUM_RAMP[1:]) if index <= pair[1][0])
        palette += bytes(round(low[c] + (high[c] - low[c]) * (index - a) / (b - a)) for c in range(3))
    return bytes(palette)


def png(image):
    """An 8-bit palette PNG of spectrum indices."""
    import numpy

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    height, width = image.shape
    rows = numpy.concatenate([numpy.zeros((height, 1), numpy.uint8), image], axis=1).tobytes()
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 3, 0, 0, 0))
            + chunk(b'PLTE', spectrum_palette()) + chunk(b'IDAT', zlib.compress(rows, 9)) + chunk(b'IEND', b''))


def trace_svg(value, *, cls='trace'):
    tx, rx = value.split('|')
    paths = {}
    for rail in (tx, rx):
        start = 0
        while start < len(rail):
            end = start
            while end < len(rail) and rail[end] == rail[start]:
                end += 1
            if rail[start] != '.':
                y, height = TRACE_BARS[rail[start]]
                paths.setdefault(rail[start], []).append(f'M{start} {y}h{end-start}v{height}h-{end-start}z')
            start = end
    return (f'<svg class="{cls}" viewBox="0 0 {len(tx)} 15" width="{len(tx)}" height="15" preserveAspectRatio="none" '
            f'aria-hidden="true" focusable="false"><path class="base" d="M0 7h{len(tx)}v1h-{len(tx)}z"/>'
            + ''.join(f'<path class="{mark}" d="{"".join(d)}"/>' for mark, d in sorted(paths.items())) + '</svg>')


def gaps(entry, manifest=None):
    """Panel-specific limitations, never inferred successful decoding."""
    result = list((manifest or {}).get('render_gaps', []))
    result += [dict(panel='Application content and recording coverage', why=why)
               for why in entry.get('publication_limits', [])]
    if not entry.get('replay') and manifest is None:
        why = ('No attributable continuous recording is retained.'
               if not entry.get('source_recording') else 'Original PCM replay has not been generated yet.')
        result += [{'panel': 'Per-frame breakdown, constellation, timing, decoded bytes and waterfall', 'why': why}]
    if entry['mode'] == 'Voice':
        transcript_gap = ('An unreviewed machine draft is available; recognition errors and contact boundaries have not been checked.'
                          if entry.get('spoken_transcript') else 'No checked spoken transcript or contact boundaries; the retained window can include other callers.')
        result += [{'panel': 'Per-frame breakdown, constellation and decoded bytes',
                    'why': 'Speech has no modem frames or symbol constellation; only measured audio spectrum is applicable.'},
                   {'panel': 'Spoken transcript and contact timing',
                    'why': transcript_gap}]
    elif entry['mode'] == 'PACTOR-1':
        result += [{'panel': 'Constellation', 'why': 'P1 is FSK; measured tone maps, spectra and envelopes replace PSK/QAM decision points.'}]
    elif entry['mode'] == 'VARA':
        result += [{'panel': 'Constellation for base/index MFSK and controls',
                    'why': 'These waveforms expose measured tone maps, spectra and envelopes, not PSK/QAM decision symbols.'}]
    if manifest:
        timing = manifest.get('timing','')
        if ('sender_attribution' not in manifest and any(term in timing.lower() for term in
                ('unassigned','does not identify','does not uniquely','requires the session stream'))):
            result.append(dict(panel='TX/RX attribution', why=timing))
        for source in manifest.get('sources', []):
            if source.get('offset_s') is None:
                result.append({'panel': 'Same packet · different receivers',
                               'why': source['kind']+': '+source.get('alignment', 'Recording cannot be aligned.')})
            elif not entry.get('replay') and source.get('id')!='rx' and not source.get('url'):
                result.append({'panel':'Listening · '+source['kind'],
                               'why':'No reviewed listening asset for this source is pinned in the catalogue. Its measured signal views remain available; listening uses the primary recording.'})
        if not entry.get('replay') and not any(s['kind']=='rig tap' and s.get('offset_s') is not None for s in manifest.get('sources', [])):
            result.append({'panel':'Local TX signal', 'why':'No aligned rig monitor tap is retained in this artifact; receiver audio may be muted during local transmission.'})
        if not entry.get('replay') and len(manifest.get('sources',[]))<2:
            result.append({'panel':'Same packet · different receivers', 'why':'No second bound recording has a completed replay in this artifact.'})
    return list({json.dumps(g, sort_keys=True):g for g in result}.values())


def listening_asset(entry):
    return next((a for a in entry['assets'] if a.get('store') == 'audio'
                 and a['path'].endswith('.mp3')), None)


def manifest_for(entry):
    path = staged(entry)
    if path:
        manifest = json.loads((path/'manifest.json').read_text())
        if not entry.get('replay'):
            asset = listening_asset(entry)
            audio = config.audio_url(asset['path']) if asset else None
            manifest['recording']['url'] = audio
            recording = manifest['recording']
            if recording.get('transmit_mix'):
                if not asset or asset['sha256'] != recording['listening_sha256']:
                    raise ValueError('Matched listening pin changed: ' + entry['id'])
            elif asset:
                recording['listening_sha256'] = asset.get('sha256')
                note='Signal measurements use original lossless PCM. Listening uses an MP3 derivative on the same recording clock; its file hash is separate.'
                if note not in manifest['limits']:
                    manifest['limits'].append(note)
            for source in manifest.get('sources', []):
                source['url'] = audio if source.get('id')=='rx' else None
                source['audio_available'] = bool(source['url'])
                if asset and source.get('id')=='rx':
                    source['file_sha256'] = asset.get('sha256')
        return manifest
    return empty_manifest(entry)


def empty_manifest(entry):
    source = entry.get('source_recording', {})
    asset = listening_asset(entry)
    audio = config.audio_url(asset['path']) if asset else None
    return dict(schema=1, arm=entry['id'], call=entry['peer'], caller=entry['local'], called=entry['peer'],
                protocol=catalogue.protocol_name(entry['mode']),
                started_utc=entry['started_utc'], duration_s=entry.get('duration_s', 0), bw_hz=0,
                clock='Seconds from the recording first sample, separate from the session start.',
                timing='No frame clock has been measured.',
                recording=dict(kind=entry.get('audio_kind', 'rig rx'), url=audio,
                               sha256=source.get('sha256', source.get('source_sha256', 'unavailable'))),
                sources=([dict(id='rx', kind=entry.get('audio_kind', 'rig rx'), url=audio, offset_s=0,
                               alignment='Primary recording', duration_s=entry.get('duration_s', 0))] if audio else []),
                session=dict(dial_hz=entry.get('dial_hz'), centre_hz=entry.get('centre_hz'),
                             band_m=int(entry['band'].split()[0])),
                decoder=dict(source_sha256='unavailable'), comparison=dict(original_summary=entry['label']),
                events='events.json', waterfall=None, limits=[], render_state='unavailable',
                render_gaps=gaps(entry))


def pactor_frame_counts(events):
    """Received observations include controls; mail objects remain separate."""
    sys.path.insert(0,str(ROOT/'tools/logbook_view'))
    from pactor_live import identified
    return dict(received=sum(e.get('direction')=='rx' and identified(e) for e in events),
                transmitted=sum(e.get('direction')=='tx' and
                    (e.get('evidence_type')=='ptt' or identified(e)) for e in events))


def render(entry, manifest, *, replay_base, supplement='', banner=''):
    esc = lambda v: html.escape(str(v), quote=True)
    outcome = catalogue.public_outcome(entry)
    summary=('Mail: ' if catalogue.mail_moved(entry) and entry.get('activity')=='Winlink mail' else '')+outcome
    if entry.get('feature') and entry.get('activity') == 'RadioPost mail':
        summary += ' · ' + entry['feature']
    dial_hz = manifest['session'].get('dial_hz')
    dial = f' · {dial_hz / 1000:.3f} kHz' if dial_hz else ''
    source = staged(entry)
    events = json.loads((source/'events.json').read_text()) if source else []
    has_audio = bool(manifest.get('recording', {}).get('url') or any(s.get('url') for s in manifest.get('sources', [])))
    facts_only = (catalogue.mail_moved(entry) and not has_audio and not events
                  and not manifest.get('waterfall') and not manifest.get('spectrum_strip'))
    heading = f'''<section class="contact-heading"><h1>W9SSJ ↔ {esc(entry['peer'])}</h1>
<p><span id="badge">{esc(entry['mode'])}</span> · {esc(entry['band'])} · <time datetime="{esc(entry['started_utc'])}">{esc(entry['started_utc'])}</time>{dial}</p>
<p>{esc(summary)}</p>{'' if facts_only else banner}</section>'''
    if entry['mode'].startswith('PACTOR') and manifest.get('frame_counts'):
        counts=manifest['frame_counts']
        if counts.get('recording_aligned') is False:
            line=f'Live receiver: {counts["received"]} frames received (including controls)'
        else:
            line=f'{counts["received"]} received frames (including controls)'
        heading=heading.replace('</section>',f'<p>{line}</p></section>')
    transcript = '\n'.join(line['text'] for line in entry.get('session_summary', entry.get('transcript_lines', [])))
    if entry.get('spoken_transcript', {}).get('reviewed') is True:
        clock = ('Recording seconds' if entry['spoken_transcript'].get('clock')=='recording seconds' else 'UTC timestamps')
        timing = esc(entry['spoken_transcript'].get('timing_note',''))
        transcript = '<details id="transcript"><summary>Spoken transcript</summary><p>'+clock+' · '+timing+'</p><pre tabindex="0">'+esc(entry['spoken_transcript']['text'])+'</pre></details>'
    elif transcript:
        title = 'Session summary' if entry.get('session_summary') else 'Session transcript'
        evidence = '<pre tabindex="0">'+esc(transcript)+'</pre>'
        if facts_only:
            transcript = '<section class="panel" id="transcript"><h2>'+title+'</h2>'+evidence+'</section>'
        else:
            transcript = '<details id="transcript"><summary>'+title+'</summary>'+evidence+'</details>'
    else:
        transcript = ''
    columns = ['Start s','End s','Direction','Frame','Result','Evidence','Payload bytes']
    table = '<section id="evidence-tables" tabindex="-1"><h2>Frame data table</h2><a href="/">Return to ledger</a><div class="table-wrap" tabindex="0" role="region" aria-label="All frame timing and decoded evidence"><table role="table"><caption>Times are recording seconds</caption><thead role="rowgroup"><tr role="row">'+''.join(f'<th role="columnheader" scope="col">{v}</th>' for v in columns)+'</tr></thead><tbody role="rowgroup">'
    for event in events:
        cells = [f"{event['t0']:.3f}", f"{event['t1']:.3f}" if event.get('t1') is not None else 'Open',
                 event.get('direction','unknown'), event.get('observation_label', event.get('kind','')),
                 ('no CRC' if event.get('status','').startswith('control pattern matched') else event.get('status',''))
                 + ''.join(' · ' + event[k] for k in ('waveform', 'summary') if event.get(k)),
                 event.get('identity_provenance',event.get('origin','')) + (': '+event['not_identified_reason'] if event.get('not_identified_reason') else ''),
                 ' '.join(p.get('hex','') for p in event.get('payloads',[]))]
        table += '<tr role="row">'+''.join(('<th role="rowheader" scope="row">'+esc(v)+'</th>') if i==3 else f'<td role="cell" data-label="{columns[i]}">'+esc(v)+'</td>' for i,v in enumerate(cells))+'</tr>'
    if manifest.get('clock')=='Original receiver seconds; no retained recording':
        table=table.replace('recording seconds','original receiver seconds; no retained recording')
    table = table+'</tbody></table></div></section>' if events else ''
    unmapped=manifest.get('live_evidence',{}).get('unmapped_decisions',[])
    if unmapped:
        table+='<section><h2>Live decodes not placed on the recording</h2><ul>'
        for record in unmapped:
            table+=f'<li>Peer → us · {esc(record["kind"])} · CRC {esc(record.get("crc_verdict","not reported"))} · log line {record["line"]}: {esc(record["reason"])}</li>'
        table+='</ul></section>'
    values = {'page-title':f"W9SSJ ↔ {entry['peer']} · {entry['mode']}", 'contact-id':entry['id'],
              'replay-base':replay_base, 'public-outcome':outcome,
              'live-received':entry.get('outcome', {}).get('received', 0), 'entry-heading':heading,
              'entry-transcript':transcript, 'entry-supplement':(transcript if facts_only else '')+table+supplement,
              'recording-note': ('While W9SSJ transmits, this is the audio sent to the radio, at a matched level.'
                                 if manifest.get('recording', {}).get('transmit_mix') else ''),
              'audio-description':('Speech and radio noise.' if entry['mode']=='Voice' else 'Modem tones and radio noise.')}
    action = 'Play audio' if has_audio else 'Playback'
    jumps = f'<a href="#transport">{action}</a><a href="#evidence-tables">Data tables</a>'
    text = TEMPLATE.read_text().replace('<!--inspector-links-->', '' if facts_only else jumps)
    if facts_only:
        text = re.sub(r'<!--inspector-start-->.*?<!--inspector-end-->', '', text, flags=re.S)
        text = text.replace('<script type="module" src="/js/examples/viewer.js?v=burst"></script>', '')
    elif not has_audio:
        for section in ('listening-controls', 'audio-player'):
            text = re.sub(r'<!--'+section+r'-start-->.*?<!--'+section+r'-end-->', '', text, flags=re.S)
    for name, value in values.items():
        text = text.replace('<!--'+name+'-->', str(value) if name.startswith('entry-') else esc(value))
    if not transcript:
        text = text.replace(' aria-describedby="transcript"', '').replace('<a href="#transcript">Transcript</a>', '')
    if not events:
        text = text.replace('<a href="#evidence-tables">Data tables</a>', '')
        text = text.replace('<a href="#evidence-tables">Timeline data table</a>', '')
    return text


def vara_logs(entry, source_root, recording):
    for path in (ROOT/'tools/logbook_view', ROOT/'tools', ROOT/'packages/hfmodem'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from vara_live import source_logs

    logs = source_logs(entry, source_root, recording)
    selected = max(logs, key=lambda log: log['text'].count('timing event='), default=None)
    return logs, selected


def vara_witness(entry, manifest, events):
    role = manifest.get('local_role')
    peer = {'caller': 'called', 'called': 'caller'}.get(role)
    local = entry.get('local')
    return (entry['mode'] == 'VARA' and peer is not None and local and local != entry['peer']
            and manifest.get(role) == local and manifest.get(peer) == entry['peer']
            and manifest.get('recording', {}).get('kind') == 'sdr witness'
            and not manifest.get('sender_attribution') and bool(events)
            and all(e.get('direction') == 'observed' for e in events))


def apply_vara_senders(events, manifest, entry, text):
    if not vara_witness(entry, manifest, events):
        return
    sys.path.insert(0, str(ROOT/'tools/logbook_view'))
    from vara_senders import attribute

    summary = attribute(events, text, manifest['bw_hz'], manifest['local_role'], manifest['caller'])
    manifest['sender_attribution'] = summary
    manifest['comparison']['replayed_rx_frames'] = sum(
        e.get('frame_count', 1) for e in events if e.get('frame_type') == 'data'
        and e.get('status') == 'CRC pass' and e['direction'] == 'rx')
    manifest['render_gaps'] = [gap for gap in manifest['render_gaps'] if gap['panel'] != 'TX/RX attribution']
    if all(e['direction'] == 'observed' for e in events):
        manifest['render_gaps'].append(dict(panel='TX/RX attribution', why=summary['alignment']))
    manifest['limits'].append(
        'Witness sender evidence uses VARA controls and the original session log. ' + summary['alignment'])


def apply_pactor_senders(events, manifest, entry, text='', log_sha256=None):
    """Refresh senders after TX and live evidence have both been assembled."""
    if not entry['mode'].startswith('PACTOR'):
        return None
    sys.path.insert(0, str(ROOT/'tools/logbook_view'))
    from pactor_senders import attribute
    from pactor_live import identified
    if not any(e.get('direction') == 'observed' and identified(e) for e in events):
        return None
    # A relocated capture has a different path from the original TX records.
    # Once the live log is bound to its sample clock, use that log's exact
    # original stream name and offset, never a basename or wall-clock guess.
    binding = manifest.get('live_evidence', {})
    shift = binding.get('clock_offset_s')
    if text and log_sha256 != binding.get('sha256'):
        text = ''  # Another log's timestamps do not inherit this clock binding.
    names = set(re.findall(r'session stream: (\S+)', text))
    if not names and text:
        from hfmodem.core.tx_events import read_line
        names = {r['recording'] for line in text.splitlines()
                 if (r := read_line(line)) and r.get('event') == 'completed'
                 and r.get('protocol', '').startswith('PACTOR') and r.get('recording')}
    if (not manifest.get('local_keyed_intervals') and text and shift is not None and len(names) == 1
            and log_sha256 == binding.get('sha256')):
        from tx_timing import intervals
        known = {e['id'] for e in events}
        for tx in intervals(text, next(iter(names)), 'rig rx', manifest['duration_s'] - shift, 'PACTOR'):
            tx.update(t0=max(0, tx['t0'] + shift), t1=min(manifest['duration_s'], tx['t1'] + shift),
                      identity_provenance='live log', crc_verdict='not reported')
            if tx['t1'] > tx['t0'] and tx['id'] not in known:
                events.append(tx)
                known.add(tx['id'])
        events.sort(key=lambda e: (e['t0'], e['id']))
    summary = attribute(events, manifest, text, log_sha256=log_sha256)
    if summary:
        previous = manifest.get('pactor_sender_attribution', {})
        # Repeated refreshes retain the audit totals and do not change bytes.
        for field in ('attributed_tx', 'attributed_rx'):
            summary[field] += previous.get(field, 0)
        manifest['pactor_sender_attribution'] = summary
        manifest['frame_counts'] = pactor_frame_counts(events)
        if 'render_counts' in manifest:
            manifest['render_counts']['events'] = len(events)
        if 'identity_counts' in manifest:
            manifest['identity_counts'] = {name: sum(e.get('identity_provenance') == name for e in events)
                                           for name in ('live log', 'replay', 'not identified')}
        manifest['comparison']['replayed_rx_frames'] = sum(
            e.get('frame_count', 1) for e in events if e.get('frame_type') == 'data'
            and e.get('status', '').startswith('CRC pass') and e['direction'] == 'rx'
            and e.get('identity_provenance') != 'live log')
        old = manifest['timing']
        manifest['timing'] = summary['basis']
        manifest['limits'] = [summary['basis'] if line == old else line for line in manifest['limits']]
        manifest['render_gaps'] = [g for g in manifest['render_gaps'] if g['panel'] != 'TX/RX attribution']
    return summary


def apply_contact_senders(events, manifest, entry, text='', log_sha256=None):
    """Apply the same two-party rule to every supported contact protocol."""
    sys.path.insert(0, str(ROOT/'tools/logbook_view'))
    from two_party_senders import attribute
    if text and log_sha256 != entry.get('transcript_sha256'):
        text, log_sha256 = '', None
    protocol = catalogue.link_protocol(entry['mode'])
    if not manifest.get('local_role') and entry.get('local') and entry.get('peer'):
        for role, other in (('caller', 'called'), ('called', 'caller')):
            if manifest.get(role) == entry['local'] and manifest.get(other) == entry['peer']:
                manifest['local_role'] = role
                break
    if protocol not in ('PACTOR', 'VARA', 'ARDOP', 'Data2G', 'Mercury', 'Aether HF') or manifest.get('local_role') not in ('caller', 'called'):
        return None
    # Without an aligned schedule, retain only joins actually supported by the
    # pinned original log. Missing keying is never evidence of peer silence.
    if (protocol == 'VARA' and text and log_sha256 == entry.get('transcript_sha256')
            and not manifest.get('local_keyed_intervals')
            and not any(e.get('evidence_type') == 'ptt' for e in events)):
        from vara_senders import attribute as attribute_vara
        fallback = attribute_vara(events, text, manifest['bw_hz'], manifest['local_role'], manifest['caller'])
        manifest['live_sender_fallback'] = dict(fallback, log_sha256=log_sha256)
    if protocol == 'PACTOR':
        from pactor_senders import attribute as attribute_pactor
        summary = attribute_pactor(events, manifest, text, log_sha256=log_sha256)
    else:
        summary = attribute(events, manifest, protocol)
    if summary is None and events:
        from two_party_senders import decoded
        unresolved = [e for e in events if e.get('direction') == 'observed' and decoded(e, protocol)]
        reason = ('No recording-clock PTT/TX schedule is retained. '
                  + ('Pinned live sent/received records are used where they establish the sender.' if text else
                     'The original live log is not available in the selected evidence map.'))
        if text and manifest.get('live_sender_fallback', {}).get('alignment'):
            reason += ' ' + manifest['live_sender_fallback']['alignment']
        manifest['two_party_attribution'] = dict(aligned=False, missing_keyed_intervals=True,
            live_log_available=bool(text), unresolved=len(unresolved), basis=reason)
        for event in unresolved:
            event['attribution'] = 'Decoded ' + protocol + ' frame; sender evidence unavailable. ' + reason
        manifest['render_gaps'] = [g for g in manifest.get('render_gaps', []) if g['panel'] != 'TX/RX attribution']
        if unresolved:
            manifest['render_gaps'].append(dict(panel='TX/RX attribution', why=reason))
    if summary:
        # Summary totals describe the current artifact, making refresh idempotent.
        summary['attributed_tx'] = sum(e.get('direction') == 'tx' and e.get('sender_evidence', {}).get('host_precision_s') is not None for e in events)
        summary['attributed_rx'] = sum(e.get('direction') == 'rx' and e.get('sender_evidence', {}).get('host_precision_s') is not None for e in events)
        manifest['two_party_attribution'] = summary
        old = manifest.get('timing')
        manifest['timing'] = summary['basis']
        manifest['limits'] = [summary['basis'] if line == old else line for line in manifest.get('limits', [])]
        manifest['render_gaps'] = [g for g in manifest.get('render_gaps', []) if g['panel'] != 'TX/RX attribution']
        if summary['unresolved']:
            manifest['render_gaps'].append(dict(panel='TX/RX attribution', why=
                'Decoded observations with uncertain clock boundaries or conflicting original sender evidence remain observed.'))
        if protocol == 'PACTOR':
            manifest['frame_counts'] = pactor_frame_counts(events)
        manifest.setdefault('comparison', {})['replayed_rx_frames'] = sum(
            e.get('frame_count', 1) for e in events if e.get('frame_type') == 'data'
            and e.get('status', '').startswith('CRC pass') and e.get('direction') == 'rx'
            and e.get('identity_provenance') != 'live log')
    return summary


def apply_capture_senders(events, manifest, entry, source_root):
    """Attribute rig-receive frames from the capture's submitted-transmit lane."""
    if (entry['mode'] not in ('ARDOP', 'ARDOP Burst', 'Data2G', 'Mercury', 'Aether HF', 'PACTOR-1', 'PACTOR-3', 'PACTOR-4') or manifest.get('sender_attribution')
            or manifest.get('recording', {}).get('kind') != 'rig rx'
            or not any(e.get('direction') == 'observed' for e in events)):
        return None
    sys.path.insert(0, str(ROOT/'tools/logbook_view'))
    import capture_senders

    transcript = resolve_evidence(entry['evidence'][0], source_root)
    if not transcript.is_file():
        return None
    text = re.sub(r'\x1b\[[0-9;]*m', '', transcript.read_text(errors='replace'))
    directory = capture_senders.capture_directory(text, source_root)
    if directory is None:
        return None
    rec_path = directory/'recording.json'
    rec = json.loads(rec_path.read_text())
    summary = capture_senders.attribute(events, manifest, rec_path, rec, directory,
                                        entry.get('source_recording', {}).get('path'), text)
    if not summary or not summary['aligned']:
        return summary
    manifest['sender_attribution'] = summary
    if manifest['protocol'] in ('ARDOP', 'Data2G', 'Mercury', 'Aether HF'):
        manifest['comparison']['replayed_rx_frames'] = sum(
            e.get('frame_type') == 'data' and e.get('status', '').startswith('CRC pass') and e['direction'] == 'rx'
            for e in events)
    else:
        manifest['frame_counts'] = pactor_frame_counts(events)
    manifest['render_counts']['events'] = len(events)
    manifest['timing'] = ('Frame senders come from the capture\'s own submitted transmit audio on the receive '
                          'clock; frames the two records do not settle stay observed.')
    remaining = summary['unresolved']
    manifest['render_gaps'] = [g for g in manifest['render_gaps'] if g['panel'] != 'TX/RX attribution']
    if remaining == len(events):
        manifest['render_gaps'].append(dict(panel='TX/RX attribution', why=manifest['timing']))
    return summary


def apply_live_evidence(events, manifest, entry, live):
    if live is not None:
        if entry['mode'].startswith('PACTOR'):
            from pactor_live import annotate
        else:
            from vara_live import annotate
        replay_facts={e['id']:{k:e[k] for k in ('kind','status','frame_type','level','bandwidth_hz','origin') if k in e} for e in events}
        manifest['live_evidence'] = annotate(events, live['text'], live['recording'],
            live['kind'], manifest['bw_hz'], session_id=entry['session_id'], duration=manifest['duration_s'], clock_binding=live.get('clock_binding'),
            **({'log_sha256':live.get('sha256')} if entry['mode'].startswith('PACTOR') else {}))
        for event in events:
            if event['identity_provenance']=='not identified' and not entry['mode'].startswith('PACTOR'):
                # A failed level/type hypothesis is inspectable replay evidence,
                # not the primary identity of this observation.
                event['replay_evidence']=replay_facts[event['id']]
                event.update(frame_type='observation',level=None,bandwidth_hz=None)
        manifest['live_evidence']['sources'] = live['sources']
        manifest['identity_counts'] = {name:sum(e['identity_provenance']==name for e in events)
                                       for name in ('live log','replay','not identified')}
        if manifest['live_evidence']['clock_offset_s'] is not None:
            old_timing=manifest['timing']
            manifest['timing']=manifest['live_evidence']['alignment']
            manifest['limits']=[manifest['timing'] if line==old_timing else line for line in manifest['limits']]
        limit='Frame identity uses aligned original session records first; replay fills uncovered bursts. Live transmit records do not establish a peer CRC verdict. Replay bytes and symbols retain separate evidence.'
        if limit not in manifest['limits']:
            manifest['limits'].append(limit)
        if entry['mode'].startswith('PACTOR'):
            note='Local transmit marks are logged keying intervals; the receive recording can be muted during them.'
            if note not in manifest['limits']:
                manifest['limits'].append(note)
            apply_pactor_senders(events, manifest, entry, live['text'], live.get('sha256'))


def bundle(raw, target, entry, *, clock_binding=None, live=None):
    """Convert the offline builder's binary tiles to the example JSON transport."""
    manifest = json.loads((raw/'manifest.json').read_text())
    target.mkdir(parents=True, exist_ok=True)
    data = target/'data'
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(exist_ok=True)
    for path in raw.glob('symbols-*.json'):
        shutil.copyfile(path, data/path.name)
    for tile in (manifest.get('waterfall') or {}).get('tiles', []):
        old = tile['file']
        tile['file'] = Path(old).with_suffix('.json').name
        dump(data/tile['file'], dict(raster_base64=base64.b64encode((raw/old).read_bytes()).decode()))
    # Match the original PCM clock with its already pinned listening derivative.
    asset = listening_asset(entry)
    audio = config.audio_url(asset['path']) if asset else None
    if entry.get('replay') and entry['mode']=='VARA':
        asset = next(a for a in entry['assets'] if Path(a['path']).name==Path(entry['source_recording']['path']).name)
        audio = './audio/'+Path(asset['path']).name
    manifest['recording']['url'] = audio
    for source in manifest['sources']:
        source['url'] = audio if source.get('id')=='rx' else None
        source['audio_available'] = bool(source['url'])
        source.pop('recording', None)
        source.pop('segments', None)
    manifest['recording'].pop('source_window', None)
    manifest['recording'].pop('segments', None)
    manifest['decoder'] = {k:v for k,v in manifest['decoder'].items() if k in ('commit','source_sha256')}
    manifest['render_state'] = 'decoded' if entry['mode']!='Voice' else 'measured audio'
    if clock_binding:
        manifest['clock_binding'] = clock_binding
    manifest['comparison']['original_summary'] = entry['label']
    manifest['render_gaps'] = []
    events = json.loads((raw/'events.json').read_text())
    apply_live_evidence(events,manifest,entry,live)
    if live is not None:
        apply_vara_senders(events, manifest, entry, live['text'])
    apply_contact_senders(events, manifest, entry, live['text'] if live else '', live.get('sha256') if live else None)
    if entry['mode'].startswith('PACTOR'):
        manifest['frame_counts'] = pactor_frame_counts(events)
    manifest['render_counts'] = dict(events=len(events), constellations=sum(bool(e.get('symbols')) for e in events),
                                     decoded_bytes=sum(bool(e.get('payloads')) for e in events))
    if entry['mode']!='Voice':
        if events and 'sender_attribution' not in manifest and all(e.get('direction')=='observed' for e in events):
            manifest['render_gaps'].append(dict(panel='TX/RX attribution', why=manifest['timing']))
        if not events:
            manifest['render_gaps'].append(dict(panel='Per-frame breakdown and timing', why='The replay decoder acquired no frames from this recording. The measured waterfall remains available.'))
        if not any(e.get('payloads') for e in events):
            manifest['render_gaps'].append(dict(panel='Decoded bytes', why='No packet payload bytes were recovered from this recording. Original application log evidence is separate.'))
        if not any(e.get('symbols') for e in events) and entry['mode']!='PACTOR-1':
            manifest['render_gaps'].append(dict(panel='Constellation', why='No unsliced PSK/QAM decision symbols were acquired; measured signal views remain available.'))
    dump(target/'events.json', events)
    dump(target/'manifest.json', manifest)
    compact(target)


def source_path(entry, source_root):
    record = entry.get('source_recording', {})
    value = record.get('path')
    if not value:
        return None
    path = resolve_evidence(value, source_root) if value.startswith("data/evidence/") else Path(value)
    if path.is_absolute():
        return path if path.is_file() else None
    bases = [source_root, source_root/'captures', source_root/'operator-data'/'captures']
    if record.get('store')=='station-captures':
        bases.append(Path.home()/'radio/captures')
    for base in bases:
        if (base/path).is_file():
            return base/path
    return None


def refresh_pactor_live(entry, source_root, target):
    """Rebind existing measurements to original RX decisions without rehearing PCM."""
    sys.path.insert(0, str(ROOT/'tools/logbook_view'))
    from pactor_live import prepare, source_logs, unrecorded
    manifest = json.loads((target/'manifest.json').read_text())
    path = source_path(entry, source_root)
    events = json.loads((target/'events.json').read_text())
    if path is None or not manifest.get('waterfall'):
        events, live = unrecorded(source_logs(entry, source_root, path), entry['session_id'])
        manifest.update(live_evidence=live, clock='Original receiver seconds; no retained recording',
                        duration_s=max((e['t1'] for e in events), default=0))
    else:
        path = recording_clock(path)
        live = prepare(entry, source_root, path, entry.get('audio_kind', 'rig rx'))
        apply_live_evidence(events, manifest, entry, live)
    manifest['frame_counts'] = pactor_frame_counts(events)
    manifest['frame_counts']['recording_aligned'] = bool(manifest.get('waterfall'))
    manifest['render_counts'] = dict(events=len(events), constellations=sum(bool(e.get('symbols')) for e in events),
                                    decoded_bytes=sum(bool(e.get('payloads')) for e in events))
    dump(target/'events.json', events)
    dump(target/'manifest.json', manifest)


def vara_bandwidth(text):
    matches = re.findall(r'(?:^|[\s,(])BW\s*=?\s*(500|2300|2750)\b', text, re.I)
    matches += re.findall(r'(?:--bw|bandwidth(?:_hz)?)\s*[=: ]\s*(500|2300|2750)\b', text)
    values = set(map(int,matches))
    if len(values)!=1:
        raise ValueError('VARA bandwidth is missing or ambiguous in the bound transcript.')
    return values.pop()


def recording_clock(path):
    """Use a logical source clock only when it names exactly the pinned segment."""
    from hfhost import recordings
    logical = recordings.base(path)
    side = recordings.metadata(logical)
    if (logical!=path and side and recordings.sample_offset(path)==0
            and len(side['segments'])==1
            and Path(side['segments'][0]).name==side['segments'][0]
            and Path(side['segments'][0]).with_suffix('.wav').name==path.with_suffix('.wav').name):
        return logical
    return path


def other_recordings(path, transcript, source_root):
    """Reuse the logbook's discovery/validation for this transcript's witnesses and tap."""
    import audio
    from hfhost import recordings
    found=audio.named(transcript.read_text(errors='replace')) if transcript else []
    taps=[path.parent/'tap.wav']+([transcript.parent/'tap.wav'] if transcript else [])
    identity=path.parent/'capture-identity.json'
    if identity.is_file():
        native=json.loads(identity.read_text()).get('roots',{}).get('native',{}).get('path')
        if native and Path(native).is_relative_to(source_root):
            taps.append(Path(native)/'tap.wav')
    found += [('rig tap',str(p)) for p in taps]
    seen={recordings.base(path).with_suffix('')};result=[]
    for kind,value in found:
        if kind not in ('rig tap','sdr witness'):
            continue
        named=Path(value)
        if not named.is_absolute():
            named=source_root/named
        if not named.resolve().is_relative_to(source_root.resolve()):
            continue
        candidate=audio.on_disk(named)
        if candidate is None or not candidate.resolve().is_relative_to(source_root.resolve()):
            continue
        key=recordings.base(candidate).with_suffix('')
        if key in seen:
            continue
        seen.add(key);result.append((kind,candidate))
    return result


def measured_audio(entry, path, target, *, reason=None):
    """The shared waterfall builder is the closest view without a demodulator."""
    import vara_view
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        samples, rate = vara_view.load_audio(path)
        manifest = empty_manifest(entry)
        manifest['duration_s'] = len(samples)/vara_view.FS
        for source in manifest['sources']:
            source['duration_s'] = manifest['duration_s']
        manifest.update(waterfall=vara_view.waterfall(samples, raw), render_gaps=[],
                        decoder=dict(source_sha256=vara_view.source_fingerprint()[0]))
        manifest['recording']['source_rate'] = rate
        dump(raw/'manifest.json', manifest)
        dump(raw/'events.json', [])
        bundle(raw, target, entry)
    if reason:
        manifest=json.loads((target/'manifest.json').read_text())
        manifest['render_state']='partial'
        manifest['render_gaps']=[dict(panel='Per-frame breakdown, constellation, timing and decoded bytes',why=reason)]
        dump(target/'manifest.json',manifest)



def reviewed_vara_clock(entry, text, path):
    """Reuse a reviewed example's clock only for its exact pinned PCM asset.

    The earlier artifact retains individual original PTT IDs and its measured
    source offset. Match those IDs to the current original log, not filenames
    or contact start UTC. A changed schedule invalidates the clock binding.
    """
    import vara_timing
    from statistics import median
    base=ROOT/'site/examples'/entry['replay']
    manifest=json.loads((base/'manifest.json').read_text())
    source=next((s for s in manifest['sources'] if s.get('url')=='./audio/'+path.name),None)
    if not source or source.get('offset_s') is None:
        return None
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=source.get('file_sha256',source['sha256']):
        raise ValueError('Reviewed clock PCM binding changed')
    captures=vara_timing.RECORDING.findall(text)
    if len(captures)!=1:return None
    native,_=vara_timing.intervals(text,captures[0],'rig rx',3600)
    native={r['id']:r for r in native}
    old=json.loads((base/'events.json').read_text())
    points={r['id']:r for e in old for r in [e]+e.get('observations',[])
            if r.get('origin')=='original session timing' and r['id'] in native}
    offsets=[r['t0']-native[key]['t0']+source['offset_s'] for key,r in points.items()]
    if len(offsets)<3 or max(offsets)-min(offsets)>.001:return None
    return dict(offset_s=median(offsets),basis=f'Reviewed recording alignment retained for identical PCM; {len(offsets)} original PTT IDs agree within 1 ms. '+manifest['timing'],
                manifest_sha256=hashlib.sha256((base/'manifest.json').read_bytes()).hexdigest())


def build_one(entry, source_root, output):
    """Use the very same decoder/timing/signal builder as the recorded examples."""
    sys.path.insert(0, str(ROOT/'tools/logbook_view'))
    import vara_view
    if entry.get('replay') and entry['mode']=='VARA':
        asset = entry['assets'][0]
        prior=json.loads((ROOT/'site/examples'/entry['replay']/'manifest.json').read_text())
        entry=dict(entry,**{k:prior['session'].get(k) for k in ('dial_hz','centre_hz')})
        path = ROOT/asset['path']
        entry = dict(entry, source_recording=dict(path=str(path),sha256=asset['sha256']),
                     audio_kind=next(s['kind'] for s in prior['sources'] if s.get('url')=='./audio/'+path.name))
    path = source_path(entry, source_root)
    target = output/entry['id']
    if path is None:
        manifest = empty_manifest(entry)
        if entry['mode']=='VARA' or entry['mode'].startswith('PACTOR'):
            if entry['mode'].startswith('PACTOR'):
                from pactor_live import source_logs
            else:
                from vara_live import source_logs
            logs=source_logs(entry,source_root)
            manifest['live_evidence']=dict(session_id=entry['session_id'],missing=not bool(logs),
                sources=[{k:l[k] for k in ('sha256','bytes')} for l in logs],
                alignment='No retained recording to align live frame decisions.')
        manifest['render_gaps'] = [{'panel':'Per-frame breakdown, constellation, timing, decoded bytes and waterfall',
                                    'why':'No attributable original PCM recording is available in the retained source tree.'}]
        target.mkdir(parents=True, exist_ok=True)
        events=[]
        if entry['mode'].startswith('PACTOR'):
            from pactor_live import unrecorded
            events,manifest['live_evidence']=unrecorded(logs,entry['session_id'])
            manifest['clock']='Original receiver seconds; no retained recording'
            manifest['duration_s']=max((e['t1'] for e in events),default=0)
            manifest['frame_counts']=pactor_frame_counts(events)
            manifest['frame_counts']['recording_aligned']=False
            manifest['render_counts']=dict(events=len(events),constellations=0,decoded_bytes=0)
        dump(target/'events.json', events)
        dump(target/'manifest.json', manifest)
        return
    record = entry['source_recording']
    expected = record.get('sha256', record.get('source_sha256'))
    if expected and hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('Selected original PCM changed: '+entry['id'])
    transcript = next((resolve_evidence(p, source_root) for p in entry.get('evidence', []) if p.endswith('.log') and (resolve_evidence(p, source_root)).is_file()), None)
    if transcript and entry.get('transcript_sha256') and hashlib.sha256(transcript.read_bytes()).hexdigest()!=entry['transcript_sha256']:
        raise ValueError('Selected original transcript changed: '+entry['id'])
    if transcript is None:
        # Older evidence references have line suffixes.
        transcript = next((resolve_evidence(p.split('.log')[0]+'.log', source_root)
                           for p in entry.get('evidence', []) if '.log' in p and
                           (resolve_evidence(p.split('.log')[0]+'.log', source_root)).is_file()), None)
    if entry['mode']=='Voice':
        measured_audio(entry,path,target)
        return
    protocol = catalogue.link_protocol(entry['mode']).split()[0].lower()
    decode_path = recording_clock(path)
    kind = 'sdr witness' if entry.get('audio_kind')=='remote witness' else entry.get('audio_kind','rig rx')
    text = transcript.read_text(errors='replace') if transcript else ''
    try:
        # A chat session's own contact event states the bandwidth its transcript omits.
        bw = (entry['bandwidth_hz'] if entry.get('chat_exchange') and not re.search(r'\bBW', text)
              else vara_bandwidth(text)) if protocol=='vara' else None
    except ValueError as error:
        measured_audio(entry,path,target,reason=str(error))
        return
    item = dict(id=entry['id'], protocol=protocol, call=entry['peer'], started_utc=entry['started_utc'],
                local_role=entry.get('local_role', 'caller'), audio=[dict(kind=kind, url='/file/'+str(decode_path))], transcript='/file/'+str(transcript) if transcript else None,
                bw_hz=bw if protocol=='vara' else 2400 if protocol=='pactor' else entry.get('bandwidth_hz', 2300 if protocol in ('data2g','mercury','aether') else 2000),
                dial_hz=entry.get('dial_hz'), centre_hz=entry.get('centre_hz'), band_m=int(entry['band'].split()[0]),
                reached=['connect'], mail=entry['outcome'], summary=entry['label'])
    if protocol=='vara' and entry.get('replay'):
        binding=reviewed_vara_clock(entry,text,path)
        if binding:
            item['timing_clock_binding']=binding
    others=other_recordings(path,transcript,source_root)
    item['audio'] += [dict(kind=kind,url='/file/'+str(candidate)) for kind,candidate in others]
    allowed={decode_path,transcript,*(candidate for kind,candidate in others)}
    class Book:
        station = {'call':entry['local']}
        def served_path(self, value):
            chosen = Path(value)
            return chosen if chosen in allowed else None
    raw = vara_view.build(Book(), item, output/('.raw-clock' if decode_path!=path else '.raw'),recording=item['audio'][0]['url'])
    live = None
    if protocol=='vara':
        logs, selected_log = vara_logs(entry, source_root, path)
        live = dict(text=selected_log['text'] if selected_log else '', recording=decode_path, kind=kind,
                    sources=[{k:log[k] for k in ('sha256','bytes')} for log in logs])
        if entry.get('replay'):
            live['clock_binding']=reviewed_vara_clock(entry,live['text'],path)
    if protocol=='pactor':
        from pactor_live import prepare
        live=prepare(entry,source_root,path,kind)
        live['recording']=decode_path
    bundle(raw, target, entry, clock_binding='single segment at source sample zero' if decode_path!=path else None, live=live)
    manifest=json.loads((target/'manifest.json').read_text());manifest['bound_source_count']=len(item['audio']);dump(target/'manifest.json',manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--catalogue', type=Path, help='Read-only curation snapshot; never updates the catalogue')
    parser.add_argument('--output', type=Path, default=cache_root())
    parser.add_argument('--entry', action='append')
    parser.add_argument('--mode', choices=('VARA','PACTOR-1','PACTOR-3','PACTOR-4','ARDOP','ARDOP Burst','Data2G','Mercury','Aether HF','Voice'))
    parser.add_argument('--site-output', type=Path, help='Refresh the preview after representatives and each ten entries')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--compact', action='store_true', help='Losslessly compress staged measurements; requires --overwrite')
    parser.add_argument('--refresh-pactor-live', action='store_true', help='Refresh original RX decisions in existing staged PACTOR evidence without decoding PCM; requires --overwrite')
    args = parser.parse_args()
    if args.catalogue and args.site_output:
        parser.error('--catalogue exports require a separate site build against the same snapshot; omit --site-output')
    if args.catalogue:
        catalogue.CATALOGUE=args.catalogue.resolve()
    entries = [e for e in catalogue.load()['entries'] if catalogue.reviewed(e) and (not e.get('replay') or e['mode']=='VARA')
               and (not args.mode or e['mode']==args.mode) and (not args.entry or e['id'] in args.entry)]
    if args.refresh_pactor_live:
        if not args.overwrite:
            parser.error('--refresh-pactor-live requires --overwrite')
        for entry in entries:
            target = args.output/entry['id']
            if entry['mode'].startswith('PACTOR') and (target/'manifest.json').is_file():
                refresh_pactor_live(entry, args.source_root, target)
        return
    if args.compact:
        if not args.overwrite:
            parser.error('--compact requires --overwrite')
        for entry in entries:
            path=args.output/entry['id']
            if (path/'manifest.json').is_file():
                compact(path)
        if args.site_output:
            subprocess.run([sys.executable,str(Path(__file__).with_name('build.py')),
                            '--output',str(args.site_output)],check=True)
        return
    # A representative per mode first, then increasing recording length.
    entries.sort(key=lambda e:(e.get('duration_s', 0), e['id']))
    first = {e['mode']:next((r for r in entries if r['mode']==e['mode'] and source_path(r,args.source_root)), e) for e in entries}
    entries.sort(key=lambda e:(e is not first[e['mode']], e.get('duration_s', 0)))
    completed = 0
    for entry in entries:
        if (args.output/entry['id']/'manifest.json').is_file() and not args.overwrite:
            continue
        if args.worker:
            try:
                build_one(entry, args.source_root, args.output)
            except Exception as error:
                manifest = empty_manifest(entry)
                manifest['render_state'] = 'failed'
                reason = re.sub(r'/(?:Users|private|tmp)/[^\s\'\"]+', '[source path]', str(error))
                manifest['render_gaps'] = [dict(panel='Per-frame breakdown, constellation, timing, decoded bytes and waterfall',
                                               why=f'Replay failed: {type(error).__name__}: {reason}')]
                target=args.output/entry['id'];target.mkdir(parents=True,exist_ok=True)
                dump(target/'events.json',[]);dump(target/'manifest.json',manifest)
                raise
        else:
            command = [sys.executable, __file__, '--worker', '--source-root', str(args.source_root),
                       '--output', str(args.output), '--entry', entry['id'], '--overwrite']
            if args.catalogue:
                command += ['--catalogue',str(catalogue.CATALOGUE)]
            try:
                subprocess.run(command, check=True, timeout=1800)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                print(f"FAILED {entry['id']}: {error}", flush=True)
                if (args.output/entry['id']/'manifest.json').is_file() and not isinstance(error,subprocess.TimeoutExpired):
                    continue  # The worker retained its precise, sanitized failure reason.
                manifest = empty_manifest(entry)
                manifest['render_state'] = 'failed'
                why = ('Replay exceeded the 30 minute worker timeout.' if isinstance(error,subprocess.TimeoutExpired)
                       else f'Replay worker exited with status {error.returncode}; no completed artifact was published.')
                manifest['render_gaps'] = [dict(panel='Per-frame breakdown, constellation, timing, decoded bytes and waterfall', why=why)]
                target=args.output/entry['id'];target.mkdir(parents=True,exist_ok=True)
                dump(target/'events.json',[]);dump(target/'manifest.json',manifest)
                continue
        print('DONE '+entry['id'], flush=True)
        completed += 1
        if args.site_output and (completed==len(first) or completed%10==0):
            subprocess.run([sys.executable,str(Path(__file__).with_name('build.py')),
                            '--output',str(args.site_output)],check=True)
    if args.site_output:
        subprocess.run([sys.executable,str(Path(__file__).with_name('build.py')),
                        '--output',str(args.site_output)],check=True)


if __name__=='__main__':
    main()
