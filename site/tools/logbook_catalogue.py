# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Reviewed station contacts. Private curation facts never serialize wholesale."""
import hashlib
import json
from pathlib import Path
import re
import logbook_config as config
import logbook_evidence

ROOT = Path(__file__).resolve().parents[2]
CATALOGUE = Path(__file__).with_name('logbook-catalogue.json')


def received_chat_text(text):
    """Application text, including station reports and embedded message bodies.

    Control tags, a heard-list response and a file offer are not chat text.
    Keep the original text in the private source; select only the body of a
    message for publication, without its addressing and subject envelope.
    """
    message = re.search(r'<MSG:([^>]+)>', text, re.S)
    if message:
        return message[1].strip()
    if re.search(r'<(?:BL:|SF:|QSYF>)| / (?:BEACON|CQ) / ', text):
        return ''
    plain = re.sub(r'<[^>]*>|&[^&]*&', '', text).strip()
    if not plain:
        return ''
    return text.strip()


def reviewed(entry):
    """Check the curation record before looking for publishable outcomes."""
    chat = entry.get('activity') == 'VARA chat'
    if chat:
        exchange = entry.get('chat_exchange', {})
        if (entry.get('mode') != 'VARA'
                or not re.fullmatch(r'[A-Z0-9/-]+', entry.get('peer') or '')
                or re.split(r'[-/]', entry.get('peer', ''))[0] == entry.get('local')
                or exchange.get('source') not in ('kestrel-session', 'varac-log')
                or exchange.get('completed') is not True):
            return False
        def evidenced(line):
            return (isinstance(line, dict)
                    and isinstance(line.get('text'), str) and line['text'].strip()
                    and isinstance(line.get('evidence'), list) and line['evidence']
                    and all(isinstance(ref, str) and ref.strip() for ref in line['evidence']))
        received = exchange.get('rx')
        if (not isinstance(received, list) or not received
                or not all(evidenced(line) and line.get('decoded') is True
                           and received_chat_text(line['text']) for line in received)):
            return False
        # Our own text is known locally. Peer ARQ receipts establish delivery;
        # decoding our transmitted waveform is neither needed nor implied.
        transmitted = exchange.get('tx', [])
        receipt = (isinstance(transmitted, list) and bool(transmitted)
                   and all(evidenced(line) and line.get('acknowledged') is True
                           and isinstance(line.get('ack_evidence'), list) and line['ack_evidence']
                           and all(isinstance(ref, str) and ref.strip() for ref in line['ack_evidence'])
                           for line in transmitted))
        close = exchange.get('close', {})
        close_receipt = (close.get('acknowledged') is True
                         and entry.get('outcome', {}).get('close') is True
                         and isinstance(close.get('evidence'), list) and bool(close['evidence'])
                         and all(isinstance(ref, str) and ref.strip() for ref in close['evidence']))
        if not (receipt or close_receipt):
            return False
    if entry.get('mode') == 'Voice':
        proof = entry.get('tx_audio', {})
        evidence = proof.get('evidence')
        if (proof.get('entirely_synthesized') is not True
                or not isinstance(evidence, list) or not evidence
                or not all(isinstance(item, str) and item.strip() for item in evidence)):
            return False
    outcome = entry.get('outcome', {})
    return (entry.get('decision') == 'admit' and outcome.get('complete') is True
            and outcome.get('synthetic') is False and bool(entry.get('evidence')))


def mail_moved(entry):
    return any(entry.get('outcome', {}).get(key, 0) > 0
               for key in ('sent', 'received', 'delivered'))


def admissible(entry, *, recording_evidence=None):
    return reviewed(entry) and (mail_moved(entry)
                                or logbook_evidence.peer_answered(entry, recording_evidence))


def asset_path(asset):
    if asset.get('store') == 'audio':
        root = config.audio_directory()
        if root is None:
            # A production build needs only the pinned manifest, not remote audio.
            return None
    else:
        root = ROOT
    root = root.resolve()
    path = (root / asset['path']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Asset escapes its store')
    # Private payload staging is optional, just like the external audio store.
    # Keep the catalogue's byte/hash pins when it is absent; verify any file
    # that is present. Missing files in the shipped tree remain errors.
    if path.is_relative_to(ROOT.resolve() / '_site-media') and not path.exists():
        return None
    return path


BANDS = [(160, 1800000, 2000000), (80, 3500000, 4000000), (60, 5250000, 5450000), (40, 7000000, 7300000),
         (30, 10100000, 10150000), (20, 14000000, 14350000), (17, 18068000, 18168000),
         (15, 21000000, 21450000), (12, 24890000, 24990000), (10, 28000000, 29700000)]


def band_of(dial_hz):
    return next((f'{m} m' for m, lo, hi in BANDS if lo <= dial_hz <= hi), None)


def chronological(entries):
    return sorted(sorted(entries, key=lambda e: e['id']),
                  key=lambda e: e['started_utc'], reverse=True)


def validate(data, *, verify_assets=True):
    entries = data['entries']
    for key in ('id', 'session_id'):
        if len({e[key] for e in entries}) != len(entries):
            raise ValueError(f'Duplicate contact {key}')
    for e in entries:
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]+', e['id']):
            raise ValueError('Invalid stable contact ID')
        if e['local'] != 'W9SSJ' or not re.fullmatch(r'[A-Z0-9/-]+', e['peer']):
            raise ValueError('Invalid station identity')
        if e.get('dial_hz') and e['band'] != band_of(e['dial_hz']):
            raise ValueError(f"Band does not match dial frequency: {e['id']}")
        if e['decision'] not in ('review', 'hold', 'admit'):
            raise ValueError('Unknown verdict')
        if e['decision'] == 'admit' and not reviewed(e):
            raise ValueError(f"Incomplete admission evidence: {e['id']}")
        spoken = e.get('spoken_transcript')
        if spoken and (e['mode'] != 'Voice' or spoken['status'] != 'unreviewed machine draft'
                       or spoken.get('clock','UTC') not in ('UTC','recording seconds')
                       or spoken['recording_sha256'] != e['source_recording']['sha256']
                       or hashlib.sha256(spoken['text'].encode()).hexdigest() != spoken['sha256']):
            raise ValueError('Spoken transcript binding changed')
        if verify_assets:
            for asset in e['assets'] + e.get('content', []):
                path = asset_path(asset)
                if path is None:
                    continue
                if not path.is_file():
                    raise ValueError(f"Missing selected asset: {asset['path']}")
                if path.stat().st_size != asset['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != asset['sha256']:
                    raise ValueError(f"Selected asset changed: {asset['path']}")
    return data


def load():
    return validate(json.loads(CATALOGUE.read_text()))


def link_protocol(mode):
    """The protocol family that reads a contact's recording."""
    if mode == 'Aether HF':
        return mode
    return mode.split('-')[0].split()[0]


def protocol_name(mode):
    """That family as a contact page writes it."""
    family = link_protocol(mode)
    return family if family in ('Data2G', 'Mercury', 'Aether HF') else family.upper()


def public_outcome(entry):
    """Publish only established outcomes; the curation record keeps uncertainties."""
    outcome = entry.get('outcome', {})
    facts = []
    if entry.get('activity') == 'VARA chat':
        chat = entry.get('chat_exchange', {})
        heard = any(line.get('decoded') and line.get('evidence') and received_chat_text(line.get('text', ''))
                    for line in chat.get('rx', []))
        taken = any(line.get('acknowledged') and line.get('ack_evidence') for line in chat.get('tx', []))
        if heard:
            facts += ['VARA chat', 'text both ways' if taken else 'text received']
        elif taken:
            facts.append('our text acknowledged')
        facts += [f'{outcome[key]} message{"s" * (outcome[key] > 1)} {key}' for key in ('sent', 'received')
                  if outcome.get(key, 0) > 0]
    else:
        facts += [f'{outcome[key]} {key}' for key in ('sent', 'received') if outcome.get(key, 0) > 0]
        if entry.get('activity') == 'RadioPost mail':
            facts.insert(0, 'RadioPost')
            if outcome.get('delivered'):
                facts.append('gateway receipt')
        elif outcome.get('delivered', 0) > 0:
            facts.append(f'{outcome["delivered"]} delivered' if outcome['delivered'] > 1
                         else 'destination receipt confirmed')
        if entry.get('mode') == 'Voice' and outcome.get('complete') is True:
            facts.append('QSO logged')
    if outcome.get('close') is True:
        facts.append('link closed')
    elif outcome.get('link') == 'dropped':
        facts.append('link dropped')
    elif outcome.get('link') == 'refused':
        facts += ['call refused', 'no mail moved']
    return ' · '.join(facts)


def public_entry(entry, manifest):
    """Deliberately small allowlist; no original source paths or background logs."""
    if not admissible(entry):
        raise ValueError('Contact has not passed admission')
    session = manifest['session']
    return dict(id=entry['id'], local=entry['local'], peer=entry['peer'], mode=entry['mode'],
                feature=entry.get('feature',''),
                activity=entry['activity'], startedUtc=entry['started_utc'], band=entry['band'],
                dialHz=session.get('dial_hz'), centreHz=session.get('centre_hz'),
                durationSeconds=manifest['duration_s'], outcome=public_outcome(entry),
                outcomeFacts=dict(kind='mail' if entry['activity'] in ('Winlink mail', 'RadioPost mail') else 'text' if entry['activity']=='VARA chat' else 'qso', complete=True, close='acknowledged' if entry['outcome']['close'] else 'unconfirmed', **{k:entry['outcome'][k] for k in ('sent','received','delivered','link') if k in entry['outcome']}),
                inspectorHref=f"/examples/logbook/{entry['id']}/",
                listenHref=f"/examples/logbook/{entry['id']}/#transport", priority=entry['priority'])
