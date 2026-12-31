# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Public evidence remains complete without the source tree or its decoders."""
import base64
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import logbook_catalogue as catalogue
import logbook_evidence as evidence
import recorded_exchange as exchange
import raster_codec


def requires_private_tools(*names, directory=catalogue.ROOT/'tools/logbook_view'):
    missing = [name for name in names if not (directory/f'{name}.py').is_file()]
    return unittest.skipIf(missing, 'Private logbook tools are absent (' + ', '.join(missing) +
                           '); use the development tree to check live evidence')


class PublicEvidence(unittest.TestCase):
    def setUp(self):
        evidence.index.cache_clear()

    def tearDown(self):
        evidence.index.cache_clear()
        evidence.unpack.cache_clear()

    def test_recent_pactor_sender_counts_preserve_crc_and_unidentified_observations(self):
        expected = {
            '2026-12-18-054201-ve3kpg-pactor-4': (263, 81, 161, 21, 31),
            '2026-12-18-022455-ve3kpg-pactor-4': (513, 80, 335, 98, 45),
            '2026-12-18-015200-ve3kpg-pactor-4': (530, 117, 332, 81, 84),
            '2026-12-17-184244-ws8eoc-pactor-3': (182, 124, 51, 7, 121),
            '2026-12-17-154609-k4msu-pactor-3': (132, 95, 21, 16, 88),
            '2026-12-17-151842-ws8eoc-pactor-3': (102, 72, 10, 20, 55),
            '2026-12-18-062728-ve3kpg-pactor-3': (410, 134, 269, 7, 132),
        }
        for entry_id, (count, rx, tx, observed, crc) in expected.items():
            with self.subTest(entry=entry_id), zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
                events = json.loads(archive.read('events.json'))
                self.assertEqual(len(events), count)
                self.assertEqual(Counter(e['direction'] for e in events),
                                 dict(rx=rx, tx=tx, observed=observed))
                self.assertEqual(sum('CRC pass' in e.get('status', '') for e in events), crc)
                self.assertTrue(all(e['direction'] == 'observed' for e in events
                                    if e.get('identity_provenance') == 'not identified'))
                if entry_id.endswith('pactor-3'):
                    self.assertTrue(all(e['kind'] == 'Not identified' for e in events
                                        if e['direction'] == 'observed'))

    def test_entire_catalogue_attribution_counts_and_decode_evidence(self):
        reference = json.loads(Path(__file__).with_name('logbook-attribution-20261218.json').read_text())
        self.assertEqual(set(reference['entries']), {e['id'] for e in catalogue.load()['entries']})
        self.assertEqual([sum(r['before'][i] for r in reference['entries'].values()) for i in range(3)],
                         [10665, 13844, 2619])
        baseline = {
            '2026-09-09-233347-k0si-vara': [0, 1, 105],
            '2026-09-17-151858-n0lcr-1-vara': [0, 4, 11],
            '2026-09-18-193813-kb2pcn-8-vara': [0, 0, 17],
            '2026-09-20-133530-n0lcr-1-vara': [0, 0, 31],
            '2026-09-24-035704-aa5af-vara': [0, 0, 111],
            '2026-12-08-222705-k4shp-pactor-3': [0, 0, 20],
            '2026-12-15-152957-ws8eoc-pactor-4': [0, 0, 100],
            '2026-12-16-054605-k9ajc-vara-chat': [0, 0, 41],
            '2026-12-16-055454-k9ajc-vara-chat': [0, 0, 33],
            '2026-12-17-151842-ws8eoc-pactor-3': [72, 10, 20],
            '2026-12-17-154609-k4msu-pactor-3': [95, 21, 16],
            '2026-12-17-184244-ws8eoc-pactor-3': [124, 51, 7],
            '2026-12-18-015200-ve3kpg-pactor-4': [115, 331, 84],
            '2026-12-18-022455-ve3kpg-pactor-4': [78, 335, 100],
            '2026-12-18-054201-ve3kpg-pactor-4': [73, 161, 29],
            '2026-12-18-062728-ve3kpg-pactor-3': [128, 265, 17],
        }
        for entry_id, counts in baseline.items():
            self.assertEqual(reference['entries'][entry_id]['before'], counts)
        mutable = {'direction', 'role', 'sender_evidence', 'attribution', 'observation_label'}
        def no_floats(value):
            if isinstance(value, float):
                return '<floating measurement>'
            if isinstance(value, dict):
                return {k: no_floats(v) for k, v in value.items()}
            if isinstance(value, list):
                return [no_floats(v) for v in value]
            return value
        for entry in catalogue.load()['entries']:
            row = reference['entries'][entry['id']]
            if entry.get('replay') and 'canonical_after' in row:
                native = json.loads((catalogue.ROOT/'site/examples'/entry['replay']/'events.json').read_text())
                native_counts = Counter(e['direction'] for e in native)
                self.assertEqual([native_counts[k] for k in reference['columns']], row['canonical_after'])
                self.assertEqual(len(native), row['canonical_events'])
            if row.get('no_archive'):
                self.assertNotIn(entry['id'], evidence.index()['entries'])
                continue
            with self.subTest(entry=entry['id']), zipfile.ZipFile(evidence.ROOT/(entry['id']+'.zip')) as archive:
                events = json.loads(archive.read('events.json'))
                counts = Counter(e['direction'] for e in events)
                self.assertEqual([counts[k] for k in reference['columns']], row['after'])
                self.assertEqual(len(events), row['events'])
                self.assertEqual(sum('CRC pass' in e.get('status', '') for e in events), row['crc_pass'])
                invariant = [no_floats({k: v for k, v in e.items() if k not in mutable}) for e in events]
                digest = hashlib.sha256(json.dumps(invariant, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                self.assertEqual(digest, row['decode_fields_sha256'])
                for key, total in zip(('t0', 't1'), row['time_sums']):
                    self.assertTrue(math.isclose(math.fsum(e.get(key, 0) or 0 for e in events), total, rel_tol=1e-12, abs_tol=1e-8))

    @requires_private_tools('two_party_senders')
    def test_entire_catalogue_unresolved_observations_are_the_decoded_ones(self):
        reference = json.loads(Path(__file__).with_name('logbook-attribution-20261218.json').read_text())
        sys.path.insert(0, str(catalogue.ROOT/'tools/logbook_view'))
        from two_party_senders import decoded
        for entry in catalogue.load()['entries']:
            row = reference['entries'][entry['id']]
            if row.get('no_archive'):
                continue
            with self.subTest(entry=entry['id']), zipfile.ZipFile(evidence.ROOT/(entry['id']+'.zip')) as archive:
                events = json.loads(archive.read('events.json'))
                protocol = 'PACTOR' if entry['mode'].startswith('PACTOR') else catalogue.link_protocol(entry['mode'])
                unresolved = [e for e in events if e['direction'] == 'observed' and decoded(e, protocol)]
                self.assertEqual(len(unresolved), row['unresolved_decoded'])
                if row['keyed']:
                    self.assertEqual({e['attribution'] for e in unresolved} - {'from another contact on the frequency'}, set())
                self.assertTrue(all(e.get('observation_label') == 'No decoded '+protocol+' frame'
                                    for e in events if e['direction'] == 'observed' and not decoded(e, protocol)))

    def test_recovered_original_logs_pin_counts_and_remaining_clock_gaps(self):
        reference = json.loads(Path(__file__).with_name('logbook-attribution-20261218.json').read_text())
        continuation = reference['continuation']
        self.assertEqual((continuation['before_unresolved_decoded'], continuation['after_unresolved_decoded'],
                          continuation['changed_directions']), (411, 138, 309))
        self.assertEqual(sum(row.get('unresolved_decoded', 0) for row in reference['entries'].values()), 151)
        expected = {
            '2026-12-08-222705-k4shp-pactor-3': [13, 0, 7],
            '2026-12-15-152957-ws8eoc-pactor-4': [44, 36, 20],
            '2026-12-16-054605-k9ajc-vara-chat': [13, 21, 7],
            '2026-12-16-055454-k9ajc-vara-chat': [6, 14, 13],
            '2026-09-20-183923-kb2pcn-8-vara': [13, 1, 18],
            '2026-09-24-083403-k0si-vara': [24, 57, 89],
            '2026-09-28-234857-k5dat-13-vara': [21, 63, 42],
        }
        for entry_id, counts in expected.items():
            with self.subTest(entry=entry_id), zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
                events = json.loads(archive.read('events.json'))
                manifest = json.loads(archive.read('manifest.json'))
                self.assertEqual([Counter(e['direction'] for e in events)[k] for k in reference['columns']], counts)
                self.assertTrue(manifest['local_keyed_intervals'])
                self.assertEqual(manifest['keyed_schedule_evidence']['recording_sha256'],
                                 manifest['recording']['sha256'])
                self.assertTrue(all(key.get('log_lines') for key in manifest['local_keyed_intervals']))
                if entry_id == '2026-12-15-152957-ws8eoc-pactor-4':
                    self.assertEqual(events[0]['direction'], 'observed')
                    self.assertIn('Call names the peer', events[0]['attribution'])
                    self.assertEqual(manifest['two_party_attribution']['unresolved'], 1)

    def test_recovered_contact_schedule_requires_pinned_native_identity(self):
        from recover_keyed_schedule import recover
        from hfmodem.core.tx_events import PREFIX
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'contact.wav'
            source.write_bytes(b'pinned source fixture')
            native = root/'provenance.json'
            metadata = dict(call='PEER', source=dict(session='/original/SESSION', contact_number=2),
                recording=dict(source='/original/receive.wav', first_sample=48000,
                               last_sample=144000, sample_rate=48000, id='contact-2'))
            native.write_text(json.dumps(metadata))
            record = dict(schema=1, session_id='modem', event='completed', tx_id=7,
                protocol='VARA', direction='tx', recording='/original/receive.wav',
                sample_rate=48000, ptt_start_sample=60000, ptt_end_sample=84000,
                outcome='sent', label='session-turn-release')
            text = PREFIX + json.dumps(record) + '\n'
            sha = hashlib.sha256(text.encode()).hexdigest()
            entry = dict(id='fixture', mode='VARA', activity='VARA chat', peer='PEER',
                session_id='varac-SESSION-2', transcript_sha256=sha, evidence=['arm.log', 'provenance.json'],
                source_recording=dict(path='contact.wav', sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
                evidence_pins=[dict(path='provenance.json', sha256=hashlib.sha256(native.read_bytes()).hexdigest())])
            manifest = dict(recording=dict(kind='rig rx'), duration_s=2, local_role='caller')
            recover(entry, manifest, [], text, sha, root)
            key = manifest['local_keyed_intervals'][0]
            self.assertEqual((key['t0'], key['t1'], key['log_lines']), (.25, .75, [1]))
            self.assertEqual(manifest['keyed_schedule_evidence']['contact_id'], 'contact-2')
            self.assertNotIn('/original', json.dumps(manifest))
            entry['session_id'] = 'varac-SESSION-1'
            with self.assertRaisesRegex(ValueError, 'contact clock changed'):
                recover(entry, dict(recording=dict(kind='rig rx'), duration_s=2), [], text, sha, root)
            native.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'evidence pin changed'):
                recover(entry, dict(recording=dict(kind='rig rx'), duration_s=2), [], text, sha, root)

    def test_station_capture_supplies_the_contact_schedule(self):
        import struct
        import wave
        from recover_keyed_schedule import recover
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sent = [0]*48000 + [9]*4000 + [0]*2000 + [9]*4000 + [0]*20000 + [9]*4000 + [0]*14000
            with wave.open(str(root/'sent.wav'), 'wb') as output:
                output.setparams((1, 2, 48000, 0, 'NONE', ''))
                output.writeframes(struct.pack(f'<{len(sent)}h', *sent))
            (root/'contact.wav').write_bytes(b'contact fixture')
            (root/'receive.json').write_text(json.dumps(dict(station_origin_sample=24000)))
            (root/'recording.json').write_text(json.dumps(dict(lanes={'submitted-tx': dict(
                rate=48000, source_anchor=dict(sample=0, position=0),
                expected=[dict(source='sent.wav', actual=[0, 96000], state='finalized')])})))
            (root/'provenance.json').write_text(json.dumps(dict(call='PEER',
                source=dict(session='/original/SESSION/vara', contact_number=2),
                recording=dict(source='/original/receive.wav', first_sample=0, last_sample=72000, sample_rate=48000))))
            text = 'transcript without transmit records\n'
            sha = hashlib.sha256(text.encode()).hexdigest()
            entry = dict(id='fixture', mode='VARA', activity='VARA chat', peer='PEER',
                session_id='varac-SESSION-2', transcript_sha256=sha,
                evidence=['arm.log', 'provenance.json', 'receive.json', 'recording.json'],
                source_recording=dict(path='contact.wav', sha256=hashlib.sha256(b'contact fixture').hexdigest()))
            manifest = dict(recording=dict(kind='rig rx'), duration_s=1.5, local_role='caller')
            recover(entry, manifest, [], text, sha, root)
            self.assertEqual([(round(k['t0']*48000), round(k['t1']*48000)) for k in manifest['local_keyed_intervals']],
                             [(24000, 34000), (54000, 58000)])
            self.assertNotIn('/original', json.dumps(manifest))

    @requires_private_tools('freeze_logbook_evidence', directory=Path(__file__).parent)
    def test_a_chat_that_moved_mail_keeps_only_its_complete_messages(self):
        from freeze_logbook_evidence import public_payloads
        def frame(raw):
            return dict(payloads=[dict(hex=raw.hex())], views=[dict(payloads=[dict(hex=raw.hex())])])
        end = b'\x14\xf6\0\0'
        controls = [b'5 <AWQ>' + end, b'5 <SMR>23 de N0CALL <R-09> <S:VB>' + end, '8 73 é ok\n'.encode() + end]
        mail = [b'60 <SM><FRM:operator@example.net>', b'<SBJ:hello><MSG:' + end, b'\x15\xb7\xd8', b'12 <SM><MSG:a>' + end]
        events = [frame(raw) for raw in controls + mail]
        kept = json.loads(json.dumps(events[:3]))
        public_payloads(events, {})
        self.assertEqual(events, kept + [dict(views=[{}])] * 4)

    @requires_private_tools('freeze_logbook_evidence', directory=Path(__file__).parent)
    def test_a_chat_without_mail_keeps_every_byte(self):
        from freeze_logbook_evidence import public_payloads
        events = [dict(payloads=[dict(hex=raw.hex())]) for raw in
                  (b'5 <AWQ>\x14\xf6', b'93 <SFB>H4sIAAAA', b'\x15\xb8\x77\xba\x58')]
        frozen = json.loads(json.dumps(events))
        public_payloads(events, dict(transcript_lines=[dict(text='PEER: <SFRD>')]))
        self.assertEqual(events, frozen)
        public_payloads(events, dict(completion_evidence=dict(source='vara-chat-email')))
        self.assertEqual(events, [frozen[0], {}, {}])

    @requires_private_tools('freeze_logbook_evidence', directory=Path(__file__).parent)
    def test_every_frozen_chat_withholds_its_mail(self):
        from freeze_logbook_evidence import public_payloads
        chats = [e for e in catalogue.load()['entries'] if e['activity'] == 'VARA chat']
        self.assertTrue(chats)
        for entry in chats:
            with self.subTest(entry=entry['id']), zipfile.ZipFile(evidence.ROOT/(entry['id']+'.zip')) as archive:
                events = json.loads(archive.read('events.json'))
                frozen = json.loads(json.dumps(events))
                public_payloads(events, entry)
                self.assertEqual(events, frozen)

    @requires_private_tools('vara_live', 'vara_senders')
    def test_witness_alignment_uses_assigned_replays_and_excludes_log_only_events(self):
        from recover_keyed_schedule import witness_clock
        def key(n, start, label):
            return (f'timing event=key_request mono_s={100+start} key_seq={n} on=1\n'
                    f'timing event=key_return mono_s={100+start} key_seq={n} on=1 ok=1\n'
                    f'timing event=play_start mono_s={100+start} key_seq={n} capture_samples={start*48000} waveform_samples=48000\n'
                    f'timing event=play_return mono_s={101+start} key_seq={n} capture_samples={(start+1)*48000}\n'
                    f'timing event=key_return mono_s={101+start} key_seq={n} on=0 ok=1\n'
                    f'  tx session-{label} keyed-by=N0CALL\n')
        text = 'recording receive audio to original.wav\n'
        text += key(1, 1, 'confirm') + key(2, 4, 'turn-release') + key(3, 15, 'turn-release')
        events = [dict(id=str(n), kind='Control · '+name, t0=t, t1=t+1,
                       identity_verified=True, identity_provenance='replay', direction='tx')
                  for n, (name, t) in enumerate((('confirm', 3), ('turn release', 6), ('turn release', 17)))]
        bounds, _ = witness_clock(events, text, 2300, 'N0CALL')
        self.assertLess(bounds[0], 2)
        self.assertGreater(bounds[1], 2)
        for event in events:
            event['identity_provenance'] = 'live log'
        self.assertIsNone(witness_clock(events, text, 2300, 'N0CALL')[0])

    @requires_private_tools('pactor_live')
    def test_capture_schedule_matches_uuid_and_segment_hash(self):
        from recover_keyed_schedule import capture_clock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'capture-identity.json').write_text(json.dumps(dict(capture_id='uuid',
                roots=dict(capture=dict(path=str(root))))))
            (root/'stream.json').write_text(json.dumps(dict(capture_id='uuid', samplerate=48000,
                segment_artifacts=dict(segment=dict(capture_id='uuid', container_sha256='pinned',
                                                   start_stream_sample=96000)))))
            entry = dict(session_id='uuid', source_recording=dict(sha256='pinned'))
            shift, proof = capture_clock(entry, root/'arm.log', root/'relocated.flac')
            self.assertEqual(shift, -2)
            self.assertEqual(proof['capture_id'], 'uuid')
            entry['session_id'] = 'another-capture'
            self.assertIsNone(capture_clock(entry, root/'arm.log', root/'relocated.flac'))

    @requires_private_tools('two_party_senders')
    def test_missing_keys_use_only_pinned_live_sender_records(self):
        text = 'rx connected-ack (preamble confirmed) — CONNECTED\n'
        digest = hashlib.sha256(text.encode()).hexdigest()
        entry = dict(mode='VARA', transcript_sha256=digest)
        def event():
            return dict(id='ack', kind='connected-ack', direction='observed',
                        t0=1., t1=1.5, identity_verified=True,
                        status='control pattern matched · no CRC', crc_verdict='not applicable')
        manifest = dict(local_role='caller', caller='W9SSJ', called='PEER', bw_hz=500)
        wrong = [event()]
        exchange.apply_contact_senders(wrong, manifest, entry, text, 'wrong hash')
        self.assertEqual(wrong[0]['direction'], 'observed')
        events = [event()]
        exchange.apply_contact_senders(events, manifest, entry, text, digest)
        self.assertEqual(events[0]['direction'], 'rx')
        self.assertEqual(events[0]['sender_evidence']['log_sha256'], digest)
        self.assertEqual(events[0]['sender_evidence']['log_lines'], [1])
        self.assertTrue(manifest['two_party_attribution']['missing_keyed_intervals'])
        self.assertEqual((events[0]['t0'], events[0]['t1'], events[0]['crc_verdict']),
                         (1., 1.5, 'not applicable'))

    @requires_private_tools('pactor_senders', 'pactor_live')
    def test_pactor_sender_refresh_recovers_relocated_tx_only_from_bound_log(self):
        from hfmodem.core.tx_events import TxEvents
        log = TxEvents('PACTOR', session_id='modem-session')
        log.record('completed', 1, outcome='sent', recording='/original/stream.wav',
                   label='connect->VE3KPG', sample_rate=48000,
                   ptt_start_sample=48000, audio_end_sample=96000,
                   timing_basis='host capture clock; not measured RF')
        # Modern arm logs can omit the old "session stream" header; the
        # structured events still name exactly the clock they counted.
        text = '\n'.join(log.lines())
        digest = hashlib.sha256(text.encode()).hexdigest()
        manifest = dict(recording={'kind': 'rig rx'}, local_role='caller', duration_s=10,
                        live_evidence=dict(sha256=digest, clock_offset_s=-.5),
                        timing='original timing', limits=[], comparison={}, render_gaps=[])
        events = [dict(id='replay', kind='PACTOR-1 connect request', t0=1.5, t1=1.5,
                       direction='observed', status='decoded control', crc_verdict='not applicable',
                       handshake_key='P1 Normal VE3KPG')]
        entry = dict(mode='PACTOR-4')
        self.assertIsNone(exchange.apply_pactor_senders(events, manifest, entry, text, 'wrong hash'))
        summary = exchange.apply_pactor_senders(events, manifest, entry, text, digest)
        self.assertEqual(summary['attributed_tx'], 1)
        tx = next(e for e in events if e.get('evidence_type') == 'ptt')
        self.assertEqual((tx['t0'], tx['t1'], tx['session_id']), (.5, 1.5, 'modem-session'))
        self.assertEqual(tx['timing_precision'], 'host capture clock; not measured RF')
        self.assertEqual(events[-1]['direction'], 'tx')
        before = json.dumps((events, manifest), sort_keys=True)
        exchange.apply_pactor_senders(events, manifest, entry, text, digest)
        self.assertEqual(json.dumps((events, manifest), sort_keys=True), before)
        # Contacts already settled by the submitted lane need no new PTT rail
        # merely because an unidentified energy/training candidate remains.
        unknown = [dict(id='unknown', kind='Not identified', direction='observed',
                        status='not identified', identity_verified=False, t0=1, t1=1.2)]
        self.assertIsNone(exchange.apply_pactor_senders(unknown, manifest, entry, text, digest))
        self.assertEqual(len(unknown), 1)

    def test_ve3kpg_p3_receive_verifies_logged_bytes_and_b2_checksum(self):
        from hfmodem.shrike.compress import Decoder, Supervisor
        from hfmodem.winlink import decompress, Message
        entry_id = '2026-12-18-070544-ve3kpg-pactor-3'
        with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
            self.assertEqual(set(archive.namelist()),
                             {'events.json', 'manifest.json', 'spectrum-strip.json'})
            events = json.loads(archive.read('events.json'))
            manifest = json.loads(archive.read('manifest.json'))
            for name in archive.namelist():
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                    self.assertNotIn(forbidden, archive.read(name).decode())
        self.assertAlmostEqual(manifest['duration_s'], 12658816/48000, places=6)
        self.assertEqual(manifest['live_evidence']['clock_offset_s'], 0)
        rx = sorted((e for e in events if e.get('payload_provenance') ==
                     'original received payload log'), key=lambda e:e['live_evidence']['line'])
        self.assertEqual(len(rx), 59)
        self.assertEqual(manifest['original_payloads']['received'], len(rx))
        # Reconstruct original source fields, preserving repeats in the archive
        # while applying the logged counter/re-cut overlap law to the mail stream.
        decoder, supervisor = Decoder(), Supervisor()
        last, seq, ahead = None, None, 0
        stream = bytearray()
        for event in rx:
            for payload in event['payloads']:
                data = bytes.fromhex(payload['hex'])
                self.assertEqual(len(data), payload['length'])
                status = payload['status_byte']
                self.assertEqual((status >> 2) & 7, 0)
                if status & 3 == seq:
                    if data == last:
                        continue
                    if len(data) < len(last) and last.startswith(data):
                        ahead += len(last)-len(data)
                        last = data
                        continue
                    self.assertTrue(len(data) > len(last) and data.startswith(last))
                    chars = decoder.feed(data[len(last):], 0)
                else:
                    chars = decoder.feed(data, 0)
                    seq = status & 3
                last = data
                held = min(ahead, len(chars))
                ahead -= held
                stream.extend(supervisor.feed(chars[held:]))
        start = stream.index(b'\x01')
        pos = start + 2 + stream[start+1]
        compressed, blocks = bytearray(), 0
        while stream[pos] == 2:
            size = stream[pos+1] or 256
            compressed.extend(stream[pos+2:pos+2+size])
            pos += size+2
            blocks += 1
        self.assertEqual((len(compressed), blocks, stream[pos], stream[pos+1]),
                         (4323, 18, 4, 0xB7))
        self.assertEqual((sum(compressed)+stream[pos+1]) & 255, 0)
        self.assertEqual(hashlib.sha256(compressed).hexdigest(),
                         '45450449b0ddd7029eee78c2db51a0ddac9d3cdf30230fb370c159a3bfe374d6')
        raw = decompress(bytes(compressed), expected_size=11751)
        self.assertEqual(len(raw), 11751)
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         '7c265c0d74d1e476eaaa20993580a5a9ff442f18e9e0e62077e585b0c3b21da6')
        message = Message.parse(raw)
        self.assertEqual((message.mid, message.subject), ('HUTT7X0LATTE', 'Fwd: lorem test 2'))
        self.assertTrue(any(bytes.fromhex(p['hex']) == b'FQ\r'
                            for e in rx for p in e['payloads']))
        tx = [e for e in events if e.get('origin') == 'Original PACTOR-3 keyed-payload log']
        self.assertEqual(len(tx), 21)
        received = b''.join(bytes.fromhex(p['hex']) for e in rx for p in e['payloads'])
        transmitted = b''.join(bytes.fromhex(p['hex']) for e in sorted(
            tx, key=lambda e:e['sender_evidence']['log_lines'][0]) for p in e['payloads'])
        # Exact integer source bytes, including every retained retry.
        self.assertEqual(len(received), 6240)
        self.assertEqual(hashlib.sha256(received).hexdigest(),
                         '05c3231331ccb51a862ce17dfecca35a55ef2180eaac10414664d9de91090876')
        self.assertEqual(len(transmitted), 85)
        self.assertEqual(hashlib.sha256(transmitted).hexdigest(),
                         'e0f432c9dc37681850585a934425b8d8e0d42b80884775dfcd27457565f7bd78')
        self.assertEqual(manifest['original_payloads']['transmitted'], len(tx))
        self.assertTrue(all(e['direction'] == 'tx' and 'CRC pass' not in e['status'] for e in tx))
        self.assertTrue(any(e.get('evidence_type') == 'ptt' for e in events))
        entry = next(e for e in catalogue.load()['entries'] if e['id'] == entry_id)
        self.assertEqual((entry['outcome']['sent'], entry['outcome']['received'],
                          entry['outcome']['delivered'], entry['outcome']['close']), (0, 1, 0, True))
        import logbook_spectra
        image = logbook_spectra.index()[entry_id]
        self.assertEqual(image['clock'], logbook_spectra.clock(manifest))
        self.assertGreater(image['bytes'], 0)
        self.assertGreaterEqual(image['width'], 1440)

    def test_k4msu_robust_p3_retains_uncensored_bytes_and_failed_receive(self):
        entry_id = '2026-12-18-065509-k4msu-pactor-3'
        reference = json.loads(Path(__file__).with_name('logbook-attribution-20261218.json').read_text())
        row = reference['entries'][entry_id]
        self.assertTrue(row['added_after_baseline'])
        self.assertEqual(row['before'], [0, 0, 0])
        with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
            self.assertEqual(set(archive.namelist()),
                             {'events.json', 'manifest.json', 'spectrum-strip.json'})
            events = json.loads(archive.read('events.json'))
            manifest = json.loads(archive.read('manifest.json'))
            for name in archive.namelist():
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                    self.assertNotIn(forbidden, archive.read(name).decode())
        self.assertAlmostEqual(manifest['duration_s'], 25402496/48000, places=6)
        self.assertEqual(manifest['comparison']['original_summary'],
                         '1 sent · failed receive · transfer unconfirmed')
        self.assertEqual(manifest['live_evidence']['clock_offset_s'], 0)
        rx = sorted((e for e in events if e.get('payload_provenance') ==
                     'original received payload log'), key=lambda e:e['live_evidence']['line'])
        tx = sorted((e for e in events if e.get('origin') ==
                     'Original PACTOR-3 keyed-payload log'),
                    key=lambda e:e['sender_evidence']['log_lines'][0])
        self.assertEqual((len(rx), len(tx)), (38, 136))
        self.assertEqual(manifest['original_payloads']['received'], len(rx))
        self.assertEqual(manifest['original_payloads']['transmitted'], len(tx))
        received = b''.join(bytes.fromhex(p['hex']) for e in rx for p in e['payloads'])
        transmitted = b''.join(bytes.fromhex(p['hex']) for e in tx for p in e['payloads'])
        # These pins cover original integer payload bytes, including retries.
        self.assertEqual(len(received), 353)
        self.assertEqual(hashlib.sha256(received).hexdigest(),
                         '4c79c3c4168a7a4a1e0e78ef9c6303495a505fd449fd6cfd9e6a2201f56e8934')
        self.assertEqual(len(transmitted), 6421)
        self.assertEqual(hashlib.sha256(transmitted).hexdigest(),
                         'f07b4aa95990a979fa1792f22cc5ce16c833b036f8c2e2464b7a32e6304656ad')
        self.assertIn(b'FS Y\r', received)
        self.assertIn(b'FC EM HUTT7X0LATTE 11751 4323 0\r', received)
        self.assertNotIn(b'FF\r', received)
        self.assertTrue(all(e['direction'] == 'tx' and 'CRC pass' not in e['status'] for e in tx))
        self.assertTrue(any(e.get('evidence_type') == 'ptt' for e in events))
        self.assertTrue(all(e['kind'] == 'Not identified' for e in events
                            if e['direction'] == 'observed'))
        for event in events:
            for payload in event.get('payloads', []):
                self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])
        entry = next(e for e in catalogue.load()['entries'] if e['id'] == entry_id)
        self.assertEqual((entry['outcome']['sent'], entry['outcome']['received'],
                          entry['outcome']['delivered'], entry['outcome']['close']), (1, 0, 0, False))
        import logbook_spectra
        image = logbook_spectra.index()[entry_id]
        self.assertEqual(image['clock'], logbook_spectra.clock(manifest))
        self.assertGreater(image['bytes'], 0)
        self.assertGreaterEqual(image['width'], 1440)

    def test_december_19_and_23_evidence_retains_payloads_and_received_messages(self):
        from hfmodem.shrike.compress import Decoder, Supervisor
        def stream(rx, first_line):
            decoder, supervisor = Decoder(), Supervisor()
            last, seq, ahead, out = None, None, 0, bytearray()
            for event in rx:
                if event['live_evidence']['line'] < first_line:
                    continue
                for payload in event['payloads']:
                    data, status = bytes.fromhex(payload['hex']), payload['status_byte']
                    if (status >> 2) & 7:
                        continue
                    if status & 3 == seq:
                        if data == last:
                            continue
                        if len(data) < len(last) and last.startswith(data):
                            ahead += len(last)-len(data)
                            last = data
                            continue
                        self.assertTrue(len(data) > len(last) and data.startswith(last))
                        chars = decoder.feed(data[len(last):], 0)
                    else:
                        chars = decoder.feed(data, 0)
                        seq = status & 3
                    last = data
                    held = min(ahead, len(chars))
                    ahead -= held
                    out.extend(supervisor.feed(chars[held:]))
            out = bytes(out)
            start = out.index(b'\x01')
            pos = start + 2 + out[start+1]
            compressed, blocks = bytearray(), 0
            while out[pos] == 2:
                size = out[pos+1] or 256
                compressed.extend(out[pos+2:pos+2+size])
                pos += size+2
                blocks += 1
            self.assertEqual(out[pos], 4)
            self.assertEqual((sum(compressed)+out[pos+1]) & 255, 0)
            return out[start+2:start+2+out[start+1]], bytes(compressed), blocks, out[pos+1]
        for entry_id, count, verified, summary, last_sample, extra in (
            ('2026-12-19-020521-k4msu-pactor-3', 611, 184, '1 sent · destination receipt confirmed · later mail incomplete · link closed', 29067264,
             {'rx': 75, 'tx': 103, 'rxlen': 2361, 'rxsha': '18f4d5d7d27b7282c228aba6b303bbb3ecc080766569671f5f3a6a288937b561', 'txlen': 15007, 'txsha': '3158acc9701a651798a0efde8373412b1801b6c0c9bfe9570adaae9fa369d23a'}),
            ('2026-12-19-021756-ws8eoc-pactor-3', 370, 102, '1 sent · 1 received · destination receipt confirmed · link closed', 15082752,
             {'rx': 45, 'tx': 56, 'rxlen': 6689, 'rxsha': '17f463e19f729cb8f9edbe9db04353e9cd4b834744cbcc864e579ff0bce190c2', 'txlen': 5466, 'txsha': 'a0e4dafb1d41bcebb44b0e3f2b83124538f4b788d1ee5471114aa6f2db075e49',
              'from': 3460, 'header': b'Re: W9SSJ PACTOR long test via WS8EOC 2026-12-18 1747z\x000\x00', 'blocks': 19, 'eot': 0xC4,
              'compressed': (4654, '94883b5d5eca2e0cf0073e9becb5ec0c0d8077d7856a08df83f4a5b3f0e1e803'), 'mid': ('VS0JY3CA4NP3', 12489)}),
            ('2026-12-19-045229-k4msu-pactor-4', 500, 52, '1 sent · destination receipt confirmed · later mail incomplete · link dropped', 27143552,
             {'txlong': [69, 39, 40, 40, 40, 69, 69, 69, 69, 69, 141, 141, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 203, 514, 514, 203, 203, 514, 514, 514, 35, 35, 5], 'matched': 22, 'longs': 14}),
            ('2026-12-19-061537-ve3kpg-pactor-3', 212, 59, '1 sent · 1 received · destination receipt confirmed · link closed', 7138688,
             {'rx': 26, 'tx': 32, 'rxlen': 5296, 'rxsha': '711fbadc82c7b8909817b238ff6821804f8fed6a93cf3ee3217e356da505ef39', 'txlen': 5552, 'txsha': '78d0288ffb42daab4c677375809c885980657af4d187a2af95c07c70f3f46023',
              'from': 1824, 'header': b'Re: W9SSJ PACTOR long test via WS8EOC 2026-12-19 0217z\x00499\x00', 'blocks': 18, 'eot': 0x61,
              'compressed': (4165, 'dbb4da349d9af4c3f30274efb0529ed7249468ca117f9dda4eba559934e9f4a7')}),
            ('2026-12-19-154229-ve3kpg-pactor-3', 526, 162, '1 sent · 2 received · destination receipt confirmed · close unconfirmed', 23602688,
             {'rx': 86, 'tx': 71, 'rxlen': 13454, 'rxsha': '42bd0ebcd5b10343128bf848d7958bdd32d02c884a0d530c43784fcee8611dbe', 'txlen': 7378, 'txsha': '208917f874b0e55acd3b1776be805394bcc911b240c31a6b291cca32af899c37',
              'from': 4306, 'header': b'Re: W9SSJ PACTOR long test via WS8EOC 2026-12-19 0217z\x000\x00', 'blocks': 19, 'eot': 0x19,
              'compressed': (4658, 'a4b75a656ef4b4ab1585f9597d688cc73148f005fe9c731f28a31b4b3ad3ba35'), 'mid': ('UF8GU0GJ2Y72', 12488)}),
            ('2026-12-23-171035-k4msu-pactor-3', 179, 27, '1 sent · 1 received · link closed', 9145704,
             {'rx': 20, 'tx': 15, 'rxlen': 3282, 'rxsha': '3a17f3d99874f3fbeeb2955fccd084f1fb48799032b6646bae953bcfcfccf991', 'txlen': 331, 'txsha': '9602795477302562834dfc4c95407a553113b8d7fe6eda45ae50c4a41cc75afb',
              'from': 2190, 'header': b'Winlink Wednesday Reminder (#537)\x000\x00', 'blocks': 9, 'eot': 0x05,
              'compressed': (2080, '7d149edec6a5e8d7dca0f18af57891a748fda4cd353aad8f4993605bf29c7560'), 'mid': ('N92UNI31LYNG', 4609)}),
        ):
            with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
                self.assertEqual(set(archive.namelist()),
                                 {'events.json', 'manifest.json', 'spectrum-strip.json'})
                events = json.loads(archive.read('events.json'))
                manifest = json.loads(archive.read('manifest.json'))
                for name in archive.namelist():
                    for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                        self.assertNotIn(forbidden, archive.read(name).decode())
            self.assertEqual((len(events), sum('CRC pass' in e.get('status', '') for e in events)),
                             (count, verified))
            self.assertAlmostEqual(manifest['duration_s'], last_sample/48000, places=4)
            self.assertEqual(manifest['comparison']['original_summary'], summary)
            for event in events:
                for payload in event.get('payloads', []):
                    self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])
            if 'rx' in extra:
                rx = sorted((e for e in events if e.get('payload_provenance') ==
                             'original received payload log'), key=lambda e: e['live_evidence']['line'])
                tx = sorted((e for e in events if e.get('origin') == 'Original PACTOR-3 keyed-payload log'),
                            key=lambda e: e['sender_evidence']['log_lines'][0])
                self.assertEqual((len(rx), len(tx)), (extra['rx'], extra['tx']))
                received = b''.join(bytes.fromhex(p['hex']) for e in rx for p in e['payloads'])
                transmitted = b''.join(bytes.fromhex(p['hex']) for e in tx for p in e['payloads'])
                self.assertEqual((len(received), hashlib.sha256(received).hexdigest()),
                                 (extra['rxlen'], extra['rxsha']))
                self.assertEqual((len(transmitted), hashlib.sha256(transmitted).hexdigest()),
                                 (extra['txlen'], extra['txsha']))
                self.assertIn(b'FS Y\r', received)
                self.assertTrue(all(e['direction'] == 'tx' and 'CRC pass' not in e['status'] for e in tx))
                if 'header' in extra:
                    header, compressed, blocks, eot = stream(rx, extra['from'])
                    self.assertEqual((header, blocks, eot), (extra['header'], extra['blocks'], extra['eot']))
                    self.assertEqual((len(compressed), hashlib.sha256(compressed).hexdigest()), extra['compressed'])
                    if 'mid' in extra:
                        from hfmodem.winlink import decompress, Message
                        raw = decompress(compressed, expected_size=extra['mid'][1])
                        self.assertEqual(Message.parse(raw).mid, extra['mid'][0])
            else:
                tx = [e for e in events if e.get('origin') == 'Original PACTOR-4 keyed-payload log']
                lengths = [p['length'] for e in tx if e['kind'] == 'P4 long data' for p in e['payloads']]
                self.assertEqual(lengths, extra['txlong'])
                self.assertEqual(manifest['p4_receive_attribution']['matched_frames'], extra['matched'])
                self.assertEqual(manifest['p4_original_long_frames']['count'], extra['longs'])
            import logbook_spectra
            self.assertEqual(logbook_spectra.index()[entry_id]['clock'], logbook_spectra.clock(manifest))

    def test_december_23_evening_evidence_shows_each_exchange(self):
        def read(entry_id):
            with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
                text = {name: archive.read(name).decode() for name in archive.namelist()}
            for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, ''.join(text.values()))
            return json.loads(text['events.json']), json.loads(text['manifest.json'])
        def stream(events, direction):
            return b''.join(bytes.fromhex(p['hex']) for e in events if e['direction'] == direction
                            for p in e.get('payloads') or [])
        import logbook_spectra
        for entry_id, count, verified, summary, samples, proposal in (
            ('2026-12-23-195320-n5tw-vara', 30, 8, '1 sent', 3751936, None),
            ('2026-12-23-195641-n5tw-ardop', 144, 59, '2 sent · link closed', 18048000, None),
            ('2026-12-23-200547-ve3kpg-pactor-4', 177, 35, '1 sent', 6477568, None),
            ('2026-12-23-213421-w7owo-ardop-burst', 47, 32, '1 sent · link closed', 14784000, b'0XPXKRWXRROQ'),
            ('2026-12-23-222717-k0si-ardop', 123, 51, '1 sent · link closed', 16732800, b'ZCJ46C44BVNJ'),
            ('2026-12-23-223351-k4msu-pactor-3', 701, 174, '1 sent · link closed', 11249792, None),
            ('2026-12-24-012243-ws8eoc-pactor-4', 568, 57, '1 sent · destination receipt confirmed', 30119424, None),
            ('2026-12-24-013427-ws8eoc-pactor-3', 762, 201, '1 sent', 29998592, b'S1HXCX6D9J8V'),
        ):
            with self.subTest(entry=entry_id):
                events, manifest = read(entry_id)
                self.assertEqual((len(events), sum('CRC pass' in e.get('status', '') for e in events)), (count, verified))
                self.assertAlmostEqual(manifest['duration_s'], samples/48000, places=4)
                self.assertEqual(manifest['comparison']['original_summary'], summary)
                self.assertEqual(logbook_spectra.index()[entry_id]['clock'], logbook_spectra.clock(manifest))
                if proposal:
                    self.assertIn(proposal, stream(events, 'tx'))

    def test_december_24_evidence_shows_each_exchange(self):
        import logbook_spectra
        for entry_id, count, verified, summary, samples, proposal in (
            ('2026-12-24-055613-k4msu-pactor-4', 280, 39, '1 sent', 13797120, None),
            ('2026-12-24-060206-k4msu-pactor-3', 466, 127, '1 sent · link closed', 17633792, b'2FDLZ67LV2CV'),
            ('2026-12-24-064947-k4msu-pactor-3', 225, 56, '1 sent', 7287296, b'9IQ92MFD1TV5'),
            ('2026-12-24-065751-n5tw-ardop-burst', 61, 46, '1 sent · link closed', 21052800, b'LH1OBJOBL1DF'),
            ('2026-12-24-141152-n5tw-ardop-burst', 43, 37, '1 sent · 1 received · link closed', 3902400, b'OHKAZ3JFKKOV'),
            ('2026-12-24-141407-n5tw-ardop-burst', 39, 33, '1 sent · link closed', 7176000, b'UFC9Z1WZ4HOV'),
            ('2026-12-24-141755-n5tw-ardop-burst', 51, 42, '1 sent · link closed', 17395200, b'8JIBH3WMFU7S'),
            ('2026-12-24-142728-n5tw-ardop-burst', 62, 55, '1 sent · link closed', 17563200, b'8YA49FFXPSYW'),
            ('2026-12-24-143552-n5tw-ardop-burst', 51, 44, '1 sent · link closed', 13944000, b'RQ84YOZWSBIE'),
            ('2026-12-24-150819-n5tw-ardop-burst', 57, 48, '1 sent · link closed', 20361600, b'58Y1OSE9027C'),
            ('2026-12-24-173131-n5tw-ardop-burst', 57, 53, '1 sent · 1 received · link closed', 16665600, b'I5RYTIN2DP5V'),
            ('2026-12-24-174843-w6ids-ardop-burst', 27, 21, '1 sent · link closed', 2942400, b'R5TIDI0SBTXO'),
            ('2026-12-24-175041-w6ids-ardop-burst', 43, 29, '1 sent · link closed', 8769600, b'FKXD8MXKOPKP'),
            ('2026-12-24-175748-n0lcr-1-ardop', 99, 8, '1 sent · link closed', 12460800, None),
            ('2026-12-24-180543-ns0a-ardop-burst', 37, 24, '1 sent · link closed', 3225600, b'BUZMLPS1CQUX'),
            ('2026-12-24-180757-ns0a-ardop-burst', 30, 21, '1 sent · link closed', 3888000, b'L1J389ZCKHT1'),
            ('2026-12-24-181014-ns0a-ardop-burst', 43, 36, '1 sent · link closed', 10080000, b'JFWLYMZ0972P'),
            ('2026-12-24-203612-ns0a-ardop-burst', 32, 22, '1 sent · link closed', 7166400, b'U19XJCG9IS6T'),
            ('2026-12-24-205606-ns0a-ardop-burst', 36, 29, '1 sent · link closed', 10195200, b'UUR3NOD2ZG1Q'),
            ('2026-12-24-210035-ns0a-ardop-burst', 77, 61, '1 sent · link closed', 35500800, b'LKK94K3VOA02'),
        ):
            with self.subTest(entry=entry_id):
                with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
                    raw = {n: archive.read(n).decode() for n in archive.namelist()}
                events, manifest = json.loads(raw['events.json']), json.loads(raw['manifest.json'])
                self.assertEqual((len(events), sum('CRC pass' in e.get('status', '') for e in events)), (count, verified))
                self.assertAlmostEqual(manifest['duration_s'], samples/48000, places=4)
                self.assertEqual(manifest['comparison']['original_summary'], summary)
                self.assertEqual(logbook_spectra.index()[entry_id]['clock'], logbook_spectra.clock(manifest))
                sent = [bytes.fromhex(p['hex']) for e in events if e['direction'] == 'tx' for p in e.get('payloads') or []]
                if proposal:
                    self.assertIn(proposal, b''.join(sent))
                burst = [e for e in events if e.get('burst')]
                self.assertEqual(any(e['burst']['step'] == 'accept' for e in burst), entry_id.endswith('burst'))
                for e in burst:
                    self.assertEqual(e['direction'], 'tx' if e['burst']['sender'] == 'W9SSJ' else 'rx')

    def test_burst_contacts_with_mail_both_ways_keep_every_byte(self):
        for entry_id, theirs, ours, proposal in (
            ('2026-12-24-141152-n5tw-ardop-burst', 1374, 1830, b'FC EM PQEUAIESX1X9 1251 933 0\r'),
            ('2026-12-24-173131-n5tw-ardop-burst', 1209, 17445, b'FC EM D24E73M4OWON 1791 874 0\r'),
            ('2026-12-25-212308-n5tw-ardop-burst', 1438, 33967, b'FC EM R422WQPS8GSN 2022 970 0\r'),
        ):
            with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
                events = json.loads(archive.read('events.json'))
            for direction, total in (('rx', theirs), ('tx', ours)):
                stream = b''
                words = {p['position']: bytes.fromhex(p['hex']) for e in events if e['direction'] == direction and e.get('burst')
                         for p in e.get('payloads') or []}
                for position in sorted(words):
                    self.assertLessEqual(position, len(stream))
                    stream = stream[:position]+words[position]+stream[position+len(words[position]):]
                self.assertEqual(len(stream), total)
                if direction == 'rx':
                    self.assertIn(proposal, stream)

    def test_december_25_to_27_evidence_shows_each_exchange(self):
        import logbook_spectra
        for entry_id, count, verified, summary, samples, theirs, ours, proposal in (
            ('2026-12-25-212308-n5tw-ardop-burst', 69, 54, '1 sent · 1 received · link closed', 17961600, 1438, 33967, b'FC EM ZF2VJSL2M0WG 33507 33535 0\r'),
            ('2026-12-25-214103-n5tw-ardop-burst', 183, 169, '1 sent · link closed', 82252800, 138, 42232, b'FC EM OE9LRTQ2O55A 41699 41741 0\r'),
            ('2026-12-25-221108-n5tw-ardop-burst', 65, 53, '1 received', 10948800, 42600, 68, b'FC EM WUCPJMBQQRQI 42099 41945 0\r'),
            ('2026-12-25-223610-n5tw-ardop-burst', 78, 56, '1 received · link closed', 27091200, 42603, 71, b'FC EM WUCPJMBQQRQI 42099 41945 0\r'),
            ('2026-12-25-225958-ns0a-ardop-burst', 65, 53, '1 sent · link closed', 20644800, 201, 42233, b'FC EM 00R2ZJPVDK16 41712 41742 0\r'),
            ('2026-12-26-164218-n5tw-ardop-burst', 72, 59, '1 sent · link closed', 22512000, 235, 42233, b'FC EM AYFN71DI4ZSU 41699 41742 0\r'),
            ('2026-12-26-165215-n5tw-ardop-burst', 46, 36, '1 sent · link closed', 13872000, 293, 11220, b'FC EM X2W37KKWZ8TD 10980 10975 0\r'),
            ('2026-12-26-171909-ku0hn-10-data2g', 28, 26, '1 sent · link closed', 5311232, 86, 4998, b'FC EM I0ZJNNCUPUI1 4842 4794 0\r'),
            ('2026-12-26-172147-ku0hn-10-data2g', 47, 46, '1 sent · link closed', 17457920, 86, 33972, b'FC EM WOT4THN5O40B 33519 33536 0\r'),
            ('2026-12-26-174414-ku0hn-10-mercury', 42, 37, '1 sent · link closed', 11947520, 86, 4988, b'FC EM 1TQET61K30U5 4845 4783 0\r'),
            ('2026-12-26-181346-ku0hn-10-data2g', 45, 45, '1 sent', 16099584, 86, 33980, b'FC EM 1UQYIDDQ0JQI 33524 33544 0\r'),
            ('2026-12-26-191739-ku0hn-10-data2g', 22, 22, '1 sent · link closed', 7016960, 86, 4986, b'FC EM 4QGKG6TDBGWG 4842 4782 0\r'),
            ('2026-12-26-192049-ku0hn-10-mercury', 41, 34, '1 sent · link closed', 17671424, 86, 4997, b'FC EM LHFHMA2OVULV 4845 4792 0\r'),
            ('2026-12-26-192749-ku0hn-10-data2g', 69, 69, '1 sent · link closed', 30328320, 86, 42247, b'FC EM E1CLCRI5TEX5 41711 41747 0\r'),
            ('2026-12-27-172403-ns0a-ardop-burst', 49, 44, '1 sent · link closed', 13291200, 201, 17450, b'FC EM VSR51NYK6XCM 17141 17155 0\r'),
            ('2026-12-27-173226-w6ids-ardop-burst', 64, 43, '1 sent · link closed', 13262400, 238, 17456, b'FC EM 3J77OW5ILG0M 17144 17159 0\r'),
            ('2026-12-27-173811-n5tw-ardop-burst', 47, 42, '1 sent · link closed', 14784000, 235, 17450, b'FC EM XG60KU36D3DZ 17144 17155 0\r'),
            ('2026-12-27-174429-ns0a-ardop-burst', 45, 37, '1 sent · link closed', 13612800, 165, 9153, b'FC EM WF8V9AVDJA1R 8953 8926 0\r'),
            ('2026-12-27-175023-w6ids-ardop-burst', 55, 43, '1 sent · link closed', 15456000, 202, 9177, b'FC EM U2R5CEDVXTRG 8956 8948 0\r'),
            ('2026-12-27-180054-ns0a-ardop-burst', 46, 39, '1 sent · link closed', 14707200, 165, 17459, b'FC EM HW3ZPF402PJP 17151 17164 0\r'),
            ('2026-12-27-180705-w6ids-ardop-burst', 47, 39, '1 sent · link closed', 12662400, 202, 17462, b'FC EM GV71L9IAOP0I 17154 17165 0\r'),
            ('2026-12-27-181243-n5tw-ardop-burst', 55, 48, '1 sent · link closed', 17476800, 138, 17472, b'FC EM 2LR9PUEQDK80 17170 17177 0\r'),
        ):
            with self.subTest(entry=entry_id):
                with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
                    events, manifest = (json.loads(archive.read(n)) for n in ('events.json', 'manifest.json'))
                self.assertEqual((len(events), sum('CRC pass' in e.get('status', '') for e in events)), (count, verified))
                self.assertAlmostEqual(manifest['duration_s'], samples/48000, places=4)
                self.assertEqual(manifest['comparison']['original_summary'], summary)
                self.assertEqual(logbook_spectra.index()[entry_id]['clock'], logbook_spectra.clock(manifest))
                exchange = b''
                for direction, total in (('rx', theirs), ('tx', ours)):
                    stream = b''
                    words = {(p['position'], bytes.fromhex(p['hex'])) for e in events if e['direction'] == direction and e.get('burst')
                             for p in e.get('payloads') or []}
                    for position, raw in sorted(words):
                        self.assertLessEqual(position, len(stream))
                        stream = stream[:position]+raw+stream[position+len(raw):]
                    self.assertEqual(len(stream), total)
                    exchange += stream
                self.assertIn(proposal, exchange)

    def test_december_26_chicago_evening_mail_streams(self):
        import logbook_pages as pages
        import logbook_spectra

        entries = {e['id']: e for e in catalogue.load()['entries']}
        for ident, width, dial, samples, sent, received, mid, tx, rx in (
            ('2026-12-26-194214-ku0hn-10-data2g', 500, 7101300, 10656768, 1, 0, 'HPRGE8EOSYDG', 4985, 86),
            ('2026-12-27-000823-kg9ni-2-aether-hf', 500, 3596000, 7383040, 1, 0, 'kzsixa7t7hcqn26avhta', 518, 87),
            ('2026-12-27-005003-kg9ni-2-aether-hf', 2300, 3586000, 30882816, 0, 1, 'amo5cemtwqbam6davzaq', 184, 3309),
            ('2026-12-27-015527-ku0hn-10-data2g', 500, 3596000, 27049728, 1, 0, 'PANDRON7UXDN', 4985, 86),
            ('2026-12-27-021417-k7ek-10-data2g', 2300, 3593000, 19815424, 1, 0, 'U5L58RJFJ2Y1', 1824, 85),
            ('2026-12-27-022401-k7ek-10-data2g', 2300, 3593000, 17506560, 1, 0, 'PBQO535FIKKZ', 5000, 85),
            ('2026-12-27-045802-kk4oda-1-aether-hf', 500, 3590000, 40668928, 1, 0, 'pja4a46w5hb7n2mg25va', 1624, 87),
        ):
            with self.subTest(entry=ident), zipfile.ZipFile(evidence.ROOT/(ident+'.zip')) as archive:
                entry = entries[ident]
                events = json.loads(archive.read('events.json'))
                manifest = json.loads(archive.read('manifest.json'))
                rp = ident.endswith('aether-hf')
                self.assertEqual(entry['activity'], 'RadioPost mail' if rp else 'Winlink mail')
                self.assertEqual((manifest['protocol'], manifest['bw_hz']), ('Aether HF' if rp else 'Data2G', width))
                self.assertEqual(entry['dial_hz'], dial)
                self.assertEqual(entry['transcript_facts'], dict(sent=[mid]*sent, received=[mid]*received,
                                                               close='015527' not in ident))
                self.assertEqual(entry['audio_selection']['last_sample'], samples)
                self.assertAlmostEqual(manifest['duration_s'], samples/48000, places=5)
                self.assertEqual(logbook_spectra.index()[ident]['clock'], logbook_spectra.clock(manifest))
                self.assertEqual(manifest['recording']['transmit_mix']['recording_index_sha256'],
                                 entry['audio_selection']['recording_index_sha256'])
                self.assertEqual(entry['assets'][0]['sha256'], manifest['recording']['listening_sha256'])
                self.assertEqual(catalogue.public_entry(entry, manifest)['outcomeFacts']['kind'], 'mail')
                page = pages.shell(entry, pages.manifest_for(entry))
                self.assertIn(mid, page)
                self.assertNotRegex(page, r'/(?:Users|private)/|operator-data|password')
                self.assertEqual({e['direction'] for e in events}, {'tx', 'rx'})
                streams = {}
                for direction, size in (('tx', tx), ('rx', rx)):
                    stream = b''
                    for event in events:
                        if event['direction'] != direction:
                            continue
                        if direction == 'tx':
                            self.assertEqual(event['acquisition']['lane'], 'submitted-tx')
                        for block in event.get('payloads', []):
                            at, raw = block['position'], bytes.fromhex(block['hex'])
                            self.assertIn(block['hex'], page)
                            self.assertLessEqual(at, len(stream))
                            self.assertEqual(stream[at:at+len(raw)], raw[:len(stream)-at])
                            stream = stream[:at]+raw+stream[at+len(raw):]
                    self.assertEqual(len(stream), size)
                    streams[direction] = stream
                if rp:
                    self.assertIn('RadioPost MSG', page)
                    self.assertIn('RadioPost RECEIPT', page)
                    self.assertNotIn('Winlink', page)
                    self.assertEqual(entry['outcome']['delivered'], sent)
                    self.assertIn('gateway receipt' if sent else '1 received', page)
                else:
                    self.assertIn(b'FC EM '+mid.encode(), streams['tx'])
                    self.assertTrue(streams['tx'].endswith(b'FQ\r'))
                    self.assertTrue(streams['rx'].endswith(b'FF\r'))

    def test_data2g_bursts_name_their_sender_signal_and_result(self):
        with zipfile.ZipFile(evidence.ROOT/'2026-12-26-171909-ku0hn-10-data2g.zip') as archive:
            events, manifest = (json.loads(archive.read(n)) for n in ('events.json', 'manifest.json'))
        self.assertEqual((manifest['protocol'], manifest['bw_hz']), ('Data2G', 2300))
        self.assertEqual({e['direction'] for e in events}, {'tx', 'rx'})
        self.assertTrue(all(e['waveform'].startswith(f"{e['burst']['width_hz']} Hz · ") for e in events))
        self.assertEqual({e['burst'].get('sender') for e in events if e['direction'] == 'tx'}, {'W9SSJ'})
        mail, = (e for e in events if e['summary'].startswith('bytes 102–4995 of 4998 · the whole mail message'))
        self.assertEqual((mail['kind'], mail['direction'], mail['waveform']),
                         ('Data · 4894 bytes', 'tx', '2300 Hz · 16-point · rate 2/3 · 16 data parts in 10.6 s'))
        unread = [e for e in events if e['burst']['step'] == 'control']
        self.assertEqual([(e['direction'], e['status']) for e in unread], [('rx', 'session heading read; content CRC failed')]*2)

    def test_mercury_transmissions_name_their_sender_signal_and_result(self):
        with zipfile.ZipFile(evidence.ROOT/'2026-12-26-174414-ku0hn-10-mercury.zip') as archive:
            events, manifest = (json.loads(archive.read(n)) for n in ('events.json', 'manifest.json'))
        self.assertEqual((manifest['protocol'], manifest['bw_hz']), ('Mercury', 500))
        self.assertEqual({(e['direction'], e['burst'].get('sender')) for e in events}, {('tx', 'W9SSJ'), ('rx', 'KU0HN-10')})
        self.assertFalse([e for e in events if e['burst']['step'] == 'control' or 'failed' in e['status']])
        rounds = [e['kind'] for e in events if e['waveform'] == '560 Hz · 16-point · rate 2/3 · 9 frames in 21.0 s']
        self.assertEqual(rounds, ['Data · 1896 bytes', 'Data · 1944 bytes'])
        self.assertEqual([e['summary'] for e in events[-2:]], ['agrees; the link is closed', 'W9SSJ identifies in CW'])

    def test_burst_frames_are_named_and_carry_the_whole_exchange(self):
        with zipfile.ZipFile(evidence.ROOT/'2026-12-23-213421-w7owo-ardop-burst.zip') as archive:
            events, manifest = (json.loads(archive.read(n)) for n in ('events.json', 'manifest.json'))
        self.assertEqual((manifest['protocol'], manifest['bw_hz']), ('ARDOP', 500))
        burst = [e for e in events if e['kind'].startswith('Burst')]
        self.assertEqual([burst[0]['kind'], burst[1]['kind'], burst[-2]['kind'], burst[-1]['kind']],
                         ['Burst offer', 'Burst offer accepted', 'Burst closing link', 'Burst link closed'])
        self.assertEqual([e['direction'] for e in burst[:2]+burst[-2:]], ['tx', 'rx', 'tx', 'rx'])
        self.assertTrue(all(e['direction'] in ('tx', 'rx') for e in burst))
        for direction, total, ending in (('tx', 598, b'FQ\r'), ('rx', 200, b'FF\r')):
            words = {p['position']: bytes.fromhex(p['hex']) for e in burst if e['direction'] == direction
                     for p in e.get('payloads') or []}
            stream = b''
            for position in sorted(words):
                self.assertLessEqual(position, len(stream) if direction == 'tx' else total)
                stream = stream[:position]+words[position]
            self.assertTrue(stream.endswith(ending))
            if direction == 'tx':
                self.assertEqual(len(stream), total)
                self.assertIn(b'FC EM 0XPXKRWXRROQ 602 445 0\r', stream)
        self.assertTrue(all(e['summary'] and e['anatomy'] and e['burst']['sender'] for e in burst))
        self.assertEqual([e['status'] for e in burst if e['burst']['step'] == 'data' and e['direction'] == 'rx'],
                         ['session heading read; data read with the repeat at 76.1 s', 'CRC pass after combining two copies',
                          'CRC pass', 'session heading read; data CRC failed', 'session heading read; data CRC failed', 'CRC pass'])
        self.assertEqual([e['burst']['received'] for e in burst if e['kind'] in ('Burst closing link', 'Burst link closed')],
                         [200, 598])
        self.assertFalse([e for e in events if e['status'] == 'header candidate'])

    def test_december_18_afternoon_evidence_retains_uncensored_payloads(self):
        for entry_id, count, verified, summary, last_sample, extra in (
            ('2026-12-18-160011-k4msu-pactor-4', 1237, 99, '1 sent · 1 received · link ended by operator', 33777152, {'txlong': [69, 69, 39, 39, 40, 40, 69, 69, 141, 141, 203, 203, 514, 514, 514, 1031, 1031, 1031, 1031, 514, 514, 514, 14], 'matched': 63, 'longs': 4}),
            ('2026-12-18-164907-ws8eoc-pactor-3', 166, 43, '1 sent · destination receipt confirmed · link closed', 4618752, {'rx': 18, 'tx': 26, 'rxlen': 276, 'rxsha': '4fb6660ac8169bbdf29ebad8a3e0b6c28cd8c2edfa6c459631d9b7e948fc2756', 'txlen': 5616, 'txsha': '966c2be687f4358b4990c36916c9c65c5bf2219ce8d60659424ccb7768458f5d', 'peerFS': True, 'peerFQ': True}),
            ('2026-12-18-165421-ve3kpg-pactor-3', 587, 175, '1 sent · 1 received · destination receipt confirmed · close unconfirmed', 26271488, {'rx': 83, 'tx': 85, 'rxlen': 9737, 'rxsha': 'bee037bf489867d9580c0969c7dd95931fd947d47c113ff8aa8b9f539631753e', 'txlen': 6555, 'txsha': '88bc5236933f3128c37b7886233b9f587b6f787240b86253b71a3f92904ab7b4', 'peerFS': True, 'peerFQ': True}),
            ('2026-12-18-170928-ws8eoc-pactor-3', 344, 101, '1 sent · 1 received · destination receipt confirmed · close unconfirmed', 14696064, {'rx': 56, 'tx': 49, 'rxlen': 10127, 'rxsha': '9d97159f35ff214d0f23c75a1a70c254878ba11787a974c53646b9d686397cd9', 'txlen': 8306, 'txsha': '62af7479f92d9e7d0918d6c707be5968c661b1248cb332273f87e44a14ab8f61', 'peerFS': True, 'peerFQ': True}),
            ('2026-12-18-173938-ve3kpg-pactor-3', 267, 75, '1 sent · 1 received · destination receipt confirmed · close unconfirmed', 9776128, {'rx': 34, 'tx': 43, 'rxlen': 6138, 'rxsha': '7d629961100cb78fac00fbac54a4fb3f8cdac2ee2dc2c56d1ddfa0837398ff2a', 'txlen': 5721, 'txsha': '3d184428a15f6907cf307034c2e0c8b9ab98e9b2c8db12c0c0459f51e7250b88', 'peerFS': True, 'peerFQ': True}),
            ('2026-12-18-174701-ws8eoc-pactor-3', 285, 90, '1 sent · 1 received · destination receipt confirmed · link closed', 10914048, {'rx': 45, 'tx': 45, 'rxlen': 7842, 'rxsha': '600f27fb41dd1eae2045b4141608aa1025e619c8e52351369997f596f43a9b41', 'txlen': 4441, 'txsha': '2070730480c6e3e7bd772d107746744638712c88faddd43cf509222845f004b6', 'peerFS': True, 'peerFQ': True}),
        ):
            with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
                self.assertEqual(set(archive.namelist()),
                                 {'events.json', 'manifest.json', 'spectrum-strip.json'})
                events = json.loads(archive.read('events.json'))
                manifest = json.loads(archive.read('manifest.json'))
                for name in archive.namelist():
                    for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                        self.assertNotIn(forbidden, archive.read(name).decode())
            self.assertEqual((len(events), sum('CRC pass' in e.get('status', '') for e in events)),
                             (count, verified))
            self.assertAlmostEqual(manifest['duration_s'], last_sample/48000, places=4)
            self.assertEqual(manifest['comparison']['original_summary'], summary)
            for event in events:
                for payload in event.get('payloads', []):
                    self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])
            if 'rx' in extra:
                rx = sorted((e for e in events if e.get('payload_provenance') ==
                             'original received payload log'), key=lambda e: e['live_evidence']['line'])
                tx = sorted((e for e in events if e.get('origin') == 'Original PACTOR-3 keyed-payload log'),
                            key=lambda e: e['sender_evidence']['log_lines'][0])
                self.assertEqual((len(rx), len(tx)), (extra['rx'], extra['tx']))
                received = b''.join(bytes.fromhex(p['hex']) for e in rx for p in e['payloads'])
                transmitted = b''.join(bytes.fromhex(p['hex']) for e in tx for p in e['payloads'])
                self.assertEqual((len(received), hashlib.sha256(received).hexdigest()),
                                 (extra['rxlen'], extra['rxsha']))
                self.assertEqual((len(transmitted), hashlib.sha256(transmitted).hexdigest()),
                                 (extra['txlen'], extra['txsha']))
                self.assertIn(b'FS Y\r', received)
                self.assertTrue(all(e['direction'] == 'tx' and 'CRC pass' not in e['status'] for e in tx))
            else:
                tx = [e for e in events if e.get('origin') == 'Original PACTOR-4 keyed-payload log']
                lengths = [p['length'] for e in tx if e['kind'] == 'P4 long data' for p in e['payloads']]
                self.assertEqual(lengths, extra['txlong'])
                self.assertEqual(manifest['p4_receive_attribution']['matched_frames'], extra['matched'])
                self.assertEqual(manifest['p4_original_long_frames']['count'], extra['longs'])
            import logbook_spectra
            self.assertEqual(logbook_spectra.index()[entry_id]['clock'], logbook_spectra.clock(manifest))

    def test_ve3kpg_robust_p3_keeps_original_bytes_and_partial_outcome(self):
        entry_id = '2026-12-18-062728-ve3kpg-pactor-3'
        with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
            self.assertEqual(set(archive.namelist()),
                             {'events.json', 'manifest.json', 'spectrum-strip.json'})
            events = json.loads(archive.read('events.json'))
            manifest = json.loads(archive.read('manifest.json'))
            for name in archive.namelist():
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                    self.assertNotIn(forbidden, archive.read(name).decode())
        self.assertAlmostEqual(manifest['duration_s'], 22672000/48000, places=6)
        self.assertEqual(manifest['comparison']['original_summary'],
                         '1 sent · partial receive · link dropped')
        self.assertEqual(manifest['live_evidence']['clock_offset_s'], 0)
        rx = sorted((e for e in events if e.get('payload_provenance') ==
                     'original received payload log'), key=lambda e:e['live_evidence']['line'])
        tx = [e for e in events if e.get('origin') == 'Original PACTOR-3 keyed-payload log']
        self.assertEqual(len(rx), manifest['original_payloads']['received'])
        self.assertEqual(len(tx), manifest['original_payloads']['transmitted'])
        received = b''.join(bytes.fromhex(p['hex']) for e in rx for p in e['payloads'])
        # Exact hashes cover integer payload bytes, never floating point samples.
        self.assertEqual((len(rx), len(tx), len(received)), (69, 62, 8272))
        self.assertEqual(hashlib.sha256(received).hexdigest(),
                         'acfb3e15757a40f384164f42fd9358addc517249be5f27282ddc87fe2cc768b7')
        transmitted = b''.join(bytes.fromhex(p['hex']) for e in tx for p in e['payloads'])
        self.assertEqual(len(transmitted), 5811)
        self.assertEqual(hashlib.sha256(transmitted).hexdigest(),
                         '01842366483ae284c1a21cac704acf34f4283d7a9b2cae68b761616d6d78ef1c')
        self.assertIn(b'FS Y\r', received)
        self.assertIn(b'FC EM HUTT7X0LATTE 11751 4323 0\r', received)
        self.assertNotIn(b'FF\r', received)
        self.assertTrue(all(e['direction'] == 'tx' and 'CRC pass' not in e['status'] for e in tx))
        self.assertTrue(any(e.get('evidence_type') == 'ptt' for e in events))
        for event in events:
            for payload in event.get('payloads', []):
                self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])
        entry = next(e for e in catalogue.load()['entries'] if e['id'] == entry_id)
        self.assertEqual((entry['outcome']['sent'], entry['outcome']['received'],
                          entry['outcome']['delivered'], entry['outcome']['link']),
                         (1, 0, 0, 'dropped'))
        import logbook_spectra
        image = logbook_spectra.index()[entry_id]
        self.assertEqual(image['clock'], logbook_spectra.clock(manifest))
        self.assertGreater(image['bytes'], 0)
        self.assertGreaterEqual(image['width'], 1440)

    def test_ve3kpg_p4_send_retains_true_transmitted_bytes_and_peer_ff(self):
        entry_id = '2026-12-18-054201-ve3kpg-pactor-4'
        with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
            self.assertEqual(set(archive.namelist()),
                             {'events.json', 'manifest.json', 'spectrum-strip.json'})
            events = json.loads(archive.read('events.json'))
            manifest = json.loads(archive.read('manifest.json'))
            for name in archive.namelist():
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                    self.assertNotIn(forbidden, archive.read(name).decode())
        self.assertEqual(len(events), 263)
        self.assertEqual(sum('CRC pass' in e.get('status', '') for e in events), 31)
        self.assertAlmostEqual(manifest['duration_s'], 9174784/48000, places=6)
        self.assertEqual(manifest['comparison']['original_summary'], '1 sent · close unconfirmed')
        self.assertEqual(manifest['p4_receive_attribution']['matched_frames'], 7)
        self.assertEqual(manifest['p4_original_long_frames']['count'], 6)
        tx = [e for e in events if e.get('origin') == 'Original PACTOR-4 keyed-payload log']
        lengths = [p['length'] for e in tx if e['kind'] == 'P4 long data' for p in e['payloads']]
        # Retain every real payload, including the 514-byte packet and final retry.
        self.assertEqual(lengths, [40, 40, 69, 69, 141, 141, 203, 203, 513, 514, 1031, 566, 566])
        self.assertTrue(all(e['direction'] == 'tx' and 'CRC pass' not in e['status'] for e in tx))
        tx_bytes = [bytes.fromhex(p['hex']) for e in tx for p in e['payloads']]
        rx_bytes = [bytes.fromhex(p['hex']) for e in events if e['direction'] == 'rx'
                    and e['status'] == 'CRC pass' for p in e.get('payloads', [])]
        self.assertIn(b'FQ\r', tx_bytes)
        self.assertTrue(any(p.startswith(b'FF\r') for p in rx_bytes))
        self.assertTrue(any(p.startswith(b'FS Y\r') for p in rx_bytes))
        self.assertIn(bytes.fromhex('43028949120438a68d7f1ff4284b088bdc6e88c10aa8f434ac04c1ca13c023c1791b49197190c774'), tx_bytes)
        for event in events:
            for payload in event.get('payloads', []):
                self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])

    def test_ve3kpg_second_p4_receive_retains_bytes_and_clean_close(self):
        entry_id = '2026-12-18-022455-ve3kpg-pactor-4'
        with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
            self.assertEqual(set(archive.namelist()),
                             {'events.json', 'manifest.json', 'spectrum-strip.json'})
            events = json.loads(archive.read('events.json'))
            manifest = json.loads(archive.read('manifest.json'))
            for name in archive.namelist():
                text = archive.read(name).decode()
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                    self.assertNotIn(forbidden, text)
        self.assertEqual(len(events), 513)
        self.assertEqual(sum('CRC pass' in e.get('status', '') for e in events), 45)
        self.assertEqual(manifest['live_evidence']['sha256'],
                         '2dfb61c8c137eb60ab11f178319752f8db2eddb0997fbdc8571d95a33dc56a7e')
        self.assertGreater(manifest['live_evidence']['aligned_records'], 0)
        self.assertEqual(manifest['p4_receive_attribution']['matched_frames'], 23)
        self.assertEqual(manifest['p4_original_long_frames']['count'], 11)
        self.assertEqual(sum(e['kind'] == 'P4 long data' for e in events), 11)
        self.assertAlmostEqual(manifest['duration_s'], 16883072/48000, places=6)
        self.assertEqual(manifest['comparison']['original_summary'], '2 received · link closed')
        payloads = [bytes.fromhex(p['hex']) for e in events if e['direction'] == 'rx'
                    for p in e.get('payloads', [])]
        self.assertIn(bytes.fromhex('014657696e6c696e6b205765646e657364617920526f73746572205075626c'), payloads)
        self.assertIn(bytes.fromhex('0101010002fa93bf4e050000ecf57a1c7c6d6713137de4ed78ef38bdff370ba399cb61fb403e3858'), payloads)
        self.assertTrue(any(e['kind'] == 'P4 normal-short data' and e['direction'] == 'rx'
                            and e['status'] == 'CRC pass' for e in events))
        self.assertTrue(any(e['kind'] == 'P4 long data' and e['direction'] == 'rx'
                            and e['status'] == 'CRC pass' for e in events))
        for event in events:
            for payload in event.get('payloads', []):
                self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])

    def test_ve3kpg_full_p4_receive_snapshot_retains_uncensored_bytes(self):
        entry_id = '2026-12-18-015200-ve3kpg-pactor-4'
        with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
            self.assertEqual(set(archive.namelist()),
                             {'events.json', 'manifest.json', 'spectrum-strip.json'})
            events = json.loads(archive.read('events.json'))
            manifest = json.loads(archive.read('manifest.json'))
            for name in archive.namelist():
                text = archive.read(name).decode()
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                    self.assertNotIn(forbidden, text)
        self.assertEqual(len(events), 530)
        self.assertEqual(sum('CRC pass' in e.get('status', '') for e in events), 84)
        self.assertEqual(manifest['live_evidence']['sha256'],
                         'c13119d20bf6fc6c36659955851e57d18369aaeb9a72d4b95dd1dc33b0fc9402')
        self.assertGreater(manifest['live_evidence']['aligned_records'], 0)
        self.assertEqual(manifest['p4_receive_attribution']['matched_frames'], 69)
        self.assertAlmostEqual(manifest['duration_s'], 16374912/48000, places=6)
        self.assertEqual(manifest['comparison']['original_summary'], '1 received · close unconfirmed')
        payloads = [bytes.fromhex(p['hex']) for e in events if e['direction'] == 'rx'
                    for p in e.get('payloads', [])]
        self.assertIn(b';PM: W9SSJ 22LUY016EUUJ 4322 sa', payloads)
        self.assertIn(bytes.fromhex('01144677643a206c6f72656d2074657374203200300002fa1523e72d0000ec'),
                      payloads)
        self.assertIn(bytes.fromhex('f57a1c7c6d66fb03b1e1f2ef37bc2e8df5aeb6672d87ed00f8c604ef2bdd6eeeebd3d2e1e0d6e261'),
                      payloads)
        self.assertTrue(any(e['kind'] == 'P4 normal-short data' and e['direction'] == 'rx'
                            and e['status'] == 'CRC pass' for e in events))
        for event in events:
            for payload in event.get('payloads', []):
                self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])

    def test_ws8eoc_send_snapshot_retains_uncensored_partial_receive_bytes(self):
        entry_id = '2026-12-17-184244-ws8eoc-pactor-3'
        with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
            self.assertEqual(set(archive.namelist()),
                             {'events.json', 'manifest.json', 'spectrum-strip.json'})
            events = json.loads(archive.read('events.json'))
            manifest = json.loads(archive.read('manifest.json'))
            for name in archive.namelist():
                text = archive.read(name).decode()
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                    self.assertNotIn(forbidden, text)
        self.assertEqual(len(events), 182)
        self.assertEqual(sum('CRC pass' in e.get('status', '') for e in events), 121)
        self.assertEqual(manifest['live_evidence']['sha256'],
                         '07220eb8f6db0654aad3edce8a2d2e022cc34ccb096a90e05bbb1608323e6fcd')
        self.assertGreater(manifest['live_evidence']['aligned_records'], 0)
        self.assertTrue(manifest['sender_attribution']['aligned'])
        self.assertAlmostEqual(manifest['duration_s'], 27693056/48000, places=6)
        payloads = [bytes.fromhex(p['hex']) for e in events if e['direction'] == 'rx'
                    for p in e.get('payloads', [])]
        self.assertIn(b'.com Fwd: lorem test 2\rFS Y\r', payloads)
        self.assertIn(bytes.fromhex('6c6f72656d2074657374203200300002fa1c7523e72d0000ecf57a1c7c6d66fb03b1e1f2'),
                      payloads)
        for event in events:
            for payload in event.get('payloads', []):
                self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])

    def test_k4msu_snapshot_retains_wednesday_receive_bytes_and_capture_binding(self):
        entry_id = '2026-12-17-154609-k4msu-pactor-3'
        with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
            self.assertEqual(set(archive.namelist()),
                             {'events.json', 'manifest.json', 'spectrum-strip.json'})
            events = json.loads(archive.read('events.json'))
            manifest = json.loads(archive.read('manifest.json'))
            for name in archive.namelist():
                text = archive.read(name).decode()
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                    self.assertNotIn(forbidden, text)
        self.assertEqual(len(events), 132)
        self.assertEqual(sum('CRC pass' in e.get('status', '') for e in events), 88)
        self.assertEqual(manifest['live_evidence']['sha256'],
                         'e2d216883652eb49002efab032e26030177c696d18debf60e516af8941c294ee')
        self.assertEqual(manifest['live_evidence']['aligned_records'], 94)
        self.assertTrue(manifest['sender_attribution']['aligned'])
        self.assertAlmostEqual(manifest['duration_s'], 13078528/48000, places=6)
        self.assertEqual({e['level'] for e in events if e['direction'] == 'rx'
                          and e.get('protocol') == 'PACTOR-3' and e.get('level') is not None},
                         {1, 2})
        payloads = [bytes.fromhex(p['hex']) for e in events if e['direction'] == 'rx'
                    for p in e.get('payloads', [])]
        self.assertIn(b' PPON2H0WWBHY 634 KN4LQN@winlink.org', payloads)
        self.assertIn(b' Winlink Wednesday Net Confirmation ', payloads)
        self.assertIn(b'IX 1961 KN4LQN@winlink.org Welcome to Winlink Wednesday!\r'
                      b'FC EM PPON2H0WWBHY 1133 634 0\rFC EM 2Y04QA3BZQIX 3616 1961 ', payloads)
        self.assertTrue(any(b'Welcome to Winlink Wednesday!\x000\x00\x02' in p for p in payloads))
        close = next(e for e in events if e.get('live_evidence', {}).get('line') == 4214)
        self.assertEqual((close['direction'], close['frame_type'], close['crc_verdict']),
                         ('rx', 'changeover', 'pass'))
        for event in events:
            for payload in event.get('payloads', []):
                self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])

    def test_ws8eoc_snapshot_retains_real_receive_bytes_and_capture_binding(self):
        entry_id = '2026-12-17-151842-ws8eoc-pactor-3'
        with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
            self.assertEqual(set(archive.namelist()),
                             {'events.json', 'manifest.json', 'spectrum-strip.json'})
            events = json.loads(archive.read('events.json'))
            manifest = json.loads(archive.read('manifest.json'))
            for name in archive.namelist():
                text = archive.read(name).decode()
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                    self.assertNotIn(forbidden, text)
        self.assertEqual(len(events), 102)
        self.assertEqual(sum('CRC pass' in e.get('status', '') for e in events), 55)
        self.assertEqual(manifest['live_evidence']['sha256'],
                         'fad094bd79df15103f90b2d84c6cf71b0aebba1636bbf3889c1aeda441ec4658')
        self.assertEqual(manifest['live_evidence']['aligned_records'], 63)
        self.assertTrue(manifest['sender_attribution']['aligned'])
        self.assertAlmostEqual(manifest['duration_s'], 9539200/48000, places=6)
        self.assertEqual({e['level'] for e in events if e['direction'] == 'rx'
                          and e.get('protocol') == 'PACTOR-3' and e.get('level') is not None},
                         {1, 2, 3, 4})
        payloads = [bytes.fromhex(p['hex']) for e in events if e['direction'] == 'rx'
                    for p in e.get('payloads', [])]
        self.assertIn(b'FQ\r', payloads)
        self.assertIn(b'.com lorem test 2\rFC EM V11CX5FTG5JQ', payloads)
        self.assertIn(b' V11CX5FTG5JQ 4247 saul.stjohn@gmail', payloads)
        for event in events:
            for payload in event.get('payloads', []):
                self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])

    def test_ve3kpg_snapshot_retains_real_receive_bytes_and_capture_binding(self):
        entry_id = '2026-12-16-204253-ve3kpg-pactor-4'
        with zipfile.ZipFile(evidence.ROOT/(entry_id+'.zip')) as archive:
            self.assertEqual(set(archive.namelist()),
                             {'events.json', 'manifest.json', 'spectrum-strip.json'})
            events = json.loads(archive.read('events.json'))
            manifest = json.loads(archive.read('manifest.json'))
            for name in archive.namelist():
                text = archive.read(name).decode()
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data'):
                    self.assertNotIn(forbidden, text)
        self.assertEqual(len(events), 215)
        self.assertEqual(sum('CRC pass' in e.get('status', '') for e in events), 34)
        self.assertEqual(manifest['live_evidence']['sha256'],
                         '2b4209b7d04d680226dd10271e19641bf17ff18a580e2b9ea16c315d14501935')
        self.assertTrue(manifest['sender_attribution']['aligned'])
        self.assertAlmostEqual(manifest['duration_s'], 9323904/48000, places=6)
        payloads = [bytes.fromhex(p['hex']) for e in events if e['direction'] == 'rx'
                    for p in e.get('payloads', [])]
        self.assertIn(b'FQ\r'+bytes([0x1e])*28, payloads)
        self.assertIn(b';PM: W9SSJ 6PA3SJ2KVYOH 4241 sa', payloads)
        for event in events:
            for payload in event.get('payloads', []):
                self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])

    def test_member_allowlist_rejects_paths_audio_logs_and_unselected_objects(self):
        for name in ('../events.json', '/events.json', 'data/../../events.json',
                     'arm.log', 'audio.wav', 'content/mail.b2f', 'data/notes.json'):
            self.assertIsNone(evidence.MEMBER.fullmatch(name), name)
        for name in ('manifest.json', 'events.json', 'spectrum-strip.json',
                     'data/symbols-view-00001-rx.json.gz', 'data/waterfall-00000.json.gz'):
            self.assertIsNotNone(evidence.MEMBER.fullmatch(name), name)

    def test_raster_prediction_preserves_lengths_and_every_integer_cell(self):
        import random
        random_source = random.Random(82)
        for raw, bins in [(bytes(range(256))*4,256), (bytes([255,0,255,0])*100,4),
                          (bytes(random_source.randrange(256) for _ in range(512)),16),
                          (bytes([12])*1200,24)]:
            encoded = raster_codec.pack(raw,bins)
            self.assertEqual(encoded['bytes'],len(raw))
            self.assertEqual(raster_codec.unpack(encoded),raw)
        with self.assertRaisesRegex(ValueError,'dimensions'):
            raster_codec.unpack(dict(encoded,bytes=len(raw)+1))

    def test_freezing_preserves_frame_evidence_and_display_pixels_without_detail_arrays(self):
        try:
            from freeze_logbook_evidence import freeze
        except ImportError:
            self.skipTest('Private regeneration command is not exported')
        entry=dict(id='test-freeze',session_id='one',mode='VARA',peer='W1ABC',started_utc='2026-12-06T00:00:00Z')
        entry.update(decision='admit', evidence=['test'], outcome=dict(complete=True, synthetic=False),
                     source_recording={'sha256': 'a'*64})
        events=[dict(t0=1.25,t1=2.5,status='CRC pass',kind='L2',snr_db=.123456789,
                     direction='rx',crc_verdict='pass',
                     symbols='symbols-one.json.gz',payloads=[dict(hex='00ff',bits='001101')],
                     views=dict(rx=dict(signal='symbols-view-one.json.gz',
                                        frames=[dict(status='CRC pass',symbols='symbols-one.json.gz',level=2)])))]
        pixels=bytes(range(24))*3
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir()
            (source/'manifest.json').write_text(json.dumps(dict(duration_s=3,waterfall={'bins':513},
                call=entry['peer'], started_utc=entry['started_utc'],
                recording={'url':None, **entry['source_recording']},render_counts={'events':1,'constellations':1})))
            (source/'spectrum-strip.json').write_text(json.dumps(dict(rows=24,columns=3,
                raster_base64=base64.b64encode(pixels).decode())))
            (source/'events.json').write_text(json.dumps([dict(events[0], direction='tx')]))
            self.assertIsNone(freeze(entry, source, root/'rejected.zip', lambda value, label: None))
            self.assertFalse((root/'rejected.zip').exists())
            (source/'events.json').write_text(json.dumps(events))
            first=freeze(entry,source,root/'first.zip',lambda value,label:None)
            second=freeze(entry,source,root/'second.zip',lambda value,label:None)
            self.assertEqual(first['sha256'],second['sha256'])
            self.assertEqual((first['events'],first['verified']),(1,1))
            with zipfile.ZipFile(root/'first.zip') as archive:
                self.assertEqual(set(archive.namelist()),{'manifest.json','events.json','spectrum-strip.json'})
                actual=json.loads(archive.read('events.json'))[0]
                self.assertEqual(actual['payloads'],events[0]['payloads'])
                self.assertAlmostEqual(actual['snr_db'],events[0]['snr_db'],places=8)
                self.assertEqual(actual['receiver_evidence']['rx']['frames'],[dict(status='CRC pass',level=2)])
                self.assertNotIn('symbols',actual)
                manifest=json.loads(archive.read('manifest.json'))
                self.assertIsNone(manifest['waterfall'])
                self.assertTrue(manifest['spectrum_strip'])
                self.assertFalse(manifest['detailed_signal_views'])
                strip=json.loads(archive.read('spectrum-strip.json'))
                self.assertEqual(raster_codec.unpack(strip['raster_u8']),pixels)
            self.assertEqual(exchange.spectrum(entry,manifest,source=source).shape,(24,3))

    def test_freezer_enforces_decimal_total_and_per_file_limits(self):
        try:
            from freeze_logbook_evidence import check_budget
        except ImportError:
            self.skipTest('Private regeneration command is not exported')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'one').write_bytes(b'1234')
            (root/'two').write_bytes(b'1234')
            with patch.object(evidence,'MAX_FILE_BYTES',4),patch.object(evidence,'MAX_TOTAL_BYTES',8):
                check_budget(root)
                (root/'three').write_bytes(b'1')
                with self.assertRaisesRegex(ValueError,'budget'):
                    check_budget(root)
                (root/'three').unlink()
                (root/'one').write_bytes(b'12345')
                with self.assertRaisesRegex(ValueError,'budget'):
                    check_budget(root)

    def test_archive_restores_exact_integers_bits_and_tolerant_float_measurements(self):
        entry=dict(id='test-public',session_id='capture-one',mode='VARA',peer='W1ABC',started_utc='2026-12-06T00:00:00Z')
        entry.update(decision='admit', evidence=['test'], outcome=dict(complete=True, synthetic=False),
                     source_recording={'sha256': 'a'*64})
        events=[dict(t0=1.25,t1=2.5,status='CRC pass',kind='L2',direction='rx',symbols='symbols-one.json.gz',payloads=[dict(hex='00ff')])]
        measurement=dict(i=[.123456789],q=[-.25],t=[1.25],map_base64=base64.b64encode(bytes([0,127,255])).decode())
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=root/(entry['id']+'.zip')
            with zipfile.ZipFile(archive,'w') as out:
                for name,value in {'manifest.json':dict(duration_s=3), 'events.json':events,
                                   'data/symbols-one.json.gz':measurement}.items():
                    out.writestr(name,json.dumps(value))
            digest=hashlib.sha256(archive.read_bytes()).hexdigest()
            (root/'index.json').write_text(json.dumps(dict(schema=1,entries={entry['id']:dict(binding=evidence.binding(entry),sha256=digest)})))
            with patch.object(evidence,'ROOT',root):
                target=evidence.staged(entry)
                self.assertEqual(json.loads((target/'events.json').read_text()),events)
                actual=json.loads(gzip.decompress((target/'data/symbols-one.json.gz').read_bytes()))
                self.assertEqual(base64.b64decode(actual['map_base64']),bytes([0,127,255]))
                self.assertAlmostEqual(actual['i'][0],.123456789,places=8)
                with self.assertRaisesRegex(ValueError,'binding changed'):
                    evidence.staged(dict(entry,session_id='another-capture'))
                evidence.unpack.cache_clear()
                archive.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'archive changed'):
                    evidence.staged(entry)

    def test_freeze_requires_explicit_overwrite_before_reading_inputs(self):
        script=Path(__file__).with_name('freeze_logbook_evidence.py')
        if not script.is_file():
            self.skipTest('Private regeneration command is not exported')
        result=subprocess.run([sys.executable,str(script),'--replays','/nonexistent'],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('requires --overwrite',result.stderr)

    def test_every_admitted_contact_has_a_bound_public_snapshot(self):
        entries=[e for e in catalogue.load()['entries'] if catalogue.admissible(e)]
        frozen=evidence.index()['entries']
        self.assertEqual(set(frozen),{e['id'] for e in entries})
        for entry in entries:
            self.assertEqual(frozen[entry['id']]['binding'],evidence.binding(entry))
        self.assertEqual({archive.stem for archive in evidence.ROOT.glob('*.zip')}, set(frozen))
        self.assertEqual(sum(e['events'] for e in frozen.values()),41552)
        self.assertEqual(sum(e['verified'] for e in frozen.values()),14414)
        sizes=[p.stat().st_size for p in evidence.ROOT.iterdir() if p.is_file()]
        self.assertLessEqual(sum(sizes),40_000_000)
        self.assertLessEqual(max(sizes),5_000_000)
        for entry in entries:
            source=evidence.staged(entry)
            manifest=json.loads((source/'manifest.json').read_text())
            events=json.loads((source/'events.json').read_text())
            self.assertEqual(len(events),frozen[entry['id']]['events'])
            self.assertEqual(sum('CRC pass' in e.get('status','') for e in events),frozen[entry['id']]['verified'])
            self.assertFalse(manifest['detailed_signal_views'])
            self.assertIsNone(manifest['waterfall'])
            self.assertFalse((source/'data').exists())
            if manifest['spectrum_strip']:
                self.assertEqual(exchange.spectrum(entry,manifest,source=source).shape,(24,math.ceil(manifest['duration_s'])))

    def test_n5tw_witness_retains_observations_and_attributes_supported_senders(self):
        contact = '2026-09-20-180516-n5tw-vara'
        entry = next(e for e in catalogue.load()['entries'] if e['id'] == contact)
        source = evidence.staged(entry)
        manifest = json.loads((source/'manifest.json').read_text())
        events = json.loads((source/'events.json').read_text())
        attributed = [e for e in events if e['direction'] != 'observed']
        self.assertEqual((len(events), len(attributed)), (40, 23))
        self.assertEqual(Counter(e['direction'] for e in attributed), dict(rx=16, tx=7))
        self.assertTrue(all(e['role'] == ('called' if e['direction'] == 'rx' else 'caller') for e in attributed))
        self.assertTrue(all(e['sender_evidence']['log_sha256'] == manifest['live_evidence']['sha256']
                            and e['sender_evidence']['log_lines'] for e in attributed if e['sender_evidence'].get('log_lines')))
        self.assertTrue(all(e['sender_evidence'].get('log_lines') or e['sender_evidence'].get('keyed_schedule') for e in attributed))
        self.assertAlmostEqual(manifest['sender_attribution']['clock_offset_range_s'][0], 1.19, places=2)
        self.assertEqual(manifest['comparison']['replayed_rx_frames'], 5)
        self.assertEqual([e['id'] for e in attributed if e['status'] == 'CRC pass'],
                         ['base-00012', 'base-00013', 'base-00014', 'base-00017', 'base-00036'])
        remaining = [e for e in events if e['direction'] == 'observed']
        self.assertTrue(all(e['role'] == 'unknown' and ('sender evidence unavailable' in e['attribution'] or e.get('observation_label') == 'No decoded VARA frame') for e in remaining))
        self.assertIn('TX/RX attribution', [g['panel'] for g in manifest['render_gaps']])
        self.assertEqual(manifest['two_party_attribution']['unresolved'], 1)

    def test_k0si_ardop_frames_are_attributed_from_the_submitted_transmit_lane(self):
        entry = next(e for e in catalogue.load()['entries'] if e['id'] == '2026-12-08-033246-k0si-ardop')
        source = evidence.staged(entry)
        manifest = json.loads((source/'manifest.json').read_text())
        events = json.loads((source/'events.json').read_text())
        heard = [e for e in events if e['direction'] == 'rx']
        sent = [e for e in events if e['direction'] == 'tx']
        self.assertEqual((len(heard), len(sent), len(events)), (51, 65, 116))
        self.assertTrue(all(e['role'] == 'called' and e['sender_evidence']['recording_json_sha256'] for e in heard))
        self.assertTrue(all(h['t1'] <= s['t0'] or h['t0'] >= s['t1'] for h in heard for s in sent))
        self.assertEqual(manifest['sender_attribution']['unresolved'], 0)
        self.assertNotIn('TX/RX attribution', [g['panel'] for g in manifest['render_gaps']])

    def test_curated_examples_keep_their_full_committed_replay(self):
        curated=[e for e in catalogue.load()['entries'] if catalogue.admissible(e) and e.get('replay')]
        self.assertTrue(curated)
        for entry in curated:
            source=exchange.staged(entry)
            self.assertEqual(source,exchange.ROOT/'site/examples'/entry['replay'])
            self.assertTrue(json.loads((source/'manifest.json').read_text())['waterfall'])

    def test_committed_snapshot_takes_precedence_over_implicit_private_cache(self):
        entry=dict(id='test-priority')
        with patch.dict('os.environ',{},clear=True), patch.object(evidence,'staged',return_value=Path('/derived')):
            self.assertEqual(exchange.staged(entry),Path('/derived'))
        with patch.dict('os.environ',LOGBOOK_REPLAY_DIR='/explicit'), patch.object(evidence,'staged') as public:
            self.assertIsNone(exchange.staged(entry))
            public.assert_not_called()
