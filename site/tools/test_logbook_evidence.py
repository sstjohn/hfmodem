# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Public evidence remains complete without the source tree or its decoders."""
import base64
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


class PublicEvidence(unittest.TestCase):
    def setUp(self):
        evidence.index.cache_clear()

    def tearDown(self):
        evidence.index.cache_clear()
        evidence.unpack.cache_clear()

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
        self.assertEqual(sum(e['events'] for e in frozen.values()),23953)
        self.assertEqual(sum(e['verified'] for e in frozen.values()),8635)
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
        self.assertEqual((len(events), len(attributed)), (40, 15))
        self.assertTrue(all(e['role'] == 'called' and e['direction'] == 'rx' for e in attributed))
        self.assertTrue(all(e['sender_evidence']['log_sha256'] == manifest['live_evidence']['sha256']
                            and e['sender_evidence']['log_lines'] for e in attributed))
        self.assertAlmostEqual(manifest['sender_attribution']['clock_offset_range_s'][0], 1.19, places=2)
        self.assertEqual(manifest['comparison']['replayed_rx_frames'], 5)
        self.assertEqual([e['id'] for e in attributed if e['status'] == 'CRC pass'],
                         ['base-00012', 'base-00013', 'base-00014', 'base-00017', 'base-00036'])
        remaining = [e for e in events if e['direction'] == 'observed']
        self.assertTrue(all(e['role'] == 'unknown' and 'Sender unresolved' in e['attribution'] for e in remaining))
        self.assertNotIn('TX/RX attribution', [g['panel'] for g in manifest['render_gaps']])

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
