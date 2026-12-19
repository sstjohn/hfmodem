# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Public replay transport preserves evidence, clocks and source boundaries."""
import base64
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import recorded_exchange as exchange


def requires_private_tools(*names):
    missing = [name for name in names if not (exchange.ROOT/'tools/logbook_view'/f'{name}.py').is_file()]
    return unittest.skipIf(missing, 'Private logbook tools are absent (' + ', '.join(missing) +
                           '); use the development tree to check live evidence')


requires_live_sources = requires_private_tools('pactor_live', 'vara_live')


class RecordedExchange(unittest.TestCase):
    def test_source_resolution_keeps_existing_local_locations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bases = [root, root/'captures', root/'operator-data'/'captures']
            for index, base in enumerate(bases):
                base.mkdir(parents=True, exist_ok=True)
                path = base / f'record-{index}.bin'
                path.write_bytes(b'retained input')
                entry = {'source_recording': {'path': path.name}}
                self.assertEqual(exchange.source_path(entry, root), path)
            home = root / 'home'
            captures = home / 'radio/captures'
            captures.mkdir(parents=True)
            (captures / 'station.bin').write_bytes(b'retained input')
            with patch.object(Path, 'home', return_value=home):
                entry = {'source_recording': {'path': 'station.bin', 'store': 'station-captures'}}
                self.assertEqual(exchange.source_path(entry, root), captures/'station.bin')

    @requires_live_sources
    def test_refresh_preserves_independent_replay_views_and_adds_original_rx_evidence(self):
        import sys
        sys.path.insert(0, str(exchange.ROOT/'tools/logbook_view'))
        import pactor_live
        entry=dict(id='refresh-test',session_id='capture',mode='PACTOR-3',audio_kind='rig rx')
        event=dict(id='replay-one',t0=1.0,t1=2.0,status='CRC pass',symbols='symbols-one.json.gz',
                   kind='PACTOR-3 SL1',direction='rx',protocol='PACTOR-3',identity_verified=True,
                   payloads=[dict(hex='00ff')])
        manifest=dict(waterfall={'tiles':[]},duration_s=3,bw_hz=2400,limits=[],timing='Replay clock')
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)
            exchange.dump(target/'manifest.json',manifest)
            exchange.dump(target/'events.json',[event])
            live=dict(text='',recording=target/'original.wav',kind='rig rx',sources=[],clock_binding=None)
            with patch.object(exchange,'source_path',return_value=target/'original.wav'), \
                 patch.object(exchange,'recording_clock',side_effect=lambda path:path), \
                 patch.object(pactor_live,'prepare',return_value=live):
                exchange.refresh_pactor_live(entry,target,target)
            actual=json.loads((target/'events.json').read_text())[0]
            self.assertEqual(actual['payloads'],event['payloads'])
            self.assertEqual(actual['symbols'],event['symbols'])
            self.assertEqual(actual['identity_provenance'],'replay')
            self.assertAlmostEqual(actual['t0'],1.0,places=6)
            updated=json.loads((target/'manifest.json').read_text())
            self.assertEqual(updated['frame_counts']['received'],1)
            self.assertTrue(updated['live_evidence']['missing'])

    def test_unaligned_tap_does_not_imply_local_tx_signal_is_available(self):
        entry=dict(mode='PACTOR-3')
        manifest=dict(timing='Measured clock',sources=[dict(id='rx',kind='rig rx',offset_s=0),
            dict(id='source0',kind='rig tap',offset_s=None,alignment='No packet anchors')])
        gaps=exchange.gaps(entry,manifest)
        self.assertIn('Local TX signal',{g['panel'] for g in gaps})
        self.assertIn('No packet anchors',' '.join(g['why'] for g in gaps))
        manifest['sources'][1]['offset_s']=2.5
        self.assertNotIn('Local TX signal',{g['panel'] for g in exchange.gaps(entry,manifest)})

    def test_bandwidth_comes_from_original_header_and_never_a_guessed_default(self):
        for text, expected in [('centre 7104000 (dial 7102500), BW2300',2300),
                               ('originating: W9SSJ -> AA5AF (BW500)',500),('--bw 2750',2750),
                               ('dirty fixtures/bw500-oracle/provenance.json\n== VARA mail, BW2300',2300)]:
            self.assertEqual(exchange.vara_bandwidth(text),expected)
        for text in ('no bandwidth retained','BW500 then BW2300'):
            with self.assertRaisesRegex(ValueError,'missing or ambiguous'):
                exchange.vara_bandwidth(text)

    @requires_live_sources
    def test_bundle_preserves_events_symbols_and_binary_tiles_without_source_paths(self):
        entry = dict(id='test-qso', peer='W1ABC', mode='PACTOR-3', label='1 received',
                     assets=[dict(store='audio',path='test-qso/listen.mp3')])
        tile = bytes([0,127,255,4])
        events=[dict(id='packet',t0=1.25,t1=2.5,kind='P3',status='CRC pass',
                     symbols='symbols-1.json',payloads=[dict(hex='00ff0d0a')],
                     views=dict(rx=dict(signal='symbols-1.json',frames=[dict(symbols='symbols-1.json')])))]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=root/'raw';raw.mkdir()
            exchange.dump(raw/'events.json',events)
            exchange.dump(raw/'symbols-1.json',dict(i=[.25],q=[-.25],t=[1.25]))
            (raw/'waterfall-00000.bin').write_bytes(tile)
            exchange.dump(raw/'manifest.json',dict(recording=dict(url='/file/private.wav',segments=['/private.wav'],source_window=None),
                sources=[dict(id='rx',kind='rig rx',url='/file/private.wav',offset_s=0)],
                decoder=dict(commit='abc',source_sha256='def',loaded={'private':'/private/module.py'}),
                comparison={},waterfall=dict(tiles=[dict(file='waterfall-00000.bin',first=0,rows=2)])))
            with patch.dict('os.environ',LOGBOOK_AUDIO_BASE='http://localhost:59069/audio/'):
                exchange.bundle(raw,root/'published',entry)
            target=root/'published'
            manifest=json.loads((target/'manifest.json').read_text())
            self.assertEqual(manifest['recording']['url'],'http://localhost:59069/audio/test-qso/listen.mp3')
            self.assertNotIn('/private',json.dumps(manifest))
            expected=events[0]|dict(symbols='symbols-1.json.gz',
                views=dict(rx=dict(signal='symbols-1.json.gz',frames=[dict(symbols='symbols-1.json.gz')])))
            self.assertEqual(json.loads((target/'events.json').read_text()),[expected])
            self.assertEqual(gzip.decompress((target/'data/symbols-1.json.gz').read_bytes()),(raw/'symbols-1.json').read_bytes())
            self.assertEqual(base64.b64decode(json.loads(gzip.decompress((target/'data/waterfall-00000.json.gz').read_bytes()))['raster_base64']),tile)
            self.assertFalse((target/'data/symbols-1.json').exists())
            self.assertEqual(manifest['waterfall']['tiles'][0]['file'],'waterfall-00000.json.gz')
            compressed=(target/'data/symbols-1.json.gz').read_bytes()
            exchange.compact(target)
            self.assertEqual((target/'data/symbols-1.json.gz').read_bytes(),compressed)
            self.assertEqual(manifest['render_counts'],dict(events=1,constellations=1,decoded_bytes=1))

    def test_staged_audio_base_changes_without_redecoding(self):
        entry=dict(id='test-qso',assets=[dict(store='audio',path='test-qso/listen.mp3',sha256='listening-file-hash')])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);target=root/entry['id'];target.mkdir()
            exchange.dump(target/'manifest.json',dict(recording=dict(url='https://old/audio.mp3',sha256='original-pcm-hash'),
                sources=[dict(id='rx',url='https://old/audio.mp3'),dict(id='source0',url='/private/witness.wav',sha256='witness-hash')],limits=[]))
            with patch.dict('os.environ',LOGBOOK_REPLAY_DIR=tmp,LOGBOOK_AUDIO_BASE='https://new.example/audio/'):
                manifest=exchange.manifest_for(entry)
            self.assertEqual(manifest['recording']['url'],'https://new.example/audio/test-qso/listen.mp3')
            self.assertEqual(manifest['sources'][0]['url'],manifest['recording']['url'])
            self.assertEqual(manifest['recording']['sha256'],'original-pcm-hash')
            self.assertEqual(manifest['recording']['listening_sha256'],'listening-file-hash')
            self.assertIsNone(manifest['sources'][1]['url'],'never play primary audio on a secondary recording clock')
            self.assertEqual(manifest['sources'][1]['sha256'],'witness-hash')

    def test_staged_audio_can_be_unpublished_and_reenabled_without_changing_evidence(self):
        import logbook_config as config
        entry=dict(id='test-qso', assets=[dict(store='audio',path='test-qso/listen.mp3')])
        original=dict(recording=dict(url='https://old/audio.mp3',sha256='pcm-hash'),
                      sources=[dict(id='rx',url='https://old/audio.mp3',offset_s=0)],limits=[],
                      waterfall=dict(tiles=[dict(file='spectrum.json')]),events='events.json')
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/entry['id'];target.mkdir()
            exchange.dump(target/'manifest.json', original)
            for base in ('', config.DEFAULT_AUDIO_BASE, 'https://audio.example.test/'):
                with self.subTest(base=base), patch.dict('os.environ',
                        LOGBOOK_REPLAY_DIR=tmp, LOGBOOK_AUDIO_BASE=base):
                    manifest=exchange.manifest_for(entry)
                    published=base=='https://audio.example.test/'
                    self.assertEqual(bool(manifest['recording']['url']),published)
                    self.assertEqual(manifest['sources'][0]['audio_available'],published)
                    self.assertEqual(manifest['sources'][0]['url'],manifest['recording']['url'])
                    self.assertEqual(manifest['recording']['sha256'],'pcm-hash')
                    self.assertEqual(manifest['waterfall'],original['waterfall'])
                    self.assertEqual(manifest['events'],original['events'])
            self.assertEqual(json.loads((target/'manifest.json').read_text()),original)

    def test_changed_original_pcm_fails_before_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'original.wav';path.write_bytes(b'changed')
            entry=dict(id='test-qso',source_recording=dict(path=str(path),sha256='bad'))
            with self.assertRaisesRegex(ValueError,'Selected original PCM changed'):
                exchange.build_one(entry,Path(tmp),Path(tmp)/'out')

    @requires_private_tools('two_party_senders')
    def test_unknown_demodulation_keeps_the_measured_full_view_with_an_exact_gap(self):
        import sys
        sys.path.insert(0,str(exchange.ROOT/'tools/logbook_view'))
        import vara_view
        import numpy as np
        entry=dict(id='test-qso',peer='W1ABC',local='W9SSJ',mode='VARA',band='40 m',
                   started_utc='2026-09-01T00:00:00Z',label='1 received',assets=[],duration_s=9)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(vara_view,'load_audio',return_value=(np.zeros(4800),48000)), \
                patch.object(vara_view,'source_fingerprint',return_value=('source',{})):
            target=Path(tmp)/'published'
            exchange.measured_audio(entry,Path('original.wav'),target,reason='Bandwidth missing from original transcript.')
            manifest=json.loads((target/'manifest.json').read_text())
            self.assertEqual(manifest['render_state'],'partial')
            self.assertIsNotNone(manifest['waterfall'])
            self.assertAlmostEqual(manifest['duration_s'],.1,places=6)
            self.assertEqual(json.loads((target/'events.json').read_text()),[])
            self.assertEqual(manifest['render_gaps'][0]['why'],'Bandwidth missing from original transcript.')

    def test_logical_clock_requires_one_exact_segment_starting_at_zero(self):
        # Load the same package root as the replay builder.
        import sys
        sys.path.insert(0,str(exchange.ROOT/'packages/hfhost'))
        from hfhost import recordings
        path=Path('/capture/stream-l7278-20261121T0511Z-s00000000000000000000.flac')
        logical=path.with_name('stream.wav')
        with patch.object(recordings,'base',return_value=logical),patch.object(recordings,'metadata',return_value=dict(segments=[path.name])):
            self.assertEqual(exchange.recording_clock(path),logical)
            sys.path.insert(0,str(exchange.ROOT/'tools/logbook_view'))
            import tx_timing
            event=dict(schema=1,event='completed',tx_id=7,protocol='PACTOR',outcome='sent',
                       recording=str(logical),sample_rate=48000,ptt_start_sample=48000,ptt_end_sample=96000)
            text='tx_event '+json.dumps(event)
            self.assertEqual(tx_timing.intervals(text,path,'rig rx',3,'PACTOR'),[])
            mapped=tx_timing.intervals(text,exchange.recording_clock(path),'rig rx',3,'PACTOR')
            self.assertEqual(len(mapped),1)
            self.assertAlmostEqual(mapped[0]['t0'],1,places=6)
            self.assertAlmostEqual(mapped[0]['t1'],2,places=6)
        for names in ([path.name,'another.flac'], ['other.flac'], ['../'+path.name]):
            with patch.object(recordings,'base',return_value=logical),patch.object(recordings,'metadata',return_value=dict(segments=names)):
                self.assertEqual(exchange.recording_clock(path),path)

    @requires_live_sources
    def test_additional_sources_reuse_the_shared_builder_without_changing_the_primary_clock(self):
        import sys
        sys.path.insert(0,str(exchange.ROOT/'tools/logbook_view'))
        import vara_view
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'receive.wav';source.write_bytes(b'original')
            tap=root/'tap.wav';tap.write_bytes(b'monitor')
            (root/'arm.log').write_text('== VARA mail W9SSJ <-> W1ABC, BW2300\n')
            entry=dict(id='test-qso',mode='VARA',local='W9SSJ',peer='W1ABC',band='40 m',
                       started_utc='2026-09-01T00:00:00Z',evidence=['arm.log'],label='1 received',
                       outcome={},source_recording=dict(path=str(source),sha256=hashlib.sha256(b'original').hexdigest()))
            def exported(raw,target,*args,**kwargs):
                target.mkdir(parents=True);exchange.dump(target/'manifest.json',{})
            with patch.object(exchange,'recording_clock',return_value=source), \
                    patch.object(exchange,'other_recordings',return_value=[('rig tap',tap)]), \
                    patch.object(vara_view,'build',return_value=root/'raw') as builder, \
                    patch.object(exchange,'bundle',side_effect=exported):
                exchange.build_one(entry,root,root/'published')
            book,item,*_=builder.call_args.args
            self.assertEqual([s['kind'] for s in item['audio']],['rig rx','rig tap'])
            self.assertEqual(builder.call_args.kwargs['recording'],item['audio'][0]['url'])
            self.assertEqual(book.served_path(str(tap)),tap)
            self.assertIsNone(book.served_path('/unbound/other.wav'))
            self.assertEqual(json.loads((root/'published/test-qso/manifest.json').read_text())['bound_source_count'],2)

    def test_discovery_reuses_the_recording_validator_and_refuses_outside_paths_before_opening(self):
        import sys
        sys.path.insert(0,str(exchange.ROOT/'tools/logbook_view'))
        import audio
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);witness=root/'witness.wav';log=root/'arm.log'
            log.write_text(f'witness: /outside/witness.wav\nwitness: {witness}\n')
            with patch.object(audio,'on_disk',side_effect=lambda path:path if path==witness else None) as validator:
                self.assertEqual(exchange.other_recordings(root/'stream.wav',log,root),[('sdr witness',witness)])
            self.assertTrue(all(call.args[0].is_relative_to(root) for call in validator.call_args_list))


def test_reviewed_clock_requires_identical_pcm_and_original_ptt_ids(tmp_path,monkeypatch):
    import sys
    sys.path.insert(0,str(exchange.ROOT/'tools/logbook_view'))
    import vara_timing
    raw=tmp_path/'monitor.flac';raw.write_bytes(b'pinned')
    base=tmp_path/'site/examples/example';base.mkdir(parents=True)
    old=[dict(id=f'tx-{i}',t0=float(i+20),t1=float(i+21),origin='original session timing') for i in range(3)]
    exchange.dump(base/'events.json',old)
    manifest=dict(timing='Reviewed waveform alignment',sources=[dict(url='./audio/monitor.flac',
        offset_s=2.,sha256=hashlib.sha256(raw.read_bytes()).hexdigest())])
    exchange.dump(base/'manifest.json',manifest)
    monkeypatch.setattr(exchange,'ROOT',tmp_path)
    monkeypatch.setattr(vara_timing,'intervals',lambda *a:([dict(id=f'tx-{i}',t0=float(i)) for i in range(3)],''))
    binding=exchange.reviewed_vara_clock(dict(replay='example'),'recording receive audio to session.wav',raw)
    assert binding['offset_s']==22
    raw.write_bytes(b'changed')
    with __import__('pytest').raises(ValueError,match='PCM binding changed'):
        exchange.reviewed_vara_clock(dict(replay='example'),'recording receive audio to session.wav',raw)


@requires_live_sources
def test_unidentified_export_keeps_failed_hypothesis_separate(tmp_path,monkeypatch):
    import sys
    sys.path.insert(0,str(exchange.ROOT/'tools/logbook_view'))
    raw=tmp_path/'raw';raw.mkdir()
    event=dict(id='candidate',t0=1,t1=2,kind='Tone L9 candidate',status='CRC failed · level hypothesis',
               identity_verified=False,level=9,bandwidth_hz=2300,frame_type='data')
    exchange.dump(raw/'events.json',[event])
    exchange.dump(raw/'manifest.json',dict(recording={},sources=[],decoder={},comparison={},
        waterfall=None,bw_hz=2300,duration_s=3,timing='No live clock',limits=[]))
    exchange.bundle(raw,tmp_path/'out',dict(id='test',session_id='test',mode='VARA',label='complete',assets=[]),
                    live=dict(text='',recording='missing.wav',kind='rig rx',sources=[]))
    actual=json.loads((tmp_path/'out/events.json').read_text())[0]
    assert actual['kind']=='Not identified' and actual['level'] is None
    assert actual['frame_type']=='observation'
    assert actual['replay_evidence']['level']==9
    assert actual['replay_evidence']['status'].startswith('CRC failed')


@requires_live_sources
def test_pactor_summary_counts_controls_as_frames_and_excludes_energy():
    events=[dict(direction='rx',status='decoded control'),
            dict(direction='rx',status='CRC pass after combining'),
            dict(direction='rx',status='not identified',identity_verified=False),
            dict(direction='observed',status='CRC pass'),
            dict(direction='tx',status='logged PTT interval',evidence_type='ptt')]
    assert exchange.pactor_frame_counts(events)==dict(received=2,transmitted=1)


def test_pactor_page_separates_mail_and_frame_counts():
    entry=dict(id='contact',local='W9SSJ',peer='W1ABC',mode='PACTOR-3',band='40 m',started_utc='2026-09-27T07:31:40Z',
               label='1 sent · 0 received',activity='Winlink mail',outcome=dict(sent=1),assets=[])
    manifest = dict(session=dict(dial_hz=7089500), waterfall={'tiles': []},
                    frame_counts=dict(transmitted=20, received=17))
    with patch.object(exchange,'gaps',return_value=[]),patch.object(exchange,'staged',return_value=None):
        page=exchange.render(entry,manifest,replay_base='./')
    assert 'Frame evidence · independent of playhead state' in page
    assert 'Whole-frame replay result' not in page
    assert 'Mail: 1 sent' in page
    assert '0 received' not in page
    assert '17 received frames (including controls)' in page
    manifest['frame_counts']['recording_aligned']=False
    manifest.pop('waterfall')
    with patch.object(exchange,'gaps',return_value=[]),patch.object(exchange,'staged',return_value=None):
        page=exchange.render(entry,manifest,replay_base='./')
    assert 'Live receiver: 17 frames received' in page
    assert 'no retained recording' not in page


def test_snapshot_export_cannot_silently_build_a_different_catalogue(tmp_path):
    import subprocess
    import sys
    result=subprocess.run([sys.executable,str(Path(exchange.__file__)),
        '--source-root',str(tmp_path),'--catalogue',str(tmp_path/'snapshot.json'),
        '--site-output',str(tmp_path/'site')],capture_output=True,text=True)
    assert result.returncode==2 and 'separate site build against the same snapshot' in result.stderr


def test_frame_table_keeps_labels_and_row_headers_for_mobile_reflow(tmp_path):
    from test_accessibility import Semantics
    entry = dict(id='contact', local='W9SSJ', peer='K5DAT-13', mode='PACTOR-3',
                 band='40 m', started_utc='2026-09-27T07:31:40Z',
                 label='1 sent', activity='Winlink mail', assets=[])
    exchange.dump(tmp_path/'events.json', [dict(t0=1.25, t1=2.5, direction='tx',
                  kind='connect→K5DAT-13', status='decoded')])
    with patch.object(exchange, 'gaps', return_value=[]), patch.object(exchange, 'staged', return_value=tmp_path):
        page = exchange.render(entry, dict(session=dict(dial_hz=7089500)), replay_base='./')
    table = page.split('id="evidence-tables"', 1)[1]
    tags = Semantics(table).tags
    cells = [attrs for tag, attrs in tags if tag == 'td' or attrs.get('scope') == 'row']
    assert [cell.get('data-label') for cell in cells] == [
        'Start s', 'End s', 'Direction', None, 'Result', 'Evidence', 'Payload bytes']
    assert [cell['role'] for cell in cells] == ['cell'] * 3 + ['rowheader'] + ['cell'] * 3
    assert '>connect→K5DAT-13</th>' in table
