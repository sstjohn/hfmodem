# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import copy
import json
import hashlib
from pathlib import Path
import tempfile
from unittest.mock import patch
import os
import unittest
import logbook_catalogue as catalogue


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(catalogue.CATALOGUE.read_text())

    def test_review_queue_has_distinct_sessions_and_exact_selected_asset_bytes(self):
        catalogue.validate(self.data)
        self.assertGreater(len(self.data['entries']), 60)
        self.assertGreater(len(self.data['candidates']), 90)
        self.assertEqual(self.data['inventory']['distinct_candidates'], len(self.data['candidates']))
        for e in self.data['entries']:
            self.assertEqual(e['audio_bytes'], sum(a['bytes'] for a in e['assets']))

    def test_admission_accepts_each_positive_mail_count_without_recording(self):
        entry = copy.deepcopy(next(e for e in self.data['entries'] if e['decision'] == 'admit'))
        entry.pop('source_recording', None)
        entry['outcome'].update(close=False, sent=0, received=0, delivered=0, partial=True)
        self.assertFalse(catalogue.admissible(entry))
        entry['outcome']['close'] = True
        self.assertFalse(catalogue.admissible(entry))
        for field in ('sent', 'received', 'delivered'):
            with self.subTest(field=field):
                updated = copy.deepcopy(entry)
                updated['outcome'][field] = 1
                self.assertTrue(catalogue.admissible(updated))
                updated['outcome']['synthetic'] = True
                self.assertFalse(catalogue.admissible(updated))

    def test_admission_requires_a_recorded_crc_pass_attributed_to_the_peer(self):
        entry = copy.deepcopy(next(e for e in self.data['entries'] if e['decision'] == 'admit'))
        entry['outcome'].update(close=False, sent=0, received=0, delivered=0)
        entry['source_recording'] = {'sha256': 'a' * 64}
        manifest = dict(recording=entry['source_recording'], call=entry['peer'],
                        started_utc=entry['started_utc'])
        verified = dict(direction='rx', crc_verdict='pass')
        for events, allowed in [
            ([], False),
            ([dict(verified, direction='tx')], False),
            ([dict(verified, direction='observed')], False),
            ([dict(verified, crc_verdict='fail', status='CRC pass')], False),
            ([dict(verified, crc_verdict=None, status='control pattern matched')], False),
            ([dict(verified, recording_aligned=False)], False),
            ([verified], True),
        ]:
            with self.subTest(events=events):
                self.assertEqual(catalogue.admissible(entry, recording_evidence=(manifest, events)), allowed)
        for changed in [dict(manifest, call='W1TEST'),
                        dict(manifest, started_utc='2026-01-01T00:00:00Z'),
                        dict(manifest, recording={'sha256': 'b' * 64})]:
            self.assertFalse(catalogue.admissible(entry, recording_evidence=(changed, [verified])))
        entry.pop('source_recording')
        self.assertFalse(catalogue.admissible(entry, recording_evidence=(manifest, [verified])))

    def test_vchat_needs_decoded_remote_text_and_peer_arq_or_acknowledged_close(self):
        entry = copy.deepcopy(next(e for e in self.data['entries'] if e['activity'] == 'VARA chat'))
        self.assertTrue(catalogue.admissible(entry))
        exchange = entry['chat_exchange']
        # Our own text does not need a receive decoder or a retained contact end.
        exchange['tx'][0]['decoded'] = False
        exchange['ended_utc'] = None
        self.assertTrue(catalogue.admissible(entry))
        for direction, key, value in [('rx', 'decoded', False), ('rx', 'text', '<AWQ>'),
                                      ('rx', 'evidence', []), ('tx', 'acknowledged', False),
                                      ('tx', 'ack_evidence', []), ('tx', 'text', ' ')]:
            changed = copy.deepcopy(entry)
            changed['chat_exchange'][direction][0][key] = value
            self.assertFalse(catalogue.admissible(changed), (direction, key))
        for peer in ('W9SSJ', 'W9SSJ-1', 'W9SSJ/P'):
            changed = copy.deepcopy(entry)
            changed['peer'] = peer
            self.assertFalse(catalogue.admissible(changed))
        exchange['tx'] = []
        entry['outcome']['close'] = True
        self.assertFalse(catalogue.admissible(entry))
        exchange['close'] = dict(acknowledged=True, evidence=['original/modem.log:42'])
        self.assertTrue(catalogue.admissible(entry))
        exchange['rx'] = []
        self.assertFalse(catalogue.admissible(entry), 'An acknowledged close still requires remote text')

    def test_vchat_all_85_candidates_have_original_evidence_and_new_decisions(self):
        from collections import Counter
        candidates = [c for c in self.data['candidates'] if c.get('activity') == 'VARA chat']
        self.assertEqual(len(candidates), 85)
        self.assertEqual(Counter(c['decision'] for c in candidates), {'admit': 5, 'hold': 80})
        for candidate in candidates:
            review = candidate['chat_review']
            self.assertEqual(review['rule'], 'moved-file-remote-text-peer-arq-2026-12-09')
            self.assertRegex(review['contact'], r'/events\.jsonl:[1-9][0-9]*$')
            self.assertTrue(any(p['path'].endswith('/host.jsonl') for p in review['evidence_pins']))
            for pin in review['evidence_pins']:
                self.assertRegex(pin['sha256'], r'^[0-9a-f]{64}$')
            if candidate['decision'] == 'admit':
                self.assertTrue(review['received_text'])
                self.assertTrue(review['acknowledged_tx'])
                self.assertTrue(review['moved_files'])
        entries = [e for e in self.data['entries'] if e['activity'] == 'VARA chat']
        self.assertEqual(Counter(e['band'] for e in entries), {'20 m': 4, '40 m': 1})
        self.assertEqual(Counter(e['peer'] for e in entries),
                         {'KQ4QWH': 2, 'N5YYF': 1, 'KL7QR': 1, 'VE2IMS': 1})
        portable = next(c for c in candidates if c['peer'] == 'N1ZZZ/M')
        self.assertEqual(portable['connected_peer'], 'N1ZZZ')
        self.assertEqual(portable['started_utc'], '2026-10-25T19:20:33Z')
        self.assertTrue(all('two-way text decoded' not in e['label'] for e in entries))
        self.assertIn('unreachable', self.data['inventory']['vchat_rule_review']['windows_adif'])
        self.assertEqual(min(e['started_utc'] for e in entries), '2026-10-25T20:22:45Z')
        self.assertEqual(max(e['started_utc'] for e in entries), '2026-11-08T21:17:43Z')

    def test_recovered_vchat_audio_uses_pinned_contact_windows(self):
        # Pin the original metadata bytes, independent of its storage location.
        expected_provenance = {
            '2026-11-08-211743-ve2ims-vara-chat': 'b7490bfe773f7596beb7bca04b44c885b0a94325feb52951bdf6100ad29cd03d',
            '2026-10-26-002838-kq4qwh-vara-chat': 'e19b9357451401a6f7d328a8768124e9603f2e30dfdab951dc058f2c2efd2656',
            '2026-10-25-220410-kl7qr-vara-chat': '5bb5d0b558209d8329f57027a78e80fff12fa7ad28ed7072e68d31e9fdbd0f01',
            '2026-10-25-212940-kq4qwh-vara-chat': 'a49ca1084446bcd61f884c8d870ab197e394661a4910e0bdc2750a89dc2bbf67',
            '2026-10-25-202245-n5yyf-vara-chat': 'f370c6389f7004e81bc6625b25f55e5b21a2977d43d2cd36ffee48d5da5bcc7b',
        }
        entries = [e for e in self.data['entries'] if e['activity'] == 'VARA chat']
        recorded = [e for e in entries if e['assets']]
        self.assertEqual(len(recorded), 5)
        for entry in recorded:
            with self.subTest(entry=entry['id']):
                self.assertEqual(len(entry['assets']), 1)
                asset = entry['assets'][0]
                self.assertEqual(asset['store'], 'audio')
                self.assertEqual(asset['path'], entry['id'] + '/listen.mp3')
                self.assertGreater(asset['bytes'], 0)
                self.assertRegex(asset['sha256'], r'^[0-9a-f]{64}$')
                window = entry['audio_selection']
                self.assertEqual(Path(window['provenance']).name, 'provenance.json')
                self.assertEqual(window['provenance_sha256'], expected_provenance[entry['id']])
                seconds = (window['last_sample'] - window['first_sample']) / window['sample_rate']
                self.assertAlmostEqual(entry['source_recording']['duration_s'], seconds, places=6)
                self.assertAlmostEqual(entry['duration_s'], seconds, delta=.05)
                self.assertNotIn('no listening derivative', ' '.join(entry.get('publication_limits', [])))
                self.assertNotIn('audio_note', entry)
        self.assertEqual([e for e in entries if not e['assets']], [])

    def test_selected_pcm_clips_retain_original_window_provenance(self):
        for identity in ('2026-11-08-211743-ve2ims-vara-chat',):
            source = next(e['source_recording'] for e in self.data['entries'] if e['id'] == identity)
            self.assertNotIn('path', source, 'Disposable PCM locations are not catalogue evidence')
            self.assertRegex(source['sha256'], r'^[0-9a-f]{64}$')
            window = source['source_window']
            self.assertRegex(window['sha256'], r'^[0-9a-f]{64}$')
            self.assertAlmostEqual(source['duration_s'],
                                   (window['last_sample'] - window['first_sample']) / window['sample_rate'])

    def test_partial_audio_discloses_gaps_and_missing_audio_has_a_reason(self):
        partial = [e for e in self.data['entries'] if e.get('audio_selection', {}).get('partial')]
        self.assertEqual(len(partial), 7)
        for entry in partial:
            self.assertEqual(entry['mode'], 'PACTOR-3')
            self.assertEqual(len(entry['assets']), 1)
            self.assertIn('not the full exchange', entry['audio_note'])
            self.assertIn('not concatenated', entry['audio_note'])
            self.assertIn(entry['audio_note'], entry['publication_limits'])
            window = entry['audio_selection']
            self.assertAlmostEqual(entry['source_recording']['duration_s'],
                                   (window['last_sample'] - window['first_sample']) / window['sample_rate'], places=6)
        for entry in self.data['entries']:
            if not entry['assets']:
                self.assertTrue(entry.get('audio_note'), entry['id'])

    def test_retained_older_pactor_recordings_have_listening_derivatives(self):
        identities = {
            '2026-10-03-053303-k4msu-pactor-3',
            '2026-09-21-053921-ve1yz-pactor-3',
            '2026-09-21-051645-k0nts-pactor-3',
            '2026-09-21-035913-ws8eoc-pactor-3',
            '2026-09-21-010819-ws8eoc-pactor-3',
        }
        entries = [e for e in self.data['entries'] if e['id'] in identities]
        self.assertEqual(len(entries), len(identities))
        for entry in entries:
            with self.subTest(entry=entry['id']):
                self.assertEqual(len(entry['assets']), 1)
                asset = entry['assets'][0]
                self.assertEqual(asset['store'], 'audio')
                self.assertEqual(asset['path'], entry['id'] + '/listen.mp3')
                self.assertGreater(asset['bytes'], 0)
                self.assertRegex(asset['sha256'], r'^[0-9a-f]{64}$')
                self.assertAlmostEqual(entry['duration_s'], entry['source_recording']['duration_s'], delta=.05)
                self.assertNotIn('no listening derivative', ' '.join(entry.get('publication_limits', [])))

    def test_vchat_remote_station_text_and_message_body_are_distinct_from_controls(self):
        from logbook_catalogue import received_chat_text
        for text in ('<AWQ>', '<Q:-75>', '<QSYF>000007104250</QSYF>', '<SF:offer.txt|123>',
                     '<BL:No file>', 'W1ABC> 16:00:00 / BEACON / 40m / +01dB'):
            self.assertEqual(received_chat_text(text), '')
        for text in ('de W1ABC <R+03>', 'Good afternoon Saul'):
            self.assertEqual(received_chat_text(text), text)
        self.assertEqual(received_chat_text('<SM><TO:private><MSG:hello Saul><EG>'), 'hello Saul')

    def test_duplicate_sources_do_not_become_contacts(self):
        self.data['entries'][1]['session_id'] = self.data['entries'][0]['session_id']
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            catalogue.validate(self.data, verify_assets=False)

    def test_december_3_mail_preserves_session_evidence_and_received_objects(self):
        entries = [e for e in self.data['entries']
                   if e['started_utc'].startswith('2026-12-03T')]
        expected = {
            '04:41:37Z': ('VE3KPG', 0, ';PR: 39393837'),
            '05:07:49Z': ('K4MSU', 0, ';PR: 05943150'),
            '05:11:06Z': ('K4MSU', 1, ';PR: 40793244'),
            '05:19:57Z': ('VE3KPG', 1, ';PR: 36473430'),
        }
        self.assertTrue(set(expected).issubset({e['started_utc'][11:] for e in entries}))
        for entry in entries:
            if entry['started_utc'][11:] not in expected:
                continue
            peer, received, response = expected[entry['started_utc'][11:]]
            self.assertTrue(catalogue.admissible(entry))
            self.assertEqual((entry['peer'], entry['mode'], entry['band']),
                             (peer, 'PACTOR-3', '80 m'))
            self.assertEqual(entry['outcome']['sent'], 1)
            self.assertEqual(entry['outcome']['received'], received)
            self.assertTrue(entry['outcome']['close'])
            self.assertEqual(entry['outcome']['delivered'], 0)
            transcript = '\n'.join(line['text'] for line in entry['transcript_lines'])
            self.assertIn(response, transcript)
            self.assertIn('final P3 terminal acknowledgment', transcript)
            self.assertEqual(len(entry.get('content', [])), received)
            for item in entry.get('content', []):
                self.assertIn(item['name'][:-4], entry['transcript_facts']['received'])
                self.assertGreater(item['bytes'], 0)
                self.assertRegex(item['sha256'], r'^[0-9a-f]{64}$')
                path = catalogue.asset_path(item)
                if path is None:
                    continue
                raw = path.read_bytes()
                header, separator, body = raw.partition(b'\r\n\r\n')
                self.assertTrue(separator)
                self.assertIn(f'Body: {len(body)}'.encode(), header)

    def test_changed_asset_is_rejected(self):
        entry = next(e for e in self.data['entries']
                     if any(a.get('store') != 'audio' for a in e['assets']))
        next(a for a in entry['assets'] if a.get('store') != 'audio')['bytes'] += 1
        with self.assertRaisesRegex(ValueError, 'asset changed'):
            catalogue.validate(self.data)

    def test_recent_census_keeps_every_session_once_and_newest_first(self):
        census = self.data['inventory']['recent_census']
        recent = [c for c in self.data['candidates']
                  if c.get('started_utc', '') >= '2026-12-03T00:00:00Z']
        self.assertEqual(len(recent), 93)
        self.assertEqual(len({c['session_id'] for c in recent}), 93)
        self.assertEqual([c['started_utc'] for c in recent],
                         sorted((c['started_utc'] for c in recent), reverse=True))
        self.assertEqual((census['admitted'], census['held']), (11, 82))
        self.assertEqual((census['native_arms'], census['captures']), (93, 93))
        self.assertEqual(census['retained_transcript_files'], 255)
        self.assertEqual(sum('not retained' in c['reason'] for c in recent), 8)
        self.assertTrue(all(c['reason'] and c['evidence'] for c in recent))
        self.assertEqual([e['started_utc'] for e in self.data['entries']],
                         sorted((e['started_utc'] for e in self.data['entries']), reverse=True))

    def test_december_six_receive_and_close_are_independent_of_destination_delivery(self):
        entry = next(e for e in self.data['entries'] if e['id'] == '2026-12-06-053236-ws8eoc-pactor-3')
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual(entry['transcript_facts']['received'], ['0NOX0DFYY6OC'])
        self.assertEqual(entry['transcript_facts']['sent'], ['QNQ6NX90K7LD'])
        self.assertTrue(entry['outcome']['close'])
        self.assertEqual(entry['outcome']['delivered'], 0)
        self.assertEqual(entry['transcript_lines'], [])
        text = '\n'.join(line['text'] for line in entry['session_summary'])
        self.assertIn('acknowledged all 628 scheduled outbound transport bytes', text)
        self.assertIn('final P3 terminal acknowledgment', text)
        import logbook_pages
        self.assertIn('Session evidence · derived summary', logbook_pages.shell(entry, logbook_pages.manifest_for(entry)))

    def test_later_mail_admissions_preserve_partial_mail_and_close_limits(self):
        expected = {
            '2026-12-03-140059-wm4rb-pactor-3': ('WM4RB', '30 m', True),
            '2026-12-04-045806-k4msu-pactor-3': ('K4MSU', '80 m', True),
            '2026-12-05-051806-ve3kpg-pactor-3': ('VE3KPG', '80 m', False),
            '2026-12-05-053014-ws8eoc-pactor-3': ('WS8EOC', '80 m', True),
            '2026-12-05-183519-ve3kpg-pactor-3': ('VE3KPG', '40 m', False),
            '2026-12-05-191438-kb5lzk-pactor-3': ('KB5LZK', '30 m', False),
        }
        entries = {e['id']: e for e in self.data['entries']}
        for identity, (peer, band, close) in expected.items():
            with self.subTest(identity=identity):
                entry = entries[identity]
                self.assertTrue(catalogue.admissible(entry))
                self.assertEqual((entry['peer'], entry['band'], entry['mode']),
                                 (peer, band, 'PACTOR-3'))
                self.assertEqual(entry['outcome']['sent'], 1)
                self.assertEqual(entry['outcome']['received'], 0)
                self.assertEqual(entry['outcome']['delivered'], 0)
                self.assertEqual(entry['outcome']['close'], close)
                self.assertEqual(entry['transcript_facts']['close'], close)
                self.assertEqual(entry['outcome']['partial'], peer == 'KB5LZK')
                transcript = '\n'.join(l['text'] for l in entry['transcript_lines'])
                if peer == 'KB5LZK':
                    self.assertIn('watermark=630 acknowledged=630', transcript)
                    self.assertIn('76 of 1709 bytes', transcript)
                    self.assertEqual(len(entry['assets']), 1)
                    self.assertTrue(entry['audio_selection']['partial'])
                    self.assertNotIn('content', entry)
                    self.assertIn('one-sample capture gap', entry['audio_note'])
                else:
                    self.assertIn('far end FF received', transcript)
                    self.assertEqual(len(entry['assets']), 1)
                    asset = entry['assets'][0]
                    self.assertEqual(asset['store'], 'audio')
                    self.assertEqual(asset['path'], identity + '/listen.mp3')
                    self.assertGreater(asset['bytes'], 0)
                    self.assertRegex(asset['sha256'], r'^[0-9a-f]{64}$')
                if close:
                    self.assertIn('final P3 terminal acknowledgment', transcript)
        ws8eoc = entries['2026-12-05-053014-ws8eoc-pactor-3']
        self.assertIn('end summary says transfer unconfirmed',
                      ' '.join(ws8eoc['publication_limits']))

    def test_december_seven_admits_only_evidenced_mail_and_keeps_text_private(self):
        entries = {e['id']: e for e in self.data['entries']
                   if e['started_utc'].startswith('2026-12-07') and e['activity'] == 'Winlink mail'}
        expected = {
            '2026-12-07-050804-k4msu-pactor-3': 0,
            '2026-12-07-051208-ws8eoc-pactor-3': 1,
            '2026-12-07-052039-k4msu-pactor-3': 1,
            '2026-12-07-053456-k4msu-pactor-3': 1,
            '2026-12-07-053945-k4msu-pactor-3': 0,
            '2026-12-07-181929-w6ids-ardop': 0,
            '2026-12-07-183048-w6ids-ardop': 1,
            '2026-12-07-190616-w6ids-ardop': 0,
            '2026-12-07-210516-n5trs-pactor-3': 1,
            '2026-12-07-234145-ws8eoc-pactor-3': 0,
        }
        self.assertEqual(entries.keys(), expected.keys())
        for entry_id, received in expected.items():
            with self.subTest(entry=entry_id):
                entry = entries[entry_id]
                self.assertTrue(catalogue.admissible(entry))
                self.assertEqual(entry['outcome']['sent'], 1)
                self.assertEqual(entry['outcome']['received'], received)
                self.assertEqual(entry['outcome']['delivered'], 1)
                self.assertEqual(entry['transcript_lines'], [])
                self.assertNotIn('content', entry)
                self.assertEqual([a['path'] for a in entry['assets']], [entry_id + '/listen.mp3'])

    def test_december_eight_admits_the_k0si_exchange(self):
        entry = next(e for e in self.data['entries'] if e['id'] == '2026-12-08-033246-k0si-ardop')
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual((entry['outcome']['sent'], entry['outcome']['received'], entry['outcome']['delivered']), (1, 1, 1))
        self.assertEqual(entry['transcript_lines'], [])
        self.assertNotIn('content', entry)

    def test_pactor_1_mail_is_published_and_frame_only_links_are_held(self):
        import logbook_pages as pages
        entries = {e['id']: e for e in self.data['entries']}
        mail = entries['2026-12-09-033014-kb5lzk-pactor-1']
        self.assertEqual((mail['mode'], mail['activity'], mail['band']), ('PACTOR-1', 'Winlink mail', '80 m'))
        self.assertEqual((mail['outcome']['sent'], mail['outcome']['received'], mail['outcome']['delivered']), (1, 0, 1))
        self.assertEqual(mail['completion_evidence']['message_ids'], ['EG6XFENGB71X'])
        self.assertTrue(catalogue.admissible(mail))
        self.assertEqual(catalogue.public_outcome(mail), '1 sent · destination receipt confirmed · link closed')
        rows = {row['id']: row for row in pages.public_rows()}
        html = pages.row_html(rows[mail['id']])
        self.assertIn('<span class="glyph" aria-hidden="true">○</span>PACTOR-1</td>', html)
        self.assertIn('data-label="Outcome">1 sent · destination receipt confirmed · link closed</td>', html)
        page = pages.shell(mail, pages.manifest_for(mail))
        self.assertIn('<span id="badge">PACTOR-1</span> · 80 m', page)
        self.assertIn('Mail: 1 sent · destination receipt confirmed · link closed', page)
        # W6IDS reached greeting and login over PACTOR-1 with verified frames but moved no mail.
        link = [c for c in self.data['candidates'] if 'd8912b51-d4a9-4d65-aa8a-fde5d112dd69' in c['source']]
        self.assertTrue(link)
        self.assertTrue(all((c['decision'], c['reason']) == ('hold', 'No mail moved in the retained record.')
                            or c['decision'] == 'duplicate' for c in link))
        self.assertFalse(any('2026-12-08-143858' in e['id'] for e in entries.values()))

    def test_pactor_4_delivery_names_its_dropped_link(self):
        import logbook_pages as pages
        mail = next(e for e in self.data['entries'] if e['id'] == '2026-12-13-002111-ws8eoc-pactor-4')
        self.assertEqual((mail['mode'], mail['activity'], mail['band']), ('PACTOR-4', 'Winlink mail', '80 m'))
        self.assertEqual((mail['outcome']['sent'], mail['outcome']['delivered'], mail['outcome']['close']), (1, 1, False))
        self.assertEqual(mail['completion_evidence']['message_ids'], ['L2IGZZ32BX6G'])
        self.assertTrue(catalogue.admissible(mail))
        self.assertEqual(catalogue.public_outcome(mail), '1 sent · destination receipt confirmed · link dropped')
        rows = {row['id']: row for row in pages.public_rows()}
        self.assertIn('<span class="glyph" aria-hidden="true">◉</span>PACTOR-4</td>', pages.row_html(rows[mail['id']]))
        page = pages.shell(mail, pages.manifest_for(mail))
        self.assertIn('<span id="badge">PACTOR-4</span> · 80 m', page)
        self.assertIn('Mail: 1 sent · destination receipt confirmed · link dropped', page)
        self.assertIn('The link dropped after the message went over, with no close.', page)

    def test_recent_public_transcripts_select_transactions_without_product_greetings(self):
        for entry in self.data['entries']:
            if entry['started_utc'] < '2026-12-03T00:00:00Z':
                continue
            if 'session_summary' in entry:
                self.assertFalse(entry.get('transcript_lines'))
                self.assertTrue(entry['session_summary'])
                for line in entry['session_summary']:
                    self.assertGreater(line['line'], 0)
                    self.assertTrue(line['text'].strip())
                    self.assertNotRegex(line['text'], r'^(mail:|session ended:|\[host\])')
                continue
            for line in entry['transcript_lines']:
                self.assertRegex(line['text'],
                                 r'^(mail: (peer sent:|we queued:|prepared |received |accepted |we said: ;PR:)|session ended:|\*\* LINK DOWN \*\*|\[host\] mail progress)')

    def test_unified_contact_reuses_one_player_and_original_replay_clock(self):
        import logbook_pages
        entry = next(e for e in self.data['entries'] if e.get('replay') == 'pactor3-long')
        manifest = json.loads((catalogue.ROOT / 'site/examples/pactor3-long/manifest.json').read_text())
        text = logbook_pages.shell(entry, manifest)
        self.assertEqual(text.count('<audio '), 1)
        self.assertIn('preload="none"', text)
        self.assertIn('data-replay-base="/examples/pactor3-long/"', text)
        self.assertIn('W9SSJ ↔ VE3KPG', text)
        self.assertIn('Frame data table', text)
        self.assertIn('/examples/pactor3-long/', text)

    def test_static_home_filters_and_relocated_fragments_work_without_scripts(self):
        import logbook_pages
        from test_build import Links
        rows = logbook_pages.public_rows()
        template = (catalogue.ROOT/'site/index.html').read_text()
        text = logbook_pages.home(template, rows)
        self.assertIn('W9SSJ', text)
        self.assertIn('VE3KPG', text)
        self.assertNotIn('<audio', text)
        self.assertNotIn('station API', text)
        self.assertIn('/logbook/mode/pactor-3/', text)
        self.assertIn('/logbook/band/40-m/', text)
        self.assertTrue({'modes','results','run','operate','chat'}.issubset(Links(text).ids))
        start=(catalogue.ROOT/'site/start/index.html').read_text()
        self.assertTrue({'winlink','console','chat'}.issubset(Links(start).ids))
        self.assertIn('/pactor/',(catalogue.ROOT/'site/about/index.html').read_text())

    def test_inventory_verdicts_use_original_completion_and_keep_gaps(self):
        admitted=[e for e in self.data['entries'] if catalogue.admissible(e)]
        self.assertTrue({'NS0A','N5TW','KB5LZK','W6IDS','K4MSU'}.issubset({e['peer'] for e in admitted}))
        self.assertFalse(any(e['mode'] == 'PACTOR-2' for e in admitted))
        self.assertEqual([e['id'] for e in admitted if e['mode'] == 'PACTOR-4'], ['2026-12-13-002111-ws8eoc-pactor-4'])
        for candidate in self.data['candidates']:
            self.assertTrue(candidate['reason'])
        wc9p=next(c for c in self.data['candidates'] if c.get('peer')=='WC9P-10')
        self.assertEqual(wc9p['decision'],'hold')

    def test_payload_downloads_preserve_crlf_nul_eight_bit_and_escape_markup(self):
        import hashlib
        import tempfile
        from pathlib import Path
        import logbook_pages
        raw=b'<script>alert("x")</script>\r\n\x00\xff\\'
        with tempfile.TemporaryDirectory() as tmp, patch.object(catalogue, 'ROOT', Path(tmp)):
            root=Path(tmp);source=root/'object.bin';source.write_bytes(raw)
            target=root/'export';target.mkdir()
            entry={'content':[dict(path=source.relative_to(catalogue.ROOT).as_posix(),name=source.name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())]}
            text=logbook_pages.content_html(entry,target)
            self.assertEqual((target/'content/object.bin').read_bytes(),raw)
            self.assertNotIn('<script>',text)
            self.assertIn('&lt;script&gt;',text)
            self.assertIn('\\r\\n',text)
            self.assertIn('\\x00\\xff',text)

    def test_public_index_excludes_internal_source_references_and_holds(self):
        import logbook_pages
        public=json.dumps(logbook_pages.public_rows())
        for text in ['/' + 'Users/','working/','captures/','source_path','source_recording','credentials']:
            self.assertNotIn(text,public)
        self.assertIn('NS0A',public)
        self.assertIn('N5TW',public)
        self.assertNotIn('WC9P-10',public)

    def test_private_payload_absence_omits_panel_and_present_bytes_are_verified(self):
        import logbook_pages
        raw = b'Body: 5\r\n\r\nhello'
        entry = copy.deepcopy(next(e for e in self.data['entries'] if e.get('content')))
        entry['assets'] = []
        item = dict(path='_site-media/contact/content/message.b2f', name='message.b2f',
                    bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        entry['content'] = [item]
        data = dict(entries=[entry])
        with tempfile.TemporaryDirectory() as tmp, patch.object(catalogue, 'ROOT', Path(tmp)):
            root = Path(tmp)
            target = root/'output'
            target.mkdir()
            self.assertIs(catalogue.validate(data), data)
            text = logbook_pages.content_html(entry, target)
            self.assertEqual(text, '')
            self.assertEqual(entry['content'][0]['sha256'], item['sha256'])
            self.assertNotIn('download', text)
            self.assertNotIn('_site-media', text)
            self.assertFalse((target/'content').exists())
            source = root/item['path']
            source.parent.mkdir(parents=True)
            source.write_bytes(raw)
            catalogue.validate(data)
            text = logbook_pages.content_html(entry, target)
            self.assertIn('Download original bytes', text)
            self.assertEqual((target/'content'/item['name']).read_bytes(), raw)
            for changed in (raw + b'!', raw[:-1] + b'!'):
                source.write_bytes(changed)
                with self.assertRaisesRegex(ValueError, 'Selected asset changed'):
                    catalogue.validate(data)
                with self.assertRaisesRegex(ValueError, 'Original application object changed'):
                    logbook_pages.content_html(entry, target)
            incomplete = b'Body: 6\r\n\r\nhello'
            source.write_bytes(incomplete)
            item.update(bytes=len(incomplete), sha256=hashlib.sha256(incomplete).hexdigest())
            catalogue.validate(data)
            with self.assertRaisesRegex(ValueError, 'Incomplete B2F object body'):
                logbook_pages.content_html(entry, target)

    def test_missing_shipped_payload_and_store_escape_remain_errors(self):
        entry = copy.deepcopy(next(e for e in self.data['entries'] if e['decision'] == 'admit'))
        entry['assets'] = []
        entry['content'] = [dict(path='site/missing-object.bin', bytes=1, sha256='0'*64)]
        with self.assertRaisesRegex(ValueError, 'Missing selected asset'):
            catalogue.validate(dict(entries=[entry]))
        with self.assertRaisesRegex(ValueError, 'Asset escapes its store'):
            catalogue.asset_path(dict(path='../outside.bin'))

    def voice_fixture(self):
        # Invented contact; never selected by the publication catalogue.
        return dict(id='test-synthesized-voice', session_id='test-voice-session',
                    local='W9SSJ', peer='W1TEST', mode='Voice', activity='QSO',
                    started_utc='2026-01-01T00:00:00Z', band='20 m', dial_hz=14300000,
                    decision='admit', metadata_only=True, duration_s=1, label='Contact logged',
                    evidence=['test/adif'], source_recording={'sha256': 'test-recording'},
                    assets=[dict(path='test-synthesized-voice/listen.mp3', store='audio',
                                 bytes=1, sha256='test-audio')],
                    outcome=dict(complete=True, close=False, partial=False, synthetic=False),
                    tx_audio=dict(entirely_synthesized=True, evidence=['test/tx-submissions']))

    def test_voice_requires_proof_of_entirely_synthesized_tx(self):
        e = self.voice_fixture()
        for proof in ({}, {'entirely_synthesized': False, 'evidence': ['test/mic']},
                      {'entirely_synthesized': True, 'evidence': []},
                      {'entirely_synthesized': True, 'evidence': [' ']}):
            with self.subTest(proof=proof):
                e['tx_audio'] = proof
                self.assertFalse(catalogue.admissible(e))
                with self.assertRaisesRegex(ValueError, 'Incomplete admission evidence'):
                    catalogue.validate({'entries': [e]}, verify_assets=False)
        catalogue.validate({'entries': [self.voice_fixture()]}, verify_assets=False)

    def test_voice_metadata_and_audio_do_not_establish_mail_or_peer_crc(self):
        entry = self.voice_fixture()
        self.assertTrue(catalogue.reviewed(entry))
        self.assertFalse(catalogue.admissible(entry))

    def test_spoken_drafts_are_bound_to_exact_recording_and_text(self):
        import recorded_exchange
        import hashlib
        e=self.voice_fixture()
        draft='00:00:00-00:00:01 | Test synthesized speech.'
        e['spoken_transcript']=dict(status='unreviewed machine draft',
            recording_sha256=e['source_recording']['sha256'],
            text=draft, sha256=hashlib.sha256(draft.encode()).hexdigest())
        self.data['entries'].append(e)
        text=recorded_exchange.render(e,recorded_exchange.empty_manifest(e),replay_base='./')
        self.assertNotIn(draft,text)
        self.assertNotIn('unreviewed machine draft',text)
        self.assertIn('Speech and radio noise',text)
        self.assertNotIn('not a spoken conversation',text)
        self.assertNotIn('<details id="transcript"',text)
        e['spoken_transcript']['clock']='recording seconds'
        text=recorded_exchange.render(e,recorded_exchange.empty_manifest(e),replay_base='./')
        self.assertNotIn(draft,text)
        self.assertNotIn('UTC timestamps',text)
        e['spoken_transcript']['recording_sha256']='another recording'
        with self.assertRaisesRegex(ValueError,'Spoken transcript binding changed'):
            catalogue.validate(self.data,verify_assets=False)
        e['spoken_transcript']['recording_sha256']=e['source_recording']['sha256']
        e['spoken_transcript']['text']+=' changed'
        with self.assertRaisesRegex(ValueError,'Spoken transcript binding changed'):
            catalogue.validate(self.data,verify_assets=False)

    def test_catalogue_and_public_schema_have_no_release_attribution(self):
        import logbook_pages
        self.assertTrue(all('release' not in e for e in self.data['entries']))
        rows = logbook_pages.public_rows()
        self.assertTrue(all('release' not in row for row in rows))
        self.assertEqual([r['startedUtc'] for r in rows],
                         sorted((r['startedUtc'] for r in rows), reverse=True))
        text = logbook_pages.home((catalogue.ROOT/'site/index.html').read_text(), rows)
        for obsolete in ['name="release"', '/logbook/release/', 'Release', '0.7.2', 'through release']:
            self.assertNotIn(obsolete, text)
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            for e in self.data['entries']:
                if not catalogue.admissible(e):
                    continue
                detail = logbook_pages.shell(e, logbook_pages.manifest_for(e))
                self.assertNotIn('Release ', detail)
                self.assertNotIn('software:', detail)

    def test_every_mode_uses_template_without_public_gap_disclosures(self):
        import logbook_pages
        import recorded_exchange as exchange
        for mode in ('PACTOR-1','PACTOR-3','PACTOR-4','VARA','ARDOP','Voice'):
            entry=(self.voice_fixture() if mode=='Voice' else
                   next(e for e in self.data['entries'] if e['mode']==mode and catalogue.admissible(e)))
            manifest=logbook_pages.manifest_for(entry)
            text=logbook_pages.shell(entry,manifest)
            for panel in ('waterfall','constellation','timeline','packetBytes','anatomyParts','events','signal-text'):
                self.assertIn(f'id="{panel}"',text,mode)
            self.assertEqual(text.count('<audio '), int(bool(manifest['recording'].get('url'))))
            self.assertNotIn('Rendering gaps',text)
        voice=self.voice_fixture()
        self.assertTrue(any(g['panel']=='Spoken transcript and contact timing' for g in exchange.gaps(voice)))
        self.assertIn('Speech has no modem frames',json.dumps(exchange.gaps(voice)))

    def test_contact_field_contains_every_contact_and_rows_are_single_stops(self):
        import logbook_pages
        from test_build import Links
        rows=logbook_pages.public_rows()
        field=logbook_pages.contact_field(rows)
        self.assertEqual(field.count('<title>'),len(rows))
        import re
        positions=[tuple(map(float,point)) for point in re.findall(r'data-x="([\d.]+)" data-y="([\d.]+)"',field)]
        self.assertEqual(len(positions),len(rows))
        for i,(x,y) in enumerate(positions):
            self.assertTrue(all(abs(x-a)>=7.98 or abs(y-b)>=7.98 for a,b in positions[:i]),'every contact mark remains visible')
        self.assertIn('aria-details="ledger"',field)
        for row in rows:
            self.assertIn(row['inspectorHref'],field)
            self.assertEqual(logbook_pages.row_html(row).count('<a '),1)
            self.assertNotIn('renderGaps',row)

    def test_static_rows_keep_labels_and_table_semantics_when_reflowed(self):
        import logbook_pages
        from test_accessibility import Semantics
        row = dict(logbook_pages.public_rows()[0], peer='W9SSJ-10')
        tags = Semantics(logbook_pages.row_html(row)).tags
        cells = [attrs for tag, attrs in tags if tag in ('td', 'th')]
        self.assertEqual([cell.get('data-label') for cell in cells],
                         ['Date UTC', 'Band', 'Dial kHz', 'Mode', None, 'Outcome', 'Evidence'])
        self.assertEqual([cell['role'] for cell in cells],
                         ['cell'] * 4 + ['rowheader', 'cell', 'cell'])
        self.assertIn('class="ledger-peer">W9SSJ-10</span>', logbook_pages.row_html(row))

    def test_narrow_ledger_values_preserve_outcome_facts_and_accessible_cells(self):
        import logbook_pages as pages
        cases = {
            '1 sent': '↑1',
            '1 sent · destination receipt confirmed': '↑1 receipt✓',
            '3 received · link closed': '↓3 closed',
            'link closed': 'closed',
            '1 sent · destination receipt confirmed · link dropped': '↑1 receipt✓ dropped',
            'VARA chat · remote text received · peer ARQ receipt': 'chat rx✓ arq✓',
            'unfamiliar retained fact': 'unfamiliar retained fact',
        }
        for full, compact in cases.items():
            self.assertEqual(pages.compact_outcome(full), compact)
        for row in pages.public_rows():
            html = pages.row_html(row)
            self.assertIn(f'<span>{pages.escape(pages.compact_outcome(row["outcome"]))}</span>', html)
            self.assertIn(f'data-label="Outcome">{pages.escape(row["outcome"])}</td>', html)
            self.assertIn('class="ledger-coordinates" aria-hidden="true"', html)
            self.assertIn('class="ledger-tuning" aria-hidden="true"', html)
            self.assertIn(f'<span>{row["startedUtc"][:10]} {row["startedUtc"][11:19]}</span>', html)

    def test_every_contact_sits_in_the_band_of_its_dial_frequency(self):
        for e in self.data['entries']:
            if e.get('dial_hz'):
                self.assertEqual(e['band'],catalogue.band_of(e['dial_hz']),e['id'])
        self.assertEqual(catalogue.band_of(21_091_500),'15 m')
        with self.assertRaises(ValueError):
            catalogue.validate(dict(entries=[dict(self.data['entries'][0],band='20 m',dial_hz=21_100_000)]),verify_assets=False)

    def test_overview_figures_put_21_mhz_in_15_m_and_show_only_the_four_modems(self):
        import re
        import logbook_pages
        rows=logbook_pages.public_rows()
        self.assertIn('15 m',{r['band'] for r in rows})
        rows=rows+[dict(rows[0],id='x-voice',mode='Voice',band='17 m',dialHz=18_100_000)]
        rulers=logbook_pages.dial_rulers(rows)
        self.assertIn('>15 m</text>',rulers)
        self.assertNotIn('>17 m</text>',rulers)
        self.assertRegex(rulers,r'>15 m</text>.*?21\.0\d\d</text>')
        field=logbook_pages.contact_field(rows)
        self.assertIn('>15 m</text>',field)
        self.assertNotIn('x-voice',field)
        self.assertNotIn('Voice',field)
        self.assertNotIn(' × Voice',field)
        self.assertEqual(logbook_pages.hour_dial(rows).count('<g transform'),len(logbook_pages.overview(rows)))
        shown={r['mode'] for r in logbook_pages.overview(rows)}
        self.assertNotIn('Voice',shown)
        self.assertTrue(all(m.startswith(('PACTOR','VARA','ARDOP','Sabir')) for m in shown))
        extra=[dict(rows[0],id=f'x-{m}',mode=m) for m in ('PACTOR-2','PACTOR-4','Sabir','ALE','RTTY')]
        self.assertEqual({r['mode'] for r in logbook_pages.overview(extra)},{'PACTOR-2','PACTOR-4','Sabir'})

    def test_station_figures_and_traces_follow_the_catalogue(self):
        import math, re
        import logbook_pages
        import recorded_exchange as exchange
        rows=logbook_pages.public_rows()
        for row in rows:
            tx,rx=row['trace'].split('|')
            self.assertEqual(len(tx),len(rx))
            self.assertEqual(len(tx),max(1,math.ceil(row['durationSeconds']/exchange.TRACE_CELL_S)))
            self.assertRegex(row['trace'],r'^[.t]+\|[.sfcv]+$')
            self.assertEqual(exchange.trace_svg(row['trace']).count('<path class="base"'),1)
        entry=next(e for e in self.data['entries'] if catalogue.admissible(e))
        manifest=logbook_pages.manifest_for(entry)
        band=logbook_pages.banner(entry,manifest)
        self.assertEqual(band.count('<svg class="trace"'),1)
        self.assertIn(band,exchange.render(entry,manifest,replay_base='./',banner=band))
        some=rows[:len(rows)//2]
        for subset in (rows,some):
            self.assertIn(f'<span>{len(subset)} contacts</span>',logbook_pages.readout(subset))
            recorded={index for index,row in enumerate(subset) if row['previewHref']}
            for sheet_width in (logbook_pages.SHEET_WIDTH,logbook_pages.SHEET_NARROW_WIDTH):
                layout=logbook_pages.sheet_layout(subset,sheet_width)
                self.assertEqual({index for index,*_ in layout},recorded)
                for index in recorded:
                    self.assertEqual(sum(width for i,x,line,first,width in layout if i==index),logbook_pages.cells(subset[index]))
                self.assertTrue(all(x+width<=sheet_width for i,x,line,first,width in layout))
            self.assertEqual(logbook_pages.hour_dial(subset).count('<g transform'),len(subset))
            stems=logbook_pages.dial_rulers(subset).count('class="stem"')
            self.assertEqual(stems,len({(row['band'],row['dialHz']) for row in subset if row['dialHz']}))

    def test_missing_pcm_retains_template_and_precise_panel_limit(self):
        import recorded_exchange as exchange
        entry=next(e for e in self.data['entries'] if e['mode']=='ARDOP' and not e.get('replay')
                   and not e.get('source_recording') and e.get('transcript_lines'))
        manifest=exchange.empty_manifest(entry)
        self.assertIsNone(manifest['waterfall'])
        self.assertIn('No attributable continuous recording',manifest['render_gaps'][0]['why'])
        text=exchange.render(entry,manifest,replay_base='./')
        self.assertNotIn('Rendering gaps',text)
        self.assertIn('id="transcript"',text)

    def test_chronological_order_needs_no_release(self):
        rows = [dict(started_utc=date, id=id) for date,id in
                [('2026-09-01','z'), ('2026-10-01','b'), ('2026-10-01','a')]]
        self.assertEqual([e['id'] for e in catalogue.chronological(rows)], ['a','b','z'])

    def test_preview_serves_external_audio_ranges_without_traversal(self):
        from preview import RecordingHandler
        from http.server import ThreadingHTTPServer
        from functools import partial
        from threading import Thread
        from urllib.request import Request, urlopen
        from urllib.error import HTTPError
        from pathlib import Path
        import tempfile
        class QuietHandler(RecordingHandler):
            def log_message(self, *args):
                pass
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audio=root/'audio';audio.mkdir();site=root/'site';site.mkdir()
            (audio/'listen.mp3').write_bytes(b'0123456789')
            (root/'private.txt').write_text('private')
            server=ThreadingHTTPServer(('127.0.0.1',0),partial(QuietHandler,directory=str(site),audio_directory=audio))
            thread=Thread(target=server.serve_forever,daemon=True);thread.start()
            base=f'http://127.0.0.1:{server.server_port}'
            try:
                with urlopen(Request(base+'/audio/listen.mp3',headers={'Range':'bytes=2-5'})) as response:
                    self.assertEqual(response.status,206)
                    self.assertEqual(response.read(),b'2345')
                    self.assertEqual(response.headers['Content-Range'],'bytes 2-5/10')
                with self.assertRaises(HTTPError) as error:
                    urlopen(base+'/audio/%2e%2e/private.txt')
                self.assertEqual(error.exception.code,404)
                error.exception.close()
            finally:
                server.shutdown();server.server_close();thread.join()

    def test_audio_base_and_site_output_are_separate(self):
        import logbook_config as config
        from unittest.mock import patch
        with patch.dict('os.environ',{'LOGBOOK_AUDIO_BASE':'https://example.test/audio/'}):
            self.assertEqual(config.audio_url('a/listen.mp3'),'https://example.test/audio/a/listen.mp3')
            with self.assertRaises(ValueError):
                config.audio_url('../private')
        for e in self.data['entries']:
            if not e.get('replay'):
                self.assertTrue(all(a.get('store')=='audio' for a in e['assets']))

    def test_verified_external_directory_still_requires_a_publication_base(self):
        import hashlib
        import tempfile
        import logbook_config as config
        from pathlib import Path
        from unittest.mock import patch
        data=copy.deepcopy(self.data)
        entry=next(e for e in data['entries'] if not e.get('replay') and catalogue.admissible(e))
        data['entries']=[entry]
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', {}, clear=True):
            os.environ['LOGBOOK_AUDIO_DIR']=tmp
            for asset in entry['assets']:
                path=Path(tmp)/asset['path'];path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(b'pinned fixture')
                asset.update(bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            entry['audio_bytes']=sum(a['bytes'] for a in entry['assets'])
            catalogue.validate(data)
            self.assertIsNone(config.audio_url(entry['assets'][0]['path']))
            os.environ['LOGBOOK_AUDIO_BASE']='https://audio.example.test/'
            catalogue.validate(data)
            self.assertEqual(config.audio_url(entry['assets'][0]['path']),
                             'https://audio.example.test/'+entry['assets'][0]['path'])
            (Path(tmp)/entry['assets'][0]['path']).write_bytes(b'changed')
            with self.assertRaises(ValueError):
                catalogue.validate(data)

    def test_mail_without_recording_shows_only_selected_session_facts(self):
        import html
        import logbook_pages
        entries = [e for e in self.data['entries'] if catalogue.admissible(e)
                   and catalogue.mail_moved(e) and not e.get('replay') and not e.get('source_recording')]
        self.assertTrue(entries)
        for entry in entries:
            with self.subTest(entry=entry['id']):
                manifest = logbook_pages.manifest_for(entry)
                text = logbook_pages.shell(entry, manifest)
                for fact in (entry['peer'], entry['mode'], entry['band'], entry['started_utc'],
                             f"{entry['dial_hz']/1000:.3f} kHz", catalogue.public_outcome(entry)):
                    self.assertIn(html.escape(fact), text)
                self.assertIn('<section class="panel" id="transcript">', text)
                for line in entry.get('session_summary', entry.get('transcript_lines', [])):
                    self.assertIn(html.escape(line['text']), text)
                for private_ref in entry['evidence']:
                    self.assertNotIn(html.escape(private_ref), text)
                for placeholder in ('id="workspace"', 'href="#transport"', '<audio', 'viewer.js',
                                    'Whole contact', 'unavailable'):
                    self.assertNotIn(placeholder, text)

    def test_external_audio_publication_modes_preserve_contact_routes_and_evidence(self):
        import logbook_pages
        import logbook_config as config
        from unittest.mock import patch
        entry = next(e for e in self.data['entries'] if not e.get('replay') and catalogue.admissible(e)
                     and (e.get('transcript_lines') or e.get('session_summary'))
                     and any(a.get('store') == 'audio' for a in e['assets']))
        expected_href = f"/examples/logbook/{entry['id']}/"
        for base in (None, '', config.DEFAULT_AUDIO_BASE, config.DEFAULT_AUDIO_BASE.rstrip('/'),
                     'https://audio.example.test/recordings/', '/audio/'):
            with self.subTest(base=base), patch.dict('os.environ', {}, clear=True):
                if base is not None:
                    os.environ['LOGBOOK_AUDIO_BASE'] = base
                published = base in ('https://audio.example.test/recordings/', '/audio/')
                manifest = logbook_pages.manifest_for(entry)
                text = logbook_pages.shell(entry, manifest)
                row = logbook_pages.public_rows([entry])[0]
                self.assertEqual(row['inspectorHref'], expected_href)
                self.assertEqual(row['listenHref'], expected_href+'#transport')
                self.assertEqual(bool(row['audio']), published)
                self.assertEqual(text.count('<audio '), int(published))
                self.assertEqual('id="listen"' in text, published)
                self.assertNotIn('The recording is not yet published.', text)
                self.assertIn('id="transport"', text)
                self.assertIn('id="packetBytes"', text)
                self.assertIn('id="transcript"', text)
                self.assertNotIn(config.DEFAULT_AUDIO_BASE, text+json.dumps(manifest)+json.dumps(row))
                with self.assertRaises(ValueError):
                    config.audio_url('../private')

    def test_rebuilding_removes_obsolete_contact_and_release_routes(self):
        import logbook_pages
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            future=output/'examples/logbook/future-contact'
            future.mkdir(parents=True)
            (future/'index.html').write_text('future')
            original=output/'examples/logbook/index.html'
            original.write_text('existing index')
            stale = output/'logbook/release/0.7.2'
            stale.mkdir(parents=True)
            (stale/'index.html').write_text('obsolete')
            logbook_pages.build_entries(output, lambda *args: None, [])
            rows = logbook_pages.public_rows()
            logbook_pages.build_indexes(output, lambda *args: None, rows)
            self.assertFalse((output/'logbook/release').exists())
            self.assertNotIn('logbook/release/0.7.2/index.html', logbook_pages.metadata())
            self.assertFalse(future.exists())
            self.assertEqual(json.loads((output/'logbook.json').read_text()),[])
            self.assertEqual(original.read_text(),'existing index')

    def test_original_complete_message_body_lengths_are_exact(self):
        import re
        checked = 0
        for entry in self.data['entries']:
            for obj in entry.get('content',[]):
                path = catalogue.asset_path(obj)
                if path is None:
                    continue
                raw = path.read_bytes()
                header,body=raw.split(b'\r\n\r\n',1)
                self.assertEqual(int(re.search(rb'(?im)^Body: (\d+)',header)[1]),len(body),obj['name'])
                checked += 1
        if not checked:
            self.skipTest('Private application objects are absent; supply _site-media to check retained body lengths')

    def test_replay_identity_date_band_and_selected_source_must_match(self):
        import logbook_pages
        original = next(e for e in self.data['entries'] if e.get('replay') == 'pactor3-long')
        for key,value in [('peer','W1ABC'),('started_utc','2026-01-01T00:00:00Z'),('band','20 m'),('mode','VARA')]:
            entry=copy.deepcopy(original);entry[key]=value
            with self.assertRaisesRegex(ValueError,'identity, mode, UTC or band|evidence input binding changed'):
                logbook_pages.manifest_for(entry)
        entry=copy.deepcopy(original);entry['assets']=entry['assets'][:-1]
        with self.assertRaisesRegex(ValueError,'selected bound asset'):
            logbook_pages.manifest_for(entry)
