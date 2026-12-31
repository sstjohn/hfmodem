# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import copy
import json
import hashlib
from pathlib import Path
import tempfile
from unittest.mock import patch
import os
import shutil
import subprocess
import unittest
from hfmodem.tests import hermetic
import logbook_catalogue as catalogue
from test_logbook_evidence import requires_private_tools


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(catalogue.CATALOGUE.read_text())

    def assert_matched_asset(self, entry):
        self.assertEqual(len(entry['assets']), 1)
        asset = entry['assets'][0]
        self.assertEqual(asset['path'], f"{entry['id']}/listen-{asset['sha256']}.mp3")
        self.assertEqual(asset['bytes'], entry['audio_bytes'])

    def test_december_19_contacts_keep_their_reviewed_facts(self):
        import logbook_pages as pages
        for (entry_id, peer, mode, band, dial, centre, started, session, facts, outcome,
             last_sample, audio_bytes, expected) in (
            ('2026-12-19-020521-k4msu-pactor-3', 'K4MSU', 'PACTOR-3', '80 m', 3593500, 3595000, '2026-12-19T02:05:21Z',
             '33d415ed-3b1a-4411-b3c2-23cb55f0b9f0', {'sent': ['5SQAHFLS2H9S'], 'received': [], 'close': True}, {'complete': True, 'close': True, 'partial': True, 'synthetic': False, 'sent': 1, 'received': 0, 'delivered': 1},
             29067264, 4844973, ['Mail: 1 sent · destination receipt confirmed · link closed', '5SQAHFLS2H9S', '4,188 bytes in 17 blocks', '02:06:54Z', 'VS0JY3CA4NP3', '436 of its 4,654 compressed bytes', '02:15:50Z']),
            ('2026-12-19-021756-ws8eoc-pactor-3', 'WS8EOC', 'PACTOR-3', '80 m', 3595000, 3596500, '2026-12-19T02:17:56Z',
             '79c31c64-aaf8-4bab-9899-a8c0ef6f8fd2', {'sent': ['40TC0WV3Y8JY'], 'received': ['VS0JY3CA4NP3'], 'close': True}, {'complete': True, 'close': True, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 1, 'delivered': 1},
             15082752, 2514285, ['Mail: 1 sent · 1 received · destination receipt confirmed · link closed', '40TC0WV3Y8JY', '4,187 bytes in 17 blocks', '02:19:27Z', 'VS0JY3CA4NP3', '12,489 message bytes', '4,654 compressed bytes in 19 B2F blocks', 'EOT 0xC4', '02:23:15Z', '02:23:30Z', 'final P3 terminal acknowledgment']),
            ('2026-12-19-045229-k4msu-pactor-4', 'K4MSU', 'PACTOR-4', '80 m', 3593500, 3595000, '2026-12-19T04:52:29Z',
             'a82fda02-8791-4481-9e00-dee81d4ccc59', {'sent': ['QQYYRMG3UIWN'], 'received': [], 'close': False}, {'complete': True, 'close': False, 'partial': True, 'synthetic': False, 'sent': 1, 'received': 0, 'delivered': 1, 'link': 'dropped'},
             27143552, 4524525, ['Mail: 1 sent · destination receipt confirmed · link dropped', 'QQYYRMG3UIWN', '4,192 bytes in 17 blocks', '04:55:04Z', 'UF8GU0GJ2Y72', '499 of its 4,658 compressed bytes', '05:02:22Z', 'No confirmed radio close is claimed']),
            ('2026-12-19-061537-ve3kpg-pactor-3', 'VE3KPG', 'PACTOR-3', '40 m', 7089500, 7091000, '2026-12-19T06:15:37Z',
             '3c9f6152-89e5-4451-a685-c934414c6e7e', {'sent': ['SKD7O4VP8WOT'], 'received': ['UF8GU0GJ2Y72'], 'close': True}, {'complete': True, 'close': True, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 1, 'delivered': 1},
             7138688, 1190253, ['Mail: 1 sent · 1 received · destination receipt confirmed · link closed', 'SKD7O4VP8WOT', '4,195 bytes in 17 blocks', '06:16:42Z', 'FS !499', 'UF8GU0GJ2Y72', '4,159 compressed bytes', 'EOT 0x61', '12,488-byte message', 'byte-identical', 'final P3 terminal acknowledgment', 'RMS Trimode 1.4.4.10']),
            ('2026-12-19-154229-ve3kpg-pactor-3', 'VE3KPG', 'PACTOR-3', '40 m', 7089500, 7091000, '2026-12-19T15:42:29Z',
             'f7a44d53-496a-45c8-8937-d07f46f80541', {'sent': ['DMC0CUGDHNP2'], 'received': ['CLHEKHZCRG7N', 'UF8GU0GJ2Y72'], 'close': False}, {'complete': True, 'close': False, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 2, 'delivered': 1},
             23602688, 3934317, ['Mail: 1 sent · 2 received · destination receipt confirmed', 'DMC0CUGDHNP2', '4,790 bytes in 20 blocks', '15:44:12Z', 'FS ++', 'UF8GU0GJ2Y72', 'EOT 0x19', 'CLHEKHZCRG7N', 'EOT 0x3F', 'byte-identical', 'transfer unconfirmed', 'RMS Trimode 1.4.4.10']),
            ('2026-12-19-164507-ve3kpg-pactor-4', 'VE3KPG', 'PACTOR-4', '40 m', 7089500, 7091000, '2026-12-19T16:45:07Z',
             'b2855f3e-b792-45f1-8115-911357884684', {'sent': ['PTGZVBTHTU4R'], 'received': [], 'close': False}, {'complete': True, 'close': False, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 0, 'delivered': 1, 'link': 'dropped'},
             9204096, 1534509, ['Mail: 1 sent · destination receipt confirmed · link dropped', 'PTGZVBTHTU4R', '4,790 bytes in 20 blocks', '16:46:42Z', 'sent FF after the body', 'No confirmed radio close is claimed', 'RMS Trimode 1.4.4.10']),
            ('2026-12-19-164945-ve3kpg-pactor-3', 'VE3KPG', 'PACTOR-3', '40 m', 7089500, 7091000, '2026-12-19T16:49:45Z',
             '618a3951-7ea6-42b6-a641-7367fbb24161', {'sent': ['4XO6EL1V8NEM'], 'received': [], 'close': True}, {'complete': True, 'close': True, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 0, 'delivered': 1},
             14878592, 2480301, ['Mail: 1 sent · destination receipt confirmed · link closed', '4XO6EL1V8NEM', '17,144 bytes in 69 blocks', '16:51:27Z', 'sent FF after the body', 'final P3 terminal acknowledgment', 'RMS Trimode 1.4.4.10']),
            ('2026-12-19-165631-kb2pcn-8-pactor-3', 'KB2PCN-8', 'PACTOR-3', '20 m', 14108000, 14109500, '2026-12-19T16:56:31Z',
             '54955cf6-9461-47d4-9b34-928d798be0ef', {'sent': ['MX35E0NMHZA5'], 'received': [], 'close': True}, {'complete': True, 'close': True, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 0, 'delivered': 1},
             12238720, 2040237, ['Mail: 1 sent · destination receipt confirmed · link closed', 'MX35E0NMHZA5', '1,644 bytes in 7 blocks', '16:58:59Z', 'sent FF after the body', 'RMS Trimode 1.4.4.0']),
            ('2026-12-19-170642-ve1yz-pactor-3', 'VE1YZ', 'PACTOR-3', '20 m', 14112500, 14114000, '2026-12-19T17:06:42Z',
             '9dceaddb-4901-489c-9b49-33206a44fe3e', {'sent': ['PNNU2EYKSIPU'], 'received': [], 'close': True}, {'complete': True, 'close': True, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 0, 'delivered': 1},
             12209792, 2035436, ['Mail: 1 sent · destination receipt confirmed · link closed', 'PNNU2EYKSIPU', '1,644 bytes in 7 blocks', '17:08:30Z', 'sent FF after the body', 'RMS Trimode 1.4.4.11']),
            ('2026-12-19-171138-n5trs-pactor-3', 'N5TRS', 'PACTOR-3', '20 m', 14101700, 14103200, '2026-12-19T17:11:38Z',
             '3909f614-028c-4c99-9e38-9f06f8e53e89', {'sent': ['UEU93PZVSR4A'], 'received': [], 'close': False}, {'complete': True, 'close': False, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 0, 'delivered': 1},
             12300800, 2050605, ['Mail: 1 sent · destination receipt confirmed', 'UEU93PZVSR4A', '1,644 bytes in 7 blocks', '17:13:28Z', 'No far-end FF was recorded', 'No confirmed radio close is claimed']),
        ):
            entry = next(e for e in self.data['entries'] if e['id'] == entry_id)
            self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                              entry['dial_hz'], entry['centre_hz'], entry['started_utc'],
                              entry['session_id']),
                             ('W9SSJ', peer, mode, band, dial, centre, started, session))
            self.assertEqual(entry['transcript_facts'], facts)
            self.assertEqual(entry['outcome'], outcome)
            self.assertTrue(catalogue.admissible(entry))
            self.assertEqual(entry['completion_evidence']['message_ids'], facts['sent'])
            self.assertEqual(entry['audio_selection']['last_sample'], last_sample)
            self.assertAlmostEqual(entry['duration_s'], last_sample/48000, places=6)
            self.assertEqual(entry['audio_bytes'], audio_bytes)
            page = pages.shell(entry, pages.manifest_for(entry))
            for text in expected:
                self.assertIn(text, page)
            for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad', '@', 'operator'):
                self.assertNotIn(forbidden, json.dumps(entry))
            for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, page)
        window = [c for c in self.data['candidates'] if c['decision'] == 'hold' and any(
            mid in c['reason'] for mid in ('W1ON8EQ0PNAX', '5H3IKE833JPX', 'WNQU58VTDZHN', 'TPTWKIZC4FOS',
                                           '7QLUKINR7V7C', 'LZMNKGXMX7QY', 'Z64F4JONLQP1', '33U1TK11VVOL'))]
        self.assertEqual(len(window), 8)
        self.assertTrue(all('mailbox does not hold it' in c['reason'] for c in window))

    def test_december_23_k4msu_contact_counts_one_message_each_way(self):
        import logbook_pages as pages
        entry = next(e for e in self.data['entries'] if e['id'] == '2026-12-23-171035-k4msu-pactor-3')
        self.assertEqual((entry['peer'], entry['mode'], entry['band'], entry['dial_hz'], entry['centre_hz'], entry['started_utc']),
                         ('K4MSU', 'PACTOR-3', '40 m', 7101000, 7102500, '2026-12-23T17:10:35Z'))
        self.assertEqual(entry['transcript_facts'], dict(sent=['WH96UMDQE5OB'], received=['N92UNI31LYNG'], close=True))
        self.assertEqual((entry['outcome']['sent'], entry['outcome']['received'], entry['outcome']['delivered']), (1, 1, 0))
        self.assertNotIn('completion_evidence', entry)
        window = entry['audio_selection']
        self.assertEqual((window['first_sample'], window['last_sample']), (0, 9145704))
        self.assertEqual(sum(last-first for first, last in window['gaps']), 2664)
        self.assertAlmostEqual(entry['duration_s'], 9145704/48000, places=6)
        page = pages.shell(entry, pages.manifest_for(entry))
        for text in ('Mail: 1 sent · 1 received · link closed', 'FTDX10', '195 message bytes', '17:12:30Z',
                     '4,609 message bytes', '2,080 compressed bytes in 9 B2F blocks', '17:13:40Z', 'final P3 terminal acknowledgment'):
            self.assertIn(text, page)
        for forbidden in ('destination receipt', '@', 'KN4LQN', '/'+'Users/', 'operator-data'):
            self.assertNotIn(forbidden, page.partition('<main')[2].partition('</main>')[0] or page)

    def test_december_23_evening_contacts_keep_what_each_record_shows(self):
        import logbook_pages as pages
        for entry_id, peer, mode, band, dial, centre, sent, delivered, close, last, texts in (
            ('2026-12-23-195320-n5tw-vara', 'N5TW', 'VARA', '20 m', 14108500, 14110000, ['OZJKOSB54V5L'], 0, False, 3751936,
             ['Mail: 1 sent', '193 message bytes', '19:54:33Z', 'close receipt remains unconfirmed']),
            ('2026-12-23-195641-n5tw-ardop', 'N5TW', 'ARDOP', '20 m', 14108500, 14110000, ['K1ZTE9BRTUHI', 'K3S5S414NNW8'], 0, True, 18048000,
             ['Mail: 2 sent · link closed', '11,191 message bytes', '3,902 bytes in 16 blocks', 'FS YY']),
            ('2026-12-23-200547-ve3kpg-pactor-4', 'VE3KPG', 'PACTOR-4', '40 m', 7089500, 7091000, ['744ZRXXJ4DRI'], 0, False, 6477568,
             ['Mail: 1 sent', '197 message bytes', 'no acknowledged radio close']),
            ('2026-12-23-213421-w7owo-ardop-burst', 'W7OWO', 'ARDOP Burst', '20 m', 14111000, 14112500, ['0XPXKRWXRROQ'], 0, True, 14784000,
             ['Mail: 1 sent · link closed', 'ARDOP Burst', '602 message bytes', 'all 598 bytes']),
            ('2026-12-23-222717-k0si-ardop', 'K0SI', 'ARDOP', '40 m', 7100300, 7101800, ['ZCJ46C44BVNJ'], 0, True, 16732800,
             ['Mail: 1 sent · link closed', '4,854 message bytes']),
            ('2026-12-23-223351-k4msu-pactor-3', 'K4MSU', 'PACTOR-3', '40 m', 7101000, 7102500, ['NEXETNHWDIIE'], 0, True, 11249792,
             ['Mail: 1 sent · link closed', '4,853 message bytes']),
            ('2026-12-24-012243-ws8eoc-pactor-4', 'WS8EOC', 'PACTOR-4', '80 m', 3595000, 3596500, ['8TTY0E8SN17A'], 1, False, 30119424,
             ['Mail: 1 sent · destination receipt confirmed', '4,873 message bytes', 'No FF from the gateway']),
            ('2026-12-24-013427-ws8eoc-pactor-3', 'WS8EOC', 'PACTOR-3', '80 m', 3595000, 3596500, ['S1HXCX6D9J8V'], 0, False, 29998592,
             ['Mail: 1 sent', '4,873 message bytes', 'answered FF after the message body', 'no acknowledged radio close']),
        ):
            with self.subTest(entry=entry_id):
                entry = next(e for e in self.data['entries'] if e['id'] == entry_id)
                self.assertTrue(catalogue.admissible(entry))
                self.assertEqual((entry['peer'], entry['mode'], entry['band'], entry['dial_hz'], entry['centre_hz']),
                                 (peer, mode, band, dial, centre))
                self.assertEqual(entry['transcript_facts'], dict(sent=sent, received=[], close=close))
                self.assertEqual(entry['outcome'], dict(complete=True, close=close, partial=False, synthetic=False,
                                                        sent=len(sent), received=0, delivered=delivered))
                self.assertEqual((entry['audio_selection']['last_sample'], entry['audio_selection']['gaps']), (last, []))
                self.assertAlmostEqual(entry['duration_s'], last/48000, places=5)
                page = pages.shell(entry, pages.manifest_for(entry))
                for text in texts:
                    self.assertIn(text, page)
                for forbidden in ('@', '/'+'Users/', 'operator-data', 'Subject:', 'Sysop'):
                    self.assertNotIn(forbidden, json.dumps(entry))

    @requires_private_tools('import_logbook', directory=Path(__file__).parent)
    def test_importer_distinguishes_burst_connections_from_unanswered_selections(self):
        import import_logbook as importer
        self.assertEqual(importer.payload_mode('ARDOP', '  BURST-STREAM CONNECTED EC97'), 'ARDOP Burst')
        self.assertEqual(importer.payload_mode('ARDOP', '  BURST-SELECTION NOT ANSWERED'), 'ARDOP')

    def test_december_24_contacts_keep_what_each_record_shows(self):
        import logbook_pages as pages
        for entry_id, mode, band, dial, sent, received, close, last, listen, speed in (
            ('2026-12-24-055613-k4msu-pactor-4', 'PACTOR-4', '80 m', 3593500, 'QWZG5CCERH9H', 0, False, 13797120, True, None),
            ('2026-12-24-060206-k4msu-pactor-3', 'PACTOR-3', '80 m', 3593500, '2FDLZ67LV2CV', 0, True, 17633792, True, None),
            ('2026-12-24-064947-k4msu-pactor-3', 'PACTOR-3', '80 m', 3593500, '9IQ92MFD1TV5', 0, False, 7287296, True, None),
            ('2026-12-24-065751-n5tw-ardop-burst', 'ARDOP Burst', '80 m', 3594500, 'LH1OBJOBL1DF', 0, True, 21052800, True, None),
            ('2026-12-24-141152-n5tw-ardop-burst', 'ARDOP Burst', '20 m', 14108500, 'OHKAZ3JFKKOV', 1, True, 3902400, True, '437 bit/s'),
            ('2026-12-24-141407-n5tw-ardop-burst', 'ARDOP Burst', '20 m', 14108500, 'UFC9Z1WZ4HOV', 0, True, 7176000, True, '331 bit/s'),
            ('2026-12-24-141755-n5tw-ardop-burst', 'ARDOP Burst', '20 m', 14108500, '8JIBH3WMFU7S', 0, True, 17395200, True, '609 bit/s'),
            ('2026-12-24-142728-n5tw-ardop-burst', 'ARDOP Burst', '20 m', 14108500, '8YA49FFXPSYW', 0, True, 17563200, True, '809 bit/s'),
            ('2026-12-24-143552-n5tw-ardop-burst', 'ARDOP Burst', '20 m', 14108500, 'RQ84YOZWSBIE', 0, True, 13944000, True, '1,330 bit/s'),
            ('2026-12-24-150819-n5tw-ardop-burst', 'ARDOP Burst', '20 m', 14108500, '58Y1OSE9027C', 0, True, 20361600, True, '786 bit/s'),
            ('2026-12-24-173131-n5tw-ardop-burst', 'ARDOP Burst', '20 m', 14108500, 'I5RYTIN2DP5V', 1, True, 16665600, True, '502 bit/s'),
            ('2026-12-24-174843-w6ids-ardop-burst', 'ARDOP Burst', '40 m', 7102300, 'R5TIDI0SBTXO', 0, True, 2942400, True, '1,110 bit/s'),
            ('2026-12-24-175041-w6ids-ardop-burst', 'ARDOP Burst', '40 m', 7102300, 'FKXD8MXKOPKP', 0, True, 8769600, True, '580 bit/s'),
            ('2026-12-24-175748-n0lcr-1-ardop', 'ARDOP', '40 m', 7112000, '30PHFPDGZFEI', 0, True, 12460800, True, '102 bit/s'),
            ('2026-12-24-180543-ns0a-ardop-burst', 'ARDOP Burst', '40 m', 7100500, 'BUZMLPS1CQUX', 0, True, 3225600, True, '1,619 bit/s'),
            ('2026-12-24-180757-ns0a-ardop-burst', 'ARDOP Burst', '40 m', 7100500, 'L1J389ZCKHT1', 0, True, 3888000, True, '2,025 bit/s'),
            ('2026-12-24-181014-ns0a-ardop-burst', 'ARDOP Burst', '40 m', 7100500, 'JFWLYMZ0972P', 0, True, 10080000, True, '1,504 bit/s'),
            ('2026-12-24-203612-ns0a-ardop-burst', 'ARDOP Burst', '80 m', 3585000, 'U19XJCG9IS6T', 0, True, 7166400, True, '289 bit/s'),
            ('2026-12-24-205606-ns0a-ardop-burst', 'ARDOP Burst', '80 m', 3585000, 'UUR3NOD2ZG1Q', 0, True, 10195200, True, '1,195 bit/s'),
            ('2026-12-24-210035-ns0a-ardop-burst', 'ARDOP Burst', '80 m', 3585000, 'LKK94K3VOA02', 0, True, 35500800, True, '554 bit/s'),
        ):
            with self.subTest(entry=entry_id):
                entry = next(e for e in self.data['entries'] if e['id'] == entry_id)
                self.assertTrue(catalogue.admissible(entry))
                self.assertEqual((entry['mode'], entry['band'], entry['dial_hz']), (mode, band, dial))
                self.assertEqual((entry['transcript_facts']['sent'], len(entry['transcript_facts']['received'])), ([sent], received))
                self.assertEqual(entry['outcome'], dict(complete=True, close=close, partial=False, synthetic=False,
                                                        sent=1, received=received, delivered=0))
                self.assertEqual((entry['audio_selection']['last_sample'], entry['audio_selection']['gaps']), (last, []))
                self.assertEqual(bool(entry['assets']), listen)
                page = pages.shell(entry, pages.manifest_for(entry))
                self.assertIn(sent, page)
                self.assertIn('Mail: 1 sent'+(' · 1 received' if received else '')+(' · link closed' if close else ''), page)
                if speed:
                    self.assertIn(speed, page)
                for theirs in entry['transcript_facts']['received']:
                    self.assertIn(theirs, page)
                for forbidden in ('/'+'Users/', 'operator-data'):
                    self.assertNotIn(forbidden, json.dumps(entry))

    def test_december_25_contacts_keep_what_each_record_shows(self):
        import logbook_pages as pages
        for entry_id, band, dial, sent, received, close, last, listen, speed, outcome in (
            ('2026-12-25-212308-n5tw-ardop-burst', '20 m', 14108500, ['ZF2VJSL2M0WG'], ['R422WQPS8GSN'], True, 17961600, True, '977 bit/s', '1 sent · 1 received · link closed'),
            ('2026-12-25-214103-n5tw-ardop-burst', '20 m', 14108500, ['OE9LRTQ2O55A'], [], True, 82252800, True, '203 bit/s', '1 sent · link closed'),
            ('2026-12-25-221108-n5tw-ardop-burst', '20 m', 14108500, [], ['WUCPJMBQQRQI'], False, 10948800, True, '1,793 bit/s', '1 received'),
            ('2026-12-25-223610-n5tw-ardop-burst', '20 m', 14108500, [], ['WUCPJMBQQRQI'], True, 27091200, True, '723 bit/s', '1 received · link closed'),
            ('2026-12-25-225958-ns0a-ardop-burst', '40 m', 7100500, ['00R2ZJPVDK16'], [], True, 20644800, True, '906 bit/s', '1 sent · link closed'),
        ):
            with self.subTest(entry=entry_id):
                entry = next(e for e in self.data['entries'] if e['id'] == entry_id)
                self.assertTrue(catalogue.admissible(entry))
                self.assertEqual((entry['mode'], entry['band'], entry['dial_hz']), ('ARDOP Burst', band, dial))
                self.assertEqual(entry['transcript_facts'], dict(sent=sent, received=received, close=close))
                self.assertEqual(entry['outcome'], dict(complete=True, close=close, partial=False, synthetic=False,
                                                        sent=len(sent), received=len(received), delivered=0))
                self.assertEqual((entry['audio_selection']['last_sample'], entry['audio_selection']['gaps']), (last, []))
                self.assertEqual(bool(entry['assets']), listen)
                page = pages.shell(entry, pages.manifest_for(entry))
                for expected in (*sent, *received, speed, 'Mail: '+outcome):
                    self.assertIn(expected, page)
                for forbidden in ('/'+'Users/', 'operator-data'):
                    self.assertNotIn(forbidden, json.dumps(entry))

    def test_december_26_and_27_contacts_keep_what_each_record_shows(self):
        import logbook_pages as pages
        for entry_id, mode, band, dial, width, sent, last, listen, speed in (
            ('2026-12-26-164218-n5tw-ardop-burst', 'ARDOP Burst', '20 m', 14108500, None, 'AYFN71DI4ZSU', 22512000, True, '863 bit/s'),
            ('2026-12-26-165215-n5tw-ardop-burst', 'ARDOP Burst', '20 m', 14108500, 500, 'X2W37KKWZ8TD', 13872000, True, '419 bit/s'),
            ('2026-12-26-171909-ku0hn-10-data2g', 'Data2G', '40 m', 7101300, 2300, 'I0ZJNNCUPUI1', 5311232, True, '1,891 bit/s'),
            ('2026-12-26-172147-ku0hn-10-data2g', 'Data2G', '40 m', 7101300, 2300, 'WOT4THN5O40B', 17457920, True, '1,074 bit/s'),
            ('2026-12-26-174414-ku0hn-10-mercury', 'Mercury', '40 m', 7101300, 500, '1TQET61K30U5', 11947520, True, '281 bit/s'),
            ('2026-12-26-181346-ku0hn-10-data2g', 'Data2G', '40 m', 7101300, 2300, '1UQYIDDQ0JQI', 16099584, True, '1,253 bit/s'),
            ('2026-12-26-191739-ku0hn-10-data2g', 'Data2G', '40 m', 7101300, 2300, '4QGKG6TDBGWG', 7016960, True, '1,294 bit/s'),
            ('2026-12-26-192049-ku0hn-10-mercury', 'Mercury', '40 m', 7101300, 500, 'LHFHMA2OVULV', 17671424, True, '291 bit/s'),
            ('2026-12-26-192749-ku0hn-10-data2g', 'Data2G', '40 m', 7101300, 2300, 'E1CLCRI5TEX5', 30328320, True, '605 bit/s'),
            ('2026-12-27-172403-ns0a-ardop-burst', 'ARDOP Burst', '40 m', 7100500, None, 'VSR51NYK6XCM', 13291200, True, '927 bit/s'),
            ('2026-12-27-173226-w6ids-ardop-burst', 'ARDOP Burst', '40 m', 7102300, None, '3J77OW5ILG0M', 13262400, True, '883 bit/s'),
            ('2026-12-27-173811-n5tw-ardop-burst', 'ARDOP Burst', '20 m', 14108500, None, 'XG60KU36D3DZ', 14784000, True, '659 bit/s'),
            ('2026-12-27-174429-ns0a-ardop-burst', 'ARDOP Burst', '40 m', 7100500, 500, 'WF8V9AVDJA1R', 13612800, True, '447 bit/s'),
            ('2026-12-27-175023-w6ids-ardop-burst', 'ARDOP Burst', '40 m', 7102300, 500, 'U2R5CEDVXTRG', 15456000, True, '409 bit/s'),
            ('2026-12-27-180054-ns0a-ardop-burst', 'ARDOP Burst', '40 m', 7100500, 1000, 'HW3ZPF402PJP', 14707200, True, '794 bit/s'),
            ('2026-12-27-180705-w6ids-ardop-burst', 'ARDOP Burst', '40 m', 7102300, 1000, 'GV71L9IAOP0I', 12662400, True, '1,070 bit/s'),
            ('2026-12-27-181243-n5tw-ardop-burst', 'ARDOP Burst', '20 m', 14108500, 1000, '2LR9PUEQDK80', 17476800, True, '487 bit/s'),
        ):
            with self.subTest(entry=entry_id):
                closed = '181346' not in entry_id
                entry = next(e for e in self.data['entries'] if e['id'] == entry_id)
                self.assertTrue(catalogue.admissible(entry))
                self.assertEqual((entry['mode'], entry['band'], entry['dial_hz'], entry.get('bandwidth_hz')), (mode, band, dial, width))
                self.assertEqual(entry['transcript_facts'], dict(sent=[sent], received=[], close=closed))
                self.assertEqual((entry['audio_selection']['last_sample'], entry['audio_selection']['gaps']), (last, []))
                self.assertEqual(bool(entry['assets']), listen)
                page = pages.shell(entry, pages.manifest_for(entry))
                for expected in (sent, speed, 'Mail: 1 sent'+' · link closed'*closed):
                    self.assertIn(expected, page)
                for forbidden in ('/'+'Users/', 'operator-data'):
                    self.assertNotIn(forbidden, json.dumps(entry))

    def test_link_modes_have_their_own_filter_and_mark(self):
        import logbook_pages as pages
        self.assertEqual(catalogue.protocol_name('ARDOP Burst'), 'ARDOP')
        for mode in ('Data2G', 'Mercury', 'Aether HF'):
            with self.subTest(mode=mode):
                self.assertEqual((catalogue.link_protocol(mode), catalogue.protocol_name(mode)), (mode, mode))
                rows = [dict(mode=mode)]
                self.assertIn(f'value="{mode}"', pages.facet('mode', 'Mode', rows))
                self.assertEqual(pages.overview(rows), rows)
                self.assertEqual(sum(mark == pages.GLYPHS[mode] for mark in pages.GLYPHS.values()), 1)
                self.assertIn(f"'{mode}':'{pages.GLYPHS[mode]}'", (catalogue.ROOT/'site/js/logbook/home.mjs').read_text())

    def test_burst_contacts_are_a_mode_with_its_own_filter_and_mark(self):
        import logbook_pages as pages
        self.assertEqual([catalogue.link_protocol(m) for m in ('ARDOP Burst', 'PACTOR-4', 'VARA', 'Voice')],
                         ['ARDOP', 'PACTOR', 'VARA', 'Voice'])
        self.assertEqual({e['peer'] for e in self.data['entries'] if e['mode'] == 'ARDOP Burst'}, {'W7OWO', 'N5TW', 'W6IDS', 'NS0A'})
        modes = [dict(mode=m) for m in ('ARDOP', 'ARDOP Burst')]
        self.assertIn('value="ARDOP Burst"', pages.facet('mode', 'Mode', modes))
        self.assertNotEqual(pages.GLYPHS['ARDOP'], pages.GLYPHS['ARDOP Burst'])
        self.assertIn(f"'ARDOP Burst':'{pages.GLYPHS['ARDOP Burst']}'",
                      (catalogue.ROOT/'site/js/logbook/home.mjs').read_text())

    def test_december_18_afternoon_contacts_keep_their_reviewed_facts(self):
        import logbook_pages as pages
        for (entry_id, peer, mode, band, dial, centre, started, session, facts, outcome,
             last_sample, audio_bytes, expected) in (
            ('2026-12-18-160011-k4msu-pactor-4', 'K4MSU', 'PACTOR-4', '40 m', 7101000, 7102500, '2026-12-18T16:00:11Z',
             '8ffb92cf-4bc6-4a26-8926-bc1405e8a2c1', {'sent': ['U9DCYXIZC5W0'], 'received': ['DIHBEY6IC3P3'], 'close': False}, {'complete': True, 'close': False, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 1, 'delivered': 0},
             33777152, 5630060, ['Mail: 1 sent · 1 received', 'U9DCYXIZC5W0', 'DIHBEY6IC3P3', 'Fwd: lorem test 2', '3,923 bytes in 16 blocks', '11,751 message bytes', '4,330 compressed bytes in 18 B2F blocks', 'EOT 0x28', '16:02:38Z', '16:11:35Z', 'twelve repeated Z27 words', 'QRT not confirmed in 30 s', 'No confirmed radio close is claimed']),
            ('2026-12-18-164907-ws8eoc-pactor-3', 'WS8EOC', 'PACTOR-3', '40 m', 7100000, 7101500, '2026-12-18T16:49:07Z',
             'ed011169-e149-40cc-ac7c-17886da3d1e3', {'sent': ['3LPXYQKGR8NK'], 'received': [], 'close': True}, {'complete': True, 'close': True, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 0, 'delivered': 1},
             4618752, 770349, ['Mail: 1 sent · destination receipt confirmed · link closed', '3LPXYQKGR8NK', '11,617 message bytes', '4,198 bytes in 17 blocks', '16:50:06Z', 'SL3 and SL4', 'DIHBEY6IC3P3', 'we answered FS -', '16:51:04Z', 'reply to the message reached Winlink', 'final P3 terminal acknowledgment']),
            ('2026-12-18-165421-ve3kpg-pactor-3', 'VE3KPG', 'PACTOR-3', '40 m', 7089500, 7091000, '2026-12-18T16:54:21Z',
             'e14a3b26-a504-4451-afbb-c80709f14cb9', {'sent': ['SERBWH92YGPL'], 'received': ['1IHYYWZWUUJN'], 'close': False}, {'complete': True, 'close': False, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 1, 'delivered': 1},
             26271488, 4379181, ['Mail: 1 sent · 1 received', 'SERBWH92YGPL', '4,198 bytes in 17 blocks', '16:55:56Z', '1IHYYWZWUUJN', '12,516 message bytes', '4,672 compressed bytes in 19 B2F blocks', 'EOT 0xDE', '16:59:13Z', '17:03:31Z', '17:03:49Z', 'NAK', 'no far-end FF and no confirmed radio close']),
            ('2026-12-18-170928-ws8eoc-pactor-3', 'WS8EOC', 'PACTOR-3', '40 m', 7100000, 7101500, '2026-12-18T17:09:28Z',
             '90a1b5b3-52eb-4322-9d3c-2caf2725ad2c', {'sent': ['MXDD667NBZQ8'], 'received': ['QZMEY4U51KKR'], 'close': False}, {'complete': True, 'close': False, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 1, 'delivered': 1},
             14696064, 2449773, ['Mail: 1 sent · 1 received', 'MXDD667NBZQ8', '17:10:39Z', 'QZMEY4U51KKR', '12,500 message bytes', '4,670 compressed bytes in 19 B2F blocks', 'EOT 0xD5', 'arrived 11 times', '17:14:54Z', 'no confirmed radio close is claimed', 'confirms the earlier VE3KPG 16:54Z send was delivered']),
            ('2026-12-18-173938-ve3kpg-pactor-3', 'VE3KPG', 'PACTOR-3', '40 m', 7089500, 7091000, '2026-12-18T17:39:38Z',
             '862bb0a9-b01b-4824-b34c-5cbaf73683ca', {'sent': ['46RDXIREVRK2'], 'received': ['F21R2LA82JSQ'], 'close': False}, {'complete': True, 'close': False, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 1, 'delivered': 1},
             9776128, 1629933, ['Mail: 1 sent · 1 received', '46RDXIREVRK2', '4,194 bytes in 17 blocks', '17:40:53Z', 'answered one of our P3 break-ins with CS5, so the turn reopened at SL5', 'F21R2LA82JSQ', '12,488 message bytes', '4,658 compressed bytes in 19 B2F blocks', 'EOT 0x06', 'about 62 seconds', '17:43:21Z', 'no confirmed radio close were recorded']),
            ('2026-12-18-174701-ws8eoc-pactor-3', 'WS8EOC', 'PACTOR-3', '40 m', 7100000, 7101500, '2026-12-18T17:47:01Z',
             '18495233-ac75-4848-b5cb-b0b0444b5257', {'sent': ['7IQ9UDAU188S'], 'received': ['VNMCH5IJTC09'], 'close': True}, {'complete': True, 'close': True, 'partial': False, 'synthetic': False, 'sent': 1, 'received': 1, 'delivered': 1},
             10914048, 1819437, ['Mail: 1 sent · 1 received · destination receipt confirmed · link closed', '7IQ9UDAU188S', '4,189 bytes in 17 blocks', '17:48:07Z', 'VNMCH5IJTC09', '12,484 message bytes', '4,658 compressed bytes in 19 B2F blocks', 'EOT 0x0C', 'about 65 seconds', '17:51:08Z', 'cycle 83', 'final P3 terminal acknowledgment']),
        ):
            entry = next(e for e in self.data['entries'] if e['id'] == entry_id)
            self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                              entry['dial_hz'], entry['centre_hz'], entry['started_utc'],
                              entry['session_id']),
                             ('W9SSJ', peer, mode, band, dial, centre, started, session))
            self.assertEqual(entry['transcript_facts'], facts)
            self.assertEqual(entry['outcome'], outcome)
            self.assertTrue(catalogue.admissible(entry))
            self.assertEqual(entry['audio_selection']['last_sample'], last_sample)
            self.assertAlmostEqual(entry['duration_s'], last_sample/48000, places=6)
            self.assertEqual(entry['audio_bytes'], audio_bytes)
            page = pages.shell(entry, pages.manifest_for(entry))
            for text in expected:
                self.assertIn(text, page)
            for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad', '@'):
                self.assertNotIn(forbidden, json.dumps(entry))
            for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, page)
        delivered = {e['id'] for e in self.data['entries'] if e['outcome'].get('delivered')
                     and '2026-12-18T16:49' <= e['started_utc'] < '2026-12-19'}
        self.assertEqual(len(delivered), 5)

    def test_ve3kpg_robust_p3_completed_receive(self):
        import logbook_pages as pages
        entry = next(e for e in self.data['entries']
                     if e['id'] == '2026-12-18-070544-ve3kpg-pactor-3')
        self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                          entry['dial_hz'], entry['centre_hz'], entry['started_utc']),
                         ('W9SSJ', 'VE3KPG', 'PACTOR-3', '80 m', 3583500, 3585000,
                          '2026-12-18T07:05:44Z'))
        self.assertEqual(entry['transcript_facts'],
                         dict(sent=[], received=['HUTT7X0LATTE'], close=True))
        self.assertEqual(entry['outcome'], dict(complete=True, close=True, partial=False,
                                               synthetic=False, sent=0, received=1, delivered=0))
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual(entry['session_id'], 'd1bbb086-c388-4ea2-a986-2636ec39b38d')
        self.assertEqual(entry['audio_selection']['last_sample'], 12658816)
        self.assertAlmostEqual(entry['duration_s'], 12658816/48000, places=6)
        self.assertEqual(entry['audio_bytes'], 2110317)
        page = pages.shell(entry, pages.manifest_for(entry))
        for expected in ('Mail: 1 received', 'Robust call', 'PACTOR-2 into PACTOR-3',
                         'HUTT7X0LATTE', 'Fwd: lorem test 2', '11,751 message bytes',
                         '4,323 compressed bytes in 18 B2F blocks', 'EOT 0xB7',
                         '07:10:14Z', '07:10:27Z', 'mail exchange completed in cycle 86',
                         'final P3 terminal acknowledgment', 'RMS Trimode 1.4.4.9', 'FN04VE'):
            self.assertIn(expected, page)
        for forbidden in ('transfer unconfirmed', 'receive FAILED',
                          '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
            self.assertNotIn(forbidden, page)
            self.assertNotIn(forbidden, json.dumps(entry))

    def test_k4msu_robust_p3_send_and_failed_receive(self):
        import logbook_pages as pages
        entry = next(e for e in self.data['entries']
                     if e['id'] == '2026-12-18-065509-k4msu-pactor-3')
        self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                          entry['dial_hz'], entry['centre_hz'], entry['started_utc']),
                         ('W9SSJ', 'K4MSU', 'PACTOR-3', '80 m', 3593500, 3595000,
                          '2026-12-18T06:55:09Z'))
        self.assertEqual(entry['transcript_facts'],
                         dict(sent=['UELVVKGGW7PW'], received=[], close=False))
        self.assertEqual(entry['outcome'], dict(complete=True, close=False, partial=True,
                                               synthetic=False, sent=1, received=0, delivered=0))
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual(entry['session_id'], 'f1fcc146-2046-4897-a326-1e3d5ae6dc94')
        self.assertEqual(entry['audio_selection']['last_sample'], 25402496)
        self.assertAlmostEqual(entry['duration_s'], 25402496/48000, places=6)
        self.assertEqual(entry['audio_bytes'], 4234221)
        page = pages.shell(entry, pages.manifest_for(entry))
        for expected in ('Mail: 1 sent', 'Robust call', 'PACTOR-2 into PACTOR-3',
                         'UELVVKGGW7PW', 'FS Y accepted at 06:57:06Z',
                         '6,957 message bytes', '3,632 bytes in 15 blocks',
                         'acknowledged=3863', 'FC EM HUTT7X0LATTE 11751 4323 0',
                         'supports receipt of our message by K4MSU',
                         'operator separately confirms', 'long message received',
                         'No FF or CMS onward delivery confirmation was logged',
                         '07:04:10Z', 'HUTT7X0LATTE receive FAILED',
                         'began 0x31, not SOH — the link delivered this message short of its head',
                         'session ended: transfer unconfirmed', 'no confirmed radio close',
                         'operator approved this contact for the logbook'):
            self.assertIn(expected, page)
        for forbidden in ('link closed', 'closed cleanly', 'destination receipt confirmed',
                          '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
            self.assertNotIn(forbidden, page)
            self.assertNotIn(forbidden, json.dumps(entry))

    def test_ve3kpg_robust_p3_send_and_partial_receive_link_dropped(self):
        import logbook_pages as pages
        entry = next(e for e in self.data['entries']
                     if e['id'] == '2026-12-18-062728-ve3kpg-pactor-3')
        self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                          entry['dial_hz'], entry['centre_hz'], entry['started_utc']),
                         ('W9SSJ', 'VE3KPG', 'PACTOR-3', '80 m', 3583500, 3585000,
                          '2026-12-18T06:27:28Z'))
        self.assertEqual(entry['transcript_facts'],
                         dict(sent=['D4M4X9HGJKP5'], received=[], close=False))
        self.assertEqual(entry['outcome'], dict(complete=True, close=False, partial=True,
                                               synthetic=False, sent=1, received=0,
                                               delivered=0, link='dropped'))
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual(entry['session_id'], '748ef0f3-50ed-41bc-8ce4-bd5b374744ad')
        self.assertEqual(entry['audio_selection']['last_sample'], 22672000)
        self.assertAlmostEqual(entry['duration_s'], 22672000/48000, places=6)
        self.assertEqual(entry['audio_bytes'], 3779181)
        page = pages.shell(entry, pages.manifest_for(entry))
        for expected in ('Mail: 1 sent · link dropped', 'Robust call', 'PACTOR-2 into PACTOR-3',
                         'D4M4X9HGJKP5', '06:29:09Z', '3,637 bytes in 15 blocks',
                         'acknowledged=3887', 'FC EM HUTT7X0LATTE 11751 4323 0',
                         'supports receipt of our message by VE3KPG',
                         'No FF or CMS onward delivery confirmation was logged',
                         '3,760 of 4,323 compressed bytes', 'unconfirmed CS4',
                         'session ended: operator QRT identification deadline',
                         'that one can go in the logbook with link dropped'):
            self.assertIn(expected, page)
        for forbidden in ('link closed', 'closed cleanly', 'destination receipt confirmed',
                          '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
            self.assertNotIn(forbidden, page)
            self.assertNotIn(forbidden, json.dumps(entry))

    def test_ve3kpg_p4_long_send_keeps_delivery_and_close_unconfirmed(self):
        import logbook_pages as pages
        entry = next(e for e in self.data['entries']
                     if e['id'] == '2026-12-18-054201-ve3kpg-pactor-4')
        self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                          entry['dial_hz'], entry['centre_hz'], entry['started_utc']),
                         ('W9SSJ', 'VE3KPG', 'PACTOR-4', '80 m', 3583500, 3585000,
                          '2026-12-18T05:42:01Z'))
        self.assertEqual(entry['transcript_facts'],
                         dict(sent=['EX4DKMF7YHBJ'], received=[], close=False))
        self.assertEqual(entry['outcome'], dict(complete=True, close=False, partial=False,
                                               synthetic=False, sent=1, received=0, delivered=0))
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual(entry['session_id'], '8afc33fd-d029-47a6-b5a1-d8c22afbc399')
        self.assertEqual(entry['audio_selection']['last_sample'], 9174784)
        self.assertAlmostEqual(entry['duration_s'], 9174784/48000, places=6)
        self.assertEqual(entry['audio_bytes'], 1529709)
        self.assert_matched_asset(entry)
        self.assertTrue(all(pin['path'].startswith('data/evidence/') for pin in entry['evidence_pins']))
        page = pages.shell(entry, pages.manifest_for(entry))
        for expected in ('Mail: 1 sent', 'EX4DKMF7YHBJ',
                         'PACTOR long test', '6,951 message bytes', '3,633 bytes in 15 blocks',
                         'FS Y was logged at 05:43:44Z', 'later sent FF after the whole message',
                         'we sent FQ', 'CMS onward delivery is unconfirmed in-session',
                         '40 → 69 → 141 → 203 → 513 → 1,031 bytes', 'final 566-byte packet',
                         'asked up with T27', 'LINK DOWN: close deadline',
                         'not a confirmed radio close', 'operator approved this contact'):
            self.assertIn(expected, page)
        for forbidden in ('link closed', 'closed cleanly', 'destination receipt confirmed',
                          '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
            self.assertNotIn(forbidden, page)
            self.assertNotIn(forbidden, json.dumps(entry))

    def test_ve3kpg_second_p4_receive_records_two_messages_and_clean_close(self):
        import logbook_pages as pages
        entry = next(e for e in self.data['entries']
                     if e['id'] == '2026-12-18-022455-ve3kpg-pactor-4')
        self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                          entry['dial_hz'], entry['centre_hz'], entry['started_utc']),
                         ('W9SSJ', 'VE3KPG', 'PACTOR-4', '40 m', 7089500, 7091000,
                          '2026-12-18T02:24:55Z'))
        self.assertEqual(entry['transcript_facts'],
                         dict(sent=[], received=['8I2XNWW9SZ6E', 'EUV420OFY3VP'], close=True))
        self.assertEqual(entry['outcome'], dict(complete=True, close=True, partial=False,
                                               synthetic=False, sent=0, received=2, delivered=0))
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual(entry['transcript_lines'], [])
        self.assertEqual(entry['audio_bytes'], 2814381)
        self.assert_matched_asset(entry)
        self.assertEqual(entry['assets'][0]['store'], 'audio')
        self.assertEqual(entry['session_id'], 'eeca59dc-f5e2-4a52-a187-cdab6714d7b8')
        self.assertEqual(entry['transcript_sha256'],
                         '2dfb61c8c137eb60ab11f178319752f8db2eddb0997fbdc8571d95a33dc56a7e')
        self.assertEqual(entry['audio_selection']['last_sample'], 16883072)
        self.assertAlmostEqual(entry['duration_s'], 16883072/48000, places=6)
        self.assertTrue(all(pin['path'].startswith('data/evidence/') for pin in entry['evidence_pins']))
        page = pages.shell(entry, pages.manifest_for(entry))
        for expected in ('Mail: 2 received', '8I2XNWW9SZ6E', 'EUV420OFY3VP',
                         'Winlink Wednesday Roster Published (16 December 2026, Episode #536)',
                         'Fwd: lorem test 2', '1,358 message bytes', '722 compressed bytes',
                         '11,750 message bytes', '4,325 compressed bytes', '02:27:17Z',
                         '02:27:48Z (30.910 seconds)', '02:27:52Z',
                         '02:30:31Z (158.763 seconds)', 'normal shorts with some longs',
                         'RMS Trimode 1.4.4.9', 'FN04VE', 'Ctrl-G', 'closed cleanly',
                         'operator QRT complete', 'public bulletin'):
            self.assertIn(expected, page)
        for forbidden in ('close unconfirmed', 'QRT not confirmed', 'longest',
                          'destination receipt confirmed', '/'+'Users/', '/'+'private/',
                          'operator-data', 'scratchpad'):
            self.assertNotIn(forbidden, page)
            self.assertNotIn(forbidden, json.dumps(entry))

    def test_ve3kpg_full_p4_receive_keeps_local_qrt_unconfirmed(self):
        import logbook_pages as pages
        entry = next(e for e in self.data['entries']
                     if e['id'] == '2026-12-18-015200-ve3kpg-pactor-4')
        self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                          entry['dial_hz'], entry['centre_hz'], entry['started_utc']),
                         ('W9SSJ', 'VE3KPG', 'PACTOR-4', '40 m', 7089500, 7091000,
                          '2026-12-18T01:52:00Z'))
        self.assertEqual(entry['transcript_facts'],
                         dict(sent=[], received=['22LUY016EUUJ'], close=False))
        self.assertEqual(entry['outcome'], dict(complete=True, close=False, partial=False,
                                               synthetic=False, sent=0, received=1, delivered=0))
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual(entry['transcript_lines'], [])
        self.assertEqual(entry['audio_bytes'], 2729709)
        self.assert_matched_asset(entry)
        self.assertEqual(entry['assets'][0]['store'], 'audio')
        self.assertEqual(entry['session_id'], 'c1ea17c2-40a9-48d4-9521-6ecc35b7ed5a')
        self.assertEqual(entry['transcript_sha256'],
                         'c13119d20bf6fc6c36659955851e57d18369aaeb9a72d4b95dd1dc33b0fc9402')
        self.assertEqual(entry['audio_selection']['last_sample'], 16374912)
        self.assertAlmostEqual(entry['duration_s'], 341.144, places=6)
        self.assertTrue(all(pin['path'].startswith('data/evidence/') for pin in entry['evidence_pins']))
        page = pages.shell(entry, pages.manifest_for(entry))
        for expected in ('Mail: 1 received', '22LUY016EUUJ', 'Fwd: lorem test 2',
                         '11,751 message bytes', '4,322 compressed bytes',
                         '01:54:27Z', '01:57:07Z (160 seconds)', 'PACTOR-4 normal shorts',
                         'RMS Trimode 1.4.4.9', 'FN04VE', 'local QRT (Ctrl-G)',
                         'QRT not confirmed in 30 s; stopped locally',
                         'No confirmed radio close is claimed.'):
            self.assertIn(expected, page)
        for forbidden in ('link closed', 'longest', 'destination receipt confirmed',
                          '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
            self.assertNotIn(forbidden, page)
            self.assertNotIn(forbidden, json.dumps(entry))

    def test_ws8eoc_send_keeps_subsequent_receive_partial(self):
        import logbook_pages as pages
        entry = next(e for e in self.data['entries']
                     if e['id'] == '2026-12-17-184244-ws8eoc-pactor-3')
        self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                          entry['dial_hz'], entry['centre_hz'], entry['started_utc']),
                         ('W9SSJ', 'WS8EOC', 'PACTOR-3', '40 m', 7100000, 7101500,
                          '2026-12-17T18:42:44Z'))
        self.assertEqual(entry['transcript_facts'],
                         dict(sent=['9K9HOU16JJ6Q'], received=[], close=False))
        self.assertEqual(entry['outcome'], dict(complete=True, close=False, partial=True,
                                               synthetic=False, sent=1, received=0, delivered=0))
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual(entry['transcript_lines'], [])
        self.assertEqual(entry['audio_bytes'], 4616109)
        self.assert_matched_asset(entry)
        self.assertEqual(entry['assets'][0]['store'], 'audio')
        self.assertTrue(all(pin['path'].startswith('data/evidence/') for pin in entry['evidence_pins']))
        self.assertEqual(entry['audio_selection']['last_sample'], 27693056)
        page = pages.shell(entry, pages.manifest_for(entry))
        for expected in ('Mail: 1 sent', '9K9HOU16JJ6Q: sent (FS Y)', '18:44:32Z',
                         'Fwd: lorem test 2', 'RMS Trimode 1.4.4.0', 'EN72QQ',
                         'the receive did not complete before WS8EOC ended the link.',
                         'No completed receive or confirmed radio close is claimed.'):
            self.assertIn(expected, page)
        for forbidden in ('Mail: 1 received', 'link closed', 'destination receipt confirmed'):
            self.assertNotIn(forbidden, page)
        for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
            self.assertNotIn(forbidden, json.dumps(entry))

    def test_k4msu_winlink_wednesday_receive_and_terminal_acknowledgment(self):
        import logbook_pages as pages
        entry = next(e for e in self.data['entries']
                     if e['id'] == '2026-12-17-154609-k4msu-pactor-3')
        self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                          entry['dial_hz'], entry['centre_hz'], entry['started_utc']),
                         ('W9SSJ', 'K4MSU', 'PACTOR-3', '40 m', 7101000, 7102500,
                          '2026-12-17T15:46:09Z'))
        self.assertEqual(entry['transcript_facts'],
                         dict(sent=[], received=['2Y04QA3BZQIX', 'PPON2H0WWBHY'], close=True))
        self.assertEqual(entry['outcome'], dict(complete=True, close=True, partial=False,
                                               synthetic=False, sent=0, received=2, delivered=0))
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual(entry['transcript_lines'], [])
        self.assertEqual(entry['audio_bytes'], 2180205)
        self.assert_matched_asset(entry)
        self.assertEqual(entry['assets'][0]['store'], 'audio')
        self.assertTrue(all(pin['path'].startswith('data/evidence/') for pin in entry['evidence_pins']))
        self.assertEqual(entry['audio_selection']['last_sample'], 13078528)
        page = pages.shell(entry, pages.manifest_for(entry))
        for expected in ('Mail: 2 received · link closed', 'PPON2H0WWBHY', '2Y04QA3BZQIX',
                         'Winlink Wednesday Net Confirmation (Episode #536)',
                         'Welcome to Winlink Wednesday!', 'RMS Trimode 1.4.4.0', 'EM56UO',
                         'PACTOR-1 connect', 'received speed levels SL1 to SL2',
                         'The gateway closed the mail session with FQ.',
                         'The radio session ended with the final P3 terminal acknowledgment.'):
            self.assertIn(expected, page)
        for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
            self.assertNotIn(forbidden, json.dumps(entry))

    def test_ws8eoc_lorem_receive_and_terminal_acknowledgment(self):
        import logbook_pages as pages
        entry = next(e for e in self.data['entries']
                     if e['id'] == '2026-12-17-151842-ws8eoc-pactor-3')
        self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                          entry['dial_hz'], entry['centre_hz'], entry['started_utc']),
                         ('W9SSJ', 'WS8EOC', 'PACTOR-3', '40 m', 7100000, 7101500,
                          '2026-12-17T15:18:42Z'))
        self.assertEqual(entry['transcript_facts'],
                         dict(sent=[], received=['V11CX5FTG5JQ'], close=True))
        self.assertEqual(entry['outcome'], dict(complete=True, close=True, partial=False,
                                               synthetic=False, sent=0, received=1, delivered=0))
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual(entry['transcript_lines'], [])
        self.assertEqual(entry['audio_bytes'], 1590381)
        self.assert_matched_asset(entry)
        self.assertEqual(entry['assets'][0]['store'], 'audio')
        self.assertTrue(all(pin['path'].startswith('data/evidence/') for pin in entry['evidence_pins']))
        self.assertEqual(entry['audio_selection']['last_sample'], 9539200)
        page = pages.shell(entry, pages.manifest_for(entry))
        for expected in ('Mail: 1 received · link closed', 'V11CX5FTG5JQ',
                         'lorem test 2', 'RMS Trimode 1.4.4.0', 'EN72QQ',
                         'PACTOR-1 connect', 'received speed levels SL1 to SL4',
                         'The gateway closed the mail session with FQ.',
                         'The radio session ended with the final P3 terminal acknowledgment.'):
            self.assertIn(expected, page)
        for forbidden in ('@', '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
            self.assertNotIn(forbidden, json.dumps(entry))

    def test_ve3kpg_lorem_receive_and_gateway_close(self):
        import logbook_pages as pages
        entry = next(e for e in self.data['entries']
                     if e['id'] == '2026-12-16-204253-ve3kpg-pactor-4')
        self.assertEqual((entry['local'], entry['peer'], entry['mode'], entry['band'],
                          entry['dial_hz'], entry['centre_hz'], entry['started_utc']),
                         ('W9SSJ', 'VE3KPG', 'PACTOR-4', '40 m', 7089500, 7091000,
                          '2026-12-16T20:42:53Z'))
        self.assertEqual(entry['transcript_facts'],
                         dict(sent=[], received=['6PA3SJ2KVYOH'], close=True))
        self.assertEqual(entry['outcome'], dict(complete=True, close=True, partial=False,
                                               synthetic=False, sent=0, received=1, delivered=0))
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual(entry['transcript_lines'], [])
        self.assertEqual(entry['audio_bytes'], 1554477)
        self.assert_matched_asset(entry)
        self.assertEqual(entry['assets'][0]['store'], 'audio')
        self.assertTrue(all(pin['path'].startswith('data/evidence/') for pin in entry['evidence_pins']))
        page = pages.shell(entry, pages.manifest_for(entry))
        for expected in ('Mail: 1 received · link closed', '6PA3SJ2KVYOH',
                         'lorem test', 'RMS Trimode 1.4.4.9', 'FN04VE',
                         'The gateway closed the mail session with FQ.'):
            self.assertIn(expected, page)
        for forbidden in ('@', '/'+'Users/', '/'+'private/', 'operator-data'):
            self.assertNotIn(forbidden, json.dumps(entry))

    def test_winlink_wednesday_checkins_keep_transfer_and_close_evidence_separate(self):
        import logbook_pages as pages
        expected = {
            '2026-12-16-145638-ws8eoc-pactor-4': ('WS8EOC', 'PACTOR-4', '80 m', 3595000, 'KNPT6ZUVN219', False, 1454637),
            '2026-12-16-152602-ns0a-vara': ('NS0A', 'VARA', '40 m', 7100500, '1SZTG6UBGVVU', False, 859245),
            '2026-12-16-153048-w6ids-ardop': ('W6IDS', 'ARDOP', '40 m', 7102300, '4ZVQTCWEV83D', True, 1491693),
        }
        entries = {e['id']: e for e in self.data['entries'] if e['id'] in expected}
        self.assertEqual(entries.keys(), expected.keys())
        for entry_id, (peer, mode, band, dial, mid, close, audio_bytes) in expected.items():
            with self.subTest(entry=entry_id):
                entry = entries[entry_id]
                self.assertEqual((entry['peer'], entry['mode'], entry['band'], entry['dial_hz']),
                                 (peer, mode, band, dial))
                self.assertEqual(entry['transcript_facts'], dict(sent=[mid], received=[], close=close))
                self.assertEqual(entry['outcome'], dict(complete=True, close=close, partial=False,
                                                       synthetic=False, sent=1, received=0, delivered=0))
                self.assertTrue(catalogue.admissible(entry))
                self.assertEqual(entry['feature'], 'Winlink Wednesday check-in.')
                self.assertEqual(entry['transcript_lines'], [])
                self.assertNotIn('content', entry)
                self.assertEqual(entry['audio_bytes'], audio_bytes)
                self.assert_matched_asset(entry)
                self.assertEqual(entry['assets'][0]['store'], 'audio')
                self.assertEqual(entry['assets'][0]['bytes'], audio_bytes)
                self.assertTrue(all(pin['path'].startswith('data/evidence/') for pin in entry['evidence_pins']))
                page = pages.shell(entry, pages.manifest_for(entry))
                self.assertIn('Mail: 1 sent'+(' · link closed' if close else ''), page)
                self.assertIn('The gateway accepted the message with FS Y.', page)
                self.assertIn('The gateway answered FF after the message body.', page)
                self.assertIn('FQ', page)
                self.assertNotIn('destination receipt confirmed', page)
                for forbidden in ('@', '/'+'Users/', '/'+'private/', 'operator-data', 'Subject:', 'To:', 'From:'):
                    self.assertNotIn(forbidden, json.dumps(entry))
        pactor = entries['2026-12-16-145638-ws8eoc-pactor-4']
        window = pactor['audio_selection']
        self.assertEqual((window['first_sample'], window['last_sample'], window['sample_rate']),
                         (0, 8724352, 48000))
        self.assertEqual(window['sha256'], pactor['source_recording']['sha256'])
        self.assertIn('The operator interrupted the link close; no acknowledged close was recorded.',
                      pages.shell(pactor, pages.manifest_for(pactor)))

    def test_k9ajc_email_contacts_have_separate_recording_windows_and_completion(self):
        expected = {
            '2026-12-16-054605-k9ajc-vara-chat': (1, 0, 3734444, 14571860, [[12167596, 12168532]]),
            '2026-12-16-055454-k9ajc-vara-chat': (0, 1, 29122428, 36048972, [[31501692, 31502412]]),
        }
        contacts = [e for e in self.data['entries'] if e['id'] in expected]
        self.assertEqual(len(contacts), 2)
        self.assertEqual(len({e['session_id'] for e in contacts}), 2)
        for entry in contacts:
            sent, received, first, last, gaps = expected[entry['id']]
            self.assertTrue(catalogue.admissible(entry))
            self.assertEqual((entry['outcome']['sent'], entry['outcome']['received']), (sent, received))
            self.assertFalse(entry['outcome']['close'])
            self.assertEqual(entry['completion_evidence']['source'], 'vara-chat-email')
            self.assertEqual(len(entry['completion_evidence']['sent']), sent)
            self.assertEqual(len(entry['completion_evidence']['received']), received)
            window = entry['audio_selection']
            self.assertEqual((window['first_sample'], window['last_sample'], window['gaps']), (first, last, gaps))
            self.assertEqual(window['sample_rate'], 48000)
            self.assertAlmostEqual(entry['duration_s'], (last-first)/48000, places=6)
            self.assertEqual((entry['band'], entry['dial_hz'], entry['bandwidth_hz']), ('80 m', 3595000, 500))
            self.assert_matched_asset(entry)
            text = '\n'.join(line['text'] for line in entry['transcript_lines'])
            self.assertIn('<QSYF>000003594250</QSYF>', text)
            for forbidden in ('@', '/Users', 'operator-data', '<SBJ:', '<TO:', '<RE:', '<FRM:'):
                self.assertNotIn(forbidden, json.dumps(entry))
            if sent:
                self.assertIn('<SMR>', text)
                self.assertIn('<ER>', text)
                self.assertIn('what is going on\r\nhope you are well', text)
            else:
                self.assertIn('[framing warning: Invalid VARA chat message length; raw]', text)
                self.assertIn('239 <QSYR>\\r\\n<SM><MSG:Thank you', text)
                self.assertIn('«[address withheld]»', text)
            self.assertIn('text both ways · 1 message ' + ('sent' if sent else 'received'), catalogue.public_outcome(entry))

    def test_wx5oke_relayed_email_uses_the_contact_window_and_console_receipts(self):
        entry = next(e for e in self.data['entries'] if e['id'] == '2026-12-23-101348-wx5oke-vara-chat')
        self.assertTrue(catalogue.admissible(entry))
        self.assertEqual((entry['outcome']['sent'], entry['outcome']['received']), (0, 1))
        self.assertFalse(entry['outcome']['close'])
        self.assertEqual((entry['band'], entry['dial_hz'], entry['bandwidth_hz']), ('40 m', 7105000, 500))
        window = entry['audio_selection']
        self.assertEqual((window['first_sample'], window['last_sample']), (104948480, 109373184))
        self.assertAlmostEqual(entry['duration_s'], 4424704/48000, places=6)
        self.assertTrue(all(ref.rsplit('/', 1)[1].startswith('console.log:')
                            for line in entry['chat_exchange']['tx'] for ref in line['ack_evidence']))
        text = '\n'.join(line['text'] for line in entry['transcript_lines'])
        self.assertIn('<QSYF>000007104250</QSYF>', text)
        self.assertIn('<SM><MSG:thank you and to you as well', text)
        self.assertIn('«[address withheld]»', text)
        self.assertIn('<SMR>', text)
        for forbidden in ('@', 'hey there', '/Users', 'operator-data', '<SBJ:', '<FRM:', '<TME:'):
            self.assertNotIn(forbidden, json.dumps(entry))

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
            ([dict(direction='rx', status='CRC pass')], True),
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
        candidates = [c for c in self.data['candidates'] if c.get('activity') == 'VARA chat' and c.get('recovery_source') == 'retained-evidence-1205']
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
        entries = [e for e in self.data['entries'] if e['activity'] == 'VARA chat' and e.get('recovery_source') == 'retained-evidence-1205']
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
        entries = [e for e in self.data['entries'] if e['activity'] == 'VARA chat' and e.get('recovery_source') == 'retained-evidence-1205']
        recorded = [e for e in entries if e['assets']]
        self.assertEqual(len(recorded), 5)
        for entry in recorded:
            with self.subTest(entry=entry['id']):
                self.assertEqual(len(entry['assets']), 1)
                asset = entry['assets'][0]
                self.assertEqual(asset['store'], 'audio')
                if entry['id'] == '2026-11-08-211743-ve2ims-vara-chat':
                    self.assert_matched_asset(entry)
                else:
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
        self.assertIn('<summary>Session summary', logbook_pages.shell(entry, logbook_pages.manifest_for(entry)))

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
                    if identity == '2026-12-04-045806-k4msu-pactor-3':
                        self.assertEqual(asset['path'], identity + '/listen.mp3')
                    else:
                        self.assert_matched_asset(entry)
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
                self.assert_matched_asset(entry)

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

    def test_a_refused_call_is_listed_and_claims_no_mail(self):
        import logbook_pages as pages
        call = next(e for e in self.data['entries'] if e['id'] == '2026-12-29-183918-ko0ooo-data2g')
        self.assertFalse(catalogue.mail_moved(call))
        self.assertTrue(catalogue.admissible(call))
        self.assertEqual(catalogue.public_outcome(call), 'call refused · no mail moved')
        page = pages.shell(call, pages.manifest_for(call))
        self.assertNotIn('Mail: ', page)
        for expected in ('not listening', 'no mail moved either way', 'joins the two calls end to end'):
            self.assertIn(expected, page)

    def test_second_pactor_4_mail_binds_the_delivering_flight(self):
        import logbook_pages as pages
        mail = next(e for e in self.data['entries'] if e['id'] == '2026-12-15-152957-ws8eoc-pactor-4')
        self.assertEqual((mail['mode'], mail['activity'], mail['band']), ('PACTOR-4', 'Winlink mail', '40 m'))
        self.assertEqual(mail['session_id'], 'ac782725-2e54-4b6c-9ce3-efc8e7642693')
        self.assertEqual(mail['transcript_facts'], dict(sent=['M1DHYH517HDT'], received=[], close=False))
        self.assertEqual((mail['outcome']['sent'], mail['outcome']['delivered'], mail['outcome']['close']), (1, 1, False))
        self.assertEqual(mail['completion_evidence']['message_ids'], ['M1DHYH517HDT'])
        self.assertEqual(mail['completion_evidence']['received_utc'], '2026-12-15T15:31:33Z')
        self.assertTrue(catalogue.admissible(mail))
        self.assertNotIn('feature', mail)
        outcome = '1 sent · destination receipt confirmed · link dropped'
        self.assertEqual(catalogue.public_outcome(mail), outcome)
        page = pages.shell(mail, pages.manifest_for(mail))
        self.assertIn('<span id="badge">PACTOR-4</span> · 40 m', page)
        self.assertIn('Mail: ' + outcome, page)
        self.assertIn('The gateway answered FF after the message body.', page)
        self.assertIn('with no acknowledged close.', page)

    def test_third_pactor_4_mail_binds_receipt_and_gateway_requested_speed_steps(self):
        import logbook_pages as pages
        mail = next(e for e in self.data['entries'] if e['id'] == '2026-12-16-005315-k4msu-pactor-4')
        self.assertEqual((mail['peer'], mail['mode'], mail['activity'], mail['band'], mail['dial_hz']),
                         ('K4MSU', 'PACTOR-4', 'Winlink mail', '80 m', 3593500))
        self.assertEqual(mail['session_id'], '9634f787-8d5e-4e5c-8314-3be2dcecd963')
        self.assertEqual(mail['transcript_sha256'], '83932ed2f1e159118ae5b02928336edc546e8baca386fda6d74fafbfe66ea13f')
        self.assertEqual(mail['source_recording']['sha256'], '271442cef5dff76f7ba7e15cefbfecee697f8c7186391952a1e8248cc264a080')
        self.assertEqual(mail['transcript_facts'], dict(sent=[], received=[], close=False))
        self.assertEqual((mail['outcome']['sent'], mail['outcome']['received'],
                          mail['outcome']['delivered'], mail['outcome']['close']), (1, 0, 1, False))
        self.assertEqual(mail['completion_evidence']['message_ids'], ['3V19AQUPFF1J'])
        self.assertEqual(mail['completion_evidence']['received_utc'], '2026-12-16T00:56:45Z')
        self.assertEqual(mail['speed_evidence']['levels'], [2, 3, 4])
        self.assertEqual(mail['speed_evidence']['requested_by'], 'peer')
        self.assertIn(mail['speed_evidence']['source'], mail['evidence'])
        self.assertRegex(mail['speed_evidence']['sha256'], r'^[0-9a-f]{64}$')
        self.assertTrue(catalogue.admissible(mail))
        outcome = '1 sent · destination receipt confirmed · link dropped'
        self.assertEqual(catalogue.public_outcome(mail), outcome)
        page = pages.shell(mail, pages.manifest_for(mail))
        self.assertIn('<span id="badge">PACTOR-4</span> · 80 m', page)
        self.assertIn('Mail: ' + outcome, page)
        self.assertIn('Gateway-requested SL2 → SL3 → SL4 during the mail transfer.', page)
        self.assertIn('The gateway accepted the message with FS Y.', page)
        self.assertIn('No far-end FF or acknowledged close was recorded.', page)
        self.assertEqual(mail['transcript_lines'], [])

    def test_recent_public_transcripts_select_transactions_without_product_greetings(self):
        for entry in self.data['entries']:
            if entry['started_utc'] < '2026-12-03T00:00:00Z':
                continue
            if entry['activity'] == 'VARA chat':
                self.assertEqual(entry['completion_evidence']['source'], 'vara-chat-email')
                self.assertTrue(entry['transcript_lines'])
                for line in entry['transcript_lines']:
                    self.assertGreater(line['line'], 0)
                    self.assertRegex(line['text'], rf"^{entry['started_utc'][:10]}T[0-9:.]+\+00:00 (W9SSJ|{entry['peer']})(:| \[framing warning:)")
                    self.assertNotRegex(line['text'], r'@|<SBJ:|<TO:|<FRM:|<RE:|<TME:|/Users|operator-data')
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
        self.assertIn('/logbook/mode/aether-hf/', text)
        self.assertIn('/logbook/activity/radiopost-mail/', text)
        self.assertIn('name="activity" value="RadioPost mail"', text)
        self.assertIn('name="activity" value="Winlink mail"', text)
        self.assertTrue({'modes','results','run','operate','chat'}.issubset(Links(text).ids))
        start=(catalogue.ROOT/'site/start/index.html').read_text()
        self.assertTrue({'winlink','console','chat'}.issubset(Links(start).ids))
        self.assertIn('/pactor/',(catalogue.ROOT/'site/about/index.html').read_text())

    def test_inventory_verdicts_use_original_completion_and_keep_gaps(self):
        admitted=[e for e in self.data['entries'] if catalogue.admissible(e)]
        self.assertTrue({'NS0A','N5TW','KB5LZK','W6IDS','K4MSU'}.issubset({e['peer'] for e in admitted}))
        self.assertFalse(any(e['mode'] == 'PACTOR-2' for e in admitted))
        self.assertEqual([e['id'] for e in admitted if e['mode'] == 'PACTOR-4'],
                         ['2026-12-30-151109-ve3kpg-pactor-4', '2026-12-30-150138-ws8eoc-pactor-4', '2026-12-24-055613-k4msu-pactor-4', '2026-12-24-012243-ws8eoc-pactor-4', '2026-12-23-200547-ve3kpg-pactor-4', '2026-12-19-164507-ve3kpg-pactor-4', '2026-12-19-045229-k4msu-pactor-4', '2026-12-18-160011-k4msu-pactor-4', '2026-12-18-054201-ve3kpg-pactor-4', '2026-12-18-022455-ve3kpg-pactor-4', '2026-12-18-015200-ve3kpg-pactor-4', '2026-12-16-204253-ve3kpg-pactor-4', '2026-12-16-145638-ws8eoc-pactor-4', '2026-12-16-005315-k4msu-pactor-4', '2026-12-15-152957-ws8eoc-pactor-4',
                          '2026-12-13-002111-ws8eoc-pactor-4'])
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
        for e in self.data['entries']:
            if not catalogue.admissible(e):
                continue
            detail = logbook_pages.shell(e, logbook_pages.manifest_for(e))
            self.assertNotIn('Release ', detail)
            self.assertNotIn('software:', detail)

    def test_every_mode_uses_template_without_public_gap_disclosures(self):
        import logbook_pages
        import recorded_exchange as exchange
        for mode in ('PACTOR-1','PACTOR-3','PACTOR-4','VARA','ARDOP','ARDOP Burst','Data2G','Mercury','Aether HF','Voice'):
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
            'VARA chat · text both ways': 'chat text↑↓',
            'VARA chat · text received · 2 messages received': 'chat text↓ ↓2',
            'call refused · no mail moved': 'call refused no mail',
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

    @unittest.skipUnless(shutil.which('node'), 'Node is required to read the catalogue as the page does')
    def test_the_home_page_accepts_every_published_contact(self):
        import logbook_pages as pages
        rows = pages.public_rows()
        script = '''
import {readFileSync} from 'node:fs';
const {publicContacts} = await import(process.argv[1]);
const {compactOutcome} = await import(process.argv[2]);
const rows = publicContacts(JSON.parse(readFileSync(0, 'utf8')));
console.log(JSON.stringify(rows.map(row => [row.id, compactOutcome(row.outcome)])));
'''
        js = catalogue.ROOT/'site/js'
        command = [shutil.which('node'), '--input-type=module', '-e', script,
                   (js/'demo/public-qsos.mjs').as_uri(), (js/'logbook/ledger-values.mjs').as_uri()]
        hermetic.guard.admit(command, os.environ, exact=True)
        result = subprocess.run(
            command, input=json.dumps(rows), capture_output=True, text=True, encoding='utf-8', timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout),
                         [[row['id'], pages.compact_outcome(row['outcome'])] for row in rows])

    def test_every_contact_sits_in_the_band_of_its_dial_frequency(self):
        for e in self.data['entries']:
            if e.get('dial_hz'):
                self.assertEqual(e['band'],catalogue.band_of(e['dial_hz']),e['id'])
        self.assertEqual(catalogue.band_of(21_091_500),'15 m')
        with self.assertRaises(ValueError):
            catalogue.validate(dict(entries=[dict(self.data['entries'][0],band='20 m',dial_hz=21_100_000)]),verify_assets=False)

    def test_overview_figures_put_21_mhz_in_15_m_and_show_only_the_modems(self):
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
        self.assertTrue(all(m.startswith(('PACTOR','VARA','ARDOP','Data2G','Mercury','Aether HF','Sabir')) for m in shown))
        extra=[dict(rows[0],id=f'x-{m}',mode=m) for m in ('PACTOR-2','PACTOR-4','Sabir','ALE','RTTY')]
        self.assertEqual({r['mode'] for r in logbook_pages.overview(extra)},{'PACTOR-2','PACTOR-4','Sabir'})

    def test_station_figures_and_traces_follow_the_catalogue(self):
        import math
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
        entry=next(e for e in data['entries'] if e['assets'] and not e.get('replay') and catalogue.admissible(e))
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
