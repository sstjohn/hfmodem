# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Static-link checks: no browser script is needed to resolve site navigation."""
import html
import tempfile
import unittest
import base64
import gzip
import hashlib
import json
import re
import importlib.util
import subprocess
import sys
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
import build
import indexnow


class Links(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.hrefs = []
        self.assets = []
        self.ids = set()
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.add(attrs['id'])
        if tag == 'a' and 'href' in attrs:
            self.hrefs.append(attrs['href'])
        if tag == 'link' and 'href' in attrs:
            self.assets.append(attrs['href'])
        if tag in ('script', 'img') and 'src' in attrs:
            self.assets.append(attrs['src'])


class SiteBuild(unittest.TestCase):
    def test_overview_docs_follow_the_logbook_home_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            home = (root / 'index.html').read_text()
            about = (root / 'about/index.html').read_text()
            self.assertIn('<title>W9SSJ station logbook · hfmodem</title>', home)
            self.assertIn('<h1 class="visually-hidden">W9SSJ station logbook</h1>', home)
            contact_id = '2026-12-15-152957-ws8eoc-pactor-4'
            self.assertIn('/examples/logbook/' + contact_id + '/', home)
            contact = (root / 'examples/logbook' / contact_id / 'index.html').read_text()
            self.assertIn('Mail: 1 sent · destination receipt confirmed · link dropped', contact)
            self.assertIn('The gateway answered FF after the message body.', contact)
            third_id = '2026-12-16-005315-k4msu-pactor-4'
            self.assertIn('/examples/logbook/' + third_id + '/', home)
            third = (root / 'examples/logbook' / third_id / 'index.html').read_text()
            self.assertIn('Mail: 1 sent · destination receipt confirmed · link dropped', third)
            self.assertIn('Gateway-requested SL2 → SL3 → SL4 during the mail transfer.', third)
            self.assertIn('The gateway accepted the message with FS Y.', third)
            self.assertIn('No far-end FF or acknowledged close was recorded.', third)
            for entry_id, closed in (
                    ('2026-12-16-145638-ws8eoc-pactor-4', False),
                    ('2026-12-16-152602-ns0a-vara', False),
                    ('2026-12-16-153048-w6ids-ardop', True)):
                self.assertIn('/examples/logbook/'+entry_id+'/', home)
                checkin = (root/'examples/logbook'/entry_id/'index.html').read_text()
                self.assertIn('Winlink Wednesday check-in.', checkin)
                self.assertIn('Mail: 1 sent'+(' · link closed' if closed else ''), checkin)
                self.assertIn('The gateway answered FF after the message body.', checkin)
                for transcript in re.findall(r'<pre\b[^>]*>(.*?)</pre>', checkin, re.S):
                    self.assertNotIn('@', transcript)
                for forbidden in ('Subject:', '/'+'Users/', '/'+'private/', 'operator-data'):
                    self.assertNotIn(forbidden, checkin)
            for night_id, night_expected in (
                ('2026-12-19-020521-k4msu-pactor-3', ['Mail: 1 sent · destination receipt confirmed · link closed', '5SQAHFLS2H9S', '436 of its 4,654 compressed bytes', '02:15:50Z']),
                ('2026-12-19-021756-ws8eoc-pactor-3', ['Mail: 1 sent · 1 received · destination receipt confirmed · link closed', '40TC0WV3Y8JY', 'VS0JY3CA4NP3', 'EOT 0xC4']),
                ('2026-12-19-045229-k4msu-pactor-4', ['Mail: 1 sent · destination receipt confirmed · link dropped', 'QQYYRMG3UIWN', '499 of its 4,658 compressed bytes']),
                ('2026-12-19-061537-ve3kpg-pactor-3', ['Mail: 1 sent · 1 received · destination receipt confirmed · link closed', 'SKD7O4VP8WOT', 'FS !499', 'EOT 0x61', '12,488-byte message', 'byte-identical']),
                ('2026-12-19-154229-ve3kpg-pactor-3', ['Mail: 1 sent · 2 received · destination receipt confirmed', 'DMC0CUGDHNP2', 'CLHEKHZCRG7N', 'EOT 0x19', 'EOT 0x3F']),
                ('2026-12-19-164507-ve3kpg-pactor-4', ['Mail: 1 sent · destination receipt confirmed · link dropped', 'PTGZVBTHTU4R', '4,839 message bytes']),
                ('2026-12-19-164945-ve3kpg-pactor-3', ['Mail: 1 sent · destination receipt confirmed · link closed', '4XO6EL1V8NEM', '17,132 message bytes']),
                ('2026-12-19-165631-kb2pcn-8-pactor-3', ['Mail: 1 sent · destination receipt confirmed · link closed', 'MX35E0NMHZA5']),
                ('2026-12-19-170642-ve1yz-pactor-3', ['Mail: 1 sent · destination receipt confirmed · link closed', 'PNNU2EYKSIPU']),
                ('2026-12-19-171138-n5trs-pactor-3', ['Mail: 1 sent · destination receipt confirmed', 'UEU93PZVSR4A']),
                ('2026-12-23-171035-k4msu-pactor-3', ['Mail: 1 sent · 1 received · link closed', 'WH96UMDQE5OB', 'N92UNI31LYNG', 'Winlink Wednesday Reminder (#537)', 'EOT 0x05']),
                ('2026-12-23-195320-n5tw-vara', ['Mail: 1 sent', 'OZJKOSB54V5L']),
                ('2026-12-23-195641-n5tw-ardop', ['Mail: 2 sent · link closed', 'K1ZTE9BRTUHI', 'K3S5S414NNW8']),
                ('2026-12-23-200547-ve3kpg-pactor-4', ['Mail: 1 sent', '744ZRXXJ4DRI']),
                ('2026-12-23-213421-w7owo-ardop-burst', ['Mail: 1 sent · link closed', 'ARDOP Burst', '0XPXKRWXRROQ']),
                ('2026-12-23-222717-k0si-ardop', ['Mail: 1 sent · link closed', 'ZCJ46C44BVNJ']),
                ('2026-12-23-223351-k4msu-pactor-3', ['Mail: 1 sent · link closed', 'NEXETNHWDIIE']),
                ('2026-12-24-012243-ws8eoc-pactor-4', ['Mail: 1 sent · destination receipt confirmed', '8TTY0E8SN17A']),
                ('2026-12-24-013427-ws8eoc-pactor-3', ['Mail: 1 sent', 'S1HXCX6D9J8V']),
                ('2026-12-24-055613-k4msu-pactor-4', ['Mail: 1 sent', 'QWZG5CCERH9H']),
                ('2026-12-24-060206-k4msu-pactor-3', ['Mail: 1 sent', '2FDLZ67LV2CV']),
                ('2026-12-24-064947-k4msu-pactor-3', ['Mail: 1 sent', '9IQ92MFD1TV5']),
                ('2026-12-24-065751-n5tw-ardop-burst', ['Mail: 1 sent', 'LH1OBJOBL1DF']),
                ('2026-12-24-141152-n5tw-ardop-burst', ['Mail: 1 sent · 1 received', 'OHKAZ3JFKKOV']),
                ('2026-12-24-141407-n5tw-ardop-burst', ['Mail: 1 sent', 'UFC9Z1WZ4HOV']),
                ('2026-12-24-141755-n5tw-ardop-burst', ['Mail: 1 sent', '8JIBH3WMFU7S']),
                ('2026-12-24-142728-n5tw-ardop-burst', ['Mail: 1 sent', '8YA49FFXPSYW']),
                ('2026-12-24-143552-n5tw-ardop-burst', ['Mail: 1 sent', 'RQ84YOZWSBIE']),
                ('2026-12-24-150819-n5tw-ardop-burst', ['Mail: 1 sent', '58Y1OSE9027C']),
                ('2026-12-24-173131-n5tw-ardop-burst', ['Mail: 1 sent · 1 received', 'I5RYTIN2DP5V']),
                ('2026-12-24-174843-w6ids-ardop-burst', ['Mail: 1 sent', 'R5TIDI0SBTXO']),
                ('2026-12-24-175041-w6ids-ardop-burst', ['Mail: 1 sent', 'FKXD8MXKOPKP']),
                ('2026-12-24-175748-n0lcr-1-ardop', ['Mail: 1 sent', '30PHFPDGZFEI']),
                ('2026-12-24-180543-ns0a-ardop-burst', ['Mail: 1 sent', 'BUZMLPS1CQUX']),
                ('2026-12-24-180757-ns0a-ardop-burst', ['Mail: 1 sent', 'L1J389ZCKHT1']),
                ('2026-12-24-181014-ns0a-ardop-burst', ['Mail: 1 sent', 'JFWLYMZ0972P']),
                ('2026-12-24-203612-ns0a-ardop-burst', ['Mail: 1 sent', 'U19XJCG9IS6T']),
                ('2026-12-24-205606-ns0a-ardop-burst', ['Mail: 1 sent', 'UUR3NOD2ZG1Q']),
                ('2026-12-24-210035-ns0a-ardop-burst', ['Mail: 1 sent', 'LKK94K3VOA02']),
                ('2026-12-25-212308-n5tw-ardop-burst', ['Mail: 1 sent · 1 received · link closed', 'ZF2VJSL2M0WG', 'R422WQPS8GSN', 'Winlink Wednesday Roster Published']),
                ('2026-12-25-214103-n5tw-ardop-burst', ['Mail: 1 sent · link closed', 'OE9LRTQ2O55A']),
                ('2026-12-25-221108-n5tw-ardop-burst', ['Mail: 1 received', 'WUCPJMBQQRQI']),
                ('2026-12-25-223610-n5tw-ardop-burst', ['Mail: 1 received · link closed', 'WUCPJMBQQRQI']),
                ('2026-12-25-225958-ns0a-ardop-burst', ['Mail: 1 sent · link closed', '00R2ZJPVDK16']),
                ('2026-12-26-164218-n5tw-ardop-burst', ['Mail: 1 sent · link closed', 'AYFN71DI4ZSU']),
                ('2026-12-26-165215-n5tw-ardop-burst', ['Mail: 1 sent · link closed', 'X2W37KKWZ8TD']),
                ('2026-12-26-171909-ku0hn-10-data2g', ['Mail: 1 sent · link closed', 'I0ZJNNCUPUI1', '2300 Hz · 16-point · rate 2/3 · 16 data parts in 10.6 s']),
                ('2026-12-26-172147-ku0hn-10-data2g', ['Mail: 1 sent · link closed', 'WOT4THN5O40B', '2300 Hz · 64-point · rate 2/3 · 40 data parts in 12.6 s']),
                ('2026-12-26-174414-ku0hn-10-mercury', ['Mail: 1 sent · link closed', '1TQET61K30U5', '560 Hz · 16-point · rate 2/3 · 9 frames in 21.0 s']),
                ('2026-12-26-181346-ku0hn-10-data2g', ['Mail: 1 sent', '1UQYIDDQ0JQI', '2300 Hz · 64-point · rate 1/2 · 40 data parts in 12.6 s']),
                ('2026-12-26-191739-ku0hn-10-data2g', ['Mail: 1 sent · link closed', '4QGKG6TDBGWG', '2300 Hz · 64-point · rate 1/2 · 28 data parts in 9.2 s']),
                ('2026-12-26-192049-ku0hn-10-mercury', ['Mail: 1 sent · link closed', 'LHFHMA2OVULV', '500 Hz · 32 tones · rate 1/2 in 26.2 s']),
                ('2026-12-26-192749-ku0hn-10-data2g', ['Mail: 1 sent · link closed', 'E1CLCRI5TEX5', '2300 Hz · 16-point · rate 2/3 · 19 data parts in 12.3 s']),
                ('2026-12-27-172403-ns0a-ardop-burst', ['Mail: 1 sent · link closed', 'VSR51NYK6XCM', '64QAM']),
                ('2026-12-27-173226-w6ids-ardop-burst', ['Mail: 1 sent · link closed', '3J77OW5ILG0M', '16QAM']),
                ('2026-12-27-173811-n5tw-ardop-burst', ['Mail: 1 sent · link closed', 'XG60KU36D3DZ', 'QPSK']),
                ('2026-12-27-174429-ns0a-ardop-burst', ['Mail: 1 sent · link closed', 'WF8V9AVDJA1R', '64QAM']),
                ('2026-12-27-175023-w6ids-ardop-burst', ['Mail: 1 sent · link closed', 'U2R5CEDVXTRG', '16QAM']),
                ('2026-12-27-180054-ns0a-ardop-burst', ['Mail: 1 sent · link closed', 'HW3ZPF402PJP', '16QAM']),
                ('2026-12-27-180705-w6ids-ardop-burst', ['Mail: 1 sent · link closed', 'GV71L9IAOP0I', '16QAM']),
                ('2026-12-27-181243-n5tw-ardop-burst', ['Mail: 1 sent · link closed', '2LR9PUEQDK80', '16QAM']),
            ):
                self.assertIn('/examples/logbook/'+night_id+'/', home)
                night = (root/'examples/logbook'/night_id/'index.html').read_text()
                for expected in night_expected:
                    self.assertIn(expected, night)
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                    self.assertNotIn(forbidden, night)
            for afternoon_id, afternoon_expected in (
                ('2026-12-18-160011-k4msu-pactor-4', ['Mail: 1 sent · 1 received', 'U9DCYXIZC5W0', 'DIHBEY6IC3P3', 'Fwd: lorem test 2', '3,923 bytes in 16 blocks', '11,751 message bytes']),
                ('2026-12-18-164907-ws8eoc-pactor-3', ['Mail: 1 sent · destination receipt confirmed · link closed', '3LPXYQKGR8NK', '11,617 message bytes', '4,198 bytes in 17 blocks', '16:50:06Z', 'SL3 and SL4']),
                ('2026-12-18-165421-ve3kpg-pactor-3', ['Mail: 1 sent · 1 received', 'SERBWH92YGPL', '4,198 bytes in 17 blocks', '16:55:56Z', '1IHYYWZWUUJN', '12,516 message bytes']),
                ('2026-12-18-170928-ws8eoc-pactor-3', ['Mail: 1 sent · 1 received', 'MXDD667NBZQ8', '17:10:39Z', 'QZMEY4U51KKR', '12,500 message bytes', '4,670 compressed bytes in 19 B2F blocks']),
                ('2026-12-18-173938-ve3kpg-pactor-3', ['Mail: 1 sent · 1 received', '46RDXIREVRK2', '4,194 bytes in 17 blocks', '17:40:53Z', 'answered one of our P3 break-ins with CS5, so the turn reopened at SL5', 'F21R2LA82JSQ']),
                ('2026-12-18-174701-ws8eoc-pactor-3', ['Mail: 1 sent · 1 received · destination receipt confirmed · link closed', '7IQ9UDAU188S', '4,189 bytes in 17 blocks', '17:48:07Z', 'VNMCH5IJTC09', '12,484 message bytes']),
            ):
                self.assertIn('/examples/logbook/'+afternoon_id+'/', home)
                afternoon = (root/'examples/logbook'/afternoon_id/'index.html').read_text()
                for expected in afternoon_expected:
                    self.assertIn(expected, afternoon)
                for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                    self.assertNotIn(forbidden, afternoon)
            receive_id = '2026-12-18-070544-ve3kpg-pactor-3'
            self.assertIn('/examples/logbook/'+receive_id+'/', home)
            received = (root/'examples/logbook'/receive_id/'index.html').read_text()
            for expected in ('Mail: 1 received', 'PACTOR-2 into PACTOR-3',
                             'HUTT7X0LATTE', 'Fwd: lorem test 2', '11,751 message bytes',
                             '4,323 compressed bytes in 18 B2F blocks', 'EOT 0xB7',
                             '07:10:14Z', 'mail exchange completed in cycle 86',
                             'final P3 terminal acknowledgment'):
                self.assertIn(expected, received)
            for forbidden in ('transfer unconfirmed', 'receive FAILED',
                              '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, received)
            k4msu_id = '2026-12-18-065509-k4msu-pactor-3'
            self.assertIn('/examples/logbook/'+k4msu_id+'/', home)
            k4msu = (root/'examples/logbook'/k4msu_id/'index.html').read_text()
            for expected in ('Mail: 1 sent', 'PACTOR-2 into PACTOR-3', 'UELVVKGGW7PW',
                             'FS Y accepted at 06:57:06Z', '3,632 bytes in 15 blocks',
                             'acknowledged=3863', 'operator separately confirms',
                             'long message received', 'HUTT7X0LATTE receive FAILED',
                             '07:04:10Z', 'began 0x31, not SOH',
                             'the link delivered this message short of its head',
                             'session ended: transfer unconfirmed',
                             'No FF or CMS onward delivery confirmation was logged'):
                self.assertIn(expected, k4msu)
            for forbidden in ('link closed', 'closed cleanly', 'destination receipt confirmed',
                              '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, k4msu)
            robust_p3_id = '2026-12-18-062728-ve3kpg-pactor-3'
            self.assertIn('/examples/logbook/'+robust_p3_id+'/', home)
            robust_p3 = (root/'examples/logbook'/robust_p3_id/'index.html').read_text()
            for expected in ('Mail: 1 sent · link dropped', 'PACTOR-2 into PACTOR-3',
                             'D4M4X9HGJKP5', '06:29:09Z', '3,637 bytes in 15 blocks',
                             'FC EM HUTT7X0LATTE 11751 4323 0', 'acknowledged=3887',
                             '3,760 of 4,323 compressed bytes', 'unconfirmed CS4',
                             'No FF or CMS onward delivery confirmation was logged',
                             'session ended: operator QRT identification deadline'):
                self.assertIn(expected, robust_p3)
            for forbidden in ('link closed', 'closed cleanly', 'destination receipt confirmed',
                              '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, robust_p3)
            p4_send_id = '2026-12-18-054201-ve3kpg-pactor-4'
            self.assertIn('/examples/logbook/'+p4_send_id+'/', home)
            p4_send = (root/'examples/logbook'/p4_send_id/'index.html').read_text()
            for expected in ('Mail: 1 sent', 'EX4DKMF7YHBJ',
                             'PACTOR long test', '6,951 message bytes', '3,633 bytes in 15 blocks',
                             '05:43:44Z', 'later sent FF after the whole message', 'we sent FQ',
                             'CMS onward delivery is unconfirmed in-session', 'asked up with T27',
                             '40 → 69 → 141 → 203 → 513 → 1,031 bytes', 'final 566-byte packet',
                             'LINK DOWN: close deadline', 'not a confirmed radio close'):
                self.assertIn(expected, p4_send)
            for forbidden in ('link closed', 'closed cleanly', 'destination receipt confirmed',
                              '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, p4_send)
            second_p4_id = '2026-12-18-022455-ve3kpg-pactor-4'
            self.assertIn('/examples/logbook/'+second_p4_id+'/', home)
            second_p4 = (root/'examples/logbook'/second_p4_id/'index.html').read_text()
            for expected in ('Mail: 2 received', '8I2XNWW9SZ6E', 'EUV420OFY3VP',
                             'Winlink Wednesday Roster Published (16 December 2026, Episode #536)',
                             'Fwd: lorem test 2', '1,358 message bytes', '722 compressed bytes',
                             '11,750 message bytes', '4,325 compressed bytes',
                             '02:27:48Z (30.910 seconds)', '02:30:31Z (158.763 seconds)',
                             'normal shorts with some longs', 'Ctrl-G', 'closed cleanly',
                             'operator QRT complete', 'public bulletin'):
                self.assertIn(expected, second_p4)
            for forbidden in ('close unconfirmed', 'QRT not confirmed', 'longest',
                              'destination receipt confirmed', '/'+'Users/', '/'+'private/',
                              'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, second_p4)
            p4_receive_id = '2026-12-18-015200-ve3kpg-pactor-4'
            self.assertIn('/examples/logbook/'+p4_receive_id+'/', home)
            p4_receive = (root/'examples/logbook'/p4_receive_id/'index.html').read_text()
            for expected in ('Mail: 1 received', '22LUY016EUUJ', 'Fwd: lorem test 2',
                             '11,751 message bytes', '4,322 compressed bytes',
                             '01:57:07Z (160 seconds)', 'PACTOR-4 normal shorts',
                             'local QRT (Ctrl-G)', 'QRT not confirmed in 30 s; stopped locally',
                             'No confirmed radio close is claimed.'):
                self.assertIn(expected, p4_receive)
            for forbidden in ('link closed', 'longest', 'destination receipt confirmed',
                              '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, p4_receive)
            p3_send_id = '2026-12-17-184244-ws8eoc-pactor-3'
            self.assertIn('/examples/logbook/'+p3_send_id+'/', home)
            p3_send = (root/'examples/logbook'/p3_send_id/'index.html').read_text()
            for expected in ('Mail: 1 sent', '9K9HOU16JJ6Q: sent (FS Y)', '18:44:32Z',
                             'Fwd: lorem test 2', 'RMS Trimode 1.4.4.0', 'EN72QQ',
                             'the receive did not complete before WS8EOC ended the link.',
                             'No completed receive or confirmed radio close is claimed.'):
                self.assertIn(expected, p3_send)
            for forbidden in ('Mail: 1 received', 'link closed', 'destination receipt confirmed',
                              '/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, p3_send)
            p3_wednesday_id = '2026-12-17-154609-k4msu-pactor-3'
            self.assertIn('/examples/logbook/'+p3_wednesday_id+'/', home)
            p3_wednesday = (root/'examples/logbook'/p3_wednesday_id/'index.html').read_text()
            for expected in ('Mail: 2 received · link closed', 'PPON2H0WWBHY', '2Y04QA3BZQIX',
                             'Winlink Wednesday Net Confirmation (Episode #536)',
                             'Welcome to Winlink Wednesday!', 'RMS Trimode 1.4.4.0', 'EM56UO',
                             'PACTOR-1 connect', 'received speed levels SL1 to SL2',
                             'The gateway closed the mail session with FQ.',
                             'The radio session ended with the final P3 terminal acknowledgment.'):
                self.assertIn(expected, p3_wednesday)
            for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, p3_wednesday)
            p3_lorem_id = '2026-12-17-151842-ws8eoc-pactor-3'
            self.assertIn('/examples/logbook/'+p3_lorem_id+'/', home)
            p3_lorem = (root/'examples/logbook'/p3_lorem_id/'index.html').read_text()
            for expected in ('Mail: 1 received · link closed', 'V11CX5FTG5JQ',
                             'lorem test 2', 'RMS Trimode 1.4.4.0', 'EN72QQ',
                             'PACTOR-1 connect', 'received speed levels SL1 to SL4',
                             'The gateway closed the mail session with FQ.',
                             'The radio session ended with the final P3 terminal acknowledgment.'):
                self.assertIn(expected, p3_lorem)
            for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data', 'scratchpad'):
                self.assertNotIn(forbidden, p3_lorem)
            lorem_id = '2026-12-16-204253-ve3kpg-pactor-4'
            self.assertIn('/examples/logbook/'+lorem_id+'/', home)
            lorem = (root/'examples/logbook'/lorem_id/'index.html').read_text()
            for expected in ('Mail: 1 received · link closed', '6PA3SJ2KVYOH',
                             'lorem test', 'RMS Trimode 1.4.4.9', 'FN04VE',
                             'The gateway closed the mail session with FQ.'):
                self.assertIn(expected, lorem)
            for forbidden in ('/'+'Users/', '/'+'private/', 'operator-data'):
                self.assertNotIn(forbidden, lorem)
            for identity, count in [('2026-12-16-054605-k9ajc-vara-chat', 'text both ways · 1 message sent'),
                                    ('2026-12-16-055454-k9ajc-vara-chat', 'text both ways · 1 message received')]:
                self.assertIn('/examples/logbook/'+identity+'/', home)
                page = (root/'examples/logbook'/identity/'index.html').read_text()
                self.assertIn(count, page)
                self.assertIn('&lt;QSYF&gt;000003594250&lt;/QSYF&gt;', page)
                for forbidden in ('@gmail.com', '@GMAIL.COM', '@winlink.org', '/'+'Users/', 'operator-data', '&lt;SBJ:'):
                    self.assertNotIn(forbidden, page)
                if count.endswith('1 message sent'):
                    self.assertIn('&lt;SMR&gt;', page)
                    self.assertIn('&lt;ER&gt;', page)
                    self.assertIn('hope you are well', page)
                else:
                    self.assertIn('framing warning: Invalid VARA chat message length; raw', page)
                    self.assertIn('&lt;MSG:Thank you', page)
            relayed = '2026-12-23-101348-wx5oke-vara-chat'
            self.assertIn('/examples/logbook/'+relayed+'/', home)
            page = (root/'examples/logbook'/relayed/'index.html').read_text()
            for expected in ('1 message received', '&lt;QSYF&gt;000007104250&lt;/QSYF&gt;', '&lt;SMR&gt;',
                             '&lt;MSG:thank you and to you as well', '«[address withheld]»'):
                self.assertIn(expected, page)
            for path in (root/'examples/logbook'/relayed).rglob('*'):
                raw = path.read_bytes() if path.is_file() else b''
                raw += gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else b''
                for forbidden in (b'gmail', b'hey there', b'676d61696c', b'/'+b'Users/', b'operator-data'):
                    self.assertNotIn(forbidden, raw.lower() if forbidden.islower() else raw)
            historical = (root/'reference/evidence/pactor3-ve3kpg-1116/index.html').read_text()
            self.assertNotIn('@gmail.com', historical)
            self.assertIn(';PM: W9SSJ N7EMB1JPLLC4 475 [address withheld] test', historical)
            self.assertIn('<title>hfmodem: multimode software modem featuring PACTOR-4</title>', about)
            self.assertIn('<h1>Multimode software modem featuring <span>PACTOR-4</span></h1>', about)
            self.assertIn('It carries Winlink and RadioPost mail, chat and bulletin boards', about)
            self.assertIn('href="/status/"', about)
            status = (root / 'status/index.html').read_text()
            for guide in ('pactor3-operation', 'pactor-unproto', 'pactor-robust'):
                self.assertIn(f'href="../reference/docs/{guide}.html"', status)
                self.assertTrue((root / f'reference/docs/{guide}.html').is_file())
            # Fragments of earlier versions still land on the page that had them.
            self.assertTrue({'modes', 'results', 'examples', 'tab-pactor', 'tab-vara', 'evidence-pactor', 'evidence-vara'}
                            <= Links(about).ids)
            start = (root / 'start/index.html').read_text()
            self.assertTrue({'winlink', 'run', 'console', 'operate', 'chat', 'commands', 'copy', 'copy-status'}
                            <= Links(start).ids)
            self.assertTrue({'pactor', 'pactor-3', 'pactor-4', 'vara', 'ardop', 'mercury-data2g-aether-hf-and-js8', 'sabir',
                             'lanner-rtty-sitor-and-navtex', 'release-qualification', 'limits'} <= Links(status).ids)
            # Previously published home fragments remain usable at their old URLs.
            self.assertTrue({'modes', 'results', 'examples', 'run', 'operate', 'chat',
                             'tab-pactor', 'tab-vara', 'evidence-pactor', 'evidence-vara'}
                            <= Links(home).ids)

    def test_every_human_facing_page_has_the_same_primary_header(self):
        expected = (
            '<header class="masthead">'
            '<a class="brand" href="/" aria-label="hfmodem home">hf<span>modem</span></a>'
            '<nav aria-label="Main navigation">'
            '<a href="/">Logbook</a><a href="/about/">About</a><a href="/start/">Start</a>'
            '<a href="/compared/">Guides</a><a href="https://github.com/sstjohn/hfmodem">Source</a>'
            '</nav></header>'
        )
        exact = {'index.html': '/', 'about/index.html': '/about/',
                 'start/index.html': '/start/', 'compared/index.html': '/compared/'}
        guide_routes = {f'{route}/index.html' for route in build.ROUTES.values()}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            for page in sorted(root.rglob('*.html')):
                route = page.relative_to(root).as_posix()
                text = page.read_text()
                with self.subTest(route=route):
                    headers = re.findall(r'<header class="masthead">.*?</header>', text, re.S)
                    if 'http-equiv="refresh"' in text:
                        self.assertEqual(headers, [])
                        continue
                    self.assertEqual(len(headers), 1)
                    header = headers[0]
                    self.assertEqual(text.count('aria-label="Main navigation"'), 1)
                    self.assertEqual(re.sub(r' aria-current="[^"]+"', '', header), expected)
                    self.assertIn('<link rel="stylesheet" href="/navigation.css">', text)
                    self.assertLess(text.index(header), text.index('<main'))
                    current = re.findall(r'<a href="([^"]+)" aria-current="([^"]+)">', header)
                    if route in exact:
                        self.assertEqual(current, [(exact[route], 'page')])
                    elif route in guide_routes:
                        self.assertEqual(current, [('/compared/', 'location')])
                    elif route.startswith(('examples/', 'logbook/')):
                        self.assertEqual(current, [('/', 'location')])
                    else:
                        self.assertEqual(current, [])
                    if route in guide_routes:
                        self.assertRegex(text, r'</nav></header>\s*<div class="site-header">'
                                               r'<div class="site-header-inner">\s*'
                                               r'<nav class="site-nav" aria-label="Modes">'
                                               r'<a href="../compared/"')
                    if 'class="contact-heading"' in text:
                        self.assertRegex(text, r'<span id="badge">[^<]+</span>')

    def test_preview_copies_and_refreshes_navigation_stylesheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            stylesheet = root / 'navigation.css'
            expected = stylesheet.read_bytes()
            stylesheet.unlink()
            refresh = [sys.executable, str(build.ROOT / 'site/tools/preview_pages.py'),
                       '--output', str(root)]
            subprocess.run(refresh, check=True)
            self.assertEqual(stylesheet.read_bytes(), expected)
            self.assertIn('/navigation.css', Links((root / 'index.html').read_text()).assets)
            stylesheet.write_text('/* stale preview */')
            subprocess.run(refresh, check=True)
            self.assertEqual(stylesheet.read_bytes(), expected)

    def test_pactor_operator_guides_are_reachable_and_legacy_anchor_survives(self):
        guides = ('pactor3-operation', 'pactor-robust', 'pactor-unproto',
                  'pactor4-entry', 'pactor4-mail-experiment', 'rup-rx')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            index = (root / 'docs/index.html').read_text()
            for guide in guides:
                route = f'reference/docs/{guide}.html'
                self.assertTrue((root / route).is_file(), route)
                # RUP is reachable through both its guide and the index.
                self.assertIn(guide + '.html', index)
            connect = root / 'reference/docs/protocols/pactor/pactor-connect-frames.html'
            self.assertIn('what-scs-calls-these-frames', Links(connect.read_text()).ids)
            for route in ('pactor/index.html', 'pactor-4/index.html',
                          'examples/pactor3/index.html'):
                self.assertTrue((root / route).is_file(), route)
            self.assertIn('pactor3-operation.html', (root / 'pactor/index.html').read_text())
            self.assertIn('pactor4-mail-experiment.html', (root / 'pactor-4/index.html').read_text())

    def test_indexnow_key_and_payload_match_the_built_site(self):
        self.assertRegex(build.INDEXNOW_KEY, r'\A[0-9a-f]{32}\Z')
        host = (build.ROOT / 'site/CNAME').read_text().strip()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            key_file = f'{build.INDEXNOW_KEY}.txt'
            self.assertEqual((root / key_file).read_bytes(), build.INDEXNOW_KEY.encode())
            sitemap = root / 'sitemap.xml'
            urls = [node.text for node in ET.parse(sitemap).iter(
                '{http://www.sitemaps.org/schemas/sitemap/0.9}loc')]
            self.assertNotIn(key_file, sitemap.read_text())
            data = indexnow.payload(sitemap)
            self.assertEqual(set(data), {'host', 'key', 'keyLocation', 'urlList'})
            self.assertEqual(data['host'], host)
            self.assertEqual(data['key'], build.INDEXNOW_KEY)
            self.assertEqual(data['keyLocation'], f'https://{host}/{key_file}')
            self.assertTrue(data['urlList'])
            self.assertEqual(data['urlList'], urls)
            self.assertTrue(all(urlsplit(url).netloc == host for url in data['urlList']))

    def test_indexnow_rejects_foreign_or_invalid_sitemap_urls(self):
        host = (build.ROOT / 'site/CNAME').read_text().strip()
        with tempfile.TemporaryDirectory() as tmp:
            sitemap = Path(tmp) / 'sitemap.xml'
            for url in (f'https://{host}.example.org/', f'https://user@{host}/',
                        f'https://{host}:443/', f'http://{host}/', '/local/',
                        f'https://{host}/#fragment', ''):
                with self.subTest(url=url):
                    sitemap.write_text(
                        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                        f'<url><loc>https://{host}/</loc></url>'
                        f'<url><loc>{url}</loc></url></urlset>')
                    with self.assertRaises(ValueError):
                        indexnow.payload(sitemap)
            sitemap.write_text('<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"/>')
            with self.assertRaises(ValueError):
                indexnow.payload(sitemap)

    def test_indexnow_posts_once_without_logging_response_bodies(self):
        data = {'host': 'example.org', 'key': build.INDEXNOW_KEY,
                'keyLocation': f'https://example.org/{build.INDEXNOW_KEY}.txt',
                'urlList': ['https://example.org/']}
        with patch.object(indexnow, 'payload', return_value=data), \
                patch('sys.argv', ['indexnow.py', 'sitemap.xml']), \
                patch.object(indexnow, 'build_opener') as opener, \
                patch('builtins.print') as output:
            transport = opener.return_value
            transport.open.return_value.__enter__.return_value.status = 202
            self.assertEqual(indexnow.main(), 0)
            transport.open.assert_called_once()
            request = transport.open.call_args.args[0]
            self.assertEqual(request.full_url, 'https://api.indexnow.org/indexnow')
            self.assertEqual(request.get_method(), 'POST')
            self.assertEqual(request.get_header('Content-type'), 'application/json')
            self.assertEqual(json.loads(request.data), data)
            self.assertEqual(transport.open.call_args.kwargs, {'timeout': 30})
            self.assertIsInstance(opener.call_args.args[0], indexnow.NoRedirects)
            output.assert_called_once_with('IndexNow HTTP 202')
            for error in (HTTPError(request.full_url, 429, 'private response', {}, MagicMock()),
                          URLError('private response')):
                transport.open.reset_mock()
                output.reset_mock()
                transport.open.side_effect = error
                self.assertEqual(indexnow.main(), 1)
                transport.open.assert_called_once()
                self.assertNotIn('private response', str(output.call_args_list))
        self.assertIsNone(indexnow.NoRedirects().redirect_request(
            request, None, 302, 'Found', {}, 'https://example.org/'))

    def test_pages_timeout_is_within_the_actions_supported_limit(self):
        workflow = (build.ROOT / '.github/workflows/pages.yml').read_text()
        deploy_job = workflow.split('\n  deploy:\n')[1].split('\n  indexnow:\n')[0]
        # deploy-pages@v4 clamps larger inputs to ten minutes, including queue time.
        # Reject settings that promise operators more time than the action allows.
        timeout = re.search(r'^          timeout: (\d+)$', deploy_job, re.MULTILINE)
        self.assertIsNotNone(timeout)
        self.assertGreater(int(timeout[1]), 0)
        self.assertLessEqual(int(timeout[1]), 600000)

    def test_indexnow_workflow_uses_the_shared_key_and_built_sitemap(self):
        workflow = (build.ROOT / '.github/workflows/pages.yml').read_text()
        build_job, rest = workflow.split('\n  deploy:\n')
        deploy_job, indexnow_job = rest.split('\n  indexnow:\n')
        # Optional all the way: its upload cannot stop the deploy, and its own job cannot fail it.
        self.assertIn('uses: actions/upload-artifact@v4\n        continue-on-error: true\n'
                      '        with:\n          name: indexnow-sitemap\n          path: _site/sitemap.xml',
                      build_job)
        self.assertNotIn('indexnow', deploy_job)
        self.assertIn('    needs: deploy\n', indexnow_job)
        self.assertIn('    continue-on-error: true\n', indexnow_job)
        self.assertIn('uses: actions/checkout@v4', indexnow_job)
        self.assertIn('uses: actions/setup-python@v5', indexnow_job)
        self.assertIn('name: indexnow-sitemap\n          path: _indexnow', indexnow_job)
        self.assertIn('run: python site/tools/indexnow.py _indexnow/sitemap.xml', indexnow_job)
        self.assertNotIn('always()', workflow)
        self.assertNotIn(build.INDEXNOW_KEY, workflow)
        source = (build.ROOT / 'site/tools/indexnow.py').read_text()
        self.assertIn("ROOT / 'site/tools/build.py'", source)
        self.assertIn("target.id == 'INDEXNOW_KEY'", source)
        self.assertNotIn(build.INDEXNOW_KEY, source)

    def test_visible_guides_share_mode_navigation_and_current_page(self):
        expected_routes = ['compared', 'pactor', 'pactor-4', 'vara', 'ardop', 'sabir',
                           'robust-packet', 'stanag', 'rtty']
        expected_labels = ['Comparison', 'PACTOR', 'PACTOR-4', 'VARA', 'ARDOP', 'sabir',
                           'Robust Packet', 'STANAG', 'RTTY / SITOR / NAVTEX']

        class ModeLinks(HTMLParser):
            def __init__(self, text):
                super().__init__()
                self.links = []
                self.active = None
                self.feed(text)

            def handle_starttag(self, tag, attrs):
                if tag == 'a':
                    self.active = dict(attrs)
                    self.active['label'] = ''
                    self.links.append(self.active)

            def handle_data(self, data):
                if self.active is not None:
                    self.active['label'] += data

            def handle_endtag(self, tag):
                if tag == 'a':
                    self.active = None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            for filename, _ in build.MODE_GUIDES:
                current = build.ROUTES[filename]
                source = (build.ROOT / 'docs/viz' / filename).read_text()
                rendered = (root / current / 'index.html').read_text()
                for kind, text in [('standalone', source), ('site', rendered)]:
                    with self.subTest(page=current, kind=kind):
                        nav = re.search(r'<nav class="site-nav"[^>]*>.*?</nav>', text, re.S)
                        self.assertIsNotNone(nav)
                        links = ModeLinks(nav[0]).links
                        self.assertEqual([a['data-route'] for a in links], expected_routes)
                        self.assertEqual([a['label'] for a in links], expected_labels)
                        self.assertEqual([a['data-route'] for a in links
                                          if a.get('aria-current') == 'page'], [current])
                        self.assertTrue(all(a['href'] == ('../'+a['data-route']+'/'
                                                         if kind == 'site' else
                                                         next(f for f, r in build.ROUTES.items()
                                                              if r == a['data-route'])) for a in links))
                # The shared chrome rules must follow local diagram styles in
                # standalone files as well as the site, or page rules win again.
                self.assertGreater(source.index('href="guide.css"'), source.rfind('</style>'))

    def test_every_console_schema_option_says_what_it_does(self):
        schema = json.loads((build.ROOT / 'site/demo/console-schema.json').read_text())
        bare = [(' '.join(c['argv']), f['flags'] or [f['dest']]) for c in schema['commands']
                for f in c['fields'] if not (f.get('help') or '').strip()]
        self.assertEqual(bare, [])

    def test_every_local_link_and_fragment_resolves(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            build.build(root)
            pages = list(root.rglob('*.html'))
            primary = {('docs/'+name) for name, _, _ in build.DOCUMENTS} | {('docs/viz/'+name) for name in build.ROUTES}
            rendered = {source for source in build.REFERENCE_FILES - primary if not source.endswith(build.DOWNLOADS)}
            self.assertGreaterEqual(len(pages), 31 + len(rendered) + len(build.MOVED))
            for page in pages:
                text = page.read_text()
                self.assertNotIn('(not included in this release)', text, page)
                parsed = Links(text)
                for href in parsed.hrefs + parsed.assets:
                    target = urlsplit(href)
                    if target.scheme or target.netloc:
                        continue
                    base = root if target.path.startswith('/') else page.parent
                    dest = (base / target.path.lstrip('/')).resolve() if target.path else page
                    if dest.is_dir():
                        dest /= 'index.html'
                    self.assertTrue(dest.is_relative_to(root), (page, href))
                    self.assertTrue(dest.is_file(), (page, href))
                    if target.fragment:
                        self.assertIn(target.fragment, Links(dest.read_text()).ids, (page, href))

    def test_not_found_page_is_unindexed_and_resolves_from_any_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            text = (root / '404.html').read_text()
            self.assertIn('<meta name="robots" content="noindex">', text)
            self.assertNotIn('rel="canonical"', text)
            self.assertNotIn('404.html', (root / 'sitemap.xml').read_text())
            self.assertNotIn('https://ssj.lol/', text)
            parsed = Links(text)
            local = [href for href in parsed.hrefs + parsed.assets
                     if not urlsplit(href).scheme and not urlsplit(href).netloc]
            self.assertIn('/style.css', local)
            self.assertIn('/compared/', local)
            self.assertEqual([href for href in local if not href.startswith(('/', '#'))], [])

    def test_released_routes_of_moved_sources_forward_to_the_new_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            build.build(root)
            for old, new in build.MOVED.items():
                self.assertNotIn(build.archive_route(old), {build.reference_route(s) for s in build.REFERENCE_FILES})
                self.assertIn(new, build.REFERENCE_FILES)
                page = root / build.archive_route(old)
                text = page.read_text()
                url = re.search(r'http-equiv="refresh" content="0; url=([^"]+)"', text)[1]
                self.assertIn(f'location.replace({json.dumps(url)} + location.hash)', text)
                self.assertIn(f'<a href="{url}">', text)
                dest = (page.parent / url).resolve()
                self.assertEqual(dest / 'index.html' if dest.is_dir() else dest,
                                 root / build.reference_route(new), old)

    def test_pactor4_protocol_and_prng_are_public(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            page = (root / 'pactor-4/index.html').read_text()
            self.assertNotIn('name="robots" content="noindex"', page)
            for text in ('id="prng"', '2147483563', '2147483399', '1160',
                         'The 1160-entry table is the stride walk with two position cycles', '20N'):
                self.assertIn(text, page)
            self.assertIn('href="../pactor-4/"', (root / 'pactor/index.html').read_text())
            reference = root / build.reference_route('docs/protocols/pactor/pactor4-prng.md')
            self.assertTrue(reference.is_file())
            self.assertIn('67108862', reference.read_text())
            for source, text in (
                    ('docs/protocols/pactor/implementation-constants.md', 'PACTOR-4: two convolutional components'),
                    ('docs/protocols/table-derivations.md', 'PACTOR-4 C2 and higher normal-long geometry')):
                self.assertIn(text, (root / build.reference_route(source)).read_text(), source)
            monitor = (root / 'monitor/index.html').read_text()
            self.assertIn('PACTOR-4 alone, with the text of each packet', monitor)
            self.assertIn('Automatic, within 1300 Hz of the 1500 Hz centre', monitor)

    def test_unresolved_document_link_names_source_and_target(self):
        with self.assertRaisesRegex(ValueError, r'docs/README\.md .*missing\.md#setup'):
            build.resolve('missing.md#setup', 'docs/README.md', 'docs/index.html', [])

    def test_operator_guides_render_code_and_local_navigation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            console = (root / 'console/index.html').read_text()
            self.assertIn('<pre><code class="language-sh">', console)
            guide = (root / 'station-mail/index.html').read_text()
            winlink = (root / 'mail/index.html').read_text()
            self.assertIn('hfmodem mail', console)
            self.assertIn('hfmodem mail plan', guide)
            self.assertIn('May have arrived', guide)
            self.assertIn('hfmodem wl mail', winlink)
            self.assertIn('python3 -m pip install hfmodem', console)
            self.assertIn('Start this mail call?', winlink)
            start = (root / 'start/index.html').read_text()
            self.assertLess(start.index('hfmodem mail'), start.index('hfmodem mail new'))
            for route in ('station-mail', 'mail', 'radiopost'):
                self.assertIn(f'href="/{route}/"', start)
                self.assertIn(f'href="../{route}/', console)
            self.assertIn('hfmodem rp mail', (root / 'radiopost/index.html').read_text())
            self.assertIn('hfmodem console setup --replace', console)
            self.assertIn('hfmodem wl mail --inbox', winlink)
            self.assertIn('Send a text message and receive mail', winlink)
            self.assertIn('href="../monitor/"', console)
            self.assertIn('href="../hflink/"', console)
            self.assertNotIn('```', console)
            self.assertIn('href="../mail/#sending-unfinished-mail-again"', console)
            self.assertIn('href="../../your-radio/#set-the-transmit-drive"',
                          (root / 'reference/docs/CONFIG.html').read_text())
            self.assertIn('href="../../../../sabir-upgrade/#the-mark"',
                          (root / 'reference/docs/protocols/ardop/22-BURST.html').read_text())
            self.assertIn('<a href="../reference/docs/CONFIG.html"><code>[listener.services]</code></a>',
                          (root / 'bbs/index.html').read_text())
            self.assertIn('<ol start="4">', (root / 'report/index.html').read_text())
            self.assertIn('<th scope="col">Command</th>', (root / 'chess/index.html').read_text())
            self.assertIn('<pre><code>/game invite battleship', (root / 'battleship/index.html').read_text())
            listing = (root / 'llms.txt').read_text()
            for filename, route, title in build.DOCUMENTS:
                self.assertIn('docs/' + filename, build.REFERENCE_FILES)
                self.assertIn(f'[{title}]({build.SITE}{route}/)', listing)
                text = (root / route / 'index.html').read_text()
                self.assertIn('<h1 id=', text, route)
                self.assertNotIn('```', text, route)
            monitor = (root / 'monitor/index.html').read_text()
            self.assertIn('href="../hflink/"', monitor)
            index = (root / 'start/index.html').read_text()
            for route in ('console/', 'monitor/', 'hflink/'):
                self.assertIn(f'href="/{route}"', index)

    def test_hidden_desk_is_packaged_without_a_visible_invitation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            room = (root / 'demo/index.html').read_text()
            self.assertIn('Every radio action is simulated', room)
            self.assertIn('Browser demo · no radio attached', room)
            self.assertNotIn('secret-desk.mjs', room)
            self.assertEqual((root / 'js/secret-desk.mjs').read_bytes(),
                             (build.ROOT / 'site/js/secret-desk.mjs').read_bytes())
            for page in root.rglob('*.html'):
                if page.is_relative_to(root / 'demo'):
                    continue
                self.assertEqual(page.read_text().count('secret-desk.mjs'), 1, page)
                for href in Links(page.read_text()).hrefs:
                    path = (page.parent / urlsplit(href).path).resolve()
                    self.assertFalse(path.is_relative_to(root / 'demo'), (page, href))
            # The finalized shell imports only reviewed text assets; recordings
            # and public evidence stay in their existing inspector routes.
            def files(tree):
                return {p.relative_to(tree).as_posix() for p in tree.rglob('*') if p.is_file()}
            self.assertEqual(files(root / 'demo'),
                             {'index.html','README.md','desk.css','console-tools.html',
                              'console-tools.css','console-schema.json','favicon.svg',
                              'logbook.html','logbook-ui.css'})
            self.assertEqual(files(root / 'js/demo'),
                             {'public-qsos.mjs','desk.js','accessibility.js','signal-palette.js',
                              'embedded-theme.js','console-tools.js','logbook-desk.js',
                              'public-logbook.mjs'})

    def test_fenced_code_preserves_blank_lines_and_escapes_html(self):
        self.assertEqual(build.markdown('```text\n<a>\n\n&\n```'),
                         '<pre><code class="language-text">&lt;a&gt;\n\n&amp;</code></pre>')

    def test_release_warning_precedes_content_on_every_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            for page in root.rglob('*.html'):
                text = page.read_text()
                self.assertEqual(text.count('class="release-notice"'), 1, page)
                warning = text.index('class="release-notice"')
                for anchor in ('<header', '<main', '<h1'):
                    if anchor in text:
                        self.assertLess(warning, text.index(anchor), page)
                self.assertIn('aria-label="Experimental prerelease warning"', text)
                self.assertIn('experimental prerelease for developers only', text)
                self.assertNotIn('alpha release for developers only', text)
                notice = re.search(r'<aside class="release-notice"[^>]*>(.*?)</aside>', text, re.S)[1]
                if page == root / 'index.html':
                    self.assertIn('especially emergency communications.</strong></p>', notice)
                    self.assertNotIn('Recorded Winlink mail transfers used', notice)
                else:
                    self.assertNotIn('Do not rely on it', notice)
                    self.assertNotIn('Recorded Winlink mail transfers used', text)

    def test_reference_catalog_is_a_subset_of_the_public_manifest(self):
        manifest = build.ROOT / 'publish/manifest.toml'
        if not manifest.exists():
            self.skipTest('Publication policy is maintained in the private release tree')
        spec = importlib.util.spec_from_file_location('site_public_manifest', manifest.with_name('build.py'))
        publisher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(publisher)
        man = publisher.load()
        selected = publisher.expand(man)
        self.assertFalse(publisher.denied(man, selected))
        selected = {p.relative_to(build.ROOT).as_posix() for p in selected}
        self.assertFalse(build.REFERENCE_FILES - selected)

    def test_private_traversal_and_unlisted_source_cannot_be_published(self):
        private_doc = '/'.join(('working', 'not-for-publication.md'))
        for path in ('../' + private_doc, private_doc,
                     '/etc/passwd', 'docs/../' + private_doc):
            with self.subTest(path=path), self.assertRaises(ValueError):
                build.reference_inventory([path])
        self.assertIsNone(build.link('../../' + private_doc))
        self.assertIsNone(build.link('../publish/manifest.toml'))
        self.assertIsNone(build.link('../../../etc/passwd'))

    def test_pactor4_constants_source_map_is_one_complete_table(self):
        source = build.ROOT / 'docs/protocols/pactor/implementation-constants.md'
        section = source.read_text().split('## PACTOR-4:', 1)[1].split('## Compact', 1)[0]
        rendered = build.markdown(build.public_markdown(section))
        self.assertEqual(rendered.count('<table>'), 1)
        table = rendered.split('<table>', 1)[1].split('</table>', 1)[0]
        rows = [line for line in section.splitlines() if line.startswith('| ')]
        self.assertEqual(table.count('<tr>'), len(rows))
        for label in ('Table tools', 'Symbol permutation and constellation labels',
                      'Header interpretation and session timing'):
            self.assertIn(label, table)

    def test_constants_map_anchors_land_on_the_named_source_symbols(self):
        for mode in ('pactor', 'vara'):
            guide = build.ROOT / 'docs/protocols' / mode / 'implementation-constants.md'
            links = re.findall(r'\[([^]]+)\]\((../../../packages/[^)]+\.py)#L(\d+)\)', guide.read_text())
            self.assertGreater(len(links), 20, mode)
            for label, relative, number in links:
                source = (guide.parent / relative).resolve()
                lines = source.read_text().splitlines()
                symbol = label.split('.')[-1]
                line = lines[int(number)-1]
                self.assertRegex(line, r'\b'+re.escape(symbol)+r'\b', (guide, label, line))
                self.assertIn(source.relative_to(build.ROOT).as_posix(), build.REFERENCE_FILES)

    def test_generated_high_speed_geometry_and_existing_tables_agree(self):
        vara = (build.ROOT / 'docs/viz/vara-explained.html').read_text()
        pactor = (build.ROOT / 'docs/viz/pactor-explained.html').read_text()
        vf = json.loads(re.search(r'const FIG = (.*);', vara)[1])
        pf = json.loads(re.search(r'const FIG = (.*);', pactor)[1])
        self.assertEqual([len(vf['highspeed']['points'][str(p)]) for p in (1,2,3,4)], [4,8,16,32])
        self.assertEqual(len(vf['highspeed']['rows']), 21)
        self.assertEqual(vf['mfsk']['connected_ack_symbols'], len(vf['mfsk']['connected_ack']))
        self.assertNotIn('2074 samples', vara)
        self.assertNotIn('hop = 2042', vara)
        self.assertNotIn('genBurst("K7ABC","ACK")', vara)
        self.assertIn('data-fig="mfsk.stride"', vara)
        self.assertIn('data-fig="mfsk.hop"', vara)
        self.assertNotIn('p4', pf)
        pactor4 = (build.ROOT / 'docs/viz/pactor4-explained.html').read_text()
        p4 = json.loads(re.search(r'const GUIDE_FACTS = (.*?);', pactor4)[1])
        self.assertEqual(len(p4['c2_sizes']), 13)
        self.assertEqual(p4['c2_1160_corrections'], 22)
        self.assertNotIn('Full-frame interleaver geometry remains unresolved', pactor)

    def test_runtime_permutation_downloads_preserve_the_reviewed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            resources = [source for source in build.REFERENCE_FILES if source.endswith('.z')]
            self.assertEqual(len(resources), 13)
            for source in resources:
                self.assertEqual((root / build.reference_route(source)).read_bytes(),
                                 (build.ROOT / source).read_bytes())

    def test_mode_maturity_labels_are_separate_from_rf_results(self):
        text = (build.ROOT / 'site/about/index.html').read_text()
        modes = text.split('<section id="modes"', 1)[1].split('</section>', 1)[0]
        results = text.split('<section id="results"', 1)[1].split('</section>', 1)[0]
        labels = dict(re.findall(r'<li><a href="[^"]+">([^<]+)</a> — [^<]*; (beta|alpha|experimental)\.</li>', modes))
        self.assertEqual(len(labels), modes.count('<li>'))
        self.assertEqual({mode for mode, label in labels.items() if label == 'beta'},
                         {'PACTOR-1', 'PACTOR-3', 'PACTOR-4', 'VARA', 'ARDOP', 'Data2G', 'Aether HF', 'WSPR', 'OHFD'})
        self.assertEqual({mode for mode, label in labels.items() if label == 'alpha'},
                         {'RTTY', 'SITOR-B and NAVTEX', 'MIL-STD-188-110', 'STANAG 4285, 4529 and 4539', 'STANAG 5066',
                          'Binary FSK', '2G ALE', 'HF selcall', 'Voice', 'CW', 'ARDOP Burst', 'Mercury', 'FT8'})
        for mode in ('PACTOR-2', 'Ion HF', 'Robust Packet', 'HF packet', 'Sabir', 'JS8', 'SITOR-A', 'NCDXF beacons'):
            self.assertEqual(labels[mode], 'experimental')
        status = (build.ROOT / 'docs/STATUS.md').read_text()
        for mode in ('PACTOR-1', 'PACTOR-2', 'PACTOR-3', 'PACTOR-4', 'VARA', 'ARDOP', 'ARDOP Burst', 'Data2G', 'Mercury',
                     'Aether HF', 'Ion HF', 'Robust Packet', 'HF packet', 'Sabir', 'NCDXF beacons', 'OHFD', 'FT8', 'WSPR', 'JS8',
                     'SITOR-A', '2G ALE', 'HF selcall', 'Maritime DSC', 'MIL-STD-188-110', 'Voice', 'CW'):
            row = re.search(rf'^\| {re.escape(mode)} \| \w+ \| (\w+) \|', status, re.M)
            self.assertEqual(row and row[1].lower(), labels[mode], mode)
        comparison = (build.ROOT / 'docs/viz/flock-compared.html').read_text()
        side = comparison.split('<section id="latitude">', 1)[1].split('</section>', 1)[0]
        stages = dict(re.findall(r'<th scope="row">([^<]+)</th>.*data-label="Status"><span>(\w+)</span></td>', side))
        self.assertEqual({mode for mode, stage in stages.items() if stage == 'Beta'},
                         {'PACTOR-1', 'PACTOR-3', 'PACTOR-4', 'VARA', 'ARDOP', 'Data2G', 'Aether HF'})
        self.assertEqual({mode for mode, stage in stages.items() if stage == 'Alpha'}, {'ARDOP Burst', 'Mercury'})
        self.assertEqual({mode for mode, stage in stages.items() if stage == 'Experimental'},
                         {'PACTOR-2', 'Ion HF', 'Robust Packet', 'HF packet', 'Sabir'})
        # Fragments of earlier versions still land on the page that had them.
        self.assertTrue({'channel', 'latitude', 'spectrum', 'symbols', 'fec', 'arq', 'ladder', 'crossed'}
                        <= Links(comparison).ids)
        for name in ('Robust Packet', 'STANAG', 'RTTY', 'SITOR', 'NAVTEX'):
            self.assertNotIn(name, results)

    def test_source_sibling_links_resolve(self):
        for filename in build.ROUTES:
            page = build.ROOT / 'docs/viz' / filename
            for href in Links(page.read_text()).hrefs:
                if href in build.ROUTES:
                    self.assertTrue((page.parent / href).is_file())

    def test_pactor4_support_limits_are_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            for route in ('about/index.html', 'docs/index.html', 'status/index.html', 'pactor/index.html'):
                text = (root / route).read_text()
                self.assertIn('PACTOR-4', text, route)
            for route in ('status/index.html', 'pactor/index.html'):
                text = (root / route).read_text()
                self.assertIn('sends and receives Winlink mail', text, route)
                self.assertNotIn('No successful on-air PACTOR-4 mail transfer', text, route)
                self.assertIn('SL5–10', text, route)
                self.assertIn('SL2/3 SF16 and SL4 SF8', text, route)
                self.assertNotIn('outside the live receiver', text, route)
                self.assertNotIn('robust-long transmission is unimplemented', text, route)

    def test_evidence_index_downloads_and_recordings_resolve(self):
        for source in build.EVIDENCE_DOWNLOADS:
            self.assertIsNotNone(build.link('../../' + source,
                                          'evidence/vara-mail-0918/README.md',
                                          'reference/evidence/vara-mail-0918/index.html'))
        self.assertIsNotNone(build.link('../site/recordings/vara-ofdm-k5dat-0930.json',
                                       'evidence/README.md', 'reference/evidence/index.html'))
        self.assertIn('evidence/README.md', build.REFERENCE_FILES)

    def test_recorded_examples_have_complete_data_and_recordings(self):
        def references(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key in ('symbols', 'signal') and isinstance(item, str):
                        yield item
                    else:
                        yield from references(item)
            elif isinstance(value, list):
                for item in value:
                    yield from references(item)

        for route in ('pactor3-long', 'pactor3-send', 'pactor3-receive', 'vara-send', 'vara-receive',
                      'ardop-send', 'ardop-receive'):
            page = build.ROOT / 'site/examples' / route
            data = page / 'data'
            manifest = json.loads((page / 'manifest.json').read_text())
            role = route.rsplit('-', 1)[1]
            self.assertEqual(manifest['example_role'], role)
            self.assertGreater(manifest['session']['mail']['sent' if role == 'send' else 'received'], 0)
            events = json.loads((page / manifest['events']).read_text())
            self.assertTrue(events)
            self.assertTrue(manifest['qso_only'])
            self.assertTrue(all(event['direction'] in ('tx', 'rx') for event in events))
            self.assertEqual(manifest['caller'], 'W9SSJ')
            self.assertEqual(manifest['called'], manifest['call'])
            self.assertTrue(all(event['role'] in ('caller', 'called') for event in events))
            self.assertTrue(any(event['status'].startswith('CRC pass') for event in events))
            verified = [event for event in events if event['status'] == 'CRC pass' and event.get('payloads')]
            self.assertTrue(any(event['direction'] == ('tx' if role == 'send' else 'rx') for event in verified))
            for event in verified:
                for payload in event['payloads']:
                    self.assertEqual(len(bytes.fromhex(payload['hex'])), payload['length'])
            for name in set(references(events)):
                item = json.loads((data / name).read_text())
                if 'map_base64' in item:
                    self.assertEqual(len(base64.b64decode(item['map_base64'])),
                                     item['rows'] * item['bins'])
            wf = manifest['waterfall']
            for tile in wf['tiles']:
                item = json.loads((data / tile['file']).read_text())
                self.assertEqual(len(base64.b64decode(item['raster_base64'])),
                                 tile['rows'] * wf['bins'])
            for source in manifest['sources']:
                if not source['audio_available']:
                    self.assertIsNone(source['url'])
                    continue
                audio = page / source['url']
                self.assertEqual(hashlib.sha256(audio.read_bytes()).hexdigest(),
                                 source['file_sha256'])
            for path in (page / 'index.html', page / 'manifest.json', page / 'events.json'):
                text = path.read_text()
                for private in ('/' + 'Users/', '/file/', '/api/inspect', 'working/', 'captures/'):
                    self.assertNotIn(private, text, (path, private))

    def test_every_built_example_source_resolves_or_declares_no_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            manifests = sorted((root / 'examples').glob('*/manifest.json'))
            self.assertTrue(manifests)
            for path in manifests:
                manifest = json.loads(path.read_text())
                if manifest.get('waterfall'):
                    self.assertTrue(manifest['waterfall']['tiles'][0]['file'].endswith('.json.gz'))
                    self.assertTrue((path.parent/'data'/manifest['waterfall']['tiles'][0]['file']).is_file())
                else:
                    self.assertFalse(manifest['detailed_signal_views'])
                    self.assertTrue(manifest['spectrum_strip'])
                    self.assertTrue((path.parent/'spectrum-strip.json').is_file())
                recording = manifest['recording']['url']
                self.assertIn(recording, [None] + [s['url'] for s in manifest['sources']])
                for source in manifest['sources']:
                    with self.subTest(example=path.parent.name, source=source['id']):
                        if source['url'] is None:
                            self.assertIs(source['audio_available'], False)
                            continue
                        self.assertIs(source['audio_available'], True)
                        audio = path.parent / source['url']
                        self.assertTrue(audio.is_file(), audio)
                        self.assertEqual(hashlib.sha256(audio.read_bytes()).hexdigest(),
                                         source['file_sha256'])

    def test_replay_modules_share_an_explicit_asset_revision(self):
        script = (build.ROOT / 'site/js/examples/viewer.js').read_text()
        revision = re.search(r"from './link-state\.js\?v=([^']+)'", script).group(1)
        for page in (build.ROOT / 'site/examples').glob('*/index.html'):
            html = page.read_text()
            if 'id="workspace"' in html:
                self.assertIn(f'viewer.js?v={revision}', html, page)

    def test_preview_disables_cache_for_in_place_rebuilds(self):
        import io
        from preview import RecordingHandler
        handler = object.__new__(RecordingHandler)
        handler.request_version = 'HTTP/1.1'
        handler.wfile = io.BytesIO()
        handler.end_headers()
        headers = handler.wfile.getvalue()
        self.assertIn(b'Cache-Control: no-store', headers)
        self.assertIn(b'Accept-Ranges: bytes', headers)

    def test_evidence_navigation(self):
        home = (build.ROOT / 'site/about/index.html').read_text()
        index = (build.ROOT / 'site/examples/index.html').read_text()
        self.assertNotIn('PACTOR-1 timing', home)
        self.assertIn('<p>hfmodem is a software HF data modem.</p>', home)
        self.assertNotIn('class="evidence-widget"', home)
        self.assertNotIn('js/evidence-widget.mjs', home)
        self.assertIn('href="/examples/logbook/pactor3-long/"', home)
        self.assertIn('href="/examples/logbook/vara-send/"', home)
        for heading in ('pactor', 'vara', 'ardop'):
            self.assertIn(f'id="{heading}"', index)
        self.assertLess(index.index('id="pactor"'), index.index('id="vara"'))
        self.assertLess(index.index('id="vara"'), index.index('id="ardop"'))

    def test_curated_logbook_roles_speeds_and_legacy_routes(self):
        expected = {'vara-send': ('L9', 'NS0A', 9),
                    'vara-receive': ('L4', 'N5TW', 4),
                    'pactor3-send': ('P3 SL6', 'VE1YZ', 6),
                    'pactor3-receive': ('P3 SL3', 'WS8EOC', 3),
                    'ardop-send': ('4FSK.200.50S', 'WW2MI', None),
                    'ardop-receive': ('4PSK.200.100', 'W6IDS', None)}
        examples = build.ROOT / 'site/examples'
        entries = json.loads((examples / 'logbook/entries.json').read_text())
        self.assertEqual({row['route'] for row in entries}, set(expected))
        logbook = (examples / 'logbook/index.html').read_text()
        for route, (speed, peer, level) in expected.items():
            self.assertIn(f'href="../{route}/"', logbook)
            self.assertIn(f'href="{route}/"', (examples / 'index.html').read_text())
            m = json.loads((examples / route / 'manifest.json').read_text())
            role = route.rsplit('-', 1)[1]
            self.assertEqual(m['session']['speed']['acknowledged' if role == 'send' else 'decoded'], speed)
            self.assertEqual(m['call'], peer)
            events = json.loads((examples / route / 'events.json').read_text())
            self.assertTrue(any(e['status'] == 'CRC pass' and e.get('payloads')
                                and e['direction'] == ('tx' if role == 'send' else 'rx')
                                and (e['kind'].startswith(speed + '.') if level is None else
                                     e.get('level') == level or e['kind'] == f'Base data L{level}')
                                for e in events), route)
        self.assertIn('ARDOP examples use remote KiwiSDR recordings', logbook)
        proof = json.loads((examples / 'vara-receive/manifest.json').read_text())['alignment_proof']
        self.assertEqual(proof['anchor_count'], proof['available_anchor_count'])
        self.assertEqual(proof['anchor_count'], 16)
        self.assertEqual(len(proof['anchor_types']), 3)
        self.assertLess(proof['rival_anchor_count'], proof['anchor_count'])
        self.assertLess(proof['max_residual_s'], .05)
        for old, new in (('vara', 'vara-send'), ('pactor3', 'pactor3-send')):
            self.assertIn(f'url=../{new}/', (examples / old / 'index.html').read_text())
            self.assertFalse((examples / old / 'audio').exists())

    def test_ardop_sender_evidence_and_partial_send_outcome(self):
        for route, session in (('ardop-send', 243), ('ardop-receive', 13)):
            page = build.ROOT / 'site/examples' / route
            m = json.loads((page / 'manifest.json').read_text())
            events = json.loads((page / 'events.json').read_text())
            proof = m['alignment_proof']
            tx = proof['tx']
            self.assertGreater(tx['anchor_count'], 40)
            self.assertLess(tx['rival_anchor_count'], 10)
            self.assertLess(tx['max_residual_s'], .06)
            anchors = {a['event_id']: a for a in tx['anchors']}
            self.assertEqual(len(anchors), tx['anchor_count'])
            self.assertEqual(proof['session_id'], session)
            self.assertFalse(set(proof['peer_only_frame_kinds']) & set(proof['local_frame_kinds']))
            for e in events:
                if e['direction'] == 'tx':
                    anchor = anchors[e['id']]
                    self.assertEqual(e['kind'], anchor['kind'])
                    self.assertAlmostEqual(e['t0'], anchor['recording_s'])
                    self.assertLess(abs(e['t0'] - anchor['log_s'] - tx['offset_s']), .06)
                else:
                    self.assertEqual(e['status'], 'CRC pass')
                    self.assertIn(e['kind'], proof['peer_only_frame_kinds'])
                    self.assertTrue(e['payloads'])
                for payload in e.get('payloads', []):
                    self.assertEqual(payload['session_id'], session)
            self.assertEqual(m['sources'][0]['kind'], 'sdr witness')
            caption = (page / 'index.html').read_text()
            self.assertIn('is from a remote KiwiSDR', caption)
            self.assertIn('href="../logbook/#data-loss"', caption)
            if route == 'ardop-send':
                self.assertIn('three offered messages were not fetched', caption)
                self.assertIn('END was not confirmed', m['comparison']['original_summary'])
                self.assertEqual(m['session']['mail']['received'], 0)

    def test_public_markdown_drops_comment_lines_outside_code(self):
        # REUSE-IgnoreStart
        source = ('<!-- SPDX-License-Identifier: AGPL-3.0-only -->\n# Public\n\n'
                  '```html\n<!-- kept -->\n```')
        # REUSE-IgnoreEnd
        self.assertEqual(build.public_markdown(source),
                         '# Public\n\n```html\n<!-- kept -->\n```')

    def test_no_page_shows_a_licence_header_outside_source_listings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build.build(root)
            for page in root.rglob('*.html'):
                text = re.sub(r'<!--.*?-->|<pre\b.*?</pre>', '', page.read_text(), flags=re.S)
                self.assertNotIn('SPDX-License-Identifier', text, page.relative_to(root))

    def test_headings_render_after_comment_filtering(self):
        for blank in ('\n', '\n\n', '\n \n\t\n'):
            source = ('# Public\n' + blank + '<!-- note -->\n' + blank +
                      '## Running hfmodem\n\nVisible tail')
            with self.subTest(blank=blank):
                self.assertEqual(
                    build.markdown(build.public_markdown(source)),
                    '<h1 id="public">Public</h1>\n'
                    '<h2 id="running-hfmodem">Running hfmodem</h2>\n'
                    '<p>Visible tail</p>')

    def test_source_listings_are_coloured_without_changing_text_or_anchors(self):
        source = 'packages/hfmodem/hfmodem/kestrel/vara/vara_arq.py'
        raw = (build.ROOT / source).read_text()
        listing = build.references.listing(Path(source).name, raw)
        code = re.fullmatch(r'<pre class="listing"><code>(.*)</code></pre>', listing, re.S)[1]
        lines = raw.split('\n')
        self.assertEqual(re.findall(r'<span id="L(\d+)">', code),
                         [str(n) for n in range(1, len(lines) + (lines[-1] != ''))])
        self.assertEqual(html.unescape(re.sub(r'<[^>]+>', '', code)), raw if raw.endswith('\n') else raw + '\n')
        classes = set(re.findall(r'<span class=(\w)>', code))
        self.assertEqual(classes, {'b', 'c', 'f', 'k', 'm', 's'})
        self.assertNotIn('style=', code)
        self.assertNotIn('<span class=b>self</span>', code)
        plain = build.references.listing('notes.unknown', 'a < b\n')
        self.assertEqual(plain, '<pre class="listing"><code><span id="L1">a &lt; b\n</span></code></pre>')

    def test_single_asterisks_emphasise_only_flanked_text(self):
        inline = lambda text: build.references.inline(text, lambda target: target)
        self.assertEqual(inline('x0rro, *Xara* (software)'), 'x0rro, <em>Xara</em> (software)')
        self.assertEqual(inline('bit *j* of *a <b>*'), 'bit <em>j</em> of <em>a &lt;b&gt;</em>')
        self.assertEqual(inline('**bold** and *em*'), '<strong>bold</strong> and <em>em</em>')
        for literal in ('a*b*c', '480 + 120*n* Hz', 'a * b * c', '* not *', '`*code*`',
                        r'\*escaped\*', '*unclosed', '***'):
            with self.subTest(literal=literal):
                self.assertNotIn('<em>', inline(literal))

    def test_inline_code_is_escaped(self):
        self.assertEqual(build.inline('`<a>`'), '<code>&lt;a&gt;</code>')
