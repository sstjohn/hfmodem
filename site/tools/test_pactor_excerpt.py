# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Checks for the homepage PACTOR-3 figure, its VE3KPG example and the older VE1YZ excerpt."""
import hashlib
import json
import re
import unittest
import exchange_figure
import repair_pactor_excerpt as excerpt
from hfmodem.shrike import compress
from hfmodem.winlink import lzhuf


EXAMPLE = excerpt.ROOT/'site/examples/pactor3-long'
# Every published payload copy as the example's own recordings decode it. A change here is a change to the evidence.
PAYLOADS = 'f86d95ec090bd1a5e3f38fd05a4b5cc16c47dab5bf3172c14ca45657fb710b01'
# The secure-login answer W9SSJ sent. The session log had masked it; these digits are what the receiver
# and monitor recordings decode to.
LOGIN_ANSWER = '16259359'
# The message as the station delivered it (its delivery.b2f), which the published packets must rebuild.
SENT_MESSAGE = '34249b306064cdb13deacbcb96e6d8b66f132eff6e36767cf8b6701b763a285e'
# The session log's answers to our long-cycle packets, all reacquired from the receiver audio: (id, t0, CS).
ANSWERS = [('excerpt-cs-rx-0', 94.734, 1), ('excerpt-cs-rx-1', 95.984, 6), ('excerpt-cs-rx-2', 99.735, 1),
           ('excerpt-cs-rx-3', 103.484, 2), ('excerpt-cs-rx-4', 107.234, 1), ('excerpt-cs-rx-5', 110.984, 2),
           ('excerpt-cs-rx-6', 114.734, 1), ('excerpt-cs-rx-7', 118.484, 4), ('excerpt-cs-rx-8', 122.234, 1),
           ('excerpt-cs-rx-9', 125.985, 4), ('excerpt-cs-rx-10', 129.736, 1), ('excerpt-cs-rx-11', 133.484, 3)]


def sha(text):
    return hashlib.sha256(text.encode('latin-1')).hexdigest()


def payloads(e):
    return [('event', p) for p in e.get('payloads', [])] + [
        (source, p) for source, view in sorted(e['views'].items()) for d in view['decoded'] for p in d['payloads']]


def reacquire(test, example, events):
    """Each published acquisition reproduces from the example's retained audio."""
    manifest = json.loads((example/'manifest.json').read_text())
    for source in manifest['sources'][:2]:
        audio, _ = excerpt.load_audio(example/source['url'])
        for e in events:
            if not e['id'].startswith('excerpt-cs-') or e['source_id'] != source['id']:
                continue
            candidate, t = excerpt.acquire(audio, e['acquisition']['search_hint_s'], source['offset_s'], e['control_number'])
            test.assertAlmostEqual(t, e['t0'], places=5)
            test.assertEqual(candidate.event.cs+1, e['control_number'])
            test.assertGreater(candidate.quality, .75)
            for view in e['views'].values():
                test.assertTrue((example/'data'/view['signal']).is_file())


def payload_rows(events):
    return [f"{e['id']}/{source}:{p['hex']}" for e in events for source, p in payloads(e)]


def sent_message(events):
    """W9SSJ's outbound B2F message, rebuilt from the published TX packets: compressed body and the byte after its blocks."""
    decoder, supervisor, stream, last = compress.Decoder(), compress.Supervisor(), b'', None
    for e in sorted(events, key=lambda e: e['t0']):
        if e['direction'] != 'tx' or e.get('protocol') != 'PACTOR-3' or not e.get('payloads'):
            continue
        p = e['payloads'][0]
        # A repeat carries the same bytes under the same status; it adds nothing to the stream.
        if (p['hex'], p['status_byte']) == last:
            continue
        last = p['hex'], p['status_byte']
        stream += supervisor.feed(decoder.feed(bytes.fromhex(p['hex']), (p['status_byte'] >> 2) & 7))
    i = stream.index(b'\x01')
    j, body = i + 2 + stream[i + 1], b''
    while stream[j] == 2:
        n = stream[j + 1] or 256
        body, j = body + stream[j + 2:j + 2 + n], j + 2 + n
    return body, stream[j]


class HomepageFigure(unittest.TestCase):
    def test_chart_draws_every_recovered_frame(self):
        page = (excerpt.ROOT/'site/index.html').read_text()
        figure = re.search(r'<div id="evidence-pactor"><figure class="cycle">.*?</figure>', page, re.S)[0]
        events = exchange_figure.events('pactor')
        lo, hi = exchange_figure.FIGURES['pactor']['window']
        self.assertIn(exchange_figure.diagram('pactor', events), figure)
        self.assertEqual(set(re.findall(r'data-event="([^"]+)"', figure)),
                         {e['id'] for e in events if exchange_figure.drawn(e, lo, hi)})
        self.assertNotIn('signal candidate', figure)
        # Our outbound long-cycle packets climb to SL3; the empty last SL3 packet carries no level.
        self.assertEqual(re.findall(r'font-size="11">([^<]+)<', figure),
                         ['SL1'] * 8 + ['SL2', 'SL2', 'SL3', 'SL1'])


class LongPacketExemplar(unittest.TestCase):
    """The VE3KPG example exists to show mail moving in PACTOR-3 long-cycle packets."""

    @classmethod
    def setUpClass(cls):
        cls.events = json.loads((EXAMPLE/'events.json').read_text())

    def test_mail_moves_both_ways_in_long_cycle_packets(self):
        for direction in ('tx', 'rx'):
            long = [e for e in self.events if e['direction'] == direction and e['kind'].endswith(' data')
                    and e['status'] == 'CRC pass' and e['t1'] - e['t0'] > 3]
            # A 3.29 s packet fits only the 3.75 s cycle; the status byte's cycle bit is not set on every one.
            self.assertGreaterEqual(len(long), 9, direction)
            self.assertTrue(any(p['length'] for e in long for _, p in payloads(e)), direction)

    def test_published_bytes_are_the_decoded_bytes(self):
        self.assertEqual(sha('\n'.join(payload_rows(self.events))), PAYLOADS)

    def test_payload_pin_covers_top_level_and_nested_copies(self):
        for event_id, nested in (('source0-p3-00113', True), ('source0-p3-00119', False)):
            events = json.loads(json.dumps(self.events))
            e = next(e for e in events if e['id'] == event_id)
            p = (e['views']['rx']['decoded'][0]['payloads'] if nested else e['payloads'])[0]
            data = bytearray.fromhex(p['hex'])
            data[0] ^= 0x01
            p['hex'] = data.hex()
            self.assertNotEqual(sha('\n'.join(payload_rows(events))), PAYLOADS, event_id)

    def test_every_recording_of_a_packet_reads_the_same_bytes(self):
        for e in self.events:
            copies = {p['hex'] for source, p in payloads(e) if p['length']}
            self.assertLessEqual(len(copies), 1, e['id'])

    def test_login_answer_is_published_as_sent(self):
        for e in self.events:
            if e['direction'] == 'tx' and any(b';PR:' in bytes.fromhex(p['hex']) for _, p in payloads(e)):
                for source, p in payloads(e):
                    self.assertIn(f';PR: {LOGIN_ANSWER}\r', bytes.fromhex(p['hex']).decode('latin-1'), (e['id'], source))

    def test_sent_message_decodes_whole_from_the_published_packets(self):
        body, after = sent_message(self.events)
        # FC EM WDPURMGSL24K 608 450 0: 608 bytes, 450 compressed, then EOT.
        self.assertEqual((len(body), after), (450, 0x04))
        message = lzhuf.decompress(body)
        self.assertEqual(len(message), 608)
        self.assertEqual(hashlib.sha256(message).hexdigest(), SENT_MESSAGE)

    def test_peer_answers_every_outbound_packet(self):
        answers = [e for e in self.events if e['id'].startswith('excerpt-cs-')]
        self.assertEqual([(e['id'], round(e['t0'], 3), e['control_number']) for e in answers], ANSWERS)
        self.assertTrue(all(e['direction'] == 'rx' for e in answers))
        self.assertEqual(answers[-1]['payloads'][0]['hex'], '464320')
        sent = [e for e in self.events if e['direction'] == 'tx' and e['kind'].endswith(' data') and e['t1'] > e['t0']
                and 93 < e['t0'] < 134]
        self.assertEqual(len(sent), 11)
        for e in sent:
            self.assertTrue(any(e['t1'] < a['t0'] < e['t1'] + .3 for a in answers), e['id'])

    def test_reacquisition_from_retained_audio_matches_published_evidence(self):
        reacquire(self, EXAMPLE, self.events)


class PactorExcerpt(unittest.TestCase):
    EXAMPLE = excerpt.ROOT/'site/examples/pactor3-send'

    @classmethod
    def setUpClass(cls):
        cls.events = json.loads((cls.EXAMPLE/'events.json').read_text())
        cls.window = [e for e in cls.events if 110 <= e['t0'] < 151]

    def test_answers_and_breakin_precede_role_reversal(self):
        peer = [e for e in self.window if e['direction']=='rx' and e.get('control_number')]
        self.assertEqual([e['control_number'] for e in peer], [1,6,1,4,1,1,1,3,3,3])
        for e in peer[-3:]:
            self.assertEqual(e['status'], 'CRC pass')
            self.assertEqual(e['payloads'][0]['hex'], '3b504d')
        ack = next(e for e in self.window if e['id']=='excerpt-cs-tx-66')
        self.assertGreater(ack['t0'], peer[-1]['t1'])
        self.assertLess(ack['t1'], next(e['t0'] for e in self.window if e['id']=='p3-00089'))
        # The old export showed TX data with no answers and misattributed TX59.
        data = [e for e in self.window if e['direction']=='tx' and e.get('frame_type')=='data']
        self.assertEqual(len(data), 7)
        for e in data:
            self.assertTrue(any(e['t1'] < a['t0'] < e['t1']+.3 for a in peer), e['id'])

    def test_half_duplex_frames_do_not_overlap(self):
        for a,b in zip(self.window,self.window[1:]):
            self.assertLessEqual(a['t1'], b['t0'], (a['id'],b['id']))

    def test_reacquisition_from_retained_audio_matches_published_evidence(self):
        reacquire(self, self.EXAMPLE, self.window)


if __name__=='__main__':
    unittest.main()
