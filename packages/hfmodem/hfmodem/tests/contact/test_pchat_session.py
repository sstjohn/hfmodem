# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The CHAT session over the PTC emulator and a simulated CHAT station."""
import base64
from collections import deque
from dataclasses import replace
import re
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfhost.ptc import PtcClient, PtcError
from hfmodem.mailroom.chat import ChatRows
from hfmodem.contact import vchat
from hfmodem.contact.chat_channels import Channel, ChannelSwitch, vara_channel
from hfmodem.contact.pchat import PtcLink, chat
from hfmodem.contact.wire_profile import PchatWireProfile, VaraWireProfile
from hfmodem.core.identification import id_label
from hfmodem.shrike import rup, pchat_unproto as sc, unproto
from hfmodem.shrike.ptc import PtcHost, SimPeer
from hfmodem.shrike.spec import Protocol
from hfmodem.station.listener_chat import plan
from hfmodem.tests.bbs.test_ptc_entrance import Memory

PROFILE = PchatWireProfile()
DIAL = 7_120_000
#: A heard beacon and broadcast; ours carry the same five fields.
OE8RGL = b"<1|OE8RGL|0A|JN66XN|'>"
OE8RGL_CQ = sc.envelope(2, 'OE8RGL')
CHANNEL = Channel('pactor40', 'pactor', 40, DIAL, DIAL, 'pchat')
#: An agreed working dial with no calling frequency.
WORKING = Channel('work40', 'pactor', 40, 7_105_000, None, 'pchat')
#: The CHAT opening line, then its profile tags.
OPENING = PROFILE.frame('de N0CALL') + PROFILE.frame('<LOC:EN52WX>')


def test_pactor_byte_counter_remains_separate_from_vara_character_counter():
    # Non-ASCII CHAT over PACTOR is unobserved; this pins the existing parser contract.
    raw = PROFILE.frame('café')
    assert raw == b'7 caf\xc3\xa9~#'
    assert PROFILE.parser().feed(raw) == ['café'.encode()]


def decoded(audio, at=0):
    """What a P1 unproto receiver reads in `audio`: our own Collector, from samples."""
    collector = unproto.Collector()
    events = collector.push(np.r_[audio, np.zeros(4 * unproto.pactor1.FS)], at) + collector.flush()
    return b''.join(e.data for e in events if e.kind == 'text')


class Station:
    def __init__(self, tmp_path, *, loc='EN52WX', unproto=True, follow=False, channel=CHANNEL, profile=None,
                 transmissions=None):
        self.peer = SimPeer()
        if not unproto:
            self.peer.send_unproto = None
        self.host = PtcHost(self.peer, mycall='OLD')
        self.peer.attach(self.host)
        self.at = 0
        self.now = 0.0
        self.link = PtcLink(PtcClient(Memory(self.host), channel=31), 'N0CALL', clock=lambda: self.now)
        self.link.heard_baud = lambda: self.host.heard_baud
        self.link.open(idle=True)
        self.said, self.retunes = [], []
        self.session = chat(self.link, channel, say=self.said.append,
                            mailbox=ChatRows(tmp_path), profile=profile or ({'LOC': loc} if loc else None),
                            sleep=self.advance, wait_seconds=30,
                            retune=self.retunes.append if follow else None, transmissions=transmissions)
        self.session.monitor()

    def advance(self, seconds):
        self.now += .25
        self.host.tick()

    def until(self, done, ticks=800):
        for _ in range(ticks):
            self.session.tick()
            if done():
                return
        raise AssertionError('\n'.join(self.said[-30:] + self.host.log_lines[-10:]))

    def do(self, line):
        assert self.session.command(line)

    def called_by(self, call, operator=''):
        """The far end calls us and, as a PTC caller does, announces itself first."""
        self.peer._far.on_host_connect(call, operator + 'N0CALL')
        self.peer.pump()
        self.peer.send(f'1{call.lower()}\r'.encode())

    @property
    def keyed(self):
        """Each job the emulator keyed, as its own receiver decodes the audio."""
        return [decoded(unproto.signal(*job)) for job in self.peer.unproto]

    def heard(self, raw):
        audio = np.r_[np.zeros(4800), unproto.signal(raw), np.zeros(4 * unproto.pactor1.FS)]
        self.host.hear(audio, self.at)
        self.at += len(audio)
        self.until(lambda: any(line.startswith(f'{len(self.session.heard):>3}  ') for line in self.said))

    def lines(self, prefix):
        return [line for line in self.said if line.startswith(prefix)]

    @property
    def received(self):
        return bytes(self.peer.received)


def connected(s, call='OE8RGL'):
    s.until(lambda: any(line.lstrip('\a') == f'connected {call}; Enter sends, /bye ends' for line in s.said))


def test_the_beacon_is_a_p1_envelope_shaped_like_every_heard_one(tmp_path):
    s = Station(tmp_path)
    s.do('/beacon now')
    s.until(lambda: s.lines('one-shot beacon sent'))
    beacon, = s.keyed
    assert beacon == sc.envelope(1, 'N0CALL', '0A', 'EN52WX') == b'<1|N0CALL|0A|EN52WX|M>'
    heard, = sc.Parser().feed(OE8RGL, 0)
    ours, = sc.Parser().feed(beacon, 0)
    assert [len(f) for f in ours.fields[2:]] == [len(f) for f in heard.fields[2:]] == [2, 6, 1]
    assert ours.check_status == heard.check_status == 'valid'
    # The station keys the same fields as a RUP beacon ahead of it.
    assert rup.decode_fields(rup.beacon_frame(beacon)) == rup.Fields('N0CALL', sc.beacon_tag('0A'), 'EN52WX', rup.X)


def test_without_a_locator_the_beacon_leaves_the_grid_empty(tmp_path):
    s = Station(tmp_path, loc=None)
    s.do('/beacon now')
    s.until(lambda: s.lines('one-shot beacon sent'))
    assert s.keyed == [sc.envelope(1, 'N0CALL', '0A')]
    assert rup.decode_fields(rup.beacon_frame(s.keyed[0])).locator is None


def keying_for_its_length(s, *, keys=True):
    """The station keys a job whole and reports the channel idle once it is on the air,
    so the job stays up for as long as it keys; without `keys` it never goes out."""
    key, ends = s.host.key_unproto, {}

    def key_when_done():
        job = s.host.unproto_job
        end = ends.setdefault(id(job), s.now + unproto.keyed_seconds(bytes(job.data), job.baud, job.copies))
        if keys and s.now >= end:
            del ends[id(job)]
            key()
    s.host.key_unproto = key_when_done
    return s


def test_a_beacon_keyed_longer_than_the_wait_is_sent_and_says_what_was_keyed(tmp_path):
    s = keying_for_its_length(Station(tmp_path))
    s.do('/beacon now')
    s.until(lambda: s.lines('one-shot beacon sent') or s.lines('beacon not sent'))
    keyed_s = unproto.keyed_seconds(sc.envelope(1, 'N0CALL', '0A', 'EN52WX'))
    assert keyed_s > 20 and s.now >= keyed_s
    assert s.lines('one-shot beacon sent') == [f'one-shot beacon sent (RUP + P1 unproto 100 Bd, {keyed_s:.1f} s)']
    assert not s.lines('beacon not sent')


def test_a_short_p1_job_keyed_for_its_length_still_completes(tmp_path):
    s = keying_for_its_length(Station(tmp_path))
    s.do('/cq')
    s.until(lambda: s.lines('no answer on the calling frequency'))
    assert s.keyed == [sc.envelope(2, 'N0CALL')] * 2 and not s.lines('error:')


def test_a_beacon_never_keyed_says_so_once_its_keying_would_have_ended(tmp_path):
    s = keying_for_its_length(Station(tmp_path), keys=False)
    s.do('/beacon now')
    s.until(lambda: s.lines('beacon not sent'))
    assert s.lines('beacon not sent') == ['beacon not sent: beacon accepted but never keyed']
    assert s.now >= 20 + unproto.keyed_seconds(sc.envelope(1, 'N0CALL', '0A', 'EN52WX'))
    assert s.keyed == [] and not s.lines('one-shot beacon sent')


@pytest.mark.parametrize('outcome, confirmed', [('sent', True), ('unconfirmed', False)])
def test_the_station_cw_id_and_the_closing_notice_agree(tmp_path, outcome, confirmed):
    """A beacon the PTC keyed after its wait gave up leaves an ID owed, as on 12-11.
    The station's CW ID discharges it only with the line read back low."""
    records = deque()
    s = Station(tmp_path, transmissions=records)
    s.session.verbose = True
    key = s.host.key_unproto
    keying_for_its_length(s, keys=False)
    s.do('/beacon now')
    s.until(lambda: s.lines('beacon not sent'))
    s.host.key_unproto = key
    s.until(lambda: s.session.owed)
    records.append(dict(label='ID N0CALL', outcome=outcome))
    s.until(lambda: s.lines('TX ID N0CALL'))
    s.session.quit()
    assert s.lines('TX ID N0CALL') == [
        'TX ID N0CALL (CW): ' + ('sent' if confirmed else 'sent, key not confirmed')]
    assert bool(s.lines('  !! IDENTIFICATION NOT CONFIRMED')) is not confirmed


@pytest.fixture
def recorded_chat(tmp_path):
    records = deque()
    return Station(tmp_path, transmissions=records), records


def key_late_beacon(s):
    key = s.host.key_unproto
    keying_for_its_length(s, keys=False)
    s.do('/beacon now')
    s.until(lambda: s.lines('beacon not sent'))
    s.host.key_unproto = key
    s.until(lambda: s.session.owed)


def closing_id(outcome='sent', call='N0CALL'):
    return dict(label=id_label(call, unproto_copies=unproto.COPIES), outcome=outcome)


def test_the_closing_unproto_id_covers_the_late_beacon_through_quit(recorded_chat):
    s, records = recorded_chat
    key_late_beacon(s)
    records.append(closing_id())
    s.session.tick()
    assert not s.session.owed and s.session._periodic_from() is None
    assert s.session.client.transmission_count == 1
    before = len(s.said)
    assert not s.session.command('/quit')
    s.session.quit()
    assert not [line for line in s.said[before:] if 'identification' in line.lower()]


def test_only_the_stations_own_unproto_id_covers_the_late_beacon(recorded_chat):
    s, records = recorded_chat
    key_late_beacon(s)
    records.append(closing_id(call='K1ABC'))
    s.session.tick()
    assert not records and s.session.owed
    records.append(closing_id())
    s.session.tick()
    assert not s.session.owed


@pytest.mark.parametrize('outcome', ['late', 'interrupted', 'unconfirmed', 'refused', 'error', 'dry_run'])
def test_an_unproto_id_only_counts_when_sent(recorded_chat, outcome):
    s, records = recorded_chat
    key_late_beacon(s)
    records.append(closing_id(outcome))
    s.session.tick()
    assert not records and s.session.owed and s.session.client.transmission_count == 1


def test_a_ptc_without_unproto_sends_nothing_and_says_so(tmp_path):
    s = Station(tmp_path, unproto=False)
    s.do('/beacon now')
    s.until(lambda: s.lines('beacon not sent'))
    s.do('/cq')
    s.until(lambda: s.session.steps is None)
    assert s.keyed == [] and s.lines('error: CQFRAME rejected')


def test_a_beacon_the_station_refuses_on_80_m_says_why_and_pactor_carries_on(tmp_path):
    from hfmodem.tests.shrike.test_ptc_unproto import RefusingPeer
    s = Station(tmp_path, channel=Channel('pchat80', 'pactor', 80, 3_610_000, 3_610_000, 'pchat'))
    s.peer.send_unproto = RefusingPeer.send_unproto.__get__(s.peer)
    for n in (1, 2):
        s.do('/beacon now')
        s.until(lambda: len(s.lines('unproto not sent')) == n and s.session.steps is None)
    assert s.keyed == [] and s.link.idle
    for refused in s.lines('unproto not sent'):
        assert re.fullmatch(r'unproto not sent: refused by part97: part97 placement: '
                            r'3\.6\d{5}-3\.6\d{5} MHz is outside the data segments selected by '
                            r'licence=general\. Nearest: 3\.5250-3\.6000 MHz', refused), refused


def test_cq_names_no_slot_and_waits_on_the_calling_dial(tmp_path):
    s = Station(tmp_path)
    s.do('/cq')
    s.until(lambda: s.lines('no answer on the calling frequency'))
    assert s.keyed == [b'<2|N0CALL|||)>'] * 2 == [sc.envelope(2, 'N0CALL')] * 2
    assert re.fullmatch(rb'<2\|[A-Z0-9]+\|\|\|.>', s.keyed[0])
    assert s.lines('calling CQ 1/2 on 7120.000 kHz, no slot')
    assert s.lines('waiting on the calling frequency (7120.000 kHz)')
    s.do('/cq 12')
    assert s.lines('error: slot is not in the active channel plan')


def test_a_cq_answered_opens_with_de_call_and_chats(tmp_path):
    s = Station(tmp_path)
    s.do('/cq')
    s.until(lambda: len(s.peer.unproto) == 2)
    s.called_by('OE8RGL')
    connected(s)
    s.until(lambda: s.received == OPENING)


@pytest.mark.parametrize('command, grid, mode, advised', [
    ('/call OE8RGL', 'JN66XN', None, '/call OE8RGL longpath'), ('/answer 1', 'JN66XN', None, '/call OE8RGL longpath'),
    ('/call OE8RGL p2', 'JN66XN', None, '/call OE8RGL p2 longpath'),
    ('/call OE8RGL', 'JN66XN', 'pactor', '/call OE8RGL pactor longpath'),
    ('/vmail collect OE8RGL', 'JN66XN', None, '/call OE8RGL longpath'),
    ('/call OE8RGL p4', 'JN66XN', None, '/call OE8RGL p4 longpath'), ('/answer 1 longpath', 'JN66XN', None, None),
    ('/call OE8RGL', 'EN52', None, None), ('/call OE8RGL', 'bad', None, None),
])
def test_longpath_before_connect(tmp_path, command, grid, mode, advised):
    s = Station(tmp_path)
    s.session.call_mode = mode
    s.session.heard.append(vchat.Heard(1, 'OE8RGL', None, 500, None, s.now, grid=grid))
    placed = []
    s.link.call = lambda peer, **options: placed.append((peer, options, list(s.said)))
    s.do(command)
    s.session.steps.close()
    peer, options, before = placed.pop()
    assert peer == 'OE8RGL' and not placed
    assert options['variant'] == ('longpath' if 'longpath' in command else 'normal')
    assert options['level'] == (4 if 'p4' in command else 2 if 'p2' in command else None)
    said = [line.split(' miles away: ')[1] for line in before if 'miles away' in line]
    assert said == ([f'{advised} allows time for the distance'] if advised else [])


def test_a_slot_without_a_locator_uses_the_last_beacon(tmp_path):
    s = Station(tmp_path)
    s.session.heard.extend([vchat.Heard(1, 'OE8RGL', None, 500, None, s.now, grid='JN66XN'),
                            vchat.Heard(2, 'OE8RGL-1', 1, 500, None, s.now)])
    s.do('/call OE8RGL-1')
    s.session.steps.close()
    assert len(s.lines('OE8RGL-1 is ')) == 1


def test_answering_a_heard_cq_calls_on_the_calling_dial_and_chats_both_ways(tmp_path):
    s = Station(tmp_path)
    s.heard(OE8RGL_CQ)
    assert s.said[-1].startswith('  1  OE8RGL  PACTOR cq 7120.000 kHz USB') and 'check ✓' in s.said[-1]
    assert 'receive-only' not in s.said[-1]
    s.do('/answer 1')
    assert 'answering OE8RGL on the calling frequency in PACTOR' in s.said
    connected(s)
    s.until(lambda: s.received == OPENING)
    s.peer.send(vchat.frame_message('de OE8RGL <R+03>~#') + vchat.frame_message('Hello from Austria~#'))
    s.until(lambda: s.lines('        Hello') or s.lines('OE8RGL: Hello'))
    assert s.lines('OE8RGL: ') == ['OE8RGL: CHAT station', 'OE8RGL: de OE8RGL <R+03>',
                                     'OE8RGL: Hello from Austria']
    s.do('Hello Rudi, 73')
    s.until(lambda: s.received.endswith(PROFILE.frame('Hello Rudi, 73')))


@pytest.mark.parametrize('raw, reported', [(OE8RGL, 'beacon'), (OE8RGL_CQ, 'cq'),
                                           (b'<1|OE8RGL|0A|JN66XN|(>', None), (b'<1|OE8RGL|0A|JN66XN>', None)])
def test_a_checked_beacon_or_cq_on_our_dial_is_reported_as_pactor_chat(tmp_path, raw, reported):
    from hfmodem.station.pskreporter import Config, Reporter
    s = Station(tmp_path)
    reporter = Reporter(Config('N0CALL', 'EN52', enabled=True), start_worker=False)
    events = []
    s.session.emit = lambda kind, **record: (events.append((kind, record)),
                                             kind == 'heard' and reporter.accept_heard(record, live=True, mode='SAFECOM'))
    s.heard(raw)
    (_, record), = [e for e in events if e[0] == 'heard']
    assert (record['call'], record['dial_hz'], record['channel']) == ('OE8RGL', DIAL, 'pactor40')
    assert record.get('rf_source') == reported
    if reported:
        spot, = reporter._queue
        assert (spot.call, spot.reported_hz, spot.source, spot.mode) == ('OE8RGL', DIAL, reported, 'SAFECOM')
    else:
        assert not reporter._queue


CHANNEL20 = Channel('pactor20', 'pactor', 20, 14_120_000, 14_120_000, 'pchat')


def slot_warning(slot, khz):
    return f'warning: slot {slot} = {khz} kHz by the CHAT slot plan (unverified for PACTOR)'


def test_a_slotted_cq_is_answered_on_the_vchat_slot_convention_as_the_bare_call(tmp_path):
    events = []
    s = Station(tmp_path, channel=CHANNEL20, follow=True)
    s.session.emit = lambda kind, **record: events.append((kind, record))
    s.heard(sc.envelope(2, 'KA3ZAI-1'))
    assert s.said[-1].endswith('check ✓; slot 1, dial not known')
    s.do('/answer 1 p1')
    connected(s, 'KA3ZAI')
    assert s.retunes == [14_117_500]
    assert s.host.arq.last_connect == ('KA3ZAI', 'normal') and s.host.settings['MYLEVEL'] == '1'
    assert s.lines('warning: slot') == [slot_warning(1, '14117.5')]
    assert ('slot_assumed', dict(how='answer', peer='KA3ZAI', slot=1, dial_hz=14_117_500,
                                 convention='vchat')) in events


@pytest.mark.parametrize('line', ['/answer 1', '/call KJ5XF 12'])
def test_slot_12_is_above_the_calling_dial(tmp_path, line):
    s = Station(tmp_path, channel=CHANNEL20, follow=True)
    s.heard(sc.envelope(2, 'KJ5XF-12'))
    s.do(line)
    connected(s, 'KJ5XF')
    assert s.retunes == [14_125_000]
    assert s.lines('warning: slot') == [slot_warning(12, '14125.0')]


@pytest.mark.parametrize('raw, mark', [(OE8RGL, 'check ✓'), (b'<1|OE8RGL|0A|JN66XN|(>', 'check ✗'),
                                       (b'<1|OE8RGL|0A|JN66XN>', 'check missing')])
def test_a_beacon_is_answered_whatever_its_check_says_and_shows_it(tmp_path, raw, mark):
    s = Station(tmp_path)
    s.heard(raw)
    # Rank 0 letter A: the '@' services table reads VMail.
    assert s.said[-1].endswith(f'{mark}  services: VMail')
    s.do('/answer 1')
    connected(s)
    s.until(lambda: s.received == OPENING)


def test_an_incoming_call_is_accepted_and_waits_for_the_callers_opening(tmp_path):
    s = Station(tmp_path)
    s.called_by('OE8RGL')
    connected(s)
    for _ in range(40):
        s.session.tick()
    assert s.received == b''
    s.peer.send(PROFILE.frame('de OE8RGL'))
    s.until(lambda: s.lines('OE8RGL: de OE8RGL'))
    s.do('good evening')
    s.until(lambda: s.received == PROFILE.frame('good evening'))


def test_received_records_are_read_leniently(tmp_path):
    s = Station(tmp_path)
    s.called_by('OE8RGL')
    connected(s)
    s.peer.send(b'4 <TL>~#\r\n' + vchat.frame_message('no terminator') + b'~#'
                + vchat.frame_message('<XYZ:new> unknown tag~#'))
    s.until(lambda: len(s.lines('OE8RGL: ')) == 4)
    assert s.lines('OE8RGL: ') == ['OE8RGL: CHAT station', 'OE8RGL: <TL>', 'OE8RGL: no terminator',
                                     'OE8RGL: <XYZ:new> unknown tag']


def test_unavailable_retune_is_declined_but_explicit_tag_warns_and_sends(tmp_path):
    s = Station(tmp_path)
    s.called_by('OE8RGL')
    connected(s)
    s.peer.send(PROFILE.frame('<QSYF>000007117500</QSYF>'))
    s.until(lambda: s.lines('OE8RGL invited a QSY'))
    assert s.lines('OE8RGL invited a QSY') == [
        'OE8RGL invited a QSY (<QSYF>000007117500</QSYF>); <QSYJ> sent: this station cannot retune']
    s.do('/qsy 1')
    s.do('/tag AWQ')
    assert s.lines('error: This station cannot retune')
    assert s.lines('Warning: <AWQ> offers QSY or a service without an in-link retune adapter')
    s.until(lambda: s.received.endswith(PROFILE.frame('<AWQ>')))
    for _ in range(20):
        s.session.tick()
    assert s.received == PROFILE.frame('<QSYJ>') + PROFILE.frame('<AWQ>')
    assert s.session.flow.dial == DIAL


def test_bye_sends_73_and_disconnects_then_monitors(tmp_path):
    s = Station(tmp_path)
    s.heard(OE8RGL)
    s.do('/answer 1')
    connected(s)
    s.do('/bye')
    s.until(lambda: s.lines('monitoring 7120.000 kHz') and s.link.peer is None and s.session.steps is None)
    assert s.received == OPENING + PROFILE.frame('73<DISC>')
    assert len(s.lines('monitoring 7120.000 kHz')) == 2


def test_the_peer_ending_the_link_returns_to_monitoring(tmp_path):
    s = Station(tmp_path)
    s.called_by('OE8RGL')
    connected(s)
    s.peer._far.on_host_disconnect()
    s.until(lambda: s.lines('OE8RGL disconnected'))
    s.until(lambda: len(s.lines('monitoring 7120.000 kHz')) == 2)
    assert s.link.peer is None


def test_quit_while_linked_leaves_no_link_up(tmp_path):
    s = Station(tmp_path)
    s.called_by('OE8RGL')
    connected(s)
    s.session.quit()
    s.link.hang_up(wait=lambda: s.advance(.25))
    assert s.link.peer is None and s.link._state().state == 0


@pytest.mark.parametrize('command', ['/bye', '/stop'])
def test_bye_and_stop_end_a_link_the_ptc_holds_but_never_reported(tmp_path, command):
    """12-12 16:47Z: a caller that never announced itself left the PTC linked
    while the chat said 'not linked; no farewell to send'."""
    s = Station(tmp_path)
    s.peer._far.on_host_connect('NC3Z', 'N0CALL')
    s.peer.pump()
    for _ in range(8):
        s.session.tick()
    assert s.link._state().state and not s.lines('connected NC3Z')
    asked, ask = [], s.link._ask
    s.link._ask = lambda text, *args: asked.append(text) or ask(text, *args)
    s.do(command)
    s.until(lambda: not s.link._state().state)
    assert 'DD' in asked and 'D' not in asked, 'a link nobody announced waits out no goodbye'
    assert s.lines('the modem held a link it never reported; disconnected it')
    assert not s.lines('not linked; no farewell to send') and not s.lines('nothing to stop')


@pytest.mark.parametrize('command', ['/bye', '/stop'])
def test_an_unconfirmed_upgrade_closes_at_once_without_a_farewell(tmp_path, monkeypatch, command):
    """NC3Z 12-19 16:05Z: under a standing P3 grant no text moves, so /bye
    waited out its 25 s farewell while entries kept going out, and /stop only
    cancelled the QSY wait. Both now ask the modem to disconnect at once."""
    unconfirmed = [False]
    monkeypatch.setattr(PtcHost, 'setup_unconfirmed', property(lambda host: unconfirmed[0]))
    s = linked(tmp_path)
    unconfirmed[0] = True
    for _ in range(4):
        s.session.tick()
    asked, ask = [], s.link._ask
    s.link._ask = lambda text, *args: asked.append(text) or ask(text, *args)
    start = s.now
    s.do(command)
    s.until(lambda: s.link.peer is None and s.session.steps is None)
    assert asked.count('D') == 1 and 'DD' not in asked
    assert s.now - start < 5
    assert not s.received.endswith(PROFILE.frame('73<DISC>'))
    assert s.lines('closing: the link was not up yet; disconnecting')
    assert bool(s.lines('the link is not up yet; /stop drops it now')) == (command == '/stop')


def test_a_failed_hang_up_of_an_unreported_link_is_said_not_raised(tmp_path):
    s = Station(tmp_path)

    def refuse():
        raise vchat.HostError('the PTC did not hang up: link or unproto still up after D and DD')
    s.session.unreported_hang_up = refuse
    s.do('/stop')
    assert s.lines('the modem holds a link it never reported and did not hang up:')


def test_a_failed_call_returns_to_monitoring(tmp_path):
    s = Station(tmp_path)
    s.do('/call N0NE')
    s.link.abort()
    s.until(lambda: s.session.steps is None and s.lines('error: '))
    s.until(lambda: len(s.lines('monitoring 7120.000 kHz')) == 2)
    assert s.link.peer is None


def test_broadcast_to_all_and_a_heard_broadcast(tmp_path):
    s = Station(tmp_path)
    s.do('/all cf')
    s.do('/all Not many folks on 40 right now')
    s.until(lambda: s.lines('Broadcast: a host transmission matching this frame followed'))
    body = base64.b64encode(b'Not many folks on 40 right now').decode()
    assert s.keyed == [sc.envelope(3, 'N0CALL', 'ALL', body)]
    assert re.fullmatch(rb'<3\|N0CALL\|ALL\|[A-Za-z0-9+/=]+\|.>', s.keyed[0])
    s.do('/all off')
    s.heard(sc.envelope(3, 'KJ5XF', 'ALL', base64.b64encode(b'Back ltr. KJ5XF').decode()))
    assert s.lines('[broadcast 7120.000 kHz · P1 unproto 100 Bd] KJ5XF → ALL: ') == [
        "[broadcast 7120.000 kHz · P1 unproto 100 Bd] KJ5XF → ALL: 'Back ltr. KJ5XF' "
        "(check ✓; broadcast)"]
    s.heard(sc.envelope(3, 'NC3Z', 'KJ5XF', base64.b64encode(b'<SMP>').decode()))
    assert s.lines('[message 7120.000 kHz · P1 unproto 100 Bd] NC3Z → KJ5XF: ') == [
        "[message 7120.000 kHz · P1 unproto 100 Bd] NC3Z → KJ5XF: '<SMP>' "
        "(VMail waiting; check ✓; broadcast)"]


@pytest.mark.parametrize('command, to, body, rows', [
    ('/all QRV 40 m', 'ALL', 'QRV 40 m', 44),
    ('/all Not many folks on 40 right now', 'ALL', 'Not many folks on 40 right now', 86),
    ('/vmail notify NC3Z', 'NC3Z', '<SMP>', 44),
])
def test_a_broadcast_or_message_keys_its_robust_lead_then_its_p1_copy_once(tmp_path, monkeypatch,
                                                                           command, to, body, rows):
    from hfmodem.shrike import onair, pchat_lead
    s = Station(tmp_path)
    s.do('/all cf')
    s.do(command)
    s.until(lambda: s.lines('Broadcast: a host transmission matching this frame followed'))
    copy = sc.envelope(3, 'N0CALL', to, base64.b64encode(body.encode()).decode())
    assert s.peer.unproto == [(copy, 100, 1)]
    what = 'broadcast' if to == 'ALL' else f'message to {to}'
    assert s.lines('TX ') == [
        f'TX {what} (robust lead + P1 unproto 100 Bd, {unproto.keyed_seconds(copy, 100, 1):.1f} s)']
    # The station keys the job the console handed it: the lead, the gap, then the copy.
    keyed = []
    monkeypatch.setattr(onair.session, 'write_wav', lambda path, audio: keyed.append(np.asarray(audio)))
    onair.RadioTx(None, transmit=False, outdir=tmp_path).send_unproto(*s.peer.unproto[0])
    audio, = keyed
    obs, = pchat_lead.observe(audio[:16 * onair.FS], onair.FS)
    inner = f'4|N0CALL|{to}|{body}'.encode()
    assert len(obs.raw) == rows and obs.envelope == b'<' + inner + b'|' + sc.check_char(inner) + b'>'
    assert not audio[obs.end_sample:obs.end_sample + round(.7 * onair.FS)].any()
    assert decoded(audio[obs.end_sample:]) == decoded(audio) == copy


def lead(s, body=b'<SMP>', to=b'N0CALL', at=1):
    """The calling-dial monitor's record of a robust lead from NC3Z."""
    inner = b'4|NC3Z|' + to + b'|' + body
    raw = b'<' + inner + b'|' + sc.check_char(inner) + b'>'
    record = dict(monitor=dict(unproto=True, event='envelope', raw=raw.hex(), first_heard=at, last_heard=at + 10,
                               source='calling', epoch=0, form='robust lead'))
    return s.session.ingest_monitor(record, channel='pactor40', band=40, dial_hz=DIAL)


def test_a_robust_lead_and_its_p1_copy_are_one_message_heard_both_ways(tmp_path):
    s = Station(tmp_path)
    entry = lead(s)
    assert s.lines('  1  NC3Z  PACTOR broadcast 7120.000 kHz USB  grid unknown  robust lead  check ✓')
    assert not s.lines('[message')
    s.host.hear(np.r_[np.zeros(4800), unproto.signal(sc.envelope(3, 'NC3Z', 'N0CALL', 'PFNNUD4=')),
                      np.zeros(4 * unproto.pactor1.FS)], 0)
    s.until(lambda: s.lines('[message'))
    assert s.lines('[message') == [
        "[message 7120.000 kHz · robust lead + P1 unproto 100 Bd] NC3Z → N0CALL: '<SMP>' "
        "(VMail waiting; check ✓; broadcast)"]
    assert [e.n for e in s.session.heard] == [entry.n]
    assert entry.observation.form == 'robust lead + P1 unproto 100 Bd'
    assert len(s.lines('Mail waiting at NC3Z; ')) == 1


def test_a_lead_whose_p1_copy_never_reads_shows_after_the_hold(tmp_path):
    s = Station(tmp_path)
    lead(s, '«R-01»'.encode(), b'KM6CQ')
    s.session.tick()
    assert not s.lines('[message')
    s.now += vchat.MESSAGE_HOLD_S
    s.session.tick()
    assert s.lines('[message') == [
        "[message 7120.000 kHz · robust lead] NC3Z → KM6CQ: '«R-01»' "
        "(check ✓; broadcast)"]


def test_the_same_text_sent_again_is_a_second_message(tmp_path):
    s = Station(tmp_path)
    first, second = lead(s, b'73'), lead(s, b'73', at=12)
    assert first is not second and len(s.session.heard) == 2


def test_every_job_is_mode_1_at_the_ptc_default_copies_and_leaves_the_ptc_idle(tmp_path):
    s = Station(tmp_path)
    s.do('/beacon now')
    s.until(lambda: s.lines('one-shot beacon sent'))
    (data, baud, copies), = s.peer.unproto
    assert (baud, copies) == (100, 2) and s.host.unproto_job is None
    assert s.link._status() is None and s.link.level == 0 and not s.link._busy()


def test_a_failed_unproto_write_ends_the_job_and_hang_up_finds_the_ptc_idle(tmp_path):
    s = Station(tmp_path)
    exchange = s.link.client.exchange
    def broken(packet, **kw):
        if not packet.is_command:
            raise PtcError('timeout')
        return exchange(packet, **kw)
    s.link.client.exchange = broken
    with pytest.raises(PtcError, match='timeout'):
        s.link.unproto(b'<1|N0CALL|0A||M>')
    assert s.host.unproto_job is None and not s.link.sending
    s.link.hang_up(wait=lambda: s.advance(.25))
    assert s.peer.unproto == []


def test_hang_up_ends_an_open_unproto_job_whatever_the_link_state(tmp_path):
    s = Station(tmp_path)
    s.link._ask('U 1')
    s.link.sending = True
    assert s.link._state().state == 0 and s.host.unproto_job is not None
    s.link.hang_up(wait=lambda: s.advance(.25))
    assert s.host.unproto_job is None and not s.link.sending


def test_a_cq_answered_after_its_first_frame_connects_and_opens(tmp_path):
    s = Station(tmp_path)
    s.do('/cq')
    s.until(lambda: len(s.peer.unproto) == 1)
    s.called_by('OE8RGL')
    connected(s)
    s.until(lambda: s.received == OPENING)
    assert len(s.peer.unproto) == 1 and not s.lines('error')


def switch_to_vara(s):
    attached = []
    switch = ChannelSwitch(s.session.link, lambda channel: attached.append(channel) or channel)
    switch.activate(vara_channel(40))
    # Retirement hangs up on the owner's worker thread, in real time.
    end = time.monotonic() + 10
    while switch.pending is not None and time.monotonic() < end:
        s.session.tick()
        switch.poll()
        time.sleep(.01)
    assert switch.error is None and attached == [vara_channel(40)]
    return switch


def test_switching_to_vara_hangs_up_before_the_replacement_attaches(tmp_path):
    s = Station(tmp_path)
    s.called_by('OE8RGL')
    connected(s)
    s.do('/bye')
    s.until(lambda: s.session.steps is None and s.link.peer is None)
    switch_to_vara(s)
    assert s.session.link.retired and s.link.idle and s.link._state().state == 0


def test_switching_ends_an_open_unproto_job_first(tmp_path):
    s = Station(tmp_path)
    s.link.unproto(sc.envelope(2, 'N0CALL'))
    assert not s.link.idle
    switch_to_vara(s)
    assert s.link.idle and s.link._state().state == 0


def answering(s, call=True):
    """The station's PTC owner holds a contact with no link yet: a call being answered."""
    if call:
        owner = s.host._owner or s.host.enable_owner()
        s.answer = owner.contact()
        s.answer.__enter__()
    else:
        s.answer.__exit__(None, None, None)
    return s


def test_a_scheduled_beacon_waits_out_a_call_being_answered(tmp_path):
    """12-11 2047Z: a scheduled beacon came due while the PTC answered KA3ZAI's
    robust call; the PTC refused it and the console said the host answered WRONG."""
    s = answering(Station(tmp_path))
    s.do('/beacon 15')
    for _ in range(240):
        s.session.tick()
    assert s.session.client.busy and not s.peer.unproto and not s.lines('beacon not sent')
    answering(s, False)
    s.until(lambda: s.lines('beacon sent'))
    assert len(s.keyed) == 1 and not s.lines('beacon not sent')


def test_beacon_now_during_an_answer_goes_once_the_channel_is_clear(tmp_path):
    s = answering(Station(tmp_path))
    s.do('/beacon now')
    for _ in range(80):
        s.session.tick()
    assert not s.peer.unproto and not s.lines('beacon not sent')
    answering(s, False)
    s.until(lambda: s.lines('one-shot beacon sent'))
    assert len(s.keyed) == 1


def test_the_ptc_keys_pactor_on_a_vara_default_channel(tmp_path):
    s = Station(tmp_path, channel=vara_channel(40))
    assert s.session.link.profile == PchatWireProfile()
    assert s.session.flow.channel_plan.protocol == 'vara'
    record = dict(monitor=dict(unproto=True, event='envelope', raw=sc.envelope(2, 'K7QB').hex(),
                               first_heard=1, last_heard=1, source='saved-P1', epoch=0))
    entry = s.session.ingest_monitor(record, channel='saved', band=40,
                                     dial_hz=s.session.flow.calling_hz)
    assert entry.observation.actionable
    assert s.session.check_answer(entry.n) is entry
    s.do('/call OE8RGL p1 normal')
    s.until(lambda: s.session.client.connected)
    assert s.link.peer == 'OE8RGL'


def refusing(s, reason='refused: identification due'):
    def refuse(data, baud, copies, *, robust=True):
        raise ConnectionError(reason)
    s.peer.send_unproto = refuse
    return s


def test_a_refused_beacon_is_not_counted_as_sent_and_says_why(tmp_path):
    s = refusing(Station(tmp_path))
    s.do('/beacon now')
    s.until(lambda: s.lines('unproto not sent'))
    s.until(lambda: s.session.steps is None)
    assert s.lines('unproto not sent') == ['unproto not sent: refused: identification due']
    assert s.lines('error: beacon completed without a reported key-up; not counted as sent')
    assert not s.lines('one-shot beacon sent') and s.link.idle


def test_a_refused_cq_stops_before_its_second_frame(tmp_path):
    s = refusing(Station(tmp_path))
    s.do('/cq')
    s.until(lambda: s.session.steps is None and s.lines('unproto not sent'))
    assert s.lines('calling CQ 1/2') and not s.lines('calling CQ 2/2')
    assert s.lines('error: CQ completed without a reported key-up; not counted as sent')


def test_a_job_dropped_with_dd_is_reported_not_sent(tmp_path):
    s = Station(tmp_path)
    s.link.unproto(sc.envelope(2, 'N0CALL'))
    s.link.abort()
    events = []
    for _ in range(4):
        events += s.link.poll()
    assert ('not sent', 'aborted') in events and ('sent', None) not in events


def linked(tmp_path, **kw):
    s = Station(tmp_path, **kw)
    s.called_by('OE8RGL')
    connected(s)
    return s


def test_a_follower_announces_auto_qsy_and_follows_a_slot_down(tmp_path):
    s = linked(tmp_path, follow=True)
    s.until(lambda: s.received == PROFILE.frame('<Q>'))
    s.peer.send(PROFILE.frame('<QSYD>'))
    s.until(lambda: s.lines('OE8RGL invited a QSY'))
    accepted = s.now
    s.until(lambda: s.received.endswith(PROFILE.frame('<QSYR>')))
    assert s.retunes == [], 'the move waits out the countdown'
    s.until(lambda: s.retunes)
    assert s.retunes == [DIAL - 2500] and s.now - accepted >= vchat.QSY_COUNTDOWN_S
    s.until(lambda: s.received.endswith(PROFILE.frame('<TL>')))
    s.peer.send(PROFILE.frame('de OE8RGL'))
    s.until(lambda: s.received.endswith(OPENING))
    assert s.session.flow.dial == DIAL - 2500 and s.session.client.connected
    assert s.lines('OE8RGL invited a QSY (<QSYD>); following it to 7117.500 kHz')


@pytest.mark.parametrize('invitation, target', [('<QSYU>', DIAL + 2500), ('<Q:-75>', DIAL - 750),
                                                 ('<QF:7125000>', 7_125_000)])
def test_every_documented_invitation_form_is_followed(tmp_path, invitation, target):
    s = linked(tmp_path, follow=True)
    s.peer.send(PROFILE.frame(invitation))
    s.until(lambda: s.retunes)
    assert s.retunes == [target]


@pytest.mark.parametrize('invitation, setup, reply', [
    ('<QSYD>', lambda s: s.do('/auto off'), '<QSYJ>'),
    ('<QF:7140000>', lambda s: None, '<QSYJ>'),
    ('<QF:7299000>', lambda s: None, '<QSYJ>'),
])
def test_a_refused_invitation_is_answered_as_the_manual_says(tmp_path, invitation, setup, reply):
    s = linked(tmp_path, follow=True)
    setup(s)
    s.peer.send(PROFILE.frame(invitation))
    s.until(lambda: s.received.endswith(PROFILE.frame(reply)))
    for _ in range(80):
        s.session.tick()
    assert s.retunes == [] and s.session.flow.dial == DIAL


def test_a_station_that_cannot_retune_in_a_link_says_nothing_of_qsy_and_declines(tmp_path):
    s = linked(tmp_path)
    for _ in range(40):
        s.session.tick()
    assert s.received == b'', 'no <Q>: it would promise a QSY this station cannot make'
    s.peer.send(PROFILE.frame('<QSYD>'))
    s.until(lambda: s.received.endswith(PROFILE.frame('<QSYJ>')))
    assert s.lines('OE8RGL invited a QSY (<QSYD>); <QSYJ> sent: this station cannot retune')


def test_after_a_followed_link_ends_the_rig_returns_to_the_calling_dial(tmp_path):
    s = linked(tmp_path, follow=True)
    s.peer.send(PROFILE.frame('<QSYU>'))
    s.until(lambda: s.retunes)
    s.peer._far.on_host_disconnect()
    s.until(lambda: s.retunes[-1:] == [DIAL])
    assert s.session.flow.dial == DIAL


def test_a_caller_that_follows_announces_q_and_opens_once_no_invitation_comes(tmp_path):
    s = Station(tmp_path, follow=True)
    s.heard(OE8RGL)
    s.do('/answer 1')
    connected(s)
    s.until(lambda: s.received == PROFILE.frame('<Q>'))
    s.until(lambda: s.received == PROFILE.frame('<Q>') + OPENING, ticks=400)


def test_service_letters_and_session_tags_read_as_the_manual_gives_them(tmp_path):
    s = linked(tmp_path)
    s.peer.send(PROFILE.frame('de NC3Z <S:VEBC>') + PROFILE.frame('<SP:3>')
                + PROFILE.frame('<CB:Net at 0100Z>') + PROFILE.frame('73 <DISC>'))
    s.until(lambda: s.lines('OE8RGL will disconnect once this is delivered'))
    assert s.lines('OE8RGL advertises: VMail with attachments, email gateway, BBS, cluster')
    assert s.lines('OE8RGL asked for PACTOR level 3; <SPJ> sent, keeping the current level')
    assert s.lines('OE8RGL asks its cluster to broadcast: Net at 0100Z')
    s.until(lambda: s.received.endswith(PROFILE.frame('<SPJ>')))


def test_an_away_tag_says_what_it_means(tmp_path):
    s = linked(tmp_path)
    s.peer.send(PROFILE.frame('<AWQ>'))
    s.until(lambda: s.lines('OE8RGL is away;'))
    assert s.lines('OE8RGL is away; its station answers automatically and is ready to QSY for a VMail')


def test_a_long_record_shows_its_progress_while_it_arrives(tmp_path):
    s = linked(tmp_path)
    record = PROFILE.frame('x' * 600)
    total = len(record) - len(b'603 ')
    s.peer.send(record[:100])
    s.until(lambda: s.session._receiving is not None)
    assert not s.lines('receiving from')
    s.now += vchat.RECEIVING_S
    s.peer.send(record[100:300])
    s.until(lambda: s.lines('receiving from'))
    assert s.lines('receiving from') == [f'receiving from OE8RGL: 296 of {total} bytes']
    s.peer.send(record[300:])
    s.until(lambda: s.lines('OE8RGL: xxx'))
    assert len(s.lines('receiving from')) == 1


def test_progress_is_per_record_of_one_link_and_names_no_unknown_peer(tmp_path):
    s = linked(tmp_path)
    session, event = s.session, vchat.Event
    session.handle(event('receiving', '10 600', generation=1))
    s.now += vchat.RECEIVING_S
    session.handle(event('receiving', '20 600', generation=2))
    assert not s.lines('receiving')
    session.handle(event('incomplete', '600 x'))
    s.now += vchat.RECEIVING_S
    session.handle(event('receiving', '30 600', generation=2))
    assert not s.lines('receiving')
    s.now += vchat.RECEIVING_S
    session.handle(event('receiving', '40 600', generation=2))
    assert s.lines('receiving') == ['receiving from OE8RGL: 40 of 600 bytes']
    session.peer = None
    s.now += vchat.RECEIVING_S
    session.handle(event('receiving', '50 600', generation=2))
    assert s.lines('receiving')[-1] == 'receiving: 50 of 600 bytes'


@pytest.mark.parametrize('how, variant', [
    ('/call OE8RGL', 'normal'), ('/answer 1', 'normal'),
    ('/call OE8RGL robust', 'robust'), ('/answer 1 robust', 'robust')])
def test_calls_on_the_calling_dial_are_normal_connects_unless_robust_is_named(tmp_path, how, variant):
    s = Station(tmp_path)
    s.heard(OE8RGL)
    s.do(how)
    connected(s)
    assert s.host.arq.connect_variant == s.peer._far.connect_variant == variant
    s.until(lambda: s.received == OPENING)


@pytest.mark.parametrize('how', ['/call OE8RGL', '/answer 1'])
def test_calls_off_the_calling_dial_are_ordinary(tmp_path, how):
    s = Station(tmp_path, channel=WORKING)
    s.heard(OE8RGL)
    s.do(how)
    connected(s)
    assert s.host.arq.connect_variant == s.peer._far.connect_variant == 'normal'
    s.until(lambda: s.received == OPENING)


NC3Z = sc.envelope(1, 'NC3Z', '0A', 'FM19')


def chatted(s, call='NC3Z'):
    """Linked, the opening sent, and a line behind it that an upgrade would carry."""
    connected(s, call)
    s.until(lambda: s.received == OPENING)
    s.do('more than PACTOR-1 is fast enough for ' * 4)
    for _ in range(400):
        s.session.tick()


def upgrades(s):
    return [line for line in s.host.log_lines if 'upgraded' in line]


def test_a_call_capped_at_p1_asks_no_upgrade_and_stays_in_pactor_1_then_the_next_call_goes_to_p3(tmp_path):
    s = Station(tmp_path, channel=WORKING)
    s.do('/call NC3Z p1')
    chatted(s)
    assert s.host.settings['MYLEVEL'] == '1' and s.host.p1_announcement_bits(3) == 0
    assert s.host.protocol is Protocol.PACTOR1 and not upgrades(s)
    s.do('/bye')
    s.until(lambda: s.link.idle and not s.link._busy())
    assert s.host.settings['MYLEVEL'] == '3'
    s.peer.received.clear()
    s.do('/call NC3Z')
    chatted(s)
    assert s.host.protocol is Protocol.PACTOR3 and upgrades(s)


def test_a_call_capped_at_p2_never_enters_p3(tmp_path):
    s = Station(tmp_path, channel=WORKING)
    s.do('/call NC3Z p2')
    chatted(s)
    assert s.host.settings['MYLEVEL'] == '2'
    assert s.host.protocol is not Protocol.PACTOR3
    assert not [line for line in s.host.log_lines if 'PACTOR-3' in line]


def test_a_type4_call_sets_the_ptc_entry_type_for_that_link_only(tmp_path):
    # Experiment knob for the NC3Z A/B; test_entry_type_knob_1212 keys the entry.
    s = Station(tmp_path, channel=WORKING)
    s.do('/call NC3Z type4')
    chatted(s)
    assert s.host.settings['ENTRYTYPE'] == '4' and s.host.settings['MYLEVEL'] == '3'
    s.do('/bye')
    s.until(lambda: s.link.idle and not s.link._busy())
    assert s.host.settings['ENTRYTYPE'] == '6'
    s.peer.received.clear()
    s.do('/call NC3Z')
    chatted(s)
    assert s.host.settings['ENTRYTYPE'] == '6'


def test_help_names_the_pactor_call_options(tmp_path):
    s = Station(tmp_path)
    for command in ('/help answer', '/help call'):
        s.do(command)
        assert s.lines('  On PACTOR, add p1, p2, p3 or p4')
        s.said.clear()


def test_answer_normal_on_the_calling_dial_sends_a_bare_connect(tmp_path):
    s = Station(tmp_path)
    s.heard(NC3Z)
    s.do('/answer 1 normal')
    connected(s, 'NC3Z')
    assert s.host.arq.last_connect == ('NC3Z', 'normal') and s.host.settings['MYLEVEL'] == '3'


@pytest.mark.parametrize('operator, variant', [('%', 'robust'), ('', 'normal')])
def test_robust_and_ordinary_callers_are_both_answered(tmp_path, operator, variant):
    s = Station(tmp_path)
    s.called_by('OE8RGL', operator)
    connected(s)
    assert s.host.arq.connect_variant == variant


def test_a_link_left_on_the_calling_dial_is_warned_then_closed_at_four_minutes(tmp_path):
    s = linked(tmp_path)
    start = s.now
    for at, said in ((179, 0), (180, 1), (209, 1), (210, 2)):
        s.now = start + at
        s.session.tick()
        assert len([line for line in s.said if 's left on the calling' in line]) == said
    assert [line for line in s.said if 's left on the calling' in line] == [
        '60 s left on the calling frequency; the link closes at 4 min unless the peer moves it; /bye ends it now',
        '30 s left on the calling frequency; the link closes at 4 min unless the peer moves it; /bye ends it now']
    s.now = start + 239
    s.session.tick()
    assert not s.lines('4 min on the calling frequency') and s.session.client.connected
    s.now = start + 240
    s.until(lambda: s.lines('4 min on the calling frequency; closing the CHAT link'))
    s.until(lambda: s.link.peer is None and s.session.steps is None)
    assert s.received.endswith(PROFILE.frame('73<DISC>'))


def test_a_link_that_moves_off_the_calling_dial_stops_the_clock(tmp_path):
    s = linked(tmp_path, follow=True)
    start = s.now
    s.peer.send(PROFILE.frame('<QSYD>'))
    s.until(lambda: s.session.flow.dial == DIAL - 2500)
    s.now = start + 600
    for _ in range(20):
        s.session.tick()
    assert s.session.client.connected
    assert not [line for line in s.said if 'on the calling frequency' in line and ('left' in line or 'closing' in line)]


def closing_lines(s):
    return [line for line in s.said if 'on the calling frequency; closing' in line]


def test_a_qsy_accepted_just_before_the_limit_completes(tmp_path):
    s = linked(tmp_path, follow=True)
    start = s.now
    s.now = start + 230
    s.session.tick()
    s.peer.send(PROFILE.frame('<QSYD>'))
    s.until(lambda: s.received.endswith(PROFILE.frame('<QSYR>')))
    s.now = start + 260
    s.until(lambda: s.received.endswith(PROFILE.frame('<TL>')))
    assert s.retunes == [DIAL - 2500] and s.session.flow.dial == DIAL - 2500
    s.now = start + 600
    for _ in range(20):
        s.session.tick()
    assert s.session.client.connected and not closing_lines(s)
    assert not s.received.endswith(PROFILE.frame('73<DISC>'))


def test_a_retune_in_progress_at_the_limit_is_not_cut(tmp_path):
    s = linked(tmp_path, follow=True)
    s.session.tick()
    start, released = s.session._calling_since, []
    def slow_retune(target, generation):
        while not released:
            yield
        s.retunes.append(target)
    s.session.flow.received_retune_steps = slow_retune
    s.now = start + 225
    s.peer.send(PROFILE.frame('<QSYD>'))
    s.until(lambda: s.received.endswith(PROFILE.frame('<QSYR>')))
    s.now = start + 236
    s.until(lambda: s.session.flow.qsy_phase == 'waiting for received DATA acknowledgement and physical unkey')
    s.now = start + 250
    for _ in range(20):
        s.session.tick()
    assert s.session.client.connected and not closing_lines(s) and s.session.flow.qsy_receiving
    released.append(True)
    s.until(lambda: s.received.endswith(PROFILE.frame('<TL>')))
    assert s.retunes == [DIAL - 2500] and s.session.flow.dial == DIAL - 2500
    assert not closing_lines(s)


def test_a_qsy_that_fails_resumes_the_clock_where_it_stopped(tmp_path):
    s = linked(tmp_path)
    s.session.tick()
    start = s.session._calling_since
    s.now = start + 100
    s.session.flow.qsy_phase = 'waiting for a peer QSY invitation'
    s.session.tick()
    s.now = start + 400
    s.session.tick()
    s.session.flow.qsy_phase = None
    s.session.tick()
    s.now = start + 400 + 139
    s.session.tick()
    assert s.session.client.connected and not closing_lines(s)
    s.now = start + 400 + 140
    s.until(lambda: closing_lines(s))


def test_the_vara_profile_sets_no_calling_limit():
    assert VaraWireProfile().calling_limit_s is None and PROFILE.calling_limit_s == 240


def test_a_literal_backslash_n_in_the_profile_is_a_line_break(tmp_path):
    s = Station(tmp_path, profile={'QTH': r'Kampen\nRIG: FT-991A\nPWR: 50W', 'LOC': 'JO22XN'})
    s.heard(OE8RGL)
    s.do('/answer 1')
    connected(s)
    record = b'<QTH:Kampen>\r\nRIG: FT-991A\r\nPWR: 50W\r\n<LOC:JO22XN>~#'
    s.until(lambda: s.received.endswith(record))
    assert s.received == PROFILE.frame('de N0CALL') + b'52 ' + record and len(record) == 52


def test_a_received_literal_backslash_n_reads_as_a_line_break(tmp_path):
    s = linked(tmp_path)
    s.peer.send(PROFILE.frame(r'<GPS:52°33.8 N>\nRIG: FTDX10'))
    s.until(lambda: s.lines('OE8RGL: '))
    assert s.said[-1] == 'OE8RGL: <GPS:52°33.8 N>\n        RIG: FTDX10'


def test_a_literal_backslash_n_in_other_text_is_kept(tmp_path):
    s = linked(tmp_path)
    s.peer.send(PROFILE.frame(r'the log is in C:\new'))
    s.until(lambda: s.lines('OE8RGL: '))
    assert s.said[-1] == r'OE8RGL: the log is in C:\new'


def test_a_profile_field_holding_the_record_terminator_is_refused(tmp_path):
    with pytest.raises(ValueError, match="cannot contain '~#'"):
        Station(tmp_path, profile={'QTH': 'Kampen ~# JO22'})


#: The research note's BBS exchange, two rows, in the VARA reply's shape.
PCHAT_LIST = '<BL:hello.txt|2025-01-01|5\nwx.txt|2026-12-01|812\n>'
CF_WARNING = 'Warning: still on the calling frequency'


def test_bbs_goes_out_on_the_calling_dial_with_one_warning_and_is_never_advertised(tmp_path):
    s = Station(tmp_path)
    s.called_by('OE8RGL')
    connected(s)
    s.peer.send(PROFILE.frame('de OE8RGL'))
    s.until(lambda: s.lines('OE8RGL: de OE8RGL'))
    assert s.session.on_calling_channel()
    s.do('/bbs list')
    s.until(lambda: s.received == b'7 <BLR>~#')
    s.peer.send(PROFILE.frame(PCHAT_LIST))
    s.until(lambda: s.lines('BBS directory from OE8RGL'))
    assert s.lines('BBS directory from OE8RGL') == ['BBS directory from OE8RGL: 2 files (sizes in bytes)']
    assert s.lines('    2  wx.txt  2026-12-01  812 bytes')
    s.until(lambda: s.session.steps is None)
    s.do('/bbs request 1')
    s.until(lambda: s.received.endswith(PROFILE.frame('<BG:hello.txt>')))
    assert s.said.count(CF_WARNING) == 1
    assert not s.session.service_ready('bbs', advertisement=True)
    assert s.session.service_ready('directory', reply=True)


@pytest.mark.parametrize('body', [b'<SMP>', b'<SMU>'])
def test_addressed_broadcast_saves_a_collection_notice(tmp_path, body):
    s = Station(tmp_path)
    s.heard(sc.envelope(3, 'NC3Z', 'N0CALL', base64.b64encode(body).decode()))
    s.do('/vmail pending')
    rows = s.session.mail_collection._load()
    assert len(rows) == 1
    assert rows[0]['source'] == 'NC3Z' and rows[0]['dial_hz'] == DIAL
    assert rows[0]['protocol'] == 'pactor' and rows[0]['profile'] == 'pchat'
    assert rows[0]['urgent'] == (body == b'<SMU>')
    assert any('NC3Z: mail notice' in line for line in s.said)
    assert not s.received and not s.peer.unproto


@pytest.mark.parametrize('command', ['/vmail send Test', '/email send a@example.org b@example.org Test'])
def test_operator_mail_on_pactor_warns_and_queues_a_terminated_record(tmp_path, command):
    s = Station(tmp_path, channel=WORKING)
    s.do('/call OE8RGL')
    connected(s)
    s.do(command)
    s.do('body')
    s.do('.')
    s.until(lambda: b'<SM>' in s.received)
    assert b'<MSG:body>' in s.received and b'~#' in s.received
    assert any('Warning:' in line and 'not set up for that service' in line for line in s.said)



def test_synthetic_operator_collection_receives_mail_on_a_working_pactor_link(tmp_path):
    s = Station(tmp_path, channel=WORKING)
    s.do('/call OE8RGL')
    connected(s)
    mail = PROFILE.frame('<SM><SBJ:waiting><MSG:body>')
    sequence = s.session.client.message_sequence
    s.peer.send(mail)
    s.until(lambda: s.session.client.message_sequence > sequence)
    assert not s.session.mailbox.entries()
    before = s.received
    s.do('/vmail collect OE8RGL')
    assert any('on this link' in line for line in s.said)
    sequence = s.session.client.message_sequence
    s.peer.send(mail)
    s.until(lambda: s.session.client.message_sequence > sequence)
    s.until(lambda: s.received == before + b'7 <SMR>~#')
    assert len(s.session.mailbox.entries()) == 1
    assert not s.session.service_ready('mail')
    assert not s.session.service_ready('mail', advertisement=True)


def test_clear_empties_our_queue_and_the_ptcs(tmp_path):
    station = Station(tmp_path)
    station.link.outbox += b'FS +\r'
    station.host.arq._queue(b'FS +\r')
    station.link.clear()
    assert not station.link.outbox and not station.host.arq._outbuf


def test_auto_off_leaves_a_pactor_call_unanswered_until_auto_on(tmp_path):
    s = Station(tmp_path)
    s.do('/auto off')
    s.session.tick()
    s.called_by('OE8RGL')
    for _ in range(40):
        s.session.tick()
    assert not s.link.connected and s.host.called_by is None
    s.peer._far.on_host_disconnect()
    s.do('/cq')
    s.until(lambda: len(s.peer.unproto) == 2)
    s.called_by('OE8RGL')
    connected(s)


@pytest.mark.parametrize('dial', [14_108_000, 14_104_250, 14_105_000])
def test_a_cq_is_answered_on_the_dial_the_radio_was_on_when_it_was_heard(tmp_path, dial):
    s = Station(tmp_path, channel=plan(replace(vara_channel(20), id='shared'), 'pactor'), follow=True)
    flow = s.session.flow
    flow.dial = dial
    s.heard(sc.envelope('2', 'N9ABC'))
    assert s.session.heard[0].observation.dial_hz == dial
    flow.dial = flow.calling_hz
    s.session.answer(1)
    s.until(lambda: flow.state is vchat.State.CONNECTING)
    assert flow.dial == dial and s.retunes[-1:] == ([] if dial == flow.calling_hz else [dial])


class EntryCall(Station):
    """A chat session with the PTC's reply slots driven one at a time."""
    def __init__(self, tmp_path, command='/vmail collect NC3Z'):
        from hfmodem.shrike import pactor1
        from hfmodem.shrike.station_runtime import _apply_level
        from hfmodem.tests.shrike.p3_arq_support import cs_event, grant
        from hfmodem.tests.shrike.test_p2_callee import Announcing

        super().__init__(tmp_path, follow=True)
        self.calls, self.clear = [], False
        self.link.station = self
        self.untaken_p3, self.granted_p2 = SimpleNamespace(holds=lambda call: False), None
        self.link.redial = lambda place: self.clear and place()
        self.session.host_bridge.sleep = lambda seconds: None
        self.peer = self.host.peer = Announcing()
        self.peer.attach(self.host)

        def call(own, peer):
            self.calls.append((peer, self.host.settings['MYLEVEL'], self.session.flow.dial))
            _apply_level(self.host, self.peer)
            self.host.arq.entry_watch, self.entry_watch = self.entry_watch, None

        self.peer.connect_burst = call
        self.do(command)
        self.reply(cs_event(pactor1.CS_SPEED))
        self.reply(grant())
        self.watch = self.host.arq.entry_watch

    def reply(self, event=None):
        if event is not None:
            self.host.on_rx_event(event)
        self.host.tick()
        self.now += 1.25
        self.session.tick()

    def grants(self, count):
        from hfmodem.tests.shrike.p3_arq_support import grant
        for _ in range(count):
            self.reply(grant())

    def refused(self):
        self.grants(12)
        assert len(self.peer.p3) == 12 and self.host.arq.said_goodbye
        self.watch.ready = True
        self.reply()
        assert self.calls == [('NC3Z', '3', DIAL)]


def test_twelve_entry_grants_keep_text_collection_and_planned_move(tmp_path):
    from hfmodem.shrike import arq, pactor1
    from hfmodem.tests.shrike.p3_arq_support import cs_event
    from hfmodem.tests.shrike.test_p2_callee import word

    s = EntryCall(tmp_path)
    generation = s.session.client.link_generation
    assert s.session._mail_collection_generation == generation
    assert s.session.flow.qsy_slot == 1
    s.do('café')
    s.link.write(bytes(range(256)) * 3)
    waiting = PROFILE.frame('café') + bytes(range(256)) * 3
    s.refused()
    for _ in range(4):
        s.reply()
    assert len(s.calls) == 1 and bytes(s.link.outbox) == waiting
    s.clear = True
    s.reply()
    assert s.calls == [('NC3Z', '3', DIAL), ('NC3Z', '2', DIAL)]
    s.reply(cs_event(pactor1.CS_SPEED))
    s.reply(word(pactor1.CS_6A9))
    s.reply(cs_event(arq.CS_ACK, Protocol.PACTOR2))
    assert s.host.protocol == Protocol.PACTOR2
    assert s.host.arq.payload_ledger.unconfirmed + s.link.outbox == waiting
    assert s.session.client.link_generation == s.session._mail_collection_generation == generation
    assert s.session.flow.qsy_slot == 1 and not s.retunes
    assert len(s.lines('NC3Z agreed to PACTOR-3')) == 1


def test_stop_during_the_listen_cancels_the_redial(tmp_path):
    s = EntryCall(tmp_path)
    s.refused()
    s.do('/stop')
    s.clear = True
    for _ in range(6):
        s.reply()
    assert len(s.calls) == 1 and s.link.idle and not s.session.client.connected


def test_failed_p2_call_has_no_third_attempt(tmp_path):
    s = EntryCall(tmp_path)
    s.refused()
    s.clear = True
    for _ in range(3):
        s.reply()
    assert len(s.calls) == 2
    s.host.arq.on_host_abort()
    for _ in range(6):
        s.reply()
    assert len(s.calls) == 2 and s.link.idle and not s.session.client.connected
    assert s.host.settings['MYLEVEL'] == '3'


@pytest.mark.parametrize('option', ['p3', 'p4', 'type4', 'robust'])
def test_explicit_entry_continues_with_one_suggestion(tmp_path, option):
    s = EntryCall(tmp_path, '/call NC3Z ' + option)
    s.grants(25)
    assert s.host.arq.entry_pending and len(s.calls) == 1
    assert len([line for line in s.said if '/call NC3Z p2' in line]) == 1


def test_entry_taken_after_eleven_repeats_keeps_p3(tmp_path):
    from hfmodem.shrike import arq
    from hfmodem.tests.shrike.p3_arq_support import cs_event

    s = EntryCall(tmp_path)
    s.grants(11)
    s.reply(cs_event(arq.CS_ACK, Protocol.PACTOR3))
    assert not s.host.arq.entry_pending and not s.watch.refused
    assert len(s.calls) == 1 and s.host.protocol == Protocol.PACTOR3


@pytest.mark.parametrize('gap', ['unread', 'partial', 'other'])
def test_entry_grants_must_be_consecutive(tmp_path, gap):
    from hfmodem.shrike import pactor1
    from hfmodem.tests.shrike.test_p2_callee import word

    s = EntryCall(tmp_path)
    s.grants(11)
    if gap == 'partial':
        s.host.note_entry_grant_repeat(12)
    s.reply(word(pactor1.CS_6A9) if gap == 'other' else None)
    s.host.arq.note_entry_window_truncated(False)
    s.grants(11)
    assert not s.watch.refused and s.host.arq.entry_pending


def test_lines_of_a_refused_entry_are_reported_when_nobody_answers_the_second_call(tmp_path):
    s = EntryCall(tmp_path, '/call NC3Z')
    s.grants(5)
    s.do('first line')
    s.reply()
    s.do('second line')
    s.grants(12)
    s.watch.ready = s.clear = True
    s.reply()
    s.do('third line')
    for _ in range(4):
        s.reply()
    assert {level for _, level, _ in s.calls[1:]} == {'2'}
    s.host.arq.on_host_abort()
    for _ in range(6):
        s.reply()
    assert s.session.client.undelivered == ['first line', 'second line', 'third line']
