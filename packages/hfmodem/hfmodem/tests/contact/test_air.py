# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One line for each burst on the air, and a status line that stays true."""
from itertools import groupby
from types import SimpleNamespace

import pytest

from hfmodem.contact.air import Air, Readable, follow, status_line, vara_says
from hfmodem.contact.chat_channels import MODES
from hfmodem.contact.vchat import Event, State, frame_message
from hfmodem.station.bursts import Bursts, carrying
from hfmodem.tests.contact.test_vchat import Desk as Chat

T0 = 1_800_000_000.     # 08:00:00 UTC


class Desk:
    def __init__(self, **contact):
        self.now, self.verbose, self.queue = T0, True, []
        self.said, self.logged, self.events = [], [], []
        self.contact = dict(peer='N1TEST', linked=True, protocol='vara', place='slot 1', dial_hz=7104250,
                            head='N1TEST on 7104.250', reads=True, behind=0) | contact
        self.air = Air(SimpleNamespace(take=self.take, when=lambda sample: T0 + sample), clock=lambda: self.now,
                       say=self.said.append, log=self.logged.append, verbose=lambda: self.verbose,
                       emit=lambda kind, **fields: self.events.append((kind, fields)))

    def take(self):
        while self.queue:
            yield self.queue.pop(0)

    def tick(self, now=None):
        self.now = T0 + now if now is not None else self.now
        self.air.tick(lambda: self.contact)

    def settle(self):
        self.now += 2
        self.tick()

    def put(self, kind, at, **fields):
        self.queue.append((kind, T0 + at, fields))

    def sent(self, at, seconds, kind, protocol='vara', **about):
        about = dict(about, packet_kind=kind)
        self.put('key', at, protocol=protocol, about=about)
        self.put('unkey', at + seconds, protocol=protocol, about=about, seconds=seconds, cut=False, unkeyed=True)

    def heard(self, at, seconds=1.3, db=24, said=None):
        self.put('rise', at)
        self.put('heard', at, seconds=seconds, db=db)
        if said:
            self.put('read', at + seconds, protocol='vara', said=said)


@pytest.fixture
def desk():
    return Desk()


def unwrapped(line):
    assert all(len(part) <= 80 for part in line.splitlines())
    return line.replace('\n' + ' ' * 18, '')


def test_both_directions_in_the_order_they_were_on_the_air(desk):
    text = 'hello there'
    desk.air.event('tx', dict(text=text, status='queued'))
    desk.air.event('tx_record', dict(data=repr(frame_message(text))))
    size = len(frame_message(text))
    desk.heard(1, said='rx session-turn-idle-short from N1TEST')
    desk.sent(3, 2.5, 'data', over_id=1, payload_bytes=size)
    desk.tick(5.6)
    desk.tick(6.2)
    assert desk.said == ['HEARD    08:00:01 slot 1  N1TEST: idle, 1.3 s, +24 dB',
                         f'SENT     08:00:03 slot 1  data {size} bytes, 2.5 s: 11 {text}']
    assert [fields['what'] for kind, fields in desk.events if kind == 'burst'] == ['idle', 'data']


def test_a_repeat_says_which_try_it_is_and_keeps_its_size(desk):
    desk.sent(1, 2, 'data', over_id=4, payload_bytes=28)
    desk.sent(6, 2, 'data', over_id=4, retry=True)
    desk.contact['pending'] = 28
    desk.tick(9)
    assert desk.said[1] == 'SENT     08:00:06 slot 1  data 28 bytes, try 2, 2.0 s'
    assert '28 bytes waiting' in desk.air.line()


def test_a_burst_that_was_not_read_has_its_line_and_the_third_a_notice(desk):
    for n in range(5):
        desk.heard(1 + 4 * n)
        desk.tick(4 + 4 * n)
    desk.settle()
    lines = [line for line in desk.said if 'not read' in line]
    assert lines[0] == 'HEARD    08:00:01 slot 1  heard, 1.3 s, +24 dB, not read'
    assert desk.said.count('INFO     08:00:09 3 bursts in a row heard while linked with N1TEST, none read') == 1
    assert 'last heard' in desk.air.line() and 'not read' in desk.air.line()
    assert len([1 for kind, _ in desk.events if kind == 'burst']) == 5


def test_the_unread_notice_comes_with_verbose_off_and_the_lines_go_to_the_log():
    desk = Desk()
    desk.verbose = False
    for n in range(3):
        desk.heard(1 + 4 * n)
        desk.tick(4 + 4 * n)
    desk.settle()
    assert desk.said == ['3 bursts in a row heard while linked with N1TEST, none read']
    assert len(desk.logged) == 3


def test_a_mode_that_does_not_report_what_it_reads_is_not_said_to_have_missed_it():
    desk = Desk(reads=False, protocol='mercury')
    desk.heard(1)
    desk.tick(4)
    desk.settle()
    assert desk.said == ['HEARD    08:00:01 slot 1  heard, 1.3 s, +24 dB']


def test_a_burst_read_too_late_has_the_time_it_was_on_the_air(desk):
    desk.heard(10)
    desk.tick(11.4)
    desk.now = T0 + 12.5
    desk.air.event('answer_late', dict(frame='session-turn-idle-short', peer='N1TEST', late_ms=1200))
    desk.tick(13.1)
    assert desk.said == ['HEARD    08:00:10 slot 1  N1TEST: idle, 1.3 s, +24 dB; read 1.2 s late, not\n                   answered']


def test_routine_traffic_is_shown_once_and_then_counted(desk):
    for n in range(8):
        desk.heard(1 + 5 * n, said='rx session-turn-idle-short from N1TEST')
        desk.sent(3 + 5 * n, .5, 'session-idle-response')
        desk.tick(5 + 5 * n)
    assert [line.split()[0] for line in desk.said[:2]] == ['HEARD', 'SENT'] and len(desk.said) == 3
    assert 'idle heard x' in desk.said[2] and 'idle sent x' in desk.said[2]


def test_a_short_run_is_shown_whole_and_in_order(desk):
    for n in range(2):
        desk.heard(1 + 5 * n, said='rx session-turn-idle-short from N1TEST')
        desk.sent(3 + 5 * n, .5, 'session-idle-response')
        desk.tick(5 + 5 * n)
    desk.heard(12, said='rx N1TEST\'s over at level 6')
    desk.tick(14)
    desk.settle()
    assert [line[:17] for line in desk.said] == [
        'HEARD    08:00:01', 'SENT     08:00:03', 'HEARD    08:00:06', 'SENT     08:00:08', 'HEARD    08:00:12']


def test_received_text_stands_on_its_burst(desk):
    desk.heard(1, said='rx DATA over #3 (1.3 s) — answering')
    desk.now = T0 + 2.4
    desk.air.event('rx', dict(text='good morning'))
    desk.tick()
    desk.tick(3)
    assert desk.said == ['HEARD    08:00:01 slot 1  N1TEST: data, 1.3 s, +24 dB']
    assert desk.events[0][1]['text'] == 'good morning'


def test_the_status_line_through_a_contact(desk):
    desk.contact['turn'] = 'our turn'
    desk.air.event('link', dict(event='connected'))
    desk.put('key', 1, protocol='vara', about=dict(packet_kind='data', payload_bytes=9))
    desk.tick(1)
    assert desk.air.line() == 'N1TEST on 7104.250 | SENDING data 9 bytes | our turn | last heard 1 s ago'
    desk.put('unkey', 2, protocol='vara', about={}, seconds=1., cut=False, unkeyed=True)
    desk.heard(3, said='rx over-continue from N1TEST')
    desk.tick(5)
    assert desk.air.line().endswith('quiet | last heard 1 s ago +24 dB')
    desk.contact.update(until=T0 + 50, until_what='giving up in', behind=7.2)
    desk.tick(35)
    assert desk.air.line().endswith('nothing heard for 31 s | giving up in 15 s | 7 s behind')


def test_the_status_forgets_the_contact_when_the_link_drops(desk):
    desk.heard(1, said='rx over-continue from N1TEST')
    desk.tick(3)
    desk.air.event('link', dict(event='disconnected'))
    desk.contact = dict(head='listening on 7105.000')
    desk.tick(4)
    assert desk.air.line() == 'listening on 7105.000 | quiet'


def test_a_burst_whose_end_never_comes_is_not_received_for_ever(desk):
    desk.put('rise', 1)
    desk.tick(2)
    assert desk.air.status['air'] == 'receiving'
    desk.tick(60)
    assert desk.air.status['air'] == 'quiet'


def test_a_display_that_fails_says_so_once_and_the_contact_goes_on(desk):
    stopped = []
    desk.air.stopped = lambda: stopped.append(True)

    def gone():
        raise KeyError('vara')
    desk.air.tick(gone)
    desk.air.tick(gone)
    desk.air.event('link', dict(event='connected'))
    assert len(desk.said) == len(stopped) == 1 and desk.air.line() == ''


PACKET = dict(direction='rx', qrt=False, held=0, size=8, text=b'')
KEYED = dict(outcome='sent', label='SL1 pkt 5B', audio_start_sample=1.05, ptt_s=.9, reason=None)


def test_vara_control_bursts_say_what_they_were_for(desk):
    """The traffic of one delivery each way, as the modem reports it."""
    desk.heard(1, 4.1, said="rx N1TEST's over at level 6 (asked 6)")
    desk.sent(5.3, .5, 'session-control')
    desk.put('sent', 5.85, said='tx per-over response — 11-symbol control burst (the over is short)')
    desk.tick(6)
    desk.sent(7, .5, 'session-control')
    desk.put('sent', 7.55, said='1 block(s) queued — asking N1TEST for the turn we hold (2 polls)')
    desk.heard(7.7, 1.4)
    desk.put('read', 9.3, protocol='vara', said='turn granted (peer answered with session-drained-responder)')
    desk.sent(9.4, 4.2, 'data', over_id=1, payload_bytes=5)
    desk.tick(13.7)
    desk.heard(13.7, .5)
    desk.put('read', 14.3, protocol='vara', said='rx DATA acknowledged')
    desk.sent(14.4, .5, 'session-post-delivery-idle')
    desk.tick(15)
    desk.settle()
    assert [(line.split()[0], unwrapped(line)[18:].partition('  ')[2].removeprefix('N1TEST: ').split(',')[0]) for line in desk.said] == [
        ('HEARD', 'data'), ('SENT', 'acknowledged'), ('SENT', 'asks for the turn'), ('HEARD', 'gives the turn'),
        ('SENT', 'data 5 bytes'), ('HEARD', 'acknowledged'), ('SENT', 'idle')]


@pytest.mark.parametrize('ours, theirs', [('session-turn-grant', 'asks for the turn'), ('session-turn-idle-short', 'idle')])
def test_a_burst_vara_answers_without_a_word_is_known_by_the_answer(desk, ours, theirs):
    # The modem keys before the meter has seen the end of the burst.
    desk.put('rise', 1)
    desk.put('key', 1.6, protocol='vara', about=dict(packet_kind=ours))
    desk.put('heard', 1, seconds=.5, db=20)
    desk.tick(1.7)
    desk.tick(4)
    assert desk.said == [f'HEARD    08:00:01 slot 1  N1TEST: {theirs}, 0.5 s, +20 dB']


def test_an_answer_to_nothing_heard_names_nothing(desk):
    desk.put('key', 1.6, protocol='vara', about=dict(packet_kind='session-turn-idle-short'))
    desk.tick(1.7)
    desk.tick(5)
    assert desk.said == []


def test_ardop_burst_frames_have_their_names_and_tries():
    desk = Desk(protocol='ardop')
    desk.sent(1, 4.3, 'Burst.4 answer+16x2', 'ardop', payload_bytes=40, attempt=1)
    desk.sent(6, 1.3, 'Burst.4 poll', 'ardop')
    desk.sent(10, 2.8, 'Burst.16x2', 'ardop', payload_bytes=40, attempt=2)
    desk.put('read', 14, protocol='ardop', said='Burst.4 answer')
    desk.tick(14)
    desk.settle()
    assert [unwrapped(line)[18:].partition('  ')[2] for line in desk.said] == [
        'data 40 bytes, 4.3 s', 'idle, 1.3 s', 'data 40 bytes, try 2, 2.8 s', 'N1TEST: acknowledged']


def test_an_answer_joined_to_data_is_one_line_though_we_key_before_it_is_measured():
    desk = Desk(protocol='ardop')
    desk.put('rise', 1)
    desk.put('read', 2.5, protocol='ardop', said='Burst.4 answer')
    desk.tick(4)
    desk.put('read', 5, protocol='ardop', said='Burst.16x2')
    desk.put('key', 5.1, protocol='ardop', about=dict(packet_kind='Burst.4 answer'))
    desk.tick(5.1)
    assert desk.air.line().endswith('| SENDING acknowledgement')
    desk.put('heard', 1, seconds=4, db=20)
    desk.tick(5.3)
    desk.settle()
    assert desk.said == ['HEARD    08:00:01 slot 1  N1TEST: data, 4.0 s, +20 dB']


@pytest.mark.parametrize('label, what', [
    ('changeover request pkt 1, 0 B (P1 200 Bd)', 'idle'), ('data pkt 3, 0 B (P1 200 Bd)', 'idle'),
    ('data pkt 3, 20 B (P1 200 Bd)', 'data 20 B (P1 200 Bd)'),
    ('break-in pkt 0, 18 B (P1 200 Bd)', 'takes the turn, data 18 B (P1 200 Bd)'),
    ('changeover request pkt 0, 20 B (P1 200 Bd)', 'data 20 B (P1 200 Bd), gives the turn')])
def test_a_pactor_packet_is_named_by_what_it_carries(label, what):
    desk = Desk(protocol='pactor')
    desk.tick(1)
    desk.air.pactor(KEYED, lambda _: label)
    desk.tick(5)
    assert f'SENT     08:00:01 slot 1  {what}, ' in desk.said[0]


@pytest.mark.parametrize('record_first', [False, True])
def test_a_pactor_transmission_is_one_line_named_by_its_record(record_first):
    desk = Desk(protocol='pactor')
    desk.tick(1)
    unkeyed = lambda: desk.put('unkey', 1.95, protocol='pactor', about={}, seconds=.95, cut=False, unkeyed=None)
    if not record_first:
        unkeyed()
        desk.tick(2)
    desk.now = T0 + 2
    desk.air.pactor(KEYED, lambda label: 'data 5 B (P3 SL1)')
    if record_first:
        unkeyed()
    desk.tick(2.1)
    desk.tick(4)
    assert len(desk.said) == 1 and 'SENT     08:00:01 slot 1  data 5 B (P3 SL1)' in desk.said[0]


def test_a_pactor_key_without_a_record_is_still_shown():
    desk = Desk(protocol='pactor')
    desk.put('unkey', 2, protocol='pactor', about={}, seconds=1., cut=False, unkeyed=None)
    desk.tick(2)
    desk.tick(3)
    assert desk.said == ['SENT     08:00:01 slot 1  transmission, 1.0 s']


def test_pactor_control_words_and_packets():
    desk = Desk(protocol='pactor')
    for at, record in ((1, dict(direction='rx', word=0)), (3, dict(direction='rx', word=1)),
                       (5, dict(direction='rx', word=0)), (7, dict(PACKET, text=b'hi'))):
        seconds = .2 if 'word' in record else .9
        desk.heard(at, seconds)
        desk.tick(at + seconds + .1)
        desk.air.pactor(record, str)
        desk.tick(at + seconds + .8)
    assert [fields['what'] for kind, fields in desk.events if kind == 'burst'] == [
        'acknowledged', 'asks for a repeat', 'acknowledged', 'data']
    assert desk.said[-1].endswith(': hi')


@pytest.mark.parametrize('said, what', [
    ('disconnect-request — session closed', 'disconnect'),
    ('session-connected-ack-short on the receive stream — CONNECTED', 'confirms the link'),
    ('session-data-nak-short — N1TEST did not read our over', 'asks for a repeat'),
    ('control burst frame 0 from N1TEST — it has traffic, handing the turn over', 'asks for the turn'),
    ('session-idle-response from N1TEST across our turn-request — not its grant; asking again', 'idle'),
    ('session-turn-release-responder — N1TEST handed the channel over unasked', 'gives the turn'),
    ('CR matched MYCALL=N0CALL (30/32)', 'call'),
    ('something new from N1TEST — answering', 'control')])
def test_what_a_vara_reception_was(said, what):
    assert vara_says(said) == what


def test_only_ardop_interprets_a_conreq_as_an_ardop_call():
    from hfmodem.contact.air import signals
    assert signals('ardop').read('ConReq500', True, 'K1ABC', 'K2XYZ') == 'K1ABC calls K2XYZ'
    assert signals('sabir').read('ConReq500', True, 'K1ABC', 'K2XYZ') == 'ConReq500'


def test_an_ardop_call_names_both_stations_and_a_repeat_its_try():
    desk = Desk(protocol='ardop', linked=False, peer=None)
    desk.put('read', 1, protocol='ardop', said='ConReq500M', ok=True, bytes=12, caller='N1TEST', target='N2TEST')
    desk.tick(1)
    desk.tick(3)
    assert desk.said == ['HEARD    08:00:01 slot 1  N1TEST calls N2TEST']
    desk = Desk(protocol='ardop')
    for n in range(2):
        desk.sent(1 + 4 * n, 2, '4PSK.500.100.E', 'ardop', payload_bytes=64)
    desk.tick(8)
    assert [unwrapped(line)[18:].partition('  ')[2] for line in desk.said] == ['data 64 bytes, 2.0 s', 'data 64 bytes, try 2, 2.0 s']


def test_a_move_counts_down_only_the_moves_own_deadline(desk):
    desk.air.ends['vara'] = lambda: 58
    flow = SimpleNamespace(dial=7104250, qsy_phase='moving')
    session = SimpleNamespace(peer='N1TEST', steps=None, flow=flow, _operator_phase=lambda: ('exchange', '', ''),
                              client=SimpleNamespace(connected=True, buffer=0, ptt=False, call_until=None,
                                                     clock=lambda: 100))
    describe = lambda: desk.air.describe(session, 'vara', ((1, 7104250),), 7105000)
    assert describe()['until'] is None
    flow.qsy_until = 130
    assert (describe()['until'], describe()['until_what']) == (T0 + 30, 'follows within')
    flow.qsy_phase = None
    assert (describe()['until'], describe()['until_what']) == (T0 + 58, 'giving up in')


def test_a_meter_that_fails_ends_the_display_with_one_line(desk):
    desk.put('failed', 1, error='ValueError: bad block')
    desk.tick(1)
    desk.tick(2)
    assert desk.said == ['the burst display stopped: RuntimeError: ValueError: bad block']


def test_a_countdown_shows_only_what_is_left():
    status = dict(text=['calling N1TEST on 7105.000', 'try 2'], air='quiet', heard_at=None, heard_db=None,
                  heard_unread='', until=100, until_what='giving up in', behind=None)
    assert status_line(status, 60) == 'calling N1TEST on 7105.000 | try 2 | quiet | giving up in 40 s'
    assert status_line(status, 100) == 'calling N1TEST on 7105.000 | try 2 | quiet'


def test_a_chat_that_runs_one_protocol_shows_the_same_lines_and_status():
    chat, bursts = Chat(), Bursts()
    follow(chat.session, bursts, 'vara').vara(lambda: SimpleNamespace(hs=SimpleNamespace(turn='ours'), behind_s=3))
    chat.session.command('/verbose on')
    about = dict(packet_kind='CQ', identification=False)
    bursts.diagnostic('tx_start', about)
    chat.session.tick(0)
    assert chat.session.status_line().endswith('| SENDING CQ')
    bursts.diagnostic('tx_end', dict(about, outcome='sent'))
    chat.session.tick(0)
    assert chat.session.status_line().endswith('| quiet | 3 s behind')
    assert any(line.startswith('SENT ') and ' CF  CQ, ' in line for line in chat.said)
    chat.session.air.tick(lambda: 1 / 0)
    assert chat.session.status_line() == '' and not chat.session.operator.bursts


@pytest.mark.parametrize('size', [1, 3, 18, 100])
def test_pactor_text_reads_without_its_counts_and_ends_however_it_is_cut(size):
    sent = b'10 de K1ABC~#31 good morning, how do you copy~#4 5 ~~#'
    stream = Readable()
    read = [stream.feed(sent[at:at + size]) for at in range(0, len(sent), size)]
    assert ''.join(read).replace('\n', '') == 'de K1ABCgood morning, how do you copy5 ~'


def test_text_from_a_plain_terminal_is_left_as_it_is():
    assert [Readable().feed(text) for text in (b'hello 12 there\r', b'73de N1TEST', b'2nd try')] == [
        'hello 12 there', '73de N1TEST', '2nd try']


def packet(text, count=1, encrypted=False, **fields):
    return dict(outcome='sent', reason=None, ptt_s=1., label=f'data pkt {count}, {len(text)} B (P1 200 Bd)',
                carries=(text, count, 'PACTOR-1', encrypted)) | fields


def pactor_desk():
    desk = Desk(protocol='pactor', framed=True)
    desk.tick(1)
    return desk


def test_a_sent_pactor_packet_shows_the_bytes_on_each_try():
    desk = pactor_desk()
    for at, record in ((2, packet(b'1k1abc\r')), (4, packet(b'31 good morning, ', 2)),
                       (6, packet(b'31 good morning, ', 2)), (8, packet(b'how do you copy~#', 3))):
        desk.tick(at)
        desk.air.pactor(record, str)
        desk.tick()
    desk.settle()
    assert [unwrapped(line)[18:].partition('  ')[2] for line in desk.said] == [
        'station call, 1.0 s: K1ABC', 'data 17 B (P1 200 Bd), 1.0 s: 31 good morning, ',
        'data 17 B (P1 200 Bd), try 2, 1.0 s: 31 good morning, ', 'data 17 B (P1 200 Bd), 1.0 s: how do you copy~#']
    bursts = [fields for kind, fields in desk.events if kind == 'burst']
    assert [b['text'] for b in bursts] == ['1k1abc\r', '31 good morning, ', '31 good morning, ', 'how do you copy~#']


def test_an_encrypted_pactor_packet_shows_its_text_and_is_marked():
    desk = pactor_desk()
    first, second = b'31 good morning, ', b'how do you copy~#'
    whole = 'data pkt 1, 20 B (P1 200 Bd)'       # as a cipher takes it, with its fill
    for at, record in ((2, packet(first, encrypted=True, label=whole)), (4, packet(first, encrypted=True, label=whole)),
                       (6, packet(second, 2, encrypted=True)), (8, packet(b'', 3, label=whole))):
        desk.tick(at)
        desk.air.pactor(record, str)
        desk.tick()
    desk.settle()
    assert [unwrapped(line)[18:].partition('  ')[2] for line in desk.said] == [
        'data 17 B (P1 200 Bd), encrypted, 1.0 s: 31 good morning, ',
        'data 17 B (P1 200 Bd), encrypted, try 2, 1.0 s: 31 good morning, ',
        'data 17 B (P1 200 Bd), encrypted, 1.0 s: how do you copy~#', 'idle, 1.0 s']
    bursts = [fields for kind, fields in desk.events if kind == 'burst']
    assert [b['encrypted'] for b in bursts] == [True, True, True, None]


def test_a_packet_that_missed_its_slot_leaves_its_text_for_the_one_that_goes_out():
    desk = pactor_desk()
    desk.air.pactor(packet(b'5 hi ~#', outcome='refused', reason='late'), str)
    desk.tick(3)
    desk.air.pactor(packet(b'5 hi ~#'), str)
    desk.settle()
    assert [unwrapped(line)[18:].partition('  ')[2] for line in desk.said] == [
        'data 7 B (P1 200 Bd), 1.0 s; not sent: too late for its slot', 'data 7 B (P1 200 Bd), 1.0 s: 5 hi ~#']


def test_received_pactor_text_reads_clean_and_is_kept_whole():
    desk = pactor_desk()
    for at, text in ((2, b'30 solid copy here, nice sign'), (4, b'al~#')):
        desk.put('rise', at - 1)
        desk.put('heard', at - 1, seconds=1., db=20)
        desk.tick(at)
        desk.air.pactor(dict(direction='rx', qrt=False, text=text, held=0, size=len(text)), str)
        desk.tick()
    desk.settle()
    assert [unwrapped(line).partition(': ')[2] for line in desk.said] == [
        'data 29 bytes, 1.0 s, +20 dB: solid copy here, nice sign', 'data 4 bytes, 1.0 s, +20 dB: al']
    assert [f['text'] for kind, f in desk.events if kind == 'burst'] == ['30 solid copy here, nice sign', 'al~#']


def test_an_unread_burst_when_an_answer_was_due_is_an_answer(desk):
    desk.sent(1, 1, 'data', over_id=1, payload_bytes=5)
    desk.heard(2.4, .5)
    desk.tick(3)
    desk.settle()
    assert desk.said[-1] == 'HEARD    08:00:02 slot 1  answer, 0.5 s, +24 dB, not read'
    assert desk.air.line().endswith('+24 dB, answer not read')
    desk.heard(9, .5)
    desk.tick(9.6)
    desk.settle()
    assert desk.said[-1] == 'HEARD    08:00:09 slot 1  heard, 0.5 s, +24 dB, not read'
    assert desk.air.line().endswith('+24 dB, not read')


def test_the_status_drops_a_contact_in_the_tick_that_ends_it():
    chat = Chat()
    follow(chat.session, Bursts(), 'vara').vara(lambda: SimpleNamespace(hs=SimpleNamespace(turn='ours'), behind_s=0))
    chat.hear('CONNECTED N1TEST W9SSJ 500')
    assert '| our turn |' in chat.session.status_line()
    chat.hear('DISCONNECTED')
    assert any('N1TEST disconnected' in line for line in chat.said)
    assert chat.session.status_line().startswith('listening on ') and 'turn' not in chat.session.status_line()


def test_a_link_is_connected_once_and_its_move_is_a_line():
    chat = Chat()
    chat.hear('CONNECTED N1TEST W9SSJ 500')
    flow, before = chat.session.flow, len(chat.said)
    flow._state(State.CONNECTED)
    assert len(chat.said) == before
    slot, flow.dial = flow.channel_plan.slots[0]
    flow._state(State.CONNECTED)
    flow._state(State.CONNECTED)
    assert chat.said[before:] == [f'\amoved with N1TEST to slot {slot} ({flow.dial / 1e3:.3f} kHz)']


def test_the_protocols_of_one_console_say_once_that_they_monitor():
    one, other = Chat(), Chat()
    other.session.operator = one.session.operator
    for chat in (one, other):
        chat.said.clear()
        chat.session.receiving = lambda: ('vara', 'pactor')
    for chat in (one, other, one):
        chat.session.flow._state(State.MONITORING)
    line = 'monitoring 14105.000 kHz for VARA, PACTOR, auto-answer on'
    assert one.said == [line] and other.said == []
    other.session.peer = 'N1TEST'
    other.session.flow._state(State.CONNECTED)
    other.session.flow._state(State.MONITORING)
    assert other.said[-1] == line


def test_a_burst_keeps_the_frequency_it_was_keyed_on(desk):
    desk.put('key', 1, protocol='ident', about={})
    desk.tick(1)
    desk.contact['place'] = 'CF'
    desk.put('unkey', 5, protocol='ident', about={}, seconds=4., cut=False, unkeyed=True)
    desk.tick(5)
    desk.settle()
    assert desk.said == ['SENT     08:00:01 slot 1  Morse ID, 4.0 s']


def test_a_morse_id_names_the_station():
    desk = Desk(identity='N0CALL')
    desk.put('key', 1, protocol='ident', about={})
    desk.put('unkey', 5, protocol='ident', about={}, seconds=4., cut=False, unkeyed=True)
    desk.settle()
    assert desk.said == ['SENT     08:00:01 slot 1  Morse ID N0CALL, 4.0 s']


@pytest.mark.parametrize('record_first', [True, False])
def test_a_packet_shows_once_when_its_unkey_is_proven_late(record_first):
    desk = Desk(protocol='pactor', linked=False, peer=None)
    record = dict(label='P1 unproto 100Bd x2 20B', outcome='sent', audio_start_sample=1.04, ptt_s=5.95)
    desk.put('key', 1, protocol='pactor', about={})
    desk.tick(1)
    if record_first:
        desk.now = T0 + 7
        desk.air.pactor(record, lambda label: 'unproto, 20 B')
        desk.tick(7)
    desk.put('unkey', 8.5, protocol='pactor', about={}, seconds=5.95, cut=False, unkeyed=True)
    desk.tick(8.5)
    if not record_first:
        desk.air.pactor(record, lambda label: 'unproto, 20 B')
    desk.settle()
    assert [unwrapped(line)[18:].partition('  ')[2] for line in desk.said] == ['unproto, 20 B, 6.0 s']


def test_a_packet_and_its_key_are_matched_by_the_cards_own_count():
    desk = Desk(protocol='pactor', linked=False, peer=None)
    desk.tick()
    for n in range(2):
        desk.air.pactor(dict(label='P1 unproto', outcome='sent', audio_start_sample=1 + 20 * n, ptt_s=2.,
                             ptt_start_sample=96000 * (n + 1)), lambda label: 'unproto')
        desk.put('unkey', 9 + 20 * n, protocol='pactor', about={}, seconds=.02, cut=False, unkeyed=True,
                 key=96010 * (n + 1))
        desk.tick(10 + 20 * n)
        desk.settle()
    assert [unwrapped(line)[18:].partition('  ')[2] for line in desk.said] == ['unproto, 2.0 s'] * 2


def test_pactor_words_and_packets_go_with_bursts_of_their_length():
    desk = pactor_desk()
    word = dict(direction='rx', word=0)
    body = dict(direction='rx', qrt=False, text=b'', held=0, size=0)
    for at, seconds in ((1, .12), (1.3, .96)):
        desk.put('rise', at)
        desk.put('heard', at, seconds=seconds, db=20)
    desk.tick(2.5)
    # Behind the audio: both records come after both bursts.
    for read_to, record in ((1.2, word), (2.3, body)):
        desk.air.pactor(dict(record, read_to=read_to), str)
    desk.settle()
    assert [unwrapped(line).partition(': ')[2] for line in desk.said] == ['acknowledged, 0.1 s, +20 dB', 'idle, 1.0 s, +20 dB']


def test_a_packet_read_while_its_burst_still_ends_waits_for_it():
    desk = pactor_desk()
    desk.put('heard', 1, seconds=.12, db=20)
    desk.put('rise', 1.3)
    desk.tick(2.2)
    desk.air.pactor(dict(direction='rx', word=2), str)
    desk.air.pactor(dict(direction='rx', qrt=False, text=b'5 hi ~#', held=0, size=7), str)
    desk.put('heard', 1.3, seconds=.96, db=20)
    desk.tick(2.4)
    desk.settle()
    assert desk.said[-1].endswith('data 7 bytes, 1.0 s, +20 dB: hi')


def test_a_long_burst_after_the_contact_is_not_an_answer():
    desk = pactor_desk()
    desk.contact.update(linked=False, peer=None)
    desk.sent(1, 1, 'data', 'vara')
    desk.heard(2.5, 2.5)
    desk.tick(5)
    desk.settle()
    assert ' heard, 2.5 s' in desk.said[-1]


def test_a_call_and_the_text_behind_it_share_a_packet():
    desk = pactor_desk()
    desk.air.pactor(packet(b'1k1abc\r10 de K1ABC~#'), str)
    desk.settle()
    assert desk.said[-1].endswith('data 20 B (P1 200 Bd), 1.0 s: 1k1abc\\r10 de K1ABC~#')


def test_a_reading_goes_to_the_burst_that_ended_when_the_modem_had_read_it():
    desk = pactor_desk()
    for at in (1, 2.25, 3.5):
        desk.put('heard', at, seconds=.12, db=20)
    desk.tick(3.7)
    for read_to in (1.15, 3.65):
        desk.air.pactor(dict(direction='rx', word=0, read_to=read_to), str)
    desk.settle()
    assert [('not read' in line) for line in desk.said] == [False, True, False]


def test_a_station_call_sent_again_keeps_its_name():
    desk = pactor_desk()
    for _ in range(2):
        desk.air.pactor(packet(b'1k1abc\r'), str)
    desk.settle()
    assert [unwrapped(line)[18:].partition('  ')[2] for line in desk.said] == ['station call, 1.0 s: K1ABC', 'station call, try 2, 1.0 s: K1ABC']


@pytest.mark.parametrize('cuts', [(b'27 good ', b'morning, ', b'how are you~#'),
                                  (b'27 good morning, how are ', b'you~#')])
def test_a_packet_cut_again_for_another_speed_is_read_from_where_it_began(cuts):
    desk = pactor_desk()
    desk.air.pactor(packet(b'27 good morning, how'), str)
    for count, text in enumerate(cuts, 1):
        desk.air.pactor(packet(text, count), str)
    desk.settle()
    shown = [unwrapped(line).rpartition(': ')[2] for line in desk.said]
    assert shown[0] == '27 good morning, how'
    assert shown[1:] == [part.decode() for part in cuts]
    assert ', try 2, ' in desk.said[1] and not any('try' in line for line in desk.said[2:])


def test_a_new_turn_that_counts_from_the_same_number_is_a_new_packet():
    desk = pactor_desk()
    for text in (b'5 hi ~#', b'6 yes ~#'):
        desk.air.pactor(packet(text, 1), str)
    desk.settle()
    assert [unwrapped(line).rpartition(': ')[2] for line in desk.said] == ['5 hi ~#', '6 yes ~#'] and 'try' not in desk.said[1]


def test_a_packet_a_fade_cut_in_two_is_one_burst():
    desk = pactor_desk()
    desk.put('heard', 1, seconds=.4, db=12)
    desk.put('heard', 1.6, seconds=.38, db=9)
    desk.tick(2.1)
    desk.air.pactor(dict(direction='rx', qrt=False, text=b'5 hi ~#', held=0, size=7, read_to=2.05), str)
    desk.settle()
    assert [unwrapped(line).partition(': ')[2] for line in desk.said] == ['data 7 bytes, 1.0 s, +12 dB: hi']


def test_two_control_words_a_cycle_apart_stay_two_bursts():
    desk = pactor_desk()
    for at in (1, 2.25):
        desk.put('heard', at, seconds=.12, db=20)
    desk.tick(2.5)
    desk.settle()
    assert len(desk.said) == 2


def test_a_pactor_4_reading_goes_to_the_burst_it_began_in():
    desk = pactor_desk()
    for at in (1, 4.75):
        desk.put('heard', at, seconds=3.2, db=20)
    desk.tick(8)
    heard = SimpleNamespace(kind='word', word='BREAKIN', value=None, frame=None, weak=False, stream_sample=1.4, fs=48000)
    desk.air.pactor(dict(direction='rx', p4=heard, began=1.02, read_to=7.9), str)
    desk.settle()
    assert [('not read' in line) for line in desk.said] == [False, True]


def test_a_second_reading_of_the_same_packet_is_no_repeat():
    desk = pactor_desk()
    desk.put('heard', 1, seconds=.96, db=20)
    desk.tick(2)
    body = dict(direction='rx', qrt=False, held=0, size=7, read_to=2.)
    desk.air.pactor(dict(body, text=b'5 hi ~#'), str)
    desk.air.pactor(dict(body, text=b'', repeat=True), str)
    desk.settle()
    assert len(desk.said) == 1 and desk.said[0].endswith(': hi')


IDLES = [packet(b'', n, label=f'data pkt {n}, 0 B (P1 200 Bd)') for n in (2, 3, 0)]
THEIRS = dict(direction='rx', qrt=False, text=b'5 yes~#', held=0, seq=0, size=7)


@pytest.mark.parametrize('first, between, second', [
    (b'4 73~#', IDLES, b'4 73~#'), (b'4 73~#', IDLES, b'4 73~#4 ok~#'), (b'4 73~#', [THEIRS], b'4 73~#')],
    ids=['idle packets', 'idle packets, longer text', 'their turn'])
def test_the_same_words_said_again_later_are_a_new_packet(first, between, second):
    desk = pactor_desk()
    for record in (packet(first, 1), *between, packet(second, 1)):
        desk.air.pactor(record, str)
    desk.settle()
    ours = [line for line in desk.said if 'data' in line and line.startswith('SENT ')]
    assert len(ours) == 2 and ours[-1].endswith(second.decode()) and 'try' not in ours[-1]


@pytest.mark.parametrize('answer, size, note', [
    ('acknowledge (P1 CS1)', 7, '; our answer did not arrive'), ('repeat request (P1 CS2)', 7, ''),
    ('acknowledge (P1 CS1)', 5, ''), (None, 7, '')], ids=['acknowledged', 'asked again', 're-cut', 'unanswered'])
def test_a_repeat_blames_our_answer_only_when_it_acknowledged_that_packet(answer, size, note):
    desk = pactor_desk()
    desk.air.pactor(THEIRS, str)
    if answer:
        desk.air.pactor(dict(outcome='sent', label=answer, ptt_s=.16), str)
    desk.settle()
    desk.air.pactor(dict(THEIRS, text=b'', size=size, repeat=True), str)
    desk.settle()
    assert desk.said[-1].endswith('sent again' + note)


def test_noise_well_after_a_control_word_is_not_part_of_it():
    desk = pactor_desk()
    desk.put('heard', 1, seconds=.2, db=20)
    desk.put('heard', 1.9, seconds=.1, db=8)
    desk.tick(2.1)
    desk.air.pactor(dict(direction='rx', word=0, read_to=1.25), str)
    desk.settle()
    assert ['acknowledged, 0.2 s' in line for line in desk.said] == [True, False]


def test_channel_probes_are_named_both_ways():
    desk = Desk(linked=False, peer='', reads=False)
    desk.sent(0, 4.5, 'probe for N1TEST', protocol='sabir')
    desk.put('rise', 6)
    desk.put('heard', 6, seconds=4.4, db=12)
    desk.tick(11)
    desk.tick(12.8)
    assert len(desk.said) == 1
    desk.put('read', 10.5, protocol='sabir', said='probe answer from N1TEST')
    desk.tick(13)
    desk.settle()
    assert [line[18:].split('  ', 1)[1] for line in desk.said] == [
        'probe for N1TEST, 4.5 s', 'probe answer from N1TEST, 4.4 s, +12 dB']


@pytest.mark.parametrize('mode', ['aether', 'ion', 'mercury', 'data2g'])
def test_transfer_and_key_clock_on_the_status_row(mode):
    from hfmodem.core.progress import Transfer

    desk = Desk(protocol=mode)
    transfer = Transfer(received=40)
    transfer.buffer(500, T0)
    transfer.buffer(380, T0 + 10)
    desk.air.transfers[mode] = lambda: (transfer, 24.6)
    desk.put('key', 11, protocol=mode, about={})
    desk.tick(12)
    status = desk.air.status
    assert 'SENDING 1 of 24.6 s' in desk.air.line()
    assert 'SENDING 12 of 24.6 s' in status_line(status, T0 + 23)
    assert '120 of 500 bytes confirmed, 24%, 96 bit/s, 32 s left, 40 bytes received' in desk.air.line()
    desk.put('unkey', 35.6, protocol=mode, about={}, seconds=24.6, cut=False, unkeyed=True)
    desk.tick(36)
    assert '24.6 s' not in desk.air.line()
    desk.contact.update(linked=False)
    desk.tick(37)
    assert 'bytes' not in desk.air.line()


def test_chat_confirms_each_byte_once_and_keeps_monitor_names(desk):
    desk.heard(1, said='rx DATA acknowledged ack=47')
    desk.put('sent', 2.4, said='delivered 23 payload bytes to the host')
    desk.sent(3, .5, 'session-control')
    desk.put('sent', 3.6, said='tx per-over response — 11-symbol control burst over=1')
    desk.tick(4)
    desk.heard(5, said='rx DATA acknowledged ack=47')
    desk.tick(7)
    desk.settle()
    assert [f['what'] for kind, f in desk.events if kind == 'burst'] == ['acknowledged'] * 3
    assert 'acknowledged, 47 bytes, 47 so far' in desk.said[0]
    assert 'acknowledged, 23 bytes, 23 so far' in desk.said[1]
    assert 'acknowledged, 0 bytes, 47 so far' in desk.said[2]


@pytest.mark.parametrize('mode', ['packet', 'rpr', 'ion', 'aether', 'mercury', 'data2g', 'sabir'])
def test_station_receipts_in_both_directions(mode):
    desk = Desk(protocol=mode)
    desk.put('receipt', 1, protocol=mode, way='rx', text='answer ack=10+5')
    desk.put('receipt', 2, protocol=mode, way='tx', text='answer ack=44')
    desk.sent(2, .5, 'control', protocol=mode)
    desk.tick(3)
    desk.settle()
    assert any('acknowledged, 15 bytes, 10 in order, 5 held' in line for line in desk.said)
    assert any('acknowledged, 44 bytes, 44 so far' in line for line in desk.said)


def test_generated_vara_answer_and_its_summary_are_one_receipt(desk):
    desk.put('sent', 2.4, said='delivered 89 payload bytes to the host over=2')
    desk.sent(3, .5, 'session-over-response-short')
    desk.put('sent', 3.5, said='tx session-over-response-short keyed-by=N0CALL')
    desk.put('sent', 3.6, said='tx per-over response — generated 16-symbol session-over-response-short over=2')
    desk.tick(4)
    desk.settle()
    assert len(desk.said) == 1 and 'acknowledged, 89 bytes, 89 so far' in desk.said[0]


def test_chat_resized_burst_separates_new_bytes():
    desk = Desk(protocol='ardop')
    desk.sent(1, 4.3, 'Burst.2x11', 'ardop', payload_bytes=2068, attempt=1, recut=('smaller', 3128, 11, 0))
    desk.sent(7, 4.3, 'Burst.3x4', 'ardop', payload_bytes=1451, attempt=1, recut=('larger', 1060, 3, 391))
    desk.tick(12)
    first, second = (line.replace('\n' + ' ' * 18, '') for line in desk.said)
    assert '11 smaller parts, 2068 of the 3128 bytes missed' in first
    assert '3 larger parts, 1060 of the 1060 bytes missed, 391 new bytes' in second
    assert all(len(part) <= 80 for line in desk.said for part in line.splitlines())


def test_chat_burst_answers_follow_their_data():
    desk = Desk(protocol='ardop')
    desk.put('read', 1, protocol='ardop', said='Burst.16 answer ack=0+1173')
    desk.tick(1)
    desk.settle()
    desk.sent(3, 1., 'Burst.16 answer', 'ardop', receipt=' ack=391+0')
    desk.tick(5)
    desk.settle()
    assert 'acknowledged, 1173 bytes, 0 in order, 1173 held' in desk.said[0].replace('\n' + ' ' * 18, '')
    assert 'acknowledged, 391 bytes, 391 so far' in desk.said[1]


def test_packet_words_take_their_counts_from_the_ptc():
    desk = Desk(protocol='pactor')
    desk.air.pactor(dict(direction='rx', word=0), str)
    desk.air.pactor(dict(confirmed=45), str)
    desk.settle()
    desk.air.pactor(dict(outcome='sent', label='P2 CS1 ACK', received=32), lambda _: 'acknowledge (P2 CS1)')
    desk.settle()
    assert 'acknowledged, 45 bytes, 45 so far' in desk.said[0]
    assert 'acknowledged, 32 bytes, 32 so far' in desk.said[1]


def test_silence_counts_only_the_time_we_listen(desk):
    desk.air.event('link', dict(event='connected'))
    desk.heard(1, seconds=1)
    desk.tick(2)
    desk.tick(4)
    assert desk.air.quiet_s() == 2
    desk.sent(4, 3, 'data')
    desk.tick(9)
    assert desk.air.quiet_s() == 4
    desk.put('rise', 9)
    desk.tick(9.5)
    assert desk.air.quiet_s() == 0
    desk.put('heard', 9, seconds=1, db=12)
    desk.tick(10)
    desk.tick(14)
    assert desk.air.quiet_s() == 4


def test_a_pactor_word_is_a_reading_and_only_a_packet_is_the_peers_data(desk):
    assert desk.air.unread_s() == 0
    desk.air.event('link', dict(event='connected'))
    desk.tick(20)
    assert desk.air.unread_s() == 20
    desk.air._read(T0 + 19, 'pactor', 'acknowledged', packet=False)
    assert desk.air.unread_s() == 1 and not desk.air.data_within(5)
    desk.air._read(T0 + 20, 'pactor', 'data', packet=True)
    assert desk.air.data_within(5)
    desk.air.event('link', dict(event='disconnected'))
    assert desk.air.unread_s() == 0 and not desk.air.data_within(5)


def replay(peer, rows):
    """Replay the host records and both edges of the measured bursts, without the old display delay."""
    desk, session = Desk(peer=peer), Chat().session
    session.say, session.peer, session.verbose = desk.air.notice, peer, True
    session.operator.bursts = True
    session.emit = lambda kind, **fields: desk.air.event(kind, fields)
    actions = []
    for at, kind, *args in rows:
        if kind != 'burst':
            actions.append((at, kind, *args))
            continue
        way, what, seconds, db, count, ack = args
        receipt = f' ack={ack}' if ack is not None else ''
        if way == 'tx':
            about = dict(packet_kind=what, payload_bytes=count, receipt=receipt)
            actions.append((at, 'key', dict(protocol='vara', about=about)))
            actions.append((at + seconds, 'unkey', dict(protocol='vara', about=about, seconds=seconds,
                                                        cut=False, unkeyed=True)))
        else:
            actions.append((at, 'rise', {}))
            actions.append((at + seconds + .2, 'heard', dict(seconds=seconds, db=db), at))
            if what:
                actions.append((at + seconds, 'read', dict(protocol='vara', said=what + receipt)))
    shown = []
    for now, group in groupby(sorted(actions, key=lambda a: a[0]), key=lambda a: a[0]):
        desk.now = now
        for _, kind, *args in group:
            if kind == 'say':
                session.say(args[0])
            elif kind in ('tx', 'rx', 'tx_record'):
                session.handle(Event(dict(tx='sent', rx='message', tx_record='tx_record')[kind], args[0]))
            else:
                desk.queue.append((kind, args[1] if kind == 'heard' else now, args[0]))
        desk.air.refresh(lambda: desk.contact)
        shown.extend([now] * (len(desk.said) - len(shown)))
    desk.air.finish()
    assert not desk.air.failed
    return desk, shown


def test_invitation_arrival_and_split_opening():
    # Burst start, direction, reading, seconds, level, byte count and receipt.
    rows = [
        (1798615439.413, 'tx', '<QSYF>000007104250</QSYF>'),
        (1798615439.415, 'tx_record', "b'25 <QSYF>000007104250</QSYF>'"),
        (1798615441.91, 'burst', 'rx', 'idle', .77, 10, None, None),
        (1798615442.81, 'burst', 'tx', 'idle', 1.41, None, None, None),
        (1798615444.96, 'burst', 'rx', 'idle', .38, 9, None, None),
        (1798615446.46, 'burst', 'tx', 'idle', 1.41, None, None, None),
        (1798615448.60, 'burst', 'rx', 'idle', 1.28, 12, None, None),
        (1798615450.03, 'burst', 'tx', 'idle', 1.41, None, None, None),
        (1798615451.62, 'burst', 'rx', None, 1.37, 10, None, None),
        (1798615453.15, 'burst', 'tx', 'asks for the turn', 1.41, None, None, None),
        (1798615456.33, 'burst', 'tx', 'data', 5.48, None, 9, None),
        (1798615462.04, 'burst', 'rx', 'acknowledged', .34, 14, None, 9),
        (1798615462.58, 'burst', 'tx', 'data', 5.05, None, 19, None),
        (1798615467.82, 'burst', 'rx', 'acknowledged', .38, 10, None, 28),
        (1798615470.688, 'tx', '<TL>'),
        (1798615470.699, 'tx_record', "b'4 <TL>'"),
        (1798615482.16, 'burst', 'tx', 'data', 5.05, None, 6, None),
        (1798615487.39, 'burst', 'rx', 'acknowledged', .51, 15, None, 34),
        (1798615490.20, 'burst', 'rx', 'data', 3.88, 14, None, None),
        (1798615494.495, 'rx', '<QSYR>'),
        (1798615494.496, 'tx', 'de W9SSJ <R+04> <S:VB>'),
        (1798615494.496, 'tx', '<LOC:EN63bc>'),
        (1798615494.501, 'tx_record', "b'22 de W9SSJ <R+04> <S:VB>'"),
        (1798615494.501, 'tx_record', "b'12 <LOC:EN63bc>'"),
        (1798615511.04, 'burst', 'tx', 'data', 5.01, None, 34, None),
        (1798615518.27, 'burst', 'rx', 'acknowledged', 1.37, 11, None, 68),
        (1798615519.83, 'burst', 'tx', 'data', 5.05, None, 6, None),
        (1798615525.06, 'burst', 'rx', 'acknowledged', .51, 15, None, 74),
    ]
    desk, shown = replay('KB4WT', rows)
    assert [b['text'] for _, b in desk.events if b['direction'] == 'tx' and b['what'] == 'data'] == [
        '25 <QSYF>', '000007104250</QSYF>', '4 <TL>', '22 de W9SSJ <R+04> <S:VB>12 <LOC:E', 'N63bc>']
    lines = [unwrapped(line) for line in desk.said]
    assert 'TRAFFIC  07:24:04 to 07:24:12  idle heard x3, idle sent x2' in lines
    assert not any('not read' in line for line in lines)
    assert sum(line.startswith('QUEUED ') for line in lines) == 4
    assert sum('acknowledged move invitation' in line for line in lines) == 1
    assert any('07:25:11' in line and line.endswith('22 de W9SSJ <R+04> <S:VB>12 <LOC:E') for line in lines)
    assert [line.split()[1] for line in lines] == sorted(line.split()[1] for line in lines)
    assert shown[next(i for i, line in enumerate(lines) if '07:24:50' in line)] == 1798615494.495


def test_file_offer_precedes_save_and_close():
    rows = [
        (1798614054.59, 'burst', 'rx', 'data', 4.95, 17, None, None),
        (1798614059.83, 'burst', 'tx', 'acknowledged', .38, None, None, 177),
        (1798614060.48, 'burst', 'rx', 'data', 4.31, 14, None, None),
        (1798614065.267, 'say', 'receiving from KQ4QWH: 82 of 97 characters'),
        (1798614065.27, 'burst', 'tx', 'acknowledged', .38, None, None, 221),
        (1798614065.88, 'burst', 'rx', 'data', 4.91, 16, None, None),
        (1798614071.094, 'rx', '<SF:01 Welcome To KQ4QWHs BBS Gateway.txt.SafecomLink_gzip|1267|'
                               '31333A4955A0F0FC27699119C681BAA2>'),
        (1798614071.095, 'say', 'saved in captures (Offer filename does not match the selected file)'),
        (1798614071.096, 'say', 'closing: disconnecting'),
        (1798614071.11, 'burst', 'tx', 'acknowledged', .51, None, None, 236),
    ]
    desk, shown = replay('KQ4QWH', rows)
    lines = [unwrapped(line) for line in desk.said]
    assert [line.split()[0] for line in lines] == [
        'HEARD', 'SENT', 'HEARD', 'HEARD', 'SENT', 'HEARD', 'RECEIVED', 'INFO', 'PLAN', 'SENT']
    assert '07:01:05' in lines[5] and '4.9 s' in lines[5]
    assert shown[5] == shown[6] == 1798614071.094
    assert 'file offer  <SF:' in lines[6] and 'saved in' in lines[7] and 'closing' in lines[8]
    assert sum('<SF:' in line for line in lines) == 1


@pytest.mark.parametrize('mode', MODES)
def test_contact_order_and_bytes(mode):
    desk = Desk(protocol=mode)
    desk.tick()
    desk.air.event('link', dict(event='connected'))
    data = b'one two\rthree'
    desk.air.event('tx_record', dict(data=repr(data)))
    desk.put('rise', 1)
    desk.tick(1.5)
    desk.air.notice('a signal')
    desk.tick(1.7)
    assert not desk.said
    desk.put('heard', 1, seconds=.7, db=12)
    desk.tick(2)
    desk.air.notice('waiting')
    if mode == 'pactor':
        desk.tick(4)
        desk.air.pactor(packet(data[:5]), str)
        desk.tick(6)
        desk.air.pactor(packet(data[5:], 2), str)
    else:
        for at, piece in ((3, data[:5]), (5, data[5:])):
            about = carrying(piece)
            if mode == 'vara':
                del about['payload']
            desk.sent(at, 1, about.pop('packet_kind'), mode, **about)
    desk.tick(7)
    desk.air.finish()
    assert not desk.air.failed
    lines = [unwrapped(line) for line in desk.said]
    assert [line.split()[0] for line in lines] == ['HEARD', 'INFO', 'INFO', 'SENT', 'SENT']
    assert [line.split()[1] for line in lines] == ['08:00:01', '08:00:01', '08:00:02', '08:00:03', '08:00:05']
    assert [b['text'].encode() for _, b in desk.events if b['direction'] == 'tx'] == [data[:5], data[5:]]
    assert lines[-2].endswith('one t') and lines[-1].endswith(r'wo\rthree')


def test_retry_recut_and_held_bytes_do_not_claim_delivery(desk):
    desk.air.event('tx_record', dict(data="b'6 abcdef'"))
    desk.sent(1, 1, 'data', payload_bytes=5, over_id=1, payload_start=0)
    desk.sent(3, 1, 'data', payload_bytes=3, over_id=1, payload_start=0, retry=True)
    desk.heard(5, .5, said='rx DATA acknowledged ack=3+5')
    desk.sent(6, 1, 'data', payload_bytes=5, over_id=2, payload_start=3)
    desk.heard(8, .5, said='rx DATA acknowledged ack=8')
    desk.tick(9)
    desk.settle()
    assert [b['text'] for _, b in desk.events if b['direction'] == 'tx'] == ['6 abc', '6 a', 'bcdef']
    assert 'try 2' in desk.said[1]
    assert [i for i, line in enumerate(desk.said) if 'acknowledged message' in line] == [4]


def test_command_reply_is_immediate_unless_earlier_traffic_is_pending(desk):
    chat = Chat()
    air = follow(chat.session, desk.air.bursts, 'vara')
    air.clock = lambda: desk.now
    chat.session.command('/verbose on')
    assert chat.said[-1].endswith('verbose on: every transmission sent and heard')
    chat.said.clear()
    desk.now = T0 + 2
    desk.put('rise', 1)
    chat.session.command('/verbose invalid')
    assert not chat.said
    desk.put('heard', 1, seconds=1, db=12)
    chat.session.tick(0)
    desk.now += 2
    chat.session.tick(0)
    assert [line.split()[0] for line in chat.said] == ['HEARD', 'INFO']
    assert chat.said[-1].endswith('usage: /verbose [on|off]')


def test_notice_waits_for_an_open_signal_but_has_a_deadline(desk):
    desk.put('rise', 1)
    desk.tick(1.5)
    desk.air.notice('closing: disconnecting')
    desk.tick(2)
    assert not desk.said
    desk.tick(4.5)
    assert desk.said == ['PLAN     08:00:01 closing the link']
    desk.put('heard', 1, seconds=4, db=12)
    desk.tick(5.2)
    desk.settle()
    assert desk.said[1].startswith('HEARD    08:00:07 report for 08:00:01')


def test_held_traffic_comes_before_a_notice_even_when_verbose_ends(desk):
    for at in (1, 3, 5, 7, 9, 11):
        desk.sent(at, 1, 'idle')
    desk.tick(12)
    desk.verbose = False
    desk.air.notice('verbose off')
    desk.tick(13)
    assert desk.said[1:] == ['TRAFFIC  08:00:03 to 08:00:12  idle sent x5', 'verbose off']
    assert len(desk.logged) == 5
    desk.heard(14, seconds=1)
    desk.tick(15)
    desk.air.notice('connected')
    desk.tick(15.1)
    assert desk.said[-1] == 'verbose off'
    desk.settle()
    assert desk.said[-1] == 'connected' and len(desk.logged) == 6


def test_full_screen_gets_the_same_scroll_and_one_structured_record(desk):
    from hfmodem.contact import chat_state
    from hfmodem.contact.chat_session import SessionAdapter

    chat = Chat()
    chat.hear('CONNECTED W9SSJ N0XYZ 500')
    session = chat.session
    session.verbose = True
    air = follow(session, desk.air.bursts, 'vara')
    air.clock = lambda: desk.now
    adapter = SessionAdapter(session)
    events = []
    adapter.on_event = lambda payload, *_: events.append(payload)
    desk.now = T0 + 2
    desk.put('read', 2, protocol='vara', said='data')
    air.tick(lambda: desk.contact)
    session.handle(Event('message', 'hello'))
    session.say('saved')
    air.refresh(lambda: desk.contact)
    adapter._flush()
    records = [event for event in events if isinstance(event, chat_state.TextRecord)]
    assert [(event.source, event.text) for event in records] == [('scroll', 'hello')]
    notices = [event.text for event in events if isinstance(event, chat_state.Notice)]
    assert notices == chat.said[-3:]
    assert [line.split()[0] for line in notices] == ['HEARD', 'RECEIVED', 'INFO']


def test_selective_repeat_uses_the_transmitted_segments(desk):
    desk.air.event('tx_record', dict(data="b'old bytes'"))
    desk.sent(1, 1, 'data', 'ardop', payload_bytes=6, payload=b'abcxyz', recut=('smaller', 8, 2, 2))
    desk.sent(3, 1, 'data', 'ion', payload_bytes=6, payload=b'xyzabc')
    desk.tick(4)
    assert [event['text'] for _, event in desk.events] == ['abcxyz', 'xyzabc']
    assert [unwrapped(line).split(': ')[-1] for line in desk.said] == ['abcxyz', 'xyzabc']


def test_live_vara_reports_the_original_piece_on_every_attempt():
    from hfmodem.kestrel.host.station_runtime import StationTransport
    from hfmodem.kestrel.vara import vara_arq
    from hfmodem.tests.kestrel.test_data_over_gate import _connected

    hs, io = _connected(bw='500')
    station = SimpleNamespace(hs=hs)
    reports = []

    def report(**details):
        StationTransport.tx_metadata(station, **details)
        reports.append(station._metadata)

    io.tx_metadata = report
    hs.turn = vara_arq._TURN_OURS
    raw = b'25 <QSYF>000007104250</QSYF>'
    hs.send(raw)
    hs._retry_data_over(peer_asked=True)
    expected = b''.join(hs._tx_payload(body) for body in hs._over_bodies(hs._tx_pending[0]))
    data = [about for about in reports if about['packet_kind'] == 'data']
    assert [about['retry'] for about in data] == [False, True]
    assert expected and raw.startswith(expected)
    assert [about['payload'] for about in data] == [expected, expected]


def test_status_names_the_record_and_a_discard_never_carries_over(desk):
    desk.air.event('tx_record', dict(data="b'4 <TL>'"))
    desk.air.event('tx', dict(status='discarded', bytes=6))
    desk.air.event('tx_record', dict(data="b'4 test'"))
    desk.sent(1, 1, 'data', payload_bytes=6, payload_start=6)
    desk.heard(3, .5, said='rx DATA acknowledged ack=6')
    desk.tick(4)
    desk.settle()
    assert desk.said[0].endswith(': 4 test')
    assert 'acknowledged message' in desk.said[1]
    desk.air.event('tx_record', dict(data="b'25 <QSYF>000007104250</QSYF>'"))
    desk.contact['pending'] = 28
    desk.put('key', 7, protocol='vara', about=dict(packet_kind='data', payload_bytes=9))
    desk.tick(7)
    assert 'SENDING move invitation 9 bytes | 28 bytes waiting' in desk.air.line()[:80]


def test_the_control_report_names_the_answer_it_followed(desk):
    desk.heard(1, 1.37, db=10)
    desk.put('key', 2.5, protocol='vara', about=dict(packet_kind='session-control'))
    desk.tick(2.6)
    desk.put('unkey', 3.9, protocol='vara', about=dict(packet_kind='session-control'),
             seconds=1.4, cut=False, unkeyed=True)
    desk.put('sent', 3.91, said='1 block(s) queued — asking N1TEST for the turn')
    desk.tick(4)
    assert desk.said == ['HEARD    08:00:01 slot 1  N1TEST: idle, 1.4 s, +10 dB',
                         'SENT     08:00:02 slot 1  asks for the turn, 1.4 s']


def test_text_beats_the_meter_and_the_log_keeps_the_measurement(desk):
    from hfmodem.core.session_transcript import Said

    desk.put('rise', 1)
    desk.put('read', 4.1, protocol='vara', said='data')
    desk.tick(4.1)
    desk.air.event('rx', dict(text='right now'))
    desk.air.notice(Said('N1TEST: ', 'right now'))
    desk.air.refresh(lambda: desk.contact)
    assert desk.said == ['HEARD    08:00:01 slot 1  data', 'RECEIVED 08:00:04 N1TEST: right now']
    desk.put('heard', 1, seconds=3.2, db=14)
    desk.tick(4.4)
    desk.settle()
    assert len(desk.said) == 2
    assert len(desk.events) == 1 and desk.events[0][1]['text'] == 'right now'
    assert desk.logged == ['08:00:01 < slot 1  N1TEST: data, 3.2 s, +14 dB: right now']
