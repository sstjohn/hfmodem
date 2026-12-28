# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One line for each burst on the air, and a status line that stays true."""
from types import SimpleNamespace

import pytest

from hfmodem.contact.air import Air, Readable, follow, status_line, vara_says
from hfmodem.contact.vchat import State, frame_message
from hfmodem.station.bursts import Bursts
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


def test_both_directions_in_the_order_they_were_on_the_air(desk):
    text = 'hello there'
    desk.air.event('tx', dict(text=text, status='queued'))
    size = len(frame_message(text))
    desk.heard(1, said='rx session-turn-idle-short from N1TEST')
    desk.sent(3, 2.5, 'data', over_id=1, payload_bytes=size)
    desk.tick(5.6)
    desk.tick(6.2)
    assert desk.said == ['08:00:01 < slot 1  N1TEST: idle, 1.3 s, +24 dB',
                         f'08:00:03 > slot 1  data {size} bytes, 2.5 s: {text}']
    assert [fields['what'] for kind, fields in desk.events if kind == 'burst'] == ['idle', 'data']


def test_a_repeat_says_which_try_it_is_and_keeps_its_size(desk):
    desk.sent(1, 2, 'data', over_id=4, payload_bytes=28)
    desk.sent(6, 2, 'data', over_id=4, retry=True)
    desk.contact['pending'] = 28
    desk.tick(9)
    assert desk.said[1] == '08:00:06 > slot 1  data 28 bytes, try 2, 2.0 s'
    assert 'sending 28 bytes, try 2' in desk.air.line()


def test_a_burst_that_was_not_read_has_its_line_and_the_third_a_notice(desk):
    for n in range(5):
        desk.heard(1 + 4 * n)
        desk.tick(4 + 4 * n)
    desk.settle()
    lines = [line for line in desk.said if 'not read' in line]
    assert lines[0] == '08:00:01 < slot 1  heard, 1.3 s, +24 dB, not read'
    assert desk.said.count('3 bursts in a row heard while linked with N1TEST, none read') == 1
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
    assert desk.said == ['08:00:01 < slot 1  heard, 1.3 s, +24 dB']


def test_a_burst_read_too_late_has_the_time_it_was_on_the_air(desk):
    desk.heard(10)
    desk.tick(11.4)
    desk.now = T0 + 12.5
    desk.air.event('answer_late', dict(frame='session-turn-idle-short', peer='N1TEST', late_ms=1200))
    desk.tick(13.1)
    assert desk.said == ['08:00:10 < slot 1  N1TEST: idle, 1.3 s, +24 dB; read 1.2 s late, not answered']


def test_routine_traffic_is_shown_once_and_then_counted(desk):
    for n in range(8):
        desk.heard(1 + 5 * n, said='rx session-turn-idle-short from N1TEST')
        desk.sent(3 + 5 * n, .5, 'session-idle-response')
        desk.tick(5 + 5 * n)
    assert [line[9:10] for line in desk.said[:2]] == ['<', '>'] and len(desk.said) == 3
    assert 'idle heard x' in desk.said[2] and 'idle sent x' in desk.said[2]


def test_a_short_run_is_shown_whole_and_in_order(desk):
    for n in range(2):
        desk.heard(1 + 5 * n, said='rx session-turn-idle-short from N1TEST')
        desk.sent(3 + 5 * n, .5, 'session-idle-response')
        desk.tick(5 + 5 * n)
    desk.heard(12, said='rx N1TEST\'s over at level 6')
    desk.tick(14)
    desk.settle()
    assert [line[:10] for line in desk.said] == [
        '08:00:01 <', '08:00:03 >', '08:00:06 <', '08:00:08 >', '08:00:12 <']


def test_received_text_stands_on_its_burst(desk):
    desk.heard(1, said='rx DATA over #3 (1.3 s) — answering')
    desk.now = T0 + 2.4
    desk.air.event('rx', dict(text='good morning'))
    desk.tick()
    desk.tick(3)
    assert desk.said == ['08:00:01 < slot 1  N1TEST: data, 1.3 s, +24 dB: good morning']


def test_the_status_line_through_a_contact(desk):
    desk.contact['turn'] = 'our turn'
    desk.air.event('link', dict(event='connected'))
    desk.put('key', 1, protocol='vara', about=dict(packet_kind='data', payload_bytes=9))
    desk.tick(1)
    assert desk.air.line() == 'N1TEST on 7104.250 | our turn | transmitting data | last heard 1 s ago'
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
    assert [(line[9], line.partition('  ')[2].removeprefix('N1TEST: ').split(',')[0]) for line in desk.said] == [
        ('<', 'data'), ('>', 'acknowledged'), ('>', 'asks for the turn'), ('<', 'gives the turn'),
        ('>', 'data 5 bytes'), ('<', 'acknowledged'), ('>', 'idle')]


@pytest.mark.parametrize('ours, theirs', [('session-turn-grant', 'asks for the turn'), ('session-turn-idle-short', 'idle')])
def test_a_burst_vara_answers_without_a_word_is_known_by_the_answer(desk, ours, theirs):
    # The modem keys before the meter has seen the end of the burst.
    desk.put('rise', 1)
    desk.put('key', 1.6, protocol='vara', about=dict(packet_kind=ours))
    desk.put('heard', 1, seconds=.5, db=20)
    desk.tick(1.7)
    desk.tick(4)
    assert desk.said == [f'08:00:01 < slot 1  N1TEST: {theirs}, 0.5 s, +20 dB']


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
    assert [line.partition('  ')[2] for line in desk.said] == [
        'data 40 bytes, 4.3 s', 'idle, 1.3 s', 'data 40 bytes, try 2, 2.8 s', 'N1TEST: acknowledged']


def test_an_answer_joined_to_data_is_one_line_though_we_key_before_it_is_measured():
    desk = Desk(protocol='ardop')
    desk.put('rise', 1)
    desk.put('read', 2.5, protocol='ardop', said='Burst.4 answer')
    desk.tick(4)
    desk.put('read', 5, protocol='ardop', said='Burst.16x2')
    desk.put('key', 5.1, protocol='ardop', about=dict(packet_kind='Burst.4 answer'))
    desk.tick(5.1)
    assert desk.air.line().endswith('| transmitting (acknowledged)')
    desk.put('heard', 1, seconds=4, db=20)
    desk.tick(5.3)
    desk.settle()
    assert desk.said == ['08:00:01 < slot 1  N1TEST: data, 4.0 s, +20 dB']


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
    assert f'> slot 1  {what}, ' in desk.said[0]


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
    assert len(desk.said) == 1 and '> slot 1  data 5 B (P3 SL1)' in desk.said[0]


def test_a_pactor_key_without_a_record_is_still_shown():
    desk = Desk(protocol='pactor')
    desk.put('unkey', 2, protocol='pactor', about={}, seconds=1., cut=False, unkeyed=None)
    desk.tick(2)
    desk.tick(3)
    assert desk.said == ['08:00:01 > slot 1  transmission, 1.0 s']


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


def test_an_ardop_call_names_both_stations_and_a_repeat_its_try():
    desk = Desk(protocol='ardop', linked=False, peer=None)
    desk.put('read', 1, protocol='ardop', said='ConReq500M', ok=True, bytes=12, caller='N1TEST', target='N2TEST')
    desk.tick(1)
    desk.tick(3)
    assert desk.said == ['08:00:01 < slot 1  N1TEST calls N2TEST']
    desk = Desk(protocol='ardop')
    for n in range(2):
        desk.sent(1 + 4 * n, 2, '4PSK.500.100.E', 'ardop', payload_bytes=64)
    desk.tick(8)
    assert [line.partition('  ')[2] for line in desk.said] == ['data 64 bytes, 2.0 s', 'data 64 bytes, try 2, 2.0 s']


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
    assert chat.session.status_line().endswith('| transmitting CQ')
    bursts.diagnostic('tx_end', dict(about, outcome='sent'))
    chat.session.tick(0)
    assert chat.session.status_line().endswith('| quiet | 3 s behind')
    assert any('> CF  CQ, ' in line for line in chat.said)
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


def test_a_sent_pactor_packet_shows_its_text_once():
    desk = pactor_desk()
    for at, record in ((2, packet(b'1k1abc\r')), (4, packet(b'31 good morning, ', 2)),
                       (6, packet(b'31 good morning, ', 2)), (8, packet(b'how do you copy~#', 3))):
        desk.tick(at)
        desk.air.pactor(record, str)
        desk.tick()
    desk.settle()
    assert [line.partition('  ')[2] for line in desk.said] == [
        'station call, 1.0 s: K1ABC', 'data 17 B (P1 200 Bd), 1.0 s: good morning,',
        'data 17 B (P1 200 Bd), try 2, 1.0 s', 'data 17 B (P1 200 Bd), 1.0 s: how do you copy']
    bursts = [fields for kind, fields in desk.events if kind == 'burst']
    assert [b['text'] for b in bursts] == ['1k1abc\r', '31 good morning, ', None, 'how do you copy~#']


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
    assert [line.partition('  ')[2] for line in desk.said] == [
        'data 17 B (P1 200 Bd), encrypted, 1.0 s: good morning,',
        'data 17 B (P1 200 Bd), encrypted, try 2, 1.0 s',
        'data 17 B (P1 200 Bd), encrypted, 1.0 s: how do you copy', 'idle, 1.0 s']
    bursts = [fields for kind, fields in desk.events if kind == 'burst']
    assert [b['encrypted'] for b in bursts] == [True, True, True, None]


def test_a_packet_that_missed_its_slot_leaves_its_text_for_the_one_that_goes_out():
    desk = pactor_desk()
    desk.air.pactor(packet(b'5 hi ~#', outcome='refused', reason='late'), str)
    desk.tick(3)
    desk.air.pactor(packet(b'5 hi ~#'), str)
    desk.settle()
    assert [line.partition('  ')[2] for line in desk.said] == [
        'data 7 B (P1 200 Bd), 1.0 s; not sent: too late for its slot', 'data 7 B (P1 200 Bd), 1.0 s: hi']


def test_received_pactor_text_reads_clean_and_is_kept_whole():
    desk = pactor_desk()
    for at, text in ((2, b'30 solid copy here, nice sign'), (4, b'al~#')):
        desk.put('rise', at - 1)
        desk.put('heard', at - 1, seconds=1., db=20)
        desk.tick(at)
        desk.air.pactor(dict(direction='rx', qrt=False, text=text, held=0, size=len(text)), str)
        desk.tick()
    desk.settle()
    assert [line.partition(': ')[2] for line in desk.said] == [
        'data 29 bytes, 1.0 s, +20 dB: solid copy here, nice sign', 'data 4 bytes, 1.0 s, +20 dB: al']
    assert [f['text'] for kind, f in desk.events if kind == 'burst'] == ['30 solid copy here, nice sign', 'al~#']


def test_an_unread_burst_when_an_answer_was_due_is_an_answer(desk):
    desk.sent(1, 1, 'data', over_id=1, payload_bytes=5)
    desk.heard(2.4, .5)
    desk.tick(3)
    desk.settle()
    assert desk.said[-1] == '08:00:02 < slot 1  answer, 0.5 s, +24 dB, not read'
    assert desk.air.line().endswith('+24 dB, answer not read')
    desk.heard(9, .5)
    desk.tick(9.6)
    desk.settle()
    assert desk.said[-1] == '08:00:09 < slot 1  heard, 0.5 s, +24 dB, not read'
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
    assert desk.said == ['08:00:01 > slot 1  Morse ID, 4.0 s']


def test_a_morse_id_names_the_station():
    desk = Desk(identity='N0CALL')
    desk.put('key', 1, protocol='ident', about={})
    desk.put('unkey', 5, protocol='ident', about={}, seconds=4., cut=False, unkeyed=True)
    desk.settle()
    assert desk.said == ['08:00:01 > slot 1  Morse ID N0CALL, 4.0 s']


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
    assert [line.partition('  ')[2] for line in desk.said] == ['unproto, 20 B, 6.0 s']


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
    assert [line.partition('  ')[2] for line in desk.said] == ['unproto, 2.0 s'] * 2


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
    assert [line.partition(': ')[2] for line in desk.said] == ['acknowledged, 0.1 s, +20 dB', 'idle, 1.0 s, +20 dB']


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
    assert desk.said[-1].endswith('data 20 B (P1 200 Bd), 1.0 s: K1ABC, de K1ABC')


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
    assert [line.partition('  ')[2] for line in desk.said] == ['station call, 1.0 s: K1ABC', 'station call, try 2, 1.0 s']


@pytest.mark.parametrize('cuts', [(b'27 good ', b'morning, ', b'how are you~#'),
                                  (b'27 good morning, how are ', b'you~#')])
def test_a_packet_cut_again_for_another_speed_is_read_from_where_it_began(cuts):
    desk = pactor_desk()
    desk.air.pactor(packet(b'27 good morning, how'), str)
    for count, text in enumerate(cuts, 1):
        desk.air.pactor(packet(text, count), str)
    desk.settle()
    shown = [line.rpartition(': ')[2] for line in desk.said]
    assert shown[0] == 'good morning, how'
    assert ' '.join(shown[1:]).split() == 'good morning, how are you'.split()
    assert ', try 2, ' in desk.said[1] and not any('try' in line for line in desk.said[2:])


def test_a_new_turn_that_counts_from_the_same_number_is_a_new_packet():
    desk = pactor_desk()
    for text in (b'5 hi ~#', b'6 yes ~#'):
        desk.air.pactor(packet(text, 1), str)
    desk.settle()
    assert [line.rpartition(': ')[2] for line in desk.said] == ['hi', 'yes'] and 'try' not in desk.said[1]


def test_a_packet_a_fade_cut_in_two_is_one_burst():
    desk = pactor_desk()
    desk.put('heard', 1, seconds=.4, db=12)
    desk.put('heard', 1.6, seconds=.38, db=9)
    desk.tick(2.1)
    desk.air.pactor(dict(direction='rx', qrt=False, text=b'5 hi ~#', held=0, size=7, read_to=2.05), str)
    desk.settle()
    assert [line.partition(': ')[2] for line in desk.said] == ['data 7 bytes, 1.0 s, +12 dB: hi']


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
    ours = [line for line in desk.said if 'data' in line and '> ' in line]
    assert len(ours) == 2 and ours[-1].endswith(('73', 'ok')) and 'try' not in ours[-1]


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
    assert [line.split('  ', 1)[1] for line in desk.said] == [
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
    assert 'transmitting 1 of 24.6 s' in desk.air.line()
    assert 'transmitting 12 of 24.6 s' in status_line(status, T0 + 23)
    assert '120 of 500 bytes confirmed, 24%, 96 bit/s, 32 s left, 40 bytes received' in desk.air.line()
    desk.put('unkey', 35.6, protocol=mode, about={}, seconds=24.6, cut=False, unkeyed=True)
    desk.tick(36)
    assert '24.6 s' not in desk.air.line()
    desk.contact.update(linked=False)
    desk.tick(37)
    assert 'bytes' not in desk.air.line()
