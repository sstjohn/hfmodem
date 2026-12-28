# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One conversation with any station: every carrier with every dialect, and what a peer can take."""
import pytest

from hfmodem.contact.peer import DIALECTS, Book, Peer, counted
from hfmodem.contact.vchat import PROMPT_QUIET_S, RECORD_QUIET_S, REPORT_S
from hfmodem.contact.wire_profile import ArdopWireProfile, PchatWireProfile, VaraWireProfile
from hfmodem.station.listener_chat import PROFILES
from hfmodem.tests.bbs.test_multimode_chat import Chat
from hfmodem.tests.contact.test_vchat import Host

CARRIERS = {one.protocol: one for one in (VaraWireProfile(), PchatWireProfile(), ArdopWireProfile())}
OFF_CALLING = 14_103_200


def desk(tmp_path, carrier='vara', dial=OFF_CALLING):
    host = Host(replies={'VERSION': ['VERSION fake'], 'DISCONNECT': ['OK', 'DISCONNECTED']})
    host.client.initialize('W9SSJ')
    profile = CARRIERS[carrier] if carrier in CARRIERS else PROFILES[carrier]()
    chat = Chat(host, profile, None, tmp_path)
    chat.session.peers = Book(tmp_path / 'stations.json')
    chat.session.talking = True
    host.client.reports_snr = False
    if dial is not None:
        chat.flow.dial = dial
    return chat


def call(chat, **options):
    chat.session.call('K9ABC', auto_qsy=False, **options)
    chat.drive(lambda: any(one.startswith('CONNECT ') for one in chat.sent))
    chat.hear('CONNECTED W9SSJ K9ABC 500')
    chat.drive()
    assert chat.host.client.connected
    chat.said.clear()


def incoming(chat):
    chat.hear('CONNECTED K9ABC W9SSJ 500')
    chat.said.clear()


def arrive(chat, *chunks):
    for data in chunks:
        chat.host.data.incoming.append(data)
        chat.tick()
    chat.drive()


def wire(chat):
    return b''.join(chat.host.data.sent)


#: What each kind of station sends first, what the operator reads of it, and what a typed "hello" becomes.
SHOWS = {
    'plain': (lambda profile: b'not much, how are things\r\n', 'K9ABC: not much, how are things',
              lambda profile: b'hello\r\n'),
    'terminal': (lambda profile: b'[BPQ-6.0.26-IHJM$]\r12 new messages <VRP>\rde K9ABC> ', 'de K9ABC>',
                 lambda profile: b'hello\r'),
    'chat': (lambda profile: profile.frame('de K9ABC <R+05>'), 'K9ABC: de K9ABC <R+05>',
             lambda profile: profile.frame('hello' + profile.line_end)),
}


@pytest.mark.parametrize('how', [call, incoming])
@pytest.mark.parametrize('dialect', DIALECTS)
@pytest.mark.parametrize('carrier', CARRIERS)
def test_every_carrier_talks_to_every_dialect(tmp_path, carrier, dialect, how):
    chat, profile = desk(tmp_path, carrier), CARRIERS[carrier]
    first, read, typed = SHOWS[dialect]
    how(chat)
    assert not wire(chat), 'nothing goes to a station nobody knows until someone types'
    # One byte at a time is the hardest cut a modem can deliver.
    arrive(chat, *(bytes([b]) for b in first(profile)))
    assert read in chat.said and f'K9ABC: {DIALECTS[dialect].spoken}' in chat.said
    opened = wire(chat)
    assert bool(opened) == (dialect == 'chat' and how is call), 'only a chat program we called gets an opening'
    chat.do('hello')
    assert wire(chat)[len(opened):] == typed(profile)
    assert not chat.kinds('peer_protocol_error')
    assert Book(tmp_path / 'stations.json').get('K9ABC').dialect == dialect


@pytest.mark.parametrize('dialect, goodbye', [
    ('plain', b'73 de W9SSJ\r\n'), ('terminal', b''), ('chat', b'8 73<DISC>')])
def test_goodbye_suits_the_peer(tmp_path, dialect, goodbye):
    chat = desk(tmp_path)
    call(chat, dialect=dialect)
    before = len(wire(chat))
    chat.do('/bye')
    assert wire(chat)[before:] == goodbye
    assert 'DISCONNECT' in chat.sent and not chat.host.client.connected


def test_text_says_nothing_of_whether_a_station_answers_probes(tmp_path):
    chat = desk(tmp_path)
    incoming(chat)
    arrive(chat, b'calling you back by ARDOP on 7110.000 kHz de K9ABC (hfmodem 0.9.1)\r\n')
    assert not chat.session.peers.get('K9ABC').probes


def test_a_station_that_never_shows_itself_gets_plain_text(tmp_path):
    chat = desk(tmp_path)
    call(chat)
    chat.do("hey what’s up")
    assert wire(chat) == b"hey what's up\r\n"


def test_the_next_contact_starts_with_what_the_last_one_showed(tmp_path):
    chat = desk(tmp_path)
    call(chat)
    arrive(chat, b'14 de K9ABC <R+1>')
    again = desk(tmp_path)
    call(again)
    assert b'de W9SSJ' in wire(again), 'a chat program gets its opening at once'
    way, = again.session.peers.get('K9ABC').ways
    assert (way['mode'], way['bandwidth_hz'], way['dial_hz']) == ('vara', 500, OFF_CALLING)


def test_a_chat_calling_frequency_means_a_chat_program_unless_the_station_is_known(tmp_path):
    chat = desk(tmp_path, dial=None)
    incoming(chat)
    assert b'<Q>' in wire(chat)
    plain = desk(tmp_path / 'other', dial=None)
    plain.session.peers.keep(Peer('K9ABC', 'plain'))
    incoming(plain)
    assert not wire(plain)


def test_the_operator_may_name_the_dialect_during_a_contact(tmp_path):
    chat = desk(tmp_path)
    call(chat)
    chat.do('/as chat')
    chat.tick()
    chat.drive()
    chat.do('hello')
    assert wire(chat).endswith(b'6 hello\n') and b'de W9SSJ' in wire(chat)
    chat.do('/as plain')
    chat.do('hello')
    assert wire(chat).endswith(b'hello\r\n')


def test_a_prompt_with_no_line_end_shows_and_enter_answers_it(tmp_path):
    chat = desk(tmp_path)
    call(chat, dialect='terminal')
    arrive(chat, b'Press Enter to go on')
    assert 'Press Enter to go on' not in chat.said
    chat.host.now += PROMPT_QUIET_S
    chat.tick()
    assert 'Press Enter to go on' in chat.said
    chat.do('')
    chat.do('/ex')
    assert wire(chat) == b'\r/ex\r'


def test_a_line_that_only_looks_counted_is_shown_and_a_last_line_is_not_lost(tmp_path):
    chat = desk(tmp_path)
    call(chat)
    arrive(chat, b'100 watts here')
    assert not chat.said
    chat.host.now += RECORD_QUIET_S
    chat.tick()
    assert 'K9ABC: 100 watts here' in chat.said
    arrive(chat, b'gotta go')
    chat.hear('DISCONNECTED')
    assert 'K9ABC: gotta go' in chat.said


def test_what_a_peer_cannot_read_is_respelled_and_only_loss_is_said(tmp_path):
    chat = desk(tmp_path)
    call(chat)
    chat.do('“hi” — ok')
    assert wire(chat) == b'"hi" - ok\r\n' and not chat.said
    chat.do('café')
    assert wire(chat).endswith(b'cafe\r\n') and chat.said == ['sent without accents']
    chat.said.clear()
    chat.do('ok 😀')
    assert chat.said == ['sent without 😀: it may not show there']
    arrive(chat, 'très bien\r\n'.encode())
    chat.do('café')
    assert wire(chat).endswith('café\r\n'.encode())


def test_a_long_line_is_cut_at_words_and_loses_none():
    text = ' '.join(['word'] * 60)
    lines, lost = Peer().fit(text)
    assert max(map(len, lines)) <= 72 and ' '.join(lines) == text and not lost
    assert Peer().fit('x' * 100)[0] == ['x' * 72, 'x' * 28]


@pytest.mark.parametrize('data, verdict', [
    (b'5 <Q>~#', 2), (b'3 <Q>', 2), (b'6 hello\n', 1), (b'6 hello\n4 you\n', 2), (b'5 hello', None), (b'5', None),
    (b'hello', 0), (b'6 meters is dead\r', 0), (b'5 watts\r\n', 0), (b'12 new messages\r', 0),
    (b'100 users online\r', 0), (b'40 <LOC:EN52', None)])
def test_a_count_alone_does_not_make_a_chat_record(data, verdict):
    assert counted(data, VaraWireProfile().parser(), b'\n') == verdict


@pytest.mark.parametrize('dial', [OFF_CALLING, None])
@pytest.mark.parametrize('carrier', CARRIERS)
def test_a_person_who_opens_with_a_number_loses_nothing_and_gets_plain_text(tmp_path, carrier, dial):
    chat = desk(tmp_path, carrier, dial)
    incoming(chat)
    sent = len(wire(chat))
    arrive(chat, b'6 meters', b' is dead', b' today\r\n', b'5 watts\r\n', b'7 watts\r\n')
    assert [one for one in chat.said if one.startswith('K9ABC: ')] == [
        'K9ABC: plain text', 'K9ABC: 6 meters is dead today', 'K9ABC: 5 watts', 'K9ABC: 7 watts']
    chat.do('hello')
    assert wire(chat)[sent:] == b'hello\r\n'
    assert chat.session.peers.get('K9ABC').dialect == 'plain'


def test_plain_text_on_a_calling_frequency_ends_the_chat_opening(tmp_path):
    chat = desk(tmp_path, dial=None)
    call(chat)
    arrive(chat, b'hi there old man\r\n')
    sent = len(wire(chat))
    chat.do('hello')
    chat.host.now += 60
    chat.tick()
    assert wire(chat)[sent:] == b'hello\r\n' and chat.session.steps is None


@pytest.mark.parametrize('dial', [OFF_CALLING, None])
def test_the_ordinary_chat_takes_every_new_station_for_a_chat_program(tmp_path, dial):
    chat = desk(tmp_path, dial=dial)
    chat.session.talking = False
    chat.do('/away gone fishing')
    incoming(chat)
    assert (b'<AWAY>' if dial else b'<AWQ>') in wire(chat)
    chat = desk(tmp_path / 'call')
    chat.session.talking = False
    call(chat)
    assert b'de W9SSJ' in wire(chat)


def written(chat, gap=0):
    chat.session.id_interval_s = 600
    call(chat, dialect='terminal')
    chat.hear('PTT ON')
    chat.hear('PTT OFF')
    for line in ('SP W1AW', 'Subject', 'Dear Bob, the antenna'):
        chat.do(line)
        if gap:
            commands = list(chat.sent)
            wait(chat, gap)
            assert chat.sent == commands and chat.host.client.connected and not chat.ids


def wait(chat, seconds):
    end = chat.host.now + seconds
    while chat.host.now < end:
        chat.host.now += 1
        chat.tick()


def test_the_periodic_id_stays_out_of_a_message_to_a_bbs(tmp_path):
    chat = desk(tmp_path)
    chat.session.id_reminder = True
    written(chat)
    wait(chat, 500)
    assert b'de W9SSJ' not in wire(chat)
    assert sum('type W9SSJ in your text' in one for one in chat.said) == 1
    arrive(chat, b'Message saved.\rde K9ABC> ')
    wait(chat, 2)
    assert b'de W9SSJ' not in wire(chat)


def test_an_overdue_id_is_asked_for_every_ten_minutes(tmp_path):
    chat = desk(tmp_path)
    chat.session.id_reminder = True
    written(chat)
    arrive(chat, b'Enter a title:')
    wait(chat, 3000)
    asked = [one.split(':')[0] for one in chat.said if one.startswith('identification is')]
    assert asked[0].startswith('identification is due in ')
    assert asked[1:] == [f'identification is {n} minutes overdue' for n in (8, 18, 28, 38)]


def test_a_callsign_typed_in_the_message_is_the_id(tmp_path):
    chat = desk(tmp_path)
    chat.session.id_reminder = True
    written(chat)
    wait(chat, 500)
    chat.do('73 Saul W9SSJ')
    chat.said.clear()
    wait(chat, 200)
    assert b'de W9SSJ' not in wire(chat) and not any('identification is' in one for one in chat.said)


@pytest.mark.parametrize('carrier', CARRIERS)
@pytest.mark.parametrize('remind', [False, True])
def test_long_terminal_chat_writes_only_operator_text(tmp_path, carrier, remind):
    long_terminal_chat(tmp_path, carrier, remind)


def long_terminal_chat(tmp_path, carrier, remind):
    chat = desk(tmp_path, carrier)
    chat.session.id_reminder = remind
    chat.session.closing_cwid = True
    chat.line, chat.ids = False, []

    def identify(width, after_peer):
        assert not chat.host.client.connected
        return chat.identify(width, after_peer)

    chat.session.keyer = identify
    written(chat, gap=630)
    sent = b'SP W1AW\rSubject\rDear Bob, the antenna\r'
    wait(chat, 10)
    assert wire(chat) == sent and not chat.ids
    assert sum('type W9SSJ in your text' in one for one in chat.said) == (3 if remind else 0)
    chat.hear('DISCONNECTED')
    chat.drive()
    wait(chat, 650)
    # Every AX.25 frame carries the callsign.
    assert len(chat.ids) == (0 if carrier in ('rpr', 'packet') else 1)
    assert wire(chat) == sent and not chat.session.owed


@pytest.mark.parametrize('talking', [True, False])
def test_text_that_crosses_the_goodbye_is_shown_and_told(tmp_path, talking):
    chat = desk(tmp_path)
    chat.session.talking = talking
    call(chat, dialect='plain')
    chat.session.command('/bye see you tomorrow')
    assert chat.session._closing
    chat.session.command('one more thing')
    assert chat.said[-2] == 'not sent: one more thing'
    chat.host.data.incoming.append(b'typed before I read that\r\n')
    chat.tick()
    assert 'K9ABC: typed before I read that' in chat.said


def test_typing_without_a_link_is_told(tmp_path):
    chat = desk(tmp_path)
    chat.do('anyone?')
    assert chat.said[-2] == 'not sent: anyone?'


@pytest.mark.parametrize('line, outgoing', [('CONNECTED W9SSJ K9ABC 500', True), ('CONNECTED K9ABC W9SSJ 500', False)])
def test_the_modem_says_which_end_called(tmp_path, line, outgoing):
    chat, opened = desk(tmp_path), []
    chat.session.opened = lambda *how: opened.append(how)
    # Our own call is under way when either link comes up.
    chat.session.call('K9ABC', auto_qsy=False)
    chat.drive(lambda: any(one.startswith('CONNECT ') for one in chat.sent))
    chat.hear(line)
    assert chat.session.outgoing is outgoing and opened == [('W9SSJ', 'K9ABC', outgoing)]


def test_what_a_lost_link_did_not_deliver_is_said(tmp_path):
    chat = desk(tmp_path)
    call(chat)
    chat.host.data.respond = lambda data: chat.host.lines(f'BUFFER {len(data)}')
    chat.do('first')
    chat.hear('BUFFER 0')
    chat.do('important news')
    chat.hear('DISCONNECTED')
    assert [one for one in chat.said if 'get through' in one] == ['did not get through: important news']
    assert chat.host.client.resend == ['important news']


def test_a_line_that_comes_once_more_on_the_next_link_is_shown_as_that(tmp_path):
    chat = desk(tmp_path)
    call(chat, dialect='plain')
    for line in 'first', 'big news':
        arrive(chat, line.encode() + b'\r\n')
    chat.hear('DISCONNECTED')
    call(chat, dialect='plain')
    for line in 'big news', 'big news':
        arrive(chat, line.encode() + b'\r\n')
    assert [one for one in chat.said if 'big news' in one] == [
        'K9ABC (again): big news', 'K9ABC: big news']


@pytest.mark.parametrize('then', [(), ('PENDING', 'CANCELPENDING')])
@pytest.mark.parametrize('dialect, bare', [('plain', True), ('chat', False)])
def test_a_link_that_ends_keeps_what_is_left_and_how_the_station_reads_it(tmp_path, dialect, bare, then):
    chat = desk(tmp_path)
    chat.session.talking = False
    incoming(chat)
    arrive(chat, SHOWS[dialect][0](VaraWireProfile()))
    chat.host.data.respond = lambda data: chat.host.lines(f'BUFFER {len(data)}')
    chat.do('important news')
    # A call that comes to nothing right after the link, before the console has looked, changes none of it.
    chat.host.lines('DISCONNECTED', *then)
    chat.tick()
    assert chat.session.unsent == ('K9ABC', ['important news'], bare)


def test_a_goodbye_that_is_never_confirmed_keeps_what_was_not_sent(tmp_path):
    chat = desk(tmp_path)
    call(chat)
    chat.host.data.respond = lambda data: chat.host.lines(f'BUFFER {len(wire(chat))}')
    chat.host.replies['DISCONNECT'] = ['OK']
    chat.do('important news')
    chat.do('/bye see you tomorrow')
    chat.drive(lambda: chat.session.contact is None)
    assert 'ABORT' in chat.sent and chat.host.client.resend == ['important news']


def test_a_report_older_than_the_goodbye_takes_no_line_with_it(tmp_path):
    chat = desk(tmp_path)
    call(chat)
    client = chat.host.client
    chat.host.data.respond = lambda data: None
    client.send_text('important news', typed=True)
    client.send_text('see you tomorrow')
    whole = client.waiting
    first = client._outbox[0][1]
    # What the modem held before the second line reached it, then with it, then after sending the first.
    for held, left in (first, whole), (whole, whole), (whole - first, whole - first), (0, 0):
        client._note_queue(held)
        assert client.waiting == left
    client.send_text('and this', typed=True)
    client._note_queue(0)
    assert client.waiting
    chat.host.now += REPORT_S
    assert not client.waiting


@pytest.mark.parametrize('talking', [True, False])
def test_a_link_the_other_station_has_left_ends_without_a_word_to_it(tmp_path, talking):
    chat = desk(tmp_path)
    chat.session.talking = talking
    incoming(chat)
    chat.host.data.respond = lambda data: chat.host.lines(f'BUFFER {len(data)}')
    chat.do('important news')
    chat.said.clear()
    before = len(chat.sent)
    chat.session.drop()
    chat.drive(lambda: chat.session.contact is None)
    assert chat.sent[before:before + 2] == ['VERSION', 'ABORT'] and 'DISCONNECT' not in chat.sent[before:]
    assert not any('disconnected' in line for line in chat.said)
    assert any('did not get through' in line for line in chat.said) is talking
    assert chat.host.client.resend == ['important news']


@pytest.mark.parametrize('marked, shown', [(True, 'hello there'), (False, '12 hello there')])
@pytest.mark.parametrize('carrier', CARRIERS)
def test_a_count_from_another_hfmodem_is_never_shown_as_its_text(tmp_path, carrier, marked, shown):
    chat, profile = desk(tmp_path, carrier), CARRIERS[carrier]
    chat.session.peers.mark('K9ABC', marked)
    call(chat, dialect='plain')
    line = profile.frame('hello there' + profile.line_end)
    arrive(chat, line)
    if carrier == 'vara' or marked:
        assert f'K9ABC: {shown}' in chat.said, chat.said


def test_a_line_of_another_hfmodem_that_opens_with_a_number_is_shown_whole(tmp_path):
    chat = desk(tmp_path)
    chat.session.peers.mark('K9ABC', True)
    call(chat, dialect='plain')
    arrive(chat, b'6 miles\r\n')
    assert 'K9ABC: 6 miles' in chat.said


def test_a_farewell_the_operator_words_reaches_a_bbs(tmp_path):
    chat = desk(tmp_path)
    call(chat, dialect='terminal')
    chat.do('/bye thanks all')
    chat.tick()
    assert wire(chat) == b'thanks all\r'


def test_a_bbs_gets_a_long_line_whole_and_the_operator_is_told(tmp_path):
    chat = desk(tmp_path)
    call(chat, dialect='terminal')
    line = 'SP W1AW ' + 'x' * 90
    chat.do(line)
    assert wire(chat) == line.encode() + b'\r' and chat.said == ['98 characters: some BBSes cut a line at 80']


def test_letters_with_no_ascii_spelling_reach_another_station_whole(tmp_path):
    here, there = desk(tmp_path / 'a'), desk(tmp_path / 'b')
    call(here)
    incoming(there)
    here.do('Grüße, как дела')
    assert here.said == ['sent as typed: some letters may not show there']
    arrive(there, wire(here))
    assert 'K9ABC: Grüße, как дела' in there.said
    there.do('très bien')
    assert wire(there) == 'très bien\r\n'.encode()


def test_a_damaged_book_is_named(tmp_path):
    (tmp_path / 'book').write_text('[1]')
    with pytest.raises(ValueError, match='not a list of stations'):
        Book(tmp_path / 'book')
