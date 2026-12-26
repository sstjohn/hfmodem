# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.contact.chat_roam import Roam, Stack, builtin
from hfmodem.contact.talk import Talk, Way
from hfmodem.contact.vchat import HostError
from hfmodem.station.listener import MODES
from hfmodem.tests.contact.test_listener_chat import FakeSession
from hfmodem.tests.station.test_listener import listener as listener

VARA = Way('vara', 7_103_200, 500, 'terminal')
ARDOP = Way('ardop', 14_106_500)


class Calling(FakeSession):
    def __init__(self):
        super().__init__()
        self.client.peer = None
        self.client.resend = []
        self.peer = 'N0AAA'

    def call(self, call, **options):
        super().call(call, **options)
        self.steps = object()


def ended(talk):
    for stack in talk.stacks.values():
        stack.session.steps = None
    talk.tick(0)


@pytest.fixture
def talk(listener):
    said = []
    roam = Roam(listener, [Stack(mode, Calling()) for mode in MODES], builtin('vchat20'), say=said.append)
    one = Talk(roam, 'N0AAA', [VARA, ARDOP], say=said.append)
    one.said = said
    return one


def placed(talk):
    return [(mode, call) for mode, stack in talk.stacks.items()
            for call in stack.session.calls if call[0] == '/call']


def test_a_call_goes_to_the_first_way_and_no_other(talk):
    talk.place()
    (mode, (_, call, options)), = placed(talk)
    assert (mode, call, options['dialect']) == ('vara', 'N0AAA', 'terminal')
    assert talk.listener.dial_hz == 7_103_200
    for _ in range(3):
        talk.tick(0)
    assert len(placed(talk)) == 1


def test_an_unanswered_call_offers_the_next_way_and_waits_for_enter(talk):
    talk.place()
    ended(talk)
    assert talk.said[-2:] == ['N0AAA was not reached', 'N0AAA can also be reached by ARDOP on 14106.500 kHz. '
                              'Enter calls there, /bye leaves']
    assert len(placed(talk)) == 1
    assert talk.command('')
    assert [mode for mode, _ in placed(talk)] == ['vara', 'ardop']
    assert talk.listener.dial_hz == 14_106_500
    ended(talk)
    assert 'Enter calls N0AAA again' in talk.said[-1]
    talk.command('')
    assert len(placed(talk)) == 3


def test_text_with_no_link_is_not_sent(talk):
    talk.place()
    ended(talk)
    assert talk.command('hello')
    assert all('hello' not in stack.session.calls for stack in talk.stacks.values())
    assert talk.said[-1].startswith('not linked')


def test_goodbye_ends_the_link_then_the_program_once_identified(talk):
    talk.place()
    session = talk.stacks['vara'].session
    session.contact, session.steps = object(), None
    talk.tick(0)
    session.command = lambda line: session.calls.append(line) or True
    assert talk.command('/bye')
    assert not talk.finished
    session.contact, session.owed = None, True
    talk.tick(0)
    assert not talk.finished
    session.owed = False
    talk.tick(0)
    assert talk.finished


def test_when_the_other_station_leaves_enter_calls_it_again(talk):
    talk.place()
    session = talk.stacks['vara'].session
    session.contact, session.steps = object(), None
    talk.tick(0)
    session.contact = None
    talk.tick(0)
    assert talk.said[-1] == 'Enter calls N0AAA, /bye leaves'
    talk.command('')
    assert [mode for mode, _ in placed(talk)] == ['vara', 'vara']


def test_a_refused_call_is_not_reported_as_unanswered(talk):
    def refuse(call, **options):
        raise HostError('an ID is owed')
    talk.stacks['vara'].session.call = refuse
    talk.place()
    assert talk.said[-3:-1] == ['error: an ID is owed', 'the call did not go out']


def test_what_a_lost_link_did_not_deliver_is_kept_and_goes_only_on_enter(talk):
    talk.place()
    session = talk.stacks['vara'].session
    session.command = lambda line: session.calls.append(line) or True
    session.contact, session.steps, session.peer = object(), None, 'N0AAA'
    talk.tick(0)
    session.contact, session.client.resend = None, ['big news']
    talk.tick(0)
    assert talk.said[-1] == 'Enter calls N0AAA, /bye leaves without sending the rest'
    talk.command('')
    session.contact, session.steps = object(), None
    talk.tick(0)
    assert talk.said[-1] == 'Enter sends what did not get through' and 'big news' not in session.calls
    talk.command('')
    assert session.calls[-1] == 'big news' and not talk.kept


def test_enter_before_a_lost_link_has_settled_takes_its_lines_along(talk):
    session = talk.stacks['vara'].session
    session.command = lambda line: session.calls.append(line) or True
    session.contact = object()
    talk.tick(0)
    session.contact, session.client.resend, session.idle = None, ['big news'], False
    talk.tick(0)
    talk.command('and more')
    talk.command('')
    assert talk.kept == ['big news'] and talk.held == ['and more']
    session.contact, session.client.resend, session.idle = object(), [], True
    talk.tick(0)
    talk.command('')
    assert session.calls[-2:] == ['big news', 'and more'] and not talk.kept


def test_lines_kept_for_one_station_never_go_to_another(talk):
    session = talk.stacks['vara'].session
    session.command = lambda line: session.calls.append(line) or True
    talk.kept = ['big news']
    session.contact, session.peer = object(), 'K1XYZ'
    talk.tick(0)
    talk.command('')
    assert 'big news' not in session.calls and talk.kept == ['big news']
    session.contact, session.client.resend = None, ['for K1XYZ']
    talk.tick(0)
    assert talk.kept == ['big news']


@pytest.mark.parametrize('way, vara, pactor', [
    (Way('vara', 7_103_200, 2300), 'BW2300MAX2750', 'MYLEVEL 1'), (Way('vara', 7_103_200, 2750), 'BW2750MAX2750', 'MYLEVEL 4'),
    (Way('vara', 7_103_200, 500), 'BW500MAX2750', 'MYLEVEL 1'), (Way('pactor', 7_103_200), None, 'MYLEVEL 4'),
    (Way('vara', 5_357_000, 500), 'BW500MAX2750', 'MYLEVEL 1'), (Way('vara', 1_840_000, 2300), 'BW2300MAX2750', 'MYLEVEL 1')])
def test_the_modem_is_held_to_the_width_of_the_way_on_every_band(talk, way, vara, pactor):
    talk.ways.appendleft(way)
    talk.place()
    assert talk.listener.dial_hz == way.dial_hz and len(placed(talk)) == 1
    assert talk.listener.commands['pactor'][-1] == pactor
    assert vara in (None, talk.listener.commands['vara'][-1])


def test_goodbye_with_nothing_linked_leaves(talk):
    assert talk.command('/bye') is False


def test_a_mode_that_is_not_running_is_said_and_the_next_is_offered(talk):
    del talk.stacks['vara']
    talk.place()
    assert talk.said[-2].startswith('cannot call by VARA 500 on 7103.200 kHz: VARA is not running')
    assert not placed(talk)


@pytest.mark.parametrize('word', ['vara,7103200', 'fax,7103200,,', 'vara,7103200,500,morse', 'vara,x,,'])
def test_a_damaged_way_is_refused(word):
    with pytest.raises(ValueError):
        Way.parse(word)


@pytest.fixture
def exchanging(talk, tmp_path):
    from hfmodem.contact.peer import Peer
    from hfmodem.tests.contact.test_vchat import answered
    d = answered(mailbox=tmp_path)
    talk.roam.recognize = talk.roam.upgrade = True
    talk.call, talk.now = d.session.peer, d.host.client.clock
    talk.stacks['vara'].session = d.session
    talk.roam.active = talk.stacks['vara']
    d.host.client.peer = Peer(talk.call, 'chat', probes=True, modems=7)
    d.host.client.snr = 12
    d.session.talking = True
    talk.tick(0)
    for _ in range(16):
        d.receive('fine')
    yield talk, d
    d.session.parking.store.close()


def pause(talk, desk):
    talk._improve(desk.session)
    desk.host.now += 10
    talk._improve(desk.session)


def test_a_pause_and_a_long_line_both_stay_in_the_draft(exchanging):
    talk, d = exchanging
    talk.command('/vmail send weather')
    talk.command('rain')
    d.receive('and tomorrow?')
    pause(talk, d)
    assert not talk.moving and d.session.compose == ('weather', ['rain'])
    talk.command('x' * 4000)
    assert d.session.compose == ('weather', ['rain', 'x' * 4000]) and not talk.held


@pytest.mark.parametrize('service', ['file in', 'file out', 'board', 'mail collection', 'VMail in', 'VMail out'])
def test_a_modem_change_waits_for_the_exchange(exchanging, service):
    from hfmodem.contact.vchat import VMail, frame_message
    talk, d = exchanging
    s = d.session
    if service == 'file in':
        s.files.receiving = True
    elif service == 'file out':
        s.bbs_host.phase = 'sending'
    elif service == 'board':
        s.bbs.remote_view = True
    elif service == 'mail collection':
        s.mail_collection._expect()
    elif service == 'VMail in':
        wire = frame_message(VMail('weather', 'rain').wire())
        d.host.data.incoming.append(wire[:-2])
        d.tick()
        assert s.client._messages.pending
    else:
        talk.command('/vmail send weather')
        talk.command('rain')
        talk.command('.')
        d.tick()
        assert s.compose is None and s.mail_ack.busy
    pause(talk, d)
    assert not talk.moving and talk._better(s, 4000) is None
    assert not talk.roam.can_change_modem(s.peer)
    if service == 'VMail in':
        d.host.data.incoming.append(wire[-2:])
        d.tick()
        assert d.mailbox.entries()[-1]['subject'] == 'weather'
    elif service == 'VMail out':
        d.receive('<SMR>')
    else:
        s.files.receiving = s.bbs.remote_view = False
        s.bbs_host.phase = None
        s.mail_collection.arrived()
    pause(talk, d)
    assert talk.moving


@pytest.mark.parametrize('recognize, marked', [(True, True), (False, True), (True, False)],
                         ids=['recognized', 'recognition off', 'plain peer'])
def test_move_sends_only_the_typed_line(talk, tmp_path, recognize, marked):
    from hfmodem.tests.contact.test_peer import call, desk, wire
    chat = desk(tmp_path)
    call(chat, dialect='plain')
    session = chat.session
    session.client.peer.marked = marked
    talk.call = session.peer
    talk.roam.recognize = recognize
    talk.roam.active = talk.stacks['vara']
    talk.roam.active.session = session
    talk.tick(0)
    talk.command('still here')
    talk.command('/move ardop')
    chat.drive()
    assert 'DISCONNECT' in chat.sent
    assert wire(chat) == b'still here\r\n'
