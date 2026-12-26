# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The messages of a game: read whole, kept with their contact, and never answered by themselves."""
from types import SimpleNamespace

import pytest

from hfmodem.contact import games, slots as S, vchat as v
from hfmodem.core import contactlog
from hfmodem.contact.slot_readers import Found
from hfmodem.contact.game_store import Changed, Match, Store
from hfmodem.tests.contact.test_vchat import Desk

CF = v.CALLING_HZ[40]
#: A Battleship game between two other stations, as one receiver had it: every record, in order.
HEARD = [b'6 <PM:M>', b'49 I normally just chat, tic tac toe is so lame haha', b'7 <PM:a9>', b'7 <PM:S5>',
         b'7 <PM:j2>', b'47 <PM:H>\r\nI chat a lot, a lot of DX also\r\n<PM:g8>', b'6 <PM:M>', b'8 <PM:f10>',
         b'6 <PM:M>', b'7 <PM:d2>', b'6 <PM:M>', b'7 <PM:c3>']


def contents(record):
    return record.partition(b' ')[2].decode()


def off_channel(tmp_path, peer='N0CALL'):
    d = Desk(mailbox=tmp_path)
    d.flow.dial = v.slot_frequency(20, 3)
    d.hear(f'CONNECTED {peer} W9SSJ 500')
    d.host.data.sent.clear()
    return d


def test_every_kind_of_message_is_read_and_its_value_kept_as_text():
    found = games.read('<P:4>hi<PR><PJ><PM:O-O-O><PA><PE><PU:4,17,Qxd6>')
    assert [(m.tag, m.value) for m in found] == [
        ('P', '4'), ('PR', None), ('PJ', None), ('PM', 'O-O-O'), ('PA', None), ('PE', None), ('PU', '4,17,Qxd6')]
    assert found[-1].fields == ('4', '17', 'Qxd6') and found[-1].raw == '<PU:4,17,Qxd6>'
    assert games.chat('<P:4>hi<PR>') == 'hi'
    assert games.read('<PX:1> <SP:3> <P> P:4') == []


def test_the_heard_battleship_game_is_read_from_its_bytes():
    for record in HEARD:
        assert int(record.split(b' ')[0]) == len(contents(record))
    found = [m for record in HEARD for m in games.read(contents(record))]
    assert [m.value for m in found] == ['M', 'a9', 'S5', 'j2', 'H', 'g8', 'M', 'f10', 'M', 'd2', 'M', 'c3']
    assert games.told(found) == 'Battleship'
    assert games.chat(contents(HEARD[5])) == 'I chat a lot, a lot of DX also'


def test_the_game_is_only_named_when_its_messages_show_it():
    assert games.told(games.read('<P:1>')) == 'Tic-Tac-Toe'
    assert games.told(games.read('<P:4>')) == games.told(games.read('<PM:e4>')) == ''
    assert games.told(games.read('<P:4><PM:Nf3>')) == games.told(games.read('<PM:e2e4>')) == 'chess'


def test_a_game_from_the_peer_is_shown_and_saved_and_nothing_answers(tmp_path):
    d = off_channel(tmp_path)
    d.receive('<P:9>')
    for record in HEARD:
        d.receive(contents(record))
    assert d.host.data.sent == []
    match, = d.session.games.store.all()
    assert (match.peer, match.number, match.status, match.inviter) == ('N0CALL', '9', 'offered', 'them')
    assert [m['raw'] for m in match.log][:4] == ['<P:9>', '<PM:M>', '<PM:a9>', '<PM:S5>']
    assert [e['first'] for e in d.kinds('game_message')].count(True) == 1
    assert any('/game accept or /game decline' in str(line) for line in d.said)


@pytest.mark.parametrize('text', ['<P:4>', '<PR>', '<ZZ:1>'])
def test_a_plain_text_link_shows_a_line_whose_only_markup_is_a_tag(tmp_path, text):
    client = off_channel(tmp_path).session.client
    client.peer_counted, client.terminal_seen = False, True
    assert client._terminal_records((text + '\r').encode(), final=False) == [text.encode()]


def test_a_plain_text_link_still_refuses_a_line_that_breaks_off_in_a_tag(tmp_path):
    client = off_channel(tmp_path).session.client
    client.peer_counted, client.terminal_seen = False, True
    assert client._terminal_records(b'OPS <R-05\r', final=False) == []


def test_exact_text_goes_out_with_no_line_end(tmp_path):
    d = off_channel(tmp_path)
    d.receive('hello')
    d.host.data.sent.clear()
    d.do('/exact <P:4>')
    assert d.host.data.sent == [b'5 <P:4>']
    match, = d.session.games.store.all()
    assert (match.number, match.status, match.inviter) == ('4', 'invited', 'us')


def test_an_invitation_is_one_command_and_another_can_follow_the_end(tmp_path):
    d = off_channel(tmp_path)
    d.receive('hello')
    d.host.data.sent.clear()
    d.do('/game invite chess')
    assert d.host.data.sent == [b'5 <P:4>']
    d.receive('<PR>')
    match, = d.session.games.store.all()
    assert (match.game, match.status) == ('chess', 'playing')
    d.do('/game end')
    assert d.host.data.sent[1:] == [b'4 <PA>'] and d.session.games.store.all()[0].status == 'ended'
    d.do('/game invite chess')
    assert d.host.data.sent[2:] == [b'5 <P:4>']


def test_a_peers_own_invitation_teaches_the_number_once_a_move_shows_the_game(tmp_path):
    d = off_channel(tmp_path)
    d.receive('<P:3>')
    d.do('/game accept')
    assert d.host.data.sent[-1] == b'4 <PR>'
    assert d.session.games.store.number('chess') is None
    d.receive('<PM:Nf3>')
    match, = d.session.games.store.all()
    assert match.game == 'chess' and match.data['side'] == 'black'
    assert d.session.games.store.number('chess') == '3'


def test_a_move_after_a_game_changes_nothing(tmp_path):
    d = off_channel(tmp_path)
    d.receive('<P:3>')
    d.receive('<PA>')
    d.receive('<PM:won>')
    match, = d.session.games.store.all()
    assert match.status == 'ended' and match.log[-1]['raw'] == '<PA>'
    assert any('no game is on' in str(line) for line in d.said)


def test_the_store_refuses_a_stale_save_and_a_second_open_game(tmp_path):
    store = Store(tmp_path / 'games')
    match = store.save(Match('n0call', game='chess'))
    old = store.load(match.id)
    match.question = 'whose move?'
    store.save(match)
    with pytest.raises(Changed):
        store.save(old)
    with pytest.raises(ValueError, match='not finished'):
        store.save(Match('N0CALL', game='chess'))
    store.save(Match('N0CALL', game='battleship'))
    match.status = 'ended'
    store.save(match)
    assert store.save(Match('N0CALL', game='chess')).id != match.id


# -- a game between two other stations ------------------------------------------------

def overhear(texts):
    """The records of a slot monitor that read these texts from one link, a second apart."""
    monitor = S.SlotMonitor(CF, CF, mycall='W9SSJ')
    slot = SimpleNamespace(slot=1, home=False, excess=[12.])
    evidence, found = S._Evidence(), []
    for at, text in enumerate(texts, 1):
        monitor.samples = at * S.FS
        body = SimpleNamespace(frame_bytes=text.encode() + b'\x01\x00\x00', level=4)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(S.UI.PacketGroup, 'start', lambda frame: None)
            patch.setattr(S.UI, 'is_broadcast_frame', lambda frame: False)
            patch.setattr(S.VF, 'is_link_setup', lambda *a, **k: False)
            found += monitor._frame(slot, evidence, body)
    return [record for record in found if record[0] == 'game']


def test_the_monitor_keeps_a_contact_from_its_start_once_a_game_shows():
    texts = ['25 hello, a game of chess?', '3 yes', '5 <P:4>', '4 <PR>', '7 <PM:e', '4>', '4 nice']
    kept = [item for _, _, item in overhear(texts)]
    assert [item.first for item in kept] == [True] + [False] * (len(kept) - 1)
    assert [f.text for f in kept[0].frames] == texts[:3]
    assert [f.text for item in kept for f in item.frames] == texts
    assert bytes.fromhex(kept[0].frames[2].body.hex()).startswith(b'5 <P:4>') and kept[0].frames[0].at == 1.
    assert overhear(texts[:2]) == []


def test_a_game_on_an_ardop_link_is_kept_and_a_new_call_starts_afresh():
    monitor = S.SlotMonitor(CF, CF, mycall='W9SSJ')
    slot, evidence = SimpleNamespace(slot=1, home=False, excess=[12.]), S._Evidence()

    def read(found):
        return [item for kind, _, item in monitor._games(slot, evidence, monitor._found(slot, evidence, 'ardop', found))
                if kind == 'game']

    def say(text):
        return read(Found('text', data=text.encode(), form='4PSK.500.100', mode='ardop'))
    assert say('hello, a game of chess?') == []
    first, second = say('<P:4>') + say('<PR>')
    assert [f.text for f in first.frames] == ['hello, a game of chess?', '<P:4>'] and first.first
    assert [f.text for f in second.frames] == ['<PR>'] and not second.first
    assert read(Found('connect', caller='W1AW', called='K9ZZ', mode='ardop')) == [] and say('73') == []


def test_the_operator_hears_of_a_game_once_and_every_frame_is_recorded(tmp_path):
    d = Desk(mailbox=tmp_path)
    d.flow.band = 40
    d.session.slots = SimpleNamespace(poll=lambda: overhear(['9 game?', '5 <P:4>', '8 <PM:Nf3>']), table=lambda: ([], 0))
    d.session._slots_tick()
    lines = [str(line) for line in d.said if 'playing a game' in str(line)]
    assert len(lines) == 1 and 'game number 4' in lines[0]
    records = d.kinds('game_overheard')
    assert [f['text'] for r in records for f in r['frames']] == ['9 game?', '5 <P:4>', '8 <PM:Nf3>']
    assert records[0]['dial_hz'] == v.channel_frequency(40, 1) and records[0]['frames'][0]['snr_db'] == 12.


def test_a_recording_with_a_game_is_marked_once_a_contact(tmp_path):
    contactlog.mark_game(tmp_path, 'game_overheard', dict(first=True, slot=1, dial_hz=7105000))
    contactlog.mark_game(tmp_path, 'game_overheard', dict(first=False, slot=1, dial_hz=7105000))
    contactlog.mark_game(tmp_path, 'rx', dict(text='<P:4>'))
    assert len((tmp_path / contactlog.GAME_MARKER).read_text().splitlines()) == 1


def test_the_full_screen_chat_takes_the_same_commands():
    pytest.importorskip('textual')
    from hfmodem.contact import chat_state as s
    from hfmodem.ui.textual_chat import parse_action
    assert parse_action('/exact <P:4>') == s.ChatSend('<P:4>', exact=True)
    assert parse_action('/game invite chess 4') == s.GameCommand('invite chess 4')
    assert parse_action('/battleship a9') == s.GameCommand('a9', game='battleship')
