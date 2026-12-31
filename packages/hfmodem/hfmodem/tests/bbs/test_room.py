# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import ExitStack
import os
from types import SimpleNamespace

import pytest

from hfmodem.bbs import shared
from hfmodem.bbs.client import Remote
from hfmodem.bbs.config import BBSConfig, load
from hfmodem.bbs.frontends.stream import StreamPump
from hfmodem.bbs.room import QUIET_S
from hfmodem.bbs.service import Service
from hfmodem.contact.chat_channels import MODES
from hfmodem.tests.bbs.test_core import Clock, drain
from hfmodem.tests.bbs.test_shared import add, address, answer, serving, until, wait_for  # noqa: F401
from hfmodem.tests.bbs.test_stream import Writer, settled


def say(core, line):
    s = core.session
    core.input(s.id, str(len(s.input_ids)), line)
    return drain(core, s.id)


def enter(board, entrance, call, clock):
    core = board.caller(entrance)
    core.clock = clock
    assert 'ROOM' in drain(core, core.open(call))
    return core


def test_policy_history_moderation_and_flood(tmp_path):
    path = tmp_path / 'board.toml'
    path.write_text('[bbs]\nstate_root="state"\nroom_to_radio=["40m", "local"]\n')
    clock = Clock()
    with Service(load(path)) as board:
        person = enter(board, 'SSH', 'K1ABC', clock)
        desk = enter(board, 'local', 'W1HQ', clock)
        a = enter(board, '40m', 'K2ABC', clock)
        b = enter(board, '20m', 'K3ABC', clock)
        assert 'do not reach radio' in say(person, 'room')
        say(person, 'terminal only')
        assert 'K1ABC: terminal only' in say(desk, 'ROOM')
        assert 'terminal only' not in say(a, 'room')
        assert 'operator' in say(a, 'KICK K1ABC')
        assert 'operator' in say(person, 'KICK K2ABC')
        for line in ('a', 'b', 'c', 'd'):
            say(a, line)
        assert 'Slow down' in say(a, 'e')
        text = say(b, 'ROOM')
        assert 'K2ABC/40m' in text and 'K1ABC/SSH' in text
        assert 'Dot checks now.' in text
        assert text.endswith('K2ABC: b\nK2ABC: c\nK2ABC: d')
        clock.now += 10
        say(a, 'f')
        assert 'K2ABC: f' in say(b, '.')
        assert '96 bytes' in say(a, 'é' * 49)
        assert 'control' in say(a, 'bad\x1b[31m')
        assert 'Plain text' in say(a, 'bad\u202e')
        assert 'OK' == say(b, 'terminal only too')
        assert 'OK' == say(a, '.')
        assert 'terminal only too' in say(desk, '.')
        say(desk, 'kick K2ABC')
        assert not a.poll(a.session.id)
        assert 'Removed' in say(a, 'not posted')
        assert 'Removed' in say(a, 'ROOM')
        assert 'not posted' not in say(b, '.')
        assert 'Main:' in say(person, 'leave')
        assert person not in board.room.members
    with Service(load(path)) as board:
        assert 'terminal only' not in say(enter(board, 'local', 'W1HQ', clock), 'ROOM')


def stream(core, call, rate, mode='link'):
    writer = Writer()
    writer.limit = rate
    pump = StreamPump(core, writer)
    pump.up(mode, 1, call)
    settled(pump)
    pump.receive(pump.token, b'ROOM\r')
    settled(pump)
    writer.sent.clear()
    return pump, writer


def test_radio_turns_and_bounded_output(tmp_path):
    config = BBSConfig(state_root=tmp_path, room_to_radio=['40m', '20m', 'SSH'])
    with Service(config) as board:
        slow, low = stream(board.caller('40m'), 'K1ABC', 1)
        fast, high = stream(board.caller('20m'), 'W2ABC', 512)

        slow.receive(slow.token, b'hel')
        for line in (b'one', b'two'):
            fast.receive(fast.token, line + b'\r')
            settled(fast)
            slow.tick()
            assert not low.sent
        slow.receive(slow.token, b'lo\r')
        low.allow_drain = False
        until(lambda: slow.tick() or low.sent.endswith(b'two\r\n'))
        assert low.sent == b'+W2ABC 20m\r\nW2ABC: one\r\nW2ABC: two\r\n'
        fast.receive(fast.token, b'.\r')
        settled(fast)
        assert high.sent.endswith(b'K1ABC: hello\r\n')
        for i in range(2):
            person = enter(board, 'SSH', f'N{i}ABC', Clock())
            say(person, 'ROOM')
            for j in range(4):
                say(person, f'line {i}{j}')
            person.close(person.session.id)
        fast.receive(fast.token, b'.\r')
        settled(fast)
        assert b'N1ABC: line 13' in high.sent
        low.allow_drain = True
        settled(slow)
        assert low.sequence == 3
        low.sent.clear()
        slow.receive(slow.token, b'\r')
        settled(slow)
        assert low.sequence == 4
        assert low.sent.startswith(b'6 skipped\r\n+N1ABC SSH\r\nN1ABC: line 10')
        assert low.sent.endswith(b'N1ABC: line 13\r\n-N1ABC SSH\r\n')
        slow.down(slow.token)
        fast.receive(fast.token, b'.\r')
        settled(fast)
        assert high.sent.endswith(b'-K1ABC 40m\r\n')


@pytest.mark.parametrize('rate', [1, 512])
def test_idle_room_turn_and_reply_time(tmp_path, rate):
    clock = Clock()
    with Service(BBSConfig(state_root=tmp_path, room_to_radio=['local'])) as board:
        core = board.caller('40m')
        core.clock = clock
        pump, writer = stream(core, 'K1ABC', rate)
        desk = enter(board, 'local', 'W1HQ', clock)
        say(desk, 'ROOM')
        say(desk, 'first')
        clock.now += QUIET_S - .5
        pump.tick()
        assert not pump.event
        clock.now += .5
        pump.tick()
        assert pump.event
        started = clock.now
        for _ in range(40):
            pump.tick()
            if not pump.event:
                break
            clock.now += .5
        elapsed = clock.now - started
        assert writer.sent == b'+W1HQ local\r\nW1HQ: first\r\n'
        assert writer.sequence == 3
        assert core.session.connection.last_activity == pytest.approx(elapsed)
        writer.sent.clear()
        say(desk, 'next')
        clock.now = started + elapsed + max(elapsed, QUIET_S) - .5
        pump.tick()
        assert not pump.event
        clock.now += .5
        settled(pump)
        assert writer.sent == b'W1HQ: next\r\n'
        writer.sent.clear()
        say(desk, 'again')
        pump.receive(pump.token, b'.\r')
        settled(pump)
        assert writer.sent == b'W1HQ: again\r\n'
        clock.now += 100
        settled(pump)
        assert writer.sequence == 5


def test_busy_room_during_slow_delivery_and_partial_input(tmp_path):
    clock = Clock()
    with Service(BBSConfig(state_root=tmp_path, room_to_radio=['local'])) as board:
        core = board.caller('40m')
        core.clock = clock
        pump, writer = stream(core, 'K1ABC', 1)
        desk = enter(board, 'local', 'W1HQ', clock)
        say(desk, 'ROOM')
        writer.allow_drain = False
        clock.now += QUIET_S
        pump.tick()
        assert pump.event
        pump.link_busy = lambda: True
        pump.tick()
        assert not writer.sent
        pump.link_busy = lambda: False
        pump.tick()
        assert not writer.sent
        clock.now += QUIET_S
        until(lambda: pump.tick() or writer.sent.endswith(b'\r\n'))
        for n in range(12):
            clock.now += 3
            say(desk, f'line {n}')
            pump.tick()
        assert writer.sent == b'+W1HQ local\r\n'
        writer.allow_drain = True
        pump.tick()
        writer.sent.clear()
        for n in range(12, 24):
            clock.now += 3
            say(desk, f'line {n}')
            if n < 23:
                pump.tick()
                assert not pump.event
        settled(pump)
        assert writer.sent.splitlines() == [b'18 skipped', *[f'W1HQ: line {n}'.encode() for n in range(18, 24)]]
        writer.sent.clear()
        clock.now += 3
        say(desk, 'last')
        pump.receive(pump.token, b'hel')
        clock.now += 100
        pump.tick()
        assert not pump.event
        pump.receive(pump.token, b'lo\r')
        settled(pump)
        assert writer.sent == b'W1HQ: last\r\n'
        pump.down(pump.token)
        say(desk, 'nobody')
        clock.now += 100
        pump.tick()
        assert writer.sent == b'W1HQ: last\r\n'


def test_rtty_waits_for_caller_turn(tmp_path):
    clock = Clock()
    with Service(BBSConfig(state_root=tmp_path, room_to_radio=['local'])) as board:
        core = board.caller('40m')
        core.clock = clock
        pump, writer = stream(core, 'K1ABC', 512, 'rtty')
        say(enter(board, 'local', 'W1HQ', clock), 'ROOM')
        clock.now += 100
        settled(pump)
        assert not writer.sent
        pump.receive(pump.token, b'.\r')
        settled(pump)
        assert writer.sent == b'+W1HQ local\r\n'


@pytest.mark.posix_only('shared board socket')
def test_idle_stream_through_shared_board(tmp_path, address):  # noqa: F811
    config = BBSConfig(state_root=tmp_path, socket=address, room_to_radio=['20m'])
    with serving(config), Remote(config, dict(role='radio', name='20m')) as a, \
            Remote(config, dict(role='radio', name='40m')) as b:
        wait_for(a, lambda: a.available)
        wait_for(b, lambda: b.available)
        a.clock = b.clock = Clock()
        first, fast = stream(a, 'K1ABC', 512)
        second, slow = stream(b, 'W2ABC', 1)
        first.receive(first.token, b'hello\r')
        settled(first)
        wait_for(b, lambda: b.session.room_waiting)
        a.clock.now += QUIET_S
        second.tick()
        assert not slow.sent
        second.receive(second.token, b'par')
        wait_for(b, lambda: b.session.pending)
        second.tick()
        assert not second.event
        second.receive(second.token, b'tial\r')
        settled(second)
        assert slow.sent == b'K1ABC: hello\r\nOK\r\n'
        first.receive(first.token, b'one\rtwo\r')
        settled(first)
        wait_for(b, lambda: b.session.room_waiting)
        a.clock.now += QUIET_S
        settled(second)
        assert slow.sent.endswith(b'K1ABC: one\r\nK1ABC: two\r\n')
        assert b'partial' not in fast.sent
        seq = b._seq
        a.clock.now += QUIET_S
        settled(second)
        assert b._seq == seq


@pytest.mark.posix_only('shared board socket')
def test_socket_visits_and_station_key(tmp_path, address, monkeypatch):  # noqa: F811
    uid = os.geteuid() + 1
    monkeypatch.setattr(shared.pwd, 'getpwnam', lambda _: SimpleNamespace(pw_uid=uid))
    monkeypatch.setattr(shared, 'peer_uid', lambda _: uid)
    tmp_path.chmod(0o700)
    config = BBSConfig(state_root=tmp_path, socket=address, ssh_user='bbs', room_to_radio=['20m', 'SSH'])
    first, second = add(config, 'W1ABC'), add(config, 'K2XYZ')
    station = add(config, '20m', True)
    with serving(config) as server, ExitStack() as stack:
        def visit(hello, peer):
            client = stack.enter_context(Remote(config, hello))
            wait_for(client, lambda: client.available)
            client.open(peer)
            assert 'ROOM' in answer(client)
            assert 'Room:' in answer(client, 'ROOM')
            return client

        def receive(client):
            wait_for(client, lambda: client.session.pending)
            return answer(client)

        a = visit(first, first['name'])
        b = visit(second, second['name'])
        assert '+K2XYZ SSH' in receive(a)
        radio = visit(station, 'K4DEF')
        assert '+K4DEF 20m' in receive(a)
        assert '+K4DEF 20m' in receive(b)
        answer(a, 'first')
        assert 'W1ABC: first' in receive(b)
        answer(b, 'second')
        assert 'K2XYZ: second' in receive(a)
        radio.tick()
        assert not radio.poll(radio.session.id)
        assert answer(radio, 'copy') == 'W1ABC: first\nK2XYZ: second'
        assert 'K4DEF: copy' in receive(a)
        radio.close()
        assert '-K4DEF 20m' in receive(a)
        assert len(server.service.room.members) == 2


def test_no_implicit_air_permission(tmp_path):
    with pytest.raises(ValueError):
        BBSConfig(room_to_radio='SSH')
    with Service(BBSConfig(state_root=tmp_path)) as board:
        for name in ('local', 'SSH', '20m'):
            core = enter(board, name, 'W1ABC', Clock())
            assert 'do not reach radio' in say(core, 'ROOM')
            say(core, 'private')
        assert not board.room.on_air


@pytest.mark.parametrize('mode', MODES)
def test_idle_chat_waits_for_the_link_and_typing(tmp_path, mode):
    from hfmodem.contact.wire_profile import PchatWireProfile, VaraWireProfile
    from hfmodem.station.listener import Host as LinkHost, Incoming
    from hfmodem.station.listener_chat import Bridge, PROFILES
    from hfmodem.tests.bbs.test_multimode_chat import Chat, parked, terminal
    from hfmodem.tests.bbs.test_vchat_entrance import drive
    from hfmodem.tests.contact.test_vchat import Host

    profile = dict(PROFILES, vara=VaraWireProfile, pactor=PchatWireProfile)[mode]()
    host = Host()
    host.client.initialize('W9SSJ')
    with Service(BBSConfig(state_root=tmp_path / 'state', room_to_radio=['local'])) as board:
        core = board.caller('40m')
        core.clock = host.client.clock
        chat = Chat(host, profile, core, tmp_path)
        bridge = Bridge(mode, 'W9SSJ')
        bridge.native = SimpleNamespace(_heard='')
        receiving = False
        bridge.host = LinkHost(None, None, receiving=lambda: receiving)
        bridge.link = Incoming(mode, 'K1ABC', 'W9SSJ', 500, bridge.host)
        chat.session.bbs.link_busy = bridge.link_busy
        try:
            parked(chat)
            host.client.introduce = lambda call: profile.peer(call, False)
            chat.hear('CONNECTED K1ABC W9SSJ 500')
            send = (lambda text: terminal(chat, text + '\r')) if host.client.unmarked else chat.receive
            send('BBS')
            drive(chat, core)
            send('ROOM')
            drive(chat, core, until=('room',))
            before = len(host.data.sent)
            desk = enter(board, 'local', 'W1HQ', Clock())
            say(desk, 'ROOM')
            say(desk, 'copy')
            for start, end in [('BUFFER 8', 'BUFFER 0'), ('BUSY ON', 'BUSY OFF'), ('PTT ON', 'PTT OFF')]:
                host.now += QUIET_S
                if mode == 'sitor' and start == 'PTT ON':
                    bridge.native._heard = 'WAIT'
                chat.hear(start)
                assert not chat.session.bbs.inflight
                chat.hear(end)
                assert not chat.session.bbs.inflight
            bridge.native._heard = ''
            host.client.pending = True
            host.now += QUIET_S
            chat.tick()
            assert not chat.session.bbs.inflight
            host.client.pending = False
            receiving = True
            host.now += QUIET_S
            chat.tick()
            assert not chat.session.bbs.inflight
            receiving = False
            bridge.link.queued = 1
            host.now += QUIET_S
            chat.tick()
            assert not chat.session.bbs.inflight
            bridge.link.queued = 0
            if not host.client.unmarked:
                for _ in range(2):
                    host.now += QUIET_S - 1
                    chat.receive('&IT&')
                    assert not chat.session.bbs.inflight
            assert len(host.data.sent) == before
            if mode in ('sitor', 'pactor'):
                def key(on):
                    if mode == 'sitor':
                        host.lines('PTT ON' if on else 'PTT OFF')
                    else:
                        chat.session.line_state = lambda: on
                    chat.session.tick(0)

                start = host.now
                for pulse in range(1, 11):
                    host.now = start + pulse * QUIET_S / 10
                    key(True)
                    assert not chat.session.bbs.inflight
                    key(False)
            else:
                host.now += QUIET_S
            drive(chat, core, until=('room',))
            assert len(host.data.sent) == before + 1
            assert b'W1HQ: copy' in host.data.sent[-1]
            say(desk, 'reply')
            send('.')
            drive(chat, core, until=('room',))
            assert b'W1HQ: reply' in host.data.sent[-1]
        finally:
            chat.session.bbs.ended()
            host.client.close()
            chat.session.parking.store.close()


def test_chat_link_waits_for_complete_input_and_chat_exits(tmp_path):
    from hfmodem.bbs.frontends.vchat import VchatEntrance
    from hfmodem.contact.vchat import frame_message
    from hfmodem.tests.bbs.test_vchat_entrance import drive, sent
    from hfmodem.tests.contact.test_vchat import Desk

    with Service(BBSConfig(state_root=tmp_path / 'state', room_to_radio=['local'])) as board:
        desk = Desk(mailbox=tmp_path / 'mail')
        core = board.caller('40m')
        core.clock = lambda: desk.host.now
        desk.session.bbs = VchatEntrance(desk.session, core)
        desk.flow.dial = 14_105_750
        try:
            desk.hear('CONNECTED W9SSJ N0BBS 500')
            desk.receive('BBS')
            drive(desk, core)
            desk.receive('ROOM')
            drive(desk, core, until=('room',))
            before = sent(desk)
            operator = enter(board, 'local', 'W1HQ', Clock())
            say(operator, 'ROOM')
            say(operator, 'copy')
            partial = frame_message('hello')
            desk.host.data.incoming.append(frame_message('.') + partial[:-1])
            desk.tick()
            assert sent(desk) == before and not desk.session.bbs.inflight
            desk.hear('PTT ON')
            desk.host.data.incoming.append(partial[-1:])
            desk.tick()
            assert sent(desk) == before and not desk.session.bbs.inflight
            desk.hear('PTT OFF')
            drive(desk, core, until=('room',))
            assert 'W1HQ: copy' in ''.join(sent(desk)[len(before):])
            desk.receive('CHAT')
            until(lambda: desk.tick() or not desk.session.bbs.active)
            assert core.session.state == 'closed'
            assert core not in board.room.members
            assert desk.host.client.connected
        finally:
            desk.session.bbs.ended()
            desk.host.client.close()
