# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from concurrent.futures import Future
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import time
import threading

import pytest

from hfmodem.bbs.config import BBSConfig, Limits
from hfmodem.bbs.core import BBSCore
from hfmodem.bbs.frontends.vchat import VchatEntrance, escape_markup
from hfmodem.bbs.store import Store
from hfmodem.bbs.policy import ConnectionLease
from hfmodem.contact import vchat as v
from hfmodem.contact.bbs import HostCatalog
from hfmodem.contact.bbs_download import decode_file
from hfmodem.contact.bbs_server import BBSServer
from hfmodem.contact.filetransfer import parse_offer
from hfmodem.tests.bbs.test_core import Game, settle
from hfmodem.tests.contact.test_vchat import Desk


@pytest.fixture
def board(tmp_path):
    d = Desk(mailbox=tmp_path / 'mail')
    clock = lambda: d.host.now
    utc = lambda: datetime(2026, 10, 26, tzinfo=timezone.utc) + timedelta(seconds=clock())
    config = BBSConfig(state_root=tmp_path / 'state', title='Radio Board')
    store = Store(config.state_root)
    made = []

    def factory():
        game = Game()
        made.append(game)
        return game

    exports = tmp_path / 'exports'
    exports.mkdir()
    (exports / 'hello.txt').write_text('Bulletin hello\n')
    catalog = HostCatalog()
    catalog.enable(exports)
    core = BBSCore(config, store, games={'adventure': factory}, catalog=catalog, clock=clock, utcnow=utc)
    d.session.bbs_host = BBSServer(d.session, catalog)
    d.session.bbs = VchatEntrance(d.session, core)
    d.flow.dial = 14_105_750
    d.hear('CONNECTED W9SSJ N0BBS 500')
    yield d, core, made, catalog
    d.session.bbs.ended()
    d.host.client.close()
    core.shutdown()
    settle(core)
    core.shutdown()
    if d.session.bbs_host._executor:
        d.session.bbs_host._executor.shutdown(wait=True, cancel_futures=True)
    catalog.close()
    store.close()


def drive(d, core, until=('lobby', 'playing')):
    """Supply generation-fresh BUFFER 0 after actual serialized writes."""
    for _ in range(400):
        d.tick()
        if not d.host.client.data_writer.pending:
            d.hear('BUFFER 0')
        s = core.session
        if s and s.paused and not d.session.bbs.inflight:
            d.receive('BBS MORE')
        if (not core._jobs and not core.mail.busy and not d.session.bbs.inflight and not d.host.client.data_writer.pending
                and (not s or not s.pending and not s.outstanding)
                and s and s.state in until):
            return
        time.sleep(.001)
    pytest.fail('BBS application did not settle')


def enter(board):
    d, core, *_ = board
    d.receive('BBS')
    assert d.session.bbs.active
    drive(d, core)
    assert core.session.state == 'lobby'


def play(board):
    d, core, *_ = board
    enter(board)
    d.receive('PLAY adventure')
    # The lobby is idle too until PLAY is processed; only 'playing' says it was.
    drive(d, core, until=('playing',))
    assert core.session.state == 'playing'


def sent(d):
    return [raw.split(' ', 1)[1] for raw in d.texts]


def test_stream_to_vchat_preserves_canonical_player_and_preferences(board):
    from hfmodem.bbs.frontends.stream import StreamPump
    from hfmodem.tests.bbs.test_stream import Writer, settled

    d, core, *_ = board
    pump = StreamPump(core, Writer())
    token = pump.up('ptc', 1, d.session.peer + '-2')
    settled(pump)
    player = core.session.player.id
    pump.receive(token, b'MENUS OFF\r\n')
    settled(pump)
    pump.down(token)
    settle(core)
    enter(board)
    assert core.session.player.id == player
    assert core.session.prefs['expert']
    assert core.session.presentation.page_bytes == 600
    assert sent(d)[-1] == 'Radio Board\nMain: D doors; ? help'


def test_explicit_entry_after_readiness_normal_chat_stays_chat(board):
    d, core, *_ = board
    d.receive('hello')
    assert core.session is None
    d.flow.dial = v.CALLING_HZ[20]
    d.host.data.respond = lambda data: d.host.lines('BUFFER 0')
    d.hear('SN 5')
    d.receive('BBS')
    assert not d.session.bbs.active
    for _ in range(5):
        drive_writer(d)
    d.receive('<QSYR>')
    d.drive()
    drive(d, core)
    assert not d.session.on_calling_channel()
    assert any('Radio Board' in text for text in sent(d))


def test_remote_entry_during_answer_ptt(board):
    d, core, *_ = board
    c = d.host.client
    assert d.session.bbs.settled()
    d.hear('PTT ON')  # Our answer to the peer's over is still keying.
    assert c.ptt and not c.pending and not c.data_writer.pending
    assert not d.session._data_status()[0]
    d.receive('BBS')
    drive_writer(d)
    assert d.session.bbs.active, sent(d)
    assert c.ptt  # Entry must not depend on a later PTT OFF.
    d.hear('PTT OFF')
    drive(d, core)
    assert core.session.state == 'lobby'


def test_operator_entry_during_answer_ptt(board):
    d, core, *_ = board
    d.hear('PTT ON')
    assert not d.session._data_status()[0]
    d.session.command('/bbs enter')
    drive_writer(d)
    assert d.session.bbs.remote_view
    assert sent(d) == ['BBS']
    assert d.host.client.ptt and core.session is None


@pytest.mark.parametrize('entry', ['remote', 'operator'])
@pytest.mark.parametrize('path,value', [
    ('client.pending', True),
    ('client.buffer', 7),
    ('client._sent_after', 0),  # No BUFFER report newer than this send.
    ('_opening', True),
    ('flow.state', v.State.CONNECTING),
    ('flow.qsy_phase', 'waiting for received DATA acknowledgement and physical unkey'),
    ('flow.qsy_receiving', True),
    ('_closing', True),
    ('_quitting', True),
    ('steps', iter(())),
    ('files.waiting', True),
    ('files.receiving', True),
    ('bbs_host.phase', 'offer'),
    ('email.waiting', True),
    ('mail_ack.state', 'unresolved'),
    ('compose', 'unfinished mail'),
    ('email.draft', 'unfinished email'),
    ('flow.dial', v.CALLING_HZ[20]),
])
def test_entry_keeps_automatic_gates_and_warns_for_operator(board, monkeypatch, entry, path, value):
    d, core, *_ = board
    s, c = d.session, d.host.client
    assert s.bbs.settled()
    d.hear('PTT ON')
    owner = s
    *parents, name = path.split('.')
    for parent in parents:
        owner = getattr(owner, parent)
    if path == 'client._sent_after':
        value = c.sequence
    monkeypatch.setattr(owner, name, value)
    if entry == 'remote':
        assert s.bbs.message('BBS')
    else:
        s.command('/bbs enter')
        if path not in ('_closing', '_quitting', 'files.receiving', 'bbs_host.phase'):
            assert s.bbs.remote_view
            assert any(line.startswith('Warning:') for line in d.said)
            assert core.session is None
            return
    assert not s.bbs.owned and core.session is None


@pytest.mark.parametrize('entry', ['remote', 'operator'])
def test_entry_with_blocked_writer_gates_automatic_and_queues_operator(board, entry):
    d, core, *_ = board
    started, release = threading.Event(), threading.Event()

    def blocked(payload):
        started.set()
        assert release.wait(2)

    d.host.data.sendall = blocked
    d.hear('PTT ON')
    d.host.client.send_text('outgoing chat')
    try:
        assert started.wait(1)
        assert d.host.client.data_writer.pending
        if entry == 'remote':
            assert d.session.bbs.message('BBS')
        else:
            d.session.command('/bbs enter')
        assert d.session.bbs.remote_view == (entry == 'operator')
        assert core.session is None
    finally:
        release.set()


def drive_writer(d):
    for _ in range(100):
        d.tick()
        if not d.host.client.data_writer.pending:
            d.hear('BUFFER 0')
            return
        time.sleep(.001)
    pytest.fail('Writer did not settle')


def test_fragmented_coalesced_messages_once_and_legitimate_repeats(board):
    d, core, games, _ = board
    play(board)
    frame = v.frame_message('north')
    for byte in frame:
        d.host.data.incoming.append(bytes([byte]))
        d.tick()
    drive(d, core)
    d.receive('north')
    drive(d, core)
    assert games[0].submissions == [('north', 'default'), ('north', 'default')]
    d.receive('north<SM>mixed protocol')
    assert games[0].submissions == [('north', 'default'), ('north', 'default'),
                                    ('north<SM>mixed protocol', 'default')]
    before = len(games[0].submissions)
    d.receive('<BLR>north')
    assert len(games[0].submissions) == before


def test_game_markup_never_becomes_protocol_and_six_hundred_byte_bound(board):
    d, core, games, _ = board
    play(board)
    from hfmodem.bbs.games.base import GameEvent
    games[0].events = [GameEvent('text', '<DISC><QSYF><SM><BLR>&IT&' * 50), GameEvent('prompt', '> ', 'line')]
    baseline = len(sent(d))
    drive(d, core)
    output = sent(d)[baseline:]
    assert output and all(len(text.encode()) <= 600 for text in output)
    assert all('<' not in text and '>' not in text and '&IT&' not in text for text in output)
    assert len(escape_markup('<&IT&>')) == len('<&IT&>')


def test_stale_zero_buffer_cannot_release_outstanding_page(board):
    d, core, *_ = board
    d.host.data.respond = lambda payload: None
    d.hear('BUFFER 0')
    d.receive('BBS')
    for _ in range(100):
        d.tick()
        if d.session.bbs.inflight and d.session.bbs.inflight['after'] is not None:
            break
        time.sleep(.001)
    event = core.session.outstanding
    assert event is not None
    for _ in range(5):
        d.tick()
    assert core.session.outstanding.output_id == event.output_id
    d.hear('BUFFER 0')
    assert core.session.outstanding is None


def accepted(d):
    return [event['accepted'] for event in d.events if event['kind'] == 'bbs_input']


def test_a_line_that_crosses_a_page_is_taken_once_the_page_is_delivered(board):
    d, core, *_ = board
    play(board)
    d.host.data.respond = lambda payload: None
    d.receive('look')
    for _ in range(400):
        d.tick()
        if d.session.bbs.inflight and d.session.bbs.inflight['after'] is not None:
            break
        time.sleep(.001)
    before, taken = len(sent(d)), len(accepted(d))
    d.receive('north')
    d.tick()
    assert len(accepted(d)) == taken and d.session.bbs.typed
    drive(d, core)
    d.tick()
    drive(d, core)
    assert not d.session.bbs.typed and accepted(d)[taken:] == [True]
    assert not any('current page first' in text for text in sent(d)[before:])


def test_game_gates_unsolicited_services_but_operator_chat_takes_control(board):
    d, core, games, _ = board
    play(board)
    d.receive('<BLR>')
    drive_writer(d)
    assert sent(d)[-1] == '<BLJ>'
    d.receive('<BG:hello.txt>')
    drive_writer(d)
    assert sent(d)[-1] == '<BGJ>'
    count = len(sent(d))
    d.receive('<SM><SBJ:secret><MSG:mail>')
    d.receive('<E>')
    d.session.command('operator chat')
    d.session.command('/email send a@b c@d subject')
    drive_writer(d)
    assert sent(d)[count:] == ['<SMF>', 'operator chat\n']
    assert any('Warning:' in line and 'takes the link back' in line for line in d.said)
    assert games[0].submissions == []
    assert not d.session.mailbox.entries()
    assert not d.session.email.waiting


def test_lobby_get_uses_server_offer_and_receipt_releases_lease(board):
    d, core, *_ = board
    enter(board)
    d.receive('FILES')
    drive(d, core)
    d.receive('GET 1')
    for _ in range(100):
        d.tick()
        if d.session.bbs_host.phase == 'offer':
            break
        time.sleep(.001)
    drive_writer(d)
    offer = parse_offer(sent(d)[-1])
    assert core.session.state == 'transfer'
    assert not any(text.startswith('<BG:') for text in sent(d))
    d.receive('<SFRD>')
    drive_writer(d)
    assert decode_file(offer, sent(d)[-1]) == b'Bulletin hello\n'
    d.receive('<SFOK>')
    drive(d, core)
    assert core.session.state == 'lobby' and not d.session.bbs_host.active


def test_native_bg_from_settled_lobby_uses_same_transfer_lease(board):
    d, core, *_ = board
    enter(board)
    d.receive('<BG:hello.txt>')
    for _ in range(100):
        d.tick()
        if d.session.bbs_host.phase == 'offer':
            break
        time.sleep(.001)
    assert core.session.state == 'transfer'
    d.receive('<SFFA>')
    drive(d, core)
    assert core.session.state == 'lobby' and not d.session._closing


def test_hard_deadline_precedes_sfrd_and_prepared_file_output(board):
    d, core, *_ = board
    enter(board)
    d.receive('FILES')
    drive(d, core)
    d.receive('GET 1')
    for _ in range(100):
        d.tick()
        if d.session.bbs_host.phase == 'offer':
            break
        time.sleep(.001)
    drive_writer(d)
    before = len(sent(d))
    d.host.now = d.session.bbs.connection.deadline
    d.receive('<SFRD>')
    assert len(sent(d)) == before
    assert not d.host.client.connected and core.session.state == 'closed'
    assert not any('<DISC>' in text for text in sent(d)[before:])


def test_qsy_stop_disconnect_fence_game_and_never_renew_lease(board):
    d, core, games, _ = board
    play(board)
    deadline = d.session.bbs.connection.deadline
    d.session.bbs.detach('QSY')
    assert games[0].closed
    settle(core)
    assert d.session.bbs.connection.deadline == deadline
    d.hear('DISCONNECTED')
    assert d.session.bbs.connection is None


def test_poisoned_writer_uses_host_control_no_farewell_or_disc(board):
    d, core, *_ = board
    d.host.data.sendall = lambda payload: (_ for _ in ()).throw(OSError('partial write'))
    d.receive('BBS')
    for _ in range(100):
        d.tick()
        if d.host.client._stream_poisoned:
            break
        time.sleep(.001)
    assert d.host.client._stream_poisoned and not d.host.client.connected
    assert core.session.state == 'closed'
    assert 'DISCONNECT' in d.host.sent and 'ABORT' in d.host.sent
    assert not any('<DISC>' in text for text in sent(d))


def test_native_client_plain_optin_filter_and_blank_enter(tmp_path):
    d = Desk(mailbox=tmp_path)
    rendered = []
    d.session.bbs.say = rendered.append
    d.flow.dial = 14_105_750
    d.hear('CONNECTED W9SSJ N0BBS 500')
    try:
        d.session.command('/bbs enter')
        drive_writer(d)
        d.receive('\x1b[31mred\x1b]52;c;clipboard\x07')
        assert rendered == ['red']
        d.session.command('/bbs term ansi16 80 24')
        drive_writer(d)
        d.receive('BBS TERM OK ANSI16 80 24')
        d.receive('\x1b[91mcolor\x1b[2J')
        assert rendered[-1].endswith('\x1b[0m') and '\x1b[2J' not in rendered[-1]
        d.session.command('')
        drive_writer(d)
        assert sent(d)[-1] == 'BBS MORE' and not d.session._closing
        assert not any('N0BBS:' in line for line in rendered)
        d.receive('BBS EXIT OK')
        assert not d.session.bbs.remote_view
    finally:
        d.host.client.close()


def test_operator_reload_applies_revision_on_owner_tick(board):
    d, core, *_ = board
    enter(board)
    future = Future()
    d.session.bbs.reload = lambda: future
    d.session.command('/bbs reload')
    assert d.session.bbs.reload_future is future
    old = core.quota.revision
    from dataclasses import replace
    future.set_result(replace(core.config, limits=Limits(900, 3600, 0)))
    d.tick()
    assert core.quota.revision == old + 1
    assert any('reloaded' in text for text in d.legacy_said)


def test_operator_stop_interrupts_blocked_writer_before_clear_and_abort(board):
    d, core, *_ = board
    started, cancelled = threading.Event(), threading.Event()

    def blocked(payload):
        started.set()
        if not cancelled.wait(2):
            raise AssertionError('Writer was not interrupted by stop')
        raise OSError('socket interrupted')

    d.host.data.sendall = blocked
    d.host.data.shutdown = lambda how: cancelled.set()
    d.receive('BBS')
    for _ in range(100):
        d.tick()
        if started.is_set():
            break
        time.sleep(.001)
    assert started.is_set()
    d.session.command('/stop')
    assert cancelled.is_set() and d.host.client._stream_poisoned
    assert core.session.state == 'closed'
    assert 'CLEANTXBUFFER' in d.host.sent and 'DISCONNECT' in d.host.sent
    with pytest.raises(v.HostError):
        d.host.client.send_text('must not follow a poisoned frame')


def test_completed_native_preparation_cannot_send_at_hard_expiry(board):
    d, core, _, catalog = board
    enter(board)
    host = d.session.bbs_host
    host.application_lease = d.session.bbs.native_file_lease()
    assert host.application_lease
    host._bind(catalog.generation)
    host.name, host.phase, host.deadline = '<BLR>', 'preparing', d.host.now + 60
    future = Future()
    host._future = future
    future.set_result(('directory', catalog.list_files(d.session.peer)))
    baseline = len(sent(d))
    d.host.now = d.session.bbs.connection.deadline
    d.tick()
    assert len(sent(d)) == baseline
    assert core.session.state == 'closed'


def test_unknown_late_identity_selects_policy_from_original_link_start(board):
    d, core, *_ = board
    from dataclasses import replace
    core.config = replace(core.config, callsigns={'K1ABC': Limits(900, 7200, 3600)})
    d.hear('DISCONNECTED')
    d.flow.dial = 14_105_750
    d.hear('CONNECTED W9SSJ W9SSJ 500')
    lease = d.session.bbs.connection
    assert not lease.selected and d.session.peer is None
    started = lease.started
    d.host.now += 50
    d.session.peer = 'K1ABC-2'
    d.tick()
    assert lease.selected and lease.started == started
    assert lease.deadline == started + 7200
    assert d.session.bbs.identity == 'K1ABC'
    d.session.peer = 'K2XYZ'
    d.receive('BBS')
    drive_writer(d)
    assert core.session is None
    assert 'identity changed' in sent(d)[-1]


def test_late_shorter_identity_is_selected_before_native_application_ingress(board):
    d, core, *_ = board
    from dataclasses import replace
    core.config = replace(core.config, callsigns={'K1ABC': Limits(10, 20, 3600)})
    d.session.bbs.connection = ConnectionLease.start(core.config.limits, 0, selected=False)
    d.session.bbs.identity = None
    d.session.peer = 'K1ABC-2'
    d.host.now = 50
    before = len(sent(d))
    # Ingress is dispatched during Client.poll, before entrance.tick. The short
    # original-start override must already win over the unselected default.
    d.receive('<BG:hello.txt>')
    assert not d.host.client.connected
    assert d.session.bbs_host._future is None
    assert len(sent(d)) == before


def test_waiting_mail_has_priority_over_bbs_entry_then_releases_it_after_smr(board):
    from hfmodem.tests.contact.test_vchat_cf_qsy import parked
    d, core, *_ = board
    row = parked(d, 'N0BBS')
    deadline = d.session.bbs.connection.deadline
    d.receive('BBS')
    assert core.session is None and not d.session.bbs.active
    drive_writer(d)
    drive_writer(d)
    assert core.session is None and not any('settled link' in text for text in sent(d))
    assert d.session.parking.store.get(row['id'])['state'] == 'in_flight'
    assert sum('<SM>' in text for text in sent(d)) == 1
    d.receive('<SMR>')
    drive(d, core)
    assert d.session.bbs.active and core.session.state == 'lobby'
    assert d.session.parking.store.get(row['id'])['state'] == 'delivered'
    assert d.session.bbs.connection.deadline == deadline


def test_a_request_that_crossed_our_text_opens_the_board_once(board):
    d, core, *_ = board
    d.hear('BUFFER 40')
    d.receive('BBS')
    assert not d.session.bbs.active
    d.hear('BUFFER 0')
    d.receive('BBS')
    drive(d, core)
    assert d.session.bbs.active
    d.receive('BBS EXIT')
    for _ in range(50):
        drive_writer(d)
    assert not d.session.bbs.active


@pytest.mark.parametrize('mode', ['lobby', 'game'])
@pytest.mark.parametrize('parking', [False, True])
def test_bbs_owned_mail_gets_explicit_refusal_without_game_input(board, mode, parking):
    d, core, games, _ = board
    (play if mode == 'game' else enter)(board)
    d.session.parking.store.configure(parking=parking)
    d.receive('<SM><TO:K1ABC><SBJ:deposit><MSG:do not feed the game>')
    drive_writer(d)
    assert sent(d)[-1] == ('<SMF>' if parking else '<SMFP>')
    assert not d.session.parking.store.records and not d.mailbox.entries()
    assert not games or not games[0].submissions


def test_return_to_chat_resumes_queued_mail_without_renewing_bbs_allowance(board):
    from hfmodem.tests.contact.test_vchat_cf_qsy import parked
    d, core, *_ = board
    enter(board)
    deadline = d.session.bbs.connection.deadline
    row = parked(d, 'N0BBS')
    for _ in range(5):
        d.tick()
    assert not any('<SM>' in text for text in sent(d))
    d.receive('BBS EXIT')
    for _ in range(100):
        d.tick()
        if not d.session.bbs.active:
            break
        time.sleep(.001)
    assert not d.session.bbs.active
    drive_writer(d)
    drive_writer(d)
    assert d.session.parking.store.get(row['id'])['state'] == 'in_flight'
    assert sum('<SM>' in text for text in sent(d)) == 1
    assert d.session.bbs.connection.deadline == deadline


def test_bbs_allowance_closes_unacknowledged_mail_and_retains_the_remainder(board):
    from hfmodem.tests.contact.test_vchat_cf_qsy import parked
    d, core, *_ = board
    first = parked(d, 'N0BBS')
    second = parked(d, 'N0BBS', 'later')
    deadline = d.session.bbs.connection.deadline
    drive_writer(d)
    drive_writer(d)
    assert d.session.parking.store.get(first['id'])['state'] == 'in_flight'
    d.host.now = deadline
    d.tick()
    d.drive()
    assert not d.host.client.connected
    assert d.session.parking.store.get(first['id'])['state'] == 'uncertain'
    assert d.session.parking.store.get(second['id'])['state'] == 'queued'


@pytest.mark.parametrize('command,reason', [('BBS EXIT', 'exit'), ('G', 'goodbye')])
def test_classic_vchat_exit_detaches_and_goodbye_delivers_summary(board, monkeypatch, command, reason):
    d, core, *_ = board
    enter(board)
    d.receive('MENUS ON')
    drive(d, core)
    farewells = []

    def farewell(text='73'):
        farewells.append(text)
        yield from ()

    monkeypatch.setattr(d.session, '_farewell', farewell)
    d.receive(command)
    for _ in range(400):
        d.tick()
        if not d.host.client.data_writer.pending:
            d.hear('BUFFER 0')
        if not d.session.bbs.active:
            break
        time.sleep(.001)
    assert not d.session.bbs.active
    assert core.session.pending[0].text == reason
    summary = core.session.pending[0].farewell
    assert summary.startswith('Goodbye, ')
    assert 'Session:' in summary and 'doors: 0 sec.' in summary
    if reason == 'exit':
        assert not d.session._closing
        assert not farewells
        # Detaching queues the acknowledgement; wait for its socket write too.
        drive_writer(d)
        drive_writer(d)
        assert sent(d)[-2:] == [summary, 'BBS EXIT OK']
    else:
        assert farewells == [summary]


def test_classic_vchat_exit_returns_client_to_chat(board, tmp_path):
    host, core, *_ = board
    client = Desk(mailbox=tmp_path / 'client-mail')
    client.flow.dial = 14_105_750
    client.hear('CONNECTED W9SSJ N0BBS 500')
    rendered = []
    client.session.bbs.say = rendered.append
    host_cursor, client_cursor = len(host.host.data.sent), 0

    def request(text):
        nonlocal host_cursor, client_cursor
        client.session.command(text)
        drive_writer(client)
        host.host.data.incoming.extend(client.host.data.sent[client_cursor:])
        client_cursor = len(client.host.data.sent)
        if text == 'BBS EXIT':
            for _ in range(400):
                host.tick()
                if not host.session.bbs.active:
                    break
                time.sleep(.001)
            assert not host.session.bbs.active
        else:
            drive(host, core)
        # EXIT sends a summary and then a queued protocol acknowledgement.
        for _ in range(4):
            drive_writer(host)
        client.host.data.incoming.extend(host.host.data.sent[host_cursor:])
        host_cursor = len(host.host.data.sent)
        client.tick()

    try:
        request('/bbs enter')
        assert client.session.bbs.remote_view and host.session.bbs.active
        request('MENUS ON')
        assert not core.session.prefs['expert']
        before = len(host.host.data.sent)
        request('BBS EXIT')
        assert sent(host)[before:] == [core.session.pending[0].farewell, 'BBS EXIT OK']
        assert any('Goodbye, ' in text and 'Session:' in text for text in rendered)
        assert not host.session.bbs.active
        assert not client.session.bbs.remote_view
        assert not host.session._closing and not client.session._closing
    finally:
        client.host.client.close()


def test_board_farewell_with_disc_reaches_the_caller_view(board):
    d, core, *_ = board
    d.session.command('/bbs enter')
    drive_writer(d)
    assert d.session.bbs.remote_view
    d.receive('Goodbye, K1ABC.\r\nSession: 2 min.<DISC>')
    assert not d.session.bbs.remote_view
    assert any('Goodbye, K1ABC.' in line for line in d.said)


def test_caller_farewell_with_disc_leaves_the_board(board):
    d, core, *_ = board
    d.receive('BBS')
    drive(d, core)
    assert d.session.bbs.active
    d.receive('73<DISC>')
    assert not d.session.bbs.active
    assert not d.kinds('bbs_control_refused')



def test_operator_presentation_without_bbs_view_warns_and_requests_it(board):
    d, core, *_ = board
    assert not d.session.bbs.remote_view
    d.session.command('/bbs term plain 80 24')
    drive_writer(d)
    assert sent(d) == ['BBS TERM PLAIN 80 24']
    assert d.session.bbs.remote_view and core.session is None
    assert any('Warning:' in line and 'no BBS page is open' in line for line in d.said)



@pytest.mark.parametrize('command,wire', [('/bbs list', '<BLR>'),
                                         ('/bbs term plain 80 24', 'BBS TERM PLAIN 80 24')])
def test_operator_bbs_request_takes_control_from_the_local_game(board, command, wire):
    d, *_ = board
    play(board)
    d.session.command(command)
    drive_writer(d)
    assert sent(d)[-1] == wire
    assert any('Warning:' in line and 'takes the link back' in line for line in d.said)


@pytest.mark.parametrize('profile', ['vara', 'rpr'])
def test_a_player_who_types_early_reads_every_page_and_each_line_is_played_in_turn(board, profile):
    from hfmodem.bbs.games.base import GameEvent
    from hfmodem.contact.wire_profile import PacketWireProfile, VaraWireProfile
    from hfmodem.bbs.frontends.vchat import TYPED_LIMIT
    d, core, games, _ = board
    play(board)
    wire = PacketWireProfile() if profile == 'rpr' else VaraWireProfile()
    d.flow.wire_profile = d.host.client.wire_profile = wire
    core.session.presentation = replace(core.session.presentation, page_bytes=240)
    entrance, words = d.session.bbs, ' '.join(f'word{n}' for n in range(120))
    games[0].events = [GameEvent('text', words + '\n'), GameEvent('prompt', '> ', 'line')]
    before = len(d.host.data.sent)

    def until(done):
        for _ in range(2000):
            d.tick()
            if done():
                return
            if not d.host.client.data_writer.pending:
                d.hear('BUFFER 0')
            time.sleep(.001)
        pytest.fail('the board stopped')
    until(lambda: entrance.inflight)
    lines = [f'step {n}' for n in range(TYPED_LIMIT + 2)]
    d.host.data.incoming.append(b''.join(
        wire.frame(line) if profile == 'rpr' else v.frame_message(line) for line in lines))
    d.tick()
    assert not games[0].submissions
    until(lambda: len(games[0].submissions) == TYPED_LIMIT and core.session.ready and not core.session.outstanding)
    assert games[0].submissions == [(line, 'default') for line in lines[:TYPED_LIMIT]]
    read = b''.join(d.host.data.sent[before:]).decode()
    assert read.count('Last 2 line(s) not taken') == 1
    assert [w for w in read.split() if w.startswith('word')] == words.split()
    assert 'Read the current page' not in read
    games[0].events = [GameEvent('text', words + '\n'), GameEvent('prompt', '> ', 'line')]
    until(lambda: core.session.paused)
    entrance.message('q')                 # an answer to the page prompt itself is not held
    assert not entrance.typed and not core.session.paused


@pytest.mark.parametrize('word', ['B', 'bye'])
def test_a_packet_caller_leaves_by_the_word_the_menus_show(board, word):
    from hfmodem.contact.wire_profile import PacketWireProfile
    d, core, *_ = board
    d.flow.wire_profile = d.host.client.wire_profile = PacketWireProfile()
    enter_text = lambda text: (d.host.data.incoming.append(text.encode() + b'\r'), d.tick())
    enter_text('BBS')
    drive(d, core)
    core.session.prefs['expert'] = False
    before = len(d.host.data.sent)
    enter_text('?')
    drive(d, core)
    menu = b''.join(d.host.data.sent[before:]).decode()
    assert '[B] Bye' in menu and '[BULLETINS]' in menu and 'Goodbye' not in menu
    enter_text(word)
    for _ in range(400):
        d.tick()
        if not d.host.client.data_writer.pending:
            d.hear('BUFFER 0')
        if not d.session.bbs.active and b'DISCONNECT\r' in d.host.command.sent:
            break
        time.sleep(.001)
    assert not d.session.bbs.active and b'DISCONNECT\r' in d.host.command.sent


def test_a_packet_caller_can_leave_from_the_greeting(board):
    from hfmodem.contact.wire_profile import PacketWireProfile
    d, core, *_ = board
    d.flow.wire_profile = d.host.client.wire_profile = PacketWireProfile()
    d.session.bbs.entry = 'line'
    d.host.data.incoming.append(b'B\r')
    for _ in range(400):
        d.tick()
        if not d.host.client.data_writer.pending:
            d.hear('BUFFER 0')
        if b'DISCONNECT\r' in d.host.command.sent:
            break
        time.sleep(.001)
    assert b'DISCONNECT\r' in d.host.command.sent and core.session is None


@pytest.mark.parametrize('profile', ['vara', 'rpr'])
def test_a_message_typed_while_a_page_is_going_out_keeps_every_line(board, profile):
    from hfmodem.contact.wire_profile import PacketWireProfile, VaraWireProfile
    d, core, *_ = board
    enter(board)
    wire = PacketWireProfile() if profile == 'rpr' else VaraWireProfile()
    d.flow.wire_profile = d.host.client.wire_profile = wire
    core.session.presentation = replace(core.session.presentation, page_bytes=120)

    def type_in(lines):
        d.host.data.incoming.append(b''.join(
            wire.frame(line) if profile == 'rpr' else v.frame_message(line) for line in lines))
        d.tick()

    def settled():
        for _ in range(3000):
            d.tick()
            if not d.host.client.data_writer.pending:
                d.hear('BUFFER 0')
            if not d.session.bbs.typed and not core._jobs:
                return
            time.sleep(.001)
        pytest.fail('the board stopped')
    body = [f'line {n}' for n in range(12)] + ['', 'chat', 'B']
    type_in(['SYSOP hello', *body])
    settled()
    assert core.mail.state.draft.lines == body
    type_in(['.preview', 'one', '', 'more', 'last'])     # the preview takes several pages
    settled()
    assert core.mail.state.draft.lines == [*body, 'one', '', 'more', 'last']
    assert not any(b'not taken' in sent for sent in d.host.data.sent)


@pytest.mark.parametrize('profile', ['VaraWireProfile', 'PchatWireProfile', 'ArdopWireProfile', 'PacketWireProfile'])
@pytest.mark.parametrize('ending', ['BBS EXIT', 'BBS GOODBYE', 'expired', '/bye'])
def test_leaving_waits_for_typed_lines_and_an_unsent_message_is_reported(board, profile, ending):
    from hfmodem.contact import wire_profile
    d, core, *_ = board
    enter(board)
    wire = getattr(wire_profile, profile)()
    d.flow.wire_profile = d.host.client.wire_profile = wire
    d.host.client._messages = wire.parser()
    posted, post = [], core.message_ui.store.post_public
    core.message_ui.store.post_public = lambda *args, **kwargs: posted.append(args[3]) or post(*args, **kwargs)

    def type_in(*lines):
        d.host.data.incoming.append(b''.join(wire.frame(line) for line in lines))
        d.tick()

    def run(done):
        for _ in range(4000):
            d.tick()
            if not d.host.client.data_writer.pending:
                d.hear('BUFFER 0')
            if done():
                return b''.join(d.host.data.sent).decode()
            time.sleep(.001)
        pytest.fail('the board stopped')
    body = [f'line {n}' for n in range(12)]
    type_in('AREA general', 'POST hello', 'first', '.send', 'READ 1')
    run(lambda: posted and not d.session.bbs.typed and not core._jobs)
    type_in('REPLY 1 re', *body)
    if ending.startswith('BBS'):
        type_in('.send', ending, 'too late')
        out = run(lambda: not d.session.bbs.active)
        assert posted == ['first', '\n'.join(body)]
        out = run(lambda: b'not taken' in b''.join(d.host.data.sent))
        assert '1 line(s) not taken.' in out and 'not sent' not in out
        return
    run(lambda: core.message_ui.drafting and not d.session.bbs.typed and not d.session.bbs.inflight)
    if ending == 'expired':
        d.session.bbs.connection.expired = lambda now: True
        d.tick()
    else:
        d.session.command('/bye')
    out = run(lambda: b'73' in b''.join(d.host.data.sent))
    assert 'Your message was not sent.' in out and posted == ['first']


@pytest.mark.parametrize('profile', ['VaraWireProfile', 'PchatWireProfile', 'ArdopWireProfile', 'PacketWireProfile'])
def test_blank_lines_take_room_and_a_goodbye_always_has_a_place(board, profile):
    from hfmodem.bbs.frontends.vchat import TYPED_LIMIT, WRITTEN_BYTES
    from hfmodem.contact import wire_profile
    d, core, *_ = board
    enter(board)
    wire = getattr(wire_profile, profile)()
    d.flow.wire_profile = d.host.client.wire_profile = wire
    d.host.client._messages = wire.parser()
    held = d.session.bbs

    def type_in(*lines):
        for line in lines:
            held.message(line)
    type_in('?', *['T'] * (TYPED_LIMIT + 2), 'BBS EXIT', 'BBS EXIT', 'T')
    assert held.typed == ['T'] * TYPED_LIMIT + ['BBS EXIT'] and held.not_taken == 4
    held.typed, held.not_taken = [], 0
    type_in('SYSOP hello', *[''] * (WRITTEN_BYTES + 10), 'BBS EXIT')
    assert len(held.typed) < WRITTEN_BYTES and held.typed[-1] == 'BBS EXIT'
    assert len(held.typed) + held.not_taken == WRITTEN_BYTES + 12
